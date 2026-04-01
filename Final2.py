import sys, os, time, cv2, numpy as np, pandas as pd, smtplib
from email.message import EmailMessage
from threading import Thread, Lock

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QStackedWidget, QMessageBox,
    QLineEdit, QSpinBox
)
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap

from utils import (
    ensure_models, create_detector, create_recognizer,
    save_db, load_db, best_match,
    read_ids, write_ids, timestamp_tag
)

# CONFIG 
CAM_SOURCE = "rtsp://admin:Asdfghjkl@10.35.154.2/cam/realmonitor?channel=1&subtype=1"

EMAIL_SENDER = "shwetachinchane@gmail.com"
EMAIL_PASSWORD = "qgtgoylhvvugdpyz"
EMAIL_RECEIVER = "shweta.chinchane@walchandsangli.ac.in"


# STYLE 
STYLE = """
QMainWindow { background:#0e1117; }
QLabel { color:#e6e6e6; font-size:14px; }
QLineEdit,QSpinBox {
 background:rgba(255,255,255,0.12);
 border:1px solid rgba(255,255,255,0.25);
 border-radius:8px; padding:6px; color:white;
}
QPushButton {
 background:rgba(255,255,255,0.15);
 border:1px solid rgba(255,255,255,0.3);
 border-radius:14px; padding:12px; color:white;
}
QPushButton:hover { background:rgba(255,255,255,0.25); }
"""

# EMAIL 
def send_csv_email(csv_path, session_id):
    try:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(csv_path)

        msg = EmailMessage()
        msg["From"] = EMAIL_SENDER
        msg["To"] = EMAIL_RECEIVER
        msg["Subject"] = f"Attendance Report - {session_id}"
        msg.set_content("Attendance CSV attached.")

        with open(csv_path, "rb") as f:
            msg.add_attachment(
                f.read(), maintype="text", subtype="csv",
                filename=os.path.basename(csv_path)
            )

        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as s:
            s.starttls()
            s.login(EMAIL_SENDER, EMAIL_PASSWORD)
            s.send_message(msg)

        QMessageBox.information(None, "Email Sent", "Attendance email sent successfully.")

    except Exception as e:
        QMessageBox.critical(None, "Email Failed", str(e))

# RTSP STREAM 
class RTSPVideoStream:
    def __init__(self, url):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.frame = None
        self.lock = Lock()
        self.stopped = False
        Thread(target=self.update, daemon=True).start()

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped = True
        self.cap.release()

# ATTENDANCE STATE 
class AttendanceState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.session_id = None
        self.start_time = None
        self.seen_first = {}
        self.seen_mid = {}
        self.seen_last = {}
        self.total_users = 0

attendance = AttendanceState()

# CAMERA VIEW 
class CameraView(QLabel):
    def __init__(self):
        super().__init__()
        self.setFixedSize(820, 620)
        self.setAlignment(Qt.AlignCenter)

        self.stream = RTSPVideoStream(CAM_SOURCE)

        y, s = ensure_models()
        self.detector = create_detector(y)
        self.recognizer = create_recognizer(s)

        self.labels, self.db_embs = [], None
        self.recording = False
        self.writer = None

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def reload_db(self):
        self.labels, self.db_embs = load_db()
        attendance.total_users = len(self.labels)

    def start_attendance(self):
        self.reload_db()
        if not self.labels:
            QMessageBox.warning(self, "Error", "Train embeddings first")
            return

        attendance.reset()
        attendance.session_id = timestamp_tag()
        attendance.start_time = time.time()
        attendance.total_users = len(self.labels)

        os.makedirs("recordings", exist_ok=True)
        self.writer = cv2.VideoWriter(
            f"recordings/session_{attendance.session_id}.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"), 20, (640,480)
        )
        self.recording = True

    def stop_attendance(self):
        if not self.recording:
            return

        self.recording = False
        if self.writer:
            self.writer.release()
            self.writer = None

        rows = []
        for name in self.labels:
            present = (
                attendance.seen_first.get(name, False)
                and attendance.seen_mid.get(name, False)
                and attendance.seen_last.get(name, False)
            )
            rows.append({
                "session_id": attendance.session_id,
                "name": name,
                "first_seen": attendance.seen_first.get(name, False),
                "mid_seen": attendance.seen_mid.get(name, False),
                "last_seen": attendance.seen_last.get(name, False),
                "status": "Present" if present else "Absent"
            })

        os.makedirs("sessions", exist_ok=True)
        csv = f"sessions/attendance_{attendance.session_id}.csv"
        pd.DataFrame(rows).to_csv(csv, index=False)
        send_csv_email(csv, attendance.session_id)

    def update_frame(self):
        frame = self.stream.read()
        if frame is None:
            return

        display = frame.copy()
        h, w = display.shape[:2]

        if self.recording and attendance.start_time is not None:
            elapsed = time.time() - attendance.start_time

            self.detector.setInputSize((w,h))
            res = self.detector.detect(display)
            faces = res[1] if res is not None else None

            if faces is not None:
                for f in faces:
                    aligned = self.recognizer.alignCrop(frame, f)
                    emb = self.recognizer.feature(aligned).reshape(-1)
                    emb /= np.linalg.norm(emb)+1e-8

                    name, _ = best_match(emb, self.db_embs, self.labels, 0.5)

                    if name != "Unknown":
                        if elapsed <= 0.2*3600: attendance.seen_first[name] = True
                        if 0.4*3600 <= elapsed <= 0.6*3600: attendance.seen_mid[name] = True
                        if elapsed >= 0.8*3600: attendance.seen_last[name] = True

                    x,y,ww,hh = f[:4].astype(int)
                    cv2.rectangle(display,(x,y),(x+ww,y+hh),(0,255,0),2)
                    cv2.putText(display,name,(x,y-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

            if self.writer:
                self.writer.write(display)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(img))

    def release(self):
        self.timer.stop()
        self.stream.stop()
        if self.writer:
            self.writer.release()

# ANALYTICS MODE 
class AnalyticsMode(QWidget):
    def __init__(self):
        super().__init__()
        self.labels = [QLabel() for _ in range(5)]
        for l in self.labels:
            l.setStyleSheet("font-size:18px;")
        lay = QVBoxLayout(self)
        for l in self.labels: lay.addWidget(l)
        lay.addStretch()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(1000)

    def update(self):
        if attendance.start_time is None:
            return

        elapsed = int(time.time() - attendance.start_time)
        present = len(attendance.seen_first)
        total = attendance.total_users
        absent = max(total - present, 0)
        pct = (present/total*100) if total else 0

        txt = [
            f"Session Time: {elapsed}s",
            f"Total Registered: {total}",
            f"Present: {present}",
            f"Absent: {absent}",
            f"Attendance %: {pct:.1f}"
        ]
        for l,t in zip(self.labels, txt):
            l.setText(t)

# REGISTRATION MODE
class RegistrationMode(QWidget):
    def __init__(self):
        super().__init__()
        self.camera = CameraView()

        self.name = QLineEdit(); self.name.setPlaceholderText("Name")
        self.pid = QLineEdit(); self.pid.setPlaceholderText("PID")
        self.count = QSpinBox(); self.count.setRange(5,100); self.count.setValue(20)

        btn_cap = QPushButton("Capture Dataset")
        btn_trn = QPushButton("Train Embeddings")
        btn_del = QPushButton("Delete All Users")

        btn_cap.clicked.connect(self.capture)
        btn_trn.clicked.connect(self.train)
        btn_del.clicked.connect(self.delete_all)

        side = QVBoxLayout()
        for w in [self.name,self.pid,self.count,btn_cap,btn_trn,btn_del]:
            side.addWidget(w)
        side.addStretch()

        lay = QHBoxLayout(self)
        lay.addWidget(self.camera)
        lay.addLayout(side)

    def capture(self):
        name, pid = self.name.text().strip(), self.pid.text().strip()
        if not name or not pid:
            QMessageBox.warning(self,"Error","Name & PID required"); return

        folder = f"data/dataset/{pid}_{name.replace(' ','_')}"
        os.makedirs(folder, exist_ok=True)

        ids = read_ids(); ids[name]=pid; write_ids(ids)

        for i in range(self.count.value()):
            frame = self.camera.stream.read()
            if frame is not None:
                cv2.imwrite(f"{folder}/{pid}_{i:03d}.jpg", frame)
                time.sleep(0.4)

        QMessageBox.information(self,"Done","Dataset captured")

    def train(self):
        labels, embs = [], []
        y,s = ensure_models()
        d,r = create_detector(y), create_recognizer(s)

        for folder in os.listdir("data/dataset"):
            path = os.path.join("data/dataset", folder)
            if not os.path.isdir(path): continue
            name = folder.split("_",1)[1].replace("_"," ")
            person=[]
            for imgf in os.listdir(path):
                img=cv2.imread(os.path.join(path,imgf))
                if img is None: continue
                h,w=img.shape[:2]
                d.setInputSize((w,h))
                res=d.detect(img); faces=res[1] if res is not None else None
                if faces is None: continue
                face=faces[np.argmax(faces[:,14])]
                a=r.alignCrop(img,face)
                e=r.feature(a).reshape(-1); e/=np.linalg.norm(e)+1e-8
                person.append(e)
            if len(person)>=5:
                m=np.mean(person,0); m/=np.linalg.norm(m)+1e-8
                labels.append(name); embs.append(m)

        if embs:
            save_db(labels,np.vstack(embs))
            QMessageBox.information(self,"OK","Embeddings trained")

    def delete_all(self):
        if QMessageBox.question(self,"Confirm","Delete all users?")!=QMessageBox.Yes:
            return
        for r,d,f in os.walk("data",topdown=False):
            for x in f: os.remove(os.path.join(r,x))
            for x in d: os.rmdir(os.path.join(r,x))
        QMessageBox.information(self,"Done","All users deleted")

# MAIN WINDOW 
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RTSP Face Attendance System")
        self.resize(1200,720)

        self.stack=QStackedWidget()
        self.reg=RegistrationMode()
        self.cam=CameraView()
        self.ana=AnalyticsMode()

        btn_start=QPushButton("Start Attendance")
        btn_stop=QPushButton("Stop Attendance")
        btn_start.clicked.connect(self.cam.start_attendance)
        btn_stop.clicked.connect(self.cam.stop_attendance)

        att=QWidget()
        side=QVBoxLayout(); side.addWidget(btn_start); side.addWidget(btn_stop); side.addStretch()
        lay=QHBoxLayout(att); lay.addWidget(self.cam); lay.addLayout(side)

        self.stack.addWidget(self.reg)
        self.stack.addWidget(att)
        self.stack.addWidget(self.ana)

        btns=QHBoxLayout()
        for i,t in enumerate(["Registration","Attendance","Analytics"]):
            b=QPushButton(t); b.clicked.connect(lambda _,x=i:self.stack.setCurrentIndex(x))
            btns.addWidget(b)
        btns.addStretch()

        root=QWidget(); v=QVBoxLayout(root)
        v.addLayout(btns); v.addWidget(self.stack)
        self.setCentralWidget(root)

    def closeEvent(self,e):
        self.reg.camera.release()
        self.cam.release()
        e.accept()

# ENTRY 
if __name__=="__main__":
    app=QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    w=MainWindow(); w.show()
    sys.exit(app.exec())
