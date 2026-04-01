import sys, os, time, cv2, numpy as np, pandas as pd, smtplib
import matplotlib.pyplot as plt

from email.message import EmailMessage
from threading import Thread, Lock

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QStackedWidget, QMessageBox,
    QTableWidget, QTableWidgetItem
)
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap

from utils import (
    ensure_models, create_detector, create_recognizer,
    load_db, best_match, timestamp_tag
)

# ================= CONFIG =================
CAM_SOURCE = "rtsp://admin:Asdfghjkl@10.35.154.2/cam/realmonitor?channel=1&subtype=1"

EMAIL_SENDER = "your_email@gmail.com"
EMAIL_PASSWORD = "your_app_password"
EMAIL_RECEIVER = "receiver_email@gmail.com"

# ================= EMAIL =================
def send_csv_email(csv_path, session_id):
    try:
        msg = EmailMessage()
        msg["From"] = EMAIL_SENDER
        msg["To"] = EMAIL_RECEIVER
        msg["Subject"] = f"Attendance Report - {session_id}"
        msg.set_content("Attendance report attached.")

        with open(csv_path, "rb") as f:
            msg.add_attachment(f.read(), maintype="text", subtype="csv", filename=os.path.basename(csv_path))

        graph_path = csv_path.replace("attendance", "graph").replace(".csv", ".png")
        if os.path.exists(graph_path):
            with open(graph_path, "rb") as f:
                msg.add_attachment(f.read(), maintype="image", subtype="png", filename="graph.png")

        with smtplib.SMTP("smtp.gmail.com", 587) as s:
            s.starttls()
            s.login(EMAIL_SENDER, EMAIL_PASSWORD)
            s.send_message(msg)

    except Exception as e:
        print("Email error:", e)

# ================= STREAM =================
class RTSPVideoStream:
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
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

# ================= STATE =================
class AttendanceState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.session_id = None
        self.start_time = None
        self.seen_first = {}
        self.seen_last = {}
        self.all_users = []
        self.last_snapshot_time = 0
        self.analytics_time = []
        self.analytics_present = []

attendance = AttendanceState()

# ================= CAMERA =================
class CameraView(QLabel):
    def __init__(self):
        super().__init__()
        self.setFixedSize(800, 600)
        self.setAlignment(Qt.AlignCenter)

        self.stream = RTSPVideoStream(CAM_SOURCE)

        y, s = ensure_models()
        self.detector = create_detector(y)
        self.recognizer = create_recognizer(s)

        self.labels, self.db_embs = [], None
        self.recording = False

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def start_attendance(self):
        self.labels, self.db_embs = load_db()

        if not self.labels:
            QMessageBox.warning(self, "Error", "No registered users found")
            return

        attendance.reset()
        attendance.session_id = timestamp_tag()
        attendance.start_time = time.time()
        attendance.all_users = self.labels.copy()

        self.recording = True

    def stop_attendance(self):
        if not self.recording:
            return

        self.recording = False

        rows = []
        for name in attendance.all_users:
            present = (
                attendance.seen_first.get(name, False)
                and attendance.seen_last.get(name, False)
            )

            rows.append({
                "name": name,
                "status": "Present" if present else "Absent"
            })

        os.makedirs("sessions", exist_ok=True)
        csv = f"sessions/attendance_{attendance.session_id}.csv"
        pd.DataFrame(rows).to_csv(csv, index=False)

        # GRAPH
        plt.figure()
        plt.plot(attendance.analytics_time, attendance.analytics_present)
        plt.xlabel("Time (sec)")
        plt.ylabel("Detected People")
        plt.title("Attendance Trend")
        plt.grid()
        graph_path = f"sessions/graph_{attendance.session_id}.png"
        plt.savefig(graph_path)

        send_csv_email(csv, attendance.session_id)

    def update_frame(self):
        frame = self.stream.read()
        if frame is None:
            return

        display = frame.copy()
        h, w = display.shape[:2]

        if self.recording:
            elapsed = time.time() - attendance.start_time

            # AUTO STOP
            if elapsed >= 600:
                self.stop_attendance()
                return

            self.detector.setInputSize((w, h))
            res = self.detector.detect(display)
            faces = res[1] if res is not None else None

            if faces is not None:
                for f in faces:
                    aligned = self.recognizer.alignCrop(frame, f)
                    emb = self.recognizer.feature(aligned).reshape(-1)
                    emb /= np.linalg.norm(emb) + 1e-8

                    name, _ = best_match(emb, self.db_embs, self.labels, 0.5)

                    if name != "Unknown":
                        if elapsed <= 120:
                            attendance.seen_first[name] = True
                        if elapsed >= 480:
                            attendance.seen_last[name] = True

                    x, y, ww, hh = f[:4].astype(int)
                    cv2.rectangle(display, (x, y), (x + ww, y + hh), (0, 255, 0), 2)
                    cv2.putText(display, name, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # SNAPSHOT
            if elapsed - attendance.last_snapshot_time >= 120:
                os.makedirs("snapshots", exist_ok=True)
                cv2.imwrite(f"snapshots/{attendance.session_id}_{int(elapsed)}.jpg", display)
                attendance.last_snapshot_time = elapsed

            # ANALYTICS DATA
            present_count = sum(
                1 for n in attendance.all_users
                if attendance.seen_first.get(n, False)
            )

            attendance.analytics_time.append(elapsed)
            attendance.analytics_present.append(present_count)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(img))

# ================= ANALYTICS =================
class AnalyticsMode(QWidget):
    def __init__(self):
        super().__init__()

        self.table = QTableWidget()
        self.table.setColumnCount(2)
        self.table.setHorizontalHeaderLabels(["Name", "Status"])

        layout = QVBoxLayout(self)
        layout.addWidget(self.table)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(1000)

    def update(self):
        users = attendance.all_users
        self.table.setRowCount(len(users))

        for row, name in enumerate(users):
            present = (
                attendance.seen_first.get(name, False)
                and attendance.seen_last.get(name, False)
            )

            status = "Present" if present else "Absent"

            self.table.setItem(row, 0, QTableWidgetItem(name))
            self.table.setItem(row, 1, QTableWidgetItem(status))

# ================= MAIN =================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Attendance System")

        self.stack = QStackedWidget()
        self.cam = CameraView()
        self.ana = AnalyticsMode()

        btn_start = QPushButton("Start")
        btn_stop = QPushButton("Stop")

        btn_start.clicked.connect(self.cam.start_attendance)
        btn_stop.clicked.connect(self.cam.stop_attendance)

        att = QWidget()
        lay = QHBoxLayout(att)
        side = QVBoxLayout()
        side.addWidget(btn_start)
        side.addWidget(btn_stop)

        lay.addWidget(self.cam)
        lay.addLayout(side)

        self.stack.addWidget(att)
        self.stack.addWidget(self.ana)

        root = QWidget()
        v = QVBoxLayout(root)

        nav = QHBoxLayout()
        for i, t in enumerate(["Attendance", "Analytics"]):
            b = QPushButton(t)
            b.clicked.connect(lambda _, x=i: self.stack.setCurrentIndex(x))
            nav.addWidget(b)

        v.addLayout(nav)
        v.addWidget(self.stack)

        self.setCentralWidget(root)

# ================= RUN =================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())