"""
merged_attendance.py
====================
Target  : Raspberry Pi (Linux / ARM)
Camera  : RTSP IP-camera  ←  set CAM_SOURCE below, NO hardcoded index

Source A  special3.py (Windows prototype)
  ✔ QTableWidget analytics table   ✔ QGroupBox registration form
  ✔ Video recording (mp4v)          ✔ Periodic snapshots every 120 s
  ✔ Auto-stop at SESSION_MAX_S      ✔ seen_first / seen_last windows
  ✔ Matplotlib attendance graph     ✔ all_users absent tracking
  ✔ CSV export                      ✔ Email with attachment

Source B  new.py (Raspberry Pi / RTSP)
  ✔ RTSPVideoStream (TCP, threaded, auto-reconnect)
  ✔ seen_mid checkpoint (middle third of class)
  ✔ read_ids / write_ids PID map    ✔ closeEvent stream cleanup
  ✔ reload_db() before each session ✔ Email in daemon thread (no UI block)
"""

import sys, os, time, json, subprocess, cv2, numpy as np, pandas as pd, smtplib
import matplotlib
matplotlib.use("Agg")          # headless — safe on Pi with no display server
import matplotlib.pyplot as plt

from email.message import EmailMessage
from threading     import Thread, Lock

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QStackedWidget, QMessageBox,
    QLineEdit, QSpinBox, QTableWidget, QTableWidgetItem,
    QGroupBox, QFrame, QAbstractItemView, QHeaderView,
    QDialog, QDialogButtonBox, QProgressBar
)
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui  import QImage, QPixmap

from utils import (
    ensure_models, create_detector, create_recognizer,
    save_db, load_db, best_match,
    read_ids, write_ids, timestamp_tag
)

# =============================================================================
#  CONFIG  — only section you need to edit
# =============================================================================

# Full RTSP URL of your IP camera.
# cv2.VideoCapture(0) / any integer index is NEVER used anywhere in this file.
CAM_SOURCE = "rtsp://admin:L2FA3F7B@10.62.84.2/cam/realmonitor?channel=1&subtype=1"
CAMERA_CONFIG_PATH = "camera_config.json"

EMAIL_SENDER   = "shwetachinchane@gmail.com"
EMAIL_PASSWORD = "qgtgoylhvvugdpyz"
EMAIL_RECEIVER = "shweta.chinchane@walchandsangli.ac.in"

# Session length and attendance-window ratios  (new.py ratio-based approach)
# Change only `SESSION_MAX_S` to control total attendance duration.
# Use `3600` for 1 hour, or `600` for a 10-minute demo.
SESSION_MAX_S    = 3600   # total session in seconds  (1 hour)
FIRST_END_RATIO  = 0.20   # seen_first  : 0 %  – 20 % of session
MID_START_RATIO  = 0.40   # seen_mid    : 40 % – 60 %
MID_END_RATIO    = 0.60
LAST_START_RATIO = 0.80   # seen_last   : 80 % – 100 %

SNAPSHOT_EVERY_S = 120    # save a JPEG snapshot every N seconds (special3)
MATCH_THRESHOLD  = 0.5    # cosine similarity for face recognition


def load_camera_source():
    if not os.path.exists(CAMERA_CONFIG_PATH):
        return CAM_SOURCE
    try:
        with open(CAMERA_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        source = str(data.get("camera_source", "")).strip()
        return source or CAM_SOURCE
    except Exception:
        return CAM_SOURCE


def save_camera_source(source):
    with open(CAMERA_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump({"camera_source": source}, f, indent=2)


def camera_source_label(source):
    source = source.strip()
    if not source:
        return "No camera source"
    try:
        host_part = source.split("@", 1)[-1]
        host = host_part.split("/", 1)[0]
        return f"Connected to {host}"
    except Exception:
        return source


def validate_camera_source(source, timeout_s=8):
    source = source.strip()
    if not source:
        return False, "Camera source cannot be empty."

    test_code = """
import os, sys, cv2
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
url = sys.argv[1]
cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
ok = cap.isOpened()
if ok:
    ok, _ = cap.read()
cap.release()
sys.exit(0 if ok else 2)
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", test_code, source],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "Timed out while connecting to the camera."
    except Exception as exc:
        return False, f"Camera validation failed: {exc}"

    if result.returncode == 0:
        return True, ""
    if result.returncode < 0:
        return False, "Camera connection crashed during validation."
    return False, "Could not open the camera stream from that RTSP URL."

# =============================================================================
#  STYLE  (special3 — extended with QGroupBox + QHeaderView rules)
# =============================================================================

STYLE = """
QMainWindow, QWidget {
    background:#0d1117;
    color:#e6edf3;
}

QLabel {
    color:#d7dee7;
    font-size:14px;
}

QLabel#SectionTitle {
    color:#f3f6fb;
    font-size:22px;
    font-weight:700;
}

QLabel#SectionHint {
    color:#8ea0b5;
    font-size:12px;
}

QLabel#MetricLabel {
    color:#f8fbff;
    font-size:20px;
    font-weight:700;
    padding:12px 16px;
    border:1px solid #243041;
    border-radius:14px;
    background:qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #131c28, stop:1 #182432);
}

QLabel#GraphPanel,
QLabel#CameraSurface {
    border:1px solid #243041;
    border-radius:18px;
    background:#0a0f15;
}

QLineEdit, QSpinBox {
    min-height:22px;
    background:#111925;
    border:1px solid #2b3a4e;
    border-radius:10px;
    padding:8px 10px;
    color:#f3f6fb;
    selection-background-color:#2d81ff;
}

QLineEdit:focus, QSpinBox:focus {
    border:1px solid #57a6ff;
    background:#152131;
}

QLineEdit#CameraSourceInput {
    min-height:30px;
    font-size:13px;
}

QPushButton {
    min-height:40px;
    background:#172130;
    border:1px solid #2b3a4e;
    border-radius:12px;
    padding:8px 14px;
    color:#f3f6fb;
    font-weight:600;
}
QPushButton:hover { background:#1d2b3f; }
QPushButton:pressed { background:#233550; }

QPushButton#PrimaryButton {
    background:#1f6feb;
    border:1px solid #3984f6;
}
QPushButton#PrimaryButton:hover { background:#2b7df3; }

QPushButton#DangerButton {
    background:#452127;
    border:1px solid #7a3641;
}
QPushButton#DangerButton:hover { background:#5a2931; }

QPushButton#NavButton {
    min-height:42px;
    padding:10px 18px;
    border-radius:14px;
}

QPushButton#UtilityButton {
    min-height:38px;
    padding:8px 14px;
}

QFrame#PageCard {
    background:qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #101722, stop:1 #121c28);
    border:1px solid #243041;
    border-radius:20px;
}

QFrame#VideoFrame {
    background:#0c131c;
    border:1px solid #243041;
    border-radius:20px;
}

QTableWidget {
    background:#0f1621;
    color:#eef4fb;
    alternate-background-color:#121b27;
    gridline-color:#223042;
    border:1px solid #243041;
    border-radius:16px;
    padding:8px;
}
QHeaderView::section {
    background:#172231;
    color:#9fb0c3;
    border:0px;
    border-bottom:1px solid #243041;
    padding:10px 8px;
    font-weight:600;
}

QGroupBox {
    color:#dce6f2;
    border:1px solid #2a384b;
    border-radius:18px;
    margin-top:16px;
    padding:18px 16px 16px 16px;
    background:qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #101722, stop:1 #0e151f);
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left:14px;
    padding:0 8px;
    color:#8fbfff;
    font-weight:700;
}
"""

# =============================================================================
#  EMAIL  (new.py: daemon thread so the UI never freezes)
# =============================================================================

def send_csv_email(csv_path, session_id):
    """Fire-and-forget email — runs in a background daemon thread."""

    def _send():
        try:
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"CSV not found: {csv_path}")

            msg            = EmailMessage()
            msg["From"]    = EMAIL_SENDER
            msg["To"]      = EMAIL_RECEIVER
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

            print(f"[Email] Sent OK — session {session_id}")

        except Exception as exc:
            print(f"[Email] Error: {exc}")

    Thread(target=_send, daemon=True).start()

# =============================================================================
#  RTSP VIDEO STREAM  (new.py)
#
#  Completely replaces special3's VideoStream class which used
#  cv2.VideoCapture(0).  No integer index is used anywhere.
# =============================================================================

class RTSPVideoStream:
    """
    Threaded RTSP reader with:
    • TCP transport  (more reliable than UDP on a LAN)
    • Auto-reconnect when the stream drops mid-session
    • stopped flag for clean shutdown on window close
    """

    def __init__(self, url: str):
        # TCP is critical for stable RTSP over a school LAN
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|stimeout;5000000"
        )
        self.url     = url
        self.frame   = None
        self.lock    = Lock()
        self.stopped = False
        self._open()
        Thread(target=self._update, daemon=True).start()

    def _open(self):
        if hasattr(self, "cap") and self.cap is not None:
            self.cap.release()
        # String URL + CAP_FFMPEG — never an integer index
        self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)

    def _update(self):
        while not self.stopped:
            cap = getattr(self, "cap", None)
            ret, frame = cap.read() if cap is not None else (False, None)
            if ret:
                with self.lock:
                    self.frame = frame
            else:
                print("[RTSP] Stream lost — reconnecting in 2 s …")
                time.sleep(2)
                if not self.stopped:
                    self._open()

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped = True
        if hasattr(self, "cap") and self.cap is not None:
            self.cap.release()

# =============================================================================
#  ATTENDANCE STATE  (special3 base + new.py seen_mid extension)
# =============================================================================

class AttendanceState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.session_id          = None
        self.start_time          = None
        self.seen_first          = {}   # 0 – 20 % window
        self.seen_mid            = {}   # 40 – 60 % window  (new.py)
        self.seen_last           = {}   # 80 – 100 % window
        self.all_users           = []   # full roster for absent tracking (special3)
        self.last_snapshot_time  = 0    # for periodic JPEG saves (special3)
        self.analytics_time      = []   # for matplotlib graph (special3)
        self.analytics_present   = []

attendance = AttendanceState()

# =============================================================================
#  CAMERA VIEW
# =============================================================================

class CameraView(QLabel):
    """
    Frame pipeline (every 30 ms):
      RTSPVideoStream → resize 640×480 → YuNet detect → SFace embed
      → best_match → draw box → 3-window mark → record mp4
      → snapshot → analytics data point → render to Qt

    All special3 recording / snapshot / analytics features are intact.
    Stream and 3-window checkpoint logic come from new.py.
    """

    def __init__(self):
        super().__init__()
        self.setFixedSize(640, 480)
        self.setAlignment(Qt.AlignCenter)
        self.setText("No camera connected.")
        self.setObjectName("CameraSurface")
        self.current_source = ""
        self.stream = None

        y, s = ensure_models()
        self.detector   = create_detector(y)
        self.recognizer = create_recognizer(s)

        self.labels, self.db_embs = [], None
        self.recording = False
        self.writer    = None     # cv2.VideoWriter (special3)

        self.timer = QTimer()
        self.timer.timeout.connect(self._update_frame)
        self.timer.start(30)

    # ── helpers ─────────────────────────────────────────────────────────────

    def reload_db(self):
        """Refresh embeddings from disk before starting a new session."""
        self.labels, self.db_embs = load_db()

    def get_camera_source(self):
        return self.current_source

    def update_camera_source(self, source, validate=True):
        new_source = source.strip()
        if not new_source:
            raise ValueError("Camera source cannot be empty.")

        if validate:
            ok, error = validate_camera_source(new_source)
            if not ok:
                raise ValueError(error)

        old_stream = self.stream
        self.current_source = new_source
        self.setText("Switching to new camera source …")
        self.stream = RTSPVideoStream(new_source)
        if old_stream is not None:
            old_stream.stop()

    def clear_camera_source(self, message="No camera connected."):
        old_stream = self.stream
        self.stream = None
        self.current_source = ""
        self.setText(message)
        if old_stream is not None:
            old_stream.stop()

    # ── session control ──────────────────────────────────────────────────────

    def start_attendance(self):
        if self.recording:
            return
        if self.stream is None:
            QMessageBox.warning(self, "Error", "Connect a working camera source first.")
            return

        self.reload_db()
        if not self.labels or self.db_embs is None:
            QMessageBox.warning(self, "Error", "Enroll Student First.")
            return

        attendance.reset()
        attendance.session_id = timestamp_tag()
        attendance.start_time = time.time()
        attendance.all_users  = list(self.labels)   # full roster (special3)

        os.makedirs("recordings", exist_ok=True)
        self.writer = cv2.VideoWriter(             # video recording (special3)
            f"recordings/{attendance.session_id}.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480)
        )
        self.recording = True

    def stop_attendance(self):
        if not self.recording:
            return
        self.recording = False

        if self.writer:
            self.writer.release()
            self.writer = None

        # Present = seen at start AND end (special3 logic kept intact)
        rows = []
        for name in attendance.all_users:
            present = (
                attendance.seen_first.get(name, False)
                and attendance.seen_last.get(name, False)
            )
            rows.append({
                "name":       name,
                "first_seen": attendance.seen_first.get(name, False),
                "mid_seen":   attendance.seen_mid.get(name, False),   # new.py col
                "last_seen":  attendance.seen_last.get(name, False),
                "status":     "Present" if present else "Absent",
            })

        os.makedirs("sessions", exist_ok=True)
        csv_path = f"sessions/{attendance.session_id}.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        send_csv_email(csv_path, attendance.session_id)

    # ── frame loop ───────────────────────────────────────────────────────────

    def _update_frame(self):
        if self.stream is None:
            return
        frame = self.stream.read()
        if frame is None:
            return

        display = cv2.resize(frame, (640, 480))

        if self.recording and attendance.start_time is not None:
            elapsed = time.time() - attendance.start_time
            ratio   = elapsed / SESSION_MAX_S

            # Auto-stop (special3)
            if elapsed >= SESSION_MAX_S:
                self.stop_attendance()
                return

            # Face detection
            self.detector.setInputSize((640, 480))
            res   = self.detector.detect(display)
            faces = res[1] if res is not None else None

            if faces is not None:
                for f in faces:
                    aligned = self.recognizer.alignCrop(display, f)
                    emb     = self.recognizer.feature(aligned).reshape(-1)
                    emb    /= np.linalg.norm(emb) + 1e-8

                    name, _ = best_match(
                        emb, self.db_embs, self.labels, MATCH_THRESHOLD
                    )

                    # 3-window marking (new.py ratios)
                    if name != "Unknown":
                        if ratio <= FIRST_END_RATIO:
                            attendance.seen_first[name] = True
                        if MID_START_RATIO <= ratio <= MID_END_RATIO:
                            attendance.seen_mid[name]   = True
                        if ratio >= LAST_START_RATIO:
                            attendance.seen_last[name]  = True

                    x, y, w, h = f[:4].astype(int)
                    cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(display, name, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Periodic snapshot (special3)
            if elapsed - attendance.last_snapshot_time >= SNAPSHOT_EVERY_S:
                os.makedirs("snapshots", exist_ok=True)
                cv2.imwrite(
                    f"snapshots/{attendance.session_id}_{int(elapsed)}.jpg",
                    display
                )
                attendance.last_snapshot_time = elapsed

            # Write video frame (special3)
            if self.writer:
                self.writer.write(display)

            # Analytics data point (special3)
            present_count = sum(
                1 for n in attendance.all_users
                if attendance.seen_first.get(n, False)
            )
            attendance.analytics_time.append(elapsed)
            attendance.analytics_present.append(present_count)

        # Render to Qt label
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, 640, 480, 3 * 640, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(img))

    # ── cleanup (new.py closeEvent hook) ────────────────────────────────────

    def release(self):
        self.timer.stop()
        if self.stream is not None:
            self.stream.stop()
        if self.writer:
            self.writer.release()

# =============================================================================
#  REGISTRATION MODE  (special3 layout + new.py PID map save)
# =============================================================================

class RegistrationMode(QWidget):
    def __init__(self):
        super().__init__()

        self.camera = CameraView()
        self.capture_running = False

        self.name  = QLineEdit()
        self.name.setPlaceholderText("Enter full name")
        self.pid   = QLineEdit()
        self.pid.setPlaceholderText("Enter PID / roll number")
        self.count = QSpinBox()
        self.count.setRange(5, 100)
        self.count.setValue(20)
        self.count.setSuffix(" images")
        self.count.valueChanged.connect(self.update_capture_feedback)

        self.selected_count_label = QLabel()
        self.selected_count_label.setObjectName("SectionHint")

        self.capture_status = QLabel()
        self.capture_status.setObjectName("SectionHint")

        self.capture_progress = QProgressBar()
        self.capture_progress.setRange(0, self.count.value())
        self.capture_progress.setValue(0)
        self.capture_progress.setFormat("%v / %m images")
        self.capture_progress.setTextVisible(True)

        # QGroupBox layout (special3)
        form_box    = QGroupBox("Registration Controls")
        form_layout = QVBoxLayout()
        form_layout.setSpacing(10)
        form_layout.setAlignment(Qt.AlignTop)
        form_layout.addWidget(QLabel("Create or retrain the face dataset for a student."))

        form_layout.addWidget(QLabel("Name"))
        form_layout.addWidget(self.name)
        form_layout.addWidget(QLabel("PID"))
        form_layout.addWidget(self.pid)
        form_layout.addWidget(QLabel("Images Count"))
        form_layout.addWidget(self.count)
        form_layout.addWidget(self.selected_count_label)
        form_layout.addWidget(self.capture_status)
        form_layout.addWidget(self.capture_progress)

        btn_cap = QPushButton("Capture")
        btn_trn = QPushButton("Train")
        btn_del = QPushButton("Delete All")
        self.btn_cap = btn_cap
        self.btn_trn = btn_trn
        self.btn_del = btn_del
        btn_cap.setObjectName("PrimaryButton")
        btn_del.setObjectName("DangerButton")
        btn_cap.clicked.connect(self.capture)
        btn_trn.clicked.connect(self.train)
        btn_del.clicked.connect(self.delete_all)

        form_layout.addWidget(btn_cap)
        form_layout.addWidget(btn_trn)
        form_layout.addWidget(btn_del)
        form_layout.addStretch()
        form_box.setLayout(form_layout)
        form_box.setMinimumWidth(320)

        title = QLabel("Registration")
        title.setObjectName("SectionTitle")
        hint = QLabel("Capture sample images, update embeddings, and manage the registration dataset.")
        hint.setObjectName("SectionHint")

        video_panel = QFrame()
        video_panel.setObjectName("VideoFrame")
        video_layout = QVBoxLayout(video_panel)
        video_layout.setContentsMargins(16, 16, 16, 16)
        video_layout.setSpacing(10)
        video_layout.addWidget(QLabel("Live Preview"))
        video_layout.addWidget(self.camera, alignment=Qt.AlignCenter)

        right_panel = QFrame()
        right_panel.setObjectName("PageCard")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(20, 20, 20, 20)
        right_layout.setSpacing(8)
        right_layout.addWidget(title)
        right_layout.addWidget(hint)
        right_layout.addSpacing(4)
        right_layout.addWidget(form_box)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)
        layout.addWidget(video_panel, 2)
        layout.addWidget(right_panel, 1)

        self.update_capture_feedback()

    # ────────────────────────────────────────────────────────────────────────

    def update_capture_feedback(self):
        total = self.count.value()
        self.selected_count_label.setText(f"Selected: {total} images")
        if not self.capture_running:
            self.capture_status.setText(f"Ready to capture {total} images.")
            self.capture_progress.setRange(0, total)
            self.capture_progress.setValue(0)

    def set_registration_controls_enabled(self, enabled):
        self.name.setEnabled(enabled)
        self.pid.setEnabled(enabled)
        self.count.setEnabled(enabled)
        self.btn_cap.setEnabled(enabled)
        self.btn_trn.setEnabled(enabled)
        self.btn_del.setEnabled(enabled)

    def capture(self):
        name = self.name.text().strip()
        pid  = self.pid.text().strip()
        if not name or not pid:
            QMessageBox.warning(self, "Error", "Name and PID required.")
            return

        folder = f"data/dataset/{pid}_{name}"
        os.makedirs(folder, exist_ok=True)

        ids       = read_ids()          # save PID map (new.py)
        ids[name] = pid
        write_ids(ids)

        total = self.count.value()
        self.capture_running = True
        self.capture_progress.setRange(0, total)
        self.capture_progress.setValue(0)
        self.capture_status.setText(f"Starting capture: 0 of {total} images saved.")
        self.set_registration_controls_enabled(False)
        QApplication.processEvents()

        saved = 0
        try:
            for i in range(total):
                frame = self.camera.stream.read()
                if frame is not None:
                    cv2.imwrite(f"{folder}/{i}.jpg", frame)
                    saved += 1
                    self.capture_progress.setValue(saved)
                    self.capture_status.setText(
                        f"Capturing image {saved} of {total}..."
                    )
                    QApplication.processEvents()
                    time.sleep(0.3)
        finally:
            self.capture_running = False
            self.set_registration_controls_enabled(True)
            self.capture_progress.setValue(saved)
            if saved == total:
                self.capture_status.setText(
                    f"Capture complete: {saved} of {total} images saved."
                )
            else:
                self.capture_status.setText(
                    f"Capture finished: {saved} of {total} images saved."
                )
            QApplication.processEvents()

        QMessageBox.information(
            self, "Done",
            f"Captured {saved} images for {name}."
        )

    def train(self):
        labels, embs = [], []
        y, s = ensure_models()
        d    = create_detector(y)
        r    = create_recognizer(s)

        for folder in os.listdir("data/dataset"):
            path = os.path.join("data/dataset", folder)
            if not os.path.isdir(path):
                continue
            name = folder.split("_", 1)[1]

            feats = []
            for imgf in os.listdir(path):
                img = cv2.imread(os.path.join(path, imgf))
                if img is None:
                    continue
                h, w = img.shape[:2]
                d.setInputSize((w, h))
                res   = d.detect(img)
                faces = res[1] if res else None
                if faces is None:
                    continue
                face = faces[np.argmax(faces[:, 14])]
                a    = r.alignCrop(img, face)
                e    = r.feature(a).reshape(-1)
                e   /= np.linalg.norm(e) + 1e-8
                feats.append(e)

            if len(feats) >= 5:
                m  = np.mean(feats, 0)
                m /= np.linalg.norm(m) + 1e-8
                labels.append(name)
                embs.append(m)

        if embs:
            save_db(labels, np.vstack(embs))
            QMessageBox.information(
                self, "Done",
                f"Training complete — {len(labels)} person(s)."
            )
        else:
            QMessageBox.warning(
                self, "Error",
                "No usable faces found. Check dataset images."
            )

    def delete_all(self):
        if self.capture_running:
            QMessageBox.warning(
                self,
                "Reset Blocked",
                "Wait for the current capture to finish before deleting users."
            )
            return

        main_window = self.window()
        attendance_view = getattr(main_window, "cam", None)
        if attendance_view is not None and attendance_view.recording:
            QMessageBox.warning(
                self,
                "Reset Blocked",
                "Stop the active attendance session before deleting users."
            )
            return

        choice = QMessageBox.question(
            self,
            "Delete Registered Users",
            "This will permanently delete:\n"
            "• captured dataset images\n"
            "• saved PID mappings\n"
            "• trained embedding files\n\n"
            "Attendance history in recordings, sessions, and snapshots will be kept.\n\n"
            "Do you want to continue?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if choice != QMessageBox.Yes:
            return

        failures = []

        def remove_tree_contents(root_path):
            if not os.path.exists(root_path):
                return
            for root, dirs, files in os.walk(root_path, topdown=False):
                for name in files:
                    path = os.path.join(root, name)
                    try:
                        os.remove(path)
                    except Exception as exc:
                        failures.append(f"{path}: {exc}")
                for name in dirs:
                    path = os.path.join(root, name)
                    try:
                        os.rmdir(path)
                    except Exception as exc:
                        failures.append(f"{path}: {exc}")

        remove_tree_contents("data")

        for path in (
            "embeddings/db_labels.json",
            "embeddings/db_embeddings.npy",
            "temp_graph.png",
        ):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as exc:
                    failures.append(f"{path}: {exc}")

        os.makedirs("data/dataset", exist_ok=True)
        os.makedirs("embeddings", exist_ok=True)

        self.camera.labels = []
        self.camera.db_embs = None

        if attendance_view is not None:
            attendance_view.labels = []
            attendance_view.db_embs = None
            attendance_view.recording = False
            if attendance_view.writer:
                attendance_view.writer.release()
                attendance_view.writer = None

        attendance.reset()
        self.name.clear()
        self.pid.clear()
        self.capture_running = False
        self.update_capture_feedback()

        if failures:
            QMessageBox.warning(
                self,
                "Delete Completed With Issues",
                "Registered users were cleared, but some files could not be removed:\n\n"
                + "\n".join(failures[:10])
            )
            return

        QMessageBox.information(
            self,
            "Delete Complete",
            "Registered users, PID mappings, and embeddings were deleted.\n"
            "Attendance history was kept."
        )

# =============================================================================
#  ANALYTICS MODE  (special3: QTableWidget + matplotlib graph, extended cols)
# =============================================================================

class AnalyticsMode(QWidget):
    def __init__(self):
        super().__init__()

        self.percent = QLabel("Class Attendance: 0%")
        self.percent.setObjectName("MetricLabel")

        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["Name", "Status", "F / M / L", "%"])
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)

        self.graph = QLabel()
        self.graph.setObjectName("GraphPanel")
        self.graph.setAlignment(Qt.AlignCenter)
        self.graph.setMinimumHeight(220)

        title = QLabel("Analytics")
        title.setObjectName("SectionTitle")
        hint = QLabel("Live attendance summary across first, middle, and last checkpoints.")
        hint.setObjectName("SectionHint")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)
        layout.addWidget(title)
        layout.addWidget(hint)
        layout.addWidget(self.percent)
        layout.addWidget(self.table)
        layout.addWidget(self.graph)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(1000)

    def update(self):
        users = attendance.all_users
        self.table.setRowCount(len(users))
        present = 0

        for i, n in enumerate(users):
            first = attendance.seen_first.get(n, False)
            mid   = attendance.seen_mid.get(n, False)
            last  = attendance.seen_last.get(n, False)

            if first and last:
                status = "Present"; perc = 100; present += 1
            elif first or mid:
                status = "Partial"; perc = 50
            else:
                status = "Absent";  perc = 0

            windows = f"{'F' if first else '-'}  {'M' if mid else '-'}  {'L' if last else '-'}"

            self.table.setItem(i, 0, QTableWidgetItem(n))
            self.table.setItem(i, 1, QTableWidgetItem(status))
            self.table.setItem(i, 2, QTableWidgetItem(windows))
            self.table.setItem(i, 3, QTableWidgetItem(f"{perc}%"))

        total     = len(users)
        class_pct = (present / total * 100) if total else 0
        self.percent.setText(f"Class Attendance: {class_pct:.1f}%")

        # Matplotlib graph (special3)
        if attendance.analytics_time:
            plt.figure(figsize=(4, 2))
            plt.plot(attendance.analytics_time, attendance.analytics_present)
            plt.tight_layout()
            path = "temp_graph.png"
            plt.savefig(path)
            plt.close()
            self.graph.setPixmap(QPixmap(path))


class CameraSourceDialog(QDialog):
    def __init__(self, current_source, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Camera Source")
        self.setModal(True)
        self.resize(760, 180)

        title = QLabel("RTSP Camera Source")
        title.setObjectName("SectionTitle")
        hint = QLabel("Update the active RTSP URL. The app will reconnect without restarting.")
        hint.setObjectName("SectionHint")

        self.source_input = QLineEdit(current_source)
        self.source_input.setObjectName("CameraSourceInput")
        self.source_input.setPlaceholderText("rtsp://user:password@ip-address/path")

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel,
            Qt.Horizontal,
            self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)
        layout.addWidget(title)
        layout.addWidget(hint)
        layout.addWidget(self.source_input)
        layout.addWidget(buttons)

    def camera_source(self):
        return self.source_input.text().strip()

# =============================================================================
#  MAIN WINDOW  (special3 layout + new.py closeEvent)
# =============================================================================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Attendance — Raspberry Pi RTSP")
        self.resize(1360, 860)
        self.setMinimumSize(1180, 760)

        initial_source = load_camera_source()
        ok, initial_error = validate_camera_source(initial_source)
        if ok:
            active_source = initial_source
        else:
            fallback_ok, fallback_error = validate_camera_source(CAM_SOURCE)
            if fallback_ok:
                active_source = CAM_SOURCE
                save_camera_source(active_source)
            else:
                active_source = ""
                self.startup_camera_error = (
                    "No working camera source was available.\n\n"
                    f"Saved source: {initial_error}\n"
                    f"Default source: {fallback_error}\n\n"
                    "Use the Camera Source button to enter a working RTSP URL."
                )
        if active_source:
            self.startup_camera_error = ""

        self.stack = QStackedWidget()

        self.reg = RegistrationMode()
        self.cam = CameraView()
        self.ana = AnalyticsMode()
        if active_source:
            self.reg.camera.update_camera_source(active_source, validate=False)
            self.cam.update_camera_source(active_source, validate=False)
        else:
            self.reg.camera.clear_camera_source("No working camera source. Use Camera Source to connect.")
            self.cam.clear_camera_source("No working camera source. Use Camera Source to connect.")

        # Attendance tab (special3 layout)
        att  = QWidget()
        lay  = QHBoxLayout(att)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(18)

        side_card = QFrame()
        side_card.setObjectName("PageCard")
        side = QVBoxLayout(side_card)
        side.setContentsMargins(20, 20, 20, 20)
        side.setSpacing(10)

        att_title = QLabel("Attendance Session")
        att_title.setObjectName("SectionTitle")
        att_hint = QLabel("Monitor the live stream and control the active session.")
        att_hint.setObjectName("SectionHint")

        self.att_status = QLabel()
        self.att_status.setObjectName("SectionHint")
        self.att_start_btn = QPushButton("Start Attendance")
        self.att_stop_btn = QPushButton("Stop Attendance")
        self.att_start_btn.setObjectName("PrimaryButton")
        self.att_stop_btn.setObjectName("DangerButton")
        self.att_start_btn.clicked.connect(self.handle_start_attendance)
        self.att_stop_btn.clicked.connect(self.handle_stop_attendance)
        side.addWidget(att_title)
        side.addWidget(att_hint)
        side.addWidget(self.att_status)
        side.addSpacing(8)
        side.addWidget(self.att_start_btn)
        side.addWidget(self.att_stop_btn)
        side.addStretch()

        video_panel = QFrame()
        video_panel.setObjectName("VideoFrame")
        video_layout = QVBoxLayout(video_panel)
        video_layout.setContentsMargins(16, 16, 16, 16)
        video_layout.setSpacing(10)
        video_layout.addWidget(QLabel("Live Attendance Feed"))
        video_layout.addWidget(self.cam, alignment=Qt.AlignCenter)

        lay.addWidget(video_panel, 2)
        lay.addWidget(side_card, 1)

        self.stack.addWidget(self.reg)   # 0
        self.stack.addWidget(att)        # 1
        self.stack.addWidget(self.ana)   # 2

        nav = QHBoxLayout()
        nav.setSpacing(10)
        for i, t in enumerate(["Registration", "Attendance", "Analytics"]):
            b = QPushButton(t)
            b.setObjectName("NavButton")
            b.clicked.connect(lambda _, x=i: self.stack.setCurrentIndex(x))
            nav.addWidget(b)
        nav.addStretch()

        header_title = QLabel("Face Attendance Dashboard")
        header_title.setObjectName("SectionTitle")
        header_hint = QLabel("Raspberry Pi RTSP monitoring with registration, attendance, and analytics views.")
        header_hint.setObjectName("SectionHint")
        self.camera_info = QLabel()
        self.camera_info.setObjectName("SectionHint")
        self.camera_btn = QPushButton("Camera Source")
        self.camera_btn.setObjectName("UtilityButton")
        self.camera_btn.clicked.connect(self.edit_camera_source)
        self.refresh_camera_info()

        header_left = QVBoxLayout()
        header_left.setSpacing(4)
        header_left.addWidget(header_title)
        header_left.addWidget(header_hint)

        header_right = QVBoxLayout()
        header_right.setSpacing(8)
        header_right.setAlignment(Qt.AlignTop | Qt.AlignRight)
        header_right.addWidget(self.camera_info, alignment=Qt.AlignRight)
        header_right.addWidget(self.camera_btn, alignment=Qt.AlignRight)

        header = QHBoxLayout()
        header.setSpacing(16)
        header.addLayout(header_left, 1)
        header.addLayout(header_right)

        root = QFrame()
        root.setObjectName("PageCard")
        v    = QVBoxLayout(root)
        v.setContentsMargins(22, 22, 22, 22)
        v.setSpacing(16)
        v.addLayout(header)
        v.addLayout(nav)
        v.addWidget(self.stack)
        self.setCentralWidget(root)
        self.attendance_ui_timer = QTimer(self)
        self.attendance_ui_timer.timeout.connect(self.refresh_attendance_controls)
        self.attendance_ui_timer.start(1000)
        self.refresh_attendance_controls()
        if self.startup_camera_error:
            QTimer.singleShot(0, self.show_startup_camera_error)

    def closeEvent(self, event):        # new.py — proper stream teardown
        self.reg.camera.release()
        self.cam.release()
        event.accept()

    def refresh_camera_info(self):
        source = self.cam.get_camera_source()
        self.camera_info.setText(
            camera_source_label(source) if source else "No active camera source"
        )

    def show_startup_camera_error(self):
        QMessageBox.warning(self, "Camera Not Connected", self.startup_camera_error)

    def handle_start_attendance(self):
        self.cam.start_attendance()
        self.refresh_attendance_controls()

    def handle_stop_attendance(self):
        if self.cam.recording:
            choice = QMessageBox.question(
                self,
                "Stop Attendance",
                "Are you sure you want to stop the current attendance session?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if choice != QMessageBox.Yes:
                return
        self.cam.stop_attendance()
        self.refresh_attendance_controls()

    def refresh_attendance_controls(self):
        running = self.cam.recording
        self.att_start_btn.setEnabled(not running)
        self.att_stop_btn.setEnabled(running)
        self.att_start_btn.setText("Live Attendance" if running else "Start Attendance")
        self.att_stop_btn.setText("Stop and Save" if running else "Stop Attendance")

        if running and attendance.start_time is not None:
            elapsed = max(0, int(time.time() - attendance.start_time))
            remaining = max(0, int(SESSION_MAX_S - elapsed))
            self.att_status.setText(
                f"Status: Running\n"
                f"Session length: {SESSION_MAX_S // 60} min\n"
                f"Elapsed: {elapsed // 60:02d}:{elapsed % 60:02d}\n"
                f"Remaining: {remaining // 60:02d}:{remaining % 60:02d}"
            )
        else:
            self.att_status.setText(
                f"Status: Idle\n"
                f"Session length: {SESSION_MAX_S // 60} min\n"
                "Press Start Attendance to begin a new session."
            )

    def edit_camera_source(self):
        dialog = CameraSourceDialog(self.cam.get_camera_source(), self)
        if dialog.exec() != QDialog.Accepted:
            return

        new_source = dialog.camera_source()
        if not new_source:
            QMessageBox.warning(self, "Invalid Source", "Camera source cannot be empty.")
            return

        try:
            ok, error = validate_camera_source(new_source)
            if not ok:
                QMessageBox.warning(self, "Camera Update Failed", error)
                return

            self.reg.camera.update_camera_source(new_source, validate=False)
            self.cam.update_camera_source(new_source, validate=False)
            save_camera_source(new_source)
            self.refresh_camera_info()
            self.refresh_attendance_controls()
            QMessageBox.information(
                self,
                "Camera Updated",
                "Camera source updated. The live feed will reconnect using the new RTSP URL."
            )
        except Exception as exc:
            QMessageBox.critical(self, "Camera Update Failed", str(exc))

# =============================================================================
#  ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
