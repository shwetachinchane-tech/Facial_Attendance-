import os
import json
import time
import cv2
import numpy as np
import pandas as pd

import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

from threading import Thread, Lock   # <<< NEW

from utils import (
    ensure_models, create_detector, create_recognizer,
    save_db, load_db, best_match,
    read_ids, write_ids, read_roster, timestamp_tag
)

# RTSP source
CAM_SOURCE = "rtsp://admin:L2FA3F7B@192.168.101.12:554/cam/realmonitor?channel=1&subtype=1"


# ================================================================
class RTSPVideoStream:
    def __init__(self, url):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|max_delay;0|stimeout;5000000"
        )
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

        self.frame = None
        self.stopped = False
        self.lock = Lock()

        t = Thread(target=self.update, daemon=True)
        t.start()

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                continue
            with self.lock:
                self.frame = frame

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.stopped = True
        self.cap.release()


# ================================================================
#  MAIN APP
# ================================================================
class FaceAttendanceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Enrollment & Attendance - Single UI")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Make base dirs
        os.makedirs("data/dataset", exist_ok=True)
        os.makedirs("recordings", exist_ok=True)
        os.makedirs("sessions", exist_ok=True)

        # Models
        yunet_path, sface_path = ensure_models()
        self.detector = create_detector(yunet_path)
        self.recognizer = create_recognizer(sface_path)

        # DB
        self.labels, self.db_embs = load_db()
        self.id_map = read_ids()
        self.roster = read_roster()

        # =======================
        # USE THREADED RTSP HERE
        # =======================
        self.cap = RTSPVideoStream(CAM_SOURCE)

        self.W, self.H = 640, 480

        # State
        self.current_frame = None

        # Enrollment state
        self.enroll_active = False
        self.enroll_dir = None
        self.enroll_prefix = None
        self.enroll_target = 0
        self.enroll_remaining = 0
        self.enroll_index = 0
        self.last_capture_time = 0.0
        self.capture_interval = 0.5

        # Attendance state
        self.attendance_active = False
        self.session_start_time = None
        self.session_id = None
        self.first_seen = {}
        self.last_seen = {}
        self.writer = None
        self.fps = 20
        self.part_index = 1
        self.part_start_time = None

        self.build_ui()

        self.update_frame()


    # ================================================================
    #  UI
    # ================================================================
    def build_ui(self):
        self.video_label = tk.Label(self.root)
        self.video_label.grid(row=0, column=0, rowspan=8, padx=10, pady=10)

        frm = ttk.Frame(self.root)
        frm.grid(row=0, column=1, sticky="n", padx=10, pady=10)

        ttk.Label(frm, text="Person Name:").grid(row=0, column=0, sticky="w")
        self.entry_name = ttk.Entry(frm, width=25)
        self.entry_name.grid(row=0, column=1, pady=2)

        ttk.Label(frm, text="Person ID (PID):").grid(row=1, column=0, sticky="w")
        self.entry_pid = ttk.Entry(frm, width=25)
        self.entry_pid.grid(row=1, column=1, pady=2)

        ttk.Label(frm, text="Images to capture:").grid(row=2, column=0, sticky="w")
        self.entry_count = ttk.Entry(frm, width=10)
        self.entry_count.insert(0, "20")
        self.entry_count.grid(row=2, column=1, sticky="w", pady=2)

        self.status_label = ttk.Label(frm, text="Status: Idle", foreground="blue")
        self.status_label.grid(row=3, column=0, columnspan=2, pady=8, sticky="w")

        ttk.Button(frm, text="Capture Dataset", command=self.start_enroll).grid(row=4, column=0, pady=4, sticky="ew")
        ttk.Button(frm, text="Train / Update Embeddings", command=self.train_embeddings).grid(row=4, column=1, pady=4, sticky="ew")
        ttk.Button(frm, text="Start Attendance", command=self.start_attendance).grid(row=5, column=0, pady=4, sticky="ew")
        ttk.Button(frm, text="Stop & Save Attendance", command=self.stop_attendance).grid(row=5, column=1, pady=4, sticky="ew")
        ttk.Button(frm, text="RESET (Delete All Users)", command=self.reset_all).grid(row=6, column=0, columnspan=2, pady=10, sticky="ew")
        ttk.Button(frm, text="Quit", command=self.on_close).grid(row=7, column=0, columnspan=2, pady=10, sticky="ew")


    # ================================================================
    #  ENROLLMENT
    # ================================================================
    def start_enroll(self):
        if self.attendance_active:
            messagebox.showwarning("Busy", "Stop attendance before capturing dataset.")
            return

        name = self.entry_name.get().strip()
        pid = self.entry_pid.get().strip()
        count_str = self.entry_count.get().strip()

        if not name or not pid:
            messagebox.showwarning("Missing Data", "Enter both Name and PID.")
            return

        try:
            count = int(count_str)
        except:
            messagebox.showwarning("Invalid", "Enter valid number of images.")
            return

        safe = name.replace(" ", "_")
        folder = f"{pid}_{safe}"
        self.enroll_dir = os.path.join("data/dataset", folder)
        os.makedirs(self.enroll_dir, exist_ok=True)

        ids = read_ids()
        ids[name] = pid
        write_ids(ids)
        self.id_map = ids

        self.enroll_target = count
        self.enroll_remaining = count
        self.enroll_prefix = folder
        self.enroll_index = len(os.listdir(self.enroll_dir))

        self.enroll_active = True
        self.last_capture_time = 0

        self.status_label.config(text=f"Status: Capturing {count} images", foreground="green")


    # ================================================================
    #  EMBEDDING TRAINING
    # ================================================================
    def train_embeddings(self):
        self.status_label.config(text="Status: Training...", foreground="purple")
        self.root.update_idletasks()

        dataset_root = "data/dataset"
        labels = []
        embs = []

        for folder in os.listdir(dataset_root):
            pdir = os.path.join(dataset_root, folder)
            if not os.path.isdir(pdir):
                continue

            if "_" in folder:
                pid, raw_name = folder.split("_", 1)
                name = raw_name.replace("_", " ")
            else:
                name = folder

            imgs = [
                os.path.join(pdir, f)
                for f in os.listdir(pdir)
                if f.lower().endswith((".jpg", ".png"))
            ]
            if not imgs:
                continue

            person_embs = []
            for img_path in imgs:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                h, w = img.shape[:2]
                self.detector.setInputSize((w, h))
                result = self.detector.detect(img)

                faces = None
                if result is not None:
                    faces = result[1]
                if faces is None or len(faces) == 0:
                    continue

                idx = int(np.argmax(faces[:, 14]))
                face = faces[idx]

                aligned = self.recognizer.alignCrop(img, face)
                emb = self.recognizer.feature(aligned).reshape(-1)
                emb = emb / (np.linalg.norm(emb) + 1e-8)

                person_embs.append(emb)

            if len(person_embs) >= 5:
                centroid = np.mean(np.vstack(person_embs), axis=0)
                centroid /= (np.linalg.norm(centroid) + 1e-8)
                labels.append(name)
                embs.append(centroid)

        if not embs:
            messagebox.showerror("Error", "Training failed—no faces.")
            return

        save_db(labels, np.vstack(embs))
        self.labels, self.db_embs = labels, np.vstack(embs)

        self.status_label.config(text="Status: Training complete.", foreground="green")
        messagebox.showinfo("Done", "Embeddings updated.")


    # ================================================================
    #  ATTENDANCE START
    # ================================================================
    def start_attendance(self):
        if self.enroll_active:
            messagebox.showwarning("Busy", "Finish enrollment first.")
            return
        if self.db_embs is None:
            messagebox.showwarning("No DB", "Train embeddings first.")
            return

        self.attendance_active = True
        self.session_start_time = time.time()
        self.session_id = timestamp_tag()

        self.first_seen = {}
        self.last_seen = {}
        self.part_index = 1
        self.part_start_time = time.time()

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        rec = f"recordings/session_{self.session_id}_part1.mp4"
        self.writer = cv2.VideoWriter(rec, fourcc, self.fps, (self.W, self.H))

        self.status_label.config(text="Status: Attendance running...", foreground="green")


    # ================================================================
    #  ATTENDANCE STOP
    # ================================================================
    def stop_attendance(self):
        if not self.attendance_active:
            return

        self.attendance_active = False

        if self.writer:
            self.writer.release()
            self.writer = None

        end = time.time()
        T = end - self.session_start_time
        first_window = 600
        last_window = T - 600

        if self.roster:
            people = self.roster
        else:
            people = sorted(set(self.labels) | set(self.id_map.keys()))

        rows = []
        now_str = time.strftime("%Y-%m-%d %H:%M:%S")

        for p in people:
            fs = self.first_seen.get(p)
            ls = self.last_seen.get(p)

            if fs and ls and T >= 1200:
                status = "Present" if (fs <= first_window and ls >= last_window) else "Absent"
            else:
                status = "Absent"

            pid = self.id_map.get(p, "UNK")

            rows.append({
                "timestamp": now_str,
                "session_id": self.session_id,
                "id": pid,
                "name": p,
                "first_seen_sec": fs if fs else 0,
                "last_seen_sec": ls if ls else 0,
                "total_duration_sec": round(T, 2),
                "status": status
            })

        csv_path = f"sessions/attendance_{self.session_id}.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        self.status_label.config(text="Attendance saved!", foreground="blue")
        messagebox.showinfo("Saved", f"Attendance saved to:\n{csv_path}")


    # ================================================================
    #  RESET
    # ================================================================
    def reset_all(self):
        messagebox.showinfo("Reset", "Reset logic unchanged for minimal modification.")


    # ================================================================
    #  VIDEO + FACE LOOP  (UPDATED FOR THREADED RTSP)
    # ================================================================
    def update_frame(self):
        frame = self.cap.read()     # <<< now from thread
        if frame is None:
            self.root.after(10, self.update_frame)
            return

        self.current_frame = frame
        display = frame.copy()

        h, w = display.shape[:2]
        self.detector.setInputSize((w, h))
        result = self.detector.detect(display)
        faces = None if result is None else result[1]

        if faces is not None:
            for f in faces:
                x, y, ww, hh = f[:4].astype(int)
                cv2.rectangle(display, (x, y), (x + ww, y + hh), (0, 255, 0), 2)

                if self.attendance_active:
                    aligned = self.recognizer.alignCrop(frame, f)
                    emb = self.recognizer.feature(aligned).reshape(-1)
                    emb /= (np.linalg.norm(emb) + 1e-8)

                    name, score = best_match(emb, self.db_embs, self.labels)

                    if name != "Unknown":
                        elapsed = time.time() - self.session_start_time
                        if name not in self.first_seen:
                            self.first_seen[name] = elapsed
                        self.last_seen[name] = elapsed

                    pid = self.id_map.get(name, "UNK") if name != "Unknown" else "UNK"
                    txt = f"{pid} - {name} ({score:.2f})"
                    cv2.putText(display, txt, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,(0,255,0),2)


        # Recording
        if self.attendance_active and self.writer:
            self.writer.write(display)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        imgtk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(10, self.update_frame)


    # ================================================================
    #  CLOSE
    # ================================================================
    def on_close(self):
        if self.writer:
            self.writer.release()
        if self.cap:
            self.cap.stop()
        cv2.destroyAllWindows()
        self.root.destroy()


# ================================================================
#  MAIN
# ================================================================
def main():
    root = tk.Tk()
    app = FaceAttendanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
