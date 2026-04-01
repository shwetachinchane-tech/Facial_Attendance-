import os
import json
import time
import cv2
import numpy as np
import pandas as pd

import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

from utils import (
    ensure_models, create_detector, create_recognizer,
    save_db, load_db, best_match,
    read_ids, write_ids, read_roster, timestamp_tag
)

# Change this if you later use RTSP camera:
# CAM_SOURCE = "rtsp://user:pass@ip:554/stream"
CAM_SOURCE = "rtsp://admin:L2FA3F7B@192.168.101.12:554/cam/realmonitor?channel=1&subtype=1"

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
        self.roster = read_roster()  # optional; else fallback to labels/id_map

        # Camera
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
        self.cap = cv2.VideoCapture(CAM_SOURCE, cv2.CAP_FFMPEG)

        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera source.")
            self.root.destroy()
            return

        self.W, self.H = 640, 480
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.H)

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
        self.capture_interval = 0.5  # seconds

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

        # UI
        self.build_ui()

        # Start loop
        self.update_frame()

    # -------------------------------------------------
    # UI
    # -------------------------------------------------

    def build_ui(self):
        # Left: video
        self.video_label = tk.Label(self.root)
        self.video_label.grid(row=0, column=0, rowspan=8, padx=10, pady=10)

        # Right: controls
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

        # Buttons
        btn_capture = ttk.Button(frm, text="Capture Dataset", command=self.start_enroll)
        btn_capture.grid(row=4, column=0, pady=4, sticky="ew")

        btn_train = ttk.Button(frm, text="Train / Update Embeddings", command=self.train_embeddings)
        btn_train.grid(row=4, column=1, pady=4, sticky="ew")

        btn_start_att = ttk.Button(frm, text="Start Attendance", command=self.start_attendance)
        btn_start_att.grid(row=5, column=0, pady=4, sticky="ew")

        btn_stop_att = ttk.Button(frm, text="Stop & Save Attendance", command=self.stop_attendance)
        btn_stop_att.grid(row=5, column=1, pady=4, sticky="ew")

        btn_reset = ttk.Button(frm, text="RESET (Delete All Users)", command=self.reset_all)
        btn_reset.grid(row=6, column=0, columnspan=2, pady=10, sticky="ew")

        btn_quit = ttk.Button(frm, text="Quit", command=self.on_close)
        btn_quit.grid(row=7, column=0, columnspan=2, pady=10, sticky="ew")

    # -------------------------------------------------
    # Enrollment
    # -------------------------------------------------

    def start_enroll(self):
        if self.attendance_active:
            messagebox.showwarning("Busy", "Stop attendance before capturing new dataset.")
            return

        name = self.entry_name.get().strip()
        pid = self.entry_pid.get().strip()
        count_str = self.entry_count.get().strip()

        if not name or not pid:
            messagebox.showwarning("Input required", "Please enter both Name and PID.")
            return

        try:
            count = int(count_str)
            if count <= 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid number", "Images to capture must be a positive integer.")
            return

        safe_name = name.replace(" ", "_")
        folder_name = f"{pid}_{safe_name}"
        self.enroll_dir = os.path.join("data", "dataset", folder_name)
        os.makedirs(self.enroll_dir, exist_ok=True)

        # update ids.json
        ids = read_ids()
        ids[name] = pid
        write_ids(ids)
        self.id_map = ids  # refresh in memory

        # prepare capture state
        existing = [f for f in os.listdir(self.enroll_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        self.enroll_index = len(existing)
        self.enroll_target = count
        self.enroll_remaining = count
        self.enroll_prefix = folder_name
        self.last_capture_time = 0.0
        self.enroll_active = True

        self.status_label.config(
            text=f"Status: Capturing {count} images for {pid} - {name}",
            foreground="green"
        )

    # -------------------------------------------------
    # Training (build embeddings)
    # -------------------------------------------------

    def train_embeddings(self):
        self.status_label.config(text="Status: Training embeddings...", foreground="purple")
        self.root.update_idletasks()

        dataset_root = "data/dataset"
        subdirs = [os.path.join(dataset_root, d) for d in os.listdir(dataset_root)
                   if os.path.isdir(os.path.join(dataset_root, d))]
        labels = []
        embs_list = []

        for pdir in subdirs:
            folder = os.path.basename(pdir)
            if "_" in folder:
                pid, raw_name = folder.split("_", 1)
                name = raw_name.replace("_", " ")
            else:
                name = folder

            images = [os.path.join(pdir, f) for f in os.listdir(pdir)
                      if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            if not images:
                continue

            person_embs = []
            for img_path in images:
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
                # highest score
                idx = int(np.argmax(faces[:, 14]))
                face = faces[idx]
                aligned = self.recognizer.alignCrop(img, face)
                emb = self.recognizer.feature(aligned).reshape(-1)
                emb = emb / (np.linalg.norm(emb) + 1e-8)
                person_embs.append(emb)

            if len(person_embs) >= 5:
                mean_emb = np.mean(np.vstack(person_embs), axis=0)
                mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
                labels.append(name)
                embs_list.append(mean_emb)
                print(f"[OK] {name}: {len(person_embs)} faces -> centroid")
            else:
                print(f"[SKIP] {name}: only {len(person_embs)} usable faces")

        if not embs_list:
            self.status_label.config(text="Status: Training failed (no data).", foreground="red")
            messagebox.showerror("Training", "No embeddings created. Capture more images.")
            return

        embs = np.vstack(embs_list)
        save_db(labels, embs)
        self.labels, self.db_embs = labels, embs

        self.status_label.config(text="Status: Training completed.", foreground="green")
        messagebox.showinfo("Training", "Embedding database updated successfully.")

    # -------------------------------------------------
    # Attendance: start/stop & saving
    # -------------------------------------------------

    def start_attendance(self):
        if self.enroll_active:
            messagebox.showwarning("Busy", "Wait for enrollment capture to finish before starting attendance.")
            return

        if self.db_embs is None or len(self.labels) == 0:
            messagebox.showwarning("No DB", "Train embeddings before starting attendance.")
            return

        if self.attendance_active:
            messagebox.showinfo("Info", "Attendance already running.")
            return
        self.mid_seen = {}

        self.attendance_active = True
        self.session_start_time = time.time()
        self.session_id = timestamp_tag()
        self.first_seen = {}
        self.last_seen = {}
        self.part_index = 1
        self.part_start_time = time.time()

        # create writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        rec_name = f"recordings/session_{self.session_id}_part{self.part_index}.mp4"
        self.writer = cv2.VideoWriter(rec_name, fourcc, self.fps, (self.W, self.H))
        print(f"[Recording] Started: {rec_name}")

        self.status_label.config(
            text="Status: Attendance running...",
            foreground="green"
        )

    def stop_attendance(self):
        if not self.attendance_active:
            messagebox.showinfo("Info", "Attendance is not running.")
            return

        self.attendance_active = False
        end_time = time.time()
        total_duration = end_time - self.session_start_time

        # close writer
        if self.writer is not None:
            self.writer.release()
            self.writer = None

        # dual 10-min rule
        T = total_duration
        first_window = 600.0          # first 10 minutes
        last_window_threshold = T - 600.0  # last 10 minutes start

        # determine roster to use
        if self.roster:
            people_list = self.roster
        else:
            # union of DB labels + known IDs
            people_list = sorted(set(self.labels) | set(self.id_map.keys()))

        rows = []
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")

        for person in people_list:
            fs = self.first_seen.get(person)
            ls = self.last_seen.get(person)

            if fs is not None and ls is not None and T >= 1200:  # at least 20 min session
                if fs <= first_window and ls >= last_window_threshold:
                    status = "Present"
                else:
                    status = "Absent"
            else:
                status = "Absent"

            pid = self.id_map.get(person, "UNK")

            rows.append({
                "timestamp": ts_str,
                "session_id": self.session_id,
                "id": pid,
                "name": person,
                "first_seen_sec": fs if fs is not None else 0,
                "last_seen_sec": ls if ls is not None else 0,
                "total_duration_sec": round(T, 2),
                "status": status
            })

        os.makedirs("sessions", exist_ok=True)
        csv_path = os.path.join("sessions", f"attendance_{self.session_id}.csv")
        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False, encoding="utf-8")

        self.status_label.config(
            text=f"Status: Attendance stopped. Saved {csv_path}",
            foreground="blue"
        )
        messagebox.showinfo("Attendance Saved", f"Attendance saved to:\n{csv_path}")

    # -------------------------------------------------
    # Reset
    # -------------------------------------------------

    def reset_all(self):
        answer = messagebox.askyesno(
            "Confirm Reset",
            "This will DELETE ALL registered users, IDs, and embeddings.\n\n"
            "Are you sure?"
        )
        if not answer:
            return

        if self.attendance_active:
            messagebox.showwarning("Busy", "Stop attendance before resetting.")
            return
        if self.enroll_active:
            messagebox.showwarning("Busy", "Wait for enrollment to finish before resetting.")
            return

        # Clear dataset
        try:
            dataset_dir = "data/dataset"
            if os.path.exists(dataset_dir):
                for folder in os.listdir(dataset_dir):
                    path = os.path.join(dataset_dir, folder)
                    if os.path.isdir(path):
                        for root, dirs, files in os.walk(path, topdown=False):
                            for f in files:
                                os.remove(os.path.join(root, f))
                            for d in dirs:
                                os.rmdir(os.path.join(root, d))
                        os.rmdir(path)
        except Exception as e:
            messagebox.showerror("Error", f"Could not clear dataset folders.\n{e}")
            return

        # Delete ids.json
        try:
            ids_path = "data/ids.json"
            if os.path.exists(ids_path):
                os.remove(ids_path)
        except Exception as e:
            messagebox.showerror("Error", f"Could not delete ids.json.\n{e}")
            return

        # Delete embeddings
        try:
            emb_dir = "embeddings"
            if os.path.exists(emb_dir):
                for f in os.listdir(emb_dir):
                    os.remove(os.path.join(emb_dir, f))
                os.rmdir(emb_dir)
        except Exception as e:
            messagebox.showerror("Error", f"Could not delete embeddings.\n{e}")
            return

        self.labels, self.db_embs = [], None
        self.id_map = {}
        self.roster = read_roster()

        self.status_label.config(text="Status: System Reset Complete.", foreground="red")
        messagebox.showinfo("Reset Complete", "All users and embeddings have been deleted.")

    # -------------------------------------------------
    # Main video loop
    # -------------------------------------------------

    def update_frame(self):
        if not self.cap or not self.cap.isOpened():
            self.root.after(50, self.update_frame)
            return

        ret, frame = self.cap.read()
        if not ret:
            self.root.after(50, self.update_frame)
            return

        self.current_frame = frame
        display = frame.copy()
        h, w = display.shape[:2]

        # Face detection shared
        self.detector.setInputSize((w, h))
        result = self.detector.detect(display)
        faces = None
        if result is not None:
            faces = result[1]

        # --- Enrollment capture ---
        if self.enroll_active and self.enroll_remaining > 0:
            if faces is not None and len(faces) == 1:
                now = time.time()
                if now - self.last_capture_time >= self.capture_interval:
                    filename = os.path.join(
                        self.enroll_dir,
                        f"{self.enroll_prefix}_{self.enroll_index:03d}.jpg"
                    )
                    cv2.imwrite(filename, self.current_frame)
                    self.enroll_index += 1
                    self.enroll_remaining -= 1
                    self.last_capture_time = now
                    self.status_label.config(
                        text=f"Status: Captured {self.enroll_target - self.enroll_remaining}/{self.enroll_target}",
                        foreground="green"
                    )
                    if self.enroll_remaining <= 0:
                        self.enroll_active = False
                        self.status_label.config(
                            text="Status: Capture complete. Train embeddings next.",
                            foreground="blue"
                        )
                        messagebox.showinfo("Capture Complete", "Finished capturing images for this person.")
            else:
                # Show hint
                cv2.putText(
                    display,
                    "Show exactly ONE face to capture",
                    (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

        # --- Draw faces & handle attendance ---
        if faces is not None:
            for f in faces:
                x, y, ww, hh = f[:4].astype(int)
                cv2.rectangle(display, (x, y), (x+ww, y+hh), (0, 255, 0), 2)

                label_text = ""
                if self.attendance_active and self.db_embs is not None and len(self.labels) > 0:
                    aligned = self.recognizer.alignCrop(self.current_frame, f)
                    emb = self.recognizer.feature(aligned).reshape(-1)
                    emb = emb / (np.linalg.norm(emb) + 1e-8)
                    name, score = best_match(emb, self.db_embs, self.labels, threshold=0.5)

                    elapsed = time.time() - self.session_start_time


                    pid = self.id_map.get(name, "UNK") if name != "Unknown" else "UNK"
                    label_text = f"{pid} - {name} ({score:.2f})"
                else:
                    label_text = ""

                if label_text:
                    cv2.putText(
                        display,
                        label_text,
                        (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

        # --- Attendance overlays + recording ---
        if self.attendance_active:
            elapsed = time.time() - self.session_start_time
            cv2.putText(
                display,
                f"Session: {int(elapsed)}s",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )
            # count recognized people (ever seen)
            present_count = len(self.first_seen)
            cv2.putText(
                display,
                f"Seen so far: {present_count}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # write video
            if self.writer is not None:
                self.writer.write(display)

            # split every 1 hour
            if time.time() - self.part_start_time >= 3600:
                if self.writer is not None:
                    self.writer.release()
                self.part_index += 1
                self.part_start_time = time.time()
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                rec_name = f"recordings/session_{self.session_id}_part{self.part_index}.mp4"
                self.writer = cv2.VideoWriter(rec_name, fourcc, self.fps, (self.W, self.H))
                print(f"[Recording] Started new part: {rec_name}")

        # --- Enrollment overlay text ---
        if self.enroll_active:
            cv2.putText(
                display,
                f"Capturing: {self.enroll_target - self.enroll_remaining}/{self.enroll_target}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        # show in Tkinter
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(30, self.update_frame)

    # -------------------------------------------------
    # Close
    # -------------------------------------------------

    def on_close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = FaceAttendanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
