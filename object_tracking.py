"""
CodeAlpha Internship — Task 4: Object Detection and Tracking
Uses YOLOv8 (ultralytics) + OpenCV for real-time detection and tracking.
Requires: pip install ultralytics opencv-python Pillow
"""
 
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO
import time
 
# ── MODEL ────────────────────────────────────────────────────
# YOLOv8n downloads automatically on first run (~6MB)
MODEL_PATH = "yolov8n.pt"
 
 
class ObjectTrackerApp(tk.Tk):
    BG   = "#0f172a"
    CARD = "#1e293b"
    ACC  = "#6366f1"
    TXT  = "#e2e8f0"
    MUT  = "#94a3b8"
    RED  = "#f87171"
    GRN  = "#4ade80"
 
    def __init__(self):
        super().__init__()
        self.title("CodeAlpha — Object Detection & Tracking")
        self.geometry("960x680")
        self.resizable(True, True)
        self.configure(bg=self.BG)
 
        self.model       = None
        self.cap         = None
        self.running     = False
        self.video_path  = None
        self.frame_count = 0
        self.fps_display = 0
        self._after_id   = None
 
        self._build_ui()
        self._load_model_async()
 
    # ── UI ────────────────────────────────────────────────────
    def _build_ui(self):
        # header
        hdr = tk.Frame(self, bg=self.ACC, pady=10)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🎯  Object Detection & Tracking",
                 font=("Helvetica", 16, "bold"),
                 bg=self.ACC, fg="white").pack()
        tk.Label(hdr, text="Powered by YOLOv8 + OpenCV",
                 font=("Helvetica", 9), bg=self.ACC, fg="#c7d2fe").pack()
 
        # main area
        main = tk.Frame(self, bg=self.BG)
        main.pack(fill="both", expand=True, padx=16, pady=10)
 
        # left: video feed
        left = tk.Frame(main, bg=self.CARD)
        left.pack(side="left", fill="both", expand=True)
 
        self.video_label = tk.Label(left, bg="#000000",
                                    text="⏳  Loading YOLOv8 model…",
                                    font=("Helvetica", 13), fg=self.MUT)
        self.video_label.pack(fill="both", expand=True, padx=4, pady=4)
 
        # right: controls panel
        right = tk.Frame(main, bg=self.CARD, width=210)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)
 
        def section(label):
            tk.Label(right, text=label, font=("Helvetica", 9, "bold"),
                     bg=self.CARD, fg=self.ACC).pack(anchor="w", padx=14, pady=(14, 2))
 
        # source
        section("VIDEO SOURCE")
        self.source_var = tk.StringVar(value="webcam")
        tk.Radiobutton(right, text="📷  Webcam", variable=self.source_var,
                       value="webcam", bg=self.CARD, fg=self.TXT,
                       selectcolor=self.BG, activebackground=self.CARD,
                       font=("Helvetica", 10)).pack(anchor="w", padx=14)
        tk.Radiobutton(right, text="📁  Video File", variable=self.source_var,
                       value="file", bg=self.CARD, fg=self.TXT,
                       selectcolor=self.BG, activebackground=self.CARD,
                       font=("Helvetica", 10),
                       command=self._pick_file).pack(anchor="w", padx=14)
 
        self.file_label = tk.Label(right, text="No file selected",
                                   font=("Helvetica", 8), bg=self.CARD,
                                   fg=self.MUT, wraplength=180)
        self.file_label.pack(anchor="w", padx=14, pady=(2, 0))
 
        # confidence
        section("CONFIDENCE")
        self.conf_var = tk.DoubleVar(value=0.4)
        conf_row = tk.Frame(right, bg=self.CARD)
        conf_row.pack(fill="x", padx=14)
        self.conf_display = tk.Label(conf_row, text="40%",
                                     font=("Helvetica", 10, "bold"),
                                     bg=self.CARD, fg=self.TXT)
        self.conf_display.pack(side="right")
        tk.Scale(conf_row, from_=0.1, to=0.9, resolution=0.05,
                 orient="horizontal", variable=self.conf_var,
                 bg=self.CARD, fg=self.TXT, troughcolor=self.BG,
                 highlightthickness=0, showvalue=False,
                 command=self._update_conf).pack(side="left", fill="x", expand=True)
 
        # tracking toggle
        section("TRACKING")
        self.track_var = tk.BooleanVar(value=True)
        tk.Checkbutton(right, text="Enable tracking IDs",
                       variable=self.track_var,
                       bg=self.CARD, fg=self.TXT,
                       selectcolor=self.BG, activebackground=self.CARD,
                       font=("Helvetica", 10)).pack(anchor="w", padx=14)
 
        # stats
        section("STATS")
        self.fps_var    = tk.StringVar(value="FPS: —")
        self.obj_var    = tk.StringVar(value="Objects: —")
        self.status_var = tk.StringVar(value="Loading model…")
 
        for var in [self.fps_var, self.obj_var]:
            tk.Label(right, textvariable=var, font=("Helvetica", 10),
                     bg=self.CARD, fg=self.TXT).pack(anchor="w", padx=14, pady=1)
        tk.Label(right, textvariable=self.status_var, font=("Helvetica", 9),
                 bg=self.CARD, fg=self.MUT, wraplength=180).pack(
                     anchor="w", padx=14, pady=(4, 0))
 
        # buttons
        tk.Frame(right, bg=self.CARD).pack(fill="y", expand=True)  # spacer
 
        self.start_btn = tk.Button(right, text="▶  Start",
                                   font=("Helvetica", 11, "bold"),
                                   bg=self.GRN, fg="#0f172a",
                                   relief="flat", cursor="hand2",
                                   padx=12, pady=8, state="disabled",
                                   command=self._start)
        self.start_btn.pack(fill="x", padx=14, pady=(0, 6))
 
        self.stop_btn = tk.Button(right, text="⏹  Stop",
                                  font=("Helvetica", 11, "bold"),
                                  bg=self.RED, fg="white",
                                  relief="flat", cursor="hand2",
                                  padx=12, pady=8, state="disabled",
                                  command=self._stop)
        self.stop_btn.pack(fill="x", padx=14, pady=(0, 14))
 
        self.protocol("WM_DELETE_WINDOW", self._on_close)
 
    # ── HELPERS ───────────────────────────────────────────────
    def _update_conf(self, val):
        self.conf_display.config(text=f"{int(float(val)*100)}%")
 
    def _pick_file(self):
        path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"), ("All", "*.*")])
        if path:
            self.video_path = path
            name = path.split("/")[-1].split("\\")[-1]
            self.file_label.config(text=name)
        else:
            self.source_var.set("webcam")
 
    def _load_model_async(self):
        threading.Thread(target=self._load_model, daemon=True).start()
 
    def _load_model(self):
        try:
            self.status_var.set("Downloading/loading YOLOv8…")
            self.model = YOLO(MODEL_PATH)
            self.after(0, self._model_ready)
        except Exception as e:
            self.after(0, self.status_var.set, f"Model error: {e}")
 
    def _model_ready(self):
        self.status_var.set("Model ready ✓")
        self.video_label.config(text="✅  Model loaded!\nChoose source and press Start.")
        self.start_btn.config(state="normal")
 
    # ── DETECTION LOOP ────────────────────────────────────────
    def _start(self):
        if self.running:
            return
 
        source = self.source_var.get()
        if source == "file":
            if not self.video_path:
                messagebox.showwarning("No file", "Please select a video file first.")
                return
            self.cap = cv2.VideoCapture(self.video_path)
        else:
            self.cap = cv2.VideoCapture(0)
 
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open video source.")
            return
 
        self.running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_var.set("Running…")
        self._t0 = time.time()
        self.frame_count = 0
        self._process_frame()
 
    def _process_frame(self):
        if not self.running:
            return
 
        ret, frame = self.cap.read()
        if not ret:
            # video file ended — loop back
            if self.source_var.get() == "file":
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._after_id = self.after(30, self._process_frame)
            else:
                self._stop()
            return
 
        conf  = self.conf_var.get()
        track = self.track_var.get()
 
        try:
            if track:
                results = self.model.track(frame, persist=True,
                                           conf=conf, verbose=False)
            else:
                results = self.model(frame, conf=conf, verbose=False)
 
            annotated = results[0].plot()
            num_objects = len(results[0].boxes)
        except Exception:
            annotated = frame
            num_objects = 0
 
        # FPS
        self.frame_count += 1
        elapsed = time.time() - self._t0
        if elapsed > 0:
            self.fps_display = self.frame_count / elapsed
 
        # update stats every 10 frames
        if self.frame_count % 10 == 0:
            self.fps_var.set(f"FPS: {self.fps_display:.1f}")
            self.obj_var.set(f"Objects: {num_objects}")
 
        # convert to tkinter image
        rgb   = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        img   = Image.fromarray(rgb)
        w     = self.video_label.winfo_width()  or 700
        h     = self.video_label.winfo_height() or 480
        img   = img.resize((w, h), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self.video_label.config(image=photo, text="")
        self.video_label.image = photo
 
        self._after_id = self.after(15, self._process_frame)
 
    def _stop(self):
        self.running = False
        if self._after_id:
            self.after_cancel(self._after_id)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.video_label.config(
            image="", text="⏹  Stopped.\nPress Start to run again.",
            font=("Helvetica", 13), fg=self.MUT)
        self.video_label.image = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_var.set("Stopped.")
        self.fps_var.set("FPS: —")
        self.obj_var.set("Objects: —")
 
    def _on_close(self):
        self._stop()
        self.destroy()
 
 
if __name__ == "__main__":
    app = ObjectTrackerApp()
    app.mainloop()
 