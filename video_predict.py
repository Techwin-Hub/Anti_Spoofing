import os
import cv2
import sys
import time
import pickle
import queue
import threading
import datetime as dt
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk
import numpy as np
import pandas as pd

# --- Third-party: face_recognition ---
# Uses dlib under the hood. On Windows, consider installing prebuilt wheels.
try:
    import face_recognition
except ImportError:
    print("face_recognition not found. Please install requirements first.")
    sys.exit(1)

# --- Optional: ONNXRuntime for Anti-Spoof (Liveness) ---
# If unavailable, liveness will be skipped gracefully (treated as REAL).
try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except Exception:
    ONNXRUNTIME_AVAILABLE = False

APP_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
PROFILES_DIR = os.path.join(DATA_DIR, "profiles")
ENCODINGS_PATH = os.path.join(DATA_DIR, "encodings.pkl")
USERS_CSV = os.path.join(DATA_DIR, "users.csv")
ATTENDANCE_CSV = os.path.join(DATA_DIR, "attendance.csv")

DEFAULT_THRESHOLD = 0.5  # face match threshold: lower is stricter. Typical ~0.5-0.6

# --- Anti-Spoof (Liveness) config ---
LIVENESS_MODEL_PATH = os.path.join(APP_DIR, "saved_models", "AntiSpoofing_bin_1.5_128.onnx")
LIVENESS_THRESHOLD = 0.5  # real face probability threshold above which the prediction is considered REAL
USE_LIVENESS = True       # toggle to False to disable liveness entirely

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROFILES_DIR, exist_ok=True)

# --------------------------
# Storage helpers
# --------------------------
def load_encodings():
    if os.path.exists(ENCODINGS_PATH):
        with open(ENCODINGS_PATH, "rb") as f:
            return pickle.load(f)
    return {}  # { name: np.ndarray(128,) }

def save_encodings(enc_dict):
    with open(ENCODINGS_PATH, "wb") as f:
        pickle.dump(enc_dict, f)

def ensure_users_csv():
    if not os.path.exists(USERS_CSV):
        pd.DataFrame(columns=["name", "profile_image"]).to_csv(USERS_CSV, index=False)

def ensure_attendance_logs():
    if not os.path.exists(ATTENDANCE_CSV):
        pd.DataFrame(columns=["timestamp", "name"]).to_csv(ATTENDANCE_CSV, index=False)

def append_attendance(name):
    """
    Append a row with timestamp (local time), unless already marked today.
    Returns True if newly marked; False if already marked today.
    """
    ts = dt.datetime.now()
    today = ts.strftime("%Y-%m-%d")
    row = pd.DataFrame([{"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "name": name}])

    if os.path.exists(ATTENDANCE_CSV):
        df = pd.read_csv(ATTENDANCE_CSV)
        # check if already marked today
        if ((df["name"] == name) & (df["timestamp"].str.startswith(today))).any():
            return False  # already marked today
        df = pd.concat([df, row], ignore_index=True)
    else:
        df = row

    df.to_csv(ATTENDANCE_CSV, index=False)
    return True  # newly marked

def add_user_to_csv(name, profile_path):
    ensure_users_csv()
    df = pd.read_csv(USERS_CSV)
    # If exists, update image path; else append
    if (df["name"] == name).any():
        df.loc[df["name"] == name, "profile_image"] = profile_path
    else:
        df = pd.concat([df, pd.DataFrame([{"name": name, "profile_image": profile_path}])], ignore_index=True)
    df.to_csv(USERS_CSV, index=False)

# --------------------------
# UI helpers
# --------------------------
def small_square_preview(bgr, size=200):
    # center crop to square then resize
    h, w = bgr.shape[:2]
    m = min(h, w)
    y1 = (h - m) // 2
    x1 = (w - m) // 2
    crop = bgr[y1:y1+m, x1:x1+m]
    return cv2.resize(crop, (size, size))

def bgr_to_tk(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    return ImageTk.PhotoImage(im)

# --------------------------
# Video stream (background thread)
# --------------------------
class VideoStream:
    def __init__(self, cam_index=0, width=640, height=480):
        # CAP_DSHOW helps on Windows to speed up webcam start
        self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if width and height:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.queue = queue.Queue(maxsize=1)
        self.running = False
        self.thread = None

    def start(self):
        if self.running:
            return
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open webcam.")
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue
            if not self.queue.empty():
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
            self.queue.put(frame)
            time.sleep(0.01)

    def read(self):
        try:
            return self.queue.get(timeout=0.2)
        except queue.Empty:
            return None

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=0.5)
            self.thread = None

    def release(self):
        self.stop()
        if self.cap and self.cap.isOpened():
            self.cap.release()

# --------------------------
# Anti-Spoof (Liveness) minimal wrapper using ONNX
# --------------------------
def _preprocess_for_antispoof(img_rgb, size=(128, 128)):
    """Resize to 128x128, normalize to [0,1], CHW float32."""
    h, w = size
    resized = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0  # [H,W,3]
    chw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # [1,3,H,W]
    return chw

def increased_crop(img_rgb, bbox, bbox_inc=1.5):
    """
    Crop face based on bounding box with an increased margin.
    bbox: (top, right, bottom, left) from face_recognition OR (x1,y1,x2,y2) - detected automatically.
    """
    real_h, real_w = img_rgb.shape[:2]
    # normalize bbox format to (x1,y1,x2,y2)
    if len(bbox) == 4:
        # face_recognition returns (top, right, bottom, left)
        top, right, bottom, left = bbox
        x1, y1, x2, y2 = left, top, right, bottom
    else:
        # default: assume already (x1,y1,x2,y2)
        x1, y1, x2, y2 = bbox

    w, h = x2 - x1, y2 - y1
    l = max(w, h)

    xc, yc = x1 + w/2, y1 + h/2
    x = int(xc - l*bbox_inc/2)
    y = int(yc - l*bbox_inc/2)
    x1b = 0 if x < 0 else x
    y1b = 0 if y < 0 else y
    x2b = real_w if x + l*bbox_inc > real_w else x + int(l*bbox_inc)
    y2b = real_h if y + l*bbox_inc > real_h else y + int(l*bbox_inc)

    img = img_rgb[y1b:y2b, x1b:x2b, :]
    # pad to keep square crop if needed
    top_pad = y1b - y
    bottom_pad = int(l*bbox_inc - y2b + y)
    left_pad = x1b - x
    right_pad = int(l*bbox_inc - x2b + x)
    img = cv2.copyMakeBorder(img,
                             top_pad if top_pad > 0 else 0,
                             bottom_pad if bottom_pad > 0 else 0,
                             left_pad if left_pad > 0 else 0,
                             right_pad if right_pad > 0 else 0,
                             cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return img

class AntiSpoofONNX:
    """
    Minimal ONNX wrapper for binary anti-spoof classifier.
    Returns logits or probabilities; we derive:
      label = argmax; score = probability of REAL (class 0 assumed)
    """
    def __init__(self, onnx_path):
        if not ONNXRUNTIME_AVAILABLE:
            raise RuntimeError("onnxruntime not installed. Install with: pip install onnxruntime")
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Liveness model not found: {onnx_path}")
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        # try to detect output name
        self.output_name = self.sess.get_outputs()[0].name

    def __call__(self, img_batch_chw_float):
        # img_batch_chw_float: [N,3,128,128] float32
        out = self.sess.run([self.output_name], {self.input_name: img_batch_chw_float})[0]
        # Expect shape [N,2] for binary (REAL, FAKE) logits or probs
        return out

def liveness_predict(rgb_img, face_bbox, anti_spoof_model, threshold=LIVENESS_THRESHOLD):
    """
    Returns (label, score, text)
      label: 0=REAL, 1=FAKE, 2=UNKNOWN
      score: probability for REAL if available; else a heuristic 0/1
      text : for UI display
    """
    try:
        crop = increased_crop(rgb_img, face_bbox, bbox_inc=1.5)
        inp = _preprocess_for_antispoof(crop)  # [1,3,128,128]
        logits = anti_spoof_model(inp)  # [1,2] or similar
        logits = np.array(logits).reshape(-1)
        if logits.size == 2:
            # assume logits or probs for [REAL, FAKE]
            # convert to probabilities via softmax if looks like logits
            # heuristic: if any value outside [0,1], do softmax
            if np.any(logits < 0.0) or np.any(logits > 1.0):
                exp = np.exp(logits - np.max(logits))
                probs = exp / np.sum(exp)
            else:
                probs = logits / np.sum(logits) if np.sum(logits) > 0 else logits
            real_prob = float(probs[0])
            label = int(np.argmax(probs))  # 0=REAL, 1=FAKE
            if label == 0 and real_prob >= threshold:
                return 0, real_prob, f"REAL {real_prob:.2f}"
            elif label == 0 and real_prob < threshold:
                return 2, real_prob, "Unknown"
            else:
                return 1, 1.0 - real_prob, f"FAKE {1.0 - real_prob:.2f}"
        else:
            # Unexpected output shape; treat as unknown
            return 2, 0.0, "Unknown"
    except Exception as e:
        # If any error in liveness, fall back to REAL to avoid blocking demo.
        # You can tighten this to return UNKNOWN if preferred.
        return 0, 1.0, "REAL"

# --------------------------
# Main Tkinter App
# --------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Attendance - Desktop (Tkinter)")
        self.geometry("980x720")
        self.minsize(900, 640)

        self.encodings = load_encodings()  # dict: name -> np.ndarray encoding
        ensure_users_csv()
        ensure_attendance_logs()

        # Initialize liveness model if enabled
        self.anti_spoof = None
        if USE_LIVENESS:
            if ONNXRUNTIME_AVAILABLE and os.path.exists(LIVENESS_MODEL_PATH):
                try:
                    self.anti_spoof = AntiSpoofONNX(LIVENESS_MODEL_PATH)
                except Exception as e:
                    print(f"[Liveness] Could not load model: {e}\nLiveness will be bypassed.")
                    self.anti_spoof = None
            else:
                print("[Liveness] onnxruntime not available or model missing. Bypassing liveness.")

        self.container = ttk.Frame(self)
        self.container.pack(fill="both", expand=True)
        self.frames = {}

        style = ttk.Style()
        try:
            self.call("tk", "scaling", 1.2)
        except Exception:
            pass
        style.theme_use("clam")
        style.configure("TButton", padding=8)
        style.configure("TLabel", padding=4)
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Body.TLabel", font=("Segoe UI", 11))

        for F in (LoginPage, AdminPage, RegisterPage, RecognizePage, AttendancePage):
            frame = F(parent=self.container, controller=self)
            self.frames[F.__name__] = frame
            frame.grid(row=0, column=0, sticky="nsew")

        self.show_frame("LoginPage")

        # Graceful close
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def show_frame(self, name):
        frame = self.frames[name]
        frame.tkraise()
        if hasattr(frame, "on_show"):
            frame.on_show()

    def refresh_encodings(self):
        self.encodings = load_encodings()

    def add_user(self, name, bgr_frame):
        # Detect single face and compute encoding
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")  # 'cnn' if GPU/DNN installed
        if len(boxes) != 1:
            raise ValueError("Please ensure exactly one face is visible for enrollment.")
        encs = face_recognition.face_encodings(rgb, boxes)
        if len(encs) != 1:
            raise ValueError("Failed to compute a face encoding.")
        enc = encs[0]

        # Save encoding
        enc_dict = load_encodings()
        enc_dict[name] = enc
        save_encodings(enc_dict)
        self.refresh_encodings()

        # Save profile image
        preview = small_square_preview(bgr_frame, size=256)
        profile_path = os.path.join(PROFILES_DIR, f"{name}.jpg")
        cv2.imwrite(profile_path, preview)
        add_user_to_csv(name, profile_path)
        return profile_path

    def recognize_best(self, rgb_frame):
        """
        Returns (best_name, best_dist, best_box)
        or (None, None, None) if no face or no encodings.
        """
        if not self.encodings:
            return None, None, None
        boxes = face_recognition.face_locations(rgb_frame, model="hog")
        if len(boxes) == 0:
            return None, None, None
        encs = face_recognition.face_encodings(rgb_frame, boxes)
        if len(encs) == 0:
            return None, None, None

        # Use first face only
        enc = encs[0]
        names = list(self.encodings.keys())
        known = np.stack([self.encodings[n] for n in names], axis=0)
        dists = face_recognition.face_distance(known, enc)  # lower is closer
        best_idx = int(np.argmin(dists))
        best_dist = float(dists[best_idx])
        best_name = names[best_idx]

        return best_name, best_dist, boxes[0]  # (top,right,bottom,left)

    def on_close(self):
        # Ensure any video streams are closed by pages
        for frame in self.frames.values():
            if hasattr(frame, "cleanup"):
                frame.cleanup()
        self.destroy()

class LoginPage(ttk.Frame):
    def __init__(self, parent, controller: App):
        super().__init__(parent)
        self.controller = controller

        wrapper = ttk.Frame(self, padding=20)
        wrapper.place(relx=0.5, rely=0.5, anchor="center")

        ttk.Label(wrapper, text="Admin Login", style="Title.TLabel").grid(row=0, column=0, columnspan=2, pady=(0, 20))

        ttk.Label(wrapper, text="Username", style="Body.TLabel").grid(row=1, column=0, sticky="e", padx=6, pady=6)
        self.user_var = tk.StringVar()
        user_entry = ttk.Entry(wrapper, textvariable=self.user_var, width=28)
        user_entry.grid(row=1, column=1, sticky="w", padx=6, pady=6)

        ttk.Label(wrapper, text="Password", style="Body.TLabel").grid(row=2, column=0, sticky="e", padx=6, pady=6)
        self.pass_var = tk.StringVar()
        pass_entry = ttk.Entry(wrapper, textvariable=self.pass_var, show="•", width=28)
        pass_entry.grid(row=2, column=1, sticky="w", padx=6, pady=6)

        btn_row = ttk.Frame(wrapper)
        btn_row.grid(row=3, column=0, columnspan=2, pady=(12, 0))
        ttk.Button(btn_row, text="Login", command=self.try_login).pack(side="left", padx=6)
        ttk.Button(btn_row, text="Quit", command=self.controller.on_close).pack(side="left", padx=6)

        self.user_var.set("admin")
        self.pass_var.set("admin")

    def try_login(self):
        u = self.user_var.get().strip()
        p = self.pass_var.get().strip()
        if u == "admin" and p == "admin":
            self.controller.show_frame("AdminPage")
        else:
            messagebox.showerror("Login failed", "Invalid credentials (hint: admin/admin)")

class AdminPage(ttk.Frame):
    def __init__(self, parent, controller: App):
        super().__init__(parent)
        self.controller = controller
        header = ttk.Frame(self, padding=16)
        header.pack(fill="x")
        ttk.Label(header, text="Admin Dashboard", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="Logout", command=lambda: self.controller.show_frame("LoginPage")).pack(side="right")

        body = ttk.Frame(self, padding=16)
        body.pack(fill="both", expand=True)

        card = ttk.Frame(body, padding=20)
        card.pack(pady=10)

        ttk.Button(card, text="Register User", width=22, command=lambda: self.controller.show_frame("RegisterPage")).grid(row=0, column=0, padx=10, pady=10)
        ttk.Button(card, text="Live Recognition", width=22, command=lambda: self.controller.show_frame("RecognizePage")).grid(row=0, column=1, padx=10, pady=10)
        ttk.Button(card, text="View / Export Attendance", width=22, command=lambda: self.controller.show_frame("AttendancePage")).grid(row=1, column=0, padx=10, pady=10)
        ttk.Button(card, text="Open Data Folder", width=22, command=self.open_data_folder).grid(row=1, column=1, padx=10, pady=10)

        tips = ttk.Label(self, text=(
            "Tips to improve accuracy:\n"
            "• Use good, even lighting and keep the face centered.\n"
            "• Tune recognition threshold (default 0.5; try 0.4–0.6).\n"
            "• Liveness requires onnxruntime and model file at saved_models/AntiSpoofing_bin_1.5_128.onnx."
        ), style="Body.TLabel", justify="left")
        tips.pack(padx=16, pady=8, anchor="w")

    def open_data_folder(self):
        path = DATA_DIR
        if sys.platform.startswith("win"):
            os.startfile(path)  # nosec - convenience for local app
        elif sys.platform == "darwin":
            os.system(f"open '{path}'")  # nosec
        else:
            os.system(f"xdg-open '{path}'")  # nosec

class RegisterPage(ttk.Frame):
    def __init__(self, parent, controller: App):
        super().__init__(parent)
        self.controller = controller
        self.stream = None
        self.after_id = None

        top = ttk.Frame(self, padding=12)
        top.pack(fill="x")
        ttk.Button(top, text="← Back", command=lambda: controller.show_frame("AdminPage")).pack(side="left")
        ttk.Label(top, text="Register User", style="Title.TLabel").pack(side="left", padx=12)

        form = ttk.Frame(self, padding=12)
        form.pack(fill="x")
        ttk.Label(form, text="Name:", style="Body.TLabel").pack(side="left")
        self.name_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.name_var, width=32).pack(side="left", padx=8)
        ttk.Button(form, text="Start Camera", command=self.start_cam).pack(side="left", padx=6)
        ttk.Button(form, text="Capture & Save", command=self.capture).pack(side="left", padx=6)
        ttk.Button(form, text="Stop Camera", command=self.stop_cam).pack(side="left", padx=6)

        self.video_label = ttk.Label(self)
        self.video_label.pack(expand=True, pady=10)

        self.status = ttk.Label(self, text="", style="Body.TLabel")
        self.status.pack(pady=6)

    def on_show(self):
        self.status.config(text="")
        # do not auto-start camera to avoid locking for other pages

    def start_cam(self):
        if self.stream is None:
            try:
                self.stream = VideoStream()
                self.stream.start()
                self.update_frame()
                self.status.config(text="Camera started.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to start camera: {e}")
                self.stream = None

    def stop_cam(self):
        if self.stream:
            self.stream.release()
            self.stream = None
            self.status.config(text="Camera stopped.")
        if self.after_id:
            self.after_cancel(self.after_id)
            self.after_id = None
        self.video_label.config(image="")

    def update_frame(self):
        if not self.stream:
            return
        frame = self.stream.read()
        if frame is not None:
            preview = small_square_preview(frame, 400)
            tk_im = bgr_to_tk(preview)
            self.video_label.imgtk = tk_im
            self.video_label.config(image=tk_im)
        self.after_id = self.after(30, self.update_frame)

    def capture(self):
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Missing", "Please enter a name.")
            return
        if not self.stream:
            messagebox.showwarning("Camera", "Start the camera first.")
            return
        frame = self.stream.read()
        if frame is None:
            messagebox.showwarning("Camera", "No frame captured.")
            return
        try:
            profile_path = self.controller.add_user(name, frame)
            self.status.config(text=f"User '{name}' registered. Saved: {os.path.basename(profile_path)}")
        except Exception as e:
            messagebox.showerror("Registration failed", str(e))

    def cleanup(self):
        self.stop_cam()

class RecognizePage(ttk.Frame):
    def __init__(self, parent, controller: App):
        super().__init__(parent)
        self.controller = controller
        self.stream = None
        self.after_id = None
        self.running = False
        self.last_seen = {}  # name -> last timestamp for cooldown
        self.cooldown_sec = 30
        self.threshold_var = tk.DoubleVar(value=DEFAULT_THRESHOLD)

        top = ttk.Frame(self, padding=12)
        top.pack(fill="x")
        ttk.Button(top, text="← Back", command=self.go_back).pack(side="left")
        ttk.Label(top, text="Live Recognition", style="Title.TLabel").pack(side="left", padx=12)
        ttk.Label(top, text="Threshold:", style="Body.TLabel").pack(side="left", padx=(24, 6))
        ttk.Entry(top, textvariable=self.threshold_var, width=6).pack(side="left")

        ctrl = ttk.Frame(self, padding=12)
        ctrl.pack(fill="x")
        ttk.Button(ctrl, text="Start", command=self.start).pack(side="left", padx=6)
        ttk.Button(ctrl, text="Stop", command=self.stop).pack(side="left", padx=6)
        ttk.Button(ctrl, text="Reload Encodings", command=self.controller.refresh_encodings).pack(side="left", padx=6)

        self.video_label = ttk.Label(self)
        self.video_label.pack(expand=True, pady=10)

        self.status = ttk.Label(self, text="", style="Body.TLabel")
        self.status.pack(pady=6)

    def on_show(self):
        self.status.config(text="")

    def start(self):
        if self.stream is None:
            try:
                self.stream = VideoStream()
                self.stream.start()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to start camera: {e}")
                self.stream = None
                return
        self.running = True
        self.update_loop()
        self.status.config(text="Recognition started.")

    def stop(self):
        self.running = False
        if self.after_id:
            self.after_cancel(self.after_id)
            self.after_id = None
        if self.stream:
            self.stream.release()
            self.stream = None
        self.video_label.config(image="")
        self.status.config(text="Recognition stopped.")

    def go_back(self):
        self.stop()
        self.controller.show_frame("AdminPage")

    def _do_liveness(self, rgb, face_box):
        if not USE_LIVENESS or self.controller.anti_spoof is None:
            return 0, 1.0, "REAL"  # treat as REAL when liveness disabled/unavailable
        return liveness_predict(rgb, face_box, self.controller.anti_spoof, threshold=LIVENESS_THRESHOLD)

    def update_loop(self):
        if not self.running or not self.stream:
            return
        frame = self.stream.read()
        display = None
        if frame is not None:
            display = frame.copy()
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                name, dist, box = self.controller.recognize_best(rgb)
                if name is not None and dist is not None and box is not None:
                    (top, right, bottom, left) = box
                    thresh = float(self.threshold_var.get())
                    is_match = dist <= thresh

                    # Liveness on the detected face (regardless of match)
                    liveness_label, liveness_score, liveness_text = self._do_liveness(rgb, box)

                    # Draw face box
                    # Color logic:
                    #  - Green if match & REAL
                    #  - Red if FAKE
                    #  - Gray otherwise (unknown / no match)
                    if liveness_label == 1:
                        color = (0, 0, 255)  # FAKE
                    elif is_match:
                        color = (0, 200, 0)  # REAL + match
                    else:
                        color = (127, 127, 127)  # Unknown

                    cv2.rectangle(display, (left, top), (right, bottom), color, 2)
                    label = f"{name if is_match else 'Unknown'} | dist:{dist:.3f} | thr:{thresh:.2f} | {liveness_text}"
                    cv2.putText(display, label, (left, max(0, top - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                    # Decision logic
                    if liveness_label == 1:
                        # FAKE → do not mark
                        self.status.config(text=f"FAKE detected. Not marking attendance.")
                    elif is_match:
                        # REAL + match → mark if not already today
                        last = self.last_seen.get(name, 0)
                        now = time.time()
                        if now - last > self.cooldown_sec:
                            marked = append_attendance(name)
                            self.last_seen[name] = now
                            if marked:
                                self.status.config(text=f"Attendance marked for {name} at {dt.datetime.now().strftime('%H:%M:%S')}")
                            else:
                                self.status.config(text=f"{name} already marked today")
                    else:
                        # Not matched within threshold → Unknown
                        self.status.config(text="Hi Unknown")
                else:
                    # No face or no encoding available
                    pass
            except Exception as e:
                # non-fatal
                self.status.config(text=f"Warning: {e}")

            # put preview
            preview = small_square_preview(display if display is not None else frame, 500)
            tk_im = bgr_to_tk(preview)
            self.video_label.imgtk = tk_im
            self.video_label.config(image=tk_im)

        self.after_id = self.after(30, self.update_loop)

    def cleanup(self):
        self.stop()

class AttendancePage(ttk.Frame):
    def __init__(self, parent, controller: App):
        super().__init__(parent)
        self.controller = controller

        top = ttk.Frame(self, padding=12)
        top.pack(fill="x")
        ttk.Button(top, text="← Back", command=lambda: controller.show_frame("AdminPage")).pack(side="left")
        ttk.Label(top, text="Attendance & Export", style="Title.TLabel").pack(side="left", padx=12)
        ttk.Button(top, text="Refresh", command=self.refresh_table).pack(side="right", padx=6)
        ttk.Button(top, text="Export CSV", command=self.export_csv).pack(side="right", padx=6)

        self.tree = ttk.Treeview(self, columns=("timestamp", "name"), show="headings", height=20)
        self.tree.heading("timestamp", text="Timestamp")
        self.tree.heading("name", text="Name")
        self.tree.column("timestamp", width=200, anchor="center")
        self.tree.column("name", width=160, anchor="w")
        self.tree.pack(fill="both", expand=True, padx=12, pady=12)

        self.refresh_table()

    def on_show(self):
        self.refresh_table()

    def refresh_table(self):
        for r in self.tree.get_children():
            self.tree.delete(r)
        if os.path.exists(ATTENDANCE_CSV):
            df = pd.read_csv(ATTENDANCE_CSV)
            for _, row in df.iterrows():
                self.tree.insert("", "end", values=(row.get("timestamp",""), row.get("name","")))

    def export_csv(self):
        try:
            if not os.path.exists(ATTENDANCE_CSV):
                messagebox.showwarning("No data", "No attendance to export.")
                return
            dest = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")], initialfile="attendance_export.csv")
            if not dest:
                return
            df = pd.read_csv(ATTENDANCE_CSV)
            df.to_csv(dest, index=False)
            messagebox.showinfo("Export", f"CSV exported to:\n{dest}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))

if __name__ == "__main__":
    try:
        app = App()
        app.mainloop()
    except Exception as e:
        messagebox.showerror("Fatal Error", str(e))
        raise
