# streamlit_app.py
# Web version of Face Attendance with the same data/model locations as the desktop (Tkinter) app.
# Features:
# - Admin login (admin/admin)
# - Register user (capture photo, create encoding, save profile image)
# - Live recognition with liveness (anti-spoof) check via ONNX (optional), attendance marking with cooldown
# - Attendance table and CSV export
#
# Notes:
# - Requires: streamlit, streamlit-webrtc, opencv-python, face_recognition (dlib), numpy, pandas
# - Optional: onnxruntime for liveness (AntiSpoofing_bin_1.5_128.onnx).
# - Run: streamlit run streamlit_app.py
# - Directory layout mirrors the desktop app: data/, data/profiles/, data/encodings.pkl, data/users.csv, data/attendance.csv
# - Saved models: saved_models/AntiSpoofing_bin_1.5_128.onnx

import os
import io
import cv2
import time
import pickle
import numpy as np
import pandas as pd
import datetime as dt
from pathlib import Path

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode

# Third-party: face_recognition
try:
    import face_recognition
except ImportError as e:
    st.error("face_recognition not found. Please install requirements first.")
    st.stop()

# Optional: ONNXRuntime for Anti-Spoof (Liveness)
try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except Exception:
    ONNXRUNTIME_AVAILABLE = False

# --------------------------
# Constants & Paths (same as desktop app)
# --------------------------
APP_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(APP_DIR, "data")
PROFILES_DIR = os.path.join(DATA_DIR, "profiles")
ENCODINGS_PATH = os.path.join(DATA_DIR, "encodings.pkl")
USERS_CSV = os.path.join(DATA_DIR, "users.csv")
ATTENDANCE_CSV = os.path.join(DATA_DIR, "attendance.csv")

DEFAULT_THRESHOLD = 0.5  # face match threshold (lower is stricter)

# Anti-Spoof (Liveness) config
LIVENESS_MODEL_PATH = os.path.join(APP_DIR, "saved_models", "AntiSpoofing_bin_1.5_128.onnx")
LIVENESS_THRESHOLD = 0.5  # real face probability threshold to treat as REAL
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
    return {}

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
    ts = dt.datetime.now()
    today = ts.strftime("%Y-%m-%d")
    row = pd.DataFrame([{"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "name": name}])
    if os.path.exists(ATTENDANCE_CSV):
        df = pd.read_csv(ATTENDANCE_CSV)
        if ((df["name"] == name) & (df["timestamp"].str.startswith(today))).any():
            return False  # already marked today
        df = pd.concat([df, row], ignore_index=True)
    else:
        df = row
    df.to_csv(ATTENDANCE_CSV, index=False)
    return True

def add_user_to_csv(name, profile_path):
    ensure_users_csv()
    df = pd.read_csv(USERS_CSV) if os.path.exists(USERS_CSV) else pd.DataFrame(columns=["name", "profile_image"])
    if (df["name"] == name).any():
        df.loc[df["name"] == name, "profile_image"] = profile_path
    else:
        df = pd.concat([df, pd.DataFrame([{"name": name, "profile_image": profile_path}])], ignore_index=True)
    df.to_csv(USERS_CSV, index=False)

# --------------------------
# Image helpers
# --------------------------
def small_square_preview(bgr, size=200):
    h, w = bgr.shape[:2]
    m = min(h, w)
    y1 = (h - m) // 2
    x1 = (w - m) // 2
    crop = bgr[y1:y1+m, x1:x1+m]
    return cv2.resize(crop, (size, size))

# --------------------------
# Liveness
# --------------------------
def _preprocess_for_antispoof(img_rgb, size=(128, 128)):
    h, w = size
    resized = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0  # [H,W,3]
    chw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # [1,3,H,W]
    return chw

def increased_crop(img_rgb, bbox, bbox_inc=1.5):
    real_h, real_w = img_rgb.shape[:2]
    # bbox: (top, right, bottom, left)
    top, right, bottom, left = bbox
    x1, y1, x2, y2 = left, top, right, bottom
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
    top_pad = y1b - y
    bottom_pad = int(l*bbox_inc - y2b + y)
    left_pad = x1b - x
    right_pad = int(l*bbox_inc - x2b + x)
    img = cv2.copyMakeBorder(
        img,
        top_pad if top_pad > 0 else 0,
        bottom_pad if bottom_pad > 0 else 0,
        left_pad if left_pad > 0 else 0,
        right_pad if right_pad > 0 else 0,
        cv2.BORDER_CONSTANT, value=[0, 0, 0]
    )
    return img

class AntiSpoofONNX:
    def __init__(self, onnx_path):
        if not ONNXRUNTIME_AVAILABLE:
            raise RuntimeError("onnxruntime not installed. Install with: pip install onnxruntime")
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Liveness model not found: {onnx_path}")
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

    def __call__(self, img_batch_chw_float):
        out = self.sess.run([self.output_name], {self.input_name: img_batch_chw_float})[0]
        return out

def liveness_predict(rgb_img, face_bbox, anti_spoof_model, threshold=LIVENESS_THRESHOLD):
    try:
        crop = increased_crop(rgb_img, face_bbox, bbox_inc=1.5)
        inp = _preprocess_for_antispoof(crop)  # [1,3,128,128]
        logits = anti_spoof_model(inp)  # [1,2] or similar
        logits = np.array(logits).reshape(-1)
        if logits.size == 2:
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
            return 2, 0.0, "Unknown"
    except Exception:
        return 0, 1.0, "REAL"

# --------------------------
# Recognition core
# --------------------------
def recognize_best(rgb_frame, encodings_dict):
    if not encodings_dict:
        return None, None, None
    boxes = face_recognition.face_locations(rgb_frame, model="hog")
    if len(boxes) == 0:
        return None, None, None
    encs = face_recognition.face_encodings(rgb_frame, boxes)
    if len(encs) == 0:
        return None, None, None
    enc = encs[0]
    names = list(encodings_dict.keys())
    known = np.stack([encodings_dict[n] for n in names], axis=0)
    dists = face_recognition.face_distance(known, enc)
    best_idx = int(np.argmin(dists))
    best_dist = float(dists[best_idx])
    best_name = names[best_idx]
    return best_name, best_dist, boxes[0]  # (top, right, bottom, left)

def add_user(name, bgr_frame):
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb, model="hog")
    if len(boxes) != 1:
        raise ValueError("Please ensure exactly one face is visible for enrollment.")
    encs = face_recognition.face_encodings(rgb, boxes)
    if len(encs) != 1:
        raise ValueError("Failed to compute a face encoding.")
    enc = encs[0]
    enc_dict = load_encodings()
    enc_dict[name] = enc
    save_encodings(enc_dict)
    preview = small_square_preview(bgr_frame, size=256)
    profile_path = os.path.join(PROFILES_DIR, f"{name}.jpg")
    cv2.imwrite(profile_path, preview)
    add_user_to_csv(name, profile_path)
    return profile_path

# --------------------------
# Streamlit UI
# --------------------------
st.set_page_config(page_title="Face Attendance - Web", page_icon="🙂", layout="wide")

# Keep shared state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "last_seen" not in st.session_state:
    st.session_state.last_seen = {}  # name -> last timestamp
if "encodings" not in st.session_state:
    st.session_state.encodings = load_encodings()
if "anti_spoof" not in st.session_state:
    st.session_state.anti_spoof = None

ensure_users_csv()
ensure_attendance_logs()

# Load liveness model if enabled/available
if USE_LIVENESS and st.session_state.anti_spoof is None:
    if ONNXRUNTIME_AVAILABLE and os.path.exists(LIVENESS_MODEL_PATH):
        try:
            st.session_state.anti_spoof = AntiSpoofONNX(LIVENESS_MODEL_PATH)
        except Exception as e:
            st.warning(f"[Liveness] Could not load model: {e}. Liveness will be bypassed.")

# Sidebar
st.sidebar.title("Face Attendance (Web)")
page = st.sidebar.radio("Navigate", ["Login", "Admin Dashboard", "Register User", "Live Recognition", "Attendance"])

# --------------------------
# Login
# --------------------------
def login_page():
    st.header("Admin Login")
    user = st.text_input("Username", value="admin")
    pwd = st.text_input("Password", type="password", value="admin")
    col1, col2 = st.columns(2)
    submit = col1.button("Login")
    if submit:
        if user.strip() == "admin" and pwd.strip() == "admin":
            st.session_state.logged_in = True
            st.success("Login successful")
        else:
            st.error("Invalid credentials (hint: admin/admin)")

# --------------------------
# Admin Dashboard
# --------------------------
def admin_dashboard():
    if not st.session_state.logged_in:
        st.info("Please log in first (admin/admin).")
        return
    st.header("Admin Dashboard")
    st.write("Use the buttons below to navigate.")
    col1, col2, col3, col4 = st.columns(4)
    if col1.button("Register User"):
        st.experimental_set_query_params(page="Register User")
    if col2.button("Live Recognition"):
        st.experimental_set_query_params(page="Live Recognition")
    if col3.button("Attendance"):
        st.experimental_set_query_params(page="Attendance")
    if col4.button("Reload Encodings"):
        st.session_state.encodings = load_encodings()
        st.success("Encodings reloaded.")

    st.markdown("""
**Tips to improve accuracy:**
- Use good, even lighting and keep the face centered.
- Tune recognition threshold (default 0.5; try 0.4–0.6).
- Liveness requires `onnxruntime` and the model at `saved_models/AntiSpoofing_bin_1.5_128.onnx`.
    """)

# --------------------------
# Register User page
# --------------------------
def register_user_page():
    if not st.session_state.logged_in:
        st.info("Please log in first (admin/admin).")
        return
    st.header("Register User")
    name = st.text_input("Name")
    st.write("Capture a clear, centered face photo:")
    img_file = st.camera_input("Camera capture")
    if st.button("Capture & Save"):
        if not name.strip():
            st.warning("Please enter a name.")
            return
        if img_file is None:
            st.warning("Please capture a photo first.")
            return
        # Convert to OpenCV BGR
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        try:
            profile_path = add_user(name.strip(), bgr)
            st.session_state.encodings = load_encodings()
            st.success(f"User '{name}' registered. Saved: {os.path.basename(profile_path)}")
            st.image(cv2.cvtColor(small_square_preview(bgr, 256), cv2.COLOR_BGR2RGB), caption="Saved Profile Preview", width=256)
        except Exception as e:
            st.error(f"Registration failed: {e}")

# --------------------------
# Live Recognition page
# --------------------------
class RecognizerTransformer(VideoTransformerBase):
    def __init__(self):
        self.threshold = DEFAULT_THRESHOLD
        self.cooldown_sec = 30

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        display = img.copy()
        try:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            name, dist, box = recognize_best(rgb, st.session_state.encodings)
            if name is not None and dist is not None and box is not None:
                (top, right, bottom, left) = box
                is_match = dist <= self.threshold
                # Liveness
                if USE_LIVENESS and st.session_state.anti_spoof is not None:
                    liveness_label, liveness_score, liveness_text = liveness_predict(rgb, box, st.session_state.anti_spoof, threshold=LIVENESS_THRESHOLD)
                else:
                    liveness_label, liveness_score, liveness_text = (0, 1.0, "REAL")
                # Draw
                if liveness_label == 1:
                    color = (0, 0, 255)  # FAKE
                elif is_match:
                    color = (0, 200, 0)  # REAL + match
                else:
                    color = (127, 127, 127)  # Unknown
                cv2.rectangle(display, (left, top), (right, bottom), color, 2)
                label = f"{name if is_match else 'Unknown'} | dist:{dist:.3f} | thr:{self.threshold:.2f} | {liveness_text}"
                cv2.putText(display, label, (left, max(0, top - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                # Decision
                if liveness_label == 1:
                    pass  # do not mark
                elif is_match:
                    last = st.session_state.last_seen.get(name, 0)
                    now = time.time()
                    if now - last > self.cooldown_sec:
                        marked = append_attendance(name)
                        st.session_state.last_seen[name] = now
                else:
                    pass
        except Exception as e:
            # Draw warning on frame (non-fatal)
            cv2.putText(display, f"Warning: {e}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        return display

def live_recognition_page():
    if not st.session_state.logged_in:
        st.info("Please log in first (admin/admin).")
        return
    st.header("Live Recognition")
    threshold = st.number_input("Threshold", min_value=0.1, max_value=1.2, value=float(DEFAULT_THRESHOLD), step=0.05)
    st.write("Start the camera stream below:")
    ctx = webrtc_streamer(
        key="recognize",
        mode=WebRtcMode.SENDRECV,
        video_transformer_factory=RecognizerTransformer,
        media_stream_constraints={"video": True, "audio": False},
        async_transform=True
    )
    # Pass current threshold into transformer
    if ctx and ctx.video_transformer:
        ctx.video_transformer.threshold = float(threshold)
    st.info("Logic: When a REAL face matches within the threshold, attendance is marked once per person per day with a 30s cooldown.")

# --------------------------
# Attendance page
# --------------------------
def attendance_page():
    if not st.session_state.logged_in:
        st.info("Please log in first (admin/admin).")
        return
    st.header("Attendance & Export")
    if os.path.exists(ATTENDANCE_CSV):
        df = pd.read_csv(ATTENDANCE_CSV)
    else:
        df = pd.DataFrame(columns=["timestamp", "name"])
    st.dataframe(df, use_container_width=True)
    # Download CSV
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", data=csv_bytes, file_name="attendance_export.csv", mime="text/csv")

# --------------------------
# Router
# --------------------------
routes = {
    "Login": login_page,
    "Admin Dashboard": admin_dashboard,
    "Register User": register_user_page,
    "Live Recognition": live_recognition_page,
    "Attendance": attendance_page,
}
routes.get(page, login_page)()
