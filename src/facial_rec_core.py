import os
import cv2
import sys
import time
import pickle
import numpy as np
import pandas as pd
import datetime as dt

try:
    import face_recognition
except ImportError:
    print("face_recognition not found. Please install requirements first.")
    sys.exit(1)

try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except Exception:
    ONNXRUNTIME_AVAILABLE = False

APP_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(APP_DIR, "..", "data")
PROFILES_DIR = os.path.join(DATA_DIR, "profiles")
ENCODINGS_PATH = os.path.join(DATA_DIR, "encodings.pkl")
USERS_CSV = os.path.join(DATA_DIR, "users.csv")
ATTENDANCE_CSV = os.path.join(DATA_DIR, "attendance.csv")

DEFAULT_THRESHOLD = 0.5
LIVENESS_MODEL_PATH = os.path.join(APP_DIR, "..", "saved_models", "AntiSpoofing_bin_1.5_128.onnx")
LIVENESS_THRESHOLD = 0.5
USE_LIVENESS = True

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROFILES_DIR, exist_ok=True)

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
            return False
        df = pd.concat([df, row], ignore_index=True)
    else:
        df = row

    df.to_csv(ATTENDANCE_CSV, index=False)
    return True

def add_user_to_csv(name, profile_path):
    ensure_users_csv()
    df = pd.read_csv(USERS_CSV)

    # Store a relative path for web access, e.g., 'profiles/user.jpg'
    web_path = os.path.join('profiles', os.path.basename(profile_path)).replace("\\", "/")

    if (df["name"] == name).any():
        df.loc[df["name"] == name, "profile_image"] = web_path
    else:
        df = pd.concat([df, pd.DataFrame([{"name": name, "profile_image": web_path}])], ignore_index=True)
    df.to_csv(USERS_CSV, index=False)

def _preprocess_for_antispoof(img_rgb, size=(128, 128)):
    h, w = size
    resized = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
    return chw

def increased_crop(img_rgb, bbox, bbox_inc=1.5):
    real_h, real_w = img_rgb.shape[:2]
    if len(bbox) == 4:
        top, right, bottom, left = bbox
        x1, y1, x2, y2 = left, top, right, bottom
    else:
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
    def __init__(self, onnx_path):
        if not ONNXRUNTIME_AVAILABLE:
            raise RuntimeError("onnxruntime not installed.")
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
        inp = _preprocess_for_antispoof(crop)
        logits = anti_spoof_model(inp)
        logits = np.array(logits).reshape(-1)
        if logits.size == 2:
            if np.any(logits < 0.0) or np.any(logits > 1.0):
                exp = np.exp(logits - np.max(logits))
                probs = exp / np.sum(exp)
            else:
                probs = logits / np.sum(logits) if np.sum(logits) > 0 else logits
            real_prob = float(probs[0])
            label = int(np.argmax(probs))
            if label == 0 and real_prob >= threshold:
                return 0, real_prob, f"REAL {real_prob:.2f}"
            elif label == 0 and real_prob < threshold:
                return 2, real_prob, "Unknown"
            else:
                return 1, 1.0 - real_prob, f"FAKE {1.0 - real_prob:.2f}"
        else:
            return 2, 0.0, "Unknown"
    except Exception as e:
        return 0, 1.0, "REAL"

class FacialRecognition:
    def __init__(self):
        self.encodings = load_encodings()
        ensure_users_csv()
        ensure_attendance_logs()
        self.anti_spoof = None
        if USE_LIVENESS:
            if ONNXRUNTIME_AVAILABLE and os.path.exists(LIVENESS_MODEL_PATH):
                try:
                    self.anti_spoof = AntiSpoofONNX(LIVENESS_MODEL_PATH)
                except Exception as e:
                    print(f"[Liveness] Could not load model: {e}")
                    self.anti_spoof = None
            else:
                print("[Liveness] onnxruntime not available or model missing.")

    def refresh_encodings(self):
        self.encodings = load_encodings()

    def add_user(self, name, bgr_frame):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        if len(boxes) != 1:
            raise ValueError("Exactly one face is required for enrollment.")
        encs = face_recognition.face_encodings(rgb, boxes)
        if len(encs) != 1:
            raise ValueError("Failed to compute face encoding.")
        enc = encs[0]

        enc_dict = load_encodings()
        enc_dict[name] = enc
        save_encodings(enc_dict)
        self.refresh_encodings()

        profile_path = os.path.join(PROFILES_DIR, f"{name}.jpg")
        cv2.imwrite(profile_path, bgr_frame)
        add_user_to_csv(name, profile_path)
        return profile_path

    def recognize_best(self, rgb_frame):
        if not self.encodings:
            return None, None, None
        boxes = face_recognition.face_locations(rgb_frame, model="hog")
        if len(boxes) == 0:
            return None, None, None
        encs = face_recognition.face_encodings(rgb_frame, boxes)
        if len(encs) == 0:
            return None, None, None

        enc = encs[0]
        names = list(self.encodings.keys())
        known = np.stack([self.encodings[n] for n in names], axis=0)
        dists = face_recognition.face_distance(known, enc)
        best_idx = int(np.argmin(dists))
        best_dist = float(dists[best_idx])
        best_name = names[best_idx]

        return best_name, best_dist, boxes[0]

    def do_liveness(self, rgb, face_box):
        if not USE_LIVENESS or self.anti_spoof is None:
            return 0, 1.0, "REAL"
        return liveness_predict(rgb, face_box, self.anti_spoof, threshold=LIVENESS_THRESHOLD)