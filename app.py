import os
import cv2
import time
import base64
import numpy as np
from flask import Flask, render_template, Response, request, jsonify, session, redirect, url_for
from src.facial_rec_core import FacialRecognition, append_attendance
from src.utils import VideoStream

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Initialize facial recognition and video stream
facial_rec = FacialRecognition()
video_stream = VideoStream()

# --- Authentication ---
def is_logged_in():
    return "logged_in" in session and session["logged_in"]

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        if username == "admin" and password == "admin":
            session["logged_in"] = True
            return redirect(url_for("admin"))
        else:
            return render_template("login.html", error="Invalid credentials")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("logged_in", None)
    return redirect(url_for("login"))

# --- Core Pages ---
@app.route("/")
def index():
    if is_logged_in():
        return redirect(url_for("admin"))
    return redirect(url_for("login"))

@app.route("/admin")
def admin():
    if not is_logged_in():
        return redirect(url_for("login"))
    return render_template("admin.html")

@app.route("/register")
def register():
    if not is_logged_in():
        return redirect(url_for("login"))
    return render_template("register.html")

@app.route("/recognize")
def recognize():
    if not is_logged_in():
        return redirect(url_for("login"))
    return render_template("recognize.html")

@app.route("/attendance")
def attendance():
    if not is_logged_in():
        return redirect(url_for("login"))
    # Load and pass attendance data
    return render_template("attendance.html")

# --- API Endpoints ---
def gen_frames():
    video_stream.start()
    time.sleep(2.0)  # Allow camera to warm up
    while True:
        frame = video_stream.read()
        if frame is None:
            continue
        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/api/register", methods=["POST"])
def api_register():
    if not is_logged_in():
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    name = request.form.get("name")
    image_data = request.form.get("image") # base64 encoded

    if not name or not image_data:
        return jsonify({"success": False, "error": "Missing name or image"}), 400

    try:
        # Decode image
        header, encoded = image_data.split(",", 1)
        binary_data = base64.b64decode(encoded)
        nparr = np.frombuffer(binary_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Add user
        facial_rec.add_user(name, frame)
        return jsonify({"success": True, "message": f"User '{name}' registered."})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/recognize", methods=["POST"])
def api_recognize():
    if not is_logged_in():
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    image_data = request.form.get("image")
    if not image_data:
        return jsonify({"success": False, "error": "Missing image"}), 400

    try:
        header, encoded = image_data.split(",", 1)
        binary_data = base64.b64decode(encoded)
        nparr = np.frombuffer(binary_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        name, dist, box = facial_rec.recognize_best(rgb_frame)

        if name and box:
            liveness_label, _, liveness_text = facial_rec.do_liveness(rgb_frame, box)

            is_match = dist <= 0.5 #DEFAULT_THRESHOLD

            if liveness_label == 1: # Spoof
                return jsonify({"success": True, "name": "Spoof Detected", "match": False})

            if is_match:
                marked = append_attendance(name)
                status = "already marked today" if not marked else "marked successfully"
                return jsonify({"success": True, "name": name, "match": True, "status": status})
            else:
                return jsonify({"success": True, "name": "Unknown", "match": False})

        return jsonify({"success": True, "name": "No face found", "match": False})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/api/attendance")
def api_attendance():
    if not is_logged_in():
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    try:
        import pandas as pd
        from src.facial_rec_core import ATTENDANCE_CSV
        if os.path.exists(ATTENDANCE_CSV):
            df = pd.read_csv(ATTENDANCE_CSV)
            return df.to_json(orient='records')
        return jsonify([])
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, threaded=True)