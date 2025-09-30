import cv2
import queue
import threading
import time
from PIL import Image, ImageTk

def small_square_preview(bgr, size=200):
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

class VideoStream:
    def __init__(self, cam_index=0, width=640, height=480):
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
        self.thread = threading.Thread(target=self._reader, daemon=.True)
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