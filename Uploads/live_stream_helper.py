"""
live_stream_helper.py — Real-Time Public Camera & Video Stream Ingestion for Google Colab
Features:
  1. Non-blocking ThreadedStreamReader (drops stale frames for zero-latency live CV)
  2. YouTube Live public webcam resolver via yt-dlp (returns direct HLS stream URL)
  3. RTSP / HLS / MJPEG auto-reconnecting capture with FFmpeg backend
  4. Google Colab JavaScript live webcam snapshot/stream bridge
  5. Seamless fallback to real local/sample videos when offline
"""
import os
import time
import subprocess
import threading
import numpy as np
import cv2

try:
    from Uploads.media_helper import get_media
except ImportError:
    from media_helper import get_media


def resolve_youtube_live_url(youtube_url, max_height=720):
    """
    Resolve a public YouTube Live camera URL (e.g., 24/7 traffic/city cam)
    into a direct HLS (.m3u8) stream URL readable by cv2.VideoCapture.
    Requires `yt-dlp` (install in Colab: !pip install -q yt-dlp).
    """
    cmd = [
        "yt-dlp", "-g",
        "-f", f"best[height<={max_height}][protocol^=m3u8]/best[height<={max_height}]",
        youtube_url
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=15).strip()
        stream_url = out.splitlines()[0]
        if stream_url.startswith("http"):
            return stream_url
    except Exception as e:
        print(f"[WARN] yt-dlp stream resolution failed ({e}).")
    return None


class ThreadedStreamReader:
    """
    Zero-latency multi-threaded video/camera reader.
    Continuously reads frames on a background thread and keeps ONLY the latest frame,
    preventing FFmpeg buffer lag on live RTSP, HLS, MJPEG, and webcam streams.
    """
    def __init__(self, source, fallback_file="street_motion.mp4", reconnect_attempts=2):
        self.source = source
        self.fallback_file = fallback_file
        self.reconnect_attempts = reconnect_attempts
        self.cap = None
        self.latest_frame = None
        self.stopped = False
        self.lock = threading.Lock()
        self.is_live_stream = isinstance(source, str) and source.startswith(("rtsp://", "http://", "https://"))
        self.frames_read = 0
        self._open_capture()

    def _open_capture(self):
        src = self.source
        if isinstance(src, str) and ("youtube.com" in src or "youtu.be" in src):
            resolved = resolve_youtube_live_url(src)
            src = resolved if resolved else get_media(self.fallback_file)

        backend = cv2.CAP_FFMPEG if isinstance(src, str) and src.startswith(("rtsp://", "http")) else cv2.CAP_ANY
        cap = cv2.VideoCapture(src, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frm = cap.read()
            if ok and frm is not None:
                self.cap = cap
                self.latest_frame = frm
                self.frames_read = 1
                return

        # Graceful fallback so Google Colab notebooks never crash if a public cam is offline
        print(f"[INFO] Live source unavailable ({self.source}); falling back to {self.fallback_file}.")
        fb_path = get_media(self.fallback_file)
        self.cap = cv2.VideoCapture(fb_path)
        ok, frm = self.cap.read()
        if ok:
            self.latest_frame = frm
            self.frames_read = 1
        self.is_live_stream = False

    def start(self):
        t = threading.Thread(target=self._update, daemon=True)
        t.start()
        return self

    def _update(self):
        while not self.stopped:
            if self.cap is None or not self.cap.isOpened():
                break
            ok, frame = self.cap.read()
            if not ok:
                if self.is_live_stream and self.reconnect_attempts > 0:
                    self.reconnect_attempts -= 1
                    time.sleep(0.5)
                    self._open_capture()
                    continue
                self.stopped = True
                break
            with self.lock:
                self.latest_frame = frame
                self.frames_read += 1

    def read(self):
        with self.lock:
            return (self.latest_frame is not None), (None if self.latest_frame is None else self.latest_frame.copy())

    def stop(self):
        self.stopped = True
        if self.cap is not None:
            self.cap.release()


def capture_colab_webcam_frame():
    """
    Capture a live frame from the user's browser webcam inside Google Colab
    using JavaScript getUserMedia -> Base64 -> OpenCV BGR ndarray.
    """
    try:
        from google.colab.output import eval_js
        from IPython.display import display, Javascript
        import base64
        js = Javascript("""
            async function takePhoto() {
              const video = document.createElement('video');
              const stream = await navigator.mediaDevices.getUserMedia({video: true});
              video.srcObject = stream;
              await video.play();
              const canvas = document.createElement('canvas');
              canvas.width = video.videoWidth;
              canvas.height = video.videoHeight;
              canvas.getContext('2d').drawImage(video, 0, 0);
              stream.getVideoTracks()[0].stop();
              return canvas.toDataURL('image/jpeg', 0.85);
            }
        """)
        display(js)
        data = eval_js("takePhoto()")
        binary = base64.b64decode(data.split(",")[1])
        arr = np.frombuffer(binary, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"[INFO] Colab webcam bridge unavailable outside browser ({e}); returning fallback frame.")
        return cv2.imread(get_media("frame1.png"))
