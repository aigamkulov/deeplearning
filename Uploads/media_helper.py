"""
media_helper.py — Universal Media Loader for Google Colab, Kaggle & Local Python
Supports 4 seamless layers so code NEVER fails:
  1. Interactive Google Colab local file upload (google.colab.files.upload())
  2. Automatic discovery in this module's Uploads/ folder, current dir, or /content/
  3. Public URL download (Official OpenCV samples & custom user URLs)
  4. Automatic calibrated synthetic fallback if completely offline
"""
import os
import urllib.request
import numpy as np
import cv2

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

PUBLIC_MEDIA_URLS = {
    "vtest.avi": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi",
    "slow_traffic_small.mp4": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/slow_traffic_small.mp4",
    "basketball1.png": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/basketball1.png",
    "basketball2.png": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/basketball2.png",
    "aloeL.jpg": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/aloeL.jpg",
    "aloeR.jpg": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/aloeR.jpg",
    "tsukuba_l.png": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/tsukuba_l.png",
    "tsukuba_r.png": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/tsukuba_r.png",
    "left01.jpg": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/left01.jpg",
    "right01.jpg": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/right01.jpg",
}

def upload_from_colab():
    """Open interactive file upload widget inside Google Colab."""
    try:
        from google.colab import files
        print("[Colab] Iltimos, lokal media faylni (mp4/avi/jpg/png) tanlang:")
        uploaded = files.upload()
        if uploaded:
            return list(uploaded.keys())[0]
    except ImportError:
        print("[INFO] Google Colab muhiti aniqlanmadi; mahalliy fayl/URL dan foydalaniladi.")
    return None

def get_media(filename, url=None, use_colab_upload=False, search_dirs=None):
    if use_colab_upload:
        up = upload_from_colab()
        if up and os.path.exists(up):
            return up

    dirs = search_dirs or (
        THIS_DIR, ".", "./Uploads", "../Uploads",
        "/content/Uploads", "/content/LecNote_CV_Act/Uploads"
    )
    for d in dirs:
        candidate = os.path.join(d, filename)
        if os.path.exists(candidate) and os.path.getsize(candidate) > 0:
            return candidate

    target_url = url or PUBLIC_MEDIA_URLS.get(filename)
    if target_url:
        try:
            urllib.request.urlretrieve(target_url, filename)
            if os.path.exists(filename) and os.path.getsize(filename) > 0:
                return filename
        except Exception as e:
            print(f"[WARN] URL download failed ({e}); creating calibrated synthetic fallback.")

    return _generate_synthetic_fallback(filename)

def _generate_synthetic_fallback(filename):
    H, W = 360, 480
    rng = np.random.default_rng(42)
    bg = np.full((H, W, 3), (235, 238, 242), dtype=np.uint8)
    for x in range(20, W, 40):
        cv2.line(bg, (x, 0), (x, H), (200, 205, 215), 1)
    for y in range(20, H, 40):
        cv2.line(bg, (0, y), (W, y), (200, 205, 215), 1)
    for _ in range(150):
        cx, cy = int(rng.integers(20, W - 20)), int(rng.integers(20, H - 20))
        cv2.circle(bg, (cx, cy), int(rng.integers(3, 8)), tuple(int(c) for c in rng.integers(50, 180, 3)), -1)

    if filename.endswith((".mp4", ".avi")):
        out_name = filename if filename.endswith(".mp4") else os.path.splitext(filename)[0] + ".mp4"
        vw = cv2.VideoWriter(out_name, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (W, H))
        for t in range(60):
            frame = bg.copy()
            cv2.rectangle(frame, (40 + t * 5, 130), (92 + t * 5, 185), (30, 90, 190), -1)
            cv2.rectangle(frame, (380 - t * 4, 145), (430 - t * 4, 200), (195, 65, 50), -1)
            vw.write(frame)
        vw.release()
        return out_name

    cv2.rectangle(bg, (120, 120), (210, 210), (30, 90, 190), -1)
    cv2.imwrite(filename, bg)
    return filename


# =============================================================================
# QUYIDAGI QISM LOYIHAGA QO'SHILGAN (kurs arxividagi asl faylda yo'q edi).
# Main.ipynb va qo'llanmadagi Kod A.1 shu nomlarni import qiladi:
#   select_media_source, capture_live_stream, capture_youtube_live, PUBLIC_LIVE_STREAMS
# =============================================================================
import time

_INTEL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
PUBLIC_MEDIA_URLS.update({
    "intel_traffic_cctv.mp4": _INTEL + "car-detection.mp4",
    "car-detection.mp4": _INTEL + "car-detection.mp4",
    "person-bicycle-car-detection.mp4": _INTEL + "person-bicycle-car-detection.mp4",
})

# Jonli oqim manzillari: nom -> RTSP / HLS (.m3u8) / MJPEG / YouTube Live URL.
# Ommaviy kameralar tez-tez o'zgaradi, shuning uchun ro'yxat bo'sh; o'zingiznikini qo'shing.
PUBLIC_LIVE_STREAMS = {}


def capture_live_stream(url, duration_sec=8.0, out_name="live_capture.mp4", fallback_file="street_motion.mp4"):
    """
    RTSP / HLS / MJPEG oqimidan `duration_sec` soniyalik parcha yozib oladi va fayl yo'lini qaytaradi.
    Oqim ochilmasa yoki tarmoq cheklangan bo'lsa, xato bermasdan zaxira videoga o'tadi.
    """
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG) if isinstance(url, str) else cv2.VideoCapture(url)
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    if not ok or frame is None:
        cap.release()
        print(f"[INFO] Jonli oqim ochilmadi ({url}); zaxira videoga o'tildi: {fallback_file}")
        return get_media(fallback_file)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < fps < 121 else 25.0
    h, w = frame.shape[:2]
    out_path = os.path.join(THIS_DIR, out_name)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    t0, n, limit = time.time(), 0, int(duration_sec * fps)
    while ok and n < limit and time.time() - t0 < duration_sec * 3 + 10:
        vw.write(frame)
        n += 1
        ok, frame = cap.read()
    vw.release()
    cap.release()
    print(f"[OK] {n} kadr yozib olindi -> {out_path}")
    return out_path if n > 0 else get_media(fallback_file)


def capture_youtube_live(youtube_url, duration_sec=8.0, out_name="youtube_live_capture.mp4",
                         fallback_file="street_motion.mp4"):
    """YouTube Live manzilini yt-dlp orqali to'g'ridan-to'g'ri oqimga aylantirib yozib oladi."""
    try:
        from live_stream_helper import resolve_youtube_live_url
    except ImportError:
        try:
            from Uploads.live_stream_helper import resolve_youtube_live_url
        except ImportError:
            resolve_youtube_live_url = lambda u, max_height=720: None
    direct = resolve_youtube_live_url(youtube_url)
    if not direct:
        print("[INFO] YouTube oqimi aniqlanmadi (yt-dlp o'rnatilmagan yoki tarmoq yo'q); zaxira video.")
        return get_media(fallback_file)
    return capture_live_stream(direct, duration_sec, out_name, fallback_file)


def select_media_source(mode="public_url", filename="street_motion.mp4", live_stream_url=None,
                        duration_sec=8.0):
    """
    To'rtta media rejimi (qo'llanma, A.1-bo'lim):
      "public_url"  — ochiq manzildan yuklash (yoki Uploads/ dagi tayyor fayl)
      "live_stream" — RTSP / HLS / MJPEG / YouTube Live dan qisqa parcha yozib olish
      "upload"      — Google Colab'da foydalanuvchi faylini yuklash
      "calibrated"  — haqiqiy tezliklari (36, 54, 72 km/soat) ma'lum sinov videosi
    Har doim mavjud video fayl yo'lini qaytaradi.
    """
    if mode == "live_stream":
        url = live_stream_url or next(iter(PUBLIC_LIVE_STREAMS.values()), None)
        if not url:
            print("[INFO] Jonli oqim manzili berilmagan; zaxira video ishlatiladi.")
            return get_media("street_motion.mp4")
        if "youtube.com" in url or "youtu.be" in url:
            return capture_youtube_live(url, duration_sec)
        return capture_live_stream(url, duration_sec)
    if mode == "upload":
        up = upload_from_colab()
        return up if up and os.path.exists(up) else get_media("street_motion.mp4")
    if mode == "calibrated":
        try:
            import sys
            root = os.path.dirname(THIS_DIR)
            if root not in sys.path:
                sys.path.insert(0, root)
            from Solutions.Universal_Detector_Speed_Engine import make_calibrated_video
            return make_calibrated_video()
        except Exception as e:
            print(f"[INFO] Kalibrlangan sinov videosi yaratilmadi ({e}); zaxira video ishlatiladi.")
            return get_media("street_motion.mp4")
    return get_media(filename)
