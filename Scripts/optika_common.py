# -*- coding: utf-8 -*-
"""
optika_common.py — "Optika" kategoriyasining (Videodagi harakatni tahlil qilish:
optik oqim, kuzatish va tezlik, stereo 3D) umumiy yordamchilari.

Bu kategoriya eski 60 ta topshiriqdan alohida:
    media   -> ./Uploads/          (qo'llanmadagi fayl nomlari bilan)
    natija  -> ./Output_Optika/
    kod     -> Scripts/optika1_flow.py, optika2_tracking.py, optika3_stereo.py

Internet bo'lsa media fayllar rasmiy OpenCV / Intel manzillaridan yuklanadi.
Yuklab bo'lmasa, har bir fayl o'rniga SINTETIK nusxa yaratiladi, shunda barcha
topshiriqlar oflayn ham ishlaydi (jurnalda "sintetik" deb yoziladi).
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


def _safe_console():
    """Windows'da eski kodirovkali (cp866/cp1251) yoki faylga yo'naltirilgan chiqishda maxsus belgilar
    (—, →, ×) UnicodeEncodeError bermasligi uchun: terminalda belgilar almashtiriladi, faylga/panelga
    yo'naltirilganda esa UTF-8 yoziladi."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


_safe_console()

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
UP = ROOT / "Uploads"
OUT = ROOT / "Output_Optika"
for _d in (UP, OUT):
    _d.mkdir(parents=True, exist_ok=True)

_CV = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/"
_INTEL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
# Uploads/ dagi nom -> yuklab olinadigan manzillar (birinchisi ishlamasa keyingisi)
MEDIA_URLS = {
    "frame1.png": [_CV + "basketball1.png"],
    "frame2.png": [_CV + "basketball2.png"],
    "street_motion.mp4": [_INTEL + "car-detection.mp4", _CV + "slow_traffic_small.mp4"],
    "multi_object_tracking.mp4": [_CV + "vtest.avi", _INTEL + "person-bicycle-car-detection.mp4"],
    "stereo_left.png": [_CV + "tsukuba_l.png"],
    "stereo_right.png": [_CV + "tsukuba_r.png"],
    "calib_checkerboard.png": [_CV + "left01.jpg"],
    "calib_02.png": [_CV + "left02.jpg"], "calib_03.png": [_CV + "left03.jpg"],
    "calib_04.png": [_CV + "left04.jpg"], "calib_05.png": [_CV + "left05.jpg"],
    "calib_06.png": [_CV + "left06.jpg"],
}
VIDEO_NAMES = ("street_motion.mp4", "multi_object_tracking.mp4")
SYNTH_MARK = UP / ".synthetic.json"          # qaysi fayllar sintetik ekanini eslab qoladi

F_PX, BASELINE = 500.0, 0.12                 # qo'llanmadagi stereo parametrlar: f = 500 px, B = 0.12 m


def log(msg):
    print(f"[Optika] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Natijalarni saqlash
# ---------------------------------------------------------------------------
def save_json(name, data):
    p = OUT / name
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_np), encoding="utf-8")
    log(f"Saqlandi: {p}")
    return p


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_csv(name, header, rows):
    p = OUT / name
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    log(f"Saqlandi: {p}  ({len(rows)} qator)")
    return p


def save_img(name, img):
    p = OUT / name
    cv2.imwrite(str(p), img)
    log(f"Saqlandi: {p}")
    return p


def table(header, rows):
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)] if rows else \
        [len(str(h)) for h in header]
    print(" | ".join(str(h).ljust(w) for h, w in zip(header, widths)))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))
    for r in rows:
        print(" | ".join(c.ljust(w) for c, w in zip(r, widths)))


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def savefig(plt, name, dpi=120):
    p = OUT / name
    plt.tight_layout()
    plt.savefig(p, dpi=dpi)
    plt.close("all")
    log(f"Saqlandi: {p}")
    return p


class VW:
    """mp4v yozadi; ffmpeg bo'lsa yopilganda brauzerga mos H.264 ga o'tkazadi."""

    def __init__(self, name, fps, size):
        self.out = OUT / name
        self.tmp = self.out.with_name(self.out.stem + "_raw.mp4")
        self.size = (int(size[0]) // 2 * 2, int(size[1]) // 2 * 2)
        self.vw = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps or 25,
                                  self.size)
        self.n = 0

    def write(self, frame):
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        self.vw.write(frame)
        self.n += 1

    def close(self):
        self.vw.release()
        if self.n == 0:
            self.tmp.unlink(missing_ok=True)
            return None
        ok = False
        if shutil.which("ffmpeg"):
            r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i",
                                str(self.tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf",
                                "23", "-movflags", "+faststart", "-an", str(self.out)],
                               capture_output=True)
            ok = r.returncode == 0
        if ok:
            self.tmp.unlink(missing_ok=True)
        else:
            self.tmp.replace(self.out)
        log(f"Saqlandi: {self.out}  ({self.n} kadr)")
        return self.out


def max_frames(default=300):
    """Qayta ishlanadigan kadrlar chegarasi: TV_MAX_FRAMES bo'lsa o'sha, bo'lmasa `default`."""
    v = int(os.environ.get("TV_MAX_FRAMES", 0) or 0)
    return v if v > 0 else default


def read_frames(path, limit=None, width=640, gray=False):
    """Videoni kadr-bakadr o'qiydi (kengligi `width` gacha kichraytirib). yield idx, frame"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Video ochilmadi: {path}")
    limit = limit or max_frames()
    i = 0
    while i < limit:
        ok, f = cap.read()
        if not ok:
            break
        if width and f.shape[1] > width:
            s = width / f.shape[1]
            f = cv2.resize(f, (width, int(f.shape[0] * s) // 2 * 2))
        yield i, (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if gray else f)
        i += 1
    cap.release()


def _stop_reader(reader, wait=0.4):
    """ThreadedStreamReader ni xavfsiz to'xtatadi: avval fon oqimi o'qishni tugatishi kutiladi, keyin
    kamera yopiladi (aks holda o'qish paytida release() FFmpeg ichida yiqilishga olib kelishi mumkin)."""
    import time as _t
    reader.stopped = True
    if wait:
        _t.sleep(wait)
    try:
        if reader.cap is not None:
            reader.cap.release()
    except Exception:
        pass


def live_or_file(path, width=640):
    """
    Yakuniy mini-loyihalar (1.20, 2.20) uchun kadr manbai.
    TV_STREAM muhit o'zgaruvchisida RTSP / HLS / MJPEG / YouTube Live manzili berilsa, kurs arxividagi
    Uploads/live_stream_helper.ThreadedStreamReader orqali 0-kechikishli jonli oqim o'qiladi
    (TV_STREAM_SECONDS soniya, standart 10); oqim ochilmasa yoki berilmagan bo'lsa — fayldan o'qiladi.
    Qaytaradi: (kadrlar generatori, fps, manba nomi, jonlimi)
    """
    url = os.environ.get("TV_STREAM", "").strip()
    if url:
        try:
            if str(UP) not in sys.path:
                sys.path.insert(0, str(UP))
            from live_stream_helper import ThreadedStreamReader
            reader = ThreadedStreamReader(url, fallback_file=Path(str(path)).name)   # hali start() qilinmagan
            if reader.is_live_stream:
                reader.start()
                seconds = float(os.environ.get("TV_STREAM_SECONDS", 10) or 10)
                log(f"Jonli oqim: {url}  ({seconds:.0f} soniya, ThreadedStreamReader)")

                def gen():
                    import time as _t
                    t0, i, last = _t.time(), 0, -1
                    while _t.time() - t0 < seconds and not reader.stopped:
                        if reader.frames_read == last:             # yangi kadr kelmagan
                            _t.sleep(0.005)
                            continue
                        last = reader.frames_read
                        ok, f = reader.read()                      # faqat eng so'nggi kadr (eskilari tashlanadi)
                        if not ok:
                            continue
                        if width and f.shape[1] > width:
                            sc = width / f.shape[1]
                            f = cv2.resize(f, (width, int(f.shape[0] * sc) // 2 * 2))
                        yield i, f
                        i += 1
                    _stop_reader(reader, wait=0.4)
                return gen(), 25.0, url, True
            _stop_reader(reader, wait=0)                       # fon oqimi ishga tushmagan — darhol yopiladi
            log("Jonli oqim ochilmadi — fayldagi videoga o'tildi.")
        except Exception as e:
            log(f"Jonli oqimni o'qib bo'lmadi ({type(e).__name__}: {e}) — fayldagi videoga o'tildi.")
    return read_frames(path, width=width), video_fps(path), Path(str(path)).name, False


def video_fps(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return fps if 1 < fps < 240 else 25.0


def put(img, text, org=(10, 24), color=(255, 255, 255), scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def id_color(i):
    rng = np.random.default_rng(int(i) * 7919 + 13)
    return tuple(int(c) for c in rng.integers(70, 255, 3))


def flow_to_bgr(flow, max_mag=None):
    """Zich oqim -> HSV rang: yo'nalish = Hue, tezlik = Value."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    m = max_mag or max(float(np.percentile(mag, 99)), 1e-3)
    hsv[..., 2] = np.clip(mag / m * 255, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ---------------------------------------------------------------------------
# Sintetik media (internet bo'lmaganda)
# ---------------------------------------------------------------------------
def texture(h, w, seed=0, color=True):
    """Burchaklarga boy tasodifiy tekstura (optik oqim va stereo uchun qulay)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h // 8 + 1, w // 8 + 1, 3)).astype(np.uint8)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    fine = rng.integers(0, 255, (h, w, 3)).astype(np.uint8)
    img = cv2.addWeighted(img, 0.6, fine, 0.4, 0)
    for _ in range(40):
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.circle(img, p, int(rng.integers(6, 28)), c, -1)
        else:
            q = (p[0] + int(rng.integers(10, 60)), p[1] + int(rng.integers(10, 60)))
            cv2.rectangle(img, p, q, c, -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img if color else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _keep(name, img):
    """Sintetik faylni faqat u hali mavjud bo'lmasa yozadi (mavjud real faylni buzmaydi)."""
    p = UP / name
    if not (p.is_file() and p.stat().st_size > 0):
        cv2.imwrite(str(p), img)


def _synth_frames():
    a = texture(480, 640, seed=1)
    m = np.float32([[1, 0, 1.5], [0, 1, 0.8]])                 # ma'lum siljish (1.5, 0.8) px
    b = cv2.warpAffine(a, m, (640, 480), borderMode=cv2.BORDER_REFLECT)
    _keep("frame1.png", a)
    _keep("frame2.png", b)


def _write_video(path, frames, fps=25):
    h, w = frames[0].shape[:2]
    tmp = Path(str(path) + ".raw.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    if shutil.which("ffmpeg") and subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(tmp), "-c:v",
             "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-an", str(path)],
            capture_output=True).returncode == 0:
        tmp.unlink(missing_ok=True)
    else:
        tmp.replace(path)


def _synth_street(n=200):
    """Titroq kamera + mustaqil harakatlanuvchi 'avtomobil' (to'rtburchak)."""
    rng = np.random.default_rng(3)
    big = texture(720, 1100, seed=5)
    frames, ox, oy, ang = [], 200.0, 120.0, 0.0
    for i in range(n):
        ox += 0.9 + rng.normal(0, 2.2)                         # sekin panorama + titrash
        oy += rng.normal(0, 2.0)
        ang = 0.8 * np.sin(i / 9.0) + rng.normal(0, 0.25)
        ox, oy = float(np.clip(ox, 40, 420)), float(np.clip(oy, 40, 200))
        canvas = big.copy()
        cx = 250 + i * 3.0                                     # avtomobil dunyoda harakatlanadi
        cv2.rectangle(canvas, (int(cx), 330), (int(cx) + 90, 380), (30, 30, 200), -1)
        cv2.rectangle(canvas, (int(cx) + 15, 315), (int(cx) + 70, 332), (220, 220, 240), -1)
        m = cv2.getRotationMatrix2D((ox + 320, oy + 240), ang, 1.0)
        m[0, 2] -= ox
        m[1, 2] -= oy
        frames.append(cv2.warpAffine(canvas, m, (640, 480), borderMode=cv2.BORDER_REFLECT))
    _write_video(UP / "street_motion.mp4", frames)


def synth_mot(n=200, w=640, h=480, seed=7, with_frames=True):
    """
    Ground-truth'li ko'p obyektli sahna: rangli 'piyodalar' markazda kesishadi.
    Qaytaradi: frames (yoki None), gt = [ {id: [x1,y1,x2,y2]} har kadr uchun ]
    """
    bg = cv2.GaussianBlur(texture(h, w, seed=seed), (9, 9), 0)
    bg = (bg * 0.45 + 90).astype(np.uint8)
    # (boshlanish x, y, vx, vy, eni, bo'yi, rang) — juftliklar markazda qisqa vaqt kesishadi
    objs = [(-20, 150, 4.0, 0.0, 34, 70, (40, 40, 220)), (w + 20, 158, -4.0, 0.0, 34, 70, (40, 200, 40)),
            (-150, 345, 3.6, 0.0, 34, 70, (220, 120, 30)), (w + 150, 352, -3.6, 0.0, 34, 70, (30, 200, 220)),
            (330, -260, 0.0, 3.4, 34, 70, (200, 40, 200))]
    frames, gt = [], []
    for i in range(n):
        f = bg.copy() if with_frames else None
        cur = {}
        for k, (x0, y0, vx, vy, bw, bh, col) in enumerate(objs, 1):
            cx, cy = x0 + vx * i, y0 + vy * i
            x1, y1, x2, y2 = int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)
            top = y1 - 19                                       # bosh (doira) bilan birga
            if x2 < 12 or y2 < 12 or x1 > w - 12 or top > h - 12:
                continue
            cur[k] = [max(x1, 0), max(top, 0), min(x2, w - 1), min(y2, h - 1)]
            if with_frames:
                cv2.rectangle(f, (x1, y1), (x2, y2), col, -1)
                cv2.circle(f, (int(cx), y1 - 9), 10, tuple(int(c * 0.8) for c in col), -1)
        frames.append(f)
        gt.append(cur)
    return (frames if with_frames else None), gt


def synth_stereo(textureless=False, w=640, h=480, seed=11):
    """
    Qatlamli stereo sahna (f = 500 px, B = 0.12 m): devor 5.0 m, ikki obyekt 2.5 m va 1.5 m.
    Qaytaradi: left, right (BGR), gt_disp (float32, chap tasvir uchun), layers ro'yxati.
    """
    layers = [  # nom, Z (m), to'rtburchak (x1, y1, x2, y2) chap tasvirda
        ("devor", 5.0, (0, 0, w, h)),
        ("quti_2.5m", 2.5, (90, 150, 270, 400)),
        ("quti_1.5m", 1.5, (380, 200, 560, 440)),
    ]
    left = np.zeros((h, w, 3), np.uint8)
    right = np.zeros((h, w, 3), np.uint8)
    gt = np.zeros((h, w), np.float32)
    for k, (name, z, (x1, y1, x2, y2)) in enumerate(layers):
        d = int(round(F_PX * BASELINE / z))
        tex = texture(h, w + 80, seed=seed + k * 17)
        if textureless and k == 0:                             # deyarli tekis oq devor (juda zaif tekstura)
            weak = cv2.cvtColor(tex, cv2.COLOR_BGR2GRAY).astype(np.float32)
            weak = 170 + (weak - weak.mean()) * 0.05
            tex = cv2.cvtColor(np.clip(weak, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        patch = tex[y1:y2, x1:x2]
        left[y1:y2, x1:x2] = patch
        gt[y1:y2, x1:x2] = d
        if k == 0:                                             # fon: butun kenglik bo'yicha siljiydi
            right[:, :] = np.roll(tex[:, :w], -d, axis=1)
            right[:, w - d:] = tex[:, w:w + d]
        else:
            xr1, xr2 = max(x1 - d, 0), x2 - d
            right[y1:y2, xr1:xr2] = patch[:, (xr1 - (x1 - d)):]
    return left, right, gt, layers


def _synth_stereo_files():
    l, r, _, _ = synth_stereo()
    _keep("stereo_left.png", l)
    _keep("stereo_right.png", r)


def checkerboard_views(n=6, size=(640, 480), pattern=(9, 6), square=0.025):
    """Ma'lum K va turli holatlar bilan chizilgan sintetik shaxmat taxtasi tasvirlari."""
    w, h = size
    K = np.array([[560.0, 0, w / 2], [0, 560.0, h / 2], [0, 0, 1]])
    cols, rows = pattern[0] + 1, pattern[1] + 1               # kataklar soni
    px = 60
    board = np.full((rows * px + 2 * px, cols * px + 2 * px), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                board[px + r * px: px + (r + 1) * px, px + c * px: px + (c + 1) * px] = 0
    bw, bh = cols * square, rows * square
    # taxta burchaklari (hoshiya bilan) 3D da, markazi (0,0,0)
    m = square
    obj = np.float32([[-bw / 2 - m, -bh / 2 - m, 0], [bw / 2 + m, -bh / 2 - m, 0],
                      [bw / 2 + m, bh / 2 + m, 0], [-bw / 2 - m, bh / 2 + m, 0]])
    src = np.float32([[0, 0], [board.shape[1], 0], [board.shape[1], board.shape[0]],
                      [0, board.shape[0]]])
    poses = [((0.0, 0.0, 0.0), (0, 0, 0.45)), ((0.35, 0.0, 0.05), (0.02, 0, 0.5)),
             ((-0.3, 0.25, 0.0), (-0.03, 0.02, 0.5)), ((0.1, -0.4, 0.1), (0.03, -0.01, 0.48)),
             ((0.3, 0.3, -0.15), (0, 0.03, 0.55)), ((-0.25, -0.3, 0.2), (-0.02, -0.02, 0.52))]
    views = []
    for rv, tv in poses[:n]:
        img_pts, _ = cv2.projectPoints(obj, np.float32(rv), np.float32(tv), K, None)
        H = cv2.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
        v = cv2.warpPerspective(board, H, (w, h), borderValue=150)
        views.append(cv2.cvtColor(v, cv2.COLOR_GRAY2BGR))
    return views, K


def _synth_calib():
    views, _ = checkerboard_views()
    names = ["calib_checkerboard.png"] + [f"calib_{i:02d}.png" for i in range(2, 7)]
    for nme, v in zip(names, views):
        _keep(nme, v)


def _synth_mot_file():
    frames, _ = synth_mot()
    _write_video(UP / "multi_object_tracking.mp4", frames)


_SYNTH = {
    "frame1.png": _synth_frames, "frame2.png": _synth_frames,
    "street_motion.mp4": _synth_street, "multi_object_tracking.mp4": _synth_mot_file,
    "stereo_left.png": _synth_stereo_files, "stereo_right.png": _synth_stereo_files,
    "calib_checkerboard.png": _synth_calib,
}


def _synth_set():
    try:
        return set(json.loads(SYNTH_MARK.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return set()


def is_synthetic(name):
    return name in _synth_set()


def _mark(names, synthetic):
    s = _synth_set()
    s = (s | set(names)) if synthetic else (s - set(names))
    SYNTH_MARK.write_text(json.dumps(sorted(s)), encoding="utf-8")


# ---------------------------------------------------------------------------
# Media olish
# ---------------------------------------------------------------------------
def _download(name):
    dst = UP / name
    for url in MEDIA_URLS.get(name, []):
        tmp = UP / (name + ".part")
        try:
            log(f"Yuklanmoqda: {name}  <-  {url.rsplit('/', 1)[-1]}")
            with urllib.request.urlopen(url, timeout=25) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            if tmp.stat().st_size < 2000:
                raise IOError("fayl juda kichik")
            src_ext = Path(url).suffix.lower()
            if name.endswith(".mp4") and src_ext != ".mp4":      # masalan vtest.avi -> mp4
                if shutil.which("ffmpeg") and subprocess.run(
                        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(tmp),
                         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-an", "-f",
                         "mp4", str(dst)], capture_output=True).returncode == 0:
                    tmp.unlink(missing_ok=True)
                else:
                    tmp.replace(dst)                             # OpenCV baribir o'qiy oladi
            elif Path(name).suffix.lower() != src_ext:           # jpg -> png
                img = cv2.imread(str(tmp))
                if img is None:
                    raise IOError("rasm o'qilmadi")
                cv2.imwrite(str(dst), img)
                tmp.unlink(missing_ok=True)
            else:
                tmp.replace(dst)
            _mark([name], False)
            return True
        except Exception as e:                                   # tarmoq yo'q, 404 va h.k.
            tmp.unlink(missing_ok=True)
            log(f"  ! yuklab bo'lmadi: {type(e).__name__}")
    return False


def ensure(name):
    """Uploads/<name> mavjudligini ta'minlaydi: bor -> yuklab olish -> sintetik."""
    p = UP / name
    if p.is_file() and p.stat().st_size > 0:
        return p
    if _download(name):
        return p
    if name in _SYNTH:
        before = {q.name for q in UP.iterdir()}
        _SYNTH[name]()
        made = sorted({q.name for q in UP.iterdir()} - before - {SYNTH_MARK.name})
        _mark(made or [name], True)
        log(f"  -> sintetik nusxa yaratildi: {', '.join(made) or name}")
        return p
    raise SystemExit(f"XATO: Uploads/{name} topilmadi va yaratib bo'lmadi.")


def download_all():
    """Barcha media fayllarni tayyorlaydi (yuklab oladi yoki sintetik yaratadi)."""
    bor = yangi = 0
    for name in MEDIA_URLS:
        oldin = (UP / name).is_file() and (UP / name).stat().st_size > 0
        if name.startswith("calib_0") and not (UP / name).is_file():
            if not _download(name) and not (UP / name).is_file():
                continue
        else:
            ensure(name)
        if oldin:
            log(f"  bor: Uploads/{name} - qayta yuklanmaydi")
            bor += 1
        else:
            yangi += 1
    syn = sorted(_synth_set())
    log(f"Sintetik fayllar: {', '.join(syn) if syn else 'yo`q (hammasi real)'}")
    if yangi:
        log(f"NATIJA: {yangi} ta fayl tayyorlandi, {bor} tasi oldindan bor edi. Uploads/ tayyor.")
    else:
        log(f"NATIJA: hamma Optika media fayllari ({bor} ta) allaqachon Uploads/ papkasida - yuklash kerak emas.")


def get_media(name):
    """
    Topshiriq uchun media yo'li. Video bo'lsa va TV_VIDEO berilgan bo'lsa (veb paneldan
    tanlangan yoki yuklangan video) — o'sha video qaytariladi.
    """
    if name in VIDEO_NAMES:
        ov = os.environ.get("TV_VIDEO", "").strip()
        if ov:
            for q in (Path(ov), ROOT / "Video" / ov, UP / ov):
                if q.is_file():
                    log(f"Sinov videosi: {q.name}")
                    return q
            log(f"! TV_VIDEO='{ov}' topilmadi, standart video ishlatiladi.")
    p = ensure(name)
    if is_synthetic(name):
        log(f"Media: {name} (SINTETIK nusxa — real fayl yuklanmagan)")
    return p


def load_gray_pair(a="frame1.png", b="frame2.png", width=640):
    g = []
    for n in (a, b):
        img = cv2.imread(str(get_media(n)))
        if img is None:
            raise SystemExit(f"XATO: {n} o'qilmadi")
        if width and img.shape[1] > width:
            s = width / img.shape[1]
            img = cv2.resize(img, (width, int(img.shape[0] * s)))
        g.append(img)
    return g[0], g[1], cv2.cvtColor(g[0], cv2.COLOR_BGR2GRAY), cv2.cvtColor(g[1], cv2.COLOR_BGR2GRAY)


def calib_images():
    """
    Kalibrlash tasvirlari. Bitta old tomondan olingan tasvirdan fokus masofasini aniqlab
    bo'lmaydi, shuning uchun 3 tadan kam bo'lsa, xuddi shu 9x6 taxtaning turli burchakdan
    ko'rinishlari (virtual kamera, f = 560 px) qo'shiladi va "sintetik" deb belgilanadi.
    """
    ensure("calib_checkerboard.png")
    def found():
        return sorted(p for p in UP.iterdir() if p.name.startswith("calib_")
                      and p.suffix.lower() in (".png", ".jpg"))
    if len(found()) < 3:
        views, _ = checkerboard_views()
        made = []
        for i, v in enumerate(views[1:], 2):
            name = f"calib_{i:02d}.png"
            if not (UP / name).is_file():
                cv2.imwrite(str(UP / name), v)
                made.append(name)
        if made:
            _mark(made, True)
            log(f"Kalibrlash uchun qo'shimcha sintetik ko'rinishlar yaratildi: {', '.join(made)}")
    return found()


# ---------------------------------------------------------------------------
# scipy bo'lmasa ham ishlashi uchun zaxira amalga oshirishlar (NumPy)
# ---------------------------------------------------------------------------
def _hungarian_numpy(cost):
    """
    Venger (Kuhn-Munkres) algoritmi, O(n^3). scipy.optimize.linear_sum_assignment bilan bir xil
    natija beradi: to'rtburchak matritsani ham qabul qiladi, (qator_indekslari, ustun_indekslari).
    """
    c = np.asarray(cost, dtype=float)
    if c.size == 0:
        return np.array([], int), np.array([], int)
    flip = c.shape[0] > c.shape[1]
    if flip:
        c = c.T
    n, m = c.shape                                             # n <= m
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], np.inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    rows = np.array([p[j] - 1 for j in range(1, m + 1) if p[j]], int)
    cols = np.array([j - 1 for j in range(1, m + 1) if p[j]], int)
    if flip:
        rows, cols = cols, rows
    order = np.argsort(rows)
    return rows[order], cols[order]


try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    linear_sum_assignment = _hungarian_numpy
    HAS_SCIPY = False


class _LMResult:
    def __init__(self, x, fun, nfev, message):
        self.x, self.fun, self.nfev, self.message = x, fun, nfev, message


def least_squares_lm(fun, x0, max_iter=60):
    """
    Levenberg-Marquardt. scipy bo'lsa scipy.optimize.least_squares(method="lm") chaqiriladi,
    bo'lmasa sonli yakobian bilan NumPy dagi zaxira LM ishlaydi.
    """
    if HAS_SCIPY:
        from scipy.optimize import least_squares
        return least_squares(fun, x0, method="lm")
    x = np.asarray(x0, float).copy()
    r = fun(x)
    cost, lam, nfev = float(r @ r), 1e-3, 1

    def jac(x, r):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            h = 1e-6 * max(1.0, abs(x[k]))
            xk = x.copy()
            xk[k] += h
            J[:, k] = (fun(xk) - r) / h
        return J
    for _ in range(max_iter):
        J = jac(x, r)
        nfev += len(x)
        g, H = J.T @ r, J.T @ J
        improved = False
        for _ in range(12):
            step = np.linalg.solve(H + lam * np.diag(np.maximum(np.diag(H), 1e-12)), -g)
            r_new = fun(x + step)
            nfev += 1
            c_new = float(r_new @ r_new)
            if c_new < cost:
                gain = cost - c_new
                x, r, cost, lam, improved = x + step, r_new, c_new, lam / 3, True
                break
            lam *= 4
        if not improved or gain < 1e-12 * max(cost, 1e-12):
            break
    return _LMResult(x, r, nfev, "NumPy zaxira LM (scipy o'rnatilmagan)")


def note_scipy():
    if not HAS_SCIPY:
        log("scipy topilmadi — NumPy dagi zaxira algoritm ishlatildi. Kurs talabiga to'liq mos bo'lishi "
            "uchun: pip install scipy")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_tasks(tasks, section, title, argv=None):
    """--task 5 7 | --all | --list | --download   (topshiriq raqami: 1..20)"""
    import argparse
    ap = argparse.ArgumentParser(description=title)
    ap.add_argument("--task", "-t", type=int, nargs="+", help="topshiriq raqam(lar)i, 1..20")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--download", action="store_true", help="Uploads/ media fayllarini tayyorlash")
    a = ap.parse_args(argv)
    if a.download:
        download_all()
    if a.list or not (a.task or a.all or a.download):
        print(title)
        for n, f in sorted(tasks.items()):
            print(f"  {section}.{n:<2d} {(f.__doc__ or '').strip().splitlines()[0]}")
        return
    failed = []
    for n in (sorted(tasks) if a.all else (a.task or [])):
        if n not in tasks:
            log(f"{section}.{n}-topshiriq yo'q (1..20).")
            continue
        print("\n" + "=" * 78)
        print(f"TOPSHIRIQ {section}.{n}: {(tasks[n].__doc__ or '').strip().splitlines()[0]}")
        print("=" * 78)
        try:
            tasks[n]()
        except SystemExit as e:
            log(str(e))
            failed.append(n)
        except Exception as e:
            import traceback
            traceback.print_exc()
            log(f"! {section}.{n}-topshiriqda xato: {type(e).__name__}: {e}")
            failed.append(n)
    if failed:
        log(f"Bajarilmagan topshiriqlar: {[f'{section}.{n}' for n in failed]}")
