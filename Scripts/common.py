# -*- coding: utf-8 -*-
"""
common.py — Task_Video loyihasining umumiy yordamchi funksiyalari.

Uchala qism (part1_ffmpeg.py, part2_tracking.py, part3_emotion.py) shu fayldan
foydalanadi: papka yo'llari, FFmpeg/FFprobe o'ramlari, real test videolarini
yuklab olish, konfiguratsiya (JSON) o'qish va YOLO natijalarini qulay ko'rinishga
keltirish.
"""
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

# ----------------------------------------------------------------------------
# 1. Papkalar
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent          # Task_Video/
VIDEO_DIR = ROOT / "Video"
OUT_DIR = ROOT / "Output_Video"
CONFIG_DIR = ROOT / "Config"
for _d in (VIDEO_DIR, OUT_DIR, CONFIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

# Qo'llanmadagi (1.4-bo'lim) rasmiy Intel IoT DevKit test videolari
_BASE = "https://github.com/intel-iot-devkit/sample-videos/raw/master/"
REAL_VIDEOS = {
    "street_person_bicycle_car.mp4": _BASE + "person-bicycle-car-detection.mp4",
    "pedestrians_walking.mp4": _BASE + "people-detection.mp4",
    "face_demographics_walking.mp4": _BASE + "face-demographics-walking.mp4",
}
STREET = "street_person_bicycle_car.mp4"
PEDESTRIANS = "pedestrians_walking.mp4"
FACES = "face_demographics_walking.mp4"


def log(msg):
    print(f"[Task_Video] {msg}", flush=True)


# ----------------------------------------------------------------------------
# 2. Videolar
# ----------------------------------------------------------------------------
def download_real_videos(force=False):
    """Real test videolarini ./Video/ papkasiga yuklab oladi va har fayl bo'yicha hisobot beradi."""
    bor = yangi = xato = 0
    for name, url in REAL_VIDEOS.items():
        dst = VIDEO_DIR / name
        if dst.exists() and dst.stat().st_size > 10_000 and not force:
            log(f"  bor: Video/{name} ({dst.stat().st_size / 1e6:.1f} MB) - qayta yuklanmaydi")
            bor += 1
            continue
        tmp = VIDEO_DIR / (name + ".part")
        ok = False
        # avval to'g'ridan-to'g'ri fayl serveri, bo'lmasa github.com orqali
        for u in (url.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/raw/master/", "/master/"), url):
            log(f"Yuklanmoqda: {name}  <-  {u.split('/')[2]}")
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (Task_Video)"})
                with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
                if tmp.stat().st_size < 10_000:
                    raise OSError("fayl juda kichik keldi")
                tmp.replace(dst)
                log(f"  yuklandi: Video/{name} ({dst.stat().st_size / 1e6:.1f} MB)")
                ok = True
                break
            except Exception as e:                          # internet yo'q, manzil yopiq va h.k.
                log(f"  ! Yuklab bo'lmadi: {type(e).__name__}: {e}")
                if tmp.exists():
                    tmp.unlink()
        yangi += ok
        xato += not ok
    if xato:
        log(f"NATIJA: {xato} ta video yuklanmadi (internet yoki manzilni tekshiring; videoni qo'lda Video/ ga "
            f"joylash ham mumkin). Mavjud: {bor}, yangi yuklandi: {yangi}.")
    elif yangi:
        log(f"NATIJA: {yangi} ta video yuklandi, {bor} tasi oldindan bor edi. Video/ tayyor.")
    else:
        log(f"NATIJA: hamma test videolari ({bor} ta) allaqachon Video/ papkasida - yuklash kerak emas.")


def list_videos(folder=VIDEO_DIR):
    return sorted(p for p in Path(folder).iterdir()
                  if p.suffix.lower() in VIDEO_EXTS and p.is_file())


def override_video():
    """
    TV_VIDEO muhit o'zgaruvchisi berilgan bo'lsa (veb paneldan tanlangan yoki
    yuklangan video), barcha bir videoli topshiriqlar shu videoda ishlaydi.
    """
    ov = os.environ.get("TV_VIDEO", "").strip()
    if not ov:
        return None
    for q in (Path(ov), VIDEO_DIR / ov):
        if q.is_file():
            return q
    log(f"! TV_VIDEO='{ov}' topilmadi, standart video ishlatiladi.")
    return None


def get_video(name=STREET):
    """
    So'ralgan videoni qaytaradi. Topilmasa — avval yuklab olishga urinadi,
    bo'lmasa ./Video/ papkasidagi birinchi videoni oladi (o'z videongiz bilan
    ham ishlashi uchun).
    """
    ov = override_video()
    if ov is not None:
        log(f"Sinov videosi: {ov.name}")
        return ov
    p = Path(name)
    if p.is_file():
        return p
    p = VIDEO_DIR / name
    if p.is_file():
        return p
    if name in REAL_VIDEOS:
        download_real_videos()
        if p.is_file():
            return p
    vids = list_videos()
    if not vids:
        sys.exit("XATO: ./Video/ papkasida video yo'q. Avval "
                 "`python Scripts/part1_ffmpeg.py --download` ni ishga tushiring "
                 "yoki o'zingizning .mp4 faylingizni ./Video/ ga joylang.")
    log(f"'{name}' topilmadi, o'rniga '{vids[0].name}' ishlatiladi.")
    return vids[0]


# ----------------------------------------------------------------------------
# 3. FFmpeg / FFprobe
# ----------------------------------------------------------------------------
def need_ffmpeg():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit("XATO: ffmpeg/ffprobe topilmadi. Colab: `!apt -y install ffmpeg`.")


def run(cmd, check=True, cwd=None):
    """Buyruqni ishga tushiradi, (returncode, stdout, stderr) qaytaradi."""
    cmd = [str(c) for c in cmd]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if check and r.returncode != 0:
        raise RuntimeError(f"Buyruq xato bilan tugadi:\n  {' '.join(cmd)}\n"
                           f"{r.stderr[-1500:]}")
    return r.returncode, r.stdout, r.stderr


def ffmpeg(*args, check=True, cwd=None):
    return run(["ffmpeg", "-hide_banner", "-y", *args], check=check, cwd=cwd)


def ffprobe_json(path):
    """ffprobe -show_format -show_streams natijasini dict ko'rinishida qaytaradi."""
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", "-show_streams", str(path)])
    return json.loads(out)


def frac(s):
    """'30000/1001' ko'rinishidagi kasrni o'nlik songa o'tkazadi."""
    try:
        if "/" in str(s):
            a, b = str(s).split("/")
            return float(a) / float(b) if float(b) else 0.0
        return float(s)
    except (ValueError, TypeError):
        return 0.0


def video_info(path):
    """Videoning qisqa texnik pasporti."""
    meta = ffprobe_json(path)
    v = next((s for s in meta["streams"] if s.get("codec_type") == "video"), None)
    if v is None:
        raise RuntimeError(f"{path}: video oqimi topilmadi")
    a = next((s for s in meta["streams"] if s.get("codec_type") == "audio"), None)
    fmt = meta.get("format", {})
    fps = frac(v.get("r_frame_rate", "0/1"))
    avg_fps = frac(v.get("avg_frame_rate", "0/1"))
    duration = float(v.get("duration") or fmt.get("duration") or 0)
    nb = v.get("nb_frames")
    frames = int(nb) if nb and str(nb).isdigit() else int(round(duration * (avg_fps or fps)))
    return {
        "file": Path(path).name,
        "codec": v.get("codec_name"),
        "pix_fmt": v.get("pix_fmt"),
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": round(fps, 3),
        "avg_fps": round(avg_fps, 3),
        "r_frame_rate": v.get("r_frame_rate"),
        "duration_s": round(duration, 3),
        "total_frames": frames,
        "bitrate_kbps": round(float(v.get("bit_rate") or fmt.get("bit_rate") or 0) / 1000, 1),
        "size_mb": round(float(fmt.get("size", 0)) / 1024 / 1024, 3),
        "has_audio": a is not None,
        "audio_codec": a.get("codec_name") if a else None,
    }


def to_h264(src, dst, crf=23, remove_src=False):
    """OpenCV (mp4v) videosini brauzerga mos H.264/yuv420p ga o'tkazadi."""
    ffmpeg("-i", src, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", crf,
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
           "-movflags", "+faststart", "-an", dst)
    if remove_src:
        Path(src).unlink(missing_ok=True)
    return Path(dst)


def size_kb(p):
    return round(Path(p).stat().st_size / 1024, 1)


# ----------------------------------------------------------------------------
# 4. Konfiguratsiya (Config/*.json bo'lsa o'qiladi, bo'lmasa standart qiymatlar)
# ----------------------------------------------------------------------------
def load_json(name, default=None):
    p = CONFIG_DIR / name
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            log(f"! {name} noto'g'ri JSON ({e}), standart qiymatlar olinadi.")
    return default if default is not None else {}


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Saqlandi: {path}")


DEFAULT_VIDEO_CFG = {
    "model": "yolov8n.pt",
    "conf": 0.30,
    "imgsz": 640,
    "tracker": "bytetrack.yaml",
    "min_track_frames": 3,
    "emotion_interval": 10,
    "ema_alpha": 0.6,
    "alert_conf": 0.65,
    "interaction_px": 150,
    "max_frames": 0,              # 0 = butun video
    "clip_model": "openai/clip-vit-base-patch32",
    "ffmpeg_crf": 23,
}


def video_cfg(path=None):
    cfg = dict(DEFAULT_VIDEO_CFG)
    if path and Path(path).is_file():
        user = json.loads(Path(path).read_text(encoding="utf-8"))
    else:
        user = load_json("video_config.json", {})
    for k, v in user.items():
        if not isinstance(v, dict):
            cfg[k] = v
    # qo'llanmadagi bosh harfli nomlar bilan ham ishlaydi (MIN_TRACK_FRAMES ...)
    for k in list(cfg):
        if k.upper() in user:
            cfg[k] = user[k.upper()]
    return cfg


# COCO: 0 — person; 14..23 — bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
_cls = load_json("classes_uz.json", {})
PERSON_ID = int(_cls.get("person_id", 0))
ANIMAL_IDS = set(int(i) for i in _cls.get("animal_ids", range(14, 24)))
UZ_NAMES = {
    "person": "odam", "bicycle": "velosiped", "car": "avtomobil", "motorcycle": "mototsikl",
    "bus": "avtobus", "truck": "yuk mashinasi", "bird": "qush", "cat": "mushuk",
    "dog": "it", "horse": "ot", "sheep": "qo'y", "cow": "sigir", "elephant": "fil",
    "bear": "ayiq", "zebra": "zebra", "giraffe": "jirafa", "backpack": "ryukzak",
    "handbag": "sumka", "umbrella": "soyabon", "traffic light": "svetofor",
}
if isinstance(_cls.get("names_uz"), dict):
    UZ_NAMES.update(_cls["names_uz"])

# Toifa ranglari (BGR): Odam — yashil, Hayvon — to'q sariq, Obyekt — ko'k
CAT_COLORS = {"Odam": (0, 200, 0), "Hayvon": (0, 140, 255), "Obyekt": (255, 100, 0)}


def category(cls_id):
    if cls_id == PERSON_ID:
        return "Odam"
    if cls_id in ANIMAL_IDS:
        return "Hayvon"
    return "Obyekt"


def zones_cfg(width, height):
    """Chiziq va ROI zona koordinatalari. Config bo'lmasa kadr o'lchamidan hisoblanadi."""
    z = load_json("zones_lines.json", {})
    line = z.get("counting_line") or [[0, int(height * 0.55)], [width, int(height * 0.55)]]
    poly = z.get("roi_polygon") or [
        [int(width * 0.25), int(height * 0.35)], [int(width * 0.75), int(height * 0.35)],
        [int(width * 0.90), int(height * 0.95)], [int(width * 0.10), int(height * 0.95)]]
    return {
        "counting_line": [tuple(map(int, line[0])), tuple(map(int, line[1]))],
        "roi_polygon": [tuple(map(int, p)) for p in poly],
        "social_distance_px": int(z.get("social_distance_px", 110)),
    }


# ----------------------------------------------------------------------------
# 5. YOLO yordamchilari
# ----------------------------------------------------------------------------
def load_yolo(weights="yolov8n.pt"):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("XATO: ultralytics o'rnatilmagan. `pip install -q ultralytics lapx`")
    return YOLO(weights)


def parse_result(res, names=None):
    """
    Ultralytics natijasini oddiy lug'atlar ro'yxatiga o'tkazadi:
    {x1,y1,x2,y2,cx,cy,cls,name,conf,tid,cat}
    """
    dets = []
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return dets
    names = names or res.names
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(cls)
    for (x1, y1, x2, y2), c, p, t in zip(xyxy, cls, conf, ids):
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        dets.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "cx": (x1 + x2) // 2, "cy": (y1 + y2) // 2,
            "cls": int(c), "name": names[int(c)], "conf": float(p),
            "tid": int(t) if t is not None else None, "cat": category(int(c)),
        })
    return dets


def draw_label(frame, text, x, y, color, scale=0.5):
    """Ramka ustiga fonli yozuv chizadi."""
    import cv2
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(y, th + 6)
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 4, y), color, -1)
    cv2.putText(frame, text, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(frame, lines, x=10, y=10, w=340, alpha=0.75):
    """Yuqori chap burchakda yarim shaffof statistika paneli."""
    import cv2
    h = 22 * len(lines) + 16
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (25, 25, 25), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (x + 10, y + 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)


class H264Writer:
    """OpenCV bilan mp4v yozib, yopilganda FFmpeg orqali H.264 ga o'tkazadi."""

    def __init__(self, out_path, fps, size):
        import cv2
        self.out = Path(out_path)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.out.with_name(self.out.stem + "_raw.mp4")
        self.vw = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"),
                                  fps or 25, size)
        self.n = 0

    def write(self, frame):
        self.vw.write(frame)
        self.n += 1

    def close(self):
        self.vw.release()
        if self.n == 0:
            self.tmp.unlink(missing_ok=True)
            return None
        to_h264(self.tmp, self.out, remove_src=True)
        log(f"Saqlandi: {self.out}  ({self.n} kadr)")
        return self.out


def run_tasks(tasks, argv=None, title=""):
    """Umumiy CLI: --task 1 5 7 | --all | --list | --download"""
    import argparse
    ap = argparse.ArgumentParser(description=title)
    ap.add_argument("--task", "-t", type=int, nargs="+", help="topshiriq raqam(lar)i")
    ap.add_argument("--all", action="store_true", help="barcha topshiriqlar")
    ap.add_argument("--list", action="store_true", help="topshiriqlar ro'yxati")
    ap.add_argument("--download", action="store_true", help="real test videolarini yuklash")
    a = ap.parse_args(argv)
    if a.download:
        download_real_videos()
    if a.list or not (a.task or a.all or a.download):
        print(title)
        for n, f in sorted(tasks.items()):
            print(f"  {n:02d}  {(f.__doc__ or '').strip().splitlines()[0]}")
        return
    todo = sorted(tasks) if a.all else (a.task or [])
    failed = []
    for n in todo:
        if n not in tasks:
            log(f"{n}-topshiriq bu faylda yo'q.")
            continue
        print("\n" + "=" * 78)
        print(f"TOPSHIRIQ {n:02d}: {(tasks[n].__doc__ or '').strip().splitlines()[0]}")
        print("=" * 78)
        try:
            tasks[n]()
        except SystemExit as e:
            log(str(e))
            failed.append(n)
        except Exception as e:                       # bitta xato qolganlarini to'xtatmasin
            log(f"! {n}-topshiriqda xato: {type(e).__name__}: {e}")
            failed.append(n)
    if failed:
        log(f"Bajarilmagan topshiriqlar: {failed}")
