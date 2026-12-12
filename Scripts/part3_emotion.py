# -*- coding: utf-8 -*-
"""
3-QISM (Topshiriq 41-60): Odam va hayvon emotsiyalarini multimodal aniqlash
(YOLOv8 + ByteTrack + OpenAI CLIP, sof PyTorch).

Ishga tushirish:
    pip install -q ultralytics lapx transformers
    python Scripts/part3_emotion.py --list
    python Scripts/part3_emotion.py --task 41 43 50
    python Scripts/part3_emotion.py --all

Modul sifatida (59-topshiriq):
    from part3_emotion import VideoMultimodalAnalyzer
    an = VideoMultimodalAnalyzer("Config/video_config.json")
    an.load_models(); an.process_video("Video/my.mp4"); an.export_reports()

MUHIM: CLIP zero-shot tasnifi emotsiyani taxminan baholaydi — bu o'quv mashqi,
real odamlar haqida qaror qabul qilish uchun ishonchli o'lchov emas.
"""
import csv
import math
import os
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import (ANIMAL_IDS, CAT_COLORS, FACES, OUT_DIR, PERSON_ID, UZ_NAMES, H264Writer,
                    draw_hud, draw_label, get_video, list_videos, load_json, load_yolo, log,
                    parse_result, run_tasks, save_json, video_cfg)

MAX_FRAMES = int(os.environ.get("TV_MAX_FRAMES", 0) or 0)

# ---------------------------------------------------------------------------
# Emotsiya tavsiflari (Config/emotions_spec.json bo'lsa — o'sha o'qiladi)
# ---------------------------------------------------------------------------
DEFAULT_HUMAN = {
    "Xursand": "a photo of a happy smiling person",
    "Xafa": "a photo of a sad unhappy person",
    "Jahldor": "a photo of an angry furious person",
    "Hayratda": "a photo of a surprised astonished person",
    "Qorqqan": "a photo of a scared frightened person",
    "Neytral": "a photo of a person with a calm neutral expression",
}
DEFAULT_ANIMAL = {
    "Quvnoq": "a photo of a happy playful animal",
    "Jahldor": "a photo of an angry aggressive animal baring its teeth",
    "Qorqqan": "a photo of a scared frightened animal",
    "Xafa": "a photo of a sad lonely animal",
    "Xotirjam": "a photo of a calm relaxed resting animal",
}


def _spec(key, default):
    """emotions_spec.json dagi turli yozilish shakllarini {label: prompt} ga keltiradi."""
    raw = load_json("emotions_spec.json", {}).get(key)
    if isinstance(raw, dict) and raw:
        return {str(k): (v if isinstance(v, str) else v.get("prompt", str(k))) for k, v in raw.items()}
    if isinstance(raw, list) and raw:
        if all(isinstance(x, dict) for x in raw):
            out = {}
            for x in raw:
                lab = x.get("label") or x.get("uz") or x.get("name")
                pr = x.get("prompt") or x.get("text") or x.get("en")
                if lab and pr:
                    out[str(lab)] = str(pr)
            if out:
                return out
        if all(isinstance(x, str) for x in raw) and len(raw) == len(default):
            return dict(zip(default.keys(), raw))
    return dict(default)


HUMAN_SPEC = _spec("human_emotions", DEFAULT_HUMAN)
ANIMAL_SPEC = _spec("animal_emotions", DEFAULT_ANIMAL)

POSITIVE = {"Xursand", "Quvnoq"}
NEGATIVE = {"Xafa", "Jahldor", "Qorqqan"}
EMO_COLORS = {                      # BGR
    "Xursand": (0, 200, 0), "Quvnoq": (0, 200, 0),          # yashil
    "Jahldor": (0, 0, 255),                                 # qizil
    "Xafa": (255, 100, 0),                                  # ko'k
    "Neytral": (150, 150, 150), "Xotirjam": (150, 150, 150),  # kulrang
    "Hayratda": (0, 215, 255),                              # sariq
    "Qorqqan": (200, 0, 200),                               # binafsha
}


# ---------------------------------------------------------------------------
# CLIP o'rami (TensorFlow/Keras ishlatilmaydi — faqat torch + transformers)
# ---------------------------------------------------------------------------
class ClipEngine:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None, half=False):
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError:
            raise SystemExit("XATO: `pip install -q torch transformers` kerak.")
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = bool(half and self.device == "cuda")
        self.name = model_name
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        if self.half:
            self.model = self.model.half()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def classify(self, images_bgr, prompts):
        """BGR tasvirlar ro'yxati + matn promptlari -> (n, k) ehtimolliklar matritsasi."""
        from PIL import Image
        torch = self.torch
        imgs = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in images_bgr]
        inputs = self.processor(text=list(prompts), images=imgs, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if self.half:
            inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.inference_mode():
            probs = self.model(**inputs).logits_per_image.float().softmax(dim=1)
        return probs.cpu().numpy()


# ---------------------------------------------------------------------------
# ROI yordamchilari (42-topshiriq)
# ---------------------------------------------------------------------------
_FACE = None


def _face_detector():
    """Haar Cascade yuz detektori; fayl topilmasa None (u holda doim yuqori tana rejimi)."""
    global _FACE
    if _FACE is None:
        name = "haarcascade_frontalface_default.xml"
        dirs = [getattr(getattr(cv2, "data", None), "haarcascades", ""), str(Path(__file__).parent),
                "/usr/share/opencv4/haarcascades/", "/usr/share/opencv/haarcascades/"]
        _FACE = False
        for d in dirs:
            f = Path(d) / name
            if d and f.is_file():
                det = cv2.CascadeClassifier(str(f))
                if not det.empty():
                    _FACE = det
                    break
        if _FACE is False:
            log(f"! {name} topilmadi — yuz qidirilmaydi, yuqori 55% tana rejimi ishlatiladi.")
    return _FACE or None


def safe_crop(frame, x1, y1, x2, y2, pad=0):
    """Kadr chegarasidan chiqmaydigan xavfsiz qirqish; bo'sh bo'lsa None."""
    h, w = frame.shape[:2]
    x1, y1 = max(int(x1) - pad, 0), max(int(y1) - pad, 0)
    x2, y2 = min(int(x2) + pad, w), min(int(y2) + pad, h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2]


def get_person_roi(crop):
    """
    Odam ramkasidan CLIP uchun eng ma'lumotli hududni qaytaradi:
      1) yuz topilsa — yuz (chetidan 20% zaxira bilan)      -> ("face")
      2) topilmasa   — ramkaning yuqori 55% (bosh va yelka)  -> ("upper")
    Har doim bo'sh bo'lmagan tasvir qaytadi.
    """
    if crop is None or crop.size == 0:
        return None, "empty"
    h, w = crop.shape[:2]
    det = _face_detector()
    if det is not None and h >= 40 and w >= 40:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                  minSize=(24, 24))
        if len(faces):
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            m = int(0.2 * max(fw, fh))
            roi = safe_crop(crop, fx, fy, fx + fw, fy + fh, pad=m)
            if roi is not None and roi.size > 0:
                return roi, "face"
    upper = crop[: max(int(h * 0.55), 1)]
    return (upper, "upper") if upper.size > 0 else (crop, "full")


# ---------------------------------------------------------------------------
# 59-topshiriq: yagona modulli klass
# ---------------------------------------------------------------------------
class VideoMultimodalAnalyzer:
    """YOLOv8 + ByteTrack + CLIP + HUD + FFmpeg H.264 — barcha bosqichlar bitta klassda."""

    def __init__(self, config_path=None, out_dir=OUT_DIR, clip=None):
        self.cfg = video_cfg(config_path)                 # barcha sozlamalar tashqi JSON dan
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.human, self.animal = HUMAN_SPEC, ANIMAL_SPEC
        self.yolo, self.clip = None, clip
        self._reset()

    def _reset(self):
        self.rows, self.track_meta, self.interactions = [], {}, []
        self.alerts, self.stats, self.fps = [], {}, 25.0

    # -- 1 ------------------------------------------------------------------
    def load_models(self):
        self.yolo = load_yolo(self.cfg["model"])
        if self.clip is None:
            self.clip = ClipEngine(self.cfg["clip_model"])
            log(f"CLIP yuklandi: {self.clip.name} ({self.clip.device})")
        return self

    # -- ichki --------------------------------------------------------------
    def _classify(self, jobs):
        """jobs: [(tid, kind, roi)] -> {tid: probs}. Har toifa uchun bitta CLIP chaqiruvi."""
        out = {}
        for kind, spec in (("Odam", self.human), ("Hayvon", self.animal)):
            part = [(t, r) for t, k, r in jobs if k == kind]
            if part:
                probs = self.clip.classify([r for _, r in part], list(spec.values()))
                out.update({t: p for (t, _), p in zip(part, probs)})
        return out

    def _meta(self, d, idx):
        return self.track_meta.setdefault(d["tid"], {
            "category": d["cat"], "class": d["name"], "first_frame": idx, "last_frame": idx,
            "emotions": Counter(), "best_conf": 0.0, "best_crop": None, "best_emotion": None,
            "flips_raw": 0, "flips_ema": 0, "_raw": None, "_ema": None})

    # -- 2 ------------------------------------------------------------------
    def process_video(self, video_path, out_name="multimodal_emotion.mp4", interval=None,
                      use_ema=True, write_video=True, max_frames=None):
        if self.yolo is None:
            self.load_models()
        else:
            self.yolo = load_yolo(self.cfg["model"])      # tracker ID larini noldan boshlash
        self._reset()
        cfg = self.cfg
        interval = int(interval or cfg["emotion_interval"])
        alpha = float(cfg["ema_alpha"])
        limit = max_frames if max_frames is not None else (MAX_FRAMES or int(cfg["max_frames"]))
        alerts_dir = self.out_dir / "Alerts"
        alerts_dir.mkdir(exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Video ochilmadi: {video_path}")
        fps = self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        W, H = int(cap.get(3)), int(cap.get(4))
        writer = H264Writer(self.out_dir / out_name, fps, (W, H)) if write_video else None
        cache = {}                       # emotion_cache: tid -> [frame_idx, label, conf, P]
        last_alert, last_inter = {}, {}
        clip_calls, idx, t0 = 0, 0, time.time()

        while True:
            ok, frame = cap.read()
            if not ok or (limit and idx >= limit):
                break
            res = self.yolo.track(frame, persist=True, tracker=cfg["tracker"], conf=cfg["conf"],
                                  verbose=False)[0]
            dets = [d for d in parse_result(res, self.yolo.names) if d["tid"] is not None]
            clean = frame.copy()                          # qirqish uchun toza nusxa

            # --- 45: faqat har `interval` kadrda CLIP chaqiriladi -----------
            jobs, crops = [], {}
            for d in dets:
                if d["cat"] == "Obyekt":
                    continue
                tid = d["tid"]
                if tid in cache and (idx - cache[tid][0]) < interval:
                    continue
                crop = safe_crop(clean, d["x1"], d["y1"], d["x2"], d["y2"])
                if crop is None:
                    continue
                roi = get_person_roi(crop)[0] if d["cat"] == "Odam" else crop
                if roi is not None and roi.size > 0:
                    jobs.append((tid, d["cat"], roi))
                    crops[tid] = roi
            if jobs:
                clip_calls += len(jobs)
                by_tid = {d["tid"]: d for d in dets}
                for tid, p in self._classify(jobs).items():
                    d = by_tid[tid]
                    labels = list((self.human if d["cat"] == "Odam" else self.animal).keys())
                    m = self._meta(d, idx)
                    raw_lbl = labels[int(np.argmax(p))]
                    # --- 46: EMA silliqlash  P_t = a*p_t + (1-a)*P_{t-1} ----
                    prev = cache[tid][3] if (tid in cache and use_ema) else None
                    P = alpha * p + (1 - alpha) * prev if prev is not None else p
                    lbl, conf = labels[int(np.argmax(P))], float(np.max(P))
                    if m["_raw"] is not None and m["_raw"] != raw_lbl:
                        m["flips_raw"] += 1
                    if m["_ema"] is not None and m["_ema"] != lbl:
                        m["flips_ema"] += 1
                    m["_raw"], m["_ema"] = raw_lbl, lbl
                    cache[tid] = [idx, lbl, conf, P]
                    if conf > m["best_conf"]:             # 55: eng ishonchli kadr parchasi
                        m["best_conf"], m["best_emotion"] = conf, lbl
                        m["best_crop"] = crops[tid].copy()

            # --- chizish, jurnal, hodisalar ---------------------------------
            human_emo, animal_emo, alert_now = Counter(), Counter(), []
            people, animals = [], []
            for d in dets:
                tid = d["tid"]
                if d["cat"] == "Obyekt":
                    cv2.rectangle(frame, (d["x1"], d["y1"]), (d["x2"], d["y2"]),
                                  CAT_COLORS["Obyekt"], 1)
                    continue
                if tid not in cache:
                    continue
                _, lbl, conf, _ = cache[tid]
                m = self._meta(d, idx)
                m["last_frame"] = idx
                m["emotions"][lbl] += 1                   # 47: emotsiyalar tarixi
                (human_emo if d["cat"] == "Odam" else animal_emo)[lbl] += 1
                (people if d["cat"] == "Odam" else animals).append((d, lbl, conf))
                color = EMO_COLORS.get(lbl, (255, 255, 255))      # 49: rang emotsiyaga qarab
                cv2.rectangle(frame, (d["x1"], d["y1"]), (d["x2"], d["y2"]), color, 2)
                if d["cat"] == "Odam":
                    text = f"#{tid} {lbl} {conf:.2f}"             # 43
                else:
                    text = f"#{tid} {d['name']} {d['conf']:.2f} | {lbl} {conf:.2f}"   # 44
                draw_label(frame, text, d["x1"], d["y1"], color)
                self.rows.append([idx, f"{idx / fps:.3f}", tid, d["cat"], d["name"], lbl,
                                  f"{conf:.4f}"])
                if lbl == "Jahldor" and conf > float(cfg["alert_conf"]):
                    alert_now.append((tid, d["cat"], conf))

            # --- 52: odam-hayvon yaqinlashuvi -------------------------------
            for (pd_, pl, pc) in people:
                for (ad, al, ac) in animals:
                    dist = math.dist((pd_["cx"], pd_["cy"]), (ad["cx"], ad["cy"]))
                    if dist < float(cfg["interaction_px"]):
                        cv2.line(frame, (pd_["cx"], pd_["cy"]), (ad["cx"], ad["cy"]),
                                 (0, 255, 255), 2)
                        key = (pd_["tid"], ad["tid"])
                        if idx - last_inter.get(key, -10 ** 9) >= fps:     # sekundiga 1 yozuv
                            last_inter[key] = idx
                            self.interactions.append({
                                "frame": idx, "time_s": round(idx / fps, 2),
                                "distance_px": round(dist, 1),
                                "person_id": pd_["tid"], "person_emotion": pl,
                                "person_conf": round(pc, 3),
                                "animal_id": ad["tid"], "animal_class": ad["name"],
                                "animal_emotion": al, "animal_conf": round(ac, 3)})

            # --- 48: HUD — joriy emotsiyalar taqsimoti ----------------------
            def fmt(c):
                return "[" + ", ".join(f"{k}:{v}" for k, v in c.most_common()) + "]" if c else "[]"
            draw_hud(frame, [f"Kadr: {idx}   t={idx / fps:.1f}s",
                             f"Odamlar: {sum(human_emo.values())} {fmt(human_emo)}",
                             f"Hayvonlar: {sum(animal_emo.values())} {fmt(animal_emo)}"],
                     w=min(W - 20, 520))

            # --- 51: ogohlantirish kadri ------------------------------------
            fresh = [a for a in alert_now if idx - last_alert.get(a[0], -10 ** 9) >= fps]
            if fresh:
                cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (0, 0, 255), 12)
                cv2.putText(frame, "OGOHLANTIRISH: Jahldor holat", (20, H - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
                name = f"alert_f{idx}.jpg"
                cv2.imwrite(str(alerts_dir / name), frame)
                for tid, cat, conf in fresh:
                    last_alert[tid] = idx
                    self.alerts.append({"frame": idx, "time_s": round(idx / fps, 2),
                                        "track_id": tid, "category": cat,
                                        "conf": round(conf, 3), "file": name})
            if writer:
                writer.write(frame)
            # uzoq ko'rinmagan ID larni keshdan o'chirish (xotira o'smasligi uchun)
            if idx % 100 == 0:
                for tid in [t for t, v in cache.items() if idx - v[0] > 100 + interval]:
                    del cache[tid]
            idx += 1

        cap.release()
        if writer:
            writer.close()
        dt = time.time() - t0
        self.stats = {"video": Path(video_path).name, "frames": idx, "fps_video": fps,
                      "seconds": round(dt, 2), "processing_fps": round(idx / max(dt, 1e-9), 2),
                      "emotion_interval": interval, "ema": use_ema, "clip_calls": clip_calls,
                      "alerts": len(self.alerts), "interactions": len(self.interactions)}
        log(f"{idx} kadr, {dt:.1f} s ({self.stats['processing_fps']} FPS), "
            f"CLIP chaqiruvlari: {clip_calls}")
        return self.stats

    # -- 3 ------------------------------------------------------------------
    def export_reports(self):
        od, fps = self.out_dir, self.fps
        with open(od / "emotion_log.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "time_s", "track_id", "category", "class", "emotion", "conf"])
            w.writerows(self.rows)
        log(f"Saqlandi: {od / 'emotion_log.csv'} ({len(self.rows)} qator)")

        summary = {}
        sorted_dir = od / "Sorted_Crops"
        if sorted_dir.exists():
            shutil.rmtree(sorted_dir)
        for tid, m in sorted(self.track_meta.items()):
            if not m["emotions"]:
                continue
            dom, n = m["emotions"].most_common(1)[0]              # 47: dominant emotsiya
            total = sum(m["emotions"].values())
            summary[f"ID_{tid}"] = {
                "category": m["category"], "class": m["class"],
                "dominant_emotion": dom, "dominant_share": round(n / total, 3),
                "emotions": dict(m["emotions"]),
                "emotions_seconds": {k: round(v / fps, 2) for k, v in m["emotions"].items()},
                "first_frame": m["first_frame"], "last_frame": m["last_frame"],
                "visible_seconds": round(total / fps, 2),
                "best_conf": round(m["best_conf"], 3),
                "label_flips_raw": m["flips_raw"], "label_flips_ema": m["flips_ema"]}
            if m["best_crop"] is not None:                        # 55: papkalarga saralash
                d = sorted_dir / m["best_emotion"]
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"ID_{tid}_{m['category']}_{m['best_conf']:.2f}.jpg"),
                            m["best_crop"])
        save_json(od / "unique_entities_summary.json", summary)
        save_json(od / "summary.json", {"stats": self.stats, "entities": summary})
        save_json(od / "interactions.json", self.interactions)
        save_json(od / "alerts.json", self.alerts)
        return summary


# ---------------------------------------------------------------------------
# Topshiriqlar
# ---------------------------------------------------------------------------
_CLIP = {}


def _clip(name=None):
    name = name or video_cfg()["clip_model"]
    if name not in _CLIP:
        _CLIP[name] = ClipEngine(name)
    return _CLIP[name]


def _table(header, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    print(" | ".join(str(h).ljust(w) for h, w in zip(header, widths)))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))
    for r in rows:
        print(" | ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    log(f"Saqlandi: {path}")


def _collect_crops(video, n=100, kinds=("Odam", "Hayvon"), max_frames=None, stride=3):
    """Videodan odam (yuz/yuqori tana ROI) va hayvon parchalarini yig'adi: [(kind, roi, mode)]."""
    model = load_yolo(video_cfg()["model"])
    cap = cv2.VideoCapture(str(video))
    out, idx = [], 0
    while len(out) < n:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        if idx % stride == 0 or max_frames:
            for d in parse_result(model(frame, conf=0.4, verbose=False)[0], model.names):
                if d["cat"] not in kinds:
                    continue
                crop = safe_crop(frame, d["x1"], d["y1"], d["x2"], d["y2"])
                if crop is None:
                    continue
                roi, mode = get_person_roi(crop) if d["cat"] == "Odam" else (crop, "animal")
                if roi is not None and roi.size > 0:
                    out.append((d["cat"], roi.copy(), mode))
        idx += 1
    cap.release()
    return out[:n]


def _animal_video():
    from common import override_video
    ov = override_video()
    if ov is not None:
        log(f"Sinov videosi: {ov.name}")
        return ov
    keys = ("animal", "hayvon", "dog", "cat", "pet", "horse", "bird", "zoo", "farm")
    for v in list_videos():
        if any(k in v.name.lower() for k in keys):
            return v
    log("! Hayvonli video topilmadi. ./Video/ ga nomida 'animal' yoki 'hayvon' bo'lgan "
        "video joylang (masalan, animals.mp4). Hozircha standart video ishlatiladi.")
    return get_video(FACES)


_MAIN_DONE = {"ok": False}


def _main_run(force=False):
    """Asosiy to'liq o'tish (43, 46-49, 51, 52, 55). Bir marta bajariladi, natijasi diskda."""
    import json
    need = ["multimodal_emotion.mp4", "emotion_log.csv", "unique_entities_summary.json",
            "summary.json"]
    video = get_video(FACES)
    if not force and all((OUT_DIR / n).exists() for n in need):
        try:                                   # natija aynan shu videodan olinganmi?
            prev = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
            same = prev.get("stats", {}).get("video") == video.name
        except (ValueError, OSError):
            same = False
        if same or _MAIN_DONE["ok"]:
            return
    an = VideoMultimodalAnalyzer(clip=_clip())
    an.load_models()
    an.process_video(video, "multimodal_emotion.mp4")
    an.export_reports()
    _MAIN_DONE["ok"] = True


def _log_df():
    import pandas as pd
    _main_run()
    return pd.read_csv(OUT_DIR / "emotion_log.csv")


def task41():
    """Sof PyTorch + OpenAI CLIP muhitini ziddiyatsiz sozlash va sinash"""
    import sys
    try:
        import torch
        import transformers
    except ImportError as e:
        raise SystemExit(f"XATO: {e.name} o'rnatilmagan. `pip install -q torch transformers`")
    log(f"torch {torch.__version__}, transformers {transformers.__version__}, "
        f"CUDA: {torch.cuda.is_available()}")
    log(f"TensorFlow yuklanganmi: {'tensorflow' in sys.modules}  |  "
        f"Keras yuklanganmi: {'keras' in sys.modules}")
    eng = _clip()
    cap = cv2.VideoCapture(str(get_video(FACES)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        frame = np.full((224, 224, 3), 127, np.uint8)
    t0 = time.time()
    probs = eng.classify([frame], list(HUMAN_SPEC.values()))[0]
    dt = (time.time() - t0) * 1000
    for lab, p in sorted(zip(HUMAN_SPEC, probs), key=lambda x: -x[1]):
        print(f"   {lab:10s} {p:.4f}")
    s = float(probs.sum())
    log(f"Qurilma: {eng.device}, inferens: {dt:.1f} ms, ehtimolliklar yig'indisi = {s:.6f}")
    assert abs(s - 1.0) < 1e-3, "softmax yig'indisi 1.0 emas!"
    log("TEKSHIRUV: OK — yig'indi 1.0 ga teng.")


def task42():
    """Odam tasviridan yuzni ajratish va yuqori tana zaxira rejimi (Fallback ROI)"""
    d = OUT_DIR / "ROI_Samples"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()
    items = _collect_crops(get_video(FACES), n=60, kinds=("Odam",))
    modes = Counter()
    for i, (_, roi, mode) in enumerate(items):
        assert roi.size > 0                                    # CLIP kirishi bo'sh emas
        modes[mode] += 1
        if modes[mode] <= 8:
            cv2.imwrite(str(d / f"{mode}_{i:03d}.jpg"), roi)
    log(f"{len(items)} ta odam parchasi: yuz topildi — {modes['face']}, "
        f"yuqori 55% tana (fallback) — {modes['upper']}, to'liq — {modes['full']}")
    log(f"Namunalar: {d}")


def task43():
    """Odamlar uchun 6 xil emotsiyani ishonchlilik foizi bilan aniqlash"""
    log("human_emotions: " + ", ".join(HUMAN_SPEC))
    _main_run(force=True)
    log(f"Video: {OUT_DIR / 'multimodal_emotion.mp4'}")


def task44():
    """Hayvonlar uchun 5 xil holatni (Quvnoq, Jahldor, Qorqqan, Xafa, Xotirjam) aniqlash"""
    log("animal_emotions: " + ", ".join(ANIMAL_SPEC))
    an = VideoMultimodalAnalyzer(out_dir=OUT_DIR / "Animals", clip=_clip())
    an.load_models()
    an.process_video(_animal_video(), "task44_animal_emotions.mp4")
    summ = an.export_reports()
    n = sum(1 for v in summ.values() if v["category"] == "Hayvon")
    log(f"Noyob hayvonlar: {n}. Natijalar: {OUT_DIR / 'Animals'}")


def task45():
    """Track-ID asosida emotsiya keshlash (EMOTION_INTERVAL = 10)"""
    video, rows = get_video(FACES), []
    n = MAX_FRAMES or 150
    for interval in (1, 10):
        an = VideoMultimodalAnalyzer(clip=_clip())
        an.load_models()
        s = an.process_video(video, interval=interval, write_video=False, max_frames=n)
        rows.append([interval, s["frames"], s["clip_calls"], s["seconds"], s["processing_fps"]])
    header = ["EMOTION_INTERVAL", "kadrlar", "CLIP_chaqiruvlari", "vaqt_s", "fps"]
    _table(header, rows)
    _write_csv(OUT_DIR / "emotion_cache_benchmark.csv", header, rows)
    log(f"Tezlashish: x{rows[0][3] / max(rows[1][3], 1e-9):.2f}")


def task46():
    """Vaqtinchalik silliqlash (Exponential Moving Average — EMA Smoothing)"""
    an = VideoMultimodalAnalyzer(clip=_clip())
    an.load_models()
    an.process_video(get_video(FACES), interval=1, use_ema=True, write_video=False,
                     max_frames=MAX_FRAMES or 150)
    raw = sum(m["flips_raw"] for m in an.track_meta.values())
    ema = sum(m["flips_ema"] for m in an.track_meta.values())
    rows = [["EMA'siz (xom argmax)", raw], [f"EMA (alpha={an.cfg['ema_alpha']})", ema]]
    _table(["usul", "yorliq_sakrashlari"], rows)
    _write_csv(OUT_DIR / "ema_smoothing.csv", ["usul", "yorliq_sakrashlari"], rows)
    log("Kam sakrash = barqarorroq bashorat (miltillash kamayadi).")


def task47():
    """Har bir noyob ID ning butun video davomidagi dominant emotsiyasini topish"""
    _main_run()
    data = load_summary()
    rows = [[k, v["category"], v["dominant_emotion"], v["dominant_share"], v["visible_seconds"]]
            for k, v in data.items()]
    if rows:
        _table(["ID", "toifa", "dominant", "ulush", "ko'ringan_s"], rows)
    log(f"To'liq tarix: {OUT_DIR / 'summary.json'}")


def load_summary():
    import json
    p = OUT_DIR / "unique_entities_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def task48():
    """HUD panelida joriy emotsiyalar taqsimotini jonli ko'rsatish"""
    _main_run()
    log("HUD (\"Odamlar: 4 [Neytral:3, Xursand:1]\") asosiy videoga chizilgan: "
        f"{OUT_DIR / 'multimodal_emotion.mp4'}")


def task49():
    """Emotsiyaga qarab ramka rangini dinamik o'zgartirish"""
    _main_run()
    for k, v in EMO_COLORS.items():
        print(f"   {k:10s} BGR={v}")
    log(f"Ranglar asosiy videoda qo'llangan: {OUT_DIR / 'multimodal_emotion.mp4'}")


def task50():
    """Video davomida umumiy 'Kayfiyat indeksi' (Positivity Index) dinamikasi"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = _log_df()
    if df.empty:
        log("Jurnal bo'sh — videoda odam/hayvon aniqlanmadi.")
        return
    df["pos"] = df["emotion"].isin(POSITIVE).astype(int)
    df["neg"] = df["emotion"].isin(NEGATIVE).astype(int)
    g = df.groupby("frame").agg(time_s=("time_s", "first"), pos=("pos", "sum"),
                                neg=("neg", "sum"), total=("emotion", "size"))
    g["index"] = (g["pos"] - g["neg"]) / g["total"].clip(lower=1)        # [-1, 1]
    g["smooth"] = g["index"].rolling(25, min_periods=1).mean()
    g.to_csv(OUT_DIR / "mood_index.csv")
    plt.figure(figsize=(11, 4))
    plt.plot(g["time_s"], g["index"], color="lightgray", lw=0.8, label="kadr bo'yicha")
    plt.plot(g["time_s"], g["smooth"], color="tab:blue", lw=2, label="silliqlangan (25 kadr)")
    plt.fill_between(g["time_s"], g["smooth"], 0, where=g["smooth"] >= 0, color="tab:green", alpha=0.25)
    plt.fill_between(g["time_s"], g["smooth"], 0, where=g["smooth"] < 0, color="tab:red", alpha=0.25)
    plt.axhline(0, color="black", lw=0.8); plt.ylim(-1.05, 1.05)
    plt.xlabel("Vaqt (s)"); plt.ylabel("Kayfiyat indeksi"); plt.grid(alpha=0.3); plt.legend()
    plt.title("Kayfiyat indeksi = (N_ijobiy - N_salbiy) / max(N_jami, 1)")
    plt.tight_layout(); plt.savefig(OUT_DIR / "mood_index.png", dpi=130); plt.close()
    log(f"Saqlandi: {OUT_DIR / 'mood_index.png'} (o'rtacha indeks {g['index'].mean():+.3f})")


def task51():
    """Agressiv yoki xavfli holat aniqlanganda ogohlantirish kadrini saqlash"""
    _main_run()
    n = len(list((OUT_DIR / "Alerts").glob("alert_f*.jpg")))
    log(f"'Jahldor' va conf > {video_cfg()['alert_conf']} sharti bo'yicha saqlangan kadrlar: {n} "
        f"-> {OUT_DIR / 'Alerts'}")
    if n == 0:
        log("Bu videoda yuqori ishonchli agressiv holat qayd etilmadi (bu normal natija).")


def task52():
    """Odam va hayvon o'zaro yaqinlashganda emotsional reaksiyani tahlil qilish"""
    an = VideoMultimodalAnalyzer(out_dir=OUT_DIR / "Animals", clip=_clip())
    an.load_models()
    an.process_video(_animal_video(), "task52_interactions.mp4")
    an.export_reports()
    shutil.copy(OUT_DIR / "Animals" / "interactions.json", OUT_DIR / "interactions.json")
    log(f"Uchrashuvlar (masofa < {an.cfg['interaction_px']} px): {len(an.interactions)} "
        f"-> {OUT_DIR / 'interactions.json'}")


def task53():
    """CLIP matn promptlarini muhandislik qilish (Prompt Engineering) tahlili"""
    simple = ["happy person", "sad person", "angry person", "surprised person",
              "scared person", "neutral person"]
    detailed = [
        "a close-up photo of a person smiling happily with a joyful face",
        "a close-up photo of a person looking sad with a downcast unhappy face",
        "a close-up photo of a person frowning angrily with a furious face",
        "a close-up photo of a person with wide eyes and open mouth looking surprised",
        "a close-up photo of a person looking scared with a fearful terrified face",
        "a close-up photo of a person with a calm neutral face showing no emotion",
    ]
    items = _collect_crops(get_video(FACES), n=10 ** 6, kinds=("Odam",), max_frames=50)
    rois = [r for _, r, _ in items]
    if not rois:
        log("50 kadrda odam topilmadi.")
        return
    eng, labels, rows, top = _clip(), list(DEFAULT_HUMAN), [], {}
    for name, prompts in (("oddiy", simple), ("batafsil", detailed)):
        probs = np.concatenate([eng.classify(rois[i:i + 16], prompts)
                                for i in range(0, len(rois), 16)])
        top[name] = probs.argmax(1)
        dist = Counter(labels[i] for i in top[name])
        rows.append([name, len(rois), f"{probs.max(1).mean():.4f}", f"{probs.max(1).std():.4f}",
                     dict(dist.most_common(3))])
    agree = float((top["oddiy"] == top["batafsil"]).mean())
    header = ["prompt_usuli", "tasvirlar", "ortacha_top1_conf", "std", "eng_kop_sinflar"]
    _table(header, rows)
    _write_csv(OUT_DIR / "prompt_engineering.csv", header, rows)
    log(f"Ikki usul bashoratlari mos kelishi: {agree * 100:.1f}%. Eslatma: yuqori ishonchlilik "
        "har doim ham yuqori aniqlik degani emas — aniqlik uchun belgilangan ma'lumot kerak.")


def task54():
    """clip-vit-base-patch32 va clip-vit-large-patch14 modellarini taqqoslash"""
    import torch
    items = _collect_crops(get_video(FACES), n=100)
    rois = [r for _, r, _ in items]
    if not rois:
        log("Sinov uchun parcha topilmadi.")
        return
    prompts, labels = list(HUMAN_SPEC.values()), list(HUMAN_SPEC)
    cuda = torch.cuda.is_available()
    rows, preds = [], {}
    for name in ("openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14"):
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        eng = ClipEngine(name)
        eng.classify(rois[:1], prompts)                         # isitish
        t0 = time.time()
        probs = np.concatenate([eng.classify([r], prompts) for r in rois])
        ms = (time.time() - t0) / len(rois) * 1000
        vram = f"{torch.cuda.max_memory_allocated() / 1024 ** 2:.0f}" if cuda else "CPU"
        preds[name] = probs.argmax(1)
        rows.append([name.split("/")[1], len(rois), vram, f"{ms:.1f}",
                     f"{probs.max(1).mean():.3f}",
                     dict(Counter(labels[i] for i in preds[name]).most_common(3))])
        del eng
    a, b = preds.values()
    header = ["model", "tasvirlar", "maks_VRAM_MB", "ms_tasvir", "ortacha_conf", "eng_kop_sinflar"]
    _table(header, rows)
    _write_csv(OUT_DIR / "clip_base_vs_large.csv", header, rows)
    log(f"Ikki model bashoratlari mos kelishi: {float((a == b).mean()) * 100:.1f}%")


def task55():
    """Aniqlangan odam va hayvon tasvirlarini emotsiya papkalariga saralash"""
    _main_run()
    d = OUT_DIR / "Sorted_Crops"
    if d.exists():
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            print(f"   {sub.name:10s} {len(list(sub.glob('*.jpg')))} ta rasm")
    log(f"Arxiv: {d}")


def task56():
    """Noyob shaxslar va hayvonlar kesishmasida emotsiyalar taqsimoti jadvali"""
    import pandas as pd
    _main_run()
    data = load_summary()
    if not data:
        log("unique_entities_summary.json bo'sh.")
        return
    df = pd.DataFrame([{"id": k, **{x: v[x] for x in ("category", "class", "dominant_emotion")}}
                       for k, v in data.items() if k.startswith("ID_")])
    tab = pd.crosstab(df["category"], df["dominant_emotion"], margins=True, margins_name="Jami")
    tab.to_csv(OUT_DIR / "emotion_crosstab.csv")
    print(tab.to_string())
    log(f"Saqlandi: {OUT_DIR / 'emotion_crosstab.csv'}")


def task57():
    """Emotsiyalar dinamikasini ko'rsatuvchi ko'p chiziqli grafik (Stacked Area Chart)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = _log_df()
    if df.empty:
        log("Jurnal bo'sh.")
        return
    df["sec"] = df["time_s"].astype(float).astype(int)
    # har sekunddagi har bir emotsiyaning o'rtacha soni (kadrlar bo'yicha)
    per = df.groupby(["sec", "emotion"]).size().unstack(fill_value=0)
    frames = df.groupby("sec")["frame"].nunique()
    per = per.div(frames, axis=0).reindex(range(per.index.min(), per.index.max() + 1), fill_value=0)
    cols = [tuple(c / 255 for c in EMO_COLORS.get(e, (128, 128, 128))[::-1]) for e in per.columns]
    plt.figure(figsize=(11, 4.5))
    plt.stackplot(per.index, per.T.values, labels=per.columns, colors=cols, alpha=0.85)
    plt.xlabel("Vaqt (s)"); plt.ylabel("Kadrdagi o'rtacha soni"); plt.legend(loc="upper left", ncol=3)
    plt.title("Emotsiyalar dinamikasi"); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(OUT_DIR / "emotion_timeline.png", dpi=130); plt.close()
    log(f"Saqlandi: {OUT_DIR / 'emotion_timeline.png'}")


def srt_time(sec):
    """Sekundlarni HH:MM:SS,mmm formatiga o'tkazadi."""
    ms = int(round(float(sec) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def task58():
    """Emotsiya natijalaridan avtomatik .srt subtitr fayli generatsiya qilish"""
    df = _log_df()
    if df.empty:
        log("Jurnal bo'sh.")
        return
    block = 2.0
    df["blk"] = (df["time_s"].astype(float) // block).astype(int)
    lines, n = [], 0
    for b, g in df.groupby("blk"):
        parts = []
        for cat, lab in (("Odam", "Odamlar"), ("Hayvon", "Hayvonlar")):
            sub = g[g["category"] == cat]
            if len(sub):
                emo = sub["emotion"].value_counts()
                ids = sub["track_id"].nunique()
                share = emo.iloc[0] / emo.sum() * 100
                parts.append(f"{lab} ({ids}): asosan {emo.index[0]} ({share:.0f}%)")
        if not parts:
            continue
        n += 1
        lines.append(f"{n}\n{srt_time(b * block)} --> {srt_time((b + 1) * block - 0.05)}\n"
                     + "\n".join(parts) + "\n")
    p = OUT_DIR / "auto_emotions.srt"
    p.write_text("\n".join(lines), encoding="utf-8")
    log(f"Saqlandi: {p} ({n} blok). Sinash: ffplay -vf subtitles=auto_emotions.srt video.mp4")


def task59():
    """Modulli Python klassi: VideoMultimodalAnalyzer arxitekturasini qurish"""
    from common import CONFIG_DIR, DEFAULT_VIDEO_CFG
    cfg_path = CONFIG_DIR / "video_config.json"
    if not cfg_path.exists():                                   # namunaviy tashqi konfiguratsiya
        save_json(cfg_path, DEFAULT_VIDEO_CFG)
    analyzer = VideoMultimodalAnalyzer(config_path=cfg_path, out_dir=OUT_DIR / "Analyzer_Demo",
                                       clip=_clip())
    analyzer.load_models()
    stats = analyzer.process_video(get_video(FACES), "analyzer_demo.mp4",
                                   max_frames=MAX_FRAMES or 200)
    analyzer.export_reports()
    log(f"Klass metodlari: load_models() -> process_video() -> export_reports(). Statistika: {stats}")


def task60():
    """Yakuniy integratsiya loyihasi: to'liq tahlil va hisobot paketini topshirish"""
    _main_run()
    for t in (task50, task56, task57, task58):                  # grafik va jadvallar
        try:
            t()
        except Exception as e:
            log(f"! {t.__name__}: {e}")
    zpath = OUT_DIR / "Final_Submission.zip"
    exts = {".csv", ".json", ".png", ".srt", ".md", ".log", ".txt"}
    skip_dirs = {"extracted_frames", "clips", "Standardized", "Analyzer_Demo"}
    files = []
    for p in sorted(OUT_DIR.rglob("*")):
        if not p.is_file() or p == zpath or p.name.endswith("_raw.mp4"):
            continue
        rel = p.relative_to(OUT_DIR)
        if rel.parts[0] in skip_dirs:
            continue
        if p.suffix.lower() in exts or p.suffix.lower() == ".jpg" and len(rel.parts) > 1 \
                or p.name in ("multimodal_emotion.mp4", "task25_current_unique.mp4",
                              "task44_animal_emotions.mp4"):
            files.append((p, rel))
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p, rel in files:
            z.write(p, rel.as_posix())
    log(f"Saqlandi: {zpath}  ({len(files)} fayl, {zpath.stat().st_size / 1024 / 1024:.1f} MB)")


TASKS = {41: task41, 42: task42, 43: task43, 44: task44, 45: task45, 46: task46, 47: task47,
         48: task48, 49: task49, 50: task50, 51: task51, 52: task52, 53: task53, 54: task54,
         55: task55, 56: task56, 57: task57, 58: task58, 59: task59, 60: task60}

if __name__ == "__main__":
    run_tasks(TASKS, title="3-QISM: Odam va hayvon emotsiyalarini multimodal aniqlash (41-60)")
