# -*- coding: utf-8 -*-
"""
2-QISM (Topshiriq 21-40): Dinamik obyekt aniqlash, kuzatish (ByteTrack/BoT-SORT) va sanash.

Ishga tushirish:
    pip install -q ultralytics lapx
    python Scripts/part2_tracking.py --list
    python Scripts/part2_tracking.py --task 21 24 27
    python Scripts/part2_tracking.py --all

Tez sinov uchun kadrlar sonini cheklash:  TV_MAX_FRAMES=150 python Scripts/part2_tracking.py --all
"""
import csv
import itertools
import math
import os
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from common import (ANIMAL_IDS, CAT_COLORS, OUT_DIR, PEDESTRIANS, PERSON_ID, STREET, UZ_NAMES,
                    H264Writer, draw_hud, draw_label, get_video, list_videos, load_yolo, log,
                    parse_result, run_tasks, save_json, video_cfg, zones_cfg)

CFG = video_cfg()
MAX_FRAMES = int(os.environ.get("TV_MAX_FRAMES", CFG["max_frames"]) or 0)
VEHICLES = [1, 2, 3, 5, 7]                       # bicycle, car, motorcycle, bus, truck


def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    log(f"Saqlandi: {path}  ({len(rows)} qator)")


def _table(header, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    print(" | ".join(str(h).ljust(w) for h, w in zip(header, widths)))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))
    for r in rows:
        print(" | ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def _open(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Video ochilmadi: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    return cap, fps, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def process(video, per_frame, out_name=None, track=True, classes=None, tracker=None,
            weights=None, conf=None, max_frames=None, **predict_kw):
    """
    Umumiy konveyer: video -> YOLO (track yoki detect) -> per_frame(frame, dets, idx, ctx) -> H.264.

    per_frame qaytargan kadr videoga yoziladi (None qaytarsa — o'zgartirilgan `frame`).
    Har chaqiruvda yangi model yuklanadi, shunda tracker ID lari 1 dan boshlanadi.
    """
    model = load_yolo(weights or CFG["model"])
    cap, fps, W, H = _open(video)
    ctx = {"fps": fps, "W": W, "H": H, "names": model.names, "last_frame": None}
    writer = H264Writer(OUT_DIR / out_name, fps, (W, H)) if out_name else None
    limit = max_frames if max_frames is not None else MAX_FRAMES
    kw = dict(conf=conf or CFG["conf"], classes=classes, verbose=False, **predict_kw)
    idx, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok or (limit and idx >= limit):
            break
        if track:
            res = model.track(frame, persist=True, tracker=tracker or CFG["tracker"], **kw)[0]
        else:
            res = model(frame, **kw)[0]
        dets = parse_result(res, model.names)
        out = per_frame(frame, dets, idx, ctx)
        out = frame if out is None else out
        ctx["last_frame"] = out
        if writer:
            writer.write(out)
        idx += 1
    cap.release()
    ctx["frames"], ctx["seconds"] = idx, time.time() - t0
    if writer:
        writer.close()
    log(f"{idx} kadr, {ctx['seconds']:.1f} s  ({idx / max(ctx['seconds'], 1e-9):.1f} FPS)")
    return ctx


def _box(frame, d, color, text):
    cv2.rectangle(frame, (d["x1"], d["y1"]), (d["x2"], d["y2"]), color, 2)
    draw_label(frame, text, d["x1"], d["y1"], color)


def _uz(name):
    return UZ_NAMES.get(name, name)


def _cat_counts(dets):
    c = Counter(d["cat"] for d in dets)
    return c["Odam"], c["Hayvon"], c["Obyekt"]


# ---------------------------------------------------------------------------
def task21():
    """YOLOv8n yordamida real videodan obyektlarni ishonchlilik darajasi bilan aniqlash"""
    total = Counter()

    def f(frame, dets, idx, ctx):
        for d in dets:
            total[d["name"]] += 1
            _box(frame, d, (0, 200, 0), f"{d['name']}: {d['conf']:.2f}")
    process(get_video(STREET), f, "task21_det.mp4", track=False, conf=0.30)
    log(f"Aniqlashlar (kadrlar bo'yicha yig'indi): {dict(total.most_common(8))}")


def task22():
    """Obyektlarni 3 ta toifaga (Odam, Hayvon, Obyekt) ajratish va ranglash"""
    log(f"person_id = {PERSON_ID}, animal_ids = {sorted(ANIMAL_IDS)}")

    def f(frame, dets, idx, ctx):
        for d in dets:
            _box(frame, d, CAT_COLORS[d["cat"]], f"{d['cat']}: {_uz(d['name'])} {d['conf']:.2f}")
    process(get_video(STREET), f, "task22_categorized.mp4", track=False)


def task23():
    """Yuqori chap burchakda yarim shaffof jonli hisoblagich paneli (HUD Overlay)"""
    def f(frame, dets, idx, ctx):
        for d in dets:
            _box(frame, d, CAT_COLORS[d["cat"]], _uz(d["name"]))
        o, h, b = _cat_counts(dets)
        overlay = frame.copy()                                   # qo'llanmadagi aniq o'lchamlar
        cv2.rectangle(overlay, (10, 10), (350, 165), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        for i, t in enumerate([f"Kadr: {idx}", f"Odamlar: {o}", f"Hayvonlar: {h}",
                               f"Obyektlar: {b}", f"Jami: {o + h + b}"]):
            cv2.putText(frame, t, (22, 40 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
    process(get_video(STREET), f, "task23_hud.mp4", track=False)


def task24():
    """ByteTrack (persist=True) orqali kadrlararo noyob Track-ID biriktirish"""
    ids = set()

    def f(frame, dets, idx, ctx):
        for d in dets:
            if d["tid"] is None:                                 # box.id mavjudligini tekshirish
                _box(frame, d, (128, 128, 128), _uz(d["name"]))
                continue
            ids.add(d["tid"])
            _box(frame, d, CAT_COLORS[d["cat"]], f"#{d['tid']} {_uz(d['name'])} {d['conf']:.2f}")
    process(get_video(STREET), f, "task24_track_ids.mp4", tracker="bytetrack.yaml")
    log(f"Jami noyob Track-ID lar: {len(ids)}")


def _counting(out_name=None, video=None):
    """25 va 39-topshiriqlar yadrosi: joriy + noyob sonlar, counts.csv va tracks.json."""
    unique = {"Odam": set(), "Hayvon": set(), "Obyekt": set()}   # unique_people_ids = set() ...
    tracks, rows = {}, []

    def f(frame, dets, idx, ctx):
        cur = Counter()                                          # joriy son har kadrda noldan
        for d in dets:
            if d["tid"] is None:
                continue
            cur[d["cat"]] += 1
            unique[d["cat"]].add(d["tid"])
            t = tracks.setdefault(d["tid"], {"category": d["cat"], "class": d["name"],
                                             "first_frame": idx, "last_frame": idx, "hits": 0})
            t["last_frame"], t["hits"] = idx, t["hits"] + 1
            _box(frame, d, CAT_COLORS[d["cat"]], f"#{d['tid']} {_uz(d['name'])}")
        u = {k: len(v) for k, v in unique.items()}
        rows.append([idx, f"{idx / ctx['fps']:.3f}", cur["Odam"], cur["Hayvon"], cur["Obyekt"],
                     sum(cur.values()), u["Odam"], u["Hayvon"], u["Obyekt"], sum(u.values())])
        draw_hud(frame, [f"Kadr: {idx}", "            JORIY | NOYOB",
                         f"Odamlar:    {cur['Odam']:5d} | {u['Odam']}",
                         f"Hayvonlar:  {cur['Hayvon']:5d} | {u['Hayvon']}",
                         f"Obyektlar:  {cur['Obyekt']:5d} | {u['Obyekt']}",
                         f"Jami:       {sum(cur.values()):5d} | {sum(u.values())}"])

    ctx = process(video or get_video(STREET), f, out_name)
    _write_csv(OUT_DIR / "counts.csv",
               ["frame", "time_s", "odam_joriy", "hayvon_joriy", "obyekt_joriy", "jami_joriy",
                "odam_noyob", "hayvon_noyob", "obyekt_noyob", "jami_noyob"], rows)
    for t in tracks.values():
        t["first_s"] = round(t["first_frame"] / ctx["fps"], 2)
        t["last_s"] = round(t["last_frame"] / ctx["fps"], 2)
    save_json(OUT_DIR / "tracks.json",
              {"fps": ctx["fps"], "frames": ctx["frames"],
               "unique": {k: len(v) for k, v in unique.items()},
               "tracks": {f"ID_{k}": v for k, v in sorted(tracks.items())}})
    return ctx


def task25():
    """Joriy kadr soni va umumiy noyob (Unique) son hisoblagichlarini birlashtirish"""
    _counting("task25_current_unique.mp4")


def task26():
    """Soxta aniqlashlarni yo'qotish uchun MIN_TRACK_FRAMES shovqin filtri"""
    min_frames = int(CFG["min_track_frames"])
    track_hits = Counter()
    raw, valid = defaultdict(set), defaultdict(set)

    def f(frame, dets, idx, ctx):
        for d in dets:
            if d["tid"] is None:
                continue
            track_hits[d["tid"]] += 1
            raw[d["cat"]].add(d["tid"])
            ok = track_hits[d["tid"]] >= min_frames
            if ok:
                valid[d["cat"]].add(d["tid"])
            _box(frame, d, CAT_COLORS[d["cat"]] if ok else (120, 120, 120),
                 f"#{d['tid']} {_uz(d['name'])}" + ("" if ok else " ?"))
        draw_hud(frame, [f"MIN_TRACK_FRAMES = {min_frames}",
                         f"Filtrsiz noyob: {sum(map(len, raw.values()))}",
                         f"Filtrli noyob:  {sum(map(len, valid.values()))}"])
    process(get_video(STREET), f, "task26_filtered.mp4")
    rows = [[c, len(raw[c]), len(valid[c]), len(raw[c]) - len(valid[c])]
            for c in ("Odam", "Hayvon", "Obyekt")]
    rows.append(["JAMI", *[sum(r[i] for r in rows) for i in (1, 2, 3)]])
    header = ["toifa", "filtrsiz", "filtrli", "olib_tashlangan_soxta"]
    _table(header, rows)
    _write_csv(OUT_DIR / "min_track_filter.csv", header, rows)


def _side(a, b, p):
    """p nuqta a->b chizig'ining qaysi tomonida (vektor ko'paytma belgisi)."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _segments_cross(a, b, p, q):
    """a-b va p-q kesmalari kesishadimi."""
    d1, d2 = _side(a, b, p), _side(a, b, q)
    d3, d4 = _side(p, q, a), _side(p, q, b)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def task27():
    """Virtual chiziqni kesib o'tish (Line Crossing — KIRDI / CHIQDI) hisoblagichi"""
    prev, counted = {}, set()
    cnt = {"KIRDI": 0, "CHIQDI": 0}

    def f(frame, dets, idx, ctx):
        a, b = zones_cfg(ctx["W"], ctx["H"])["counting_line"]
        for d in dets:
            if d["tid"] is None:
                continue
            p = (d["cx"], d["cy"])
            q = prev.get(d["tid"])                               # (x_{t-1}, y_{t-1})
            if q and d["tid"] not in counted and _segments_cross(a, b, q, p):
                cnt["KIRDI" if _side(a, b, p) > 0 else "CHIQDI"] += 1
                counted.add(d["tid"])                            # har ID faqat bir marta
            prev[d["tid"]] = p
            col = (0, 215, 255) if d["tid"] in counted else CAT_COLORS[d["cat"]]
            _box(frame, d, col, f"#{d['tid']} {_uz(d['name'])}")
            cv2.circle(frame, p, 4, col, -1)
        cv2.line(frame, a, b, (0, 0, 255), 3)
        draw_hud(frame, [f"KIRDI:  {cnt['KIRDI']}", f"CHIQDI: {cnt['CHIQDI']}"], w=200)
    process(get_video(STREET), f, "task27_line_crossing.mp4", classes=[PERSON_ID] + VEHICLES)
    save_json(OUT_DIR / "line_crossing.json", {**cnt, "counted_ids": sorted(counted)})


def task28():
    """Ko'pburchak zona (ROI Polygon) ichida sanash va qolish vaqti (Dwell Time)"""
    frames_in = Counter()

    def f(frame, dets, idx, ctx):
        poly = np.array(zones_cfg(ctx["W"], ctx["H"])["roi_polygon"], np.int32)
        inside = 0
        for d in dets:
            if d["tid"] is None:
                continue
            foot = (float(d["cx"]), float(d["y2"]))              # oyoq nuqtasi zonaga aniqroq mos
            is_in = cv2.pointPolygonTest(poly, foot, False) >= 0
            if is_in:
                frames_in[d["tid"]] += 1
                inside += 1
            sec = frames_in[d["tid"]] / ctx["fps"]
            _box(frame, d, (0, 0, 255) if is_in else (0, 200, 0),
                 f"#{d['tid']} {sec:.1f}s" if frames_in[d["tid"]] else f"#{d['tid']}")
        ov = frame.copy()
        cv2.fillPoly(ov, [poly], (0, 255, 255))
        cv2.addWeighted(ov, 0.18, frame, 0.82, 0, frame)
        cv2.polylines(frame, [poly], True, (0, 255, 255), 2)
        draw_hud(frame, [f"Zonada hozir: {inside}", f"Zonaga kirganlar: {len(frames_in)}"], w=260)
    ctx = process(get_video(STREET), f, "task28_dwell.mp4", classes=[PERSON_ID])
    save_json(OUT_DIR / "dwell_time.json",
              {f"ID_{t}": {"frames_in_zone": n, "dwell_seconds": round(n / ctx["fps"], 2)}
               for t, n in sorted(frames_in.items())})


def task29():
    """Harakat trayektoriyasi izini (Trajectory Trail) chizish"""
    trails = defaultdict(lambda: deque(maxlen=30))

    def f(frame, dets, idx, ctx):
        for d in dets:
            if d["tid"] is None:
                continue
            trails[d["tid"]].append((d["cx"], d["y2"]))          # pastki markaz (cx, y2)
            rng = np.random.default_rng(d["tid"])                # har ID ga doimiy rang
            col = tuple(int(c) for c in rng.integers(60, 255, 3))
            pts = np.array(trails[d["tid"]], np.int32).reshape(-1, 1, 2)
            if len(pts) > 1:
                cv2.polylines(frame, [pts], False, col, 3, cv2.LINE_AA)
            _box(frame, d, col, f"#{d['tid']} {_uz(d['name'])}")
    process(get_video(STREET), f, "task29_trails.mp4")


def task30():
    """Piksellar siljishi asosida nisbiy tezlikni (px/s) baholash"""
    k = 5
    hist = defaultdict(lambda: deque(maxlen=k + 1))
    vmax = Counter()

    def f(frame, dets, idx, ctx):
        for d in dets:
            if d["tid"] is None:
                continue
            h = hist[d["tid"]]
            h.append((d["cx"], d["cy"]))
            if len(h) > 1:
                steps = len(h) - 1
                dist = math.hypot(h[-1][0] - h[0][0], h[-1][1] - h[0][1])
                v = dist * ctx["fps"] / steps                    # v = d * FPS / k
                vmax[d["tid"]] = max(vmax[d["tid"]], v)
                txt = f"#{d['tid']} {v:.0f} px/s"
            else:
                txt = f"#{d['tid']}"
            _box(frame, d, CAT_COLORS[d["cat"]], txt)
    process(get_video(STREET), f, "task30_speed.mp4")
    save_json(OUT_DIR / "speed_max.json",
              {f"ID_{t}": round(v, 1) for t, v in sorted(vmax.items())})


def task31():
    """ByteTrack va BoT-SORT tracker algoritmlarini taqqoslash"""
    rows = []
    for trk in ("bytetrack.yaml", "botsort.yaml"):
        hits = Counter()

        def f(frame, dets, idx, ctx):
            for d in dets:
                if d["tid"] is not None:
                    hits[d["tid"]] += 1
        ctx = process(get_video(PEDESTRIANS), f, None, tracker=trk, classes=[PERSON_ID])
        n = len(hits)
        short = sum(1 for v in hits.values() if v < 10)
        rows.append([trk.replace(".yaml", ""), ctx["frames"], f"{ctx['seconds']:.2f}",
                     f"{ctx['frames'] / max(ctx['seconds'], 1e-9):.1f}", n,
                     f"{(sum(hits.values()) / n) if n else 0:.1f}", short])
    header = ["tracker", "kadrlar", "vaqt_s", "fps", "noyob_ID", "ortacha_trek_uzunligi",
              "qisqa_treklar(<10 kadr)"]
    _table(header, rows)
    _write_csv(OUT_DIR / "tracker_comparison.csv", header, rows)
    log("Talqin: bir xil videoda noyob ID kamroq va trek uzunroq bo'lsa — ID almashishi "
        "(ID switch) kamroq, ya'ni tracker barqarorroq. (Aniq ID-switch soni uchun "
        "qo'lda belgilangan ground-truth kerak.)")


def task32():
    """Odamlar orasidagi ijtimoiy masofani (Social Distancing) dinamik tekshirish"""
    stats = {"max_pairs": 0, "frames_with_violation": 0}

    def f(frame, dets, idx, ctx):
        limit = zones_cfg(ctx["W"], ctx["H"])["social_distance_px"]
        people = [d for d in dets if d["cls"] == PERSON_ID]
        close, bad = 0, set()
        for a, b in itertools.combinations(range(len(people)), 2):
            pa, pb = (people[a]["cx"], people[a]["cy"]), (people[b]["cx"], people[b]["cy"])
            if math.dist(pa, pb) < limit:
                cv2.line(frame, pa, pb, (0, 0, 255), 2)
                close += 1
                bad.update((a, b))
        for i, d in enumerate(people):
            col = (0, 0, 255) if i in bad else (0, 200, 0)
            cv2.rectangle(frame, (d["x1"], d["y1"]), (d["x2"], d["y2"]), col, 2)
        stats["max_pairs"] = max(stats["max_pairs"], close)
        stats["frames_with_violation"] += close > 0
        draw_hud(frame, [f"Odamlar: {len(people)}", f"Yaqin juftliklar (<{limit}px): {close}"])
    process(get_video(PEDESTRIANS), f, "task32_social_distance.mp4", track=False,
            classes=[PERSON_ID])
    log(f"Natija: {stats}")


def task33():
    """Video davomidagi umumiy harakat issiqlik xaritasi (Cumulative Heatmap)"""
    st = {"acc": None}

    def f(frame, dets, idx, ctx):
        if st["acc"] is None:
            st["acc"] = np.zeros((ctx["H"], ctx["W"]), dtype=np.float32)
        st["clean"] = frame.copy()
        for d in dets:
            st["acc"][max(d["y1"], 0):d["y2"], max(d["x1"], 0):d["x2"]] += 1.0
    process(get_video(STREET), f, None, track=False)
    if st["acc"] is None:
        raise RuntimeError("video bo'sh")
    acc = cv2.GaussianBlur(st["acc"], (0, 0), 15)                # Gauss zichlik ko'rinishi
    norm = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    out = cv2.addWeighted(heat, 0.55, st["clean"], 0.45, 0)
    cv2.imwrite(str(OUT_DIR / "video_heatmap.png"), out)
    log(f"Saqlandi: {OUT_DIR / 'video_heatmap.png'}")


def task34():
    """Maxfiylikni himoyalash: videodagi odamlarni real vaqtda xiralashtirish"""
    def f(frame, dets, idx, ctx):
        for d in dets:
            x1, y1 = max(d["x1"], 0), max(d["y1"], 0)
            x2, y2 = min(d["x2"], ctx["W"]), min(d["y2"], ctx["H"])
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (51, 51), 30)
    process(get_video(PEDESTRIANS), f, "task34_privacy_blur.mp4", track=False,
            classes=[PERSON_ID])


def _animal_video():
    """Nomida hayvonga ishora bo'lgan videoni izlaydi, bo'lmasa standart videoni oladi."""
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
    return get_video(STREET)


def task35():
    """Hayvonlar paydo bo'lgan kadr fragmentlarini avtomatik klip qilib kesish"""
    d_out = OUT_DIR / "Animal_Clips"
    d_out.mkdir(exist_ok=True)
    st = {"w": None, "miss": 0, "n": 0, "clips": []}
    tail = 15                                                    # hayvon ketgach yana 15 kadr

    def close():
        if st["w"]:
            p = st["w"].close()
            if p:
                st["clips"].append(p.name)
            st["w"] = None

    def f(frame, dets, idx, ctx):
        animals = [d for d in dets if d["cls"] in ANIMAL_IDS]
        for d in animals:
            _box(frame, d, CAT_COLORS["Hayvon"], f"{_uz(d['name'])} {d['conf']:.2f}")
        if animals:                                              # hayvon_soni > 0
            st["miss"] = 0
            if st["w"] is None:
                st["n"] += 1
                st["w"] = H264Writer(d_out / f"animal_clip_{st['n']:02d}.mp4", ctx["fps"],
                                     (ctx["W"], ctx["H"]))
        elif st["w"] is not None:
            st["miss"] += 1
        if st["w"] is not None:
            st["w"].write(frame)
            if st["miss"] >= tail:
                close()
    process(_animal_video(), f, None, track=False, classes=sorted(ANIMAL_IDS))
    close()
    log(f"Kesilgan kliplar: {len(st['clips'])} ta -> {d_out}" if st["clips"]
        else "Videoda hayvon aniqlanmadi — klip yaratilmadi.")


def task36():
    """GPU xotira optimizatsiyasi: FP16, inference_mode va o'lik keshni tozalash"""
    import torch
    if not torch.cuda.is_available():
        log("CUDA topilmadi — bu topshiriq GPU (Colab T4) talab qiladi. "
            "Runtime -> Change runtime type -> T4 GPU.")
        return
    video = get_video(STREET)
    limit = MAX_FRAMES or 300
    rows = []

    @torch.inference_mode()
    def run(half):
        model = load_yolo(CFG["model"])
        cache = {}                                               # track_id -> oxirgi ko'ringan kadr
        cap, fps, W, H = _open(video)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        idx, t0 = 0, time.time()
        while idx < limit:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.track(frame, persist=True, half=half, device=0, verbose=False)[0]
            for d in parse_result(res, model.names):
                if d["tid"] is not None:
                    cache[d["tid"]] = idx
            if idx % 100 == 0:                                   # o'lik ID larni keshdan o'chirish
                for tid in [t for t, last in cache.items() if idx - last > 100]:
                    del cache[tid]
                torch.cuda.empty_cache()
            idx += 1
        cap.release()
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1024 ** 2
        del model
        torch.cuda.empty_cache()
        return peak, idx / dt, len(cache)

    for name, half in (("FP32", False), ("FP16", True)):
        peak, fps_, alive = run(half)
        rows.append([name, f"{peak:.1f}", f"{fps_:.1f}", alive])
    saving = (1 - float(rows[1][1]) / float(rows[0][1])) * 100
    header = ["rejim", "maks_VRAM_MB", "fps", "keshdagi_tirik_ID"]
    _table(header, rows)
    _write_csv(OUT_DIR / "fp16_vram.csv", header, rows)
    log(f"FP16 VRAM sarfini {saving:.1f}% ga kamaytirdi.")


def task37():
    """Batch Inference: 8 ta kadrni bitta paketda GPUga uzatish"""
    video = get_video(STREET)
    limit = MAX_FRAMES or 240
    rows = []
    for bs in (1, 8):
        model = load_yolo(CFG["model"])
        cap, fps, W, H = _open(video)
        ok, first = cap.read()
        if not ok:
            raise RuntimeError("video o'qilmadi")
        model([first] * bs, verbose=False)                       # isitish (warm-up)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        n, objs, batch_frames, t0 = 0, 0, [], time.time()
        while n < limit:
            ok, frame = cap.read()
            if ok:
                batch_frames.append(frame)
                n += 1
            if batch_frames and (len(batch_frames) == bs or not ok or n >= limit):
                for r in model(batch_frames, verbose=False):
                    objs += len(r.boxes)
                batch_frames = []
            if not ok:
                break
        cap.release()
        dt = time.time() - t0
        rows.append([bs, n, f"{dt:.2f}", f"{n / dt:.1f}", objs])
    header = ["batch", "kadrlar", "vaqt_s", "fps", "aniqlangan_obyektlar"]
    _table(header, rows)
    _write_csv(OUT_DIR / "batch_benchmark.csv", header, rows)
    log(f"Tezlashish: x{float(rows[1][3]) / float(rows[0][3]):.2f} "
        "(GPUda sezilarli, CPUda deyarli farq bo'lmaydi).")


def task38():
    """YOLOv8n, YOLOv8s va YOLOv8m modellarini video oqimida taqqoslash"""
    video = get_video(STREET)
    rows = []
    for w in ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"):
        model = load_yolo(w)
        cap, fps, W, H = _open(video)
        ok, first = cap.read()
        if not ok:
            raise RuntimeError("video o'qilmadi")
        model(first, verbose=False)                              # isitish
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        n, objs, t_inf = 0, 0, 0.0
        while n < 200:                                           # bir xil 200 kadr
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            r = model(frame, conf=CFG["conf"], verbose=False)[0]
            t_inf += time.perf_counter() - t0
            objs += len(r.boxes)
            n += 1
        cap.release()
        params = sum(p.numel() for p in model.model.parameters()) / 1e6 if hasattr(model, "model") else 0
        rows.append([w, f"{params:.1f}", n, f"{t_inf / max(n, 1) * 1000:.1f}",
                     f"{n / max(t_inf, 1e-9):.1f}", objs])
    header = ["model", "parametrlar_M", "kadrlar", "ortacha_inferens_ms", "fps",
              "aniqlangan_obyektlar"]
    _table(header, rows)
    _write_csv(OUT_DIR / "model_comparison.csv", header, rows)


def task39():
    """Kadr-bakadr va noyob statistika natijalarini CSV va JSON formatda eksport qilish"""
    _counting(None)                                              # video yozmasdan, faqat hisobot


def task40():
    """Avtomatik grafiklar (Matplotlib) va Markdown hisobot generatsiya qilish"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    csv_path = OUT_DIR / "counts.csv"
    if not csv_path.exists():
        task39()
    df = pd.read_csv(csv_path)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.5))
    for col, lab, c in (("odam_joriy", "Odamlar", "tab:green"), ("hayvon_joriy", "Hayvonlar", "tab:orange"),
                        ("obyekt_joriy", "Obyektlar", "tab:blue")):
        a1.plot(df["time_s"], df[col], label=lab, color=c, lw=1.2)
    a1.set_title("Kadrdagi joriy sonlar"); a1.set_xlabel("Vaqt (s)"); a1.set_ylabel("Soni")
    for col, lab, c in (("odam_noyob", "Odamlar", "tab:green"), ("hayvon_noyob", "Hayvonlar", "tab:orange"),
                        ("obyekt_noyob", "Obyektlar", "tab:blue"), ("jami_noyob", "Jami", "black")):
        a2.plot(df["time_s"], df[col], label=lab, color=c, lw=2 if col == "jami_noyob" else 1.4)
    a2.set_title("Kumulyativ noyob sonlar"); a2.set_xlabel("Vaqt (s)"); a2.set_ylabel("Noyob ID")
    for a in (a1, a2):
        a.grid(alpha=0.3); a.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dynamics.png", dpi=130)
    plt.close(fig)
    log(f"Saqlandi: {OUT_DIR / 'dynamics.png'}")

    last = df.iloc[-1]
    md = ["# 2-qism hisoboti: obyektlarni aniqlash, kuzatish va sanash", "",
          f"- Kadrlar soni: **{len(df)}**", f"- Davomiylik: **{float(last['time_s']):.1f} s**", "",
          "| Toifa | Maks. joriy | O'rtacha joriy | Noyob (jami) |", "|---|---|---|---|"]
    for key, lab in (("odam", "Odam"), ("hayvon", "Hayvon"), ("obyekt", "Obyekt"), ("jami", "Jami")):
        md.append(f"| {lab} | {int(df[key + '_joriy'].max())} | {df[key + '_joriy'].mean():.2f} "
                  f"| {int(last[key + '_noyob'])} |")
    peak = df.loc[df["jami_joriy"].idxmax()]
    md += ["", f"Eng gavjum lahza: **{float(peak['time_s']):.1f}-sekund** "
               f"({int(peak['jami_joriy'])} ta obyekt).", "", "![Dinamika](dynamics.png)", ""]
    (OUT_DIR / "report_part2.md").write_text("\n".join(md), encoding="utf-8")
    log(f"Saqlandi: {OUT_DIR / 'report_part2.md'}")


TASKS = {21: task21, 22: task22, 23: task23, 24: task24, 25: task25, 26: task26, 27: task27,
         28: task28, 29: task29, 30: task30, 31: task31, 32: task32, 33: task33, 34: task34,
         35: task35, 36: task36, 37: task37, 38: task38, 39: task39, 40: task40}

if __name__ == "__main__":
    run_tasks(TASKS, title="2-QISM: Obyekt aniqlash, kuzatish va sanash (21-40)")
