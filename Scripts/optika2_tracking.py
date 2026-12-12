# -*- coding: utf-8 -*-
"""
OPTIKA · 2-bo'lim (Topshiriq 2.1 - 2.20): Obyektlarni aniqlash, kuzatish va tezlik o'lchash.

    python Scripts/optika2_tracking.py --list
    python Scripts/optika2_tracking.py --task 8 17     # 2.8 va 2.17
    python Scripts/optika2_tracking.py --all

Detektor: OpenCV MOG2 + morfologiya + NMS (GPU va YOLO talab qilmaydi).
Treker: noldan yozilgan Kalman + Venger (SORT), ixtiyoriy tashqi ko'rinish (appearance) bilan.
"""
import time
from pathlib import Path

import cv2
import numpy as np
from optika_common import (OUT, VW, get_media, id_color, linear_sum_assignment, live_or_file, log, max_frames,
                           note_scipy, plt_, put, read_frames,
                           run_tasks, save_csv, save_img, save_json, savefig, synth_mot, table,
                           texture, video_fps)

MOT, STREET = "multi_object_tracking.mp4", "street_motion.mp4"
CHI2_95_4DOF = 9.4877


# ---------------------------------------------------------------------------
# Detektor
# ---------------------------------------------------------------------------
def iou_matrix(a, b):
    """N x 4 va M x 4 ramkalar uchun sikllarsiz N x M IoU (NumPy broadcasting)."""
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    A, B = a[:, None, :], b[None, :, :]
    iw = np.clip(np.minimum(A[..., 2], B[..., 2]) - np.maximum(A[..., 0], B[..., 0]), 0, None)
    ih = np.clip(np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 1], B[..., 1]), 0, None)
    inter = iw * ih
    area_a = (A[..., 2] - A[..., 0]) * (A[..., 3] - A[..., 1])
    area_b = (B[..., 2] - B[..., 0]) * (B[..., 3] - B[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def giou_matrix(a, b):
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    A, B = a[:, None, :], b[None, :, :]
    iou = iou_matrix(a, b)
    cw = np.maximum(A[..., 2], B[..., 2]) - np.minimum(A[..., 0], B[..., 0])     # qamrovchi ramka
    ch = np.maximum(A[..., 3], B[..., 3]) - np.minimum(A[..., 1], B[..., 1])
    c = np.maximum(cw * ch, 1e-9)
    area_a = (A[..., 2] - A[..., 0]) * (A[..., 3] - A[..., 1])
    area_b = (B[..., 2] - B[..., 0]) * (B[..., 3] - B[..., 1])
    union = area_a + area_b - iou * (area_a + area_b) / (1 + iou)
    return iou - (c - union) / c


def nms(boxes, thr=0.3):
    """Non-Maximum Suppression: bir-birini qoplagan ramkalardan kattasini qoldiradi."""
    if len(boxes) < 2:
        return list(boxes)
    b = np.array(boxes, np.float32)
    order = np.argsort(-(b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        order = order[1:][iou_matrix(b[i:i + 1], b[order[1:]])[0] < thr]
    return [list(map(int, b[i])) for i in keep]


class Detector:
    """Fonni ayirish (MOG2 yoki KNN) + morfologik tozalash + konturlar + NMS."""

    def __init__(self, kind="MOG2", min_area=350, shadows=True):
        self.bs = (cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=30, detectShadows=shadows)
                   if kind == "MOG2" else
                   cv2.createBackgroundSubtractorKNN(history=200, dist2Threshold=500, detectShadows=True))
        self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.min_area, self.n = min_area, 0

    def __call__(self, frame):
        m = self.bs.apply(frame)
        m = cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1]                  # soya (127) o'chiriladi
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k, iterations=2)
        self.n += 1
        boxes = []
        if self.n > 4:                                                        # fon modeli isishi
            h, w = m.shape
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                x, y, bw, bh = cv2.boundingRect(c)
                if self.min_area <= bw * bh <= 0.35 * h * w:
                    boxes.append([x, y, x + bw, y + bh])
        return nms(boxes), m


_DET_CACHE = {}


def detections(video, kind="MOG2"):
    """Videoning barcha kadrlari uchun deteksiyalar (bir marta hisoblanadi)."""
    key = (str(video), kind, max_frames())
    if key not in _DET_CACHE:
        det, out = Detector(kind), []
        for _, f in read_frames(video):
            out.append(det(f)[0])
        _DET_CACHE[key] = out
    return _DET_CACHE[key]


# ---------------------------------------------------------------------------
# Kalman filtri va trekerlar
# ---------------------------------------------------------------------------
class Kalman:
    """Umumiy chiziqli Kalman filtri (NumPy): predict() va update(z)."""

    def __init__(self, F, H, Q, R, x0, P0):
        self.F, self.H, self.Q, self.R = F, H, Q, R
        self.x, self.P = np.asarray(x0, float).reshape(-1), P0.astype(float)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def innovation_cov(self):
        return self.H @ self.P @ self.H.T + self.R

    def update(self, z):
        y = np.asarray(z, float) - self.H @ self.x
        S = self.innovation_cov()
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(len(self.x)) - K @ self.H) @ self.P
        return self.x


def cv_kalman_2d(x, y, dt=1.0, q=1.0, r=64.0):
    """Doimiy tezlikli 2D model: holat [x, y, vx, vy], o'lchov [x, y]."""
    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
    return Kalman(F, H, G @ G.T * q, np.eye(2) * r, [x, y, 0, 0], np.diag([r, r, 100.0, 100.0]))


def box_to_z(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w * h, w / max(h, 1e-6)], float)


def x_to_box(x):
    s, r = max(x[2], 1.0), max(x[3], 1e-3)
    w = np.sqrt(s * r)
    h = s / w
    return [x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2]


def appearance(frame, box):
    """HSV rang gistogrammasi (3 x 16 bin) -> L2-normallashgan 48 o'lchamli deskriptor."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = frame.shape[:2]
    crop = frame[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
    if crop.size == 0:
        return np.zeros(48, np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v = np.concatenate([cv2.calcHist([hsv], [c], None, [16], [0, 180 if c == 0 else 256]).ravel()
                        for c in range(3)]).astype(np.float32)
    return v / max(np.linalg.norm(v), 1e-9)


class Track:
    _next = 1

    def __init__(self, box, frame_idx, feat=None):
        F = np.eye(7)
        F[0, 4] = F[1, 5] = F[2, 6] = 1.0                      # [cx, cy, s, r, vx, vy, vs]
        H = np.eye(4, 7)
        Q = np.diag([1, 1, 10, 1e-3, 0.5, 0.5, 1e-2])
        R = np.diag([4, 4, 100, 1e-2])
        P = np.diag([10, 10, 100, 1e-1, 1e3, 1e3, 1e3])
        self.kf = Kalman(F, H, Q, R, np.r_[box_to_z(box), 0, 0, 0], P)
        self.id, Track._next = Track._next, Track._next + 1
        self.hits, self.tsu, self.state, self.coast = 1, 0, "Tentative", 0
        self.feat, self.hist = feat, {frame_idx: [float(v) for v in box]}

    @property
    def box(self):
        return x_to_box(self.kf.x)


class Sort:
    """
    SORT: Kalman bashorat -> Venger (linear_sum_assignment) -> hayot sikli.
    use_app=True bo'lsa xarajat C = lam*(1 - IoU) + (1 - lam)*kosinus masofa (DeepSORT g'oyasi).
    """

    def __init__(self, max_age=10, min_hits=3, iou_thr=0.2, use_app=False, lam=0.5):
        self.max_age, self.min_hits, self.iou_thr = max_age, min_hits, iou_thr
        self.use_app, self.lam, self.tracks, self.dead, self.t = use_app, lam, [], [], 0
        Track._next = 1

    def update(self, dets, frame=None):
        for tr in self.tracks:
            tr.kf.predict()
            tr.tsu += 1
        feats = [appearance(frame, d) for d in dets] if (self.use_app and frame is not None) else None
        matches, un_d = [], list(range(len(dets)))
        if self.tracks and dets:
            iou = iou_matrix([t.box for t in self.tracks], dets)
            cost = 1.0 - iou
            limit = 1.0 - self.iou_thr
            if feats is not None:
                cos = np.array([[1.0 - float(np.dot(t.feat, f)) if t.feat is not None else 0.5
                                 for f in feats] for t in self.tracks])
                cen_t = np.array([t.kf.x[:2] for t in self.tracks])
                cen_d = np.array([box_to_z(d)[:2] for d in dets])
                far = np.linalg.norm(cen_t[:, None] - cen_d[None], axis=2) > 90
                cost = self.lam * (1.0 - iou) + (1 - self.lam) * cos
                cost[far & (iou < 0.01)] = 1e6                 # juda uzoq juftliklar taqiqlanadi
                limit = 0.72
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] <= limit:
                    matches.append((i, j))
            un_d = [j for j in range(len(dets)) if j not in {m[1] for m in matches}]
        # Birlashgan dog' (merge): bitta deteksiya ichiga 2+ tasdiqlangan trek markazi tushsa, obyektlar
        # bir-birini to'sgan. Bunday kadrda treklar yangilanmaydi — Kalman bashorati bilan "suzadi",
        # o'lchami va tashqi ko'rinishi buzilmaydi, ajralgach o'z ID si bilan davom etadi.
        merged, hidden = set(), set()
        conf = [(i, t) for i, t in enumerate(self.tracks) if t.state == "Confirmed" and t.coast < 40]
        for j, d in enumerate(dets):
            inside = [i for i, t in conf if d[0] <= t.kf.x[0] <= d[2] and d[1] <= t.kf.x[1] <= d[3]]
            if len(inside) >= 2:
                merged.add(j)
                hidden.update(inside)
        for i in hidden:
            self.tracks[i].tsu = max(self.tracks[i].tsu - 1, 0)
            self.tracks[i].coast += 1
        matches = [(i, j) for i, j in matches if j not in merged and i not in hidden]
        un_d = [j for j in un_d if j not in merged]
        for i, j in matches:
            tr = self.tracks[i]
            tr.coast = 0
            tr.kf.update(box_to_z(dets[j]))
            tr.hits, tr.tsu = tr.hits + 1, 0
            tr.hist[self.t] = [float(v) for v in dets[j]]
            if feats is not None:
                tr.feat = feats[j] if tr.feat is None else 0.9 * tr.feat + 0.1 * feats[j]
                tr.feat = tr.feat / max(np.linalg.norm(tr.feat), 1e-9)
            if tr.state == "Tentative" and tr.hits >= self.min_hits:
                tr.state = "Confirmed"
        for j in un_d:
            self.tracks.append(Track(dets[j], self.t, feats[j] if feats is not None else None))
        alive = []
        for tr in self.tracks:
            # tasdiqlanmagan trek bir marta ko'rinmasa ham o'chiriladi; tasdiqlangani max_age kutadi
            if tr.tsu > self.max_age or (tr.state == "Tentative" and tr.tsu > 1):
                tr.state = "Deleted"
                self.dead.append(tr)
            else:
                alive.append(tr)
        self.tracks = alive
        self.t += 1
        return self.tracks

    def all_tracks(self):
        return self.dead + self.tracks


class CentroidTracker:
    """Eng oddiy treker: trek va deteksiya markazlari orasidagi Evklid masofasi."""

    def __init__(self, max_dist=60, max_age=8):
        self.max_dist, self.max_age, self.objs, self.nxt, self.total = max_dist, max_age, {}, 1, 0

    def update(self, dets):
        cen = np.array([[(d[0] + d[2]) / 2, (d[1] + d[3]) / 2] for d in dets]).reshape(-1, 2)
        ids, used = list(self.objs), set()
        if ids and len(cen):
            D = np.linalg.norm(np.array([self.objs[i]["c"] for i in ids])[:, None] - cen[None], axis=2)
            r, c = linear_sum_assignment(D)
            for i, j in zip(r, c):
                if D[i, j] <= self.max_dist:
                    self.objs[ids[i]].update(c=cen[j], box=dets[j], miss=0)
                    used.add(j)
        for k in ids:
            if self.objs[k]["miss"] > 0 or not any(np.array_equal(self.objs[k]["box"], dets[j]) for j in used):
                self.objs[k]["miss"] += 1
        for k in [k for k in ids if self.objs[k]["miss"] > self.max_age]:
            del self.objs[k]
        for j in range(len(dets)):
            if j not in used:
                self.objs[self.nxt] = {"c": cen[j], "box": dets[j], "miss": 0}
                self.nxt += 1
                self.total += 1
        return {k: v for k, v in self.objs.items() if v["miss"] == 0}


def draw_box(f, box, tid, text=None, color=None, thick=2):
    x1, y1, x2, y2 = [int(v) for v in box]
    col = color or id_color(tid)
    cv2.rectangle(f, (x1, y1), (x2, y2), col, thick)
    put(f, text if text is not None else f"#{tid}", (x1, max(y1 - 6, 14)), col, 0.5)


def run_sort(video, name=None, tracker=None, draw_extra=None, frames=None, dets=None):
    """SORT ni video ustida yuritadi; ixtiyoriy ravishda annotatsiyali video yozadi."""
    trk = tracker or Sort()
    dets = dets if dets is not None else detections(video)
    src = enumerate(frames) if frames is not None else read_frames(video)
    vw = None
    for i, f in src:
        if i >= len(dets):
            break
        tracks = trk.update(dets[i], f)
        if name:
            if vw is None:
                vw = VW(name, video_fps(video) if frames is None else 25, (f.shape[1], f.shape[0]))
            for tr in tracks:
                if tr.state == "Confirmed" and tr.tsu == 0:
                    draw_box(f, tr.box, tr.id)
            if draw_extra:
                draw_extra(f, i, tracks)
            vw.write(f)
    if vw:
        vw.close()
    return trk


def confirmed(trk, min_len=1):
    return [t for t in trk.all_tracks() if t.hits >= max(trk.min_hits, min_len)]


def longest_track(video):
    """Videodagi eng uzoq kuzatilgan obyekt treki (2.7, 2.10, 2.11 uchun namuna obyekt)."""
    trk = run_sort(video)
    dets = detections(video)
    ts = confirmed(trk) or trk.all_tracks()                    # tasdiqlangani bo'lmasa — har qanday trek
    log(f"Video: {Path(str(video)).name} | kadrlar: {len(dets)} | deteksiyali kadrlar: "
        f"{sum(1 for d in dets if d)} | treklar: {len(ts)}")
    if not ts:
        raise SystemExit(
            f"XATO: '{Path(str(video)).name}' videosida harakatlanuvchi obyekt aniqlanmadi "
            f"({len(dets)} kadr o'qildi). Sabab bo'lishi mumkin: video juda qisqa yoki 'Kadrlar chegarasi' "
            "juda kichik (kamida 30 qo'ying), videoda harakat yo'q, yoki tanlangan sinov videosi mos emas — "
            "'Videolar' sahifasida standart videoga qayting.")
    return max(ts, key=lambda t: len(t.hist))


def mot_metrics(gt, hyp, thr=0.5):
    """gt, hyp: har kadr uchun {id: box}. Qaytaradi: FN, FP, IDSW, GT soni, MOTA."""
    fn = fp = idsw = total = 0
    last = {}
    for g, h in zip(gt, hyp):
        gi, hi = list(g), list(h)
        total += len(gi)
        matched = {}
        if gi and hi:
            iou = iou_matrix([g[k] for k in gi], [h[k] for k in hi])
            r, c = linear_sum_assignment(1 - iou)
            matched = {gi[i]: hi[j] for i, j in zip(r, c) if iou[i, j] >= thr}
        fn += len(gi) - len(matched)
        fp += len(hi) - len(matched)
        for k, v in matched.items():
            if k in last and last[k] != v:
                idsw += 1
            last[k] = v
    return {"GT": total, "FN": fn, "FP": fp, "IDSW": idsw,
            "MOTA": round(1 - (fn + fp + idsw) / max(total, 1), 4)}


def track_hyp(trk, n):
    """Treker tarixini kadrlar bo'yicha {id: box} ro'yxatiga aylantiradi."""
    hyp = [dict() for _ in range(n)]
    for t in confirmed(trk):
        for fi, b in t.hist.items():
            if fi < n:
                hyp[fi][t.id] = b
    return hyp


# ---------------------------------------------------------------------------
def task01():
    """Fonni ayirish (MOG2 va KNN) + Morfologik tozalash detektori"""
    video = get_media(MOT)
    d1, d2, vw, rows, cnt = Detector("MOG2"), Detector("KNN"), None, [], [[], []]
    for i, f in read_frames(video, width=480):
        (b1, m1), (b2, m2) = d1(f), d2(f)
        if vw is None:
            vw = VW("t2_01_mog2_knn.mp4", video_fps(video), (f.shape[1] * 3, f.shape[0]))
        a = f.copy()
        for b in b1:
            cv2.rectangle(a, tuple(b[:2]), tuple(b[2:]), (0, 255, 0), 2)
            rows.append([i, *b])
        v1, v2 = cv2.cvtColor(m1, cv2.COLOR_GRAY2BGR), cv2.cvtColor(m2, cv2.COLOR_GRAY2BGR)
        put(a, f"MOG2 ramkalari: {len(b1)}"); put(v1, "MOG2 niqobi"); put(v2, f"KNN niqobi ({len(b2)})")
        vw.write(np.hstack([a, v1, v2]))
        cnt[0].append(len(b1)); cnt[1].append(len(b2))
    vw.close()
    save_csv("t2_01_boxes.csv", ["kadr", "x1", "y1", "x2", "y2"], rows)
    res = [["MOG2", f"{np.mean(cnt[0]):.2f}", max(cnt[0])], ["KNN", f"{np.mean(cnt[1]):.2f}", max(cnt[1])]]
    table(["usul", "kadrdagi_ortacha_obyekt", "maks"], res)
    save_csv("t2_01_summary.csv", ["usul", "kadrdagi_ortacha_obyekt", "maks"], res)


def task02():
    """Centroid masofasiga asoslangan bazaviy treker"""
    video = get_media(MOT)
    dets, ct, vw = detections(video), CentroidTracker(), None
    for i, f in read_frames(video):
        if i >= len(dets):
            break
        if vw is None:
            vw = VW("t2_02_centroid.mp4", video_fps(video), (f.shape[1], f.shape[0]))
        for tid, o in ct.update(dets[i]).items():
            draw_box(f, o["box"], tid)
            cv2.circle(f, tuple(map(int, o["c"])), 3, id_color(tid), -1)
        put(f, f"Centroid treker   jami ID: {ct.total}")
        vw.write(f)
    vw.close()
    sort_ids = len(confirmed(run_sort(video)))
    save_json("t2_02_result.json", {
        "centroid_jami_ID": ct.total, "SORT_tasdiqlangan_ID": sort_ids,
        "tahlil": "Centroid treker tezlikni bilmaydi: ikki obyekt kesishganda yoki bir necha kadr "
                  "ko'rinmay qolganda eng yaqin markazga bog'lanadi va ID almashadi yoki yangi ID "
                  "ochiladi. Shuning uchun uning ID soni odatda Kalman+IoU trekernikidan ko'p."})
    log(f"Centroid: {ct.total} ta ID; Kalman+IoU (SORT): {sort_ids} ta tasdiqlangan ID")


def task03():
    """Vektorlashgan IoU va GIoU matritsasini hisoblash"""
    rng = np.random.default_rng(0)
    def boxes(n):
        xy = rng.uniform(0, 300, (n, 2)); wh = rng.uniform(30, 120, (n, 2))
        return np.hstack([xy, xy + wh])
    a, b = boxes(5), boxes(6)
    b[0] = a[0] + 6                                            # bitta ataylab yaqin juftlik
    iou, giou = iou_matrix(a, b), giou_matrix(a, b)

    def loop(a, b):                                            # tekshiruv uchun siklli versiya
        out = np.zeros((len(a), len(b)))
        for i, p in enumerate(a):
            for j, q in enumerate(b):
                iw = max(min(p[2], q[2]) - max(p[0], q[0]), 0); ih = max(min(p[3], q[3]) - max(p[1], q[1]), 0)
                u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - iw * ih
                out[i, j] = iw * ih / u
        return out
    diff = float(np.abs(loop(a, b) - iou).max())
    A, B = boxes(400), boxes(400)
    t0 = time.perf_counter(); iou_matrix(A, B); tv = time.perf_counter() - t0
    t0 = time.perf_counter(); loop(A, B); tl = time.perf_counter() - t0
    np.set_printoptions(precision=3, suppress=True)
    print("IoU (5 x 6):\n", iou, "\nGIoU (5 x 6):\n", giou)
    save_json("t2_03_iou_giou.json", {"IoU": np.round(iou, 4), "GIoU": np.round(giou, 4),
                                      "sikl_bilan_maks_farq": diff,
                                      "400x400_vaqt_ms": {"vektorlashgan": round(tv * 1000, 2),
                                                          "sikl": round(tl * 1000, 1),
                                                          "tezlashish_marta": round(tl / max(tv, 1e-9))}})
    log(f"Siklli versiya bilan maks. farq: {diff:.2e}. 400x400: vektor {tv * 1000:.1f} ms, sikl {tl * 1000:.0f} ms")


def task04():
    """Venger algoritmi (Hungarian) bilan optimal 1-ga-1 bog'lash"""
    rng = np.random.default_rng(4)
    tr = np.array([[40, 40, 100, 160], [150, 60, 210, 180], [260, 50, 320, 170],
                   [370, 70, 430, 190], [480, 40, 540, 160]], float)
    det = np.vstack([tr[[1, 0, 3, 2]] + rng.normal(0, 6, (4, 4)),       # 4 ta trek siljib ko'rindi
                     [[600, 300, 650, 400], [20, 300, 70, 380]]])       # 2 ta yangi obyekt
    iou = iou_matrix(tr, det)
    r, c = linear_sum_assignment(1.0 - iou)                    # scipy.optimize (yo'q bo'lsa NumPy zaxirasi)
    note_scipy()
    thr = 0.3
    matches = [(int(i), int(j), round(float(iou[i, j]), 3)) for i, j in zip(r, c) if iou[i, j] >= thr]
    um_t = sorted(set(range(len(tr))) - {m[0] for m in matches})
    um_d = sorted(set(range(len(det))) - {m[1] for m in matches})
    np.set_printoptions(precision=2, suppress=True)
    print("IoU matritsa (5 trek x 6 deteksiya):\n", iou)
    table(["trek", "deteksiya", "IoU"], matches)
    log(f"Mos kelmagan treklar: {um_t}  |  Yangi deteksiyalar: {um_d}")
    save_json("t2_04_hungarian.json", {"iou": np.round(iou, 3), "iou_thresh": thr,
                                       "juftliklar": [{"trek": a, "deteksiya": b, "iou": v} for a, b, v in matches],
                                       "mos_kelmagan_treklar": um_t, "yangi_deteksiyalar": um_d})


def _noisy_path(n=120, sigma=8.0, sharp=False, seed=2):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    if sharp:                                                  # keskin burilishli trayektoriya
        x = np.where(t < 40, 50 + 6 * t, np.where(t < 80, 290, 290 - 6 * (t - 80)))
        y = np.where(t < 40, 100.0, np.where(t < 80, 100 + 6 * (t - 40), 340))
    else:
        x, y = 40 + 4.5 * t, 300 - 0.018 * (t - 60) ** 2 - 1.2 * t
    truth = np.stack([x, y], 1)
    return truth, truth + rng.normal(0, sigma, truth.shape)


def task05():
    """2D doimiy tezlikli Kalman filtrini noldan NumPy da yozish"""
    truth, meas = _noisy_path()
    kf = cv_kalman_2d(*meas[0], q=0.05, r=64.0)
    est = [kf.x[:2].copy()]
    for z in meas[1:]:
        kf.predict()
        est.append(kf.update(z)[:2].copy())
    est = np.array(est)
    rm = lambda a: float(np.sqrt(np.mean(np.sum((a - truth) ** 2, 1))))
    r0, r1 = rm(meas), rm(est)
    plt = plt_()
    plt.figure(figsize=(9, 4.5))
    plt.plot(*truth.T, "k-", lw=2, label="haqiqiy")
    plt.plot(*meas.T, ".", color="tab:red", alpha=0.6, label=f"o'lchov (RMSE {r0:.1f} px)")
    plt.plot(*est.T, "-", color="tab:blue", lw=2, label=f"Kalman (RMSE {r1:.1f} px)")
    plt.gca().invert_yaxis(); plt.legend(); plt.grid(alpha=0.3); plt.title("2D doimiy tezlikli Kalman filtri (NumPy)")
    savefig(plt, "t2_05_kalman.png")
    save_json("t2_05_result.json", {"sigma_px": 8, "RMSE_olchov": round(r0, 3), "RMSE_kalman": round(r1, 3),
                                    "RMSE_kamayishi_%": round((1 - r1 / r0) * 100, 1)})
    log(f"RMSE: {r0:.2f} -> {r1:.2f} px  ({(1 - r1 / r0) * 100:.0f}% kamaydi)")


def task06():
    """Kalman filtrida Q va R kovariatsiyalar nisbati tahlili"""
    truth, meas = _noisy_path(sharp=True, sigma=6.0)
    plt = plt_()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    rows = []
    for a, ratio in zip(ax, (0.001, 0.1, 10.0)):
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 36.0            # R
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 36.0 * ratio        # Q = ratio * R
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 100
        kf.statePost = np.array([[meas[0, 0]], [meas[0, 1]], [0], [0]], np.float32)
        est, gain = [], []
        for z in meas:
            kf.predict()
            est.append(kf.correct(z.astype(np.float32).reshape(2, 1))[:2].ravel().copy())
            gain.append(float(kf.gain[0, 0]))
        est = np.array(est)
        err = np.linalg.norm(est - truth, axis=1)
        jitter = float(np.std(np.diff(est, 2, axis=0)))                        # silliqlik (kichik = silliq)
        rows.append([ratio, f"{np.mean(gain[20:]):.3f}", f"{err.mean():.2f}", f"{err[40:55].max():.1f}", f"{jitter:.2f}"])
        a.plot(*truth.T, "k-", lw=2); a.plot(*meas.T, ".", color="tab:red", alpha=0.4); a.plot(*est.T, color="tab:blue", lw=2)
        a.set_title(f"Q/R = {ratio}   (K = {np.mean(gain[20:]):.2f})"); a.grid(alpha=0.3)
    ax[0].invert_yaxis()
    savefig(plt, "t2_06_qr_ratio.png")
    header = ["Q/R", "Kalman_kuchi_K", "ortacha_xato_px", "burilishdagi_kechikish_px", "titrash"]
    table(header, rows)
    save_csv("t2_06_qr_ratio.csv", header, rows)
    log("Kichik Q/R: silliq, lekin burilishda kechikadi. Katta Q/R: o'lchovga yopishadi, shovqinli.")


def task07():
    """Qisqa muddatli to'silish (Occlusion) paytida Kalman bashorati"""
    video = get_media(MOT)
    tr = longest_track(video)
    f0 = min(tr.hist)
    occ = range(f0 + 15, f0 + 29)                              # 15-28 kadrlar: deteksiya yo'q
    kf, vw, err, path, pred_path, wh = None, None, None, [], [], (40, 40)
    for i, f in read_frames(video):
        if vw is None:
            vw = VW("t2_07_occlusion.mp4", video_fps(video), (f.shape[1], f.shape[0]))
        box = tr.hist.get(i)
        hidden = i in occ
        if box is not None and kf is None and i >= f0:
            c = box_to_z(box)
            kf, wh = cv_kalman_2d(c[0], c[1], q=0.5, r=9.0), (box[2] - box[0], box[3] - box[1])
        elif kf is not None and i <= max(tr.hist):
            kf.predict()
            if box is not None:
                wh = (box[2] - box[0], box[3] - box[1]) if not hidden else wh
                if hidden:                                     # faqat predict(), correct yo'q
                    err = float(np.linalg.norm(kf.x[:2] - box_to_z(box)[:2]))   # to'silish oxiridagi xato
                else:
                    kf.update(box_to_z(box)[:2])
        if kf is not None and i <= max(tr.hist):
            cx, cy = kf.x[:2]
            pb = [cx - wh[0] / 2, cy - wh[1] / 2, cx + wh[0] / 2, cy + wh[1] / 2]
            if hidden and box is not None:
                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(f, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), (128, 128, 128), -1)    # sun'iy to'siq
                pred_path.append((int(cx), int(cy)))
                draw_box(f, pb, tr.id, "bashorat (predict)", (0, 0, 255), 2)
            else:
                path.append((int(cx), int(cy)))
                draw_box(f, pb, tr.id, f"#{tr.id} Kalman", (0, 220, 0), 2)
            if len(path) > 1:
                cv2.polylines(f, [np.array(path, np.int32)], False, (0, 220, 0), 2)
            if len(pred_path) > 1:
                cv2.polylines(f, [np.array(pred_path, np.int32)], False, (0, 0, 255), 2)
        put(f, f"Kadr {i}  " + ("TO'SILGAN: faqat bashorat" if hidden else ""))
        vw.write(f)
    if vw:
        vw.close()
    if max(tr.hist) < occ[0]:
        log(f"Eslatma: trek {len(tr.hist)} kadr davom etgan, to'silish oralig'iga ({occ[0]}-{occ[-1]}) yetmadi. "
            "Uzunroq video yoki kattaroq 'Kadrlar chegarasi' kerak.")
    save_json("t2_07_result.json", {"trek_ID": tr.id, "tosilgan_kadrlar": [occ[0], occ[-1]],
                                    "tosilish_davomiyligi_kadr": len(occ),
                                    "tosilish_oxiridagi_bashorat_xatosi_px": None if err is None else round(err, 2)})
    log(f"{len(occ)} kadr deteksiyasiz. To'silish oxiridagi bashorat xatosi: {err if err is None else round(err, 1)} px")


def task08():
    """To'liq SORT (Simple Online and Realtime Tracking) trekerini qurish"""
    video = get_media(MOT)
    t0 = time.time()
    trk = run_sort(video, "t2_08_sort.mp4", draw_extra=lambda f, i, ts: put(
        f, f"SORT [cx,cy,s,r,vx,vy,vs]   faol treklar: {sum(t.state == 'Confirmed' for t in ts)}"))
    ts = confirmed(trk)
    lens = [len(t.hist) for t in ts]
    save_json("t2_08_sort.json", {"holat_vektori": "[cx, cy, s, r, vx, vy, vs]", "kadrlar": trk.t,
                                  "tasdiqlangan_treklar": len(ts),
                                  "ortacha_trek_uzunligi_kadr": round(float(np.mean(lens)), 1) if lens else 0,
                                  "fps": round(trk.t / (time.time() - t0), 1),
                                  "treklar": [{"id": t.id, "birinchi_kadr": min(t.hist), "oxirgi_kadr": max(t.hist),
                                               "uzunligi": len(t.hist)} for t in ts]})
    log(f"{trk.t} kadr, {len(ts)} ta tasdiqlangan trek")


def task09():
    """Treklar hayot sikli: Tentative, Confirmed va Deleted holatlari"""
    video = get_media(MOT)
    base = detections(video)
    rng = np.random.default_rng(9)
    f0 = next(f for _, f in read_frames(video, limit=1))
    h, w = f0.shape[:2]
    noisy, n_fp = [], 0
    for d in base:                                             # har kadrga 0-2 ta yolg'on chaqnash
        extra = []
        for _ in range(int(rng.integers(0, 3))):
            x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 90))
            extra.append([x, y, x + int(rng.integers(25, 55)), y + int(rng.integers(40, 85))])
        n_fp += len(extra)
        noisy.append(list(d) + extra)
    shown = {"n": 0}

    def extra(f, i, ts):
        for t in ts:
            if t.state == "Tentative":
                draw_box(f, t.box, t.id, "tentative", (140, 140, 140), 1)
        shown["n"] += sum(t.state == "Confirmed" and t.tsu == 0 for t in ts)
        put(f, "yashil/rangli: Confirmed (hits >= 3)   kulrang: Tentative")
    strict = run_sort(video, "t2_09_lifecycle.mp4", Sort(max_age=10, min_hits=3), extra, dets=noisy)
    naive = run_sort(video, None, Sort(max_age=10, min_hits=1), dets=noisy)
    clean = run_sort(video, None, Sort(max_age=10, min_hits=3))
    res = {"qoshilgan_yolgon_deteksiyalar": n_fp,
           "treklar_soni": {"min_hits=1 (filtrsiz)": len(confirmed(naive)),
                            "min_hits=3, max_age=10": len(confirmed(strict)),
                            "shovqinsiz etalon": len(confirmed(clean))},
           "olib_tashlangan_soxta_treklar": len(confirmed(naive)) - len(confirmed(strict))}
    save_json("t2_09_lifecycle.json", res)
    log(f"Yolg'on deteksiyalar: {n_fp}. Treklar: filtrsiz {res['treklar_soni']['min_hits=1 (filtrsiz)']}, "
        f"hayot sikli bilan {res['treklar_soni']['min_hits=3, max_age=10']}, etalon {res['treklar_soni']['shovqinsiz etalon']}")


class TemplateTracker:
    """
    Zaxira bir obyektli treker (har qanday OpenCV yig'masida ishlaydi): obyekt namunasini
    oldingi joyi atrofida cv2.matchTemplate bilan qidiradi. init(frame, (x, y, w, h)), update(frame).
    """

    def __init__(self, search=28, min_score=0.45):
        self.search, self.min_score = search, min_score

    def init(self, frame, bbox):
        x, y, w, h = [int(v) for v in bbox]
        H, W = frame.shape[:2]
        x, y = max(x, 0), max(y, 0)
        w, h = max(min(w, W - x), 4), max(min(h, H - y), 4)
        self.box = [x, y, w, h]
        self.tpl = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        return True

    def update(self, frame):
        x, y, w, h = self.box
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        H, W = g.shape
        x0, y0 = max(x - self.search, 0), max(y - self.search, 0)
        x1, y1 = min(x + w + self.search, W), min(y + h + self.search, H)
        win = g[y0:y1, x0:x1]
        if win.shape[0] < self.tpl.shape[0] or win.shape[1] < self.tpl.shape[1]:
            return False, tuple(self.box)
        res = cv2.matchTemplate(win, self.tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if not np.isfinite(score) or score < self.min_score:
            return False, tuple(self.box)
        self.box = [x0 + loc[0], y0 + loc[1], w, h]
        return True, tuple(self.box)


def clip_bbox(box, frame):
    """[x1, y1, x2, y2] -> kadr ichiga sig'adigan (x, y, w, h); trekerlar kadrdan chiqqan ramkada xato beradi."""
    H, W = frame.shape[:2]
    x1, y1 = int(max(min(box[0], W - 5), 0)), int(max(min(box[1], H - 5), 0))
    x2, y2 = int(min(max(box[2], x1 + 4), W)), int(min(max(box[3], y1 + 4), H))
    return (x1, y1, x2 - x1, y2 - y1)


def _make_tracker(name):
    if name == "Template":
        return TemplateTracker()
    for mod in (cv2, getattr(cv2, "legacy", None)):
        fn = getattr(mod, f"Tracker{name}_create", None) if mod is not None else None
        if fn is not None:
            try:
                return fn()
            except Exception:
                pass
    return None


def task10():
    """Bir obyektli trekerlar (CSRT, KCF, MIL) tezlik va aniqlik taqqoslovi"""
    video = get_media(MOT)
    ref = longest_track(video)                                 # etalon: SORT treki (psevdo ground-truth)
    f0, f1 = min(ref.hist), min(max(ref.hist), min(ref.hist) + 120)
    frames = {i: f for i, f in read_frames(video) if f0 <= i <= f1}
    rows = []
    for name in ("CSRT", "KCF", "MIL", "Template"):
        tr = _make_tracker(name)
        if tr is None:
            rows.append([name, "-", "-", "-", "bu OpenCV yig'masida yo'q (opencv-contrib-python kerak)"])
            continue
        try:
            tr.init(frames[f0], clip_bbox(ref.hist[f0], frames[f0]))
            cle, ious, lost, t0, n = [], [], 0, time.perf_counter(), 0
            for i in range(f0 + 1, f1 + 1):
                if i not in frames:
                    break
                ok, bb = tr.update(frames[i])
                n += 1
                if not ok:
                    lost += 1
                    continue
                g = ref.hist.get(i)
                if g is not None:
                    p = [bb[0], bb[1], bb[0] + bb[2], bb[1] + bb[3]]
                    cle.append(float(np.linalg.norm(box_to_z(p)[:2] - box_to_z(g)[:2])))
                    ious.append(float(iou_matrix([p], [g])[0, 0]))
            fps = n / max(time.perf_counter() - t0, 1e-9)
            rows.append([name, f"{fps:.0f}", f"{np.mean(cle):.1f}" if cle else "-",
                         f"{np.mean(ious):.3f}" if ious else "-", f"yo'qotdi: {lost} kadr"])
        except Exception as e:                                 # bitta treker xatosi jadvalni to'xtatmaydi
            rows.append([name, "-", "-", "-", f"ishlamadi: {type(e).__name__}: {str(e)[:70]}"])
    header = ["treker", "FPS", "markaz_xatosi_CLE_px", "ortacha_IoU", "izoh"]
    table(header, rows)
    save_csv("t2_10_single_trackers.csv", header, rows)
    log("Etalon sifatida SORT treki olingan (qo'lda belgilangan ground-truth emas). 'Template' — "
        "matchTemplate asosidagi oddiy zaxira treker, har qanday OpenCV yig'masida ishlaydi.")


def task11():
    """Single-Object Treker + Avtomatik qayta deteksiya (Hybrid Re-init)"""
    video = get_media(MOT)
    ref = longest_track(video)
    f0 = min(ref.hist)
    det, tr, vw, name = Detector(), None, None, None
    reinit, weak, last_c, i = 0, 0, None, -1

    def start(frame, box_xyxy):
        """Mavjud trekerlardan birinchisini ishga tushiradi (KCF -> CSRT -> MIL -> Template)."""
        for nm in ((name,) if name else ("KCF", "CSRT", "MIL", "Template")):
            t = _make_tracker(nm)
            if t is None:
                continue
            try:
                t.init(frame, clip_bbox(box_xyxy, frame))
                return t, nm
            except Exception:
                continue
        t = TemplateTracker()
        t.init(frame, clip_bbox(box_xyxy, frame))
        return t, "Template"

    for i, f in read_frames(video):
        boxes, mask = det(f)
        if vw is None:
            vw = VW("t2_11_hybrid_reinit.mp4", video_fps(video), (f.shape[1], f.shape[0]))
        if i == f0:
            b = ref.hist[f0]
            tr, name = start(f, b)
            last_c = box_to_z(b)[:2]
        elif tr is not None and i > f0:
            try:
                ok, bb = tr.update(f)
            except Exception:                                  # treker ichki xatosi = "yo'qotdi"
                ok, bb = False, None
            if ok:
                x, y, w, h = [int(v) for v in bb]
                roi = mask[max(y, 0):max(y, 0) + h, max(x, 0):max(x, 0) + w]
                weak = weak + 1 if (roi.size == 0 or (roi > 0).mean() < 0.08) else 0   # ramkada harakat yo'q
            if not ok or weak >= 6:                            # treker adashdi -> detektordan qayta tiklash
                ok = False
                if boxes:
                    nb = min(boxes, key=lambda q: np.linalg.norm(box_to_z(q)[:2] - last_c))
                    tr, name = start(f, nb)
                    bb, ok, weak = clip_bbox(nb, f), True, 0
                    reinit += 1
                    put(f, "QAYTA TIKLANDI (detektor)", (10, 50), (0, 0, 255))
            if ok:
                x, y, w, h = [int(v) for v in bb]
                last_c = np.array([x + w / 2, y + h / 2])
                cv2.rectangle(f, (x, y), (x + w, y + h), (0, 255, 0), 2)
        put(f, f"{name or ''} + avtomatik qayta deteksiya   tiklashlar: {reinit}")
        vw.write(f)
    if vw:
        vw.close()
    save_json("t2_11_result.json", {"treker": name, "qayta_tiklashlar": reinit, "kadrlar": i + 1,
                                    "qoida": "update() False qaytarsa yoki ramka ichida 6 kadr harakat bo'lmasa"})
    log(f"Treker: {name}; avtomatik qayta tiklashlar: {reinit}")


def task12():
    """Mahalanobis masofasi va Chi-Square (9.4877) darvoza filtri"""
    try:
        from scipy.stats import chi2
        chi2_95 = float(chi2.ppf(0.95, 4))
    except ImportError:
        chi2_95 = CHI2_95_4DOF                                 # jadval qiymati (4 erkinlik darajasi, 95%)
        note_scipy()
    tr = Track([200, 150, 260, 290], 0)
    for b in ([204, 151, 264, 291], [208, 152, 268, 292], [212, 153, 272, 293]):   # trek 3 kadr kuzatildi
        tr.kf.predict(); tr.kf.update(box_to_z(b))
    tr.kf.predict()
    z_pred, S = tr.kf.H @ tr.kf.x, tr.kf.innovation_cov()
    cands = {"yaqin (haqiqiy davom)": [216, 154, 276, 294], "biroz siljigan": [222, 158, 282, 298],
             "o'lcham keskin o'zgargan": [214, 150, 300, 340], "uzoqqa sakragan": [330, 150, 390, 290],
             "butunlay boshqa joy": [40, 300, 100, 440]}
    Si, rows, gate = np.linalg.inv(S), [], []
    for name, b in cands.items():
        y = box_to_z(b) - z_pred
        d2 = float(y @ Si @ y)                                 # d = (z - z_pred)^T S^-1 (z - z_pred)
        ok = d2 <= CHI2_95_4DOF
        gate.append(1.0 if ok else float("inf"))
        rows.append([name, f"{d2:.2f}", "ruxsat" if ok else "RAD ETILDI (xarajat = inf)"])
    table(["nomzod deteksiya", "Mahalanobis d^2", "darvoza (9.4877)"], rows)
    save_json("t2_12_gating.json", {"chi2_95%_4_erkinlik_darajasi": round(chi2_95, 4),
                                    "z_bashorat_[cx,cy,s,r]": np.round(z_pred, 2), "S": np.round(S, 3),
                                    "nomzodlar": [{"nom": r[0], "d2": float(r[1]), "natija": r[2]} for r in rows],
                                    "gating_qatori": ["inf" if g == float("inf") else 1 for g in gate]})


def task13():
    """HSV rang gistogrammasi asosida Appearance Embedding deskriptori"""
    video = get_media(MOT)
    dets = detections(video)
    best = max(range(len(dets)), key=lambda i: min(len(dets[i]), 6))
    frame = next(f for i, f in read_frames(video) if i == best)
    boxes = dets[best][:6]
    crops = [frame[b[1]:b[3], b[0]:b[2]] for b in boxes]
    if len(crops) < 3:                                         # obyekt kam bo'lsa — rangli namunalar
        log("Videoda kesmalar kam; rangli sintetik kesmalar ishlatiladi.")
        frame = np.zeros((120, 480, 3), np.uint8)
        boxes = []
        for k, c in enumerate([(40, 40, 220), (40, 200, 40), (220, 120, 30), (45, 45, 210)]):
            frame[10:110, 10 + k * 115: 100 + k * 115] = c
            boxes.append([10 + k * 115, 10, 100 + k * 115, 110])
        crops = [frame[b[1]:b[3], b[0]:b[2]] for b in boxes]
    feats = np.array([appearance(frame, b) for b in boxes])
    dist = 1.0 - feats @ feats.T                               # kosinus masofa matritsasi
    plt = plt_()
    n = len(crops)
    fig = plt.figure(figsize=(3 + n * 1.3, 5.2))
    for k, c in enumerate(crops):
        a = fig.add_subplot(2, n, k + 1); a.imshow(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)); a.set_title(f"#{k}"); a.axis("off")
    a = fig.add_subplot(2, 1, 2)
    im = a.imshow(dist, cmap="viridis", vmin=0, vmax=max(float(dist.max()), 0.05))
    for (i, j), v in np.ndenumerate(dist):
        a.text(j, i, f"{v:.2f}", ha="center", va="center", color="w", fontsize=8)
    a.set_title("Kosinus masofa (0 = bir xil ko'rinish)"); fig.colorbar(im, ax=a, fraction=0.03)
    savefig(plt, "t2_13_embedding.png")
    save_json("t2_13_embedding.json", {"olcham": int(feats.shape[1]), "L2_normalar": np.round(np.linalg.norm(feats, axis=1), 4),
                                       "kosinus_masofa": np.round(dist, 4)})
    log(f"{n} ta kesma, deskriptor o'lchami {feats.shape[1]}, L2 norma = 1.0")


def _synth_eval(use_app):
    frames, gt = synth_mot()
    det = Detector(min_area=300)
    dets = [det(f)[0] for f in frames]
    trk = run_sort(None, None, Sort(max_age=10, min_hits=3, use_app=use_app), frames=frames, dets=dets)
    return frames, gt, dets, trk


def task14():
    """DeepSORT g'oyasi: Kalman + IoU + Appearance bilan ID Switch ni yo'qotish"""
    res, vids = {}, {}
    for name, app in (("SORT (faqat IoU)", False), ("Appearance-aware", True)):
        frames, gt, dets, trk = _synth_eval(app)
        m = mot_metrics(gt, track_hyp(trk, len(frames)))
        res[name] = {**m, "treklar_soni": len(confirmed(trk))}
        vids[name] = (frames, track_hyp(trk, len(frames)))
    vw = VW("t2_14_sort_vs_appearance.mp4", 25, (640 * 2, 480))
    names = list(vids)
    for i in range(len(vids[names[0]][0])):
        panes = []
        for nme in names:
            f = vids[nme][0][i].copy()
            for tid, b in vids[nme][1][i].items():
                draw_box(f, b, tid)
            put(f, f"{nme}   IDSW = {res[nme]['IDSW']}")
            panes.append(f)
        vw.write(np.hstack(panes))
    vw.close()
    rows = [[k, v["treklar_soni"], v["IDSW"], v["FN"], v["FP"], v["MOTA"]] for k, v in res.items()]
    header = ["treker", "treklar", "ID_Switch", "FN", "FP", "MOTA"]
    table(header, rows)
    save_csv("t2_14_idswitch.csv", header, rows)
    video = get_media(MOT)                                     # real videoda (GT yo'q): treklar soni
    real = {n: len(confirmed(run_sort(video, None, Sort(use_app=a)))) for n, a in (("SORT", False), ("Appearance", True))}
    save_json("t2_14_result.json", {"sintetik_GT_sahna (5 obyekt markazda kesishadi)": res,
                                    f"{video.name}: tasdiqlangan treklar soni (GT yo'q)": real,
                                    "xarajat": "C = 0.5*(1 - IoU) + 0.5*kosinus_masofa"})
    a, b = res["SORT (faqat IoU)"]["IDSW"], res["Appearance-aware"]["IDSW"]
    log(f"Sintetik GT sahnada ID Switch: SORT = {a}, Appearance-aware = {b}"
        + (" -> tashqi ko'rinish ID almashishni kamaytirdi." if b < a else
           " -> bu sahnada ikkalasi ham bir xil (Kalman bashorati kesishishdan o'zi olib o'tadi)."))
    log(f"{video.name}: treklar soni SORT = {real['SORT']}, Appearance = {real['Appearance']}. "
        + ("Appearance treker kamroq trek ochdi: uzilgan obyektni tashqi ko'rinishi bo'yicha eski ID siga "
           "qaytardi (SORT esa yangi ID bergan)." if real["Appearance"] < real["SORT"] else
           "Bu videoda treklar soni farq qilmadi."))


def task15():
    """Virtual chiziqni kesib o'tish hisoblagichi (Line Crossing Counter)"""
    video = get_media(MOT)
    st = {"in": 0, "out": 0, "prev": {}, "done": set(), "x": None}

    def extra(f, i, ts):
        if st["x"] is None:
            st["x"] = 240 if f.shape[1] >= 480 else f.shape[1] // 2
        X = st["x"]
        for t in ts:
            if t.state != "Confirmed":
                continue
            x = t.kf.x[0]
            p = st["prev"].get(t.id)
            if p is not None and t.id not in st["done"] and (p - X) * (x - X) < 0:   # ishora o'zgardi
                st["in" if x > p else "out"] += 1
                st["done"].add(t.id)
            st["prev"][t.id] = x
        cv2.line(f, (X, 0), (X, f.shape[0]), (0, 0, 255), 2)
        put(f, f"IN (chapdan o'ngga): {st['in']}    OUT (o'ngdan chapga): {st['out']}")
    run_sort(video, "t2_15_line_crossing.mp4", Sort(use_app=True), draw_extra=extra)
    save_json("t2_15_line_crossing.json", {"chiziq_x": st["x"], "IN": st["in"], "OUT": st["out"],
                                           "sanalgan_ID": sorted(st["done"])})
    log(f"x = {st['x']}: IN = {st['in']}, OUT = {st['out']}")


def task16():
    """Belgilangan hududda bo'lish vaqtini (Dwell Time) o'lchash"""
    video = get_media(MOT)
    fps = video_fps(video)
    st = {"roi": None, "cnt": {}}

    def extra(f, i, ts):
        h, w = f.shape[:2]
        if st["roi"] is None:
            st["roi"] = np.array([[w * 0.30, h * 0.30], [w * 0.72, h * 0.26], [w * 0.80, h * 0.78], [w * 0.24, h * 0.82]], np.int32)
        ov = f.copy()
        cv2.fillPoly(ov, [st["roi"]], (0, 255, 255))
        cv2.addWeighted(ov, 0.15, f, 0.85, 0, f)
        cv2.polylines(f, [st["roi"]], True, (0, 255, 255), 2)
        inside = 0
        for t in ts:
            if t.state != "Confirmed" or t.tsu:
                continue
            cx, cy = float(t.kf.x[0]), float(t.kf.x[1])
            if cv2.pointPolygonTest(st["roi"], (cx, cy), False) >= 0:
                st["cnt"][t.id] = st["cnt"].get(t.id, 0) + 1
                inside += 1
            if t.id in st["cnt"]:
                put(f, f"{st['cnt'][t.id] / fps:.1f}s", (int(cx) - 14, int(cy)), (0, 255, 255), 0.5)
        put(f, f"Zonada hozir: {inside}   zonaga kirganlar: {len(st['cnt'])}")
    run_sort(video, "t2_16_dwell_time.mp4", Sort(use_app=True), draw_extra=extra)
    rows = [[k, v, f"{v / fps:.2f}"] for k, v in sorted(st["cnt"].items())]
    save_csv("t2_16_dwell_time.csv", ["track_id", "zonadagi_kadrlar", "sekund"], rows)
    log(f"FPS = {fps:.1f}. Zonaga kirgan obyektlar: {len(rows)}")


# --- 2.17: BEV gomografiya + metrik Kalman -----------------------------------
def metric_kalman(X, Y, fps):
    """Holat [X, Y, vX, vY] to'g'ridan-to'g'ri metr va m/s birliklarida."""
    return cv_kalman_2d(X, Y, dt=1.0 / fps, q=1.0, r=0.04)


def to_world(H, u, v):
    p = H @ np.array([u, v, 1.0])
    return p[0] / p[2], p[1] / p[2]


def highway_benchmark(save=True, raw_path=None):
    """Kalibrlangan sintetik avtomagistral: haqiqiy tezliklar 36, 54, 72 km/soat.
    raw_path berilsa, annotatsiyasiz sahna videosi ham shu faylga yoziladi."""
    fps, W, Hh = 25.0, 640, 480
    world = np.float32([[0, 0], [12, 0], [12, 60], [0, 60]])              # metr
    img = np.float32([[40, 470], [600, 470], [390, 120], [250, 120]])     # piksel
    Hw2i = cv2.getPerspectiveTransform(world, img)
    Hi2w = np.linalg.inv(Hw2i)
    road = cv2.GaussianBlur(texture(700, 240, seed=21), (7, 7), 0)
    road = cv2.cvtColor((cv2.cvtColor(road, cv2.COLOR_BGR2GRAY) * 0.25 + 70).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for x in (80, 160):
        for y in range(0, 700, 60):
            cv2.line(road, (x, y), (x, y + 30), (220, 220, 220), 2)
    S = np.float32([[20, 0, 0], [0, -700 / 60, 700], [0, 0, 1]])           # metr -> road tasviri pikseli
    bg = cv2.warpPerspective(road, Hw2i @ np.linalg.inv(S), (W, Hh), borderValue=(60, 90, 60))
    cars = [(2.0, 10.0, (60, 60, 255)), (6.0, 15.0, (60, 255, 60)), (10.0, 20.0, (255, 200, 40))]   # X, m/s, rang
    det, trk, vw = Detector(min_area=60, shadows=False), Sort(max_age=5, min_hits=3, iou_thr=0.05), None
    for _ in range(80):                                        # fon modelini bo'sh yo'lda o'rgatish
        det(bg)
    kfs, raw, kfv, prev, lane = {}, {}, {}, {}, {}
    if save:
        vw = VW("t2_17_benchmark.mp4", fps, (W, Hh))
    raw_vw = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, Hh)) if raw_path else None
    for i in range(170):
        f = bg.copy()
        for X, v, col in cars:
            Y = 1.0 + v * (i - 12) / fps
            if i < 12 or Y > 52:
                continue
            foot = np.float32([[X - 1, Y], [X + 1, Y], [X + 1, Y + 4.5], [X - 1, Y + 4.5]]).reshape(-1, 1, 2)
            cv2.fillPoly(f, [cv2.perspectiveTransform(foot, Hw2i).astype(np.int32)], col)
        if raw_vw is not None:
            raw_vw.write(f)
        boxes, _ = det(f)
        for t in trk.update(boxes, f):
            if t.state != "Confirmed" or t.tsu:
                continue
            b = t.hist[max(t.hist)]
            Xw, Yw = to_world(Hi2w, (b[0] + b[2]) / 2, b[3])               # yerga tegish nuqtasi (pastki markaz)
            if not 0 < Yw < 40:                                            # uzoqda 1 px > 0.4 m
                continue
            if t.id not in kfs:
                kfs[t.id], raw[t.id], kfv[t.id], lane[t.id] = metric_kalman(Xw, Yw, fps), [], [], Xw
            else:
                kfs[t.id].predict(); kfs[t.id].update([Xw, Yw])
                raw[t.id].append(np.hypot(Xw - prev[t.id][0], Yw - prev[t.id][1]) * fps * 3.6)
                kfv[t.id].append(np.hypot(*kfs[t.id].x[2:]) * 3.6)
            prev[t.id] = (Xw, Yw)
            if save and kfv[t.id]:
                draw_box(f, b, t.id, f"#{t.id} {kfv[t.id][-1]:.1f} km/soat")
        if save:
            put(f, "Kalibrlangan sinov: haqiqiy tezliklar 36 / 54 / 72 km/soat")
            vw.write(f)
    if save:
        vw.close()
    if raw_vw is not None:
        raw_vw.release()
    gt = {X: v * 3.6 for X, v, _ in cars}
    tracks = []
    for tid, v in kfv.items():
        if len(v) < 20:
            continue
        stable = np.array(v[12:])                                          # filtr yaqinlashgandan keyin
        g = gt[min(gt, key=lambda X: abs(X - lane[tid]))]
        tracks.append({"track_id": tid, "gt_kmh": g, "median_kf_kmh": round(float(np.median(stable)), 2),
                       "std_kf_kmh": round(float(np.std(stable)), 2),
                       "std_raw_kmh": round(float(np.std(raw[tid][12:])), 2),
                       "xato_kmh": round(abs(float(np.median(stable)) - g), 2)})
    mae = round(float(np.mean([t["xato_kmh"] for t in tracks])), 3) if tracks else None
    return {"gt_speeds_kmh": sorted(gt.values()), "measured_tracks": tracks, "overall_mae_kmh": mae}


def task17():
    """Gomografiya (Homography) yordamida real tezlikni (km/soat) baholash"""
    summary = highway_benchmark()
    rows = [[t["track_id"], t["gt_kmh"], t["median_kf_kmh"], t["std_kf_kmh"], t["std_raw_kmh"], t["xato_kmh"]]
            for t in summary["measured_tracks"]]
    header = ["ID", "haqiqiy_km/soat", "Kalman_mediana", "Kalman_std", "xom_std", "xato"]
    table(header, rows)
    save_csv("t2_17_benchmark.csv", header, rows)
    log(f"Kalibrlangan sinov: umumiy MAE = {summary['overall_mae_kmh']} km/soat")

    video = get_media(MOT)                                      # tanlangan video: taxminiy kalibrlash
    res = speed_video(video, "t2_17_speed.mp4")
    save_json("t2_17_speed.json", {"kalibrlangan_sinov": summary, video.name: res})


def speed_video(video, out_name, limit=60.0, frame_limit=None):
    """
    Istalgan videoda BEV gomografiya + metrik Kalman bilan tezlik (km/soat).
    4 tayanch nuqta TAXMINIY: kadr pastidagi trapetsiya 8 m x 30 m deb olinadi.
    """
    fps = video_fps(video)
    st = {"H": None, "kf": {}, "v": {}, "max": {}}
    det, trk, vw, n = Detector(), Sort(use_app=True), None, 0
    for i, f in read_frames(video, limit=frame_limit):
        h, w = f.shape[:2]
        if vw is None:
            vw = VW(out_name, fps, (w, h))
            st["pix"] = np.float32([[w * 0.10, h * 0.95], [w * 0.90, h * 0.95], [w * 0.68, h * 0.35], [w * 0.32, h * 0.35]])
            st["H"] = cv2.getPerspectiveTransform(st["pix"], np.float32([[0, 0], [8, 0], [8, 30], [0, 30]]))
        cv2.polylines(f, [st["pix"].astype(np.int32)], True, (255, 200, 0), 1)
        for t in trk.update(det(f)[0], f):
            if t.state != "Confirmed" or t.tsu:
                continue
            b = t.box
            Xw, Yw = to_world(st["H"], (b[0] + b[2]) / 2, b[3])     # yerga tegish nuqtasi
            if not (-2 < Xw < 10 and -2 < Yw < 32):                 # kalibrlangan hududdan tashqarida ishonchsiz
                draw_box(f, b, t.id, f"#{t.id}", (150, 150, 150), 1)
                continue
            if t.id not in st["kf"]:
                st["kf"][t.id] = metric_kalman(Xw, Yw, fps)
                continue
            k = st["kf"][t.id]
            k.predict(); k.update([Xw, Yw])
            v = float(np.hypot(*k.x[2:]) * 3.6)
            st["v"].setdefault(t.id, []).append(v)
            if len(st["v"][t.id]) > 8:
                st["max"][t.id] = max(st["max"].get(t.id, 0), v)
                over = v > limit
                draw_box(f, b, t.id, f"#{t.id} {v:.0f} km/soat", (0, 0, 255) if over else (0, 220, 0), 3 if over else 2)
        put(f, f"BEV + metrik Kalman (taxminiy kalibrlash 8 x 30 m)   limit {limit:.0f} km/soat")
        vw.write(f)
        n += 1
    if vw:
        vw.close()
    med = {k: float(np.median(v[8:])) for k, v in st["v"].items() if len(v) > 8}
    return {"eslatma": "4 tayanch nuqta TAXMINIY olingan (kadr pastidagi trapetsiya = 8 m x 30 m). Haqiqiy tezlik "
                       "uchun yo'ldagi ma'lum masofalarni o'lchab, shu nuqtalarni almashtiring.",
            "kadrlar": n, "limit_kmh": limit,
            "mediana_tezlik_kmh": {f"ID_{k}": round(v, 1) for k, v in sorted(med.items())},
            "maks_tezlik_kmh": {f"ID_{k}": round(v, 1) for k, v in sorted(st["max"].items())},
            "limitdan_oshganlar": sorted(k for k, v in st["max"].items() if v > limit)}


def task18():
    """Obyektlar harakat zichligi issiqlik xaritasi (Trajectory Heatmap)"""
    video = get_media(MOT)
    trk = run_sort(video, None, Sort(use_app=True))
    last = None
    for _, f in read_frames(video):
        last = f
    acc = np.zeros(last.shape[:2], np.float32)
    for t in confirmed(trk):
        for b in t.hist.values():
            cx, cy = int((b[0] + b[2]) / 2), int(b[3])          # oyoq nuqtasi
            if 0 <= cy < acc.shape[0] and 0 <= cx < acc.shape[1]:
                acc[cy, cx] += 1.0
    acc = cv2.GaussianBlur(acc, (0, 0), 14)
    norm = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    out = cv2.addWeighted(heat, 0.6, last, 0.4, 0)
    save_img("t2_18_heatmap.png", out)
    y, x = np.unravel_index(int(acc.argmax()), acc.shape)
    log(f"Eng gavjum nuqta: (x={x}, y={y}); {len(confirmed(trk))} ta trek asosida")


def task19():
    """MOTA va ID Switch baholash metrikalari skripti"""
    rows, out = [], {}
    for name, app in (("SORT (faqat IoU)", False), ("Appearance-aware", True)):
        frames, gt, dets, trk = _synth_eval(app)
        m = mot_metrics(gt, track_hyp(trk, len(frames)))
        out[name] = m
        rows.append([name, m["GT"], m["FN"], m["FP"], m["IDSW"], m["MOTA"]])
    # ideal treker (GT ning o'zi) va ataylab buzilgan natija bilan skriptni tekshirish
    _, gt = synth_mot(with_frames=False)
    out["tekshiruv: ideal treker"] = mot_metrics(gt, gt)
    swapped = [dict(g) for g in gt]
    for g in swapped[80:]:
        if 1 in g and 2 in g:
            g[1], g[2] = g[2], g[1]                             # 80-kadrdan ID 1 va 2 almashadi
    out["tekshiruv: 80-kadrda 2 ta ID almashgan"] = mot_metrics(gt, swapped)
    for k in list(out)[2:]:
        m = out[k]
        rows.append([k, m["GT"], m["FN"], m["FP"], m["IDSW"], m["MOTA"]])
    header = ["treker", "GT", "FN", "FP", "IDSW", "MOTA"]
    table(header, rows)
    save_csv("t2_19_mota.csv", header, rows)
    save_json("t2_19_mota.json", {"formula": "MOTA = 1 - (FN + FP + IDSW) / GT", "IoU_chegarasi": 0.5, **out})


class SmartTraffic:
    """Yakuniy tizim: MOG2 detektor + Appearance SORT + chiziq hisoblagichi + issiqlik xaritasi + telemetriya."""

    def __init__(self, video):
        self.video = video
        self.frames, self.fps, self.source, self.live = live_or_file(video)   # TV_STREAM berilsa — jonli oqim
        self.detector, self.tracker = Detector(), Sort(use_app=True)
        self.line_x, self.cnt, self.prev, self.done, self.rows = None, {"IN": 0, "OUT": 0}, {}, set(), []
        self.heat, self.last = None, None

    def process(self, name):
        vw, t0 = None, time.time()
        for i, f in self.frames:
            boxes, _ = self.detector(f)
            tracks = self.tracker.update(boxes, f)
            if vw is None:
                vw = VW(name, self.fps, (f.shape[1], f.shape[0]))
                self.line_x = 240 if f.shape[1] >= 480 else f.shape[1] // 2
                self.heat = np.zeros(f.shape[:2], np.float32)
            self.last = f.copy()
            live = [t for t in tracks if t.state == "Confirmed" and t.tsu == 0]
            for t in live:
                x = t.kf.x[0]
                p = self.prev.get(t.id)
                if p is not None and t.id not in self.done and (p - self.line_x) * (x - self.line_x) < 0:
                    self.cnt["IN" if x > p else "OUT"] += 1
                    self.done.add(t.id)
                self.prev[t.id] = x
                b = t.box
                cx, cy = int((b[0] + b[2]) / 2), int(b[3])           # oyoq nuqtasi -> issiqlik xaritasi
                if 0 <= cy < self.heat.shape[0] and 0 <= cx < self.heat.shape[1]:
                    self.heat[cy, cx] += 1.0
                draw_box(f, b, t.id)
            cv2.line(f, (self.line_x, 0), (self.line_x, f.shape[0]), (0, 0, 255), 2)
            fps_now = (i + 1) / max(time.time() - t0, 1e-9)
            put(f, f"Obyektlar: {len(live)}   IN: {self.cnt['IN']}   OUT: {self.cnt['OUT']}   {fps_now:.0f} FPS"
                + ("  JONLI" if self.live else ""))
            self.rows.append([i, f"{i / self.fps:.2f}", len(boxes), len(live), self.cnt["IN"], self.cnt["OUT"],
                              f"{fps_now:.1f}"])
            vw.write(f)
        if vw is None:
            raise SystemExit("XATO: manbadan birorta ham kadr o'qilmadi.")
        vw.close()
        self.seconds = time.time() - t0
        return self

    def report(self):
        ts = confirmed(self.tracker)
        acc = cv2.GaussianBlur(self.heat, (0, 0), 14)
        norm = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        save_img("t2_20_heatmap.png", cv2.addWeighted(cv2.applyColorMap(norm, cv2.COLORMAP_JET), 0.6, self.last, 0.4, 0))
        save_csv("t2_20_frames.csv", ["kadr", "vaqt_s", "deteksiyalar", "faol_treklar", "IN", "OUT", "fps"], self.rows)
        save_json("t2_20_report.json", {
            "manba": self.source, "jonli_oqim": self.live, "kadrlar": len(self.rows), "fps_video": round(self.fps, 2),
            "qayta_ishlash_fps": round(len(self.rows) / max(self.seconds, 1e-9), 1),
            "noyob_obyektlar": len(ts), "chiziq_x": self.line_x, **self.cnt,
            "bir_vaqtdagi_maks_obyekt": max((r[3] for r in self.rows), default=0),
            "treklar": [{"id": t.id, "birinchi_kadr": min(t.hist), "oxirgi_kadr": max(t.hist),
                         "sekund": round(len(t.hist) / self.fps, 2)} for t in ts]})


def task20():
    """Yakuniy Mini-Loyiha: Real-Time Ommaviy Kamera Smart Traffic & Crowd Counter"""
    s = SmartTraffic(get_media(MOT)).process("t2_20_smart_traffic.mp4")
    s.report()
    log(f"Noyob obyektlar: {len(confirmed(s.tracker))}, IN = {s.cnt['IN']}, OUT = {s.cnt['OUT']}")
    if not s.live:
        log("Jonli kamerada sinash: TV_STREAM muhit o'zgaruvchisiga RTSP/HLS/MJPEG/YouTube Live manzilini "
            "bering yoki paneldagi 'Jonli oqimdan yozib olish' dan foydalaning.")


TASKS = {i: globals()[f"task{i:02d}"] for i in range(1, 21)}

if __name__ == "__main__":
    run_tasks(TASKS, 2, "OPTIKA · 2-bo'lim: Obyektlarni aniqlash, kuzatish va tezlik o'lchash (2.1 - 2.20)")
