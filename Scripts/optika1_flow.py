# -*- coding: utf-8 -*-
"""
OPTIKA · 1-bo'lim (Topshiriq 1.1 - 1.20): Harakatni tahlil qilish va optik oqim.

    python Scripts/optika1_flow.py --download     # Uploads/ media fayllarini tayyorlash
    python Scripts/optika1_flow.py --list
    python Scripts/optika1_flow.py --task 3 8     # 1.3 va 1.8
    python Scripts/optika1_flow.py --all

Kerakli kutubxonalar: numpy, opencv-python, matplotlib, scipy.  Natijalar: Output_Optika/
Video topshiriqlari standart holda birinchi 300 kadrni oladi (TV_MAX_FRAMES bilan o'zgartiriladi).
"""
import time

import cv2
import numpy as np

from optika_common import (OUT, VW, flow_to_bgr, get_media, id_color, live_or_file, load_gray_pair, log,
                           max_frames, plt_, put, read_frames, run_tasks, save_csv, save_img,
                           save_json, savefig, table, video_fps)

STREET, MOT = "street_motion.mp4", "multi_object_tracking.mp4"
LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def grads(g1, g2):
    """Ix, Iy (Sobel, normallashtirilgan) va It = I2 - I1. Kirish: float32, silliqlangan."""
    ix = cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    iy = cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return ix, iy, g2 - g1


def smooth_f32(g, k=5):
    return cv2.GaussianBlur(g.astype(np.float32), (k, k), 0)


def farneback(a, b):
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def corners(gray, n=200, mask=None, dist=10):
    p = cv2.goodFeaturesToTrack(gray, maxCorners=n, qualityLevel=0.01, minDistance=dist, mask=mask)
    return p if p is not None else np.empty((0, 1, 2), np.float32)


def frame_motion(prev, cur):
    """Ikki kadr orasidagi global Affin harakat: (dx, dy, dtheta), inlier ulushi, M, p0, p1, inl."""
    p0 = corners(prev, 200, dist=20)
    if len(p0) < 8:
        return np.zeros(3, np.float32), 0.0, None, p0, p0, None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **LK)
    ok = st.ravel() == 1
    a, b = p0[ok], p1[ok]
    if len(a) < 8:
        return np.zeros(3, np.float32), 0.0, None, a, b, None
    m, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if m is None:
        return np.zeros(3, np.float32), 0.0, None, a, b, None
    d = np.array([m[0, 2], m[1, 2], np.arctan2(m[1, 0], m[0, 0])], np.float32)
    return d, float(inl.mean()), m, a, b, inl.ravel().astype(bool)


def motion_series(video):
    """Butun video uchun kadrlararo (dx, dy, dtheta) va inlier ulushlari."""
    deltas, inl, prev, n = [], [], None, 0
    for _, g in read_frames(video, gray=True):
        if prev is not None:
            d, r, *_ = frame_motion(prev, g)
            deltas.append(d)
            inl.append(r)
        prev = g
        n += 1
    if n < 3:
        raise SystemExit(f"XATO: video juda qisqa ({n} kadr o'qildi). Bu topshiriq uchun kamida 3 kadr kerak — "
                         "'Kadrlar chegarasi' ni 0 qiling yoki uzunroq video tanlang.")
    return np.array(deltas, np.float32).reshape(-1, 3), np.array(inl), n


def warp_stab(frame, corr, zoom=1.08):
    """corr = (dx, dy, da) tuzatishini qo'llab, qora hoshiyani yashirish uchun kattalashtiradi."""
    h, w = frame.shape[:2]
    dx, dy, da = corr
    m = np.array([[np.cos(da), -np.sin(da), dx], [np.sin(da), np.cos(da), dy]], np.float32)
    out = cv2.warpAffine(frame, m, (w, h))
    return cv2.warpAffine(out, cv2.getRotationMatrix2D((w / 2, h / 2), 0, zoom), (w, h))


def itf(frames_iter, crop=0.1):
    """Inter-frame Transformation Fidelity: ketma-ket kadrlar orasidagi o'rtacha PSNR (dB)."""
    prev, vals = None, []
    for f in frames_iter:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) if f.ndim == 3 else f.astype(np.float32)
        h, w = g.shape
        g = g[int(h * crop):int(h * (1 - crop)), int(w * crop):int(w * (1 - crop))]
        if prev is not None:
            mse = float(np.mean((g - prev) ** 2))
            vals.append(10 * np.log10(255 ** 2 / max(mse, 1e-9)))
        prev = g
    return float(np.mean(vals)) if vals else 0.0


# ---------------------------------------------------------------------------
def task01():
    """Yorqinlik doimiyligi tenglamasini (Brightness Constancy) tekshirish"""
    c1, _, g1, _ = load_gray_pair()
    u, v = 1.0, 0.5                                            # ma'lum siljish vektori
    g2 = cv2.warpAffine(g1, np.float32([[1, 0, u], [0, 1, v]]), g1.shape[::-1],
                        borderMode=cv2.BORDER_REFLECT)
    f1, f2 = smooth_f32(g1), smooth_f32(g2)
    ix, iy, it = grads(f1, f2)
    r = ix * u + iy * v + it                                   # nolga yaqin bo'lishi kerak
    b = 8
    mae = float(np.abs(r[b:-b, b:-b]).mean())
    mae0 = float(np.abs(it[b:-b, b:-b]).mean())                # (u, v) = (0, 0) deb olinsa
    plt = plt_()
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for a, m, t in zip(ax, (ix, iy, it, r), ("Ix", "Iy", "It = I2 - I1", "r = Ix*u + Iy*v + It")):
        im = a.imshow(m, cmap="RdBu", vmin=-25, vmax=25)
        a.set_title(t); a.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.015)
    p = OUT / "t1_01_gradients.png"
    plt.savefig(p, dpi=110, bbox_inches="tight"); plt.close("all")
    log(f"Saqlandi: {p}")
    save_json("t1_01_result.json", {"u": u, "v": v, "MAE_qoldiq": round(mae, 4),
                                    "MAE_siljishsiz_(u=v=0)": round(mae0, 4),
                                    "kamayish_marta": round(mae0 / max(mae, 1e-9), 1)})
    log(f"(u, v) = ({u}, {v}): qoldiq MAE = {mae:.3f}; siljish hisobga olinmasa {mae0:.3f} "
        f"-> tenglama {mae0 / max(mae, 1e-9):.1f} marta yaxshiroq bajariladi.")


def task02():
    """Aperture muammosini struktura tenzori xos qiymatlari orqali tahlil qilish"""
    c1, _, g1, _ = load_gray_pair()
    f = smooth_f32(g1)
    ix, iy, _ = grads(f, f)
    k = 15
    sxx = cv2.boxFilter(ix * ix, -1, (k, k), normalize=False)
    syy = cv2.boxFilter(iy * iy, -1, (k, k), normalize=False)
    sxy = cv2.boxFilter(ix * iy, -1, (k, k), normalize=False)
    tr, det = sxx + syy, sxx * syy - sxy * sxy
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc                      # l1 >= l2
    m = k
    def pick(score):
        s = score.copy(); s[:m] = s[-m:] = -np.inf; s[:, :m] = s[:, -m:] = -np.inf
        return np.unravel_index(np.argmax(s), s.shape)
    spots = {"burchak": pick(l2), "qirra": pick(l1 - 12 * l2), "tekis": pick(-l1)}
    rows, vis = [], c1.copy()
    cols = {"burchak": (0, 200, 0), "qirra": (0, 165, 255), "tekis": (255, 80, 0)}
    for name, (y, x) in spots.items():
        win = np.s_[y - k // 2:y + k // 2 + 1, x - k // 2:x + k // 2 + 1]
        M = np.array([[np.sum(ix[win] ** 2), np.sum(ix[win] * iy[win])],
                      [np.sum(ix[win] * iy[win]), np.sum(iy[win] ** 2)]])
        e2, e1 = np.linalg.eigvalsh(M)                         # o'sish tartibida
        kind = ("burchak: (u, v) yagona topiladi" if e2 > 0.1 * e1 and e2 > 100 else
                "qirra: faqat normal tezlik (aperture)" if e1 > 100 else
                "tekis: oqim aniqlanmaydi")
        rows.append([name, x, y, f"{e1:.1f}", f"{e2:.1f}", f"{e1 / max(e2, 1e-6):.1f}", kind])
        cv2.rectangle(vis, (x - 8, y - 8), (x + 8, y + 8), cols[name], 2)
        put(vis, name, (x + 12, y + 5), cols[name], 0.55)
    header = ["oyna", "x", "y", "lambda_1", "lambda_2", "nisbat", "tasnif"]
    table(header, rows)
    save_csv("t1_02_eigenvalues.csv", header, rows)
    save_img("t1_02_windows.png", vis)


def lk_numpy(g1, g2, pts, win=15):
    """Bir darajali (piramidasiz) Lucas-Kanade: har nuqtada A v = b ni lstsq bilan yechadi."""
    f1, f2 = smooth_f32(g1, 3), smooth_f32(g2, 3)
    ix, iy, it = grads(f1, f2)
    h, w = g1.shape
    r = win // 2
    out = np.zeros((len(pts), 2), np.float32)
    for i, (x, y) in enumerate(np.round(pts).astype(int)):
        if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
            out[i] = np.nan
            continue
        s = np.s_[y - r:y + r + 1, x - r:x + r + 1]
        A = np.stack([ix[s].ravel(), iy[s].ravel()], 1)
        b = -it[s].ravel()
        out[i] = np.linalg.lstsq(A, b, rcond=None)[0]
    return out


def task03():
    """Noldan NumPy da 1-darajali Lucas-Kanade solverini yozish"""
    c1, _, g1, g2 = load_gray_pair()
    p0 = corners(g1, 150)
    pts = p0.reshape(-1, 2)

    def solve(a, b):
        mine = lk_numpy(a, b, pts)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(15, 15), maxLevel=0)
        ref = (p1 - p0).reshape(-1, 2)
        ok = (st.ravel() == 1) & ~np.isnan(mine[:, 0]) & (np.linalg.norm(ref, axis=1) < 3.0)
        return mine, ref, ok
    mine, ref, ok = solve(g1, g2)
    if ok.sum() < 10:      # 1-darajali LK faqat kichik siljishda ishlaydi -> sun'iy kichik siljish
        log("Kadrlar orasidagi siljish 1-darajali LK uchun katta; frame1 ni (1.2, 0.7) px surib sinaymiz.")
        g2 = cv2.warpAffine(g1, np.float32([[1, 0, 1.2], [0, 1, 0.7]]), g1.shape[::-1],
                            borderMode=cv2.BORDER_REFLECT)
        mine, ref, ok = solve(g1, g2)
    rmse = float(np.sqrt(np.mean(np.sum((mine[ok] - ref[ok]) ** 2, 1)))) if ok.any() else float("nan")
    vis = c1.copy()
    for (x, y), (u, v), (ru, rv) in zip(pts[ok], mine[ok], ref[ok]):
        a = (int(x), int(y))
        cv2.arrowedLine(vis, a, (int(x + ru * 6), int(y + rv * 6)), (0, 200, 0), 1, tipLength=0.3)
        cv2.arrowedLine(vis, a, (int(x + u * 6), int(y + v * 6)), (0, 0, 255), 1, tipLength=0.3)
    put(vis, "yashil: OpenCV PyrLK(maxLevel=0)   qizil: NumPy LK   (x6 kattalashtirilgan)")
    save_img("t1_03_lk_vectors.png", vis)
    save_json("t1_03_result.json", {"nuqtalar": int(ok.sum()), "RMSE_px": round(rmse, 4),
                                    "ortacha_siljish_px": round(float(np.linalg.norm(ref[ok], axis=1).mean()), 3),
                                    "vectors_first10": np.round(mine[ok][:10], 3)})
    log(f"{int(ok.sum())} ta nuqta (siljishi < 3 px). NumPy LK va OpenCV orasidagi RMSE = {rmse:.3f} px")
    log("Eslatma: NumPy versiya bitta qadam bajaradi, OpenCV esa iterativ — kichik farq shundan.")


def task04():
    """Piramidal Lucas-Kanade (maxLevel va winSize) parametrlar tahlili"""
    _, _, g1, _ = load_gray_pair()
    dx, dy = 28.0, -18.0
    g2 = cv2.warpAffine(g1, np.float32([[1, 0, dx], [0, 1, dy]]), g1.shape[::-1],
                        borderMode=cv2.BORDER_REFLECT)
    m = np.zeros_like(g1); m[60:-60, 60:-60] = 255             # chetdan uzoq nuqtalar
    p0 = corners(g1, 200, mask=m)
    rows, grid = [], np.zeros((3, 5))
    for wi, ws in enumerate((7, 15, 31)):
        for lv in range(5):
            t0 = time.perf_counter()
            for _ in range(5):
                p1, st, _ = cv2.calcOpticalFlowPyrLK(g1, g2, p0, None, winSize=(ws, ws), maxLevel=lv)
            ms = (time.perf_counter() - t0) / 5 * 1000
            ok = st.ravel() == 1
            err = (p1 - p0).reshape(-1, 2)[ok] - (dx, dy)
            rmse = float(np.sqrt(np.mean(np.sum(err ** 2, 1)))) if ok.any() else float("nan")
            grid[wi, lv] = rmse
            rows.append([lv, ws, f"{rmse:.3f}", f"{ok.mean() * 100:.0f}", f"{ms:.2f}"])
    header = ["maxLevel", "winSize", "RMSE_px", "topilgan_%", "vaqt_ms"]
    table(header, rows)
    save_csv("t1_04_pyramid_params.csv", header, rows)
    plt = plt_()
    plt.figure(figsize=(7, 3.4))
    plt.imshow(np.log10(grid + 1e-3), cmap="viridis_r")
    for (i, j), v in np.ndenumerate(grid):
        plt.text(j, i, f"{v:.2f}", ha="center", va="center", color="w", fontsize=9)
    plt.xticks(range(5), range(5)); plt.yticks(range(3), (7, 15, 31))
    plt.xlabel("maxLevel"); plt.ylabel("winSize"); plt.title(f"RMSE (px), haqiqiy siljish ({dx:.0f}, {dy:.0f})")
    savefig(plt, "t1_04_rmse_heatmap.png")
    log("Xulosa: katta siljishda piramida darajasi yetarli bo'lmasa (0-1) LK butunlay adashadi.")


def task05():
    """Avtomatik qayta aniqlash (Re-detection) bilan uzoq muddatli LK treker"""
    video = get_media(STREET)
    vw, prev, ids, nxt, redet, trails = None, None, [], 0, 0, {}
    p0 = np.empty((0, 1, 2), np.float32)
    for i, f in read_frames(video):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if vw is None:
            vw = VW("t1_05_lk_redetect.mp4", video_fps(video), g.shape[::-1])
        if prev is not None and len(p0):
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, **LK)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, **LK)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & \
                 (np.linalg.norm((p0 - back).reshape(-1, 2), axis=1) < 1.5)
            h, w = g.shape
            q = p1.reshape(-1, 2)
            ok &= (q[:, 0] > 2) & (q[:, 1] > 2) & (q[:, 0] < w - 2) & (q[:, 1] < h - 2)
            p0, ids = p1[ok], [k for k, o in zip(ids, ok) if o]
        if len(p0) < 40:                                       # nuqtalar kamaydi -> qayta aniqlash
            mask = np.full(g.shape, 255, np.uint8)
            for x, y in p0.reshape(-1, 2):
                cv2.circle(mask, (int(x), int(y)), 18, 0, -1)  # band joylarga yangi nuqta qo'ymaslik
            new = corners(g, 120, mask=mask, dist=18)
            if len(new):
                p0 = new if not len(p0) else np.vstack([p0, new])
                ids += list(range(nxt, nxt + len(new)))
                nxt += len(new)
                if i > 0:
                    redet += 1
        for k, (x, y) in zip(ids, p0.reshape(-1, 2)):
            t = trails.setdefault(k, [])
            t.append((int(x), int(y)))
            del t[:-15]
            if len(t) > 1:
                cv2.polylines(f, [np.array(t, np.int32)], False, id_color(k), 1, cv2.LINE_AA)
            cv2.circle(f, (int(x), int(y)), 3, id_color(k), -1)
        put(f, f"Nuqtalar: {len(ids)}   Qayta aniqlash: {redet}   Kadr: {i}")
        vw.write(f)
        prev = g
    vw.close()
    save_json("t1_05_result.json", {"kadrlar": i + 1, "qayta_aniqlashlar": redet, "jami_nuqta_ID": nxt})


def task06():
    """Forward-Backward Error orqali noto'g'ri oqim vektorlarini filtrlash"""
    c1, _, g1, g2 = load_gray_pair()
    p0 = corners(g1, 200, dist=7)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(g1, g2, p0, None, **LK)        # oldinga
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(g2, g1, p1, None, **LK)        # orqaga
    fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
    good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb <= 1.0)
    vis = c1.copy()
    for a, b, ok in zip(p0.reshape(-1, 2), p1.reshape(-1, 2), good):
        col = (0, 200, 0) if ok else (0, 0, 255)
        cv2.arrowedLine(vis, tuple(map(int, a)), tuple(map(int, a + (b - a) * 4)), col, 1, tipLength=0.3)
        cv2.circle(vis, tuple(map(int, a)), 2, col, -1)
    put(vis, f"yashil: ishonchli ({int(good.sum())})   qizil: FB xato > 1.0 px ({int((~good).sum())})")
    save_img("t1_06_fb_filter.png", vis)
    save_json("t1_06_result.json", {"boshlangich_nuqtalar": len(p0), "ishonchli": int(good.sum()),
                                    "olib_tashlangan": int((~good).sum()),
                                    "FB_xato_mediana_px": round(float(np.median(fb)), 4)})


def horn_schunck(g1, g2, alpha=1.0, iters=100):
    f1, f2 = smooth_f32(g1, 5), smooth_f32(g2, 5)
    ix, iy, it = grads(f1, f2)
    k = np.array([[1, 2, 1], [2, 0, 2], [1, 2, 1]], np.float32) / 12.0   # qo'shnilar o'rtachasi
    avg = lambda a: cv2.filter2D(a, -1, k, borderType=cv2.BORDER_REPLICATE)   # scipy talab qilmaydi
    u = np.zeros_like(f1); v = np.zeros_like(f1)
    den = alpha ** 2 + ix ** 2 + iy ** 2
    energy = []
    for _ in range(iters):
        ub, vb = avg(u), avg(v)
        p = (ix * ub + iy * vb + it) / den
        u, v = ub - ix * p, vb - iy * p
        ux, uy = np.gradient(u)[1], np.gradient(u)[0]
        vx, vy = np.gradient(v)[1], np.gradient(v)[0]
        energy.append(float(np.mean((ix * u + iy * v + it) ** 2
                                    + alpha ** 2 * (ux ** 2 + uy ** 2 + vx ** 2 + vy ** 2))))
    return np.dstack([u, v]), energy


def task07():
    """Horn-Schunck global variatsion optik oqim algoritmi"""
    c1, _, g1, g2 = load_gray_pair(width=480)
    flow, energy = horn_schunck(g1, g2, alpha=1.0, iters=100)
    plt = plt_()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].imshow(cv2.cvtColor(flow_to_bgr(flow), cv2.COLOR_BGR2RGB)); ax[0].axis("off")
    ax[0].set_title("Horn-Schunck (u, v) maydoni — HSV")
    ax[1].plot(energy, color="tab:purple"); ax[1].set_xlabel("iteratsiya"); ax[1].set_ylabel("energiya E")
    ax[1].set_title("Energiya kamayishi"); ax[1].grid(alpha=0.3)
    savefig(plt, "t1_07_horn_schunck.png")
    mag = np.linalg.norm(flow, axis=2)
    save_json("t1_07_result.json", {"alpha": 1.0, "iteratsiyalar": 100,
                                    "energiya_boshida": round(energy[0], 4),
                                    "energiya_oxirida": round(energy[-1], 4),
                                    "ortacha_tezlik_px": round(float(mag.mean()), 4),
                                    "maks_tezlik_px": round(float(mag.max()), 3)})
    log(f"Energiya: {energy[0]:.3f} -> {energy[-1]:.3f} (100 iteratsiya)")


def task08():
    """Farneback zich optik oqim va HSV rang fazosida vizualizatsiya"""
    video = get_media(STREET)
    vw, prev, mags = None, None, []
    for i, g in read_frames(video, gray=True, width=480):
        if vw is None:
            vw = VW("t1_08_farneback_hsv.mp4", video_fps(video), g.shape[::-1])
        if prev is not None:
            fl = farneback(prev, g)
            mags.append(float(np.linalg.norm(fl, axis=2).mean()))
            vis = flow_to_bgr(fl, max_mag=12)
            put(vis, "Hue = yo'nalish, Value = tezlik")
            vw.write(vis)
        prev = g
    vw.close()
    save_json("t1_08_result.json", {"kadrlar": len(mags), "ortacha_oqim_px": round(float(np.mean(mags)), 3)})


def task09():
    """Harakat intensivligi (Motion Energy) va binar segmentatsiya"""
    video = get_media(MOT)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    vw, prev, energy, areas = None, None, [], []
    for i, f in read_frames(video, width=480):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if vw is None:
            vw = VW("t1_09_motion_mask.mp4", video_fps(video), (g.shape[1] * 2, g.shape[0]))
        if prev is not None:
            mag = np.linalg.norm(farneback(prev, g), axis=2)
            energy.append(float(0.5 * np.mean(mag ** 2)))      # o'rtacha "kinetik energiya"
            mask = (mag > 1.5).astype(np.uint8) * 255
            mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
            areas.append(float((mask > 0).mean() * 100))
            vw.write(np.hstack([f, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
        prev = g
    vw.close()
    fps = video_fps(video)
    plt = plt_()
    t = np.arange(len(energy)) / fps
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax[0].plot(t, energy, color="tab:purple"); ax[0].set_ylabel("0.5 * <|v|^2>"); ax[0].grid(alpha=0.3)
    ax[0].set_title("Kadrlar bo'yicha o'rtacha kinetik energiya")
    ax[1].fill_between(t, areas, color="tab:orange", alpha=0.6); ax[1].set_ylabel("harakat maydoni, %")
    ax[1].set_xlabel("vaqt, s"); ax[1].grid(alpha=0.3)
    savefig(plt, "t1_09_motion_energy.png")


def task10():
    """Optik oqim divergentsiyasi orqali Time-to-Collision (TTC) baholash"""
    _, _, g1, _ = load_gray_pair(width=480)
    s = 1.05
    h, w = g1.shape
    g2 = cv2.warpAffine(g1, cv2.getRotationMatrix2D((w / 2, h / 2), 0, s), (w, h),
                        borderMode=cv2.BORDER_REFLECT)         # obyekt yaqinlashdi (kattalashdi)
    fl = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 4, 25, 5, 7, 1.5, 0)
    du_dx = cv2.Sobel(fl[..., 0], cv2.CV_32F, 1, 0, ksize=5, scale=1 / 128)  # normallashgan hosila
    dv_dy = cv2.Sobel(fl[..., 1], cv2.CV_32F, 0, 1, ksize=5, scale=1 / 128)
    div = du_dx + dv_dy
    # Farneback tekis (teksturasiz) joylarda oqimni past baholaydi. Shuning uchun divergentsiya
    # eng teksturali piksellardagi oqimga chiziqli model (u = a + b*x, v = c + e*y) moslab olinadi:
    # div(v) = b + e. Zich hosila xaritasi (du/dx + dv/dy) esa rasm uchun saqlanadi.
    eig = cv2.cornerMinEigenVal(g1, 9)
    tex = eig > np.percentile(eig, 92)
    tex[:h // 8] = tex[-h // 8:] = False
    tex[:, :w // 8] = tex[:, -w // 8:] = False
    yy, xx = np.nonzero(tex)
    bx = np.polyfit(xx, fl[yy, xx, 0], 1)[0]
    ey = np.polyfit(yy, fl[yy, xx, 1], 1)[0]
    d = float(bx + ey)
    ttc = 2.0 / d if d > 1e-6 else float("inf")
    plt = plt_()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].imshow(cv2.cvtColor(flow_to_bgr(fl), cv2.COLOR_BGR2RGB)); ax[0].set_title("Kengayuvchi oqim maydoni"); ax[0].axis("off")
    im = ax[1].imshow(div, cmap="magma", vmin=0, vmax=0.2); ax[1].axis("off")
    ax[1].set_title(f"div(v) mediana = {d:.4f}  ->  TTC = {ttc:.1f} kadr")
    fig.colorbar(im, ax=ax[1], fraction=0.04)
    savefig(plt, "t1_10_ttc.png")
    save_json("t1_10_result.json", {"masshtab": s, "div_mediana": round(d, 5), "TTC_kadr": round(ttc, 2),
                                    "nazariy_div": round(2 * (s - 1), 4),
                                    "nazariy_TTC_kadr": round(1 / (s - 1), 2)})
    log(f"div(v) = {d:.4f} (nazariy {2 * (s - 1):.3f}); TTC = {ttc:.1f} kadr (nazariy {1 / (s - 1):.0f})")


def task11():
    """RANSAC Affin modeli bilan kamera global harakatini ajratish"""
    video = get_media(STREET)
    d, inl, n = motion_series(video)
    rows = [[i + 1, f"{a:.3f}", f"{b:.3f}", f"{np.degrees(c):.4f}", f"{r:.3f}"]
            for i, ((a, b, c), r) in enumerate(zip(d, inl))]
    save_csv("t1_11_camera_motion.csv", ["kadr", "dx_px", "dy_px", "dtheta_grad", "inlier_ulushi"], rows)
    plt = plt_()
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(d[:, 0], label="dx"); ax[0].plot(d[:, 1], label="dy"); ax[0].legend(); ax[0].set_ylabel("px / kadr")
    ax[0].set_title("Kamera global harakati (RANSAC Affin)")
    ax[1].plot(np.degrees(d[:, 2]), color="tab:green"); ax[1].set_ylabel("d_theta, gradus")
    ax[2].plot(inl, color="tab:red"); ax[2].set_ylabel("inlier ulushi"); ax[2].set_ylim(0, 1.05); ax[2].set_xlabel("kadr")
    for a in ax:
        a.grid(alpha=0.3)
    savefig(plt, "t1_11_camera_motion.png")
    log(f"{n} kadr. O'rtacha |dx|={np.abs(d[:, 0]).mean():.2f}, |dy|={np.abs(d[:, 1]).mean():.2f} px; "
        f"o'rtacha inlier ulushi {inl.mean():.2f}")


def _stabilize(video, name, corr_fn, side_by_side=True):
    """corr_fn(i) -> (dx, dy, da) tuzatish. Yonma-yon (asl | tekislangan) video yozadi."""
    vw = None
    for i, f in read_frames(video):
        out = warp_stab(f, corr_fn(i))
        if vw is None:
            vw = VW(name, video_fps(video), (f.shape[1] * (2 if side_by_side else 1), f.shape[0]))
        if side_by_side:
            a = f.copy(); put(a, "Asl"); put(out, "Tekislangan (1.08x zoom)")
            out = np.hstack([a, out])
        vw.write(out)
    return vw.close()


def task12():
    """Offline Video Stabilization (Moving Average + Crop & Zoom)"""
    video = get_media(STREET)
    d, _, n = motion_series(video)
    traj = np.cumsum(d, axis=0)                                # yig'ilgan trayektoriya
    k = 25
    pad = np.pad(traj, ((k // 2, k // 2), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(pad[:, c], np.ones(k) / k, "valid") for c in range(3)], 1)
    corr = np.vstack([np.zeros((1, 3)), smooth - traj])        # har kadr uchun tuzatish
    _stabilize(video, "t1_12_stabilized_offline.mp4", lambda i: corr[min(i, len(corr) - 1)])
    _stabilize(video, "t1_12_stabilized_only.mp4", lambda i: corr[min(i, len(corr) - 1)], False)
    plt = plt_()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for a, c, t in zip(ax, (0, 1), ("x", "y")):
        a.plot(traj[:, c], label="asl trayektoriya", alpha=0.7)
        a.plot(smooth[:, c], label="silliqlangan (25 kadr)", lw=2)
        a.set_title(f"Kamera trayektoriyasi — {t}"); a.set_xlabel("kadr"); a.set_ylabel("px"); a.legend(); a.grid(alpha=0.3)
    savefig(plt, "t1_12_trajectory.png")
    log(f"{n} kadr. Titrash (asl - silliq) RMS: x={np.std(traj[:, 0] - smooth[:, 0]):.2f}, "
        f"y={np.std(traj[:, 1] - smooth[:, 1]):.2f} px")


def _ema_run(d, alpha_fn):
    """Kadr kechikishisiz EMA: har kadrda faqat o'tgan ma'lumotdan foydalanadi."""
    traj, sm = np.zeros(3, np.float32), np.zeros(3, np.float32)
    T, S, A = [], [], []
    for delta in d:
        traj = traj + delta
        a = alpha_fn(float(np.linalg.norm(traj[:2] - sm[:2])))
        sm = a * traj + (1 - a) * sm
        T.append(traj.copy()); S.append(sm.copy()); A.append(a)
    return np.array(T), np.array(S), np.array(A)


def task13():
    """Real-time Video Stabilization (Zero-Latency EMA)"""
    video = get_media(STREET)
    d, _, n = motion_series(video)
    plt = plt_()
    plt.figure(figsize=(11, 4))
    rows, keep = [], None
    for a in (0.03, 0.08, 0.20):
        T, S, _ = _ema_run(d, lambda e, a=a: a)
        if keep is None:
            plt.plot(T[:, 0], color="gray", alpha=0.6, label="asl trayektoriya (x)")
        plt.plot(S[:, 0], lw=1.8, label=f"EMA alpha = {a}")
        resid = np.linalg.norm((T - S)[:, :2], axis=1)
        rows.append([a, f"{np.std(np.diff(S[:, 0])):.3f}", f"{resid.mean():.2f}", f"{resid.max():.2f}"])
        if a == 0.08:
            keep = np.vstack([np.zeros((1, 3)), S - T])
    plt.xlabel("kadr"); plt.ylabel("x, px"); plt.legend(); plt.grid(alpha=0.3)
    plt.title("Zero-latency EMA: kichik alpha silliqroq, lekin ortda qoladi")
    savefig(plt, "t1_13_ema_alphas.png")
    header = ["alpha", "silliqlik (std dx)", "ortacha_ortda_qolish_px", "maks_ortda_qolish_px"]
    table(header, rows)
    save_csv("t1_13_ema_alphas.csv", header, rows)
    _stabilize(video, "t1_13_stabilized_ema.mp4", lambda i: keep[min(i, len(keep) - 1)])
    log("Maks. ortda qolish 1.08x zoom zaxirasidan (kadr enining ~4%) oshsa, chetda qora hoshiya chiqadi.")


def _adaptive(e):
    return float(np.clip(0.06 + 0.008 * e, 0.06, 0.35))


def task14():
    """Tezlikka moslashuvchi Adaptiv EMA stabilizatori"""
    video = get_media(STREET)
    d, _, n = motion_series(video)
    T, S, A = _ema_run(d, _adaptive)
    Tf, Sf, _ = _ema_run(d, lambda e: 0.03)
    corr = np.vstack([np.zeros((1, 3)), S - T])
    _stabilize(video, "t1_14_stabilized_adaptive.mp4", lambda i: corr[min(i, len(corr) - 1)])
    plt = plt_()
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(T[:, 0], color="gray", alpha=0.6, label="asl (x)")
    ax[0].plot(Sf[:, 0], label="doimiy alpha = 0.03"); ax[0].plot(S[:, 0], lw=2, label="adaptiv alpha(t)")
    ax[0].legend(); ax[0].grid(alpha=0.3); ax[0].set_ylabel("x, px")
    ax[1].plot(A, color="tab:red"); ax[1].set_ylabel("alpha(t)"); ax[1].set_xlabel("kadr"); ax[1].grid(alpha=0.3)
    ax[1].set_ylim(0, 0.4)
    savefig(plt, "t1_14_adaptive_alpha.png")
    r_a = np.linalg.norm((T - S)[:, :2], axis=1).max()
    r_f = np.linalg.norm((T - Sf)[:, :2], axis=1).max()
    save_json("t1_14_result.json", {"maks_ortda_qolish_px": {"adaptiv": round(float(r_a), 2),
                                                             "doimiy_0.03": round(float(r_f), 2)},
                                    "alpha_ortacha": round(float(A.mean()), 4), "alpha_maks": round(float(A.max()), 4)})
    log(f"Maks. ortda qolish: adaptiv {r_a:.1f} px, doimiy alpha=0.03 da {r_f:.1f} px")


def task15():
    """Video stabilizatsiya sifatini ITF va PSNR metrikalari bilan baholash"""
    video = get_media(STREET)
    d, _, n = motion_series(video)
    traj = np.cumsum(d, axis=0)
    k = 25
    pad = np.pad(traj, ((k // 2, k // 2), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(pad[:, c], np.ones(k) / k, "valid") for c in range(3)], 1)
    c_off = np.vstack([np.zeros((1, 3)), smooth - traj])
    T, S, _ = _ema_run(d, _adaptive)
    c_ada = np.vstack([np.zeros((1, 3)), S - T])
    zero = np.zeros(3)
    variants = {"asl (faqat 1.08x zoom)": lambda i: zero,
                "offline (25 kadr o'rtacha)": lambda i: c_off[min(i, len(c_off) - 1)],
                "real-time adaptiv EMA": lambda i: c_ada[min(i, len(c_ada) - 1)]}
    rows, base = [], None
    for name, fn in variants.items():
        val = itf(warp_stab(f, fn(i)) for i, f in read_frames(video))   # bir xil zoom -> adolatli taqqos
        base = base if base is not None else val
        rows.append([name, f"{val:.2f}", f"{val - base:+.2f}"])
    header = ["video", "ITF (o'rtacha PSNR, dB)", "asldan_farq_dB"]
    table(header, rows)
    save_csv("t1_15_itf.csv", header, rows)
    log("ITF qancha yuqori bo'lsa, ketma-ket kadrlar shuncha o'xshash, ya'ni video barqarorroq.")


def task16():
    """Harakatlanuvchi kamera fonida mustaqil harakatlanuvchi obyektni topish"""
    video = get_media(STREET)
    vw, prev, found = None, None, 0
    for i, f in read_frames(video):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if vw is None:
            vw = VW("t1_16_independent_motion.mp4", video_fps(video), g.shape[::-1])
        if prev is not None:
            p0 = corners(prev, 600, dist=7)
            if len(p0) >= 8:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, **LK)
                ok = st.ravel() == 1
                a, b = p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
                m, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if m is not None:
                    pred = a @ m[:, :2].T + m[:, 2]            # fon modeli bashorati M * p0
                    out = np.linalg.norm(b - pred, axis=1) > 3.0
                    for q in b[~out]:
                        cv2.circle(f, tuple(map(int, q)), 1, (120, 120, 120), -1)
                    pts = b[out]
                    if len(pts) >= 4:                          # zich klasterni ajratish
                        dmat = np.linalg.norm(pts[:, None] - pts[None], axis=2)
                        dense = (dmat < 45).sum(1) >= 4
                        for q in pts:
                            cv2.circle(f, tuple(map(int, q)), 3, (0, 0, 255), -1)
                        if dense.sum() >= 4:
                            x, y, w, h = cv2.boundingRect(pts[dense].astype(np.float32))
                            cv2.rectangle(f, (x - 6, y - 6), (x + w + 6, y + h + 6), (0, 255, 255), 2)
                            put(f, "mustaqil harakat", (x - 6, max(y - 12, 14)), (0, 255, 255), 0.5)
                            found += 1
        put(f, "kulrang: fon (inlier)   qizil: RANSAC outlier")
        vw.write(f)
        prev = g
    vw.close()
    save_json("t1_16_result.json", {"kadrlar": i + 1, "obyekt_topilgan_kadrlar": found})


def task17():
    """Harakat yo'nalishlari gistogrammasi (Histogram of Optical Flow — HOF)"""
    video = get_media(STREET)
    hof, prev, n = np.zeros(8), None, 0
    for i, g in read_frames(video, gray=True, width=480, limit=min(max_frames(), 150)):
        if prev is not None:
            fl = farneback(prev, g)
            mag, ang = cv2.cartToPolar(fl[..., 0], fl[..., 1], angleInDegrees=True)
            m = mag > 0.5
            h, _ = np.histogram(ang[m], bins=8, range=(0, 360), weights=mag[m])
            hof += h
            n += 1
        prev = g
    hof = hof / max(hof.sum(), 1e-9)
    names = ["O'ng", "Past-o'ng", "Past", "Past-chap", "Chap", "Yuqori-chap", "Yuqori", "Yuqori-o'ng"]
    plt = plt_()
    ax = plt.subplot(111, projection="polar")
    ax.set_theta_direction(-1)                                 # tasvirda y pastga qaragan
    ax.bar(np.radians(np.arange(8) * 45 + 22.5), hof, width=np.radians(42), color="tab:purple", alpha=0.8)
    ax.set_title("HOF: 8 yo'nalish, tezlik moduli bilan vaznlangan")
    savefig(plt, "t1_17_hof.png")
    save_json("t1_17_hof.json", {"kadr_juftlari": n, "bins_grad": [f"{k * 45}-{(k + 1) * 45}" for k in range(8)],
                                 "hof": dict(zip(names, np.round(hof, 4))),
                                 "ustun_yonalish": names[int(hof.argmax())]})
    log(f"Ustun yo'nalish: {names[int(hof.argmax())]} ({hof.max() * 100:.1f}%)")


def _auto_roi(video):
    """Birinchi kadrlarda eng katta harakatlanuvchi hududni ROI sifatida tanlaydi."""
    fr = [g for _, g in read_frames(video, gray=True, limit=12)]
    h, w = fr[0].shape
    diff = cv2.absdiff(fr[0], fr[-1])
    m = cv2.dilate((cv2.GaussianBlur(diff, (5, 5), 0) > 25).astype(np.uint8), np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if 400 < cv2.contourArea(c) < 0.2 * h * w]
    if cnts:
        x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        return np.array([x, y, max(bw, 30), max(bh, 30)], np.float32)
    return np.array([w / 2 - 40, h / 2 - 40, 80, 80], np.float32)


def task18():
    """Lucas-Kanade nuqtalar to'ri (Grid) yordamida ROI sohani kuzatish"""
    video = get_media(MOT)
    roi = _auto_roi(video)
    start = roi.copy()
    vw, prev, path = None, None, []
    for i, f in read_frames(video):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if vw is None:
            vw = VW("t1_18_roi_grid.mp4", video_fps(video), g.shape[::-1])
        x, y, w, h = roi
        gx, gy = np.meshgrid(np.linspace(x + w * 0.15, x + w * 0.85, 5), np.linspace(y + h * 0.15, y + h * 0.85, 5))
        p0 = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32).reshape(-1, 1, 2)   # 5x5 to'r
        if prev is not None:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, **LK)
            ok = st.ravel() == 1
            if ok.sum() >= 5:
                shift = np.median((p1 - p0).reshape(-1, 2)[ok], axis=0)        # outlierga chidamli
                roi[:2] += shift
                roi[0] = np.clip(roi[0], 0, g.shape[1] - w); roi[1] = np.clip(roi[1], 0, g.shape[0] - h)
            for q in p1.reshape(-1, 2)[ok]:
                cv2.circle(f, tuple(map(int, q)), 2, (0, 255, 255), -1)
        x, y, w, h = roi.astype(int)
        path.append((x + w // 2, y + h // 2))
        cv2.polylines(f, [np.array(path, np.int32)], False, (255, 200, 0), 1, cv2.LINE_AA)
        cv2.rectangle(f, (x, y), (x + w, y + h), (0, 255, 0), 2)
        put(f, "ROI: 5x5 LK to'ri, median siljish")
        vw.write(f)
        prev = g
    vw.close()
    save_json("t1_18_result.json", {"boshlangich_roi_xywh": start, "yakuniy_roi_xywh": roi,
                                    "umumiy_siljish_px": roi[:2] - start[:2], "kadrlar": i + 1})


def _interp(i0, i1):
    """t = 0.5 oraliq kadr: I0 ni yarim oqim bo'yicha oldinga, I1 ni orqaga surib birlashtirish."""
    g0, g1 = cv2.cvtColor(i0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(i1, cv2.COLOR_BGR2GRAY)
    f01 = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 4, 21, 5, 7, 1.5, 0)
    f10 = cv2.calcOpticalFlowFarneback(g1, g0, None, 0.5, 4, 21, 5, 7, 1.5, 0)
    h, w = g0.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    a = cv2.remap(i0, xx + 0.5 * f10[..., 0], yy + 0.5 * f10[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    b = cv2.remap(i1, xx + 0.5 * f01[..., 0], yy + 0.5 * f01[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.addWeighted(a, 0.5, b, 0.5, 0)


def _psnr(a, b, m=20):
    mse = np.mean((a[m:-m, m:-m].astype(np.float32) - b[m:-m, m:-m].astype(np.float32)) ** 2)
    return float(10 * np.log10(255 ** 2 / max(mse, 1e-9)))


def task19():
    """Optik oqim asosida oraliq kadr interpolyatsiyasi (2x Slow-Motion)"""
    c1, c2, _, _ = load_gray_pair(width=480)
    mid, blend = _interp(c1, c2), cv2.addWeighted(c1, 0.5, c2, 0.5, 0)
    a, b = mid.copy(), blend.copy()
    put(a, "Optik oqim bilan (t = 0.5)"); put(b, "Chiziqli aralashtirish (ikkilangan kontur)")
    save_img("t1_19_interpolation.png", np.hstack([a, b]))
    save_img("t1_19_mid_frame.png", mid)
    # Miqdoriy tekshiruv: haqiqiy oraliq kadri ma'lum bo'lgan sun'iy uchlik
    h, w = c1.shape[:2]
    sh = lambda dx, dy: cv2.warpAffine(c1, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REFLECT)
    i1, gt = sh(8, 4), sh(4, 2)
    res = {"sinov": "I1 = I0 ni (8, 4) px surish, haqiqiy oraliq kadr = (4, 2) px",
           "PSNR_optik_oqim_dB": round(_psnr(_interp(c1, i1), gt), 2),
           "PSNR_chiziqli_dB": round(_psnr(cv2.addWeighted(c1, 0.5, i1, 0.5, 0), gt), 2)}
    save_json("t1_19_result.json", res)
    log(f"PSNR: optik oqim {res['PSNR_optik_oqim_dB']} dB, chiziqli aralashtirish {res['PSNR_chiziqli_dB']} dB")


def task20():
    """Yakuniy Mini-Loyiha: Real-Time Ommaviy Kamera (RTSP/HLS/YouTube Live) Motion Analytics"""
    video = get_media(STREET)
    frames, fps, source, live = live_or_file(video, width=480)   # TV_STREAM berilsa — jonli oqim
    vw, prev, traj, sm = None, None, np.zeros(3, np.float32), np.zeros(3, np.float32)
    stats = {"flow": [], "inl": [], "alpha": [], "pts": []}
    t0, n = time.time(), 0
    for i, f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        if vw is None:
            vw = VW("t1_20_motion_analytics.mp4", fps, (w * 2, h * 2))
        sparse, dense, stab = f.copy(), np.zeros_like(f), f.copy()
        if prev is not None and prev.shape == g.shape:
            d, r, m, a, b, inl = frame_motion(prev, g)                     # 1) siyrak LK + RANSAC
            for p, q in zip(a.reshape(-1, 2), b.reshape(-1, 2)):
                cv2.arrowedLine(sparse, tuple(map(int, p)), tuple(map(int, p + (q - p) * 3)), (0, 255, 0), 1, tipLength=0.3)
            fl = farneback(prev, g)                                        # 2) zich oqim
            dense = flow_to_bgr(fl, max_mag=12)
            traj = traj + d                                                # 3) adaptiv EMA stabilizatsiya
            al = _adaptive(float(np.linalg.norm(traj[:2] - sm[:2])))
            sm = al * traj + (1 - al) * sm
            stab = warp_stab(f, sm - traj)
            stats["flow"].append(float(np.linalg.norm(fl, axis=2).mean())); stats["inl"].append(r)
            stats["alpha"].append(al); stats["pts"].append(len(a))
        n += 1
        live_fps = n / max(time.time() - t0, 1e-9)
        put(f, f"1. Asl  |  {live_fps:.1f} FPS" + ("  JONLI" if live else ""))
        for im, t in ((sparse, "2. Sparse LK"), (dense, "3. Dense HSV"), (stab, "4. Stabilized")):
            put(im, t)
        vw.write(np.vstack([np.hstack([f, sparse]), np.hstack([dense, stab])]))
        prev = g
    if vw is None:
        raise SystemExit("XATO: manbadan birorta ham kadr o'qilmadi.")
    vw.close()
    mean = lambda v: round(float(np.mean(v)), 3) if v else 0.0
    save_json("t1_20_report.json", {
        "manba": source, "jonli_oqim": live, "kadrlar": n, "fps_video": round(fps, 2),
        "qayta_ishlash_fps": round(n / max(time.time() - t0, 1e-9), 2),
        "ortacha_zich_oqim_px": mean(stats["flow"]), "ortacha_LK_nuqtalar": mean(stats["pts"]),
        "ortacha_inlier_ulushi": mean(stats["inl"]), "alpha_ortacha": mean(stats["alpha"]),
        "kamera_umumiy_siljishi_px": {"x": round(float(traj[0]), 1), "y": round(float(traj[1]), 1),
                                      "burilish_grad": round(float(np.degrees(traj[2])), 2)}})
    if not live:
        log("Jonli kamerada sinash: TV_STREAM muhit o'zgaruvchisiga RTSP/HLS/MJPEG/YouTube Live manzilini "
            "bering yoki paneldagi 'Jonli oqimdan yozib olish' dan foydalaning.")


TASKS = {i: globals()[f"task{i:02d}"] for i in range(1, 21)}

if __name__ == "__main__":
    run_tasks(TASKS, 1, "OPTIKA · 1-bo'lim: Harakatni tahlil qilish va optik oqim (1.1 - 1.20)")
