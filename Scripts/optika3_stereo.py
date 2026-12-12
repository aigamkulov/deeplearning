# -*- coding: utf-8 -*-
"""
OPTIKA · 3-bo'lim (Topshiriq 3.1 - 3.20): Stereo ko'rish va 3D chuqurlikni baholash.

    python Scripts/optika3_stereo.py --list
    python Scripts/optika3_stereo.py --task 8 16      # 3.8 va 3.16
    python Scripts/optika3_stereo.py --all

Qo'llanmadagi stereo parametrlar: f = 500 px, B = 0.12 m.
Haqiqiy disparlik (ground truth) kerak bo'lgan topshiriqlar (3.8, 3.9, 3.10, 3.13, 3.17, 3.18)
ma'lum chuqurlikli (1.5 m, 2.5 m, 5.0 m) sintetik stereo sahnada bajariladi.
"""
import time

import cv2
import numpy as np

from optika_common import (BASELINE, F_PX, OUT, calib_images, get_media, is_synthetic, log, plt_,
                           put, run_tasks, save_csv, save_img, save_json, savefig, synth_stereo,
                           table)


def load_pair(a="stereo_left.png", b="stereo_right.png", width=640):
    out = []
    for n in (a, b):
        img = cv2.imread(str(get_media(n)))
        if img is None:
            raise SystemExit(f"XATO: {n} o'qilmadi")
        if width and img.shape[1] > width:
            s = width / img.shape[1]
            img = cv2.resize(img, (width, int(img.shape[0] * s)))
        out.append(img)
    return out


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def sgbm(l, r, nd=64, bs=5, p1=None, p2=None, uniq=10, speckle=(100, 2), min_disp=0):
    """StereoSGBM -> float32 disparlik (px); yaroqsiz piksellar <= 0."""
    p1 = 8 * 3 * bs * bs if p1 is None else p1
    p2 = 32 * 3 * bs * bs if p2 is None else p2
    m = cv2.StereoSGBM_create(minDisparity=min_disp, numDisparities=nd, blockSize=bs, P1=p1, P2=p2,
                              disp12MaxDiff=1, uniquenessRatio=uniq, speckleWindowSize=speckle[0],
                              speckleRange=speckle[1], mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return m.compute(l, r).astype(np.float32) / 16.0


def depth_from_disp(disp, f=F_PX, B=BASELINE):
    """Xavfsiz Z = f*B/d: d <= 1 px bo'lsa NaN (nolga bo'lish va cheksiz chuqurlikdan saqlaydi)."""
    return np.divide(f * B, disp, out=np.full_like(disp, np.nan), where=disp > 1.0)


def disp_color(d, vmax=None):
    v = np.clip(d / (vmax or max(float(np.nanmax(d)), 1)), 0, 1)
    c = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    c[~(d > 0)] = 0
    return c


def orb_matches(a, b, n=3000):
    """ORB + Hamming BFMatcher (crossCheck) -> mos nuqtalar (N x 2, N x 2)."""
    orb = cv2.ORB_create(n)
    k1, d1 = orb.detectAndCompute(gray(a), None)
    k2, d2 = orb.detectAndCompute(gray(b), None)
    if d1 is None or d2 is None:
        raise SystemExit("XATO: ORB nuqtalar topilmadi")
    m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda x: x.distance)
    m = m[:max(int(len(m) * 0.7), 8)]
    return (np.float32([k1[x.queryIdx].pt for x in m]), np.float32([k2[x.trainIdx].pt for x in m]))


def default_K(shape, f=None):
    h, w = shape[:2]
    f = f or 0.9 * w
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)


def left_right_disp(l, r, nd=64, bs=5):
    """D_L (chap asosida) va D_R (o'ng asosida) disparliklar. D_R ko'zgu tasvirlar orqali olinadi."""
    dl = sgbm(l, r, nd, bs)
    dr = cv2.flip(sgbm(cv2.flip(r, 1), cv2.flip(l, 1), nd, bs), 1)
    return dl, dr


def lrc_mask(dl, dr, thr=1.5):
    """|D_L(x,y) - D_R(x - D_L(x,y), y)| > thr bo'lgan (to'silgan/nomuvofiq) piksellar."""
    h, w = dl.shape
    xx = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    xr = np.clip(np.round(xx - dl).astype(int), 0, w - 1)
    dr_at = np.take_along_axis(dr, xr, axis=1)
    bad = (np.abs(dl - dr_at) > thr) | (dl <= 0) | (dr_at <= 0)
    return bad


def write_ply(name, pts, cols):
    p = OUT / name
    with open(p, "w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n" + f"element vertex {len(pts)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (b, g, r) in zip(pts, cols):
            f.write(f"{x:.4f} {y:.4f} {z:.4f} {int(r)} {int(g)} {int(b)}\n")
    log(f"Saqlandi: {p}  ({len(pts)} nuqta)")


def cloud(disp, color, f=F_PX, B=BASELINE, max_pts=60000, zmax=None):
    """Q matritsa orqali 3D nuqtalar buluti (X, Y, Z metrda) va ranglari."""
    h, w = disp.shape
    Q = np.float32([[1, 0, 0, -w / 2], [0, 1, 0, -h / 2], [0, 0, 0, f], [0, 0, 1 / B, 0]])
    p3 = cv2.reprojectImageTo3D(disp, Q)
    m = disp > 1.0
    if zmax:
        m &= p3[..., 2] < zmax
    pts, cols = p3[m], color[m]
    if len(pts) > max_pts:
        idx = np.random.default_rng(0).choice(len(pts), max_pts, replace=False)
        pts, cols = pts[idx], cols[idx]
    return pts, cols, Q


def scatter3d(plt, pts, cols, name, title, n=12000):
    idx = np.random.default_rng(1).choice(len(pts), min(n, len(pts)), replace=False)
    p, c = pts[idx], cols[idx][:, ::-1] / 255.0
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(p[:, 0], p[:, 2], -p[:, 1], c=c, s=1.5)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Z — chuqurlik (m)"); ax.set_zlabel("-Y (m)")
    ax.view_init(22, -62); ax.set_title(title)
    savefig(plt, name)


def synth_scene(textureless=False):
    l, r, gt, layers = synth_stereo(textureless)
    return l, r, gt, layers


# ---------------------------------------------------------------------------
def task01():
    """Pinhole kamera proyeksiyasi: 3D kubni 2D tasvirga tushirish"""
    V = np.float32([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(V[i] - V[j])) == 2]
    R, _ = cv2.Rodrigues(np.float32([0.45, -0.6, 0.12]))
    t = np.float32([[0.2], [0.1], [6.0]])
    panes, info = [], {}
    for f in (400, 800):
        K = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1]], float)
        P = K @ np.hstack([R, t])                              # 3 x 4 proyeksiya matritsasi
        Xh = np.hstack([V, np.ones((8, 1))]) @ P.T             # gomogen koordinatalar
        uv = Xh[:, :2] / Xh[:, 2:3]                            # Z ga bo'lish
        img = np.full((480, 640, 3), 255, np.uint8)
        for i, j in edges:
            cv2.line(img, tuple(map(int, uv[i])), tuple(map(int, uv[j])), (235, 83, 130), 2, cv2.LINE_AA)
        for k, p in enumerate(uv):
            cv2.circle(img, tuple(map(int, p)), 5, (60, 60, 60), -1)
            cv2.putText(img, str(k), (int(p[0]) + 7, int(p[1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)
        put(img, f"f = {f} px", (12, 28), (40, 40, 40), 0.8)
        panes.append(img)
        info[f"f={f}"] = {"P": np.round(P, 3), "uv": np.round(uv, 2),
                          "kub_eni_px": round(float(uv[:, 0].max() - uv[:, 0].min()), 1)}
    save_img("t3_01_cube_projection.png", np.hstack(panes))
    save_json("t3_01_projection.json", info)
    log(f"Kub eni: f=400 da {info['f=400']['kub_eni_px']} px, f=800 da {info['f=800']['kub_eni_px']} px "
        "(fokus 2 marta oshsa, tasvir 2 marta kattalashadi)")


def calibrate():
    """Shaxmat taxtasi tasvirlaridan K, dist va RMS xatoni hisoblaydi."""
    pattern, square = (9, 6), 0.025
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    obj, imgp, used, size, first = [], [], [], None, None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    for p in calib_images():
        img = cv2.imread(str(p))
        if img is None:
            continue
        g = gray(img)
        ok, c = cv2.findChessboardCorners(g, pattern, None)
        if not ok:
            continue
        c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit)
        obj.append(objp); imgp.append(c); used.append(p.name); size = g.shape[::-1]
        if first is None:
            first = cv2.drawChessboardCorners(img.copy(), pattern, c, ok)
    if not obj:
        raise SystemExit("XATO: hech bir tasvirda 9x6 shaxmat taxtasi burchaklari topilmadi.")
    flags = 0 if len(obj) >= 3 else (cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO)
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, imgp, size, None, None, flags=flags)
    return rms, K, dist.ravel(), used, size, first


def task02():
    """Shaxmat taxtasi (Checkerboard) bilan kamera kalibrlashi"""
    rms, K, dist, used, size, vis = calibrate()
    save_img("t3_02_corners.png", vis)
    res = {"tasvirlar": used, "olcham": size, "K": np.round(K, 3), "dist_[k1,k2,p1,p2,k3]": np.round(dist, 5),
           "RMS_px": round(float(rms), 4), "RMS_0.5_dan_kichik": bool(rms < 0.5)}
    syn = [u for u in used if is_synthetic(u)]
    if syn:
        res["sintetik_korinishlar"] = syn
        res["sintetik_korinishlarning_haqiqiy_fokusi_px"] = 560.0
    save_json("t3_02_calibration.json", res)
    print("K =\n", np.round(K, 2), "\ndist =", np.round(dist, 4))
    log(f"{len(used)} ta tasvir, RMS qayta proyeksiya xatosi = {rms:.3f} px "
        + ("(< 0.5 px: yaxshi)" if rms < 0.5 else "(> 0.5 px: ko'proq va turli burchakli tasvir kerak)"))
    if syn:
        log(f"Eslatma: {len(syn)} ta ko'rinish sintetik (virtual kamera f = 560 px) — bitta old tomondan "
            "olingan tasvirdan fokusni aniqlab bo'lmaydi. Haqiqiy kamera uchun Uploads/ ga o'z calib_*.png "
            "suratlaringizni qo'ying.")


def task03():
    """Linza distorsiyasini tekislash: undistort vs remap tezlik tahlili"""
    img = cv2.imread(str(calib_images()[0]))
    h, w = img.shape[:2]
    K = default_K(img.shape, f=0.8 * w)
    dist = np.float32([-0.35, 0, 0, 0, 0])                     # kuchli "bochka" distorsiyasi
    # Distorsiyali tasvirni sintez qilish: buzilgan piksel -> to'g'ri tasvirdagi o'rni
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    und = cv2.undistortPoints(np.stack([gx, gy], -1).reshape(-1, 1, 2), K, dist, P=K).reshape(h, w, 2)
    distorted = cv2.remap(img, und[..., 0], und[..., 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    n = 100
    t0 = time.perf_counter()
    for _ in range(n):
        a = cv2.undistort(distorted, K, dist)
    t_und = (time.perf_counter() - t0) / n * 1000
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (w, h), cv2.CV_16SC2)   # xarita bir marta
    t0 = time.perf_counter()
    for _ in range(n):
        b = cv2.remap(distorted, m1, m2, cv2.INTER_LINEAR)
    t_map = (time.perf_counter() - t0) / n * 1000
    for im, t in ((img, "Asl"), (distorted, "Distorsiyali (k1 = -0.35)"), (b, "Tekislangan (remap)")):
        put(im, t)
    save_img("t3_03_undistort.png", np.hstack([img, distorted, b]))
    diff = float(np.abs(a.astype(int) - b.astype(int)).mean())
    rows = [["cv2.undistort (har kadrda xarita quradi)", f"{t_und:.2f}", f"{1000 / t_und:.0f}"],
            ["initUndistortRectifyMap + cv2.remap", f"{t_map:.2f}", f"{1000 / t_map:.0f}"]]
    table(["usul", "ms/kadr", "FPS"], rows)
    save_csv("t3_03_speed.csv", ["usul", "ms_kadr", "FPS"], rows)
    log(f"remap {t_und / t_map:.1f} marta tez; ikki natija orasidagi o'rtacha farq {diff:.2f} (0-255 shkalada)")


def task04():
    """ORB + RANSAC orqali Fundamental matritsa (F) va epipolyar chiziqlar"""
    L, R = load_pair()
    p1, p2 = orb_matches(L, R)
    F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.999)
    if F is None:
        raise SystemExit("XATO: Fundamental matritsa topilmadi")
    F = F[:3] / np.linalg.norm(F[:3])                          # masshtabi ixtiyoriy -> ||F|| = 1
    F[np.abs(F) < 1e-10] = 0.0
    inl = mask.ravel() == 1
    a, b = p1[inl], p2[inl]
    ha, hb = np.hstack([a, np.ones((len(a), 1))]), np.hstack([b, np.ones((len(b), 1))])
    alg = np.abs(np.sum(hb * (ha @ F.T), axis=1))              # |x_R^T F x_L|
    lr = (ha @ F.T)                                            # o'ng tasvirdagi epipolyar chiziqlar
    dist = alg / np.maximum(np.hypot(lr[:, 0], lr[:, 1]), 1e-12)
    vl, vr = L.copy(), R.copy()
    h, w = vl.shape[:2]
    sel = np.random.default_rng(3).choice(len(a), min(12, len(a)), replace=False)
    l_on_r = cv2.computeCorrespondEpilines(a[sel].reshape(-1, 1, 2), 1, F).reshape(-1, 3)
    l_on_l = cv2.computeCorrespondEpilines(b[sel].reshape(-1, 1, 2), 2, F).reshape(-1, 3)
    for k, i in enumerate(sel):
        col = tuple(int(c) for c in np.random.default_rng(int(i)).integers(60, 255, 3))
        for img, ln, pt in ((vr, l_on_r[k], b[i]), (vl, l_on_l[k], a[i])):
            if abs(ln[1]) > 1e-9:
                cv2.line(img, (0, int(-ln[2] / ln[1])), (w, int(-(ln[2] + ln[0] * w) / ln[1])), col, 1, cv2.LINE_AA)
            cv2.circle(img, tuple(map(int, pt)), 5, col, -1)
    put(vl, "Chap: o'ng nuqtalarning epipolyar chiziqlari"); put(vr, "O'ng: l_R = F x_L")
    save_img("t3_04_epilines.png", np.hstack([vl, vr]))
    save_json("t3_04_fundamental.json", {"F": F, "rang(F)": int(np.linalg.matrix_rank(F, tol=1e-8)),
                                         "det(F)": float(np.linalg.det(F)), "mos_nuqtalar": len(p1),
                                         "inlierlar": int(inl.sum()),
                                         "nuqtadan_epipolyar_chiziqqacha_ortacha_px": round(float(dist.mean()), 4)})
    print("F =\n", F)
    log(f"{len(p1)} ta moslik, {int(inl.sum())} ta inlier; nuqta-chiziq o'rtacha masofasi {dist.mean():.3f} px")


def task05():
    """Essential matritsa (E), SVD parchalash va Cheirality Check"""
    L, R = load_pair()
    K = default_K(L.shape, f=F_PX)                             # qo'llanmadagi f = 500 px
    p1, p2 = orb_matches(L, R)
    E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    E = E[:3]
    inl = mask.ravel() == 1
    a, b = p1[inl], p2[inl]
    R1, R2, t = cv2.decomposeEssentialMat(E)                   # SVD: 4 ta nomzod (R, t)
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    rows, best = [], None
    for name, Rc, tc in (("R1, +t", R1, t), ("R1, -t", R1, -t), ("R2, +t", R2, t), ("R2, -t", R2, -t)):
        X = cv2.triangulatePoints(P1, K @ np.hstack([Rc, tc]), a.T, b.T)
        X = (X[:3] / X[3]).T
        zl, zr = X[:, 2], (X @ Rc.T + tc.ravel())[:, 2]
        good = int(((zl > 0) & (zr > 0)).sum())                # ikkala kamera oldidagi nuqtalar
        rows.append([name, good, f"{good / len(a) * 100:.1f}"])
        if best is None or good > best[0]:
            best = (good, name, Rc, tc)
    table(["nomzod", "Z_L>0 va Z_R>0", "%"], rows)
    _, Rr, tr, _ = cv2.recoverPose(E, a, b, K)
    same = bool(np.allclose(Rr, best[2], atol=1e-6) and np.allclose(tr, best[3], atol=1e-6))
    sv = np.linalg.svd(E, compute_uv=False)
    save_json("t3_05_essential.json", {"K": K, "E": E, "singulyar_qiymatlar": sv,
                                       "nomzodlar": [{"nomzod": r[0], "oldinda": r[1]} for r in rows],
                                       "tanlangan": best[1], "R": best[2], "t_(birlik_vektor)": best[3].ravel(),
                                       "burilish_grad": float(np.degrees(np.linalg.norm(cv2.Rodrigues(best[2])[0]))),
                                       "recoverPose_bilan_mos": same})
    log(f"Tanlangan: {best[1]} ({best[0]}/{len(a)} nuqta ikkala kamera oldida); cv2.recoverPose bilan mos: {same}")
    log(f"t = {np.round(best[3].ravel(), 3)} (masshtab noma'lum — faqat yo'nalish)")


def task06():
    """Stereo Rectification: Qiyshiq kameralarni bitta gorizontal tekislikka keltirish"""
    L, R = load_pair()
    h, w = L.shape[:2]
    K = default_K(L.shape, f=float(max(w, h)))
    Ra, _ = cv2.Rodrigues(np.float64([0.020, -0.030, 0.018]))  # chap kamera biroz qiyshaygan
    Rb, _ = cv2.Rodrigues(np.float64([-0.018, 0.022, -0.024]))  # o'ng kamera boshqa tomonga
    Ki = np.linalg.inv(K)
    Lq = cv2.warpPerspective(L, K @ Ra @ Ki, (w, h))
    Rq = cv2.warpPerspective(R, K @ Rb @ Ki, (w, h))
    Rrel, T = Rb @ Ra.T, Rb @ np.float64([-BASELINE, 0, 0])    # ma'lum nisbiy holat (R, T)
    D0 = np.zeros(5)                                           # distorsiyasiz ideal linza
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K, D0, K, D0, (w, h), Rrel, T.reshape(3, 1), alpha=0)
    m1 = cv2.initUndistortRectifyMap(K, D0, R1, P1, (w, h), cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(K, D0, R2, P2, (w, h), cv2.CV_32FC1)
    Lr, Rr = cv2.remap(Lq, *m1, cv2.INTER_LINEAR), cv2.remap(Rq, *m2, cv2.INTER_LINEAR)

    def ydiff(a, b):
        try:
            p, q = orb_matches(a, b, 1500)
            d = np.abs(p[:, 1] - q[:, 1])
            return float(np.median(d))
        except SystemExit:
            return float("nan")
    before, after = ydiff(Lq, Rq), ydiff(Lr, Rr)

    def lined(a, b, title):
        v = np.hstack([a, b]).copy()
        for y in range(15, h, 30):                             # har 30 pikselda tekshirish chizig'i
            cv2.line(v, (0, y), (2 * w, y), (0, 255, 0), 1)
        put(v, title)
        return v
    vis = np.vstack([lined(Lq, Rq, f"Rektifikatsiyadan oldin: |y_L - y_R| medianasi = {before:.2f} px"),
                     lined(Lr, Rr, f"Keyin: |y_L - y_R| medianasi = {after:.2f} px")])
    for (x, y, rw, rh), off in ((roi1, 0), (roi2, w)):
        cv2.rectangle(vis, (x + off, y + h), (x + off + rw, y + h + rh), (0, 0, 255), 2)
    save_img("t3_06_rectification.png", vis)
    save_json("t3_06_rectification.json", {"y_farqi_medianasi_px": {"oldin": round(before, 3), "keyin": round(after, 3)},
                                           "valid_ROI_chap_xywh": list(map(int, roi1)),
                                           "valid_ROI_ong_xywh": list(map(int, roi2)),
                                           "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q})
    log(f"Mos nuqtalarning vertikal farqi: {before:.2f} px -> {after:.2f} px (y_L == y_R)")


def sad_block_matching(l, r, max_d=48, win=9):
    """Noldan NumPy: har d uchun |I_L[:, d:] - I_R[:, :-d]| ga boxFilter -> xarajat kubi -> argmin."""
    lf, rf = l.astype(np.float32), r.astype(np.float32)
    h, w = lf.shape
    cost = np.full((max_d + 1, h, w), 1e6, np.float32)
    for d in range(max_d + 1):
        diff = np.abs(lf[:, d:] - rf[:, :w - d]) if d else np.abs(lf - rf)
        cost[d, :, d:] = cv2.boxFilter(diff, -1, (win, win), normalize=True)
    return cost.argmin(0).astype(np.float32), cost


def task07():
    """Noldan NumPy da vektorlashgan Block Matching (SAD) disparlik algoritmi"""
    L, R = load_pair()
    gl, gr = gray(L), gray(R)
    t0 = time.perf_counter()
    disp, cost = sad_block_matching(gl, gr, 48, 9)
    t_np = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    ref = cv2.StereoBM_create(numDisparities=64, blockSize=9).compute(gl, gr).astype(np.float32) / 16.0
    t_cv = (time.perf_counter() - t0) * 1000
    ok = ref > 0
    mae = float(np.abs(disp[ok] - ref[ok]).mean()) if ok.any() else float("nan")
    a, b, c = L.copy(), disp_color(disp, 48), disp_color(ref, 48)
    put(a, "Chap tasvir"); put(b, "NumPy SAD (d = 0..48)"); put(c, "cv2.StereoBM (etalon)")
    save_img("t3_07_sad_disparity.png", np.hstack([a, b, c]))
    save_json("t3_07_result.json", {"xarajat_kubi_olchami_(D,H,W)": list(cost.shape), "oyna": 9,
                                    "vaqt_ms": {"NumPy_SAD": round(t_np, 1), "cv2.StereoBM": round(t_cv, 1)},
                                    "StereoBM_bilan_MAE_px": round(mae, 3),
                                    "disparlik_medianasi_px": float(np.median(disp))})
    log(f"Xarajat kubi {cost.shape}; NumPy {t_np:.0f} ms, StereoBM {t_cv:.0f} ms; ular orasidagi MAE = {mae:.2f} px")


def task08():
    """Tekis oq devor muammosi: Oddiy Block Matching vs SGBM (P1, P2)"""
    L, R, gt, _ = synth_scene(textureless=True)
    rng = np.random.default_rng(8)                             # ikkala kamerada mustaqil sensor shovqini
    noise = lambda g: np.clip(g.astype(np.float32) + rng.normal(0, 2.0, g.shape), 0, 255).astype(np.uint8)
    gl, gr = noise(gray(L)), noise(gray(R))
    bs = 5
    res = {"StereoBM (oddiy)": cv2.StereoBM_create(numDisparities=64, blockSize=15).compute(gl, gr).astype(np.float32) / 16,
           "SGBM, P1 = P2 = 0": sgbm(gl, gr, 64, bs, p1=0, p2=0, uniq=0, speckle=(0, 0)),
           f"SGBM, P1 = {8 * bs * bs}, P2 = {32 * bs * bs}": sgbm(gl, gr, 64, bs, p1=8 * bs * bs, p2=32 * bs * bs,
                                                               uniq=0, speckle=(0, 0))}
    wall = gt == gt.min()                                      # teksturasiz devor hududi
    wall[:, :70] = False                                       # chap chetda disparlik aniqlanmaydi
    rows, panes = [], [L.copy()]
    put(panes[0], "Chap tasvir: teksturasiz devor")
    for name, d in res.items():
        valid = (d > 0) & wall
        err = np.abs(d - gt)
        mae = float(err[valid].mean()) if valid.any() else float("nan")
        bad = float(((err > 2) | (d <= 0))[wall].mean() * 100)
        rows.append([name, f"{mae:.2f}", f"{valid.sum() / wall.sum() * 100:.1f}", f"{bad:.1f}"])
        v = disp_color(d, 48)
        put(v, name)
        panes.append(v)
    save_img("t3_08_flat_wall.png", np.vstack([np.hstack(panes[:2]), np.hstack(panes[2:])]))
    header = ["usul", "devorda_MAE_px", "devorda_yaroqli_%", "xato_piksellar_% (>2px yoki bo'sh)"]
    table(header, rows)
    save_csv("t3_08_flat_wall.csv", header, rows)
    log("Eslatma: OpenCV P1 = P2 = 0 ni eng kichik jarima (P1=2, P2=5) sifatida qabul qiladi.")


def task09():
    """StereoSGBM parametrlarini (blockSize, uniquenessRatio, speckle) sozlash"""
    L, R, gt, _ = synth_scene()
    gl, gr = gray(L), gray(R)
    cv2.line(gl, (300, 40), (330, 470), 255, 2)                # sinov uchun ingichka detal (fonda)
    cv2.line(gr, (300 - 12, 40), (330 - 12, 470), 255, 2)
    roi = np.zeros_like(gt, bool)
    roi[:, 70:] = True
    rows, tiles = [], []
    for bs in (3, 5, 9):
        row = []
        for uq in (5, 10, 15):
            d = sgbm(gl, gr, 64, bs, uniq=uq, speckle=(100, 2))
            valid = (d > 0) & roi
            err = np.abs(d - gt)
            edge = cv2.dilate(cv2.Canny(gt.astype(np.uint8) * 5, 10, 30), np.ones((9, 9), np.uint8)) > 0
            rows.append([bs, uq, f"{err[valid].mean():.3f}", f"{valid.sum() / roi.sum() * 100:.1f}",
                         f"{(err[valid & edge] > 1).mean() * 100:.1f}"])
            v = cv2.resize(disp_color(d, 48), (320, 240))
            put(v, f"bs={bs} uq={uq}", (8, 20), scale=0.5)
            row.append(v)
        tiles.append(np.hstack(row))
    save_img("t3_09_sgbm_params.png", np.vstack(tiles))
    header = ["blockSize", "uniquenessRatio", "MAE_px", "yaroqli_%", "chegarada_xato_%"]
    table(header, rows)
    save_csv("t3_09_sgbm_params.csv", header, rows)
    log("Kichik blockSize chegaralarni aniqroq saqlaydi; katta blockSize silliqroq, lekin chegaralarni "
        "kengaytiradi. uniquenessRatio oshsa ishonchsiz piksellar ko'proq tashlanadi.")


def disparity_layers(d, min_share=0.02):
    """Disparlik gistogrammasidagi asosiy qatlamlar: [(disparlik_px, niqob)], uzoqdan yaqinga."""
    v = np.round(d[d > 1]).astype(int)
    if not len(v):
        return []
    h = np.bincount(v)
    out, used = [], np.zeros(len(h), bool)
    for k in np.argsort(-h):
        if h[k] < min_share * len(v) or used[max(k - 2, 0):k + 3].any():
            continue
        used[max(k - 2, 0):k + 3] = True
        out.append((int(k), np.abs(d - k) <= 1.5))
    return sorted(out, key=lambda x: x[0])


def task10():
    """Disparlik xaritasidan xavfsiz metrik chuqurlik (Z = f*B/d) hisoblash"""
    L, R = load_pair()
    d = sgbm(gray(L), gray(R), 64, 5)
    Z = depth_from_disp(d)
    expected = (1.5, 2.5, 5.0)                                 # qo'llanmada aytilgan qatlamlar
    rows = []
    for k, m in disparity_layers(d):
        z = float(np.nanmedian(Z[m]))
        near = min(expected, key=lambda e: abs(e - z))
        rows.append([f"{np.median(d[m]):.2f}", f"{m.mean() * 100:.1f}", f"{z:.3f}", near,
                     f"{abs(z - near) / near * 100:.2f}"])
    header = ["disparlik_px", "kadrdagi_ulushi_%", "olchangan_Z_m", "eng_yaqin_kutilgan_Z_m", "farq_%"]
    table(header, rows)
    save_csv("t3_10_depth_layers.csv", header, rows)
    plt = plt_()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].imshow(cv2.cvtColor(L, cv2.COLOR_BGR2RGB)); ax[0].set_title("A) Chap stereo tasvir")
    i1 = ax[1].imshow(np.where(d > 0, d, np.nan), cmap="turbo"); ax[1].set_title("B) SGBM disparlik (px)")
    i2 = ax[2].imshow(Z, cmap="viridis_r", vmin=1, vmax=6); ax[2].set_title("C) Metrik chuqurlik Z (m)")
    fig.colorbar(i1, ax=ax[1], fraction=0.035); fig.colorbar(i2, ax=ax[2], fraction=0.035)
    for a in ax:
        a.axis("off")
    savefig(plt, "t3_10_depth.png")
    log(f"f = {F_PX:.0f} px, B = {BASELINE} m. d <= 1 px piksellar NaN (xavfsiz bo'lish): {int(np.isnan(Z).sum())} ta")
    far = [r for r in rows if float(r[4]) > 20]
    if far:
        log("Eslatma: kutilgan qiymatdan uzoq chiqqan qatlam (odatda fon) takrorlanuvchi naqshli sirtda "
            "SGBM bir necha mos siljishdan birini tanlashi natijasi bo'lishi mumkin.")


def task11():
    """Chuqurlik xatoligi (Delta Z ~ Z^2 / fB) kvadratik qonunini modellashtirish"""
    Z = np.linspace(0.5, 20.0, 200)
    dd = 0.25
    plt = plt_()
    plt.figure(figsize=(9, 4.6))
    rows = []
    for B in (0.06, 0.12, 0.30):
        dz = Z ** 2 / (F_PX * B) * dd
        plt.plot(Z, dz, lw=2, label=f"B = {B} m")
        rows.append([B] + [f"{np.interp(z, Z, dz):.3f}" for z in (2, 5, 10, 20)])
    plt.xlabel("Masofa Z (m)"); plt.ylabel("Chuqurlik xatoligi dZ (m)"); plt.grid(alpha=0.3); plt.legend()
    plt.title(f"dZ = Z^2 / (f B) * dd,   f = {F_PX:.0f} px, dd = {dd} px")
    savefig(plt, "t3_11_depth_error.png")
    header = ["baseline_m", "dZ_2m", "dZ_5m", "dZ_10m", "dZ_20m"]
    table(header, rows)
    save_csv("t3_11_depth_error.csv", header, rows)
    log("Masofa 2 marta oshsa xatolik 4 marta oshadi; baseline 5 marta kengaysa (0.06 -> 0.30) 5 marta kamayadi.")


def task12():
    """Left-Right Consistency (LRC) tekshiruvi va Occlusion maskasi"""
    L, R = load_pair()
    dl, dr = left_right_disp(gray(L), gray(R))
    bad = lrc_mask(dl, dr, 1.5)
    clean = np.where(bad, 0, dl)
    a, b, c, d = disp_color(dl, 64), disp_color(dr, 64), cv2.cvtColor(bad.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR), disp_color(clean, 64)
    for im, t in ((a, "D_L (chap -> o'ng)"), (b, "D_R (o'ng -> chap)"), (c, "LRC niqobi: farq > 1.5 px"), (d, "Tozalangan D_L")):
        put(im, t)
    save_img("t3_12_lrc.png", np.vstack([np.hstack([a, b]), np.hstack([c, d])]))
    had = dl > 0
    save_json("t3_12_lrc.json", {"chegara_px": 1.5, "D_L_yaroqli_%": round(float(had.mean() * 100), 2),
                                 "LRC_rad_etgan_%": round(float((bad & had).mean() * 100), 2),
                                 "tozalangandan_keyin_yaroqli_%": round(float((clean > 0).mean() * 100), 2)})
    log(f"LRC yaroqli piksellarning {float((bad & had).sum() / max(had.sum(), 1) * 100):.1f}% ini (to'silgan zonalar) olib tashladi")


def task13():
    """Flying Pixels shovqinini chuqurlik gradienti filtri bilan tozalash"""
    L, R, gt, _ = synth_scene()
    d = sgbm(gray(L), gray(R), 64, 9, uniq=0, speckle=(0, 0))  # ataylab filtrsiz: chegaralar "erigan"
    Z = depth_from_disp(d)
    Zf = cv2.medianBlur(np.nan_to_num(Z, nan=0).astype(np.float32), 5)
    gx = cv2.Sobel(Zf, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(Zf, cv2.CV_32F, 0, 1, ksize=3) / 8
    grad = np.hypot(gx, gy)                                    # ||grad(Z)||, m / piksel
    fly = (grad > 0.25) & ~np.isnan(Z)
    Zc = Z.copy()
    Zc[fly] = np.nan
    zgt = F_PX * BASELINE / np.maximum(gt, 1)
    ok0, ok1 = ~np.isnan(Z), ~np.isnan(Zc)
    ok0[:, :70] = ok1[:, :70] = False
    e0, e1 = np.abs(Z - zgt)[ok0], np.abs(Zc - zgt)[ok1]
    plt = plt_()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].imshow(Z, cmap="viridis_r", vmin=1, vmax=6); ax[0].set_title("Xom chuqurlik Z")
    ax[1].imshow(fly, cmap="gray"); ax[1].set_title("||grad Z|| > 0.25 m: uchuvchi piksellar")
    ax[2].imshow(Zc, cmap="viridis_r", vmin=1, vmax=6); ax[2].set_title("Tozalangan chuqurlik")
    for a in ax:
        a.axis("off")
    savefig(plt, "t3_13_flying_pixels.png")
    save_json("t3_13_flying_pixels.json", {"chegara_m": 0.25, "olib_tashlangan_piksellar": int(fly.sum()),
                                           "ulushi_%": round(float(fly.mean() * 100), 2),
                                           "katta_xatolar_(>0.3m)_%": {"oldin": round(float((e0 > 0.3).mean() * 100), 3),
                                                                       "keyin": round(float((e1 > 0.3).mean() * 100), 3)},
                                           "MAE_m": {"oldin": round(float(e0.mean()), 4), "keyin": round(float(e1.mean()), 4)}})
    log(f"{int(fly.sum())} ta piksel olib tashlandi; 0.3 m dan katta xatolar: "
        f"{(e0 > 0.3).mean() * 100:.2f}% -> {(e1 > 0.3).mean() * 100:.2f}%")


def triangulate_dlt(P1, P2, x1, x2):
    """DLT: har nuqta uchun 4x4 A matritsa, SVD ning oxirgi o'ng vektori -> gomogen 3D nuqta."""
    out = np.zeros((len(x1), 3))
    for i, ((u1, v1), (u2, v2)) in enumerate(zip(x1, x2)):
        A = np.stack([u1 * P1[2] - P1[0], v1 * P1[2] - P1[1], u2 * P2[2] - P2[0], v2 * P2[2] - P2[1]])
        X = np.linalg.svd(A)[2][-1]
        out[i] = X[:3] / X[3]
    return out


def _two_cams(seed=5, n=20):
    rng = np.random.default_rng(seed)
    K = np.array([[F_PX, 0, 320], [0, F_PX, 240], [0, 0, 1]])
    X = np.column_stack([rng.uniform(-1, 1, n), rng.uniform(-0.8, 0.8, n), rng.uniform(3, 7, n)])
    R, _ = cv2.Rodrigues(np.array([0.02, -0.12, 0.01]))
    t = np.array([-0.45, 0.02, 0.05])
    P1, P2 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]), K @ np.hstack([R, t[:, None]])
    pr = lambda P: (lambda h: h[:, :2] / h[:, 2:])(np.hstack([X, np.ones((n, 1))]) @ P.T)
    return K, X, R, t, P1, P2, pr(P1), pr(P2)


def task14():
    """DLT + SVD triangulyatsiya orqali 2D nuqtalardan 3D koordinata tiklash"""
    K, X, R, t, P1, P2, x1, x2 = _two_cams()
    mine = triangulate_dlt(P1, P2, x1, x2)
    h = cv2.triangulatePoints(P1, P2, x1.T.astype(np.float64), x2.T.astype(np.float64))
    ref = (h[:3] / h[3]).T
    d_cv, d_gt = float(np.abs(mine - ref).max()), float(np.abs(mine - X).max())
    rng = np.random.default_rng(0)                             # 0.5 px shovqin bilan
    noisy = triangulate_dlt(P1, P2, x1 + rng.normal(0, 0.5, x1.shape), x2 + rng.normal(0, 0.5, x2.shape))
    save_json("t3_14_triangulation.json", {"nuqtalar": len(X), "cv2_bilan_maks_farq_m": d_cv,
                                           "haqiqiy_bilan_maks_farq_m": d_gt, "1e-6_dan_kichik": bool(d_cv < 1e-6),
                                           "0.5px_shovqinda_ortacha_xato_m": float(np.linalg.norm(noisy - X, axis=1).mean()),
                                           "birinchi_5_nuqta": np.round(mine[:5], 5)})
    log(f"Noldan DLT va cv2.triangulatePoints farqi: {d_cv:.2e} m; haqiqiy nuqtalardan farq: {d_gt:.2e} m")


def task15():
    """2-kadrli Bundle Adjustment (Levenberg-Marquardt optimizatsiyasi)"""
    from optika_common import least_squares_lm, note_scipy
    K, X, R, t, P1, P2, x1, x2 = _two_cams(n=30)
    rng = np.random.default_rng(1)
    o1, o2 = x1 + rng.normal(0, 0.3, x1.shape), x2 + rng.normal(0, 0.3, x2.shape)     # kuzatuvlar
    rv0 = cv2.Rodrigues(R)[0].ravel() + rng.normal(0, 0.02, 3)                       # shovqinli boshlang'ich holat
    t0 = t + rng.normal(0, 0.03, 3)
    X0 = X + rng.normal(0, 0.08, X.shape)
    n = len(X)

    def resid(p):
        Rm, _ = cv2.Rodrigues(p[:3])
        tt, Xp = p[3:6], p[6:].reshape(n, 3)
        a = Xp @ K.T
        b = (Xp @ Rm.T + tt) @ K.T
        return np.concatenate([(a[:, :2] / a[:, 2:] - o1).ravel(), (b[:, :2] / b[:, 2:] - o2).ravel()])
    p0 = np.concatenate([rv0, t0, X0.ravel()])
    rms = lambda r: float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, 1))))
    sol = least_squares_lm(resid, p0)                          # scipy least_squares(method="lm")
    note_scipy()
    before, after = rms(resid(p0)), rms(sol.fun)
    Xo = sol.x[6:].reshape(n, 3)
    s = np.linalg.norm(t) / np.linalg.norm(sol.x[3:6])         # masshtab erkinligi (gauge)
    save_json("t3_15_bundle_adjustment.json", {
        "parametrlar": int(len(p0)), "qoldiqlar": int(len(sol.fun)), "funksiya_chaqiruvlari": int(sol.nfev),
        "reprojection_RMS_px": {"oldin": round(before, 4), "keyin": round(after, 4)},
        "3D_nuqtalar_ortacha_xatosi_m": {"oldin": round(float(np.linalg.norm(X0 - X, axis=1).mean()), 4),
                                        "keyin_(masshtab_tekislangan)": round(float(np.linalg.norm(Xo * s - X, axis=1).mean()), 4)},
        "holat": sol.message})
    log(f"Reprojection RMS: {before:.3f} px -> {after:.3f} px ({sol.nfev} ta funksiya chaqiruvi, LM)")


def task16():
    """Q matritsa yordamida rangli 3D Point Cloud yaratish va .ply eksport"""
    L, R = load_pair()
    d = sgbm(gray(L), gray(R), 64, 5)
    pts, cols, Q = cloud(d, L, zmax=25)
    if not len(pts):
        raise SystemExit("XATO: yaroqli disparlik topilmadi")
    write_ply("scene_cloud.ply", pts, cols)
    scatter3d(plt_(), pts, cols, "t3_16_point_cloud.png", f"3D nuqtalar buluti ({len(pts)} nuqta)")
    save_json("t3_16_point_cloud.json", {"Q": Q, "nuqtalar": int(len(pts)), "f_px": F_PX, "B_m": BASELINE,
                                         "Z_oraligi_m": [round(float(pts[:, 2].min()), 3), round(float(pts[:, 2].max()), 3)],
                                         "fayl": "scene_cloud.ply (MeshLab yoki CloudCompare da ochiladi)"})


def ransac_plane(P, iters=200, thr=0.03, seed=0):
    """3 ta tasodifiy nuqtadan tekislik; masofasi < thr bo'lgan inlierlari eng ko'p model."""
    rng = np.random.default_rng(seed)
    best, best_inl = None, None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        d = -float(nrm @ a)
        inl = np.abs(P @ nrm + d) < thr
        if best_inl is None or inl.sum() > best_inl.sum():
            best, best_inl = (nrm, d), inl
    return best[0], best[1], best_inl


def task17():
    """3D Point Cloud dan pol/devor tekisligini RANSAC bilan ajratish"""
    L, R, gt, _ = synth_scene()
    d = sgbm(gray(L), gray(R), 64, 5)
    d[:, :70] = 0
    pts, cols, _ = cloud(d, L, max_pts=40000)
    nrm, dd, inl = ransac_plane(pts.astype(np.float64), 200, 0.03)
    if nrm[2] < 0:
        nrm, dd = -nrm, -dd
    plt = plt_()
    idx = np.random.default_rng(2).choice(len(pts), min(9000, len(pts)), replace=False)
    plt.figure(figsize=(8, 5))
    plt.scatter(pts[idx, 0], pts[idx, 2], c=np.where(inl[idx], "tab:blue", "tab:red"), s=2)
    plt.xlabel("X (m)"); plt.ylabel("Z — chuqurlik (m)"); plt.grid(alpha=0.3)
    plt.title("Yuqoridan ko'rinish: ko'k = tekislik (devor), qizil = obyektlar")
    savefig(plt, "t3_17_plane_ransac.png")
    save_json("t3_17_plane.json", {"tenglama": f"{nrm[0]:+.4f}*X {nrm[1]:+.4f}*Y {nrm[2]:+.4f}*Z {dd:+.4f} = 0",
                                   "normal": nrm, "d": dd, "iteratsiyalar": 200, "chegara_m": 0.03,
                                   "nuqtalar": int(len(pts)), "tekislik_inlierlari": int(inl.sum()),
                                   "obyekt_nuqtalari": int((~inl).sum()),
                                   "kutilgan": "devor Z = 5.0 m da: normal ~ (0, 0, 1), d ~ -5.0"})
    log(f"Tekislik: {nrm[0]:+.3f}X {nrm[1]:+.3f}Y {nrm[2]:+.3f}Z {dd:+.3f} = 0; "
        f"inlier {int(inl.sum())}, obyekt {int((~inl).sum())} nuqta")


def task18():
    """Stereo kamera yordamida obyektning fizik eni va balandligini o'lchash"""
    L, R = load_pair()
    dl, dr = left_right_disp(gray(L), gray(R))
    d = np.where(lrc_mask(dl, dr, 1.5), 0, dl).astype(np.float32)   # LRC: to'silgan chekkalarsiz
    Z = depth_from_disp(d)
    zb = float(np.nanmedian(Z))                                # fon chuqurligi
    near = (np.nan_to_num(Z, nan=99) < 0.8 * zb).astype(np.uint8)
    near = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    truth = {}
    if is_synthetic("stereo_left.png"):                        # sintetik sahnada haqiqiy o'lchamlar ma'lum
        for name, z, (x1, y1, x2, y2) in synth_stereo()[3][1:]:
            truth[z] = ((x2 - x1) * z / F_PX, (y2 - y1) * z / F_PX)
    vis, rows, k = L.copy(), [], 0
    for z_layer, m in disparity_layers(np.where(near > 0, d, 0), 0.05):   # har chuqurlik qatlami alohida
        cnts, _ = cv2.findContours(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)                   # obyekt ramkasi (x1, y1, x2, y2)
            if w * h < 1500:
                continue
            k += 1
            z = float(np.nanmedian(Z[y:y + h, x:x + w][m[y:y + h, x:x + w]]))   # ramkadagi median Z
            W, H = w * z / F_PX, h * z / F_PX                  # o'xshash uchburchaklar: W = w_px * Z / f
            row = [f"obyekt_{k}", f"[{x}, {y}, {x + w}, {y + h}]", f"{z:.2f}", f"{W:.3f}", f"{H:.3f}"]
            t = truth.get(min(truth, key=lambda q: abs(q - z))) if truth else None
            row += [f"{t[0]:.3f}", f"{t[1]:.3f}", f"{max(abs(W - t[0]) / t[0], abs(H - t[1]) / t[1]) * 100:.1f}"] if t else ["-", "-", "-"]
            rows.append(row)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
            put(vis, f"Z={z:.2f} m  {W:.2f} x {H:.2f} m", (max(x - 30, 2), max(y - 8, 16)), (0, 255, 255), 0.5)
    save_img("t3_18_object_size.png", vis)
    header = ["obyekt", "ramka_px", "Z_m", "eni_m", "balandligi_m", "haqiqiy_eni", "haqiqiy_balandlik", "maks_xato_%"]
    table(header, rows)
    save_csv("t3_18_object_size.csv", header, rows)
    if not truth:
        log("Bu stereo juftlik uchun obyektlarning haqiqiy o'lchami berilmagan — faqat o'lchangan qiymatlar chiqarildi.")


def task19():
    """Monokulyar 2-View Structure from Motion (SfM) 3D tiklash"""
    if is_synthetic("frame1.png") or not (get_media("frame1.png")).is_file():
        log("frame1/frame2 sintetik (sof 2D siljish, parallaks yo'q) — o'rniga stereo juftlik "
            "ikki kadr sifatida olinadi (kamera yon tomonga siljigan).")
        A, B = load_pair()
        f = F_PX
    else:
        A, B = load_pair("frame1.png", "frame2.png")
        f = None
    K = default_K(A.shape, f)
    p1, p2 = orb_matches(A, B)
    E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if E is None:
        raise SystemExit("XATO: Essential matritsa topilmadi")
    E = E[:3]
    inl = mask.ravel() == 1
    n_ok, R, t, pm = cv2.recoverPose(E, p1[inl], p2[inl], K)
    good = pm.ravel() > 0
    a, b = p1[inl][good], p2[inl][good]
    P1, P2 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]), K @ np.hstack([R, t])
    X = cv2.triangulatePoints(P1, P2, a.T, b.T)
    X = (X[:3] / X[3]).T
    keep = (X[:, 2] > 0) & (X[:, 2] < np.percentile(X[:, 2], 95))
    X, a = X[keep], a[keep]
    cols = A[np.clip(a[:, 1].astype(int), 0, A.shape[0] - 1), np.clip(a[:, 0].astype(int), 0, A.shape[1] - 1)]
    if len(X) >= 8:
        scatter3d(plt_(), X, cols, "t3_19_sfm.png", f"2 kadrli SfM: {len(X)} ta 3D nuqta (masshtab nisbiy)")
    save_json("t3_19_sfm.json", {"ORB_mosliklar": len(p1), "E_inlierlari": int(inl.sum()),
                                 "kamera_oldidagi_nuqtalar": int(n_ok), "3D_nuqtalar": int(len(X)),
                                 "R": R, "t_(birlik_vektor)": t.ravel(),
                                 "burilish_grad": float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))),
                                 "eslatma": "Monokulyar SfM da masshtab noma'lum: |t| = 1 deb olinadi. "
                                            "Kamera deyarli siljimagan yoki sahna qotib turmagan bo'lsa natija ishonchsiz."})
    log(f"{len(p1)} moslik -> {int(inl.sum())} inlier -> {len(X)} ta 3D nuqta; t = {np.round(t.ravel(), 3)}")


def task20():
    """Yakuniy Mini-Loyiha: Stereo 3D Perception & Collision Warning tizimi"""
    L, R = load_pair()
    gl, gr = gray(L), gray(R)
    dl, dr = left_right_disp(gl, gr)                           # 1) SGBM
    bad = lrc_mask(dl, dr, 1.5)                                # 2) LRC
    d = np.where(bad, 0, dl).astype(np.float32)
    Z = depth_from_disp(d)                                     # 3) metrik chuqurlik
    valid = ~np.isnan(Z)
    near = valid & (Z < 2.0)                                   # 4) xavfli yaqin zona
    ratio = float(near.sum() / max(valid.sum(), 1) * 100)
    stop = ratio > 10.0
    vis = L.copy()
    vis[near] = (0.45 * vis[near] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    put(vis, f"Z < 2.0 m: {ratio:.1f}%", (12, 28), (255, 255, 255), 0.7)
    if stop:
        cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 0, 255), 10)
        put(vis, "STOP! To'qnashuv xavfi", (12, 62), (0, 0, 255), 0.9)
    else:
        put(vis, "Yo'l ochiq", (12, 62), (0, 220, 0), 0.9)
    zc = cv2.applyColorMap((np.clip(np.nan_to_num(Z, nan=0) / 8.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    zc[~valid] = 0
    put(zc, "Chuqurlik Z (0-8 m), SGBM + LRC")
    save_img("t3_20_collision_warning.png", np.hstack([vis, zc]))
    pts, cols, _ = cloud(d, L, zmax=25)                        # 5) 3D model
    if len(pts):
        write_ply("t3_20_scene.ply", pts, cols)
    save_json("t3_20_report.json", {"f_px": F_PX, "B_m": BASELINE, "yaroqli_piksellar_%": round(float(valid.mean() * 100), 1),
                                    "LRC_rad_etgan_%": round(float((bad & (dl > 0)).mean() * 100), 1),
                                    "eng_yaqin_Z_m": round(float(np.nanpercentile(Z, 1)), 3) if valid.any() else None,
                                    "mediana_Z_m": round(float(np.nanmedian(Z)), 3) if valid.any() else None,
                                    "yaqin_zona_(<2.0m)_%": round(ratio, 2), "chegara_%": 10.0,
                                    "ogohlantirish": "STOP" if stop else "yo'l ochiq", "ply_nuqtalar": int(len(pts))})
    log(f"Z < 2.0 m piksellar: {ratio:.1f}%  ->  {'STOP ogohlantirishi' if stop else 'xavf yo`q'}")


TASKS = {i: globals()[f"task{i:02d}"] for i in range(1, 21)}

if __name__ == "__main__":
    run_tasks(TASKS, 3, "OPTIKA · 3-bo'lim: Stereo ko'rish va 3D chuqurlikni baholash (3.1 - 3.20)")
