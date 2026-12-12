# -*- coding: utf-8 -*-
"""
m1_rekon.py — Mavzu 1. 3D rekonstruksiya asoslari: kamerani kalibrlash va harakatdan struktura.
Kurs daftari M1_Topshiriqlar_Talaba.ipynb dagi 50 ta amaliy topshiriqning yechimlari.

    python Scripts/m1_rekon.py --list
    python Scripts/m1_rekon.py --task 7
    python Scripts/m1_rekon.py --all
    python Scripts/m1_rekon.py --download      # M_Data/ rasmlarini yuklab olish

Natijalar: Output_M1/m1_tNN.txt (hisob natijasi) va kerak bo'lsa m1_tNN.png (rasm/grafik).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_common import *          # noqa: F401,F403
import m_common as mc

K800 = Kmat(800, 320, 240)      # ko'p topshiriqlarda ishlatiladigan kamera matritsasi


# ===========================================================================
# 1–10: teshikli kamera modeli va proyeksiya
# ===========================================================================
def task01():
    """Nuqtani proyeksiya qilish
    Usul: x = K·X / Z (R = I, t = 0); tasvir markazi (320, 240) gacha masofa solishtiriladi."""
    X = np.array([[0.5, -0.2, 4], [-1, 0.5, 10], [0, 0, 2.0]])
    px = proj(K800, np.eye(3), np.zeros(3), X)
    d = np.linalg.norm(px - [320, 240], axis=1)
    jadval(["nuqta", "X", "u (px)", "v (px)", "markazgacha (px)"],
           [[f"X{i + 1}", "(" + ", ".join(f"{v:g}" for v in X[i]) + ")", px[i, 0], px[i, 1], d[i]] for i in range(3)])
    xulosa(f"X{int(d.argmin()) + 1} tasvir markaziga eng yaqin — u optik o'qda yotadi (x = y = 0), "
           "shuning uchun to'g'ri bosh nuqtaga tushadi.")


def task02():
    """Proyeksiya matritsasi P va uning tarkibi
    Usul: P = K[R|t]; kamera markazi — P ning nol fazosi (SVD ning oxirgi o'ng vektori), C = -Rᵀt bilan solishtiriladi."""
    a = math.radians(30)
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    t = np.array([0.2, 0, 5.0])
    P = K800 @ np.hstack([R, t.reshape(3, 1)])
    print("(a) P = K[R|t] =\n", P)
    x = P @ np.array([1, 1, 1, 1.0])
    print(f"(b) X = (1,1,1) -> bir jinsli {x} -> piksel ({x[0] / x[2]:.3f}, {x[1] / x[2]:.3f})")
    C = np.linalg.svd(P)[2][-1]
    C = C[:3] / C[3]
    C2 = -R.T @ t
    print(f"(c) C (nol fazo) = {C}\n    C = -Rᵀt     = {C2}\n    farq = {np.abs(C - C2).max():.2e}")
    xulosa("P·C = 0 bo'lgan yagona nuqta — kamera markazi; ikki usul bir xil natija beradi.")


def task03():
    """Fokus masofasi va ko'rish burchagi
    Usul: fx = (W/2) / tan(HFOV/2); f[mm] = fx · sensor_eni / W; kichraytirishda fx masshtabga proporsional."""
    W, hfov, sensor = 1920, 70.0, 6.4
    fx = (W / 2) / math.tan(math.radians(hfov / 2))
    print(f"(a) fx = {fx:.2f} px")
    print(f"(b) f = fx·{sensor}/{W} = {fx * sensor / W:.3f} mm (piksel o'lchami {sensor / W * 1000:.2f} mkm)")
    fx2 = fx * 1280 / W
    print(f"(c) 1280 px da fx = {fx2:.2f} px; HFOV = {2 * math.degrees(math.atan(640 / fx2)):.1f}° (o'zgarmaydi)")
    xulosa("pikseldagi fokus tasvir o'lchamiga bog'liq, ko'rish burchagi va millimetrdagi fokus esa o'zgarmaydi.")


def task04():
    """Tasvirni kesish va kichraytirishda K ning o'zgarishi
    Usul: kesishda bosh nuqtadan (x0, y0) ayriladi; s marta masshtablashda K ning birinchi ikki qatori s ga ko'paytiriladi."""
    K = Kmat(1000, 960, 540)
    Kc = K.copy()
    Kc[0, 2] -= 200
    Kc[1, 2] -= 100
    Ks = np.diag([0.5, 0.5, 1]) @ Kc
    print("(a) kesilgandan keyin K =\n", Kc)
    print("(b) 2 marta kichraytirilgandan keyin K =\n", Ks)
    print(f"(c) formula: ((1100-200)/2, (600-100)/2) = ({(1100 - 200) / 2:.1f}, {(600 - 100) / 2:.1f})")
    X = np.linalg.inv(K) @ np.array([1100, 600, 1.0]) * 8.0          # shu pikselga tushadigan 3D nuqta (Z = 8)
    p_new = proj(Ks, np.eye(3), np.zeros(3), X)[0]
    print(f"    tekshiruv: X = {X} yangi K bilan -> ({p_new[0]:.3f}, {p_new[1]:.3f})")
    xulosa("3D nuqtani yangi K bilan proyeksiyalash formula bilan bir xil pikselni beradi — K to'g'ri yangilangan.")


def task05():
    """Pikseldan nurga (back-projection)
    Usul: nur d = K⁻¹(u, v, 1)ᵀ; nuqta X = Z·d; yer tekisligi y = h bilan kesishma: s = h / d_y."""
    K = Kmat(1000, 960, 540)
    d = np.linalg.inv(K) @ np.array([1260, 840, 1.0])
    print(f"nur yo'nalishi d = {d} (birlik vektor: {d / np.linalg.norm(d)})")
    X = 12 * d
    print(f"Z = 12 m da nuqta X = {X} m, kameragacha masofa {np.linalg.norm(X):.3f} m")
    s = 1.5 / d[1]
    G = s * d
    print(f"yer (y = 1.5 m) bilan kesishma: s = {s:.3f} -> {G} m; oldinga {G[2]:.2f} m, o'ngga {G[0]:.2f} m, "
          f"nur uzunligi {np.linalg.norm(G):.3f} m")
    xulosa("bitta piksel faqat nurni beradi; chuqurlik yoki yer tekisligi kabi qo'shimcha shart bo'lsagina 3D nuqta topiladi.")


def task06():
    """Radial distorsiya: nuqtani buzish va tiklash
    Usul: x_d = x(1 + k1 r² + k2 r⁴); cv2.projectPoints bilan solishtirish; cv2.undistortPoints bilan teskari tiklash."""
    K = Kmat(600, 320, 240)
    dist = np.array([-0.3, 0.1, 0, 0, 0.0])
    x, y = 0.4, 0.3
    r2 = x * x + y * y
    c = 1 + dist[0] * r2 + dist[1] * r2 ** 2
    qol = np.array([600 * x * c + 320, 600 * y * c + 240])
    cvp = cv2.projectPoints(np.array([[x, y, 1.0]]), np.zeros(3), np.zeros(3), K, dist)[0].ravel()
    print(f"(a) r² = {r2:.4f}, koeffitsiyent = {c:.5f}")
    print(f"    qo'lda: ({qol[0]:.4f}, {qol[1]:.4f});  cv2.projectPoints: ({cvp[0]:.4f}, {cvp[1]:.4f}); "
          f"farq {np.abs(qol - cvp).max():.2e} px")
    print(f"    distorsiyasiz piksel ({600 * x + 320:.1f}, {600 * y + 240:.1f}) — siljish "
          f"{np.linalg.norm(qol - [600 * x + 320, 600 * y + 240]):.2f} px markaz tomonga (k1 < 0: bochkasimon)")
    und = cv2.undistortPoints(cvp.reshape(1, 1, 2), K, dist).ravel()
    print(f"(b) undistortPoints -> ({und[0]:.6f}, {und[1]:.6f}); xato {np.linalg.norm(und - [x, y]):.2e} "
          f"(normallangan), ≈ {np.linalg.norm(und - [x, y]) * 600:.2e} px")
    xulosa("teskari almashtirishning yopiq formulasi yo'q — OpenCV uni iteratsiya bilan yechadi, xato amalda nolga teng.")


def task07():
    """Yo'qolish nuqtasi (vanishing point)
    Usul: v = K·R·d (bir jinsli); uchinchi koordinata 0 bo'lsa nuqta cheksizlikda."""
    a = math.radians(-10)
    R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    for nom, d in (("d1 = (0,0,1) yo'l bo'ylab", [0, 0, 1.0]), ("d2 = (1,0,0) ko'ndalang", [1.0, 0, 0])):
        v = K800 @ R @ np.array(d)
        if abs(v[2]) < 1e-9:
            print(f"{nom}: v = {v} -> uchinchi koordinata 0, nuqta CHEKSIZLIKDA")
        else:
            print(f"{nom}: v = {v} -> piksel ({v[0] / v[2]:.2f}, {v[1] / v[2]:.2f})")
    print(f"  tekshiruv: 240 + 800·tan(10°) = {240 + 800 * math.tan(math.radians(10)):.2f}")
    xulosa("d2 tasvir tekisligiga parallel (optik o'qqa tik), shuning uchun uning yo'qolish nuqtasi chekli emas. "
           "d1 ning yo'qolish nuqtasi bosh nuqtadan 800·tan10° ≈ 141 px ga siljigan — gorizont chizig'i shu yerdan o'tadi.")


def task08():
    """Bir jinsli koordinatalar: chiziqlar kesishishi
    Usul: chiziq l = p × q, kesishma x = l1 × l2, so'ng uchinchi koordinataga bo'lish."""
    h = lambda p: np.array([p[0], p[1], 1.0])
    l1 = np.cross(h((100, 700)), h((500, 300)))
    l2 = np.cross(h((1180, 700)), h((780, 300)))
    x = np.cross(l1, l2)
    print(f"l1 = {l1}  (x + y = 800)\nl2 = {l2}  (y = x - 480)\nkesishma (bir jinsli) = {x}")
    print(f"yo'qolish nuqtasi = ({x[0] / x[2]:.1f}, {x[1] / x[2]:.1f})")
    xulosa("ikki yo'l chizig'i (640, 160) da kesishadi — bu yo'l yo'nalishining yo'qolish nuqtasi, gorizont shu balandlikda.")


def task09():
    """Rodrigues formulasi: aylanish vektori va matritsa
    Usul: θ = ‖r‖, k = r/θ, R = I + sinθ·[k]× + (1−cosθ)·[k]×²; cv2.Rodrigues bilan solishtirish."""
    r = np.array([0.1, -0.2, 0.3])
    th = np.linalg.norm(r)
    k = r / th
    Kx = skew(k)
    R = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx
    Rcv = rodrigues(r)
    print(f"(a) θ = {th:.5f} rad = {math.degrees(th):.3f}°, o'q k = {k}")
    print("(b) R (qo'lda) =\n", R, f"\n    cv2.Rodrigues bilan farq = {np.abs(R - Rcv).max():.2e}")
    print(f"(c) ‖RᵀR − I‖ = {np.abs(R.T @ R - np.eye(3)).max():.2e}, det R = {np.linalg.det(R):.6f}")
    xulosa("qo'lda hisoblangan matritsa OpenCV natijasi bilan mos; R ortogonal va det = 1, ya'ni haqiqiy aylanish.")


def task10():
    """Ortografik va perspektiv proyeksiya farqi
    Usul: perspektiv h = f·H/Z; ortografik h = s·H, s = f/Z0 (Z ga bog'liq emas)."""
    f, H, Z0 = 1000.0, 1.0, 10.0
    rows = []
    for Z in (5, 10, 20, 40):
        hp, ho = f * H / Z, f / Z0 * H
        rows.append([Z, hp, ho, ho - hp, (ho - hp) / hp * 100])
    jadval(["Z (m)", "perspektiv (px)", "ortografik (px)", "farq (px)", "farq (%)"], rows)
    xulosa("perspektivda balandlik 1/Z bo'yicha kamayadi, ortografik model esa uni o'zgarmas (100 px) deb oladi; "
           "ular faqat Z = Z0 = 10 m da mos keladi. Ortografik yaqinlashuv chuqurlik o'zgarishi Z0 ga nisbatan kichik bo'lsagina yaroqli.")


# ===========================================================================
# 11–20: kamerani kalibrlash
# ===========================================================================
_FLAGS11 = cv2.CALIB_FIX_K3


def task11():
    """Sintetik shaxmat taxtasi va kalibrlash
    Usul: 9×6 taxta burchaklari 12 ta tasodifiy pozada proyeksiyalanadi (+0.3 px shovqin), cv2.calibrateCamera (CALIB_FIX_K3) K ni tiklaydi."""
    K, d, objs, imgs = sintetik_kalibrlash()
    rms, Ke, de, _, _ = cv2.calibrateCamera(objs, imgs, (640, 480), None, None, flags=_FLAGS11)
    print(f"RMS qayta proyeksiya xatosi = {rms:.4f} px (shovqin 0.3 px)")
    rows = [[n, h, b, abs(b - h) / abs(h) * 100] for n, h, b in
            (("fx", K[0, 0], Ke[0, 0]), ("fy", K[1, 1], Ke[1, 1]), ("cx", K[0, 2], Ke[0, 2]),
             ("cy", K[1, 2], Ke[1, 2]), ("k1", d[0], de.ravel()[0]), ("k2", d[1], de.ravel()[1]))]
    jadval(["parametr", "haqiqiy", "topilgan", "nisbiy xato (%)"], rows, fmt="{:.4f}")
    xulosa(f"fokus va bosh nuqta {max(r[3] for r in rows[:4]):.2f}% dan oshmaydigan xato bilan tiklanadi; distorsiya "
           f"koeffitsiyentlari yomonroq aniqlanadi (k1: {rows[4][3]:.1f}%, k2: {rows[5][3]:.1f}%), chunki ularning ta'siri "
           "faqat kadr chetlarida seziladi va k1 bilan k2 o'zaro bog'langan.")


def task12():
    """Haqiqiy rasmlar bilan kalibrlash va rasmlar soni ta'siri
    Usul: OpenCV left*.jpg rasmlaridan 4, 7, 10, 13 tasi bilan findChessboardCorners + cornerSubPix + calibrateCamera."""
    rows = []
    for n in (4, 7, 10, 13):
        rms, K, d, _, _, top, _ = kalibrla_shaxmat(n)
        rows.append([n, len(top), K[0, 0], K[1, 1], K[0, 2], K[1, 2], d.ravel()[0], rms])
    jadval(["rasm", "burchak topilgan", "fx", "fy", "cx", "cy", "k1", "RMS (px)"], rows, fmt="{:.3f}")
    f = [r[2] for r in rows]
    xulosa(f"4 ta rasmdan 13 tagacha fx atigi {abs(f[-1] - f[0]) / f[-1] * 100:.2f}% ga o'zgaradi ({f[0]:.1f} -> {f[-1]:.1f} px), "
           f"bosh nuqta esa {abs(rows[-1][4] - rows[0][4]):.1f} px ga suriladi — u fokusga qaraganda yomonroq aniqlanadi. "
           f"RMS {rows[0][7]:.2f} dan {rows[-1][7]:.2f} px gacha kamayadi. Turli burchakdan olingan 10 va undan ko'p rasm "
           "ishonchli baho beradi.")


def _homografiya_poza(K, rv, t):
    R = rodrigues(rv)
    return K @ np.column_stack([R[:, 0], R[:, 1], np.asarray(t, float)])


def task13():
    """Zhang usuli: bitta gomografiyadan cheklovlar
    Usul: H = K[r1 r2 t]; ω = K⁻ᵀK⁻¹; r1 ⟂ r2 va ‖r1‖ = ‖r2‖ dan h1ᵀωh2 = 0, h1ᵀωh1 = h2ᵀωh2."""
    H = _homografiya_poza(K800, (0.2, -0.3, 0.1), (0.1, 0.2, 3))
    print("(a) H =\n", H)
    Ki = np.linalg.inv(K800)
    w = Ki.T @ Ki
    h1, h2 = H[:, 0], H[:, 1]
    print(f"(b) h1ᵀ ω h2 = {h1 @ w @ h2:.3e}  (0 bo'lishi kerak)")
    print(f"    h1ᵀ ω h1 = {h1 @ w @ h1:.6f},  h2ᵀ ω h2 = {h2 @ w @ h2:.6f},  farq = {h1 @ w @ h1 - h2 @ w @ h2:.3e}")
    xulosa("har bir gomografiya ω ga ikkita chiziqli cheklov beradi; ω ning 5 ta (qiyshiqliksiz 4 ta) noma'lumi "
           "uchun kamida 3 ta (2 ta) rasm kerak.")


def task14():
    """Zhang usuli: K ni yopiq ko'rinishda topish
    Usul: 3 ta gomografiyadan V·b = 0 tizimi (har biridan 2 tenglama), SVD bilan b = (B11,B12,B22,B13,B23,B33), so'ng Zhang (2000) B ilova formulalari."""
    pozalar = [((0.2, -0.3, 0.1), (0.1, 0.2, 3)), ((-0.35, 0.15, -0.2), (-0.2, 0.1, 3.5)),
               ((0.1, 0.4, 0.3), (0.15, -0.25, 2.8))]

    def v(H, i, j):
        a, b = H[:, i], H[:, j]
        return np.array([a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[1] * b[1],
                         a[2] * b[0] + a[0] * b[2], a[2] * b[1] + a[1] * b[2], a[2] * b[2]])
    V = []
    for rv, t in pozalar:
        H = _homografiya_poza(K800, rv, t)
        H = H / H[2, 2]
        V += [v(H, 0, 1), v(H, 0, 0) - v(H, 1, 1)]
    V = np.array(V)
    b = np.linalg.svd(V)[2][-1]
    if b[0] < 0:
        b = -b
    B11, B12, B22, B13, B23, B33 = b
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12 ** 2)
    lam = B33 - (B13 ** 2 + v0 * (B12 * B13 - B11 * B23)) / B11
    alpha = math.sqrt(lam / B11)
    beta = math.sqrt(lam * B11 / (B11 * B22 - B12 ** 2))
    gamma = -B12 * alpha ** 2 * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha ** 2 / lam
    Ke = np.array([[alpha, gamma, u0], [0, beta, v0], [0, 0, 1]])
    print(f"V o'lchami {V.shape}, eng kichik singulyar son {np.linalg.svd(V)[1][-1]:.2e}")
    print("tiklangan K =\n", Ke)
    print(f"haqiqiy K bilan eng katta farq = {np.abs(Ke - K800).max():.2e}")
    xulosa("shovqinsiz ma'lumotda yopiq yechim K ni aniq tiklaydi. Amalda bu yechim boshlang'ich taxmin bo'lib, "
           "so'ng qayta proyeksiya xatosi chiziqsiz optimallashtiriladi.")


def task15():
    """Qayta proyeksiya xatosini qo'lda hisoblash
    Usul: har rasm uchun cv2.projectPoints -> RMS_i = sqrt(Σ‖x − x̂‖² / N); umumiy RMS = sqrt(barcha kvadratlar yig'indisi / barcha nuqtalar)."""
    _, _, objs, imgs = sintetik_kalibrlash()
    rms, K, d, rv, tv = cv2.calibrateCamera(objs, imgs, (640, 480), None, None, flags=_FLAGS11)
    rows, jami, n = [], 0.0, 0
    for i in range(len(objs)):
        p, _ = cv2.projectPoints(objs[i], rv[i], tv[i], K, d)
        e2 = ((p.reshape(-1, 2) - imgs[i].reshape(-1, 2)) ** 2).sum(1)
        rows.append([i + 1, math.sqrt(e2.mean()), math.sqrt(e2.max())])
        jami += e2.sum()
        n += len(e2)
    jadval(["rasm", "RMS (px)", "eng katta xato (px)"], rows, fmt="{:.4f}")
    q = math.sqrt(jami / n)
    print(f"qo'lda umumiy RMS = {q:.6f} px;  calibrateCamera qaytargani = {rms:.6f} px;  farq = {abs(q - rms):.2e}")
    xulosa("OpenCV RMS ni nuqtalar bo'yicha (x va y birgalikda) o'rtachalaydi; qiymat qo'shilgan shovqin "
           "(0.3 px har o'qda -> ≈0.42 px) ga yaqin, demak model ma'lumotga to'g'ri moslashgan.")


def task16():
    """Distorsiyani tuzatish xaritasi (remap)
    Usul: getOptimalNewCameraMatrix (alpha = 0 va 1) -> initUndistortRectifyMap -> remap; yaroqli soha (ROI) solishtiriladi."""
    rms, K, d, _, _, top, (w, h) = kalibrla_shaxmat()
    img = imread(shaxmat()[0])
    out = [img]
    for alpha in (0, 1):
        Kn, roi = cv2.getOptimalNewCameraMatrix(K, d, (w, h), alpha, (w, h))
        m1, m2 = cv2.initUndistortRectifyMap(K, d, None, Kn, (w, h), cv2.CV_16SC2)
        u = cv2.remap(img, m1, m2, cv2.INTER_LINEAR)
        x, y, rw, rh = roi
        print(f"alpha = {alpha}: yangi fx = {Kn[0, 0]:.1f}, ROI = x {x}, y {y}, {rw}×{rh} px "
              f"({rw * rh / (w * h) * 100:.1f}% maydon)")
        cv2.rectangle(u, (x, y), (x + rw, y + rh), (0, 200, 0), 2)
        cv2.putText(u, f"alpha={alpha}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        out.append(u)
    cv2.putText(out[0], "asl", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    save_img(np.hstack(out))
    xulosa("alpha = 0 da faqat yaroqli piksellar qoladi (qora hoshiya yo'q, lekin chetlar kesiladi); alpha = 1 da "
           "asl rasmning hamma pikseli saqlanadi, chetlarda qora sohalar paydo bo'ladi.")


def task17():
    """Taxta pozasi: solvePnP va kamera markazi
    Usul: 1-rasm burchaklari + 3D taxta nuqtalari (katak 25 mm) -> cv2.solvePnP; C = −Rᵀt; o'qlar drawFrameAxes bilan chiziladi."""
    rms, K, d, _, _, top, _ = kalibrla_shaxmat()
    nom, c = top[0]
    obj = taxta_nuqtalari(katak=25.0)
    ok, rv, tv = cv2.solvePnP(obj, c, K, d)
    R = rodrigues(rv)
    C = (-R.T @ tv).ravel()
    p, _ = cv2.projectPoints(obj, rv, tv, K, d)
    err = np.sqrt(((p.reshape(-1, 2) - c.reshape(-1, 2)) ** 2).sum(1).mean())
    print(f"rasm: {nom};  rvec = {rv.ravel()},  tvec = {tv.ravel()} mm")
    print(f"kamera markazi C = {C} mm (taxta koordinatalarida)")
    print(f"kameradan taxta boshigacha masofa ‖t‖ = {np.linalg.norm(tv):.1f} mm; taxta markazigacha "
          f"{np.linalg.norm(C - obj.mean(0)):.1f} mm;  qayta proyeksiya RMS = {err:.3f} px")
    img = imread(shaxmat()[0])
    cv2.drawChessboardCorners(img, (9, 6), c, True)
    cv2.drawFrameAxes(img, K, d, rv, tv, 75, 3)
    save_img(img)
    xulosa("katak o'lchami millimetrda berilgani uchun poza ham millimetrda chiqadi: kamera taxtadan taxminan "
           f"{np.linalg.norm(tv) / 10:.0f} sm uzoqlikda. Katak o'lchami noto'g'ri bo'lsa, masofa ham shu nisbatda xato bo'ladi.")


def task18():
    """Kalibrlash xatosining chuqurlik o'lchashga ta'siri
    Usul: Z = f·H/h; f dagi nisbiy xato Z ga aynan shu nisbatda o'tadi."""
    f, H, h = 1000.0, 1.7, 170.0
    Z = f * H / h
    print(f"haqiqiy masofa Z = {Z:.2f} m")
    rows = [[f"{e:+d}%", f * (1 + e / 100), f * (1 + e / 100) * H / h, f * (1 + e / 100) * H / h - Z, e]
            for e in (-5, -3, -1, 1, 3, 5)]
    jadval(["f xatosi", "f (px)", "Z (m)", "ΔZ (m)", "ΔZ (%)"], rows)
    xulosa("f dagi 3% xato masofada ham 3% (0.30 m) xato beradi — bog'lanish chiziqli. Tezlik o'lchashda ham "
           "xuddi shu nisbiy xato paydo bo'ladi, shuning uchun kalibrlash aniqligi bevosita metrik aniqlikni belgilaydi.")


def task19():
    """Kamera ichki parametrlari va piksel aspekti
    Usul: to'liq kalibrlashdan fx/fy, bosh nuqtaning (W/2, H/2) dan siljishi va DFOV = 2·atan(√((W/2fx)² + (H/2fy)²))."""
    rms, K, d, _, _, _, (w, h) = kalibrla_shaxmat()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    dx, dy = cx - w / 2, cy - h / 2
    print(f"fx = {fx:.2f}, fy = {fy:.2f}, fx/fy = {fx / fy:.5f}")
    print(f"bosh nuqta ({cx:.2f}, {cy:.2f}); markazdan siljish ({dx:+.2f}, {dy:+.2f}) px = "
          f"({dx / w * 100:+.2f}%, {dy / h * 100:+.2f}%)")
    dfov = 2 * math.degrees(math.atan(math.hypot(w / 2 / fx, h / 2 / fy)))
    hfov = 2 * math.degrees(math.atan(w / 2 / fx))
    vfov = 2 * math.degrees(math.atan(h / 2 / fy))
    print(f"HFOV = {hfov:.2f}°, VFOV = {vfov:.2f}°, diagonal FOV = {dfov:.2f}°")
    xulosa("fx/fy ≈ 1 — piksellar deyarli kvadrat; bosh nuqta tasvir markazidan bir necha foizga siljigan, "
           "bu real kameralar uchun odatiy hol.")


def task20():
    """Ikki xil o'lchamli rasmlarda bir kamera
    Usul: markazdan kesish (y0 = (3000−2250)/2) bosh nuqtani suradi, so'ng s = 1920/4000 masshtab K ni ko'paytiradi."""
    K = Kmat(3200, 2000, 1500)
    y0 = (3000 - 2250) // 2
    Kc = K.copy()
    Kc[1, 2] -= y0
    s = 1920 / 4000
    Kv = np.diag([s, s, 1]) @ Kc
    print(f"kesish: y0 = {y0} px -> c = ({Kc[0, 2]:.0f}, {Kc[1, 2]:.0f});  masshtab s = {s}")
    print("video uchun K =\n", Kv)
    print(f"HFOV: foto {2 * math.degrees(math.atan(2000 / 3200)):.2f}°, video "
          f"{2 * math.degrees(math.atan(960 / Kv[0, 0])):.2f}° (bir xil); VFOV: foto "
          f"{2 * math.degrees(math.atan(1500 / 3200)):.2f}°, video {2 * math.degrees(math.atan(540 / Kv[1, 1])):.2f}°")
    xulosa("video rejimida f = 1536 px, c = (960, 540). Gorizontal ko'rish burchagi saqlanadi, vertikali kesish "
           "hisobiga torayadi — foto uchun topilgan K ni videoga to'g'ridan-to'g'ri qo'llab bo'lmaydi.")


# ===========================================================================
# 21–30: xususiyat nuqtalari, gomografiya, epipolyar geometriya
# ===========================================================================
def task21():
    """Harris javobini qo'lda hisoblash
    Usul: R = det M − k·(tr M)², k = 0.05; xos qiymatlar bilan birga talqin qilinadi."""
    Ms = {"M1": [[50, 0], [0, 48]], "M2": [[60, 0], [0, 1]], "M3": [[1, 0.2], [0.2, 1.5]]}
    rows = []
    for nom, M in Ms.items():
        M = np.array(M, float)
        R = np.linalg.det(M) - 0.05 * np.trace(M) ** 2
        l1, l2 = sorted(np.linalg.eigvalsh(M), reverse=True)
        tur = "burchak" if R > 100 else "chekka" if R < 0 else "tekis soha"
        rows.append([nom, l1, l2, R, tur])
    jadval(["tenzor", "λ1", "λ2", "R", "talqin"], rows)
    xulosa("ikkala xos qiymat katta -> R katta musbat (burchak); bittasi katta -> R manfiy (chekka); "
           "ikkalasi kichik -> |R| kichik (tekis soha).")


def _sceaux_kulrang(i, kenglik):
    yollar, K = sceaux()
    img = imread(yollar[i], cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"XATO: {yollar[i].name} o'qilmadi.")
    kich, s = kichrayt(img, kenglik)
    Ks = np.diag([s, s, 1]) @ K
    return kich, Ks


def task22():
    """SIFT nuqtalari: haqiqiy rasmda masshtab ta'siri
    Usul: Sceaux 1-rasmi 2000/1000/500 px kenglikda; cv2.SIFT_create().detect -> nuqtalar soni va o'rtacha kp.size."""
    s = sift()
    rows = []
    for w in (2000, 1000, 500):
        g, _ = _sceaux_kulrang(0, w)
        kp = s.detect(g, None)
        sizes = np.array([k.size for k in kp])
        rows.append([f"{g.shape[1]}×{g.shape[0]}", len(kp), sizes.mean(), np.median(sizes),
                     len(kp) / (g.shape[0] * g.shape[1]) * 1e4])
    jadval(["o'lcham", "nuqtalar", "o'rtacha size (px)", "median size", "10⁴ px ga nuqta"], rows, fmt="{:.2f}")
    xulosa(f"rasm kichrayganda mayda detallar yo'qoladi va nuqtalar soni kamayadi ({rows[0][1]} -> {rows[-1][1]}), lekin "
           "maydon birligiga to'g'ri keladigan zichlik ortadi. O'rtacha masshtab pikselda deyarli o'zgarmaydi, chunki "
           "SIFT har o'lchamda o'z masshtab fazosini quradi — kichik rasmdagi nuqtalar asl sahnaning yirikroq tuzilmalariga mos keladi.")


def task23():
    """Lowe nisbat testi: chegaraning ta'siri
    Usul: Sceaux 1–2 rasmlari (1000 px), SIFT + knnMatch(k=2); har chegara uchun mosliklar va findFundamentalMat (RANSAC, 1 px) inlier ulushi."""
    g1, _ = _sceaux_kulrang(0, 1000)
    g2, _ = _sceaux_kulrang(1, 1000)
    _, _, (n1, n2), juft = sift_juftlik(g1, g2, 1.0)
    print(f"SIFT nuqtalari: {n1} va {n2}; knn juftliklar: {len(juft)}")
    rows = []
    for thr in (0.6, 0.7, 0.8, 0.9):
        sel = [(a, b) for a, b, r in juft if r < thr]
        p1, p2 = np.float64([a for a, _ in sel]), np.float64([b for _, b in sel])
        F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 1.0, 0.999)
        inl = int(mask.sum()) if mask is not None else 0
        rows.append([thr, len(sel), inl, inl / max(len(sel), 1) * 100])
    jadval(["nisbat chegarasi", "mosliklar", "F-inlier", "inlier ulushi (%)"], rows)
    xulosa("chegara oshgan sari mosliklar ko'payadi, lekin ular orasida noto'g'rilari ham ortadi (inlier ulushi tushadi). "
           "0.7–0.8 — son va sifat orasidagi odatiy muvozanat.")


def task24():
    """RANSAC iteratsiyalar soni
    Usul: N = log(1 − p) / log(1 − wˢ), yuqoriga yaxlitlanadi."""
    rows = []
    for p in (0.99, 0.999):
        for w in (0.3, 0.5, 0.7):
            rows.append([p, w] + [math.ceil(math.log(1 - p) / math.log(1 - w ** s)) for s in (4, 5, 8)])
    jadval(["p", "w (inlier ulushi)", "s=4 (gomografiya)", "s=5 (E)", "s=8 (F)"], rows)
    xulosa("iteratsiyalar soni tanlanma o'lchami s bo'yicha eksponensial o'sadi: w = 0.3 da 8 nuqtali F uchun "
           "~70 ming, 5 nuqtali E uchun ~1.9 ming iteratsiya kerak — shuning uchun minimal yechuvchilar afzal.")


def task25():
    """DLT bilan gomografiya (qo'lda)
    Usul: har juftdan 2 qator (A·h = 0), SVD ning oxirgi o'ng vektori -> H, H33 = 1 ga normallash; cv2.getPerspectiveTransform bilan solishtirish."""
    src = np.float64([[0, 0], [1, 0], [1, 1], [0, 1]])
    dst = np.float64([[10, 20], [110, 25], [105, 130], [5, 120]])
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    H /= H[2, 2]
    Hcv = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    print("H (DLT) =\n", H, f"\ncv2.getPerspectiveTransform bilan farq = {np.abs(H - Hcv).max():.2e}")
    q = H @ np.array([0.5, 0.5, 1])
    print(f"(0.5, 0.5) -> ({q[0] / q[2]:.3f}, {q[1] / q[2]:.3f});  to'rt burchakning o'rtachasi "
          f"({dst[:, 0].mean():.1f}, {dst[:, 1].mean():.1f})")
    xulosa("kvadrat markazi to'rtburchak diagonallari kesishgan nuqtaga o'tadi; u burchaklarning oddiy o'rtachasidan "
           "farq qiladi, chunki proyektiv almashtirish o'rta nuqtalarni saqlamaydi.")


def _sahna26(n=50, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(4, 10, n)])
    R, t = rodrigues((0, 0.1, 0)), np.array([-1, 0, 0.1])
    return X, R, t, proj(K800, np.eye(3), np.zeros(3), X), proj(K800, R, t, X)


def _sakkiz_nuqta(x1, x2):
    def norm(p):
        c = p.mean(0)
        s = math.sqrt(2) / np.linalg.norm(p - c, axis=1).mean()
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return (T @ np.column_stack([p, np.ones(len(p))]).T).T, T
    a, T1 = norm(x1)
    b, T2 = norm(x2)
    A = np.column_stack([b[:, 0] * a[:, 0], b[:, 0] * a[:, 1], b[:, 0], b[:, 1] * a[:, 0], b[:, 1] * a[:, 1],
                         b[:, 1], a[:, 0], a[:, 1], np.ones(len(a))])
    F = np.linalg.svd(A)[2][-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(F)
    F = U @ np.diag([S[0], S[1], 0]) @ Vt                         # rank 2 ni majburlash
    F = T2.T @ F @ T1
    return F / np.linalg.norm(F)


def task26():
    """Normallangan 8 nuqta algoritmi (F)
    Usul: Hartley normallashtirishi (markaz 0, o'rtacha masofa √2) -> A·f = 0 (SVD) -> rank 2 -> denormallash; qoldiq x2ᵀFx1."""
    X, R, t, x1, x2 = _sahna26()
    F = _sakkiz_nuqta(x1, x2)
    h1 = np.column_stack([x1, np.ones(len(x1))])
    h2 = np.column_stack([x2, np.ones(len(x2))])
    alg = np.abs(np.einsum("ij,jk,ik->i", h2, F, h1))
    l2 = (F @ h1.T).T
    dist = np.abs((h2 * l2).sum(1)) / np.hypot(l2[:, 0], l2[:, 1])
    print("F (‖F‖ = 1) =\n", F)
    print(f"singulyar sonlar: {np.linalg.svd(F)[1]},  rank = {np.linalg.matrix_rank(F, 1e-10)}")
    print(f"|x2ᵀ F x1|: o'rtacha {alg.mean():.2e}, eng katta {alg.max():.2e}")
    print(f"epipolyar chiziqqacha masofa: o'rtacha {dist.mean():.2e} px, eng katta {dist.max():.2e} px")
    Ft = np.linalg.inv(K800).T @ skew(t) @ R @ np.linalg.inv(K800)
    Ft /= np.linalg.norm(Ft)
    print(f"haqiqiy F bilan farq (ishoragacha) = {min(np.abs(F - Ft).max(), np.abs(F + Ft).max()):.2e}")
    xulosa("shovqinsiz mosliklarda 8 nuqta algoritmi F ni mashina aniqligida tiklaydi. Normallashtirish A matritsani "
           "yaxshi shartlangan qiladi — usiz piksel koordinatalaridagi shovqin natijani keskin yomonlashtiradi.")


_R27, _T27 = (0.05, -0.2, 0.02), np.array([1, 0.1, 0.2])


def task27():
    """Essential matritsa: R, t dan va aksincha
    Usul: E = [t]× R; SVD E = U·diag(σ,σ,0)·Vᵀ; nomzodlar R = U·W·Vᵀ yoki U·Wᵀ·Vᵀ, t = ±u3."""
    R = rodrigues(_R27)
    E = skew(_T27) @ R
    U, S, Vt = np.linalg.svd(E)
    print("(a) E =\n", E, f"\n    singulyar qiymatlar = {S}  (σ = ‖t‖ = {np.linalg.norm(_T27):.6f})")
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    tn = _T27 / np.linalg.norm(_T27)
    rows = []
    for i, (Rc, tc) in enumerate([(U @ W @ Vt, U[:, 2]), (U @ W @ Vt, -U[:, 2]),
                                  (U @ W.T @ Vt, U[:, 2]), (U @ W.T @ Vt, -U[:, 2])], 1):
        er = rot_err_deg(R, Rc)
        et = math.degrees(math.acos(np.clip(tc @ tn, -1, 1)))
        rows.append([i, er, et, "HAQIQIY" if er < 1e-4 and et < 1e-4 else ""])
    print("(b) to'rtta nomzod:")
    jadval(["nomzod", "aylanish xatosi (°)", "t yo'nalishi xatosi (°)", ""], rows, fmt="{:.4f}")
    xulosa("to'rt nomzoddan faqat bittasi haqiqiy (R, t) ga mos keladi; t faqat yo'nalishgacha (masshtabsiz) tiklanadi. "
           "Amalda to'g'risi nuqtalar ikkala kamera oldida bo'lishi (cheirality) sharti bilan tanlanadi.")


def task28():
    """Epipolyar shart va chiziq masofasi
    Usul: F = K⁻ᵀ E K⁻¹; l2 = F·x1; masofa = |x2ᵀ l2| / √(a² + b²)."""
    R = rodrigues(_R27)
    Ki = np.linalg.inv(K800)
    F = Ki.T @ skew(_T27) @ R @ Ki
    X = np.array([[0.3, -0.2, 5.0]])
    x1 = np.append(proj(K800, np.eye(3), np.zeros(3), X)[0], 1)
    x2 = np.append(proj(K800, R, _T27, X)[0], 1)
    print(f"x1 = ({x1[0]:.3f}, {x1[1]:.3f}),  x2 = ({x2[0]:.3f}, {x2[1]:.3f})")
    print(f"x2ᵀ F x1 = {x2 @ F @ x1:.3e}  (0 bo'lishi kerak)")
    l = F @ x1
    x2s = x2 + [0, 3, 0]
    d = abs(x2s @ l) / math.hypot(l[0], l[1])
    ang = math.degrees(math.atan(-l[0] / l[1]))
    print(f"epipolyar chiziq l2 = {l / math.hypot(l[0], l[1])} (og'ishi {ang:.2f}°)")
    print(f"x2 ni 3 px vertikal surgandan keyin chiziqqacha masofa = {d:.4f} px")
    xulosa("to'g'ri moslik epipolyar chiziq ustida yotadi; 3 px vertikal siljish deyarli shu qadar masofa beradi, "
           "chunki chiziq gorizontalga yaqin (masofa = 3·|cos(og'ish)|).")


_R29, _T29 = (0, -0.15, 0), np.array([-0.8, 0, 0])


def _kameralar29():
    R = rodrigues(_R29)
    P1 = K800 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K800 @ np.hstack([R, _T29.reshape(3, 1)])
    return R, P1, P2


def task29():
    """DLT triangulyatsiya (qo'lda)
    Usul: har ko'rinishdan 2 tenglama (u·P₃ − P₁, v·P₃ − P₂), 4×4 tizim SVD bilan yechiladi; cv2.triangulatePoints bilan solishtirish."""
    R, P1, P2 = _kameralar29()
    X = np.array([0.4, 0.1, 6.0])
    rng = np.random.default_rng(0)
    x1 = proj(K800, np.eye(3), np.zeros(3), X)[0] + rng.normal(0, 0.5, 2)
    x2 = proj(K800, R, _T29, X)[0] + rng.normal(0, 0.5, 2)
    Xd = triang_dlt(P1, P2, x1, x2)
    Xc = cv2.triangulatePoints(P1, P2, x1.reshape(2, 1), x2.reshape(2, 1)).ravel()
    Xc = Xc[:3] / Xc[3]
    print(f"shovqinli piksellar: x1 = {x1}, x2 = {x2}")
    print(f"DLT (qo'lda)          = {Xd},  xato {np.linalg.norm(Xd - X):.4f} m")
    print(f"cv2.triangulatePoints = {Xc},  xato {np.linalg.norm(Xc - X):.4f} m")
    print(f"ikki usul farqi = {np.linalg.norm(Xd - Xc):.2e} m;  xatoning Z bo'yicha qismi {abs(Xd[2] - X[2]):.4f} m")
    xulosa("0.5 px shovqin 6 m masofada santimetrlar tartibidagi xato beradi va u asosan chuqurlik (Z) bo'yicha "
           "yo'nalgan — nurlar kichik burchak ostida kesishgani uchun.")


def task30():
    """Stereo: disparitet va chuqurlik
    Usul: Z = f·B/d; xatoning tarqalishi σ_Z ≈ Z²·σ_d / (f·B)."""
    f, B, sd = 700.0, 0.12, 0.5
    rows = [[d, f * B / d, (f * B / d) ** 2 * sd / (f * B), (f * B / d) * sd / (f * B) * 100] for d in (5, 10, 20, 40, 80)]
    jadval(["d (px)", "Z (m)", "σ_Z (m)", "σ_Z / Z (%)"], rows)
    xulosa("chuqurlik xatosi masofa kvadratiga proporsional o'sadi: 2.1 m da ~1 sm, 16.8 m da ~1.7 m. "
           "Uzoq obyektlar uchun kattaroq baza yoki fokus kerak.")


# ===========================================================================
# 31–40: triangulyatsiya, PnP, bundle adjustment
# ===========================================================================
def task31():
    """Masshtab noaniqligini ko'rsatish
    Usul: nuqtalar va t bir vaqtda s = 2 ga ko'paytiriladi; ikkala kameradagi proyeksiyalar farqi hisoblanadi."""
    R, _, _ = _kameralar29()
    rng = np.random.default_rng(1)
    X = np.vstack([[0.4, 0.1, 6.0], np.column_stack([rng.uniform(-1, 1, 9), rng.uniform(-1, 1, 9), rng.uniform(4, 9, 9)])])
    s = 2.0
    d1 = np.abs(proj(K800, np.eye(3), np.zeros(3), X) - proj(K800, np.eye(3), np.zeros(3), s * X)).max()
    d2 = np.abs(proj(K800, R, _T29, X) - proj(K800, R, s * _T29, s * X)).max()
    print(f"1-kamera: proyeksiyalar farqi = {d1:.2e} px\n2-kamera: proyeksiyalar farqi = {d2:.2e} px")
    xulosa("sahna va baza bir xil marta kattalashtirilsa, tasvirlar o'zgarmaydi. Demak monokulyar SfM sahnani faqat "
           "masshtabgacha tiklaydi; metrik o'lcham uchun tashqi ma'lumot kerak (ma'lum masofa, stereo baza, GPS/IMU).")


def task32():
    """Cheirality: 4 yechimdan to'g'risini tanlash
    Usul: findEssentialMat -> decomposeEssentialMat (R1, R2, ±t) -> har nomzod uchun triangulyatsiya va ikkala kamerada Z > 0 nuqtalarni sanash; recoverPose bilan solishtirish."""
    X, R, t, x1, x2 = _sahna26()
    E, mask = essential_ishonchli(x1, x2, K800)
    if E is None:
        raise SystemExit("XATO: essential matritsa topilmadi.")
    R1, R2, tt = cv2.decomposeEssentialMat(E)
    P1 = K800 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    rows, eng = [], (-1, None)
    for i, (Rc, tc) in enumerate([(R1, tt), (R1, -tt), (R2, tt), (R2, -tt)], 1):
        P2 = K800 @ np.hstack([Rc, tc.reshape(3, 1)])
        Xh = cv2.triangulatePoints(P1, P2, x1.T, x2.T)
        Xc = (Xh[:3] / Xh[3]).T
        z2 = (Rc @ Xc.T + tc.reshape(3, 1))[2]
        n = int(((Xc[:, 2] > 0) & (z2 > 0)).sum())
        rows.append([i, n, rot_err_deg(R, Rc)])
        if n > eng[0]:
            eng = (n, (Rc, tc))
    jadval(["nomzod", "ikkala kamera oldidagi nuqtalar", "haqiqiy R dan farq (°)"], rows)
    n, Rr, tr, _ = cv2.recoverPose(E, x1, x2, K800)
    print(f"cv2.recoverPose: {n} nuqta; tanlangan nomzod bilan R farqi = {rot_err_deg(Rr, eng[1][0]):.2e}°")
    tn = t / np.linalg.norm(t)
    print(f"haqiqiy pozadan farq: aylanish {rot_err_deg(R, Rr):.2e}°, t yo'nalishi "
          f"{math.degrees(math.acos(np.clip(tr.ravel() @ tn, -1, 1))):.2e}°")
    xulosa("faqat bitta nomzodda barcha 50 nuqta ikkala kamera oldida turadi — recoverPose ham aynan shuni tanlaydi.")


def task33():
    """Parallaks burchagi va triangulyatsiya aniqligi
    Usul: yonma-yon ikki kamera (baza B), nuqta Z = 10 m da; parallaks = 2·atan(B/2Z); 0.5 px shovqin bilan 200 marta DLT."""
    f, Z = 800.0, 10.0
    K = Kmat(f, 320, 240)
    rng = np.random.default_rng(0)
    rows = []
    for B in (0.1, 0.5, 2.0):
        P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = K @ np.hstack([np.eye(3), np.array([[-B], [0], [0]])])
        X = np.array([B / 2, 0, Z])
        a, b = proj(K, np.eye(3), np.zeros(3), X)[0], proj(K, np.eye(3), [-B, 0, 0], X)[0]
        zs = np.array([triang_dlt(P1, P2, a + rng.normal(0, 0.5, 2), b + rng.normal(0, 0.5, 2))[2] for _ in range(200)])
        nazariy = Z ** 2 * 0.5 * math.sqrt(2) / (f * B)
        rows.append([B, math.degrees(2 * math.atan(B / 2 / Z)), f * B / Z, zs.std(), nazariy, np.median(zs)])
    jadval(["B (m)", "parallaks (°)", "disparitet (px)", "σ_Z o'lchangan (m)", "σ_Z nazariy (m)", "median Z (m)"], rows)
    xulosa("parallaks burchagi kichik bo'lsa (B = 0.1 m, 0.57°) chuqurlik amalda aniqlanmaydi: σ_Z metrlar tartibida. "
           "Baza 20 marta oshsa xato ham taxminan 20 marta kamayadi. SfM da juda yaqin kadrlar juftligi shuning uchun yaroqsiz.")


def task34():
    """Qayta proyeksiya xatosi va noto'g'ri moslik
    Usul: 20 nuqta, 3 tasining ikkinchi tasviri 30 px vertikal suriladi; triangulyatsiya -> qayta proyeksiya xatosi > 2 px bo'lganlar chiqarib tashlanadi."""
    R, P1, P2 = _kameralar29()
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.uniform(-1.5, 1.5, 20), rng.uniform(-1, 1, 20), rng.uniform(4, 9, 20)])
    x1, x2 = proj(K800, np.eye(3), np.zeros(3), X), proj(K800, R, _T29, X)
    buzilgan = sorted(rng.choice(20, 3, replace=False).tolist())
    x2[buzilgan, 1] += 30
    Xh = cv2.triangulatePoints(P1, P2, x1.T, x2.T)
    Xe = (Xh[:3] / Xh[3]).T
    e1 = np.linalg.norm(proj(K800, np.eye(3), np.zeros(3), Xe) - x1, axis=1)
    e2 = np.linalg.norm(proj(K800, R, _T29, Xe) - x2, axis=1)
    err = np.maximum(e1, e2)
    topilgan = np.where(err > 2)[0].tolist()
    jadval(["nuqta", "xato 1-tasvir (px)", "xato 2-tasvir (px)", "holat"],
           [[i, e1[i], e2[i], "CHIQARILDI" if err[i] > 2 else "ok"] for i in range(20)], fmt="{:.3f}")
    print(f"ataylab buzilganlar: {buzilgan};  aniqlanganlar: {topilgan};  mos keldi: {buzilgan == topilgan}")
    xulosa("vertikal siljishni triangulyatsiya 'yuta olmaydi' (baza gorizontal), shuning uchun xato ikki tasvirga "
           "taxminan 15 px dan bo'linadi va chegaradan ancha oshadi; to'g'ri mosliklarda xato nolga teng.")


def task35():
    """Rektifikatsiyalangan stereo: sintetik disparitet xaritasi
    Usul: tasodifiy tekstura, o'ng tasvir = chap tasvir 12 px chapga surilgan; cv2.StereoBM (numDisparities=32, blockSize=15); Z = f·B/d."""
    rng = np.random.default_rng(0)
    chap = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), dtype=np.uint8), (3, 3), 0)
    ong = np.roll(chap, -12, axis=1)
    bm = cv2.StereoBM_create(numDisparities=32, blockSize=15)
    disp = bm.compute(chap, ong).astype(np.float32) / 16
    mar = disp[70:170, 110:260]
    yar = mar[mar > 0]
    if yar.size == 0:
        raise SystemExit("XATO: StereoBM markaziy sohada yaroqli disparitet topmadi.")
    med = float(np.median(yar))
    print(f"markaziy sohada yaroqli piksellar {yar.size} / {mar.size}; median disparitet = {med:.3f} px (kutilgan 12)")
    print(f"chuqurlik Z = 500·0.1 / {med:.2f} = {500 * 0.1 / med:.3f} m (nazariy {500 * 0.1 / 12:.3f} m)")
    vis = cv2.applyColorMap(np.uint8(np.clip(disp, 0, 32) / 32 * 255), cv2.COLORMAP_JET)
    vis[disp <= 0] = 0
    save_img(np.hstack([cv2.cvtColor(chap, cv2.COLOR_GRAY2BGR), cv2.cvtColor(ong, cv2.COLOR_GRAY2BGR), vis]))
    xulosa("butun tasvir bir xil siljigani uchun disparitet hamma joyda 12 px — bu kameraga parallel tekislik. "
           "Chap chetdagi qora ustun — o'ng tasvirda mosi yo'q (numDisparities kengligidagi) soha.")


def task36():
    """Essential matritsadan F ga va epipollar
    Usul: F = K⁻ᵀEK⁻¹; e1 — F ning o'ng nol vektori, e2 — Fᵀ ning nol vektori (SVD); e2 = K·t bilan tekshiriladi."""
    R = rodrigues(_R27)
    Ki = np.linalg.inv(K800)
    F = Ki.T @ skew(_T27) @ R @ Ki
    U, S, Vt = np.linalg.svd(F)
    e1, e2 = Vt[-1] / Vt[-1, 2], U[:, -1] / U[2, -1]
    print(f"e1 = ({e1[0]:.3f}, {e1[1]:.3f}),  ‖F·e1‖ = {np.linalg.norm(F @ e1):.2e}")
    print(f"e2 = ({e2[0]:.3f}, {e2[1]:.3f}),  ‖Fᵀ·e2‖ = {np.linalg.norm(F.T @ e2):.2e}")
    p = K800 @ _T27                          # 1-kamera markazi (0,0,0) ning 2-kameradagi tasviri: K(R·0 + t)
    print(f"1-kamera markazining 2-tasvirdagi proyeksiyasi K·t -> ({p[0] / p[2]:.3f}, {p[1] / p[2]:.3f})")
    c2 = -R.T @ _T27
    q = K800 @ c2
    print(f"2-kamera markazining 1-tasvirdagi proyeksiyasi K·(−Rᵀt) -> ({q[0] / q[2]:.3f}, {q[1] / q[2]:.3f})")
    xulosa("epipollar — kameralar markazlarining bir-birining tasviridagi proyeksiyalari; barcha epipolyar chiziqlar "
           "shu nuqtadan o'tadi. Harakat asosan yon tomonga bo'lgani uchun epipollar tasvirdan tashqarida.")


def _sahna37(seed=0, n=30):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(-1, 1, n)])
    rv, tv = np.array([0.1, -0.2, 0.05]), np.array([0.3, -0.1, 6.0])
    return X, rv, tv, proj(K800, rodrigues(rv), tv, X), rng


def task37():
    """PnP: 3D–2D mosliklardan poza
    Usul: 30 nuqta, 0.5 px shovqin + 5 ta chetga chiquvchi (50 px); cv2.solvePnPRansac (chegara 3 px) -> aylanish va siljish xatosi."""
    X, rv, tv, x, rng = _sahna37()
    x = x + rng.normal(0, 0.5, x.shape)
    out = sorted(rng.choice(30, 5, replace=False).tolist())
    yon = rng.uniform(0, 2 * math.pi, 5)
    x[out] += 50 * np.column_stack([np.cos(yon), np.sin(yon)])
    ok, r, t, inl = cv2.solvePnPRansac(X, x, K800, None, reprojectionError=3.0, iterationsCount=500, confidence=0.999)
    if not ok or inl is None:
        raise SystemExit("XATO: solvePnPRansac yechim topmadi.")
    inl = set(inl.ravel().tolist())
    print(f"inlierlar: {len(inl)} / 30;  chetga chiquvchi deb topilganlar: {sorted(set(range(30)) - inl)} (haqiqiy: {out})")
    print(f"aylanish xatosi = {rot_err_deg(rodrigues(rv), rodrigues(r)):.4f}°")
    print(f"siljish xatosi  = {np.linalg.norm(t.ravel() - tv) * 100:.2f} sm ({np.linalg.norm(t.ravel() - tv) / np.linalg.norm(tv) * 100:.3f}%)")
    r0, t0 = cv2.solvePnP(X, x, K800, None)[1:]
    print(f"RANSACsiz (hamma nuqta bilan): aylanish xatosi {rot_err_deg(rodrigues(rv), rodrigues(r0)):.3f}°, "
          f"siljish xatosi {np.linalg.norm(t0.ravel() - tv) * 100:.1f} sm")
    xulosa("RANSAC 5 ta noto'g'ri moslikni ajratib tashlaydi va pozani gradusning yuzdan bir ulushlari aniqligida "
           "tiklaydi; RANSACsiz yechim shu chetga chiquvchilar tufayli sezilarli siljiydi.")


def task38():
    """Kichik Bundle Adjustment (scipy)
    Usul: 3 kamera, 40 nuqta; 1-kamera qotiriladi, qolgan 2·6 + 40·3 = 132 parametr least_squares bilan qayta proyeksiya xatosi bo'yicha aniqlashtiriladi."""
    rng = np.random.default_rng(0)
    n = 40
    X = np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(5, 9, n)])
    kam = [(np.zeros(3), np.zeros(3)), (np.array([0, -0.12, 0.0]), np.array([-0.8, 0, 0.05])),
           (np.array([0.03, 0.14, 0.0]), np.array([0.9, -0.05, 0.1]))]
    obs = np.stack([proj(K800, rodrigues(r), t, X) for r, t in kam]) + rng.normal(0, 0.5, (3, n, 2))
    p0 = np.concatenate([np.concatenate([r + rng.normal(0, 0.02, 3), t + rng.normal(0, 0.05, 3)]) for r, t in kam[1:]]
                        + [(X + rng.normal(0, 0.1, X.shape)).ravel()])

    def qoldiq(p):
        Xp = p[12:].reshape(n, 3)
        res = [proj(K800, np.eye(3), np.zeros(3), Xp) - obs[0]]
        for c in range(2):
            res.append(proj(K800, rodrigues(p[6 * c:6 * c + 3]), p[6 * c + 3:6 * c + 6], Xp) - obs[c + 1])
        return np.concatenate(res).ravel()
    rms = lambda p: math.sqrt((qoldiq(p).reshape(-1, 2) ** 2).sum(1).mean())
    p1 = least_squares(qoldiq, p0)
    haq = np.concatenate([np.concatenate([r, t]) for r, t in kam[1:]] + [X.ravel()])
    print(f"parametrlar: {len(p0)}, qoldiqlar: {len(qoldiq(p0))} ({'scipy least_squares' if HAS_SCIPY else 'NumPy LM zaxirasi'})")
    print(f"RMS qayta proyeksiya xatosi: BA dan oldin {rms(p0):.3f} px -> keyin {rms(p1):.3f} px "
          f"(haqiqiy parametrlarda {rms(haq):.3f} px)")
    Xe = p1[12:].reshape(n, 3)
    olcham = (X * Xe).sum() / (Xe * Xe).sum()                 # masshtab erkin: eng kichik kvadratlar bo'yicha tenglashtiriladi
    print(f"3D nuqtalarning o'rtacha xatosi: oldin {np.linalg.norm(p0[12:].reshape(n, 3) - X, axis=1).mean() * 100:.1f} sm "
          f"-> keyin {np.linalg.norm(Xe * olcham - X, axis=1).mean() * 100:.1f} sm (masshtab {olcham:.3f} ga tenglashtirilgach)")
    for c in range(2):
        print(f"  {c + 2}-kamera: aylanish xatosi {rot_err_deg(rodrigues(kam[c + 1][0]), rodrigues(p0[6 * c:6 * c + 3])):.3f}° "
              f"-> {rot_err_deg(rodrigues(kam[c + 1][0]), rodrigues(p1[6 * c:6 * c + 3])):.3f}°")
    xulosa("BA xatoni o'lchov shovqini darajasiga (≈0.5 px har o'qda) tushiradi. BA dan keyingi RMS haqiqiy "
           "parametrlardagidan biroz kichik — optimallashtirish shovqinga ham qisman moslashadi. Faqat 1-kamera qotirilgani "
           "uchun umumiy masshtab erkin qoladi, shuning uchun 3D xato masshtab tenglashtirilgandan keyin o'lchanadi.")


def task39():
    """BA Yakobianining siyrakligi
    Usul: har kuzatuv 2 ta qoldiq beradi va faqat 1 kamera (6) + 1 nuqta (3) parametrga bog'liq; Shur to'ldiruvchisi nuqtalarni yo'qotadi."""
    m, n, k = 50, 10_000, 4
    kuz = n * k
    qol, par = 2 * kuz, 6 * m + 3 * n
    toliq, nolmas = qol * par, qol * 9
    print(f"(a) kuzatuvlar {kuz:,}; qoldiqlar {qol:,}; parametrlar {par:,} (kameralar {6 * m}, nuqtalar {3 * n:,})")
    print(f"    Yakobian: {qol:,} × {par:,} = {toliq:,} element (float64 da {toliq * 8 / 2 ** 30:.1f} GB)")
    print(f"    nolmas elementlar: {qol:,} × 9 = {nolmas:,} ({nolmas / toliq * 100:.4f}%; {nolmas * 8 / 2 ** 20:.1f} MB)")
    print(f"(b) Shur to'ldiruvchisi: kamera tizimi {6 * m} × {6 * m} (o'lchov erkinligi 7 ta qotirilsa {6 * m - 7} × {6 * m - 7}); "
          f"nuqtalar bloki {n:,} ta mustaqil 3×3 matritsa sifatida teskarilanadi")
    xulosa("Yakobianning 0.03% dan kami nolmas. Shur to'ldiruvchisi 30 300 noma'lumli tizimni 300×300 li zich tizimga "
           "keltiradi — katta sahnalarda BA shu tufayli amalda yechiladi.")


def task40():
    """Kamera traektoriyasining dreyfi (drift)
    Usul: aylana bo'ylab 36 nisbiy harakat (10° burilish + vatar bo'ylab siljish) shovqin bilan ketma-ket ko'paytiriladi; 100 ta simulyatsiya."""
    rng = np.random.default_rng(0)
    qadam, r = math.radians(10), 1.0
    Rq = rodrigues((0, qadam, 0))
    tq = np.array([2 * r * math.sin(qadam / 2) * math.sin(qadam / 2), 0, 2 * r * math.sin(qadam / 2) * math.cos(qadam / 2)])
    L = 36 * np.linalg.norm(tq)

    def yur(shovqin):
        R, p = np.eye(3), np.zeros(3)
        for _ in range(36):
            dR, dt = Rq, tq
            if shovqin:
                dR = rodrigues(rng.normal(0, math.radians(0.3), 3)) @ Rq
                dt = tq + rng.normal(0, 0.01 * np.linalg.norm(tq), 3)
            p = p + R @ dt
            R = R @ dR
        return np.linalg.norm(p), rot_err_deg(np.eye(3), R)
    p0, a0 = yur(False)
    print(f"shovqinsiz: yopilish xatosi {p0:.2e} (radius birligida), yo'nalish {a0:.2e}° — aylana aniq yopiladi")
    res = np.array([yur(True) for _ in range(100)])
    print(f"shovqin bilan (100 tajriba): pozitsiya xatosi o'rtacha {res[:, 0].mean():.4f} R "
          f"(yo'l uzunligining {res[:, 0].mean() / L * 100:.2f}%), eng katta {res[:, 0].max():.4f} R")
    print(f"                             yo'nalish xatosi o'rtacha {res[:, 1].mean():.3f}°, eng katta {res[:, 1].max():.3f}°")
    print(f"  nazariy yo'nalish dreyfi ≈ 0.3°·√(3·36)·√(8/3π) ≈ {0.3 * math.sqrt(3 * 36) * math.sqrt(8 / (3 * math.pi)):.2f}° (tasodifiy yurish)")
    xulosa("kichik nisbiy xatolar qadam soni ildiziga proporsional yig'iladi va aylana yopilmay qoladi. Shu sababli "
           "vizual odometriyada halqani yopish (loop closure) va global BA kerak.")


# ===========================================================================
# 41–50: SfM amaliyoti va yo'l tekisligi geometriyasi
# ===========================================================================
def task41():
    """Trek uzunligi statistikasi
    Usul: o'rtacha, median, gistogramma (np.bincount) va grafik."""
    t = np.array([2, 2, 3, 2, 5, 4, 2, 3, 6, 2, 2, 3, 4, 7, 2, 3, 2, 2, 5, 3])
    print(f"treklar soni {len(t)}; o'rtacha uzunlik {t.mean():.2f}; median {np.median(t):.1f}; kuzatuvlar jami {t.sum()}")
    son = np.bincount(t)
    jadval(["trek uzunligi", "soni", "ulushi (%)"], [[k, son[k], son[k] / len(t) * 100] for k in range(2, len(son))])
    plt = plt_()
    plt.figure(figsize=(6, 3.5))
    plt.bar(range(2, len(son)), son[2:], color="#5b6ee1")
    plt.xlabel("trek uzunligi (rasmlar soni)")
    plt.ylabel("nuqtalar soni")
    plt.title("Trek uzunliklari taqsimoti")
    savefig(plt)
    xulosa("treklarning yarmiga yaqini atigi 2 rasmda ko'ringan. Uzun trek bitta 3D nuqtani ko'p kamera bilan bog'laydi: "
           "kattaroq parallaks va ko'proq cheklov beradi, kameralarni o'zaro 'tikadi' va dreyfni kamaytiradi.")


def task42():
    """Nuqtalar bulutini statistik tozalash (qo'lda, kNN)
    Usul: har nuqtaning k = 10 qo'shnisigacha o'rtacha masofasi; μ + 2σ dan kattalari chetga chiquvchi deb olinadi."""
    rng = np.random.default_rng(0)
    v = rng.normal(size=(950, 3))
    sfera = v / np.linalg.norm(v, axis=1, keepdims=True) * (1 + rng.normal(0, 0.01, (950, 1)))
    P = np.vstack([sfera, rng.uniform(-3, 3, (50, 3))])
    haqiqiy = np.arange(1000) >= 950
    d, usul = knn_ortacha(P, 10)
    chegara = d.mean() + 2 * d.std()
    top = d > chegara
    tp, fp, fn = int((top & haqiqiy).sum()), int((top & ~haqiqiy).sum()), int((~top & haqiqiy).sum())
    print(f"qo'shnilar qidiruvi: {usul};  o'rtacha masofa μ = {d.mean():.4f}, σ = {d.std():.4f}, chegara = {chegara:.4f}")
    print(f"olib tashlandi: {int(top.sum())};  to'g'ri topilgan chetga chiquvchilar: {tp} / 50;  "
          f"noto'g'ri olib tashlangan sfera nuqtalari: {fp};  o'tkazib yuborilgan: {fn}")
    r = np.abs(np.linalg.norm(P[haqiqiy & ~top], axis=1) - 1)
    if fn:
        print(f"  o'tkazib yuborilganlarning sfera sirtidan masofasi: {np.sort(r).round(3)} (hammasi chegaradan kichik)")
    xulosa("statistik filtr yakkalangan nuqtalarning ko'pini topadi va sfera nuqtalariga tegmaydi; sfera sirtiga "
           "chegaradan yaqinroq tushgan tasodifiy nuqtalar esa qoladi. Chetga chiquvchilarning o'zi σ ni kattalashtirib, "
           "chegarani bo'shashtiradi — qat'iyroq tozalash uchun median/MAD yoki kichikroq koeffitsiyent ishlatiladi.")


def task43():
    """EPnP va iterativ PnP ni taqqoslash
    Usul: 37-topshiriq sahnasi (chetga chiquvchilarsiz), σ = 0.2 / 1 / 3 px, har biri 100 tajriba; SOLVEPNP_EPNP va SOLVEPNP_ITERATIVE aylanish xatosi."""
    X, rv, tv, x0, _ = _sahna37()
    Rh = rodrigues(rv)
    rng = np.random.default_rng(1)
    rows = []
    for s in (0.2, 1.0, 3.0):
        e = {cv2.SOLVEPNP_EPNP: [], cv2.SOLVEPNP_ITERATIVE: []}
        for _ in range(100):
            x = x0 + rng.normal(0, s, x0.shape)
            for usul in e:
                ok, r, t = cv2.solvePnP(X, x, K800, None, flags=usul)
                if ok:
                    e[usul].append(rot_err_deg(Rh, rodrigues(r)))
        a, b = np.mean(e[cv2.SOLVEPNP_EPNP]), np.mean(e[cv2.SOLVEPNP_ITERATIVE])
        rows.append([s, a, b, a / b])
    jadval(["σ (px)", "EPnP xatosi (°)", "ITERATIVE xatosi (°)", "nisbat"], rows)
    xulosa("iterativ usul qayta proyeksiya xatosini bevosita minimallashtiradi, shuning uchun shovqinda biroz aniqroq; "
           "EPnP yopiq (tez) yechim. Amalda: EPnP/RANSAC bilan boshlang'ich poza, so'ng iterativ aniqlashtirish.")


def task44():
    """Ikki rasmdan haqiqiy SfM: Sceaux juftligi
    Usul: 1000 px ga kichraytirish va K ni masshtablash -> SIFT + nisbat testi (0.75) -> findEssentialMat (RANSAC) -> recoverPose -> triangulatePoints -> qayta proyeksiya xatosi."""
    g1, K = _sceaux_kulrang(0, 1000)
    g2, _ = _sceaux_kulrang(1, 1000)
    p1, p2, (n1, n2), _ = sift_juftlik(g1, g2, 0.75)
    print(f"SIFT nuqtalari {n1} / {n2};  nisbat testidan o'tgan mosliklar: {len(p1)}")
    print("masshtablangan K =\n", K)
    E, mask = essential_ishonchli(p1, p2, K)
    if E is None or mask.sum() < 20:
        raise SystemExit("XATO: essential matritsa uchun yetarli moslik topilmadi.")
    a, b = p1[mask], p2[mask]
    n, R, t, pm = cv2.recoverPose(E, a, b, K)
    ok = pm.ravel() > 0
    a, b = a[ok], b[ok]
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t])
    Xh = cv2.triangulatePoints(P1, P2, a.T, b.T)
    X = (Xh[:3] / Xh[3]).T
    e1 = np.linalg.norm(proj(K, np.eye(3), np.zeros(3), X) - a, axis=1)
    e2 = np.linalg.norm(proj(K, R, t, X) - b, axis=1)
    yax = (X[:, 2] > 0) & ((R @ X.T + t)[2] > 0)
    C2 = (-R.T @ t).ravel()
    n1v, n2v = X / np.linalg.norm(X, axis=1, keepdims=True), (X - C2) / np.linalg.norm(X - C2, axis=1, keepdims=True)
    par = np.degrees(np.arccos(np.clip((n1v * n2v).sum(1), -1, 1)))
    print(f"E inlierlari: {int(mask.sum())};  recoverPose dan o'tgan: {len(a)};  kamera oldidagi 3D nuqtalar: {int(yax.sum())}")
    print(f"kameralar orasidagi aylanish burchagi = {rot_err_deg(np.eye(3), R):.3f}°;  t yo'nalishi = {t.ravel()}")
    print(f"o'rtacha qayta proyeksiya xatosi = {np.concatenate([e1, e2]).mean():.3f} px (median {np.median(np.concatenate([e1, e2])):.3f})")
    print(f"chuqurlik (‖t‖ = 1 birlikda): median {np.median(X[yax, 2]):.2f};  median parallaks {np.median(par[yax]):.2f}°")
    vis = cv2.cvtColor(np.hstack([g1, g2]), cv2.COLOR_GRAY2BGR)
    w = g1.shape[1]
    for i in np.linspace(0, len(a) - 1, min(150, len(a))).astype(int):
        c = tuple(int(v) for v in np.random.default_rng(int(i)).integers(60, 255, 3))
        cv2.line(vis, (int(a[i, 0]), int(a[i, 1])), (int(b[i, 0]) + w, int(b[i, 1])), c, 1, cv2.LINE_AA)
    save_img(vis, ".jpg")
    xulosa("ikki rasmdan yuzlab 3D nuqta va nisbiy poza tiklandi; qayta proyeksiya xatosi piksel ulushlarida. "
           "Sahna faqat masshtabgacha aniqlangan (‖t‖ = 1 deb olingan).")


_YOL_PX = np.float32([[560, 300], [720, 300], [1180, 700], [100, 700]])     # chap-yuqori, o'ng-yuqori, o'ng-past, chap-past
_YOL_M = np.float32([[0, 40], [7, 40], [7, 0], [0, 0]])                     # X — ko'ndalang (m), Y — yo'l bo'ylab (m)
_TREK46 = np.float64([[643, 330], [644, 347], [645, 373], [646, 412], [648, 483], [653, 641]])


def _px2m(H, pts):
    return cv2.perspectiveTransform(np.float64(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


def task45():
    """Yo'l tekisligi gomografiyasi: pikseldan metrga
    Usul: to'rt burchak <-> (0,40), (7,40), (7,0), (0,0) metr; cv2.getPerspectiveTransform; nuqtalar perspectiveTransform bilan o'tkaziladi."""
    H = cv2.getPerspectiveTransform(_YOL_PX, _YOL_M)
    print("H (piksel -> metr; X ko'ndalang, Y yo'l bo'ylab, yaqin chet Y = 0) =\n", H)
    m = _px2m(H, [[640, 500], [640, 350]])
    for p, q in zip(((640, 500), (640, 350)), m):
        print(f"piksel {p} -> X = {q[0]:.3f} m, Y = {q[1]:.3f} m")
    print(f"ular orasidagi masofa = {np.linalg.norm(m[1] - m[0]):.3f} m (tasvirda 150 px)")
    xulosa("ikkala nuqta yo'l o'qida (X = 3.5 m). Tasvirdagi 150 px yuqori qismda o'n metrlab masofaga to'g'ri keladi — "
           "uzoqda bir piksel ancha katta masofani bildiradi.")


def _tezliklar46(trek, H, dt=0.2):
    m = _px2m(H, trek)
    return m, np.linalg.norm(np.diff(m, axis=0), axis=1) / dt * 3.6


def task46():
    """Treklardan tezlik
    Usul: trek piksellari H bilan metrga o'tkaziladi; v = Δs / Δt, Δt = 5 kadr / 25 kadr/s = 0.2 s."""
    H = cv2.getPerspectiveTransform(_YOL_PX, _YOL_M)
    m, v = _tezliklar46(_TREK46, H)
    px = np.linalg.norm(np.diff(_TREK46, axis=0), axis=1)
    jadval(["oraliq", "piksel siljishi", "metr siljishi", "tezlik (km/soat)"],
           [[f"{i}->{i + 1}", px[i], v[i] / 3.6 * 0.2, v[i]] for i in range(len(v))], fmt="{:.2f}")
    jami = np.linalg.norm(m[-1] - m[0]) / (0.2 * (len(m) - 1)) * 3.6
    print(f"oraliqlar bo'yicha o'rtacha {v.mean():.2f} km/soat;  birinchi–oxirgi nuqta bo'yicha {jami:.2f} km/soat")
    print(f"metrik koordinatalar (Y, m): {m[:, 1].round(2)}")
    xulosa("perspektiva tufayli uzoqdagi bir xil metrik siljish tasvirda kichik, yaqindagisi katta ko'rinadi: piksel "
           "siljishlari 17 dan 158 gacha o'sadi, gomografiyadan keyingi tezlik esa deyarli o'zgarmas.")


def task47():
    """Piksel tebranishining tezlik xatosiga ta'siri
    Usul: Monte-Karlo (1000 marta, σ = 2 px): (1) birinchi va oxirgi nuqta bo'yicha, (2) qo'shni nuqtalar (0.2 s baza) bo'yicha tezlik; standart chetlanishlar solishtiriladi."""
    H = cv2.getPerspectiveTransform(_YOL_PX, _YOL_M)
    rng = np.random.default_rng(0)
    uzun, qisqa = [], []
    for _ in range(1000):
        m, v = _tezliklar46(_TREK46 + rng.normal(0, 2, _TREK46.shape), H)
        uzun.append(np.linalg.norm(m[-1] - m[0]) / 1.0 * 3.6)
        qisqa.append(v)
    uzun, qisqa = np.array(uzun), np.array(qisqa)
    print(f"birinchi–oxirgi nuqta (baza 1.0 s): o'rtacha {uzun.mean():.2f}, σ = {uzun.std():.2f} km/soat")
    jadval(["oraliq (baza 0.2 s)", "o'rtacha (km/soat)", "σ (km/soat)"],
           [[f"{i}->{i + 1}", qisqa[:, i].mean(), qisqa[:, i].std()] for i in range(qisqa.shape[1])], fmt="{:.2f}")
    print(f"qo'shni nuqtalar bo'yicha σ ning o'rtachasi = {qisqa.std(0).mean():.2f} km/soat "
          f"({qisqa.std(0).mean() / uzun.std():.1f} marta katta)")
    xulosa("qisqa bazada bir xil piksel shovqini tezlikda bir necha marta katta xato beradi; ayniqsa uzoqdagi "
           "(tasvir yuqorisidagi) oraliqlarda, chunki u yerda 1 px ko'p metrga teng. Tezlikni uzunroq oyna bo'yicha hisoblash kerak.")


def task48():
    """KLT: sintetik siljishni o'lchash
    Usul: silliqlangan tasodifiy tekstura warpAffine bilan (3.4, −1.7) px ga suriladi; goodFeaturesToTrack + calcOpticalFlowPyrLK."""
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.integers(0, 256, (300, 400)).astype(np.float32), (0, 0), 2.0)
    a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dx, dy = 3.4, -1.7
    b = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (400, 300), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    p0 = cv2.goodFeaturesToTrack(a, 300, 0.01, 8)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    ichki = ok & (p0[:, 0, 0] > 20) & (p0[:, 0, 0] < 380) & (p0[:, 0, 1] > 20) & (p0[:, 0, 1] < 280)
    d = (p1 - p0).reshape(-1, 2)[ichki]
    if len(d) == 0:
        raise SystemExit("XATO: KLT hech bir nuqtani kuzata olmadi.")
    err = np.linalg.norm(d - [dx, dy], axis=1)
    print(f"nuqtalar: {len(p0)}, kuzatilgan: {int(ok.sum())}, chetdan uzoqdagilari: {len(d)}")
    print(f"o'lchangan siljish: o'rtacha ({d[:, 0].mean():.3f}, {d[:, 1].mean():.3f}), median "
          f"({np.median(d[:, 0]):.3f}, {np.median(d[:, 1]):.3f});  haqiqiy ({dx}, {dy})")
    print(f"xato: o'rtacha {err.mean():.4f} px, median {np.median(err):.4f} px, eng katta {err.max():.3f} px")
    xulosa("KLT piksel ulushlaridagi siljishni yuzdan bir piksel aniqligida o'lchaydi; median o'rtachadan ishonchliroq, "
           "chunki ayrim nuqtalardagi katta xatolarga sezgir emas.")


def task49():
    """Kalit kadrlarni tanlash
    Usul: oqim[i] — i-kadrning oldingi kadrga nisbatan siljishi; 0-kadr kalit; yig'ilgan siljish chegaradan oshgan kadr yangi kalit bo'ladi va yig'indi nollanadi."""
    oqim = [1, 1, 2, 2, 3, 5, 8, 8, 6, 2, 1, 1, 1, 4, 9, 9, 3, 1]

    def kalit(chegara):
        kk, s = [0], 0
        for i in range(1, len(oqim)):
            s += oqim[i]
            if s > chegara:
                kk.append(i)
                s = 0
        return kk
    print(f"kadrlar soni {len(oqim)}, jami siljish {sum(oqim[1:])} px")
    jadval(["chegara (px)", "kalit kadrlar soni", "indekslar"], [[c, len(kalit(c)), kalit(c)] for c in (10, 15, 25)])
    xulosa("kalit kadrlar kamera tez harakatlangan joylarda zichlashadi, sekin qismlarda siyraklashadi. Chegara kichik bo'lsa kadrlar ko'payadi (hisob og'irlashadi, parallaks kichik), "
           "katta bo'lsa kamayadi (parallaks yaxshi, lekin mosliklar yo'qolishi mumkin).")


def task50():
    """Qush ko'zi ko'rinishi uchun chiqish o'lchami
    Usul: 7 m × 40 m, 1 m = 20 px -> 140 × 800 px; dst burchaklari; getPerspectiveTransform + warpPerspective sintetik yo'l kadriga qo'llanadi."""
    masshtab = 20
    W, Hh = 7 * masshtab, 40 * masshtab
    dst = np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]])
    H = cv2.getPerspectiveTransform(_YOL_PX, dst)
    print(f"qush ko'zi tasviri o'lchami: {W} × {Hh} px (eni × bo'yi)")
    print(f"dst nuqtalari (chap-yuqori, o'ng-yuqori, o'ng-past, chap-past): {dst.tolist()}")
    print("H (piksel -> qush ko'zi pikseli) =\n", H)
    # Sintetik kadr: yo'l belgilari avval metrik tekislikda (50 px/m) chiziladi, so'ng kamera ko'rinishiga proyeksiyalanadi
    ppm = 50
    yol = np.full((40 * ppm, 7 * ppm, 3), 60, np.uint8)
    for x in (0.15, 6.85):                                                 # chetki uzluksiz chiziqlar (eni 0.15 m)
        cv2.rectangle(yol, (int((x - 0.075) * ppm), 0), (int((x + 0.075) * ppm), 40 * ppm), (255, 255, 255), -1)
    for y in range(1, 40, 6):                                              # o'rtadagi uzuq chiziq: 3 m chiziq, 3 m oraliq
        cv2.rectangle(yol, (int(3.425 * ppm), (40 - y - 3) * ppm), (int(3.575 * ppm), (40 - y) * ppm), (255, 255, 255), -1)
    src = np.float32([[0, 0], [7 * ppm, 0], [7 * ppm, 40 * ppm], [0, 40 * ppm]])   # tekstura burchaklari = yo'l burchaklari
    Hk = cv2.getPerspectiveTransform(src, _YOL_PX)
    kadr = np.full((720, 1280, 3), 95, np.uint8)
    cv2.rectangle(kadr, (0, 0), (1280, 300), (150, 130, 110), -1)
    niqob = cv2.warpPerspective(np.full(yol.shape[:2], 255, np.uint8), Hk, (1280, 720))
    yol_kadr = cv2.warpPerspective(yol, Hk, (1280, 720), flags=cv2.INTER_AREA)
    kadr[niqob > 127] = yol_kadr[niqob > 127]
    bev = cv2.warpPerspective(kadr, H, (W, Hh), flags=cv2.INTER_LINEAR)
    ustun = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)[:, W // 2 - 1:W // 2 + 2].mean(1)
    ust = np.where(ustun > 150)[0]
    bolak = np.split(ust, np.where(np.diff(ust) > 1)[0] + 1) if len(ust) else []
    uz = [len(b) / masshtab for b in bolak if len(b) > 3]
    print(f"qush ko'zida o'rtadagi uzuq chiziq bo'laklari: {len(uz)} ta, uzunliklari (m): {np.round(uz, 2).tolist()} (chizilgani 3 m)")
    tuval = np.full((max(720, Hh), 1280 + W + 20, 3), 255, np.uint8)
    tuval[:720, :1280] = kadr
    cv2.polylines(tuval, [np.int32(_YOL_PX)], True, (0, 200, 255), 2)
    tuval[:Hh, 1300:1300 + W] = bev
    save_img(tuval)
    xulosa("qush ko'zida yo'l chiziqlari parallel, uzuq chiziq bo'laklari esa uzoqda ham yaqinda ham bir xil (≈3 m) "
           "uzunlikda — masofalarni bevosita piksel/20 ko'rinishida o'lchash mumkin. Uzoq qism asl kadrda kam "
           "pikselni egallagani uchun qush ko'zida xiraroq chiqadi.")


TASKS = {int(k[4:]): v for k, v in list(globals().items()) if k.startswith("task") and k[4:].isdigit()}

if __name__ == "__main__":
    mc.run_tasks(TASKS, "M1", "Mavzu 1. 3D rekonstruksiya asoslari: kamerani kalibrlash va harakatdan struktura (50 ta topshiriq)")
