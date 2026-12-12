# -*- coding: utf-8 -*-
"""
m_common.py — "3D rekonstruksiya" (M1) va "Sahna tahlili" (M2) kategoriyalari uchun umumiy yordamchilar.

Bu ikki kategoriya eski "Video tahlili" va "Optika" kategoriyalaridan mustaqil:
  ma'lumotlar:  M_Data/              (shaxmat taxtasi rasmlari, Sceaux qasri, bus.jpg)
  natijalar:    Output_M1/, Output_M2/
Har topshiriq natijasi ekranga chiqadi va Output_M*/m*_tNN.txt fayliga ham yoziladi.
"""
import io
import sys
import urllib.request
from pathlib import Path


def _safe_console():
    """Windows'dagi eski kodirovkada maxsus belgilar (—, →, ×, σ) UnicodeEncodeError bermasligi uchun."""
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

np.set_printoptions(precision=4, suppress=True, linewidth=120)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "M_Data"
OUTS = {"M1": ROOT / "Output_M1", "M2": ROOT / "Output_M2"}
for _d in (DATA, *OUTS.values()):
    _d.mkdir(parents=True, exist_ok=True)

GH = "https://raw.githubusercontent.com"
UA = {"User-Agent": "UzEduSceneNotebook/1.0 (educational notebook) python-urllib"}
SHAXMAT_NOMLARI = [f"left{i:02d}.jpg" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)]
SCEAUX_NOMLARI = [f"100_{i}.JPG" for i in (7100, 7101, 7102)]
URLS = {n: f"{GH}/opencv/opencv/4.x/samples/data/{n}" for n in SHAXMAT_NOMLARI}
URLS.update({n: f"{GH}/openMVG/ImageDataset_SceauxCastle/master/images/{n}" for n in SCEAUX_NOMLARI})
URLS["K.txt"] = f"{GH}/openMVG/ImageDataset_SceauxCastle/master/images/K.txt"
URLS["bus.jpg"] = f"{GH}/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg"
M1_FILES = SHAXMAT_NOMLARI + SCEAUX_NOMLARI + ["K.txt"]
M2_FILES = ["bus.jpg"]

try:
    import scipy  # noqa: F401
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Ma'lumotlar
# ---------------------------------------------------------------------------
def mavjud(nom):
    p = DATA / nom
    return p.is_file() and p.stat().st_size >= (20 if nom.endswith(".txt") else 1000)


def yukla(nom, majburiy=True):
    """M_Data/nom faylini qaytaradi; yo'q bo'lsa kurs daftaridagi manzildan yuklab oladi."""
    p = DATA / nom
    kam = 20 if nom.endswith(".txt") else 1000
    if p.is_file() and p.stat().st_size >= kam:
        return p
    url = URLS.get(nom)
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if len(data) < kam:
            raise OSError("fayl bo'sh keldi")
        p.write_bytes(data)
        print(f"  yuklab olindi: M_Data/{nom} ({len(data) // 1024} KB)")
        return p
    except Exception as e:                                   # tarmoq yo'q, manzil o'zgargan va h.k.
        if majburiy:
            raise SystemExit(f"XATO: M_Data/{nom} topilmadi va yuklab bo'lmadi ({type(e).__name__}: {e}). "
                             f"Internetni tekshiring yoki zipdagi M_Data papkasini loyihaga ko'chiring.")
        return None


def download_all():
    bor = yangi = xato = 0
    for nom in M1_FILES + M2_FILES:
        if mavjud(nom):
            print(f"  bor: M_Data/{nom} - qayta yuklanmaydi")
            bor += 1
        elif yukla(nom, majburiy=False) is not None:
            yangi += 1
        else:
            print(f"  ! Yuklab bo'lmadi: {nom}")
            xato += 1
    jami = len(M1_FILES + M2_FILES)
    if xato:
        print(f"NATIJA: {xato} ta fayl yuklanmadi (internetni tekshiring yoki zipdagi M_Data papkasini ko'chiring). "
              f"Tayyor: {bor + yangi} / {jami}.")
    elif yangi:
        print(f"NATIJA: {yangi} ta fayl yuklandi, {bor} tasi oldindan bor edi. M_Data/ tayyor.")
    else:
        print(f"NATIJA: hamma rasmlar ({bor} / {jami}) allaqachon M_Data/ papkasida - yuklash kerak emas.")


def shaxmat():
    """OpenCV namunaviy shaxmat taxtasi rasmlari (13 ta) — fayl yo'llari."""
    return [yukla(n) for n in SHAXMAT_NOMLARI]


def sceaux():
    """Sceaux qasri: 3 ta rasm yo'li va kamera matritsasi K (asl o'lcham uchun)."""
    return [yukla(n) for n in SCEAUX_NOMLARI], np.loadtxt(str(yukla("K.txt")))


def bus():
    """bus.jpg rasmi (BGR). ultralytics o'rnatilgan bo'lsa, uning ichidagi nusxa ham yaraydi."""
    p = DATA / "bus.jpg"
    if not p.is_file():
        try:
            import ultralytics
            q = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
            if q.is_file():
                p.write_bytes(q.read_bytes())
        except Exception:
            pass
    img = imread(yukla("bus.jpg"))
    if img is None:
        raise SystemExit("XATO: M_Data/bus.jpg o'qilmadi (fayl buzilgan). Uni o'chirib, qayta ishga tushiring.")
    return img


def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread ning yo'lida lotin bo'lmagan harflar bo'lsa ham ishlaydigan varianti (Windows)."""
    try:
        data = np.fromfile(str(path), np.uint8)
        return cv2.imdecode(data, flags)
    except OSError:
        return None


def imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


# ---------------------------------------------------------------------------
# Hisoblash yordamchilari (kurs daftarining 0-katagidagi bilan bir xil)
# ---------------------------------------------------------------------------
def Kmat(f, cx, cy, fy=None):
    return np.array([[f, 0, cx], [0, fy if fy else f, cy], [0, 0, 1.0]])


def proj(K, R, t, X):
    """3D nuqtalar (N,3) -> piksellar (N,2)."""
    x = (K @ (R @ np.asarray(X, float).reshape(-1, 3).T + np.asarray(t, float).reshape(3, 1))).T
    return x[:, :2] / x[:, 2:3]


def rodrigues(r):
    return cv2.Rodrigues(np.asarray(r, float).reshape(3, 1))[0]


def skew(v):
    x, y, z = np.asarray(v, float).ravel()
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def rot_err_deg(Ra, Rb):
    """Ikki aylanish matritsasi orasidagi burchak (gradus)."""
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def triang_dlt(P1, P2, x1, x2):
    """Bitta nuqta uchun DLT triangulyatsiya (SVD)."""
    A = np.array([x1[0] * P1[2] - P1[0], x1[1] * P1[2] - P1[1],
                  x2[0] * P2[2] - P2[0], x2[1] * P2[2] - P2[1]])
    X = np.linalg.svd(A)[2][-1]
    return X[:3] / X[3]


def essential_ishonchli(p1, p2, K, chegara=1.0):
    """E ni RANSAC bilan topadi. OpenCV 5.x da 5-nuqta yechuvchisi ba'zan xato tashlaydi;
    shunda boshqa usul, oxirida F orqali E = K^T F K ishlatiladi."""
    p1, p2 = np.float64(p1), np.float64(p2)
    if len(p1) < 8:
        return None, np.zeros(len(p1), bool)
    usullar = [cv2.RANSAC] + [getattr(cv2, n) for n in ("USAC_MAGSAC",) if hasattr(cv2, n)] + [cv2.LMEDS]
    for usul in usullar:
        try:
            E, mask = cv2.findEssentialMat(p1, p2, K, method=usul, prob=0.999, threshold=chegara)
            if E is not None and E.shape[0] >= 3 and mask is not None:
                return E[:3], mask.ravel().astype(bool)
        except cv2.error:
            continue
    Fm, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, chegara, 0.999)
    if Fm is None:
        return None, np.zeros(len(p1), bool)
    U, _, Vt = np.linalg.svd(K.T @ Fm[:3] @ K)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt, mask.ravel().astype(bool)


def iou(a, b):
    """a, b: [x1, y1, x2, y2]"""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-12)


def sift():
    if not hasattr(cv2, "SIFT_create"):
        raise SystemExit("XATO: bu OpenCV nusxasida SIFT yo'q. Yangilang: pip install -U opencv-python")
    return cv2.SIFT_create()


def sift_juftlik(img1, img2, nisbat=0.75, nfeatures=0):
    """Ikki kulrang rasm orasida SIFT + Lowe nisbat testi. Qaytaradi: p1, p2 (N,2), kp sonlari."""
    s = cv2.SIFT_create(nfeatures=nfeatures) if nfeatures else sift()
    k1, d1 = s.detectAndCompute(img1, None)
    k2, d2 = s.detectAndCompute(img2, None)
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2)), (len(k1), len(k2)), []
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    juft = [(m.queryIdx, m.trainIdx, m.distance / (n.distance + 1e-12)) for m, n in (x for x in knn if len(x) == 2)]
    yaxshi = [j for j in juft if j[2] < nisbat]
    p1 = np.float64([k1[a].pt for a, _, _ in yaxshi]).reshape(-1, 2)
    p2 = np.float64([k2[b].pt for _, b, _ in yaxshi]).reshape(-1, 2)
    return p1, p2, (len(k1), len(k2)), [(k1[a].pt, k2[b].pt, r) for a, b, r in juft]


def kichrayt(img, kenglik):
    """Rasmni berilgan kenglikka keltiradi; masshtab koeffitsiyentini ham qaytaradi."""
    s = kenglik / img.shape[1]
    return cv2.resize(img, (kenglik, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA), s


def shaxmat_burchaklari(yollar, pattern=(9, 6)):
    """Rasmlardan shaxmat burchaklarini topadi. Qaytaradi: [(nom, burchaklar (N,1,2) float32)], rasm o'lchami."""
    natija, olcham = [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for p in yollar:
        g = imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        olcham = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, pattern)
        if ok:
            c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit)
            natija.append((Path(p).name, c))
    return natija, olcham


def taxta_nuqtalari(pattern=(9, 6), katak=1.0):
    o = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    o[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * katak
    return o


def kalibrla_shaxmat(n=None, katak=1.0):
    """OpenCV left*.jpg rasmlarining birinchi n tasi bilan kalibrlash. Qaytaradi: rms, K, d, rvecs, tvecs, topilgan, olcham."""
    yollar = shaxmat()
    topilgan, olcham = shaxmat_burchaklari(yollar[:n] if n else yollar)
    if len(topilgan) < 3:
        raise SystemExit("XATO: shaxmat burchaklari 3 tadan kam rasmda topildi — kalibrlab bo'lmaydi.")
    obj = [taxta_nuqtalari(katak=katak)] * len(topilgan)
    rms, K, d, rv, tv = cv2.calibrateCamera(obj, [c for _, c in topilgan], olcham, None, None)
    return rms, K, d, rv, tv, topilgan, olcham


def sintetik_kalibrlash(seed=2, n_poza=12, shovqin=0.3):
    """11- va 15-topshiriq: sintetik 9x6 taxta, ma'lum K va distorsiya bilan burchaklar."""
    rng = np.random.default_rng(seed)
    K = np.array([[700.0, 0, 330], [0, 705.0, 245], [0, 0, 1]])
    d = np.array([-0.2, 0.05, 0, 0, 0.0])
    obj = taxta_nuqtalari(katak=25.0)
    markaz = obj.mean(0)
    objs, imgs = [], []
    while len(imgs) < n_poza:
        rv = rng.uniform(-0.45, 0.45, 3)
        z = rng.uniform(380, 650)                                  # taxta kadrning turli qismlariga tushsin
        tv = np.array([rng.uniform(-0.35, 0.35) * z, rng.uniform(-0.25, 0.25) * z, z]) - rodrigues(rv) @ markaz
        pts, _ = cv2.projectPoints(obj, rv, tv, K, d)
        pts = pts.reshape(-1, 2)
        if pts[:, 0].min() < 5 or pts[:, 0].max() > 635 or pts[:, 1].min() < 5 or pts[:, 1].max() > 475:
            continue
        objs.append(obj)
        imgs.append((pts + rng.normal(0, shovqin, pts.shape)).astype(np.float32).reshape(-1, 1, 2))
    return K, d, objs, imgs


def knn_ortacha(P, k=10):
    """Har nuqtaning k ta eng yaqin qo'shnisigacha o'rtacha masofa (scipy bo'lsa cKDTree, bo'lmasa NumPy)."""
    if HAS_SCIPY:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(P).query(P, k=k + 1)
        return d[:, 1:].mean(1), "scipy cKDTree"
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    return np.sort(D, axis=1)[:, 1:k + 1].mean(1), "NumPy (scipy o'rnatilmagan)"


def hungarian(cost):
    """Venger algoritmi: scipy bo'lsa linear_sum_assignment, bo'lmasa loyihadagi NumPy zaxirasi."""
    if HAS_SCIPY:
        from scipy.optimize import linear_sum_assignment
        return linear_sum_assignment(cost)
    from optika_common import linear_sum_assignment
    return linear_sum_assignment(cost)


def least_squares(fun, x0):
    """Chiziqsiz eng kichik kvadratlar: scipy bo'lsa least_squares, bo'lmasa NumPy LM zaxirasi."""
    if HAS_SCIPY:
        from scipy.optimize import least_squares as ls
        return ls(fun, x0, method="trf").x
    from optika_common import least_squares_lm
    return least_squares_lm(fun, x0).x


def yolo(vazn):
    """Ultralytics YOLO modelini yuklaydi (vazn fayli M_Data/ ga tushadi)."""
    try:
        import os
        os.environ.setdefault("YOLO_VERBOSE", "False")
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("XATO: bu topshiriq uchun ultralytics kerak. O'rnating: pip install ultralytics")
    p = DATA / vazn
    return YOLO(str(p) if p.is_file() else vazn)


# ---------------------------------------------------------------------------
# Chiqish: jadval, rasm, grafik
# ---------------------------------------------------------------------------
def jadval(sarlavha, qatorlar, fmt="{:.4g}"):
    """Oddiy matnli jadval."""
    def s(v):
        if isinstance(v, (float, np.floating)):
            return fmt.format(v)
        return str(v)
    rows = [[s(v) for v in r] for r in qatorlar]
    w = [max(len(str(h)), *(len(r[i]) for r in rows)) if rows else len(str(h)) for i, h in enumerate(sarlavha)]
    print("  " + " | ".join(str(h).ljust(w[i]) for i, h in enumerate(sarlavha)))
    print("  " + "-+-".join("-" * x for x in w))
    for r in rows:
        print("  " + " | ".join(r[i].rjust(w[i]) for i in range(len(w))))


_CUR = {"cat": "M1", "n": 0}


def out_path(suffix):
    """Joriy topshiriqning natija fayli yo'li: Output_M1/m1_t07<suffix>."""
    c = _CUR["cat"]
    return OUTS[c] / f"{c.lower()}_t{_CUR['n']:02d}{suffix}"


def save_img(img, suffix=".png"):
    p = out_path(suffix)
    imwrite(p, img)
    print(f"  saqlandi: {p.parent.name}/{p.name}")
    return p


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def savefig(plt, suffix=".png", dpi=110):
    p = out_path(suffix)
    plt.tight_layout()
    plt.savefig(str(p), dpi=dpi)
    plt.close("all")
    print(f"  saqlandi: {p.parent.name}/{p.name}")
    return p


def xulosa(matn):
    print("  Xulosa: " + matn)


class _Tee(io.TextIOBase):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def write(self, s):
        self.a.write(s)
        try:
            self.b.write(s)
        except ValueError:                       # fayl yopilgan bo'lsa ham ekranga chiqish davom etadi
            pass
        return len(s)

    def flush(self):
        for f in (self.a, self.b):
            try:
                f.flush()
            except (ValueError, OSError):
                pass


# ---------------------------------------------------------------------------
# Buyruq satri
# ---------------------------------------------------------------------------
def run_tasks(tasks, cat, title, argv=None):
    """--task 5 7 | --all | --list | --download   (topshiriq raqami: 1..50)"""
    import argparse
    ap = argparse.ArgumentParser(description=title)
    ap.add_argument("--task", "-t", type=int, nargs="+", help="topshiriq raqam(lar)i, 1..50")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--download", action="store_true", help="M_Data/ fayllarini yuklab olish")
    a = ap.parse_args(argv)
    if a.download:
        download_all()
    if a.list or not (a.task or a.all or a.download):
        print(title)
        for n, f in sorted(tasks.items()):
            print(f"  {cat}.{n:<2d} {(f.__doc__ or '').strip().splitlines()[0]}")
        return
    failed = []
    real = sys.stdout
    for n in (sorted(tasks) if a.all else (a.task or [])):
        if n not in tasks:
            print(f"{cat}.{n}-topshiriq yo'q (1..{max(tasks)}).")
            continue
        _CUR.update(cat=cat, n=n)
        txt = out_path(".txt")
        with open(txt, "w", encoding="utf-8") as fh:
            sys.stdout = _Tee(real, fh)
            try:
                print("\n" + "=" * 78)
                print(f"TOPSHIRIQ {cat}.{n}: {(tasks[n].__doc__ or '').strip().splitlines()[0]}")
                print("=" * 78)
                try:
                    tasks[n]()
                except SystemExit as e:
                    print(str(e))
                    failed.append(n)
                except Exception as e:
                    import traceback
                    traceback.print_exc(file=sys.stdout)
                    print(f"! {cat}.{n}-topshiriqda xato: {type(e).__name__}: {e}")
                    failed.append(n)
            finally:
                sys.stdout.flush()
                sys.stdout = real
        if n in failed:                       # xato bo'lsa natija fayli qoldirilmaydi
            try:
                txt.unlink()
            except OSError:
                pass
    if failed:
        print(f"Bajarilmagan topshiriqlar: {[f'{cat}.{n}' for n in failed]}")
