# -*- coding: utf-8 -*-
"""
dl_lab.py — "Deep Learning asoslari" kategoriyasi: DL_Lab/exercises/ dagi 17–34-mashqlar va ikkita misol to'plami.

Mashqlar kodi o'zgartirilmagan holda DL_Lab/exercises/NN.py fayllarida turadi; bu skript ularni ishga tushiradi,
chiqishini Output_DL/dl_tNN.txt ga yozadi va hosil bo'lgan rasmlarni Output_DL/dl_tNN/ papkasiga ko'chiradi.

    python Scripts/dl_lab.py --list
    python Scripts/dl_lab.py --task 20
    python Scripts/dl_lab.py --all
"""
import io
import os
import runpy
import shutil
import sys
import time
from pathlib import Path

for _s in (sys.stdout, sys.stderr):                      # eski Windows konsol kodirovkasida yiqilmaslik uchun
    try:
        _s.reconfigure(errors="replace") if _s.isatty() else _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "DL_Lab"
EX = LAB / "exercises"
OUT = ROOT / "Output_DL"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")              # grafiklar oynasiz, faylga chiziladi
PIP = {"torch": "torch", "sklearn": "scikit-learn", "cv2": "opencv-python", "skimage": "scikit-image",
       "scipy": "scipy", "matplotlib": "matplotlib", "numpy": "numpy"}
IMG = (".png", ".jpg", ".jpeg")


def _run(n, script, cwd):
    """Skriptni o'z papkasida ishga tushiradi va yangi rasmlarni Output_DL/dl_tNN/ ga ko'chiradi."""
    script, cwd = Path(script), Path(cwd)
    if not script.is_file():
        raise SystemExit(f"XATO: {script.relative_to(ROOT)} topilmadi. Zipdagi DL_Lab papkasini loyihaga ko'chiring.")
    t0 = time.time() - 1
    old_cwd, old_path, old_argv = os.getcwd(), list(sys.path), list(sys.argv)
    os.chdir(cwd)
    sys.path.insert(0, str(cwd))
    sys.argv = [str(script)]
    try:
        runpy.run_path(str(script), run_name="__main__")
    except ModuleNotFoundError as e:
        mod = (e.name or "").split(".")[0]
        raise SystemExit(f"XATO: '{mod}' kutubxonasi o'rnatilmagan. O'rnating: pip install {PIP.get(mod, mod)}")
    finally:
        os.chdir(old_cwd)
        sys.path[:], sys.argv[:] = old_path, old_argv
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
    src = cwd / "out"
    new = sorted(p for p in src.glob("*") if p.suffix.lower() in IMG and p.stat().st_mtime >= t0) if src.is_dir() else []
    if new:
        dst = OUT / f"dl_t{n:02d}"
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True)
        for p in new:
            shutil.copy2(p, dst / p.name)
        print(f"  rasmlar: Output_DL/{dst.name}/ ({len(new)} ta)")


def _mashq(n):
    _run(n, EX / f"{n}.py", EX)


def _misol(n, nom):
    _run(n, LAB / "examples" / nom / "solutions.py", LAB / "examples" / nom)


def task17():
    """Aktivatsiya funksiyalari va hosilalarini tekshirish
    Sigmoid, Tanh, ReLU, Leaky ReLU va Softplus funksiyalarini NumPy bilan hisoblash va PyTorch Autograd bilan solishtirish."""
    _mashq(17)


def task18():
    """Barqaror LogSoftmax va Cross-Entropy
    Katta logitlarda log-sum-exp hiylasi yordamida barqaror log_softmax va o‘rtacha cross-entropy hisoblash."""
    _mashq(18)


def task19():
    """Softmax Jacobiani
    Softmax funksiyasining Yakobiy matritsasini torch.autograd.functional.jacobian bilan hisoblash va nazariy formula bilan tekshirish."""
    _mashq(19)


def task20():
    """NumPy MLP va gradient tekshiruvi
    Kichik MLP uchun forward/backward algoritmini NumPyda qo‘lda yozish va markaziy ayirma bilan gradientlarni tekshirish."""
    _mashq(20)


def task21():
    """Sonli hosila xatosi
    f(t)=sin(t), t=1 uchun markaziy ayirma yordamida hosilani hisoblash, epsilonni 10^-1 dan 10^-12 gacha sinash va eng yaxshi qiymatni topish."""
    _mashq(21)


def task22():
    """Mini-batch SGD
    Breast Cancer ma’lumotlarida MLPni mini-batch SGD bilan 20 epoch o‘qitish va har epochda train CE hamda test accuracy ni chiqarish."""
    _mashq(22)


def task23():
    """Optimizerlarni taqqoslash
    Bir xil MLPda SGD, Momentum, Adam va AdamW optimizerlarini 20 epoch davomida taqqoslash."""
    _mashq(23)


def task24():
    """Softmaxni ikki marta qo‘llash
    CrossEntropyLoss oldidan Softmax qo‘shish va qo‘shmaslik variantlarini taqqoslash hamda ln(e+9)-1 chegarasini hisoblash."""
    _mashq(24)


def task25():
    """Gradient accumulation
    32 namunali batch gradientini 4 ta mikro-batchga bo‘lib, loss/4 orqali yig‘ish va zero_grad()siz ikki backward ta’sirini ko‘rsatish."""
    _mashq(25)


def task26():
    """Gradient portlashi va clipping
    Katta boshlang‘ich weightlar va gradient clipping yordamida gradient normasini cheklash."""
    _mashq(26)


def task27():
    """Inverted Dropout
    Inverted dropoutni NumPyda qo‘lda yozish, backward gradientini tekshirish va PyTorch Dropout bilan train/eval rejimlarini solishtirish."""
    _mashq(27)


def task28():
    """Mini-batch gradient shovqini
    Breast Cancer datasetida B=8,32,128 mini-batchlar uchun gradient o‘rtachasi, std va std*sqrt(B) ni taqqoslash."""
    _mashq(28)


def task29():
    """Rosenbrock funksiyasida optimizatorlar
    Rosenbrock funksiyasini SGD, Momentum va Adam bilan 500 qadam optimallashtirish va float64 PyTorch natijasi bilan tekshirish."""
    _mashq(29)


def task30():
    """Breast Cancer: warmup, cosine LR va early stopping
    Breast Cancer datasetida train/validation/test ajratish, StandardScaler, Dropout, AdamW, warmup+cosine LambdaLR va Early Stopping bilan binary classification."""
    _mashq(30)


def task31():
    """Sensor shovqini va SNR
    Puasson foton shovqini va o‘qish shovqinini modellashtirib, o‘lchangan dispersiya va SNR ni nazariy qiymatlar bilan solishtirish."""
    _mashq(31)


def task32():
    """Photon Transfer Curve (PTC)
    Turli yoritilganlik darajalarida signal o‘rtachasi va dispersiyasi orqali sensor gain va read noise ni baholash."""
    _mashq(32)


def task33():
    """Aliasing va chastota tahlili
    Diskret signalni 4 marta downsample qilishda aliasingni ko‘rish va INTER_AREA filtratsiyasining amplitudaga ta’sirini o‘lchash."""
    _mashq(33)


def task34():
    """MNIST-CNN: to‘liq pipeline va vizual natijalar
    NumPyda yozilgan kichik CNN modelini MNIST ma’lumotlarida o‘qitish, test qilish va to‘rtta diagnostik grafikni web sahifada ko‘rish."""
    _mashq(34)


def task35():
    """M01 — Camera: kamera modeli va kalibrlash misollari (17–30)
    m01_camera/solutions.py dagi 14 ta kichik masala ketma-ket bajariladi: proyeksiya, distorsiya, kalibrlash, gomografiya, yo'qolish nuqtasi."""
    _misol(35, "m01_camera")


def task36():
    """M02 — Digital: raqamli tasvir misollari (17–30)
    m02_digital/solutions.py dagi kichik masalalar ketma-ket bajariladi: demosaicing, rang fazolari, filtrlash, siqish va sifat metrikalari."""
    _misol(36, "m02_digital")


TASKS = {int(k[4:]): v for k, v in list(globals().items()) if k.startswith("task") and k[4:].isdigit()}


class _Tee(io.TextIOBase):
    def __init__(self, a, b):
        self.a, self.b = a, b

    def write(self, s):
        self.a.write(s)
        try:
            self.b.write(s)
        except ValueError:
            pass
        return len(s)

    def flush(self):
        for f in (self.a, self.b):
            try:
                f.flush()
            except (ValueError, OSError):
                pass


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Deep Learning asoslari: 17-34-mashqlar va misollar (35, 36)")
    ap.add_argument("--task", "-t", type=int, nargs="+")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list or not (a.task or a.all):
        for n, f in sorted(TASKS.items()):
            print(f"  DL.{n:<2d} {f.__doc__.strip().splitlines()[0]}")
        return
    failed, real = [], sys.stdout
    for n in (sorted(TASKS) if a.all else a.task):
        if n not in TASKS:
            print(f"DL.{n}-topshiriq yo'q ({min(TASKS)}..{max(TASKS)}).")
            continue
        txt = OUT / f"dl_t{n:02d}.txt"
        with open(txt, "w", encoding="utf-8") as fh:
            sys.stdout = _Tee(real, fh)
            try:
                print("\n" + "=" * 78)
                print(f"TOPSHIRIQ DL.{n}: {TASKS[n].__doc__.strip().splitlines()[0]}")
                print("=" * 78)
                try:
                    TASKS[n]()
                except SystemExit as e:
                    if e.code not in (None, 0):
                        print(str(e))
                        failed.append(n)
                except Exception as e:
                    import traceback
                    traceback.print_exc(file=sys.stdout)
                    print(f"! DL.{n}-topshiriqda xato: {type(e).__name__}: {e}")
                    failed.append(n)
            finally:
                sys.stdout.flush()
                sys.stdout = real
        if n in failed:
            txt.unlink(missing_ok=True)
    if failed:
        print(f"Bajarilmagan topshiriqlar: {[f'DL.{n}' for n in failed]}")


if __name__ == "__main__":
    main()
