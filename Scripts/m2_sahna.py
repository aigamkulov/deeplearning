# -*- coding: utf-8 -*-
"""
m2_sahna.py — Mavzu 2. Tasvirni tushunish va sahna tahlili (Scene Understanding).
Kurs daftari M2_Topshiriqlar_Talaba.ipynb dagi 50 ta amaliy topshiriqning yechimlari.

    python Scripts/m2_sahna.py --list
    python Scripts/m2_sahna.py --task 19
    python Scripts/m2_sahna.py --all
    python Scripts/m2_sahna.py --download      # M_Data/ rasmlarini yuklab olish

Natijalar: Output_M2/m2_tNN.txt (hisob natijasi) va kerak bo'lsa m2_tNN.png (rasm/grafik).
10-, 17- va 50-topshiriqlar YOLO11 modelini ishlatadi: pip install ultralytics
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m_common import *          # noqa: F401,F403
import m_common as mc


def _maydon(b):
    return (b[2] - b[0]) * (b[3] - b[1])


# ===========================================================================
# 1–10: detektsiya va uning metrikalari
# ===========================================================================
_G = [50, 60, 200, 220]
_B = {"B1": [60, 70, 210, 230], "B2": [120, 140, 260, 300], "B3": [300, 300, 350, 360]}


def task01():
    """IoU ni hisoblash
    Usul: IoU = kesishma / (S_A + S_B − kesishma); IoU ≥ 0.5 bo'lsa TP."""
    rows = []
    for nom, b in _B.items():
        v = iou(_G, b)
        k = v * (_maydon(_G) + _maydon(b)) / (1 + v)
        rows.append([nom, b, int(round(k)), int(round(_maydon(_G) + _maydon(b) - k)), v, "TP" if v >= 0.5 else "FP"])
    jadval(["quti", "koordinatalar", "kesishma", "birlashma", "IoU", "0.5 chegarada"], rows)
    xulosa(f"faqat B1 (IoU ≈ {rows[0][4]:.2f}) to'g'ri topilma; B2 qisman ustma-ust tushadi ({rows[1][4]:.2f}), B3 umuman kesishmaydi (0).")


def task02():
    """GIoU va nima uchun kerak
    Usul: C — ikkala qutini qamrovchi eng kichik quti; GIoU = IoU − (|C| − |A ∪ B|) / |C|."""
    def giou(a, b):
        v = iou(a, b)
        inter = v * (_maydon(a) + _maydon(b)) / (1 + v)
        uni = _maydon(a) + _maydon(b) - inter
        c = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        return v, v - (_maydon(c) - uni) / _maydon(c), c
    rows = []
    for nom, b in _B.items():
        v, g, c = giou(_G, b)
        rows.append([nom, v, g, c, _maydon(c)])
    jadval(["quti", "IoU", "GIoU", "qamrovchi quti C", "|C|"], rows)
    uzoq = [600, 600, 650, 660]
    print(f"B3 ni yanada uzoqqa sursak {uzoq}: IoU = {giou(_G, uzoq)[0]:.3f}, GIoU = {giou(_G, uzoq)[1]:.3f}")
    xulosa("kesishmaydigan qutilarda IoU doim 0 — yo'qotish funksiyasi sifatida gradient bermaydi. GIoU esa manfiy "
           "bo'lib, qutilar uzoqlashgan sari −1 ga yaqinlashadi: model qutini qaysi tomonga surishni 'biladi'.")


def _nms(boxes, scores, thr=0.5):
    tartib = list(np.argsort(scores)[::-1])
    qolgan, jurnal = [], []
    while tartib:
        i = tartib.pop(0)
        qolgan.append(int(i))
        yangi = []
        for j in tartib:
            v = iou(boxes[i], boxes[j])
            if v > thr:
                jurnal.append((int(j), int(i), v))
            else:
                yangi.append(j)
        tartib = yangi
    return qolgan, jurnal


def task03():
    """NMS (Non-Maximum Suppression) qo'lda
    Usul: ishonch bo'yicha tartiblash; eng ishonchli quti olinadi, u bilan IoU > 0.5 bo'lganlar o'chiriladi; takrorlanadi. torchvision.ops.nms bilan solishtirish."""
    boxes = np.float32([[100, 100, 200, 200], [110, 105, 205, 210], [300, 300, 400, 400], [105, 95, 195, 190], [310, 305, 405, 410]])
    scores = np.float32([0.9, 0.8, 0.75, 0.6, 0.5])
    qolgan, jurnal = _nms(boxes, scores)
    for j, i, v in jurnal:
        print(f"  {j}-quti (ishonch {scores[j]:.2f}) o'chirildi: {i}-quti bilan IoU = {v:.3f}")
    print(f"qolgan qutilar indekslari: {qolgan}")
    jadval(["indeks", "quti", "ishonch"], [[i, boxes[i].astype(int).tolist(), float(scores[i])] for i in qolgan])
    try:
        import torch
        import torchvision
        tv = torchvision.ops.nms(torch.tensor(boxes), torch.tensor(scores), 0.5).tolist()
        print(f"torchvision.ops.nms: {tv};  mos keldi: {tv == qolgan}")
    except ImportError:
        tv = cv2.dnn.NMSBoxes([[int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])] for b in boxes],
                              scores.tolist(), 0.0, 0.5)
        tv = [int(i) for i in np.array(tv).ravel()]
        print(f"torchvision o'rnatilmagan — cv2.dnn.NMSBoxes bilan solishtirildi: {tv};  mos keldi: {tv == qolgan}")
    xulosa("beshta qutidan ikkitasi qoladi — har obyektga bittadan (eng ishonchlisi).")


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def task04():
    """Precision, Recall, F1
    Usul: P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R); chegara ko'tarilgandan keyin TP = 9, FP = 1."""
    gt = 12
    rows = []
    for nom, tp, jami in (("boshlang'ich (15 quti)", 10, 15), ("chegara ko'tarilgach (10 quti)", 9, 10)):
        p, r, f = _prf(tp, jami - tp, gt - tp)
        rows.append([nom, tp, jami - tp, gt - tp, p, r, f])
    jadval(["holat", "TP", "FP", "FN", "precision", "recall", "F1"], rows)
    xulosa("chegara ko'tarilganda 4 ta FP yo'qoladi — precision 0.67 dan 0.90 ga oshadi, lekin 1 ta TP ham ketgani "
           "uchun recall 0.83 dan 0.75 ga tushadi. F1 oshdi (0.74 -> 0.82), demak bu holatda almashuv foydali.")


def _ap(tp, n_gt):
    tp = np.asarray(tp, float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    prec, rec = ctp / (ctp + cfp), ctp / n_gt
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):                       # o'ngdan chapga monoton qobiq
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return prec, rec, float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum()), mrec, mpre


def task05():
    """Average Precision (AP) ni hisoblash
    Usul: yig'ma TP/FP dan precision va recall; precision o'ngdan chapga monoton qobiq bilan interpolatsiyalanadi; AP = Σ Δrecall · precision."""
    tp = [1, 1, 0, 1, 0, 1, 0, 0]
    prec, rec, ap, mrec, mpre = _ap(tp, 5)
    jadval(["k", "TP?", "yig'ma TP", "yig'ma FP", "precision", "recall"],
           [[k + 1, tp[k], int(sum(tp[:k + 1])), k + 1 - int(sum(tp[:k + 1])), prec[k], rec[k]] for k in range(len(tp))])
    print(f"AP (barcha nuqtalar bo'yicha interpolatsiya) = {ap:.4f}")
    plt = plt_()
    plt.figure(figsize=(5.5, 4))
    plt.plot(rec, prec, "o-", label="precision–recall")
    plt.step(mrec, mpre, where="pre", color="tab:red", label="interpolatsiyalangan")
    plt.fill_between(mrec, mpre, step="pre", alpha=0.15, color="tab:red")
    plt.xlabel("recall")
    plt.ylabel("precision")
    plt.xlim(0, 1.02)
    plt.ylim(0, 1.05)
    plt.title(f"AP = {ap:.3f}")
    plt.legend()
    savefig(plt)
    xulosa("5 ta obyektdan 4 tasi topilgan (recall 0.8 dan oshmaydi), shuning uchun egri chiziq ostidagi maydon "
           "0.8 dan katta bo'la olmaydi; topilmagan obyekt AP ni to'g'ridan-to'g'ri kamaytiradi.")


def task06():
    """mAP@0.5 va mAP@[0.5:0.95]
    Usul: mAP@0.5 — birinchi ustun bo'yicha sinflar o'rtachasi; mAP@[0.5:0.95] — 10 ta IoU chegarasi va sinflar bo'yicha o'rtacha."""
    ap = {"avtomobil": [0.92, 0.90, 0.88, 0.85, 0.81, 0.76, 0.68, 0.55, 0.38, 0.12],
          "odam": [0.85, 0.82, 0.78, 0.73, 0.67, 0.60, 0.50, 0.38, 0.22, 0.06],
          "yuk mashinasi": [0.70, 0.68, 0.65, 0.61, 0.56, 0.50, 0.42, 0.31, 0.18, 0.04]}
    A = np.array(list(ap.values()))
    jadval(["sinf", "AP@0.5", "AP@0.75", "AP@[0.5:0.95]"], [[k, v[0], v[5], np.mean(v)] for k, v in ap.items()], fmt="{:.4f}")
    print(f"mAP@0.5 = {A[:, 0].mean():.4f};  mAP@0.75 = {A[:, 5].mean():.4f};  mAP@[0.5:0.95] = {A.mean():.4f}")
    xulosa("mAP@[0.5:0.95] (0.57) mAP@0.5 (0.82) dan ancha past: qattiq IoU chegaralarida qutilarning aniq joylashuvi "
           "talab qilinadi. Eng zaif sinf — yuk mashinasi.")


def _doira(cx, cy, r, n=100):
    y, x = np.mgrid[0:n, 0:n]
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def task07():
    """Niqob IoU va Dice koeffitsiyenti
    Usul: 100×100 to'rda ikki doira niqobi; IoU = |A∩B| / |A∪B|, Dice = 2|A∩B| / (|A|+|B|); Dice = 2·IoU/(1+IoU) tekshiriladi."""
    A, B = _doira(50, 50, 25), _doira(55, 52, 23)
    inter, uni = int((A & B).sum()), int((A | B).sum())
    i, d = inter / uni, 2 * inter / (A.sum() + B.sum())
    print(f"|A| = {int(A.sum())} px (πr² = {math.pi * 625:.0f}),  |B| = {int(B.sum())} px (πr² = {math.pi * 529:.0f})")
    print(f"kesishma = {inter}, birlashma = {uni}")
    print(f"niqob IoU = {i:.4f};  Dice = {d:.4f};  2·IoU/(1+IoU) = {2 * i / (1 + i):.4f};  farq = {abs(d - 2 * i / (1 + i)):.2e}")
    xulosa("Dice doim IoU dan katta (yoki teng) va ular bir-biriga monoton bog'langan — modellarni tartiblashda "
           "ikkalasi bir xil natija beradi, faqat shkalasi boshqa.")


def task08():
    """Panoptik sifat (PQ)
    Usul: SQ = ΣIoU / |TP| (segmentatsiya sifati), RQ = |TP| / (|TP| + ½|FP| + ½|FN|) (aniqlash sifati, F1), PQ = SQ · RQ."""
    ious, fp, fn = [0.82, 0.75, 0.91, 0.66, 0.58], 2, 1
    tp = len(ious)
    sq, rq = sum(ious) / tp, tp / (tp + 0.5 * fp + 0.5 * fn)
    pq = sum(ious) / (tp + 0.5 * fp + 0.5 * fn)
    print(f"ΣIoU = {sum(ious):.2f}, |TP| = {tp}, |FP| = {fp}, |FN| = {fn}")
    print(f"SQ = {sq:.4f};  RQ = {rq:.4f};  PQ = {pq:.4f};  SQ·RQ = {sq * rq:.4f}")
    xulosa("PQ ikki sababdan pasayadi: topilgan segmentlarning noaniqligi (SQ = 0.74) va o'tkazib yuborilgan yoki "
           "ortiqcha segmentlar (RQ = 0.77).")


def task09():
    """Ishonch chegarasini F1 bo'yicha tanlash
    Usul: har ishonch qiymati chegara deb olinadi (ishonch ≥ chegara bo'lganlar qoladi); TP, FP, FN dan F1 hisoblanib, eng kattasi tanlanadi."""
    conf = [0.95, 0.91, 0.88, 0.80, 0.72, 0.65, 0.55, 0.43, 0.35, 0.22]
    tp = [1, 1, 1, 0, 1, 1, 0, 1, 0, 0]
    rows = []
    for k, c in enumerate(conf):
        t = sum(tp[:k + 1])
        p, r, f = _prf(t, k + 1 - t, 7 - t)
        rows.append([c, k + 1, t, k + 1 - t, 7 - t, p, r, f])
    jadval(["chegara", "qolgan qutilar", "TP", "FP", "FN", "precision", "recall", "F1"], rows, fmt="{:.3f}")
    eng = max(rows, key=lambda r: r[7])
    print(f"eng yaxshi chegara: ishonch ≥ {eng[0]} -> F1 = {eng[7]:.4f} (precision {eng[5]:.3f}, recall {eng[6]:.3f})")
    xulosa("chegara past bo'lsa FP ko'payadi, yuqori bo'lsa FN; F1 ikkalasini muvozanatlaydigan nuqtada eng katta. "
           "7 ta obyektdan biri umuman topilmagani uchun recall 6/7 dan osha olmaydi.")


def _yolo_bashorat(vazn, **kw):
    img = bus()
    model = yolo(vazn)
    res = model(img, conf=0.25, verbose=False, **kw)[0]
    if res.boxes is None or len(res.boxes) == 0:
        raise SystemExit("XATO: model bus.jpg da hech narsa topmadi.")
    b = res.boxes
    nomlar = [res.names[int(c)] for c in b.cls.tolist()]
    return img, res, b.xyxy.cpu().numpy(), nomlar, b.conf.cpu().numpy()


def task10():
    """YOLO11 bilan haqiqiy rasmda detektsiya
    Usul: ultralytics YOLO("yolo11n.pt"), conf = 0.25; Results.boxes dan sinf, ishonch va quti olinadi; eng katta quti maydoni rasm maydoniga bo'linadi."""
    img, res, xyxy, nomlar, conf = _yolo_bashorat("yolo11n.pt")
    H, W = img.shape[:2]
    may = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    jadval(["#", "sinf", "ishonch", "x1", "y1", "x2", "y2", "maydon (px²)"],
           [[i, nomlar[i], conf[i], *xyxy[i].round(1), may[i]] for i in np.argsort(-conf)], fmt="{:.2f}")
    k = int(may.argmax())
    print(f"rasm {W}×{H};  eng katta quti: {nomlar[k]} — rasm maydonining {may[k] / (W * H) * 100:.1f}%")
    save_img(res.plot(), ".jpg")
    xulosa(f"{len(conf)} ta obyekt topildi; eng katta quti — {nomlar[k]}, u kadr maydonining {may[k] / (W * H) * 100:.0f}% ini egallaydi. "
           "Quti maydoni obyektning o'zidan katta — aniq maydon uchun segmentatsiya niqobi kerak (17-topshiriq).")


# ===========================================================================
# 11–20: segmentatsiya, niqoblar, Kalman va Venger
# ===========================================================================
def task11():
    """Chalkashlik matritsasidan mIoU
    Usul: IoU_c = TP_c / (qator_c + ustun_c − TP_c); mIoU — o'rtacha; FWIoU — sinf piksellari ulushi bilan vaznlangan; aniqlik = iz / jami."""
    C = np.array([[5000, 200, 50], [300, 1200, 20], [40, 10, 3000]], float)
    sinf = ["yo'l", "avtomobil", "osmon"]
    tp = np.diag(C)
    ious = tp / (C.sum(1) + C.sum(0) - tp)
    chast = C.sum(1) / C.sum()
    jadval(["sinf", "haqiqiy piksellar", "bashorat piksellar", "TP", "IoU", "recall", "precision"],
           [[sinf[i], int(C.sum(1)[i]), int(C.sum(0)[i]), int(tp[i]), ious[i], tp[i] / C.sum(1)[i], tp[i] / C.sum(0)[i]] for i in range(3)], fmt="{:.4f}")
    print(f"piksel aniqligi = {tp.sum() / C.sum():.4f};  mIoU = {ious.mean():.4f};  FWIoU = {(chast * ious).sum():.4f}")
    xulosa("piksel aniqligi (0.94) yuqori ko'rinadi, chunki katta sinflar (yo'l, osmon) ustunlik qiladi. Kichik "
           "'avtomobil' sinfining IoU si (0.69) mIoU ni pasaytiradi — mIoU sinflar nomutanosibligiga adolatliroq.")


def task12():
    """Poligon maydoni (Shoelace) va niqob piksellari
    Usul: S = ½|Σ(x_i·y_{i+1} − x_{i+1}·y_i)|; cv2.contourArea va cv2.fillPoly dan keyingi piksellar soni bilan solishtirish."""
    P = np.array([[10, 10], [60, 15], [70, 50], [35, 70], [5, 45]])
    x, y = P[:, 0], P[:, 1]
    sh = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
    ca = cv2.contourArea(P.astype(np.float32))
    m = np.zeros((80, 80), np.uint8)
    cv2.fillPoly(m, [P.astype(np.int32)], 1)
    px = int(m.sum())
    chegara = sum(math.gcd(abs(int(a[0] - b[0])), abs(int(a[1] - b[1]))) for a, b in zip(P, np.roll(P, -1, axis=0)))
    print(f"Shoelace = {sh:.1f};  cv2.contourArea = {ca:.1f};  fillPoly piksellari = {px}")
    print(f"farq = {px - sh:.1f} px;  chegaradagi butun nuqtalar soni B = {chegara};  Pik teoremasi: S + B/2 + 1 = {sh + chegara / 2 + 1:.1f}")
    xulosa("Shoelace va contourArea uzluksiz (geometrik) maydonni beradi. Piksellar esa butun nuqtalar: Pik teoremasiga "
           f"ko'ra poligon ichida va chegarasida {sh + chegara / 2 + 1:.0f} ta butun nuqta bor. fillPoly bundan ham ko'p "
           f"({px}) piksel bo'yaydi, chunki chegara chiziqlari tegib o'tgan piksellar ham to'ldiriladi. Farq perimetrga proporsional.")


def task13():
    """Niqobdan quti va markaz
    Usul: nolmas piksellardan chegaraviy quti; cv2.moments dan og'irlik markazi (m10/m00, m01/m00); ekvivalent diametr = √(4·S/π); yer nuqtasi — qutining pastki o'rtasi."""
    m = _doira(55, 52, 23).astype(np.uint8)
    ys, xs = np.nonzero(m)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    M = cv2.moments(m, binaryImage=True)
    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
    S = int(m.sum())
    print(f"maydon = {S} px;  chegaraviy quti = [{x1}, {y1}, {x2}, {y2}] (eni {x2 - x1 + 1}, bo'yi {y2 - y1 + 1}); cv2.boundingRect = {cv2.boundingRect(m)}")
    print(f"og'irlik markazi = ({cx:.3f}, {cy:.3f})  (haqiqiy (55, 52))")
    print(f"ekvivalent diametr = {math.sqrt(4 * S / math.pi):.3f} px  (haqiqiy 46)")
    print(f"yerga tegish nuqtasi (qutining pastki o'rtasi) = ({(x1 + x2) / 2:.1f}, {y2})")
    xulosa("niqobdan olingan markaz va diametr doiraning haqiqiy parametrlariga piksel ulushi aniqligida mos keladi. "
           "Tezlik va masofa o'lchashda markaz emas, yerga tegish nuqtasi ishlatiladi, chunki gomografiya faqat yer tekisligi uchun to'g'ri.")


def task14():
    """Niqobni morfologik tozalash
    Usul: doiraviy niqobga 3% tuz-murch shovqini; MORPH_OPEN (oq nuqtalarni yo'qotadi) so'ng MORPH_CLOSE (teshiklarni yopadi), 5×5 ellips; IoU oldin va keyin."""
    toza = _doira(50, 50, 25).astype(np.uint8)
    rng = np.random.default_rng(0)
    shov = toza.copy()
    idx = rng.random(toza.shape) < 0.03
    shov[idx] = 1 - shov[idx]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ochilgan = cv2.morphologyEx(shov, cv2.MORPH_OPEN, k)
    tozalangan = cv2.morphologyEx(ochilgan, cv2.MORPH_CLOSE, k)
    f = lambda a: (a & toza).sum() / (a | toza).sum()
    print(f"o'zgartirilgan piksellar: {int(idx.sum())} ({idx.mean() * 100:.1f}%)")
    print(f"IoU: shovqinli {f(shov):.4f} -> OPEN dan keyin {f(ochilgan):.4f} -> OPEN + CLOSE dan keyin {f(tozalangan):.4f}")
    teskari = cv2.morphologyEx(cv2.morphologyEx(shov, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    print(f"teskari tartib (CLOSE + OPEN): IoU = {f(teskari):.4f}")
    save_img(np.hstack([cv2.resize(a * 255, (300, 300), interpolation=cv2.INTER_NEAREST) for a in (toza, shov, ochilgan, tozalangan)]))
    xulosa("OPEN fon ustidagi yakka oq piksellarni o'chiradi, lekin niqob ichidagi qora teshiklarni kengaytiradi; "
           "CLOSE ularni yopadi. Natijada IoU toza niqobga ancha yaqinlashadi; qolgan farq — doira chetining silliqlanishi.")


def task15():
    """COCO RLE kodlash va dekodlash
    Usul: niqob ustun bo'yicha (Fortran tartibida) tekislanadi; ketma-ket bir xil qiymatlar uzunligi yoziladi, birinchi son doim nollar soni."""
    m = np.zeros((6, 5), np.uint8)
    m[2:5, 1:4] = 1
    print("niqob (6 qator × 5 ustun):")
    for r in m:
        print("   " + " ".join(str(v) for v in r))
    tekis = m.flatten(order="F")
    rle, joriy, n = [], 0, 0
    for v in tekis:
        if v == joriy:
            n += 1
        else:
            rle.append(n)
            joriy, n = v, 1
    rle.append(n)
    print(f"ustun bo'yicha tekislangan: {''.join(map(str, tekis))}")
    print(f"RLE counts = {rle}  (o'lcham [6, 5]; yig'indi {sum(rle)} = 6·5)")
    dek, qiymat = [], 0
    for c in rle:
        dek += [qiymat] * c
        qiymat = 1 - qiymat
    m2 = np.array(dek, np.uint8).reshape((6, 5), order="F")
    print(f"dekodlash asl niqob bilan mos: {bool((m2 == m).all())};  30 ta son o'rniga {len(rle)} ta son saqlanadi")
    xulosa("RLE niqobni yo'qotishsiz siqadi; ustun bo'yicha tartib va 'birinchi son — nollar' qoidasi COCO formatining "
           "shartlari. Niqob 1 bilan boshlansa, birinchi son 0 bo'ladi.")


def task16():
    """Shaffof rangli niqob chizish (alpha blending)
    Usul: cv2.ellipse bilan niqob; niqob ichida I' = α·C + (1−α)·I, α = 0.45, C = (255, 140, 30) BGR."""
    img = bus()
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(m, (400, 500), (150, 90), 0, 0, 360, 255, -1)
    ichida = m > 0
    C, a = np.array([255, 140, 30], np.float32), 0.45
    out = img.copy()
    out[ichida] = np.clip(a * C + (1 - a) * img[ichida].astype(np.float32), 0, 255).round().astype(np.uint8)
    oldin, keyin = img[ichida].mean(0), out[ichida].mean(0)
    print(f"niqob maydoni = {int(ichida.sum())} px (π·a·b = {math.pi * 150 * 90:.0f})")
    print(f"niqob ichidagi o'rtacha rang (BGR): oldin {oldin.round(1)} -> keyin {keyin.round(1)}")
    print(f"formula bo'yicha kutilgan: {(a * C + (1 - a) * oldin).round(1)}")
    cv2.ellipse(out, (400, 500), (150, 90), 0, 0, 360, (255, 140, 30), 2, cv2.LINE_AA)
    save_img(np.hstack([img, out]), ".jpg")
    xulosa("aralashtirish chiziqli bo'lgani uchun niqob ichidagi o'rtacha rang ham shu formula bilan o'zgaradi: "
           "ko'k kanal kuchayadi, rasm tafsilotlari esa (1−α) = 55% ulush bilan ko'rinib turadi.")


def task17():
    """YOLO11-seg: haqiqiy instance segmentatsiya
    Usul: YOLO("yolo11n-seg.pt"), retina_masks=True; Results.masks.data dan har obyekt niqobi; to'ldirish nisbati = niqob maydoni / quti maydoni."""
    img, res, xyxy, nomlar, conf = _yolo_bashorat("yolo11n-seg.pt", retina_masks=True)
    if res.masks is None:
        raise SystemExit("XATO: model niqob qaytarmadi (segmentatsiya vazni yuklanmagan).")
    mask = res.masks.data.cpu().numpy() > 0.5
    qm = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    nm = mask.reshape(len(mask), -1).sum(1)
    nis = nm / qm
    jadval(["#", "sinf", "ishonch", "niqob maydoni (px)", "quti maydoni (px²)", "to'ldirish nisbati"],
           [[i, nomlar[i], conf[i], int(nm[i]), qm[i], nis[i]] for i in np.argsort(-conf)], fmt="{:.3f}")
    sinflar = sorted(set(nomlar))
    ort = {s: float(np.mean([nis[i] for i in range(len(nis)) if nomlar[i] == s])) for s in sinflar}
    kam = min(ort, key=ort.get)
    print("sinflar bo'yicha o'rtacha nisbat: " + ", ".join(f"{s} = {v:.3f}" for s, v in ort.items()))
    save_img(res.plot(), ".jpg")
    xulosa(f"eng kichik nisbat — '{kam}' sinfida: shakli to'rtburchakdan uzoq bo'lgan (qo'l-oyoqlari yoyilgan yoki "
           "qisman to'silgan) obyekt qutisining katta qismi fon bo'ladi. Avtobus kabi to'rtburchak obyektlarda nisbat 1 ga yaqin.")


def task18():
    """Semantik va instance segmentatsiyani bog'lash
    Usul: nusxalar tartib bilan chiziladi (keyingisi oldingisini ustidan yozadi); semantik xarita — nusxa xaritasi > 0; ko'rinadigan maydon — har ID piksellari soni."""
    qutilar = [[10, 10, 40, 40], [35, 20, 70, 55], [60, 60, 90, 95]]
    nusxa = np.zeros((100, 100), np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(qutilar, 1):
        nusxa[y1:y2, x1:x2] = i
    sem = nusxa > 0
    rows = []
    for i, b in enumerate(qutilar, 1):
        t, k = _maydon(b), int((nusxa == i).sum())
        rows.append([i, b, t, k, t - k, k / t * 100])
    jadval(["nusxa", "quti", "to'liq maydon", "ko'rinadigan", "to'silgan", "ko'rinish (%)"], rows)
    print(f"semantik 'avtomobil' maydoni (birlashma) = {int(sem.sum())} px;  nusxalar to'liq maydonlari yig'indisi = {sum(r[2] for r in rows)} px")
    rang = np.array([[0, 0, 0], [80, 80, 255], [80, 220, 80], [255, 160, 60]], np.uint8)
    save_img(np.hstack([cv2.resize(np.uint8(sem) * 255, (300, 300), interpolation=cv2.INTER_NEAREST)[..., None].repeat(3, 2),
                        cv2.resize(rang[nusxa], (300, 300), interpolation=cv2.INTER_NEAREST)]))
    xulosa("semantik xarita 'qayerda avtomobil bor'ligini aytadi, lekin 1- va 2-nusxani ajrata olmaydi (ular bitta "
           "bog'langan soha). Instance xaritada 1-nusxaning 100 pikseli 2-nusxa ostida qoladi — panoptik formatda har piksel faqat bitta nusxaga tegishli.")


def task19():
    """Kalman filtri: 1D doimiy tezlik modeli
    Usul: bashorat x⁻ = F·x, P⁻ = F·P·Fᵀ + Q; yangilash K = P⁻Hᵀ/(H·P⁻Hᵀ + R), x = x⁻ + K(z − H·x⁻), P = (I − K·H)P⁻."""
    dt = 0.04
    F = np.array([[1, dt], [0, 1.0]])
    Hm = np.array([[1.0, 0]])
    Q, R = np.diag([0.01, 0.1]), 4.0
    x, P = np.array([100.0, 0]), np.diag([10.0, 100])
    z = [101.8, 104.1, 105.7, 108.3, 110.2, 111.9, 114.0, 116.1]
    rows = []
    for k, zk in enumerate(z, 1):
        x, P = F @ x, F @ P @ F.T + Q
        pb = x[0]
        S = (Hm @ P @ Hm.T).item() + R
        K = (P @ Hm.T).ravel() / S
        x = x + K * (zk - pb)
        P = (np.eye(2) - np.outer(K, Hm)) @ P
        rows.append([k, zk, pb, x[0], x[1], K[0], K[1], math.sqrt(P[1, 1])])
    jadval(["qadam", "o'lchov", "bashorat p", "baho p", "baho v (px/s)", "K_p", "K_v", "σ_v"], rows, fmt="{:.3f}")
    nishab = np.polyfit(np.arange(len(z)) * dt, z, 1)[0]
    print(f"yakuniy tezlik bahosi = {x[1]:.2f} px/s;  o'lchovlarga to'g'ri chiziq moslash: {nishab:.2f} px/s "
          f"(kadrda {nishab * dt:.2f} px)")
    xulosa("boshida tezlik noma'lum (v = 0, σ_v = 10), shuning uchun filtr o'lchovlarga ko'proq ishonadi va tezlik "
           "bahosi asta-sekin haqiqiy qiymatga (~50 px/s) yaqinlashadi; 8 qadam hali to'liq yaqinlashish uchun kam.")


_T20 = {"T1": [10, 10, 50, 50], "T2": [60, 20, 100, 70], "T3": [150, 150, 190, 200]}


def task20():
    """Venger algoritmi bilan IoU moslashtirish
    Usul: xarajat matritsasi 1 − IoU; linear_sum_assignment optimal juftlashni beradi; IoU < 0.3 juftlar rad etiladi."""
    D = {"D1": [62, 24, 103, 72], "D2": [12, 14, 52, 55], "D3": [300, 300, 340, 350]}
    tn, dn = list(_T20), list(D)
    M = np.array([[iou(_T20[t], D[d]) for d in dn] for t in tn])
    print("IoU matritsasi (qator — trek, ustun — topilma):")
    jadval([""] + dn, [[t] + list(M[i]) for i, t in enumerate(tn)], fmt="{:.3f}")
    r, c = hungarian(1 - M)
    mos, rad = [], []
    for i, j in zip(r, c):
        (mos if M[i, j] >= 0.3 else rad).append((tn[i], dn[j], M[i, j]))
    for t, d, v in mos:
        print(f"  {t} <-> {d}  (IoU = {v:.3f}) — qabul qilindi")
    for t, d, v in rad:
        print(f"  {t} <-> {d}  (IoU = {v:.3f}) — rad etildi (< 0.3)")
    print(f"yo'qolgan treklar: {[t for t in tn if t not in [m[0] for m in mos]]};  "
          f"yangi trek ochadigan topilmalar: {[d for d in dn if d not in [m[1] for m in mos]]}")
    xulosa("T1 va T2 o'z topilmalariga bog'lanadi (tartibi almashgan bo'lsa ham). Venger algoritmi T3 ni D3 ga "
           "majburan juftlaydi, lekin IoU = 0 bo'lgani uchun rad etiladi: T3 — yo'qolgan trek, D3 — yangi obyekt.")


# ===========================================================================
# 21–30: kuzatish metrikalari va tezlik
# ===========================================================================
def task21():
    """ByteTrack ning ikki bosqichli moslashtirishi
    Usul: 1-bosqich — yuqori ishonchli (≥ 0.5) topilmalar barcha treklar bilan; 2-bosqich — past ishonchli (0.1–0.5) topilmalar faqat mos topilmagan treklar bilan (IoU ≥ 0.3)."""
    T = {"T1": [10, 10, 50, 50], "T2": [60, 20, 100, 70]}
    D = {"D1": ([12, 13, 51, 52], 0.9), "D2": ([63, 25, 102, 74], 0.3)}

    def mosla(treklar, topilmalar):
        if not treklar or not topilmalar:
            return []
        M = np.array([[iou(T[t], D[d][0]) for d in topilmalar] for t in treklar])
        r, c = hungarian(1 - M)
        return [(treklar[i], topilmalar[j], M[i, j]) for i, j in zip(r, c) if M[i, j] >= 0.3]
    yuqori = [d for d in D if D[d][1] >= 0.5]
    past = [d for d in D if 0.1 <= D[d][1] < 0.5]
    m1 = mosla(list(T), yuqori)
    yoz = lambda m: ", ".join(f"{t}–{d} (IoU {v:.3f})" for t, d, v in m) or "yo'q"
    print(f"oddiy usul (faqat ishonch ≥ 0.5): {yoz(m1)}")
    print(f"   mos topilmagan treklar: {[t for t in T if t not in [m[0] for m in m1]]} — T2 'yo'qolgan' deb belgilanadi")
    qolgan = [t for t in T if t not in [m[0] for m in m1]]
    m2 = mosla(qolgan, past)
    print(f"ByteTrack: 1-bosqich {yoz(m1)};  2-bosqich (past ishonchlilar) {yoz(m2)}")
    print(f"   mos topilmagan treklar: {[t for t in qolgan if t not in [m[0] for m in m2]]}")
    xulosa("to'silgan obyektning ishonchi pasayadi (0.3), oddiy kuzatgich uni tashlab yuboradi va trek uziladi. "
           "ByteTrack past ishonchli qutini mavjud trek bilan bog'lab, T2 ning ID sini saqlab qoladi. Past ishonchli "
           "qutilardan yangi trek ochilmaydi — shuning uchun soxta topilmalar ko'paymaydi.")


def task22():
    """MOTA ni hisoblash
    Usul: MOTA = 1 − Σ(FN + FP + IDSW) / Σ GT."""
    gt, fn, fp, ids = [4, 4, 5, 5, 4], [0, 1, 1, 0, 0], [1, 0, 0, 2, 0], [0, 0, 1, 0, 1]
    jadval(["kadr", "GT", "FN", "FP", "IDSW", "xatolar"], [[k + 1, gt[k], fn[k], fp[k], ids[k], fn[k] + fp[k] + ids[k]] for k in range(5)])
    xato = sum(fn) + sum(fp) + sum(ids)
    print(f"ΣGT = {sum(gt)}, ΣFN = {sum(fn)}, ΣFP = {sum(fp)}, ΣIDSW = {sum(ids)}")
    print(f"MOTA = 1 − {xato}/{sum(gt)} = {1 - xato / sum(gt):.4f}")
    print(f"tarkibi: FN ulushi {sum(fn) / sum(gt):.3f}, FP ulushi {sum(fp) / sum(gt):.3f}, IDSW ulushi {sum(ids) / sum(gt):.3f}")
    xulosa("MOTA uchta xato turini bitta songa yig'adi; bu yerda eng katta hissa FP dan. FP juda ko'p bo'lsa MOTA "
           "manfiy ham bo'lishi mumkin.")


def task23():
    """IDF1 ni hisoblash
    Usul: IDP = IDTP/(IDTP+IDFP), IDR = IDTP/(IDTP+IDFN), IDF1 = 2·IDTP/(2·IDTP+IDFP+IDFN)."""
    tp, fp, fn = 380, 45, 60
    idp, idr, idf1 = tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)
    print(f"IDP = {idp:.4f};  IDR = {idr:.4f};  IDF1 = {idf1:.4f}  (garmonik o'rtacha: {2 * idp * idr / (idp + idr):.4f})")
    xulosa("MOTA har kadrdagi xatolarni sanaydi va asosan detektsiya sifatini aks ettiradi (ID almashishi unda bir "
           "martalik jarima). IDF1 esa butun video bo'yicha obyekt bitta ID bilan qancha vaqt to'g'ri kuzatilganini "
           "o'lchaydi — identifikatorni saqlash sifatiga sezgirroq.")


def task24():
    """ID almashishlarini sanash
    Usul: qo'shni kadrlardagi ID lar solishtiriladi; uzluksiz segmentlar itertools.groupby bilan ajratiladi."""
    import itertools
    ids = [3, 3, 3, 3, 7, 7, 7, 3, 3, 9, 9, 9]
    sw = [k for k in range(1, len(ids)) if ids[k] != ids[k - 1]]
    seg, pos = [], 0
    for i, g in itertools.groupby(ids):
        n = len(list(g))
        seg.append((i, pos, pos + n - 1, n))
        pos += n
    jadval(["ID", "boshlanish kadri", "tugash kadri", "uzunlik"], [list(s) for s in seg])
    eng = max(seg, key=lambda s: s[3])
    print(f"ID almashishlar soni = {len(sw)} (kadrlar: {sw});  turli ID lar: {sorted(set(ids))}")
    print(f"eng uzun uzluksiz segment: ID {eng[0]}, {eng[3]} kadr ({eng[1]}–{eng[2]})")
    ko = max(set(ids), key=ids.count)
    print(f"eng ko'p uchragan ID: {ko} ({ids.count(ko)} / {len(ids)} kadr = {ids.count(ko) / len(ids) * 100:.0f}%)")
    xulosa("3 marta ID almashgan. ID 3 ga qaytish (7-kadr) ham almashish hisoblanadi. Obyekt umrining atigi yarmida "
           "asosiy ID bilan kuzatilgan — bu IDF1 ni pasaytiradi, MOTA ga esa faqat 3 ta xato qo'shadi.")


def task25():
    """Tezlikni eksponensial silliqlash
    Usul: EMA v̂_t = β·v̂_{t−1} + (1−β)·v_t, boshlang'ich qiymat v̂_0 = v_0; β = 0.7 va 0.9."""
    v = np.array([92, 110, 85, 101, 97, 120, 95, 99, 104, 93], float)

    def ema(b):
        out = [v[0]]
        for x in v[1:]:
            out.append(b * out[-1] + (1 - b) * x)
        return np.array(out)
    e7, e9 = ema(0.7), ema(0.9)
    jadval(["t", "xom", "EMA β=0.7", "EMA β=0.9"], [[k, v[k], e7[k], e9[k]] for k in range(len(v))], fmt="{:.2f}")
    jadval(["ketma-ketlik", "standart chetlanish", "oxirgi qiymat", "o'rtacha"],
           [["xom", v.std(), v[-1], v.mean()], ["β = 0.7", e7.std(), e7[-1], e7.mean()], ["β = 0.9", e9.std(), e9[-1], e9.mean()]], fmt="{:.2f}")
    plt = plt_()
    plt.figure(figsize=(6.5, 3.8))
    plt.plot(v, "o-", color="gray", label="xom")
    plt.plot(e7, "s-", label="EMA β = 0.7")
    plt.plot(e9, "^-", label="EMA β = 0.9")
    plt.xlabel("o'lchov raqami")
    plt.ylabel("tezlik (km/soat)")
    plt.legend()
    plt.grid(alpha=0.3)
    savefig(plt)
    xulosa("β katta bo'lsa ketma-ketlik silliqroq (σ kichikroq), lekin haqiqiy o'zgarishga sekinroq javob beradi va "
           "boshlang'ich qiymatga (92) uzoqroq 'yopishib' qoladi. β = 0.7 — shovqin va kechikish orasidagi murosali tanlov.")


def task26():
    """Trayektoriya uzunligi va o'rtacha tezlik
    Usul: yo'l = qo'shni nuqtalar orasidagi masofalar yig'indisi; siljish = boshi–oxiri masofasi; tezlik = masofa / vaqt; egrilik indeksi = yo'l / siljish."""
    P = np.array([[0, 0], [0.3, 4.8], [0.5, 9.9], [0.6, 15.1], [0.6, 20.0], [0.4, 25.2]])
    dt = 0.2
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    yol, silj, T = seg.sum(), np.linalg.norm(P[-1] - P[0]), dt * (len(P) - 1)
    jadval(["oraliq", "uzunlik (m)", "tezlik (km/soat)"], [[f"{i}->{i + 1}", seg[i], seg[i] / dt * 3.6] for i in range(len(seg))], fmt="{:.3f}")
    print(f"yo'l uzunligi = {yol:.3f} m;  siljish = {silj:.3f} m;  vaqt = {T:.1f} s")
    print(f"o'rtacha tezlik: yo'l bo'yicha {yol / T * 3.6:.2f} km/soat, siljish bo'yicha {silj / T * 3.6:.2f} km/soat")
    print(f"egrilik indeksi (yo'l / siljish) = {yol / silj:.5f}")
    xulosa("trayektoriya deyarli to'g'ri (indeks ≈ 1.0006), shuning uchun ikki tezlik amalda bir xil (~91 km/soat). "
           "Trek shovqinli bo'lsa siniq chiziq uzunligi sun'iy ravishda oshadi — bunda siljish bo'yicha tezlik ishonchliroq.")


def task27():
    """Gomografiya bilan pikseldan metrga va tezlik
    Usul: 4 burchak <-> metr koordinatalari -> cv2.getPerspectiveTransform; nuqtalar perspectiveTransform bilan o'tkaziladi; v = Δs / Δt."""
    src = np.float32([[420, 260], [770, 265], [1680, 720], [-180, 720]])
    dst = np.float32([[0, 0], [25, 0], [25, 250], [0, 250]])
    H = cv2.getPerspectiveTransform(src, dst)
    m = cv2.perspectiveTransform(np.float64([[905, 430], [990, 560]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    d = np.linalg.norm(m[1] - m[0])
    print("H (piksel -> metr) =\n", H)
    print(f"t = 0 s:   piksel (905, 430) -> ({m[0, 0]:.2f}, {m[0, 1]:.2f}) m")
    print(f"t = 1.2 s: piksel (990, 560) -> ({m[1, 0]:.2f}, {m[1, 1]:.2f}) m")
    print(f"siljish = {d:.2f} m (bo'ylama {m[1, 1] - m[0, 1]:.2f} m, ko'ndalang {m[1, 0] - m[0, 0]:.2f} m)")
    print(f"tezlik = {d / 1.2:.2f} m/s = {d / 1.2 * 3.6:.1f} km/soat")
    xulosa("tasvirda atigi ~155 px siljish yo'lda o'nlab metrga teng; gomografiyasiz (piksel/soniya bilan) tezlikni "
           "baholab bo'lmaydi, chunki masshtab kadr bo'ylab bir necha marta o'zgaradi.")


def task28():
    """FPS xatosining tezlikka ta'siri
    Usul: o'lchangan tezlik = haqiqiy tezlik · (yozilgan FPS / haqiqiy FPS), chunki Δt = N / FPS."""
    v = 90.0
    rows = [[f"{yoz} deb yozilgan, aslida {haq}", v * yoz / haq, v * yoz / haq - v, (yoz / haq - 1) * 100]
            for yoz, haq in ((30, 25), (25, 30))]
    jadval(["holat", "o'lchangan (km/soat)", "xato (km/soat)", "xato (%)"], rows, fmt="{:.2f}")
    xulosa("FPS ning nisbiy xatosi tezlikka to'liq o'tadi: 30/25 holatida 90 km/soat 108 bo'lib ko'rinadi (+20%, "
           "yolg'on qoidabuzarlik), teskari holatda 75 (−16.7%, buzuvchi o'tkazib yuboriladi). Shuning uchun vaqt "
           "kadr raqamidan emas, haqiqiy vaqt belgilaridan (PTS) olinishi kerak.")


def task29():
    """Yo'lak eni bo'yicha masshtab baholash
    Usul: masshtab = 3.75 m / 140 px; ko'ndalang siljish = 52 px · masshtab; tezlik = siljish / 0.5 s."""
    s = 3.75 / 140
    d = 52 * s
    print(f"masshtab = {s * 100:.3f} sm/px ({1 / s:.2f} px/m)")
    print(f"ko'ndalang siljish = {d:.3f} m;  tezlik = {d / 0.5:.3f} m/s = {d / 0.5 * 3.6:.2f} km/soat")
    xulosa("usul faqat shu chuqurlikdagi (shu tasvir qatoridagi) ko'ndalang harakat uchun yaroqli: yaqinroq yoki "
           "uzoqroqda masshtab boshqa, bo'ylama (kameraga qarab/kameradan) harakatni esa umuman o'lchab bo'lmaydi. "
           "To'liq yechim — yer tekisligi gomografiyasi.")


def task30():
    """To'qnashuvgacha vaqt (TTC)
    Usul: TTC = bo'shliq / nisbiy tezlik; tormozlashda bo'shliq d(t) = d0 − v_rel·t + ½|a|t², minimumi t* = v_rel/|a| da."""
    v1, v2, d0, a = 108 / 3.6, 72 / 3.6, 25.0, 4.0
    vr = v1 - v2
    print(f"nisbiy tezlik = {vr:.1f} m/s ({vr * 3.6:.0f} km/soat);  TTC = {d0 / vr:.2f} s")
    ts = vr / a
    dmin = d0 - vr * ts + 0.5 * a * ts ** 2
    print(f"tormozlash a = −{a} m/s²: tezliklar {ts:.2f} s dan keyin tenglashadi; shu paytgacha yaqinlashish "
          f"{vr * ts - 0.5 * a * ts ** 2:.2f} m;  minimal masofa = {dmin:.2f} m")
    print(f"to'qnashuv: {'BOR' if dmin <= 0 else 'YOQ'};  to'qnashmaslik uchun zarur sekinlashish ≥ {vr ** 2 / (2 * d0):.2f} m/s²")
    tr = 1.0
    d1 = d0 - vr * tr
    kech = d1 - vr ** 2 / (2 * a)
    print(f"agar haydovchi {tr:.0f} s kechikib tormozlasa: qolgan bo'shliq {d1:.1f} m, minimal masofa {kech:.2f} m -> "
          + ("to'qnashuv bo'ladi" if kech <= 0 else "to'qnashuv bo'lmaydi, lekin zaxira juda kichik"))
    xulosa("darhol tormozlansa mashinalar 12.5 m gacha yaqinlashadi va to'qnashmaydi. Lekin TTC atigi 2.5 s: "
           "reaksiya vaqti hisobga olinsa zaxira keskin kamayadi — TTC < 2–3 s xavfli holat deb belgilanadi.")


# ===========================================================================
# 31–40: xavfsizlik, transport oqimi, CLIP va sahna grafi
# ===========================================================================
def task31():
    """Ikki soniya qoidasi va xavfsiz oraliq
    Usul: xavfsiz masofa = v · 2 s; to'xtash masofasi d = v·t_r + v² / (2μg), t_r = 1 s, μ = 0.7."""
    rows = []
    for kmh in (50, 90, 130):
        v = kmh / 3.6
        rows.append([kmh, v, 2 * v, v * 1.0, v ** 2 / (2 * 0.7 * 9.81), v + v ** 2 / (2 * 0.7 * 9.81)])
    jadval(["tezlik (km/soat)", "v (m/s)", "2 s qoidasi (m)", "reaksiya yo'li (m)", "tormoz yo'li (m)", "to'xtash masofasi (m)"], rows, fmt="{:.1f}")
    xulosa("2 soniya masofasi tezlikka chiziqli, tormoz yo'li esa kvadratik o'sadi: 50 km/soatda to'xtash masofasi "
           "2 s oralig'iga deyarli teng (≈28 m), 90 km/soatda 1.4 marta, 130 km/soatda 1.8 marta katta. Yuqori tezlikda (yoki ho'l yo'lda, μ kichik) 2 soniya yetarli emas.")


def task32():
    """Zona ichidami? Nuqta–poligon testi
    Usul: cv2.pointPolygonTest(poligon, nuqta, measureDist=True): musbat — ichida, manfiy — tashqarida, 0 — chegarada; qiymat — chegaragacha masofa."""
    poly = np.float32([[300, 400], [700, 400], [760, 480], [240, 480]]).reshape(-1, 1, 2)
    rows = []
    for p in ((500, 440), (250, 410), (740, 470), (800, 450)):
        d = cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True)
        rows.append([p, "ichida" if d > 0 else "chegarada" if d == 0 else "tashqarida", d])
    jadval(["nuqta", "holat", "chegaragacha masofa (px)"], rows, fmt="{:.2f}")
    xulosa("(500, 440) va (740, 470) o'tish joyi ichida; (250, 410) va (800, 450) tashqarida. Ishorali masofa "
           "'zonaga yaqinlashmoqda' kabi ogohlantirishlar uchun ham qulay (masalan, |d| < 20 px).")


def task33():
    """Chiziqni kesib o'tishni sanash
    Usul: ketma-ket ikki nuqtada (y − 500) ishorasi almashsa kesib o'tish; ishora manfiydan musbatga — pastga, aksi — yuqoriga."""
    chiziq = 500
    treklar = {"A": [420, 460, 495, 520, 560], "B": [600, 560, 520, 480, 450], "C": [300, 350, 400, 450, 490]}
    past = yuqori = 0
    rows = []
    for nom, ys in treklar.items():
        natija = "kesib o'tmadi"
        for k in range(1, len(ys)):
            a, b = ys[k - 1] - chiziq, ys[k] - chiziq
            if a < 0 <= b:
                natija, past = f"pastga ({k - 1}->{k} qadam: {ys[k - 1]} -> {ys[k]})", past + 1
            elif a >= 0 > b:
                natija, yuqori = f"yuqoriga ({k - 1}->{k} qadam: {ys[k - 1]} -> {ys[k]})", yuqori + 1
        rows.append([nom, ys, natija])
    jadval(["trek", "y koordinatalari", "natija"], rows)
    print(f"jami: pastga {past}, yuqoriga {yuqori}, umumiy {past + yuqori}")
    xulosa("A pastga, B yuqoriga kesib o'tdi; C chiziqqa yaqinlashdi (490), lekin o'tmadi — u sanalmaydi. "
           "Har trek faqat bir marta sanalishi uchun amalda trek ID si bo'yicha 'sanalgan' belgisi saqlanadi.")


def task34():
    """Transport oqimi: intensivlik, zichlik, tezlik
    Usul: zichlik k = N / L (avt/km); q = k·v (avt/soat); to'g'ridan-to'g'ri q = sanalgan / vaqt."""
    k = 14 / 0.2
    q1 = k * 72
    q2 = 830 / (10 / 60)
    print(f"zichlik k = 14 / 0.2 km = {k:.0f} avt/km (yo'lakka {k / 3:.1f} avt/km)")
    print(f"q = k·v = {k:.0f} · 72 = {q1:.0f} avt/soat (yo'lakka {q1 / 3:.0f})")
    print(f"to'g'ridan-to'g'ri: 830 / (10 daqiqa) = {q2:.0f} avt/soat (yo'lakka {q2 / 3:.0f})")
    print(f"farq = {q1 - q2:.0f} avt/soat ({(q1 - q2) / q2 * 100:.1f}%);  o'rtacha oraliq: {3600 / (q2 / 3):.2f} s, {1000 / (k / 3):.1f} m")
    xulosa("ikki usul 1.2% aniqlikda mos keladi — asosiy tenglama q = k·v bajariladi. Kichik farq zichlikning bir "
           "lahzada, intensivlikning esa 10 daqiqada o'lchangani bilan izohlanadi.")


def task35():
    """Xavf qoidalarini jadvalga qo'llash
    Usul: transport: tezlik > 1.2·limit -> 2, > limit -> 1; piyoda/hayvon: eng yaqin transportgacha masofa < 8 m -> 2; aks holda 0."""
    limit = 110
    obyektlar = [("odam", 3, 6.5), ("avtomobil", 128, 30), ("avtomobil", 95, 12), ("it", 8, 4.2), ("yuk mashinasi", 80, 40)]
    transport = {"avtomobil", "yuk mashinasi", "avtobus", "mototsikl"}
    rows = []
    for tur, v, d in obyektlar:
        if tur in transport:
            if v > 1.2 * limit:
                daraja, sabab = 2, f"tezlik {v} > 1.2·limit ({1.2 * limit:.0f})"
            elif v > limit:
                daraja, sabab = 1, f"tezlik {v} > limit ({limit})"
            else:
                daraja, sabab = 0, "tezlik limit ichida"
        else:
            daraja, sabab = (2, f"transportgacha {d} m < 8 m") if d < 8 else (0, "transportdan uzoqda")
        rows.append([tur, v, d, daraja, sabab])
    jadval(["tur", "tezlik (km/soat)", "masofa (m)", "xavf", "sabab"], rows)
    xulosa("128 km/soat limitdan oshadi, lekin 1.2·limit = 132 dan kichik — 1-daraja. Odam va it transportga 8 m dan "
           "yaqin — 2-daraja (eng yuqori ustuvorlik). Qolganlari xavfsiz.")


def _softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def task36():
    """CLIP zero-shot: logitlardan ehtimollik
    Usul: p = softmax(o'xshashlik / τ); τ = 0.01 (logit masshtabi 100) va τ = 0.1."""
    matn = ["highway", "city street", "intersection", "parking lot", "forest"]
    s = np.array([0.312, 0.268, 0.255, 0.221, 0.105])
    p1, p2 = _softmax(s / 0.01), _softmax(s / 0.1)
    jadval(["matn", "kosinus", "logit (τ=0.01)", "p (τ=0.01)", "p (τ=0.1)"], [[matn[i], s[i], s[i] / 0.01, p1[i], p2[i]] for i in range(5)], fmt="{:.4f}")
    H = lambda p: float(-(p * np.log(p)).sum())
    print(f"eng katta ehtimollik: τ = 0.01 da {p1.max():.3f}, τ = 0.1 da {p2.max():.3f};  entropiya {H(p1):.3f} va {H(p2):.3f} "
          f"(maksimal ln5 = {math.log(5):.3f})")
    xulosa("kosinus o'xshashliklar farqi kichik (0.31 va 0.27), lekin τ = 0.01 uni 100 marta kuchaytirib, aniq "
           "'highway' javobini beradi. τ = 0.1 da taqsimot deyarli tekis — tartib saqlanadi, ishonch esa yo'qoladi.")


def task37():
    """Bashorat entropiyasi va ishonchsizlik
    Usul: H = −Σ p·ln p; normallashgan entropiya H / ln K (K = 4); 0.7 dan katta bo'lsa "aniqlanmadi"."""
    ps = {"p1": [0.92, 0.04, 0.02, 0.02], "p2": [0.40, 0.35, 0.15, 0.10], "p3": [0.25, 0.25, 0.25, 0.25]}
    rows = []
    for nom, p in ps.items():
        p = np.array(p)
        H = float(-(p * np.log(p)).sum())
        rows.append([nom, p.max(), H, H / math.log(4), "aniqlanmadi" if H / math.log(4) > 0.7 else "qabul qilinadi"])
    jadval(["tasvir", "max p", "H (nat)", "H / ln K", "qaror (chegara 0.7)"], rows, fmt="{:.4f}")
    xulosa("p1 ishonchli (0.26). p2 da eng katta ehtimollik 0.40 bo'lsa ham entropiya 0.90 — ikki sinf deyarli teng, "
           "natija 'aniqlanmadi'. p3 — to'liq noaniqlik (1.0). Entropiya faqat max p ga emas, butun taqsimotga qaraydi.")


def task38():
    """Zero-shot aniqlikni baholash
    Usul: chalkashlik matritsasi (qator — haqiqiy, ustun — bashorat); aniqlik = iz / jami; recall = diagonal / qator yig'indisi."""
    haq = ["sedan"] * 8 + ["SUV"] * 6 + ["truck"] * 6
    bash = ["sedan"] * 6 + ["SUV"] * 2 + ["SUV"] * 5 + ["sedan"] + ["truck"] * 5 + ["SUV"]
    sinf = ["sedan", "SUV", "truck"]
    C = np.zeros((3, 3), int)
    for h, b in zip(haq, bash):
        C[sinf.index(h), sinf.index(b)] += 1
    print("chalkashlik matritsasi (qator — haqiqiy, ustun — bashorat):")
    jadval(["haqiqiy \\ bashorat"] + sinf + ["recall", "precision"],
           [[sinf[i]] + C[i].tolist() + [C[i, i] / C[i].sum(), C[i, i] / C[:, i].sum()] for i in range(3)], fmt="{:.3f}")
    print(f"umumiy aniqlik = {np.trace(C)} / {C.sum()} = {np.trace(C) / C.sum():.3f};  "
          f"muvozanatlangan aniqlik (recall o'rtachasi) = {np.mean([C[i, i] / C[i].sum() for i in range(3)]):.3f}")
    xulosa("xatolarning barchasi SUV bilan bog'liq: sedan va truck SUV deb, SUV esa sedan deb adashtiriladi. "
           "SUV ning recall i yuqori (0.83), lekin precision i past (0.625) — model 'SUV' ni haddan ortiq ko'p aytadi.")


def task39():
    """Sahna grafi: fazoviy munosabatlar
    Usul: qutilar markazlari solishtiriladi: Δx ishorasi — chapda/o'ngda, Δy ishorasi — yuqorida/pastda (y pastga o'sadi), masofa < 120 px — yaqin."""
    ob = {"avtomobil": [100, 300, 260, 400], "odam": [280, 250, 320, 390], "svetofor": [400, 50, 430, 140], "it": [330, 350, 380, 395]}
    mar = {k: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for k, b in ob.items()}
    print("markazlar: " + ", ".join(f"{k} ({v[0]:.0f}, {v[1]:.0f})" for k, v in mar.items()))
    nom = list(ob)
    rows, yaqin = [], []
    for i in range(len(nom)):
        for j in range(i + 1, len(nom)):
            a, b = mar[nom[i]], mar[nom[j]]
            d = math.hypot(a[0] - b[0], a[1] - b[1])
            rows.append([nom[i], nom[j], "chapda" if a[0] < b[0] else "o'ngda", "yuqorida" if a[1] < b[1] else "pastda", d, "ha" if d < 120 else ""])
            if d < 120:
                yaqin.append(f"{nom[i]}–{nom[j]}")
    jadval(["A", "B", "A B dan", "A B dan", "masofa (px)", "yaqin"], rows, fmt="{:.1f}")
    print(f"'yaqin' qirralar: {yaqin}")
    xulosa("graf tugunlari — obyektlar, qirralari — munosabatlar. Faqat odam–it juftligi 'yaqin' (76 px); avtomobil–odam "
           "masofasi 123.7 px — chegaradan sal katta, ya'ni qat'iy chegara atrofida munosabat beqaror bo'ladi. "
           "Svetofor hammasidan yuqorida va uzoqda. Piksel masofasi perspektivani hisobga "
           "olmaydi — aniqroq graf uchun metrik (yer tekisligidagi) masofa kerak.")


def task40():
    """Yerdagi yuza bo'yicha munosabat (semantik xarita)
    Usul: 8×10 xarita quriladi (0 — yo'l, 1 — piyodalar yo'lagi, 2 — o't); obyektning yer nuqtasidagi qiymat o'qiladi; tur va yuza mosligi tekshiriladi."""
    xar = np.zeros((8, 10), int)
    xar[0:3], xar[3:5] = 2, 1
    nomlar = {0: "yo'l", 1: "piyodalar yo'lagi", 2: "o't"}
    for r in xar:
        print("   " + " ".join(str(v) for v in r))
    kutilgan = {"odam": {1, 2}, "avtomobil": {0}, "it": {1, 2}}
    rows = []
    for ob, (r, c) in {"odam": (4, 3), "avtomobil": (6, 7), "it": (1, 2)}.items():
        yuza = int(xar[r, c])
        rows.append([ob, (r, c), nomlar[yuza], "xavfsiz" if yuza in kutilgan[ob] else "XAVFLI"])
    odam_r = 4
    jadval(["obyekt", "(qator, ustun)", "yuza", "baho"], rows)
    print(f"odamdan yo'l chegarasigacha: {5 - odam_r} qator (yo'l 5-qatordan boshlanadi)")
    xulosa("odam piyodalar yo'lagida, avtomobil yo'lda, it o'tda — hozircha hammasi o'z joyida. Eng e'tiborli holat — "
           "odam: u yo'lakning yo'lga tutash qatorida (4-qator) turibdi, bir qadam yo'lga chiqsa xavfli bo'ladi. "
           "Aksincha holatlar (odam yoki it yo'lda, avtomobil yo'lakda) xavfli deb belgilanadi.")


# ===========================================================================
# 41–50: real vaqt, yuk baholash, statistikalar
# ===========================================================================
def task41():
    """Real vaqt byudjeti va kadrlarni tashlash
    Usul: bir kadr vaqti = 55 + 10 ms; ishlov tezligi = 1000 / 65; har ⌈30 / tezlik⌉-kadr ishlanadi; navbat tashlanmasa kechikish = T·(1 − tezlik/30)."""
    fps, t = 30.0, (55 + 10) / 1000
    tez = 1 / t
    print(f"(a) bir kadrga {t * 1000:.0f} ms -> maksimal ishlov tezligi {tez:.2f} kadr/s")
    print(f"(b) kirish/ishlov nisbati {fps / tez:.2f} -> har {math.ceil(fps / tez)}-kadr ishlanadi "
          f"(samarali {fps / math.ceil(fps / tez):.0f} kadr/s, {1000 / fps * math.ceil(fps / tez) - t * 1000:.1f} ms zaxira bilan)")
    T = 60
    kel, ish = fps * T, tez * T
    print(f"(c) 60 s da keladi {kel:.0f} kadr, ishlanadi {ish:.0f}; navbatda {kel - ish:.0f} kadr")
    print(f"    60-soniyada ekrandagi kadr {T * (1 - tez / fps):.1f} s eskirgan; navbatni bo'shatish uchun yana {(kel - ish) * t:.1f} s kerak")
    xulosa("model real vaqtdan ikki marta sekin. Navbat tashlanmasa kechikish cheksiz o'sadi (har soniyada ~0.49 s) "
           "va xotira to'ladi; shuning uchun real vaqt tizimlarida faqat eng so'nggi kadr olinadi, qolganlari tashlanadi.")


def task42():
    """Kadr yorug'ligi bo'yicha kun/tun aniqlash
    Usul: kulrang tasvir o'rtachasi; gamma = 2.5 qorong'ilashtirish LUT orqali: out = 255·(in/255)^2.5; chegara 60."""
    img = bus()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lut = np.array([255 * (i / 255) ** 2.5 for i in range(256)]).round().astype(np.uint8)
    qor = cv2.LUT(img, lut)
    g2 = cv2.cvtColor(qor, cv2.COLOR_BGR2GRAY)
    for nom, x in (("asl rasm", g), ("gamma = 2.5", g2)):
        print(f"{nom}: o'rtacha yorug'lik = {x.mean():.1f}, median = {np.median(x):.0f}, kontrast (σ) = {x.std():.1f} "
              f"-> {'TUN' if x.mean() < 60 else 'KUN'}")
    save_img(np.hstack([img, qor]), ".jpg")
    xulosa("gamma bilan qorong'ilashtirilgan kadr chegaradan (60) pastga tushadi va 'tun' deb belgilanadi. Tunda "
           "signal/shovqin nisbati pasayadi, harakat xiraligi ortadi (ekspozitsiya uzayadi), faralar yaltirab kontrastni "
           "buzadi, rang ma'lumoti yo'qoladi; detektorlar esa asosan kunduzgi rasmlarda o'qitilgan.")


_KUZOV = {"samosval": (5.0, 2.3, 1.2), "furgon": (6.0, 2.4, 2.4), "yarim tirkama": (13.6, 2.45, 2.7)}


def task43():
    """Kuzov hajmini hisoblash
    Usul: V = uzunlik · en · balandlik; masshtab s = clip(2.70 / 2.55, 0.85, 1.15) uch o'lchamga ham qo'llanadi: V' = V·s³."""
    s_xom = 2.70 / 2.55
    s = float(np.clip(s_xom, 0.85, 1.15))
    print(f"masshtab s = {s_xom:.4f} -> clip -> {s:.4f}")
    jadval(["kuzov", "o'lchamlar (m)", "V (m³)", "faqat en tuzatilsa (m³)", "uch o'lcham tuzatilsa, V·s³ (m³)"],
           [[k, "×".join(str(x) for x in d), d[0] * d[1] * d[2], d[0] * d[1] * d[2] * s, d[0] * d[1] * d[2] * s ** 3] for k, d in _KUZOV.items()], fmt="{:.2f}")
    xulosa("o'lchangan en standartdan 5.9% katta — bu transport haqiqatan kattaroq yoki gomografiya masshtabi biroz "
           "noto'g'ri degani. Barcha o'lchamlar shu nisbatda o'zgargan deb olinsa hajm s³ = 1.19 marta, faqat en "
           "tuzatilsa 1.06 marta oshadi. clip chegarasi o'lchov xatosi tufayli haddan tashqari tuzatishdan saqlaydi.")


def _massa(rho, p=0.8, V=13.8, m_maks=15000):
    f = 0.05 + 0.85 * p
    return f, V * f * rho, min(V * f * rho, m_maks)


def task44():
    """Yuk massasini baholash
    Usul: to'ldirish f = 0.05 + 0.85·p; m = min(V·f·ρ, m_maks)."""
    rows = []
    for nom, rho in (("qum", 1600), ("shag'al", 1500), ("tuproq", 1300)):
        f, xom, m = _massa(rho)
        rows.append([nom, rho, f, 13.8 * f, xom, m, "chegaralandi" if xom > 15000 else ""])
    jadval(["yuk", "ρ (kg/m³)", "to'ldirish f", "yuk hajmi (m³)", "V·f·ρ (kg)", "m (kg)", ""], rows, fmt="{:.2f}")
    xulosa("qum va shag'alda hisoblangan massa yuk ko'tarish chegarasidan (15 t) oshadi, shuning uchun baho 15 t "
           "bilan chegaralanadi (bu ortiqcha yuk ehtimolidan ham darak beradi); tuproqda 13.1 t.")


def task45():
    """Baholash noaniqligini tarqatish
    Usul: ko'paytma uchun nisbiy xatolar kvadratik qo'shiladi: σ_m/m ≈ √(0.15² + 0.30² + 0.15²); 10 000 ta normal taqsimotli Monte-Karlo namunasi bilan tekshirish."""
    V, rho = 13.8, 1600.0
    f, m, _ = _massa(rho)
    nis = math.sqrt(0.15 ** 2 + 0.30 ** 2 + 0.15 ** 2)
    print(f"m = V·f·ρ = {V}·{f:.2f}·{rho:.0f} = {m:.0f} kg (chegaralanmagan qiymat)")
    print(f"analitik: σ_m/m = {nis:.4f} -> m = {m:.0f} ± {m * nis:.0f} kg")
    rng = np.random.default_rng(0)
    N = 10_000
    mc_ = rng.normal(V, 0.15 * V, N) * rng.normal(f, 0.30 * f, N) * rng.normal(rho, 0.15 * rho, N)
    print(f"Monte-Karlo ({N} namuna): o'rtacha {mc_.mean():.0f} kg, σ = {mc_.std():.0f} kg (nisbiy {mc_.std() / mc_.mean():.4f})")
    print(f"   aniq formula (mustaqil ko'paytuvchilar): √((1+0.15²)(1+0.30²)(1+0.15²) − 1) = "
          f"{math.sqrt(1.0225 * 1.09 * 1.0225 - 1):.4f}")
    print(f"   5–95 persentil: {np.percentile(mc_, 5):.0f} … {np.percentile(mc_, 95):.0f} kg;  P(m > 15 t) = {(mc_ > 15000).mean() * 100:.1f}%")
    xulosa("chiziqli yaqinlashuv (36.7%) Monte-Karlo natijasidan biroz kichik, chunki xatolar 'kichik' emas — "
           "ikkinchi tartibli hadlar qo'shiladi. Noaniqlikning asosiy manbai — to'ldirish darajasi f (30%): massa "
           "bahosini yaxshilash uchun aynan uni aniqroq o'lchash kerak.")


def task46():
    """Metrik uzunlik bo'yicha transport sinfi
    Usul: uzunlik chegaralar bilan solishtiriladi (np.digitize, chegaralar 3 / 5.5 / 8 / 13 m); sinflar taqsimoti sanaladi."""
    L = [4.3, 4.7, 5.9, 7.8, 12.1, 16.5, 2.1, 4.9, 10.2]
    sinf = ["mototsikl", "yengil avtomobil", "mikroavtobus / kichik yuk", "avtobus / yuk mashinasi", "tirkamali yuk"]
    idx = np.digitize(L, [3, 5.5, 8, 13])
    jadval(["#", "uzunlik (m)", "sinf"], [[i + 1, L[i], sinf[idx[i]]] for i in range(len(L))])
    print("taqsimot:")
    jadval(["sinf", "soni", "ulushi (%)"], [[sinf[k], int((idx == k).sum()), (idx == k).mean() * 100] for k in range(5)], fmt="{:.1f}")
    xulosa("uzunlik bo'yicha qoida sodda va tushunarli, lekin chegaraga yaqin qiymatlarda (masalan 5.9 m — 5.5 m "
           "chegarasidan atigi 0.4 m) o'lchov xatosi sinfni o'zgartirib yuborishi mumkin; amalda u detektor sinfi bilan birga ishlatiladi.")


def task47():
    """Detektsiyalar bo'yicha sinflar taqsimoti va ulushlar
    Usul: ulush = soni / jami · 100%; og'ir transport = yuk mashinasi + avtobus; ustunli diagramma."""
    son = {"avtomobil": 1240, "yuk mashinasi": 210, "avtobus": 35, "mototsikl": 48, "velosiped": 12}
    jami = sum(son.values())
    jadval(["sinf", "soni", "ulushi (%)"], [[k, v, v / jami * 100] for k, v in son.items()], fmt="{:.2f}")
    ogir = son["yuk mashinasi"] + son["avtobus"]
    print(f"jami treklar = {jami};  og'ir transport ulushi = {ogir} / {jami} = {ogir / jami * 100:.2f}%")
    plt = plt_()
    plt.figure(figsize=(6.5, 3.8))
    b = plt.bar(list(son), list(son.values()), color=["#5b6ee1", "#e1795b", "#e1b45b", "#5bc0a8", "#a05be1"])
    for r, v in zip(b, son.values()):
        plt.text(r.get_x() + r.get_width() / 2, v + 12, f"{v / jami * 100:.1f}%", ha="center", fontsize=9)
    plt.ylabel("treklar soni")
    plt.title("Bir soatlik oqim tarkibi")
    savefig(plt)
    xulosa("oqimning 80% i yengil avtomobillar; og'ir transport ulushi 15.9% — yo'l qoplamasiga tushadigan yuklama "
           "va o'tkazuvchanlik hisoblarida aynan shu ko'rsatkich ishlatiladi.")


def task48():
    """Tezliklar taqsimoti va limit buzilishi
    Usul: np.random.default_rng(0).normal(104, 14, 200); ulushlar namunadan sanaladi, 85-persentil np.percentile bilan; nazariy qiymatlar normal taqsimotdan."""
    v = np.random.default_rng(0).normal(104, 14, 200)
    limit = 110
    print(f"namuna: o'rtacha {v.mean():.2f}, σ = {v.std(ddof=1):.2f}, min {v.min():.1f}, max {v.max():.1f} km/soat")
    Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    rows = [["limitdan (110) oshganlar ulushi (%)", (v > limit).mean() * 100, (1 - Phi((limit - 104) / 14)) * 100],
            ["85-persentil tezlik (km/soat)", np.percentile(v, 85), 104 + 1.03643 * 14],
            ["1.2·limit (132) dan oshganlar (%)", (v > 1.2 * limit).mean() * 100, (1 - Phi((1.2 * limit - 104) / 14)) * 100]]
    jadval(["ko'rsatkich", "namunada", "nazariy (normal)"], rows, fmt="{:.2f}")
    plt = plt_()
    plt.figure(figsize=(6.5, 3.8))
    plt.hist(v, bins=20, color="#5b6ee1", alpha=0.85)
    for x, c, lab in ((limit, "tab:red", "limit 110"), (np.percentile(v, 85), "tab:green", "85-persentil"), (1.2 * limit, "darkred", "1.2·limit")):
        plt.axvline(x, color=c, ls="--", label=lab)
    plt.xlabel("tezlik (km/soat)")
    plt.ylabel("avtomobillar soni")
    plt.legend()
    savefig(plt)
    xulosa("haydovchilarning uchdan biriga yaqini limitdan oshadi, 85-persentil (~119 km/soat) limitdan yuqori — "
           "yo'l muhandisligi nuqtai nazaridan limit real oqim tezligidan past qo'yilgan yoki nazorat kuchaytirilishi kerak. "
           f"Qo'pol buzuvchilar (> 132) namunada {rows[2][1]:.1f}%, nazariy {rows[2][2]:.1f}% — 200 ta o'lchovda taqsimot dumidagi ulushlar ishonchsiz.")


def task49():
    """Yuk mashinasining yo'lga yuklamasi (o'q bosimi)
    Usul: umumiy massa = o'z massasi + yuk (44-topshiriq, qum); old o'q 35%, orqa o'q 65%; orqa o'q 11.5 t chegarasi bilan solishtiriladi."""
    _, xom, m = _massa(1600)
    ozi = 7500.0
    rows = []
    for nom, yuk in (("44-topshiriq bahosi (15 t bilan chegaralangan)", m), ("chegaralanmagan hisob V·f·ρ", xom)):
        jami = ozi + yuk
        orqa = 0.65 * jami / 1000
        rows.append([nom, yuk / 1000, jami / 1000, 0.35 * jami / 1000, orqa, orqa - 11.5, "OSHGAN" if orqa > 11.5 else "me'yorda"])
    jadval(["holat", "yuk (t)", "umumiy (t)", "old o'q (t)", "orqa o'q (t)", "11.5 t dan farq (t)", "baho"], rows, fmt="{:.2f}")
    ruxsat = 11.5 / 0.65 - ozi / 1000
    print(f"orqa o'q 11.5 t dan oshmasligi uchun yuk ≤ 11.5/0.65 − 7.5 = {ruxsat:.2f} t bo'lishi kerak")
    xulosa("15 t qum bilan orqa o'qqa 14.6 t tushadi — ruxsat etilgan 11.5 t dan 3.1 t (27%) ko'p. Yo'l qoplamasining "
           "yemirilishi o'q yuklamasining taxminan to'rtinchi darajasiga proporsional, ya'ni bu ortiqcha yuk zararni ~2.6 marta oshiradi.")


def task50():
    """Haqiqiy rasmda transport turini aniqlash va o'lcham nisbati
    Usul: YOLO("yolo11n.pt") bilan bus va person qutilari; avtobus eni/bo'yi nisbati; masshtab = 1.7 m / odamlar o'rtacha balandligi (px) -> avtobus balandligi metrda (TAXMIN)."""
    img, res, xyxy, nomlar, conf = _yolo_bashorat("yolo11n.pt")
    avt = [i for i, n in enumerate(nomlar) if n == "bus"]
    odam = [i for i, n in enumerate(nomlar) if n == "person"]
    if not avt or not odam:
        raise SystemExit("XATO: rasmda avtobus yoki odam topilmadi — nisbatni hisoblab bo'lmaydi.")
    b = xyxy[max(avt, key=lambda i: conf[i])]
    w, h = b[2] - b[0], b[3] - b[1]
    H = img.shape[0]
    toliq = [i for i in odam if xyxy[i, 3] < H - 5 and (xyxy[i, 3] - xyxy[i, 1]) > 0.5 * max(xyxy[j, 3] - xyxy[j, 1] for j in odam)]
    toliq = toliq or odam
    bal = np.array([xyxy[i, 3] - xyxy[i, 1] for i in toliq])
    jadval(["odam #", "ishonch", "balandlik (px)", "pastki chet y"], [[i, conf[i], xyxy[i, 3] - xyxy[i, 1], xyxy[i, 3]] for i in odam], fmt="{:.2f}")
    print(f"avtobus qutisi: eni {w:.0f} px, bo'yi {h:.0f} px, eni/bo'yi = {w / h:.3f}")
    print(f"to'liq ko'ringan odamlar: {len(toliq)} ta, o'rtacha balandligi {bal.mean():.1f} px -> masshtab {1.7 / bal.mean() * 100:.3f} sm/px")
    print(f"avtobus qutisi balandligi ≈ {h * 1.7 / bal.mean():.2f} m (TAXMIN: bir xil chuqurlik farazi)")
    xulosa("baho qo'pol: (1) odamlar avtobusdan kameraga yaqinroq turibdi, shuning uchun ular kattaroq ko'rinadi va "
           "avtobus balandligi kamaytirib baholanadi; (2) odam bo'yi 1.7 m — faraz; (3) quti obyektning aniq chegarasi "
           "emas, avtobus esa kadrga to'liq sig'magan bo'lishi mumkin. Ishonchli o'lcham uchun yer tekisligi gomografiyasi yoki chuqurlik kerak.")


TASKS = {int(k[4:]): v for k, v in list(globals().items()) if k.startswith("task") and k[4:].isdigit()}

if __name__ == "__main__":
    mc.run_tasks(TASKS, "M2", "Mavzu 2. Tasvirni tushunish va sahna tahlili (50 ta topshiriq)")
