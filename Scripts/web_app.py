# -*- coding: utf-8 -*-
"""
web_app.py — barcha topshiriqlarni (Video tahlili: 60 ta, Optika: 60 ta, 3D rekonstruksiya: 50 ta,
Sahna tahlili: 50 ta) brauzerda ko'rish va ishga tushirish paneli.

Ishga tushirish (qo'shimcha kutubxona kerak emas):
    python Scripts/web_app.py
Brauzer o'zi ochiladi: http://127.0.0.1:8000
Boshqa port:  python Scripts/web_app.py --port 8080

Panel har bir topshiriqni alohida jarayonda (`part*.py --task N`) ishga tushiradi,
jurnalni jonli ko'rsatadi va Output_Video/ dagi natijalarni (video, rasm, jadval,
JSON) shu sahifaning o'zida ochadi.
"""
import argparse
import ast
import importlib.util
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
OUT_DIR = ROOT / "Output_Video"
VIDEO_DIR = ROOT / "Video"
OUT_DIR.mkdir(exist_ok=True)
VIDEO_DIR.mkdir(exist_ok=True)
OPT_OUT = ROOT / "Output_Optika"           # "Optika" kategoriyasi natijalari (alohida papka)
UP_DIR = ROOT / "Uploads"                  # "Optika" kategoriyasi media fayllari
OPT_OUT.mkdir(exist_ok=True)
UP_DIR.mkdir(exist_ok=True)
STATE_FILE = OUT_DIR / ".web_state.json"
DL_VIDEO, DL_OPTIKA, DL_M = 0, 100, 200    # "yuklab olish" ishlari uchun maxsus raqamlar
# Paneldan o'rnatish mumkin bo'lgan kutubxonalar. Ro'yxat qat'iy: so'rovda faqat raqam keladi,
# paket nomlari hech qachon brauzerdan olinmaydi.
INSTALL = {
    901: ("OpenCV, NumPy", ["opencv-python", "numpy"]),
    902: ("pandas, matplotlib", ["pandas", "matplotlib"]),
    903: ("scipy", ["scipy"]),
    904: ("ultralytics (YOLO)", ["ultralytics", "lapx"]),
    905: ("torch + transformers", ["torch", "transformers"]),
    906: ("scikit-learn, scikit-image", ["scikit-learn", "scikit-image"]),
}
INSTALL_FFMPEG = 907                         # faqat Windows: winget orqali
JOBS = (DL_VIDEO, DL_OPTIKA, DL_M, *INSTALL, INSTALL_FFMPEG)

# Kategoriyalar bir-biridan mustaqil: o'z skriptlari, o'z natija papkasi, o'z raqamlanishi
CATS = [
    {"id": "video", "title": "Video tahlili", "sub": "FFmpeg, YOLO + ByteTrack, CLIP · 01–60"},
    {"id": "optika", "title": "Optika", "sub": "optik oqim, kuzatish va tezlik, stereo 3D · 1.1–3.20"},
]

PARTS = [
    {"id": 1, "file": "part1_ffmpeg.py", "range": (1, 20),
     "title": "1-qism: Video asoslari va FFmpeg"},
    {"id": 2, "file": "part2_tracking.py", "range": (21, 40),
     "title": "2-qism: Aniqlash, kuzatish, sanash"},
    {"id": 3, "file": "part3_emotion.py", "range": (41, 60),
     "title": "3-qism: Emotsiyalarni aniqlash"},
]
for _p in PARTS:
    _p.update(cat="video", base=0, out=OUT_DIR, url="/files/")

sys.path.insert(0, str(SCRIPTS))
try:
    import optika_meta as OPT
except ImportError:                          # optika fayllari bo'lmasa panel faqat eski 60 ta bilan ishlaydi
    OPT = None
if OPT is not None:
    for _sec, (_file, _title) in sorted(OPT.SECTIONS.items()):
        _base = 100 + (_sec - 1) * 20
        PARTS.append({"id": 3 + _sec, "file": _file, "range": (_base + 1, _base + 20), "title": _title,
                      "cat": "optika", "base": _base, "sec": _sec, "out": OPT_OUT, "url": "/ofiles/"})

# "3D rekonstruksiya" (M1) va "Sahna tahlili" (M2): har biri alohida skript, alohida natija papkasi
try:
    import m_meta as MM
except ImportError:                          # m_* fayllari bo'lmasa panel oldingi kategoriyalar bilan ishlaydi
    MM = None
M_DATA = ROOT / (MM.DATA_DIR if MM is not None else "M_Data")
FILE_ROUTES = {}                             # url prefiksi -> papka (yangi kategoriyalar natijalari)
if MM is not None:
    M_DATA.mkdir(exist_ok=True)
    for _c in MM.CATS:
        _out = ROOT / _c["out"]
        _out.mkdir(exist_ok=True)
        _url = "/%sfiles/" % _c["id"]
        FILE_ROUTES[_url] = _out
        CATS.append({"id": _c["id"], "title": _c["title"], "sub": _c["sub"]})
        for _a, _b, _title in _c["parts"]:
            PARTS.append({"id": len(PARTS) + 1, "file": _c["file"], "range": (_c["base"] + _a, _c["base"] + _b),
                          "title": _title, "cat": _c["id"], "base": _c["base"], "key": _c["key"],
                          "out": _out, "url": _url})

# "Deep Learning asoslari": DL_Lab/exercises/ dagi mashqlar (17-34) va ikki misol to'plami; ro'yxatda birinchi turadi
DL_JSON = ROOT / "DL_Lab" / "exercises.json"
DL_OUT = ROOT / "Output_DL"
DL_BASE = 400
DLX = {}                                      # panel raqami -> mashq tavsifi (exercises.json dan)
DL_NEEDS = {}
if DL_JSON.is_file() and (SCRIPTS / "dl_lab.py").is_file():
    try:
        _dl = json.loads(DL_JSON.read_text(encoding="utf-8"))
        DLX = {DL_BASE + int(k): v for k, v in _dl.get("exercises", {}).items()}
    except (ValueError, OSError):
        DLX = {}
if DLX:
    DL_OUT.mkdir(exist_ok=True)
    FILE_ROUTES["/dlfiles/"] = DL_OUT
    CATS.insert(0, {"id": "dl", "title": "Deep Learning asoslari",
                    "sub": "neyron, backpropagation, optimizatorlar, raqamli tasvir, CNN · DL.17–DL.36"})
    _dl_parts = [(17, 30, "1–2-mavzu: Neyron, backpropagation va optimizatsiya"),
                 (31, 33, "3-mavzu: Computer Vision va raqamli tasvirlar"),
                 (34, 34, "4-mavzu: CNN arxitekturasi va MNIST"),
                 (35, 36, "Misollar: M01 Camera va M02 Digital")]
    _new = [{"id": len(PARTS) + 1 + _i, "file": "dl_lab.py", "range": (DL_BASE + _a, DL_BASE + _b), "title": _t,
             "cat": "dl", "base": DL_BASE, "key": "DL", "out": DL_OUT, "url": "/dlfiles/"}
            for _i, (_a, _b, _t) in enumerate(_dl_parts)]
    PARTS[:0] = _new
    for _k in (17, 18, 19, 23, 24, 25, 26, 27, 29, 30, 36):
        DL_NEEDS.setdefault(DL_BASE + _k, []).append("torch")
    for _k in (22, 23, 28, 30):
        DL_NEEDS.setdefault(DL_BASE + _k, []).append("scikit-learn")
    for _k in (35, 36):
        DL_NEEDS.setdefault(DL_BASE + _k, []).append("scikit-image")
ALL_TASKS = [n for _p in PARTS for n in range(_p["range"][0], _p["range"][1] + 1)]

# Har bir topshiriqning maqsadi (qo'llanmadagi "Maqsad" bandining qisqa bayoni)
GOALS = {
    1: "Kirish videosining kodek nomi, ruxsati, FPS qiymati, davomiyligi va bitreytini ffprobe orqali avtomatik ajratib olish.",
    2: "Har bir kadrning nazariy (frame_idx / fps) va haqiqiy (POS_MSEC) vaqt tamg'asini solishtirib, video CFR yoki VFR ekanini aniqlash.",
    3: "Videodan har sekundda 2 ta kadrni yuqori sifatli JPG rasm sifatida ajratib olish.",
    4: "OpenCV mp4v kodekida yozgan videoni brauzerda xatosiz ochiladigan H.264 (yuv420p) formatiga o'tkazish.",
    5: "Videoning 3-sekundidan boshlab 8 sekundlik qismini qayta kodlamasdan (sifat yo'qotmasdan) kesib olish.",
    6: "Bir xil CRF=23 sifatida libx264 va libx265 kodeklarining fayl hajmi va kodlash vaqtini taqqoslash.",
    7: "CRF 18, 23, 28 qiymatlarida fayl hajmi hamda SSIM/PSNR sifat metrikalari qanday o'zgarishini o'lchash.",
    8: "Videoni tomonlar nisbatini buzmasdan kengligi 640 pikselga kichraytirish (scale=640:-2).",
    9: "Videodan ovozni WAV formatida ajratib, balandligini EBU R128 bo'yicha -16 LUFS ga me'yorlashtirish.",
    10: "Video, audio trek va .srt subtitrni bitta MP4 faylga sinxron birlashtirish (burn-in).",
    11: "Ketma-ket kadrlar farqi orqali harakat energiyasini hisoblab, vaqt bo'yicha grafigini chizish.",
    12: "Farneback zich optik oqimi bilan har bir piksel harakat yo'nalishi va tezligini HSV ranglarida ko'rsatish.",
    13: "HSV gistogramma korrelyatsiyasi 0.65 dan pastga tushgan kadrlarni sahna almashinuvi sifatida topish.",
    14: "Bir xil parametrli bir nechta videoni concat ro'yxati orqali qayta kodlamasdan bitta faylga ulash.",
    15: "Videoning pastki o'ng burchagiga jonli sekundomer, yuqori o'ng burchagiga PNG logotip joylashtirish.",
    16: "MOG2 fon ayirish usuli bilan faqat harakatlanayotgan obyektlarning oq-qora niqobini olish.",
    17: "Videoni yield generatori bilan kadr-bakadr o'qib, ro'yxatga yig'ish usuliga nisbatan RAM sarfini solishtirish.",
    18: "GPU (h264_nvenc) va CPU (libx264) kodlash tezliklarini o'lchab taqqoslash. NVIDIA GPU kerak.",
    19: "vid_stride = 1, 2, 3, 5 qiymatlarida ishlash vaqti va aniqlangan noyob ID lar sonini solishtirish.",
    20: "Papkadagi barcha videolarni 1280x720, 25 FPS, H.264 standartiga keltirish va jurnal yozish.",
    21: "YOLOv8n bilan har bir kadrdagi obyektlarni aniqlab, ramka va ishonchlilik qiymatini chizish.",
    22: "Obyektlarni Odam (yashil), Hayvon (to'q sariq) va Obyekt (ko'k) toifalariga ajratib ranglash.",
    23: "Kadrdagi odam, hayvon va obyektlar sonini yarim shaffof HUD panelida ko'rsatish.",
    24: "ByteTrack yordamida har bir obyektga kadrlar davomida o'zgarmaydigan #ID biriktirish.",
    25: "Kadrdagi joriy son va video boshidan beri ko'ringan noyob obyektlar sonini birga sanash.",
    26: "1-2 kadrda paydo bo'lib yo'qoladigan soxta aniqlashlarni noyob hisobdan chiqarib tashlash.",
    27: "Belgilangan chiziqni kesib o'tgan odam va transportni yo'nalish bo'yicha (KIRDI / CHIQDI) sanash.",
    28: "Ko'pburchak zona ichiga kirgan har bir odam u yerda necha sekund qolganini hisoblash.",
    29: "Har bir obyekt ortidan oxirgi 30 kadrdagi harakat izini chizish.",
    30: "Oxirgi 5 kadrdagi siljish va FPS asosida har bir obyekt tezligini px/s da baholash.",
    31: "ByteTrack va BoT-SORT trackerlarining tezligi va ID barqarorligini bir xil videoda solishtirish.",
    32: "Odamlar juftliklari orasidagi masofani o'lchab, 110 px dan yaqinlarini qizil chiziq bilan belgilash.",
    33: "Butun video davomida obyektlar eng ko'p bo'lgan hududlarni issiqlik xaritasida ko'rsatish.",
    34: "Maxfiylik uchun videodagi barcha odamlarni Gaussian Blur bilan xiralashtirish.",
    35: "Uzoq videodan faqat hayvonlar ko'ringan oraliqlarni alohida kliplarga kesish. Hayvonli video kerak.",
    36: "FP16 va FP32 rejimlarida maksimal VRAM sarfini solishtirish, eskirgan ID larni keshdan tozalash. GPU kerak.",
    37: "Kadrlarni 1 tadan va 8 tadan paket qilib modelga uzatishning umumiy tezligini taqqoslash.",
    38: "YOLOv8n, s va m modellarining o'rtacha inferens vaqti va aniqlangan obyektlar sonini solishtirish.",
    39: "Kadr-bakadr sonlarni counts.csv ga, har bir ID ning birinchi va oxirgi kadrini tracks.json ga yozish.",
    40: "counts.csv asosida ikki panelli dinamika grafigi va Markdown hisobot yaratish.",
    41: "CLIP modelini TensorFlow/Kerassiz yuklab, ehtimolliklar yig'indisi 1.0 ekanini tekshirish.",
    42: "Odam ramkasidan yuzni qirqib olish; yuz topilmasa ramkaning yuqori 55% qismini tanlash.",
    43: "Videodagi har bir odam holatini 6 sinfga (Xursand, Xafa, Jahldor, Hayratda, Qorqqan, Neytral) ajratish.",
    44: "Videodagi hayvonlar holatini 5 sinfga (Quvnoq, Jahldor, Qorqqan, Xafa, Xotirjam) ajratish. Hayvonli video kerak.",
    45: "Emotsiyani har kadrda emas, har 10 kadrda yangilab, tezlik qancha oshishini o'lchash.",
    46: "Emotsiya ehtimollik vektorini EMA (alpha=0.6) bilan silliqlab, yorliq sakrashlarini kamaytirish.",
    47: "Har bir #ID butun video davomida qaysi emotsiyada eng ko'p bo'lganini aniqlash.",
    48: "HUD panelida ayni damda kadrda nechta odam qaysi emotsiyada ekanini ko'rsatish.",
    49: "Ramka rangini emotsiyaga moslash: Xursand - yashil, Jahldor - qizil, Xafa - ko'k, Neytral - kulrang.",
    50: "Ijobiy va salbiy holatlar farqidan -1..+1 oralig'idagi kayfiyat indeksini hisoblab grafigini chizish.",
    51: "Jahldor holati conf > 0.65 bilan aniqlanganda kadrni qizil ramka bilan saqlash.",
    52: "Odam va hayvon orasidagi masofa 150 px dan kamayganda ikkalasining emotsiyasini qayd etish. Hayvonli video kerak.",
    53: "Qisqa va batafsil CLIP promptlarining o'rtacha top-1 ishonchlilik qiymatini taqqoslash.",
    54: "CLIP base va large modellarining VRAM sarfi, tezligi va bashoratlarini solishtirish.",
    55: "Har bir #ID ning eng ishonchli kadr parchasini emotsiya nomli papkalarga saqlash.",
    56: "Nechta noyob odam va hayvon qaysi dominant emotsiyaga ega ekanini kesishma jadvalda jamlash.",
    57: "Video davomida emotsiyalar ulushi qanday o'zgarganini qatlamli soha grafigida ko'rsatish.",
    58: "Har 2 sekundlik oraliqdagi asosiy emotsiyalarni .srt subtitr fayliga yozish.",
    59: "Barcha bosqichlarni VideoMultimodalAnalyzer klassiga (load_models, process_video, export_reports) birlashtirish.",
    60: "Butun konveyerni ishga tushirib, video, jadval, grafik va JSON natijalarini bitta ZIP arxivga jamlash.",
}

# Har bir topshiriqning bajarish ketma-ketligi (qo'llanmadagi qadamlarning qisqa bayoni)
STEPS = {
    1: ["ffprobe ni JSON chiqishi bilan ishga tushirish", "codec_type == 'video' oqimini ajratish", "r_frame_rate kasrini o'nlik songa o'tkazish", "Natijani JSON faylga saqlash"],
    2: ["Videoni cv2.VideoCapture bilan ochish, nazariy vaqt = frame_idx / fps", "Har kadrda CAP_PROP_POS_MSEC dan haqiqiy vaqtni o'qish", "Ikkala vaqt farqini CSV ga yozish"],
    3: ["extracted_frames papkasini yaratish", "ffmpeg -vf fps=2 -q:v 2 bilan kadrlarni ajratish", "Rasmlar soni davomiylik x 2 ga tengligini tekshirish"],
    4: ["OpenCV VideoWriter bilan qisqa xom video (raw.mp4) yaratish", "libx264, yuv420p, crf 23, +faststart bilan konvertatsiya qilish", "Natijani brauzerda ijro etib tekshirish"],
    5: ["time.time() bilan vaqtni o'lchash", "ffmpeg -ss 3 -t 8 -c copy bilan kesish", "Klip davomiyligini ffprobe bilan tasdiqlash"],
    6: ["Videoni libx264 -crf 23 bilan kodlash va vaqtini yozish", "Xuddi shu videoni libx265 -crf 23 bilan kodlash", "Hajm (KB) va siqish foizini jadvalga chiqarish"],
    7: ["CRF 18, 23, 28 uchun 3 ta siqilgan video yaratish", "Har birini asl video bilan ssim va psnr filtrlari orqali solishtirish", "Hajm va sifat qiymatlarini CSV ga saqlash"],
    8: ["ffmpeg -vf scale=640:-2 bilan kichraytirish", "Yangi balandlik juft son ekanini ffprobe bilan tekshirish"],
    9: ["Ovozni pcm_s16le, 44100 Hz WAV sifatida ajratish", "loudnorm=I=-16:TP=-1.5:LRA=11 bilan me'yorlashtirish", "Oldingi va keyingi LUFS qiymatini o'lchash"],
    10: ["Kamida 3 ta vaqt oralig'iga ega captions.srt yaratish", "Video, audio va subtitles filtrini bitta buyruqda birlashtirish"],
    11: ["Kadrlarni kulrang va Gaussian Blur (5x5) holatiga o'tkazish", "Har kadr uchun absdiff(prev, curr).mean() ni hisoblash", "Vaqt bo'yicha grafikni PNG ga saqlash"],
    12: ["calcOpticalFlowFarneback bilan siljish vektorlarini hisoblash", "cartToPolar: burchak -> Hue, uzunlik -> Value", "Natijaviy videoni saqlash"],
    13: ["Har kadrning normallashtirilgan HSV gistogrammasini hisoblash", "Oldingi kadr bilan korrelyatsiya 0.65 dan past bo'lsa, kesish deb belgilash", "Kesish nuqtalarini JSON ga yozish"],
    14: ["Bir xil parametrli kliplar tayyorlash", "concat_list.txt ga file 'clip.mp4' qatorlarini yozish", "ffmpeg -f concat -safe 0 -c copy bilan ulash"],
    15: ["PNG logotip yaratish", "filter_complex ichida overlay va drawtext (pts:hms) ni birlashtirish", "Natijani eksport qilish"],
    16: ["createBackgroundSubtractorMOG2(history=300, varThreshold=25) yaratish", "Har kadrga apply() va morfologik ochish qo'llash", "Niqob videosini saqlash"],
    17: ["stream_frames() generator funksiyasi va kontekst menejer yozish", "tracemalloc bilan ro'yxat va generator usullarining maksimal RAM sarfini o'lchash"],
    18: ["ffmpeg -encoders ro'yxatida nvenc borligini tekshirish", "Bir xil videoni libx264 va h264_nvenc bilan kodlash", "Umumiy vaqt va ms/kadr ni taqqoslash"],
    19: ["model.track() ni vid_stride = 1, 2, 3, 5 bilan ishga tushirish", "Har rejim uchun vaqt va noyob ID sonini jadvalga yozish"],
    20: ["Papkadagi har bir videoni avval ffprobe bilan tekshirish", "Faqat standartga mos kelmaganlarini konvertatsiya qilish", "Har amalni pipeline.log ga yozish"],
    21: ["YOLO('yolov8n.pt') ni yuklash, conf=0.30 bilan kadr-bakadr o'qish", "Har obyekt ustiga 'sinf: conf' yozuvini chizish", "Videoni H.264 formatda saqlash"],
    22: ["person_id va animal_ids to'plamini yuklash", "Har obyektga toifa rangi va o'zbekcha nom berish", "Videoni eksport qilish"],
    23: ["Kadr nusxasida (10,10)-(350,165) to'q to'rtburchak chizish", "addWeighted bilan shaffoflik berish", "Kadr raqami va toifalar sonini yozish"],
    24: ["model.track(frame, persist=True, tracker='bytetrack.yaml') ni chaqirish", "box.id mavjudligini tekshirib, ramkaga #ID qo'shish"],
    25: ["Har toifa uchun noyob ID to'plamlarini e'lon qilish", "Joriy sonni har kadrda noldan sanash, ID larni set.add bilan jamlash", "HUD da JORIY | NOYOB ustunlarini ko'rsatish"],
    26: ["Har ID uchun track_hits hisoblagichini yuritish", "Faqat hits >= 3 bo'lganda ID ni noyob to'plamga qo'shish", "Filtrsiz va filtrli natijalar farqini qayd etish"],
    27: ["Har ID ning oldingi va joriy markazini saqlash", "Vektor ko'paytma belgisi o'zgarishidan kesib o'tish va yo'nalishni aniqlash", "Har ID ni faqat bir marta sanash (counted_ids)"],
    28: ["pointPolygonTest bilan obyekt zona ichidaligini tekshirish", "Zonadagi kadrlar sonini FPS ga bo'lib sekundga o'tkazish", "Natijani dwell_time.json ga saqlash"],
    29: ["defaultdict(deque(maxlen=30)) tuzilmasini yaratish", "Har kadrda obyektning pastki markazini navbatga qo'shish", "cv2.polylines bilan izni chizish"],
    30: ["Oxirgi k=5 kadr orasidagi Yevklid masofasini hisoblash", "v = d * FPS / k formulasi bilan tezlikni topib, ramka ustiga yozish"],
    31: ["Videoni bytetrack.yaml bilan qayta ishlash: vaqt va noyob ID soni", "botsort.yaml bilan takrorlash", "Ikkala natijani jadvalda solishtirish"],
    32: ["Kadrdagi barcha odamlar markazlarini ro'yxatga olish", "itertools.combinations bilan juftliklar masofasini o'lchash", "d < 110 px bo'lsa qizil chiziq chizish va sanash"],
    33: ["Kadr o'lchamidagi nol matritsa yaratish", "Har kadrda obyektlar sohasiga +1 qo'shish", "Normallashtirib, COLORMAP_JET bilan oxirgi kadr ustiga tushirish"],
    34: ["classes=[0] filtri bilan faqat odamlarni aniqlash", "Har ramka ichiga GaussianBlur((51,51), 30) qo'llash"],
    35: ["Kadrda hayvon bo'lsa vaqtinchalik VideoWriter ni ochish", "Hayvon chiqib ketgach 15 kadr o'tgach klipni yopish"],
    36: ["Modelni half=True va torch.inference_mode() bilan ishga tushirish", "100 kadr ko'rinmagan ID larni keshdan o'chirish", "FP32 va FP16 maksimal VRAM sarfini solishtirish"],
    37: ["8 ta kadrni ro'yxatga yig'ib, modelga bitta chaqiruvda uzatish", "batch=1 va batch=8 umumiy FPS ini taqqoslash"],
    38: ["Har modelni bir xil 200 kadrda ishga tushirish", "O'rtacha inferens vaqti va obyektlar sonini CSV ga yozish"],
    39: ["Har kadr uchun vaqt, joriy va noyob sonlarni counts.csv ga yozish", "Har ID ning birinchi va oxirgi kadrini tracks.json ga saqlash"],
    40: ["Chap grafikda joriy, o'ngda kumulyativ noyob sonlarni chizish", "Grafikni PNG ga, asosiy raqamlarni Markdown jadvalga yozish"],
    41: ["CLIPModel va CLIPProcessor ni yuklash", "Bitta test tasvirida softmax ehtimolliklar yig'indisi 1.0 ekanini tekshirish"],
    42: ["get_person_roi(crop) da avval Haar yuz detektorini ishga tushirish", "Yuz topilmasa ramkaning yuqori 55% qismini qaytarish", "Kirish tasviri bo'sh emasligini kafolatlash"],
    43: ["6 ta matn promptini CLIP modeliga uzatish", "Eng yuqori ehtimolli sinf va conf ni odam ramkasi ustiga yozish"],
    44: ["Sinf hayvon bo'lsa ramkani safe_crop bilan qirqish", "Hayvon promptlari bilan holatni aniqlab, ramkada ko'rsatish"],
    45: ["Oxirgi yangilanishdan 10 kadr o'tgandagina CLIP ni chaqirish", "Oraliq kadrlarda keshdagi emotsiyani ko'rsatish", "INTERVAL=1 va INTERVAL=10 vaqtini solishtirish"],
    46: ["Har track_id uchun ehtimollik vektorini saqlash", "Yangi natijani alpha=0.6 vazn bilan qo'shib, argmax olish"],
    47: ["Har kadrda ID ning emotsiya hisoblagichini oshirish", "Video tugagach most_common(1) holatini JSON ga yozish"],
    48: ["Har kadrda odam va hayvon emotsiya hisoblagichlarini to'ldirish", "HUD da 'Odamlar: 4 [Neytral:3, Xursand:1]' ko'rinishida chiqarish"],
    49: ["Har emotsiya uchun BGR rang kodini belgilash", "Ramka va yozuv fonini joriy emotsiya rangida chizish"],
    50: ["Index = (N_ijobiy - N_salbiy) / max(N_jami, 1) ni hisoblash", "Vaqt bo'yicha indeks grafigini PNG ga chizish"],
    51: ["emo == 'Jahldor' va conf > 0.65 shartini tekshirish", "Kadr chetiga qizil chiziq tortib, Alerts papkasiga saqlash"],
    52: ["Kadrdagi odam va hayvon markazlari orasidagi masofani hisoblash", "Masofa < 150 px bo'lsa sariq chiziq chizish va hodisani JSON ga yozish"],
    53: ["Oddiy va batafsil promptlar bilan CLIP ehtimolliklarini o'lchash", "O'rtacha top-1 ishonchlilik qiymatlarini taqqoslash"],
    54: ["Ikkala modelni bir xil 100 ta tasvirda sinash", "Maksimal VRAM va 1 tasvir uchun o'rtacha vaqtni jadvalga yozish"],
    55: ["Har ID uchun eng yuqori conf li tasvir parchasini eslab qolish", "Video yakunida emotsiya nomli papkalarga saqlash"],
    56: ["JSON dagi ID yozuvlarini Pandas DataFrame ga yuklash", "pd.crosstab(category, dominant_emotion) jadvalini CSV ga saqlash"],
    57: ["Har sekund uchun har bir emotsiya sonini ajratish", "plt.stackplot bilan grafik chizib, PNG ga saqlash"],
    58: ["Sekundlarni HH:MM:SS,mmm formatiga o'tkazuvchi funksiya yozish", "Har 2 sekundlik blokni SRT blok sifatida faylga yozish"],
    59: ["Klassni load_models(), process_video(), export_reports() metodlari bilan yozish", "Barcha sozlamalarni tashqi JSON fayldan o'qish"],
    60: ["Videoni to'liq qayta ishlab, mp4, csv, json va png natijalarni yaratish", "Hammasini Final_Submission.zip arxiviga joylash"],
}

# Topshiriq natijalari (Output_Video/ ga nisbatan; oxirida "/" bo'lsa — papka)
OUTPUTS = {
    1: ["video_metadata.json"], 2: ["timestamps_check.csv"], 3: ["extracted_frames/"],
    4: ["browser_ready.mp4", "raw.mp4"], 5: ["fast_clip.mp4"],
    6: ["codec_comparison.csv", "out_h264.mp4", "out_h265.mp4"], 7: ["crf_analysis.csv"],
    8: ["scaled_640.mp4"], 9: ["raw_audio.wav", "norm_audio.wav"],
    10: ["final_subtitled.mp4", "captions.srt"], 11: ["motion_energy.png"],
    12: ["optical_flow.mp4"], 13: ["scene_cuts.json", "merged.mp4"],
    14: ["merged.mp4", "concat_list.txt"], 15: ["watermarked.mp4"], 16: ["mog2_mask.mp4"],
    17: ["memory_comparison.csv"], 18: ["nvenc_vs_cpu.csv"], 19: ["vid_stride_analysis.csv"],
    20: ["pipeline.log", "Standardized/"],
    21: ["task21_det.mp4"], 22: ["task22_categorized.mp4"], 23: ["task23_hud.mp4"],
    24: ["task24_track_ids.mp4"], 25: ["task25_current_unique.mp4", "counts.csv"],
    26: ["task26_filtered.mp4", "min_track_filter.csv"],
    27: ["task27_line_crossing.mp4", "line_crossing.json"],
    28: ["task28_dwell.mp4", "dwell_time.json"], 29: ["task29_trails.mp4"],
    30: ["task30_speed.mp4", "speed_max.json"], 31: ["tracker_comparison.csv"],
    32: ["task32_social_distance.mp4"], 33: ["video_heatmap.png"],
    34: ["task34_privacy_blur.mp4"], 35: ["Animal_Clips/"], 36: ["fp16_vram.csv"],
    37: ["batch_benchmark.csv"], 38: ["model_comparison.csv"],
    39: ["counts.csv", "tracks.json"], 40: ["dynamics.png", "report_part2.md"],
    41: [], 42: ["ROI_Samples/"], 43: ["multimodal_emotion.mp4", "emotion_log.csv"],
    44: ["Animals/task44_animal_emotions.mp4", "Animals/unique_entities_summary.json"],
    45: ["emotion_cache_benchmark.csv"], 46: ["ema_smoothing.csv"], 47: ["summary.json"],
    48: ["multimodal_emotion.mp4"], 49: ["multimodal_emotion.mp4"],
    50: ["mood_index.png", "mood_index.csv"], 51: ["Alerts/", "alerts.json"],
    52: ["Animals/task52_interactions.mp4", "interactions.json"],
    53: ["prompt_engineering.csv"], 54: ["clip_base_vs_large.csv"], 55: ["Sorted_Crops/"],
    56: ["emotion_crosstab.csv"], 57: ["emotion_timeline.png"], 58: ["auto_emotions.srt"],
    59: ["Analyzer_Demo/analyzer_demo.mp4", "Analyzer_Demo/summary.json"],
    60: ["Final_Submission.zip"],
}

KINDS = {".mp4": "video", ".webm": "video", ".png": "image", ".jpg": "image", ".jpeg": "image",
         ".csv": "csv", ".json": "json", ".wav": "audio", ".srt": "text", ".md": "text",
         ".log": "text", ".txt": "text"}
MAX_DIR_ITEMS = 24
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MAX_UPLOAD = 2 * 1024 ** 3                       # 2 GB
PREVIEW_DIR = OUT_DIR / ".previews"

STREET = "street_person_bicycle_car.mp4"
PEDESTRIANS = "pedestrians_walking.mp4"
FACES = "face_demographics_walking.mp4"
ANIMAL = "animal"                                # nomida animal/hayvon bo'lgan video

# Har bir topshiriqning standart kirish videosi
INPUTS = {n: STREET for n in (1, 2, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 21, 22, 23, 24,
                              25, 26, 27, 28, 29, 30, 33, 36, 37, 38, 39)}
INPUTS.update({n: PEDESTRIANS for n in (3, 12, 31, 32, 34)})
INPUTS.update({n: FACES for n in (41, 42, 43, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56, 57,
                                  58, 59, 60)})
INPUTS.update({n: ANIMAL for n in (35, 44, 52)})
# Bitta kirish videosiga bog'lanmagan topshiriqlar
NO_SINGLE_INPUT = {
    4: "Bu topshiriq kirish videosini o'zi yaratadi (OpenCV bilan sintetik raw.mp4).",
    13: "Bu topshiriq ./Video/ papkasidagi videolardan ulangan merged.mp4 da ishlaydi.",
    14: "Bu topshiriq ./Video/ papkasidagi birinchi 3 ta videodan klip kesib ulaydi.",
    20: "Bu topshiriq ./Video/ papkasidagi barcha videolarni qayta ishlaydi.",
    40: "Bu topshiriq videodan emas, 39-topshiriq yaratgan counts.csv dan foydalanadi.",
}

GIVEN, MEDIA = {}, {}                        # faqat Optika: kirish tavsifi va media turi
if OPT is not None:
    for (_sec, _k), (_inp, _exp, _guide, _outs, _media) in OPT.T.items():
        _n = 100 + (_sec - 1) * 20 + _k
        GIVEN[_n], GOALS[_n], STEPS[_n], OUTPUTS[_n], MEDIA[_n] = _inp, _exp, [_guide], _outs, _media


M_IN = {}                                    # M1/M2: kirish rasmlari yoki "fayl kerak emas" izohi
if MM is not None:
    for _c in MM.CATS:
        for _k in range(1, 51):
            _n, _key = _c["base"] + _k, (_c["key"], _k)
            GOALS[_n] = MM.STATEMENTS.get(_key, "")
            OUTPUTS[_n] = ["%s_t%02d.txt" % (_c["key"].lower(), _k)]
            if _key in MM.EXTRA:
                OUTPUTS[_n].append("%s_t%02d%s" % (_c["key"].lower(), _k, MM.EXTRA[_key]))
            M_IN[_n] = (MM.IMAGES.get(_key), MM.IMAGE_NOTE.get(_key, ""), MM.NEEDS.get(_key, ""))


DL_NOTE = {DL_BASE + 34: "MNIST ma'lumotlari va tayyor model vaznlari DL_Lab/exercises/ ichida keladi (internet kerak emas).",
           DL_BASE + 35: "Kirish rasmlari: DL_Lab/examples/m01_camera/data/ (shaxmat taxtasi, 13 ta rasm).",
           DL_BASE + 36: "Kirish rasmlari scikit-image namunalaridan olinadi."}
for _n in range(DL_BASE + 17, DL_BASE + 37) if DLX else ():
    _e = DLX.get(_n, {})
    if _e:
        GOALS[_n] = "\n\n".join(x for x in (_e.get("description", ""), _e.get("statement", "")) if x)
    else:
        GOALS[_n] = ("Kurs saytidagi misol to'plami: solutions.py ichidagi kichik masalalar (17–30) ketma-ket bajariladi, "
                     "chiqishi jurnalda, rasmlari natija fayllarida ko'rinadi.")
    OUTPUTS[_n] = ["dl_t%02d.txt" % (_n - DL_BASE)] + (["dl_t%02d/" % (_n - DL_BASE)] if _n - DL_BASE in (34, 35, 36) else [])


def dl_input(n):
    need = DL_NEEDS.get(n, [])
    note = DL_NOTE.get(n, "Tashqi fayl kerak emas: ma'lumotlar kod ichida yaratiladi yoki kutubxona bilan birga keladi.")
    if need:
        note += " Kerakli kutubxonalar: pip install " + " ".join(need)
    return {"kind": "none", "single": False, "default": "", "note": note}


def takes_video(n):
    """Topshiriq bitta kirish videosida ishlaydimi (sinov videosi shunga qo'llanadi)."""
    if n in MEDIA:
        return MEDIA[n][0] == "video"
    return n in INPUTS and n not in NO_SINGLE_INPUT


def part_of(n):
    return next(p for p in PARTS if p["range"][0] <= n <= p["range"][1])


def read_titles():
    """Topshiriq sarlavhalarini skriptlarni import qilmasdan, docstringlardan o'qiydi."""
    titles = {}
    for p in PARTS:
        src = SCRIPTS / p["file"]
        if not src.is_file():
            continue
        tree = ast.parse(src.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("task") \
                    and node.name[4:].isdigit():
                doc = (ast.get_docstring(node) or "").strip().splitlines()
                n = p["base"] + int(node.name[4:])
                titles[n] = doc[0] if doc else node.name
                if "key" in p:                   # M1/M2: docstringning qolgan qismi — yechim usuli
                    rest = " ".join(x.strip() for x in doc[1:]).strip()
                    if rest.startswith("Usul:"):
                        rest = rest[5:].strip()
                    STEPS[n] = [x.strip() for x in rest.split("; ") if x.strip()] or ["Yechim kod ichida izohlangan."]
    return titles


def label(n):
    """Ko'rsatiladigan raqam: eski topshiriqlarda '07', optikada '1.7', yangilarida 'M1.7'."""
    p = part_of(n)
    if p["cat"] == "video":
        return f"{n:02d}"
    return f"{p['key'] if 'key' in p else p['sec']}.{n - p['base']}"


def local_no(n):
    """Skriptga beriladigan --task raqami."""
    return n - part_of(n)["base"]


TITLES = read_titles()
for _n, _e in DLX.items():                    # Deep Learning: yechish algoritmi sayt ma'lumotidan
    if _e.get("algorithm"):
        STEPS[_n] = list(_e["algorithm"])


# ---------------------------------------------------------------------------
# Holat va ishga tushirish navbati
# ---------------------------------------------------------------------------
class Runner:
    def __init__(self):
        self.lock = threading.Lock()
        self.queue = []                 # navbatdagi topshiriq raqamlari (0 = videolarni yuklash)
        self.current = None
        self.proc = None
        self.max_frames = 0
        self.video = ""                 # bo'sh = har topshiriq o'z standart videosida
        self.stopping = False
        self.info = {}                  # n -> {status, started, seconds}
        self.logs = {}                  # n -> matn
        self._load()
        threading.Thread(target=self._loop, daemon=True).start()

    def _load(self):
        if STATE_FILE.is_file():
            try:
                d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                self.info = {int(k): v for k, v in d.get("info", {}).items()}
                self.logs = {int(k): v for k, v in d.get("logs", {}).items()}
                self.max_frames = int(d.get("max_frames", 0))
                self.video = d.get("video", "")
                if self.video and not (VIDEO_DIR / self.video).is_file():
                    self.video = ""
                for v in self.info.values():            # uzilib qolgan ishlar
                    if v.get("status") in ("running", "queued"):
                        v["status"] = "stopped"
            except (ValueError, OSError):
                pass

    def _save(self):
        try:
            STATE_FILE.write_text(json.dumps(
                {"info": self.info, "logs": {k: v[-20000:] for k, v in self.logs.items()},
                 "max_frames": self.max_frames, "video": self.video},
                ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def enqueue(self, numbers):
        with self.lock:
            for n in numbers:
                if n != self.current and n not in self.queue:
                    self.queue.append(n)
                    self.info[n] = {"status": "queued"}

    def stop(self):
        with self.lock:
            for n in self.queue:
                self.info[n] = {"status": "stopped"}
            self.queue.clear()
            if self.proc and self.proc.poll() is None:
                self.stopping = True
                self.proc.terminate()

    def _loop(self):
        while True:
            with self.lock:
                n = self.queue.pop(0) if self.queue else None
                if n is not None:
                    self.current = n
                    self.info[n] = {"status": "running", "started": time.time()}
                    self.logs[n] = ""
            if n is None:
                time.sleep(0.3)
                continue
            self._run(n)
            with self.lock:
                self.current = None
                self._save()

    def _run(self, n):
        if n == DL_VIDEO:
            cmd = [sys.executable, "-u", str(SCRIPTS / "part1_ffmpeg.py"), "--download"]
        elif n == DL_OPTIKA:
            cmd = [sys.executable, "-u", str(SCRIPTS / "optika1_flow.py"), "--download"]
        elif n == DL_M:
            cmd = [sys.executable, "-u", str(SCRIPTS / "m1_rekon.py"), "--download"]
        elif n in INSTALL:                   # panel ishlayotgan Python muhitiga (masalan .venv) o'rnatiladi
            cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *INSTALL[n][1]]
            with self.lock:
                self.logs[n] = "> " + " ".join(["python", "-m", "pip", "install", *INSTALL[n][1]]) + "\n"
        elif n == INSTALL_FFMPEG:
            cmd = ["winget", "install", "--id", "Gyan.FFmpeg", "-e", "--accept-source-agreements",
                   "--accept-package-agreements", "--disable-interactivity"]
            with self.lock:
                self.logs[n] = "> winget install --id Gyan.FFmpeg -e\n"
        else:
            cmd = [sys.executable, "-u", str(SCRIPTS / part_of(n)["file"]), "--task", str(local_no(n))]
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        if self.max_frames > 0:
            env["TV_MAX_FRAMES"] = str(self.max_frames)
        else:
            env.pop("TV_MAX_FRAMES", None)
        used = ""
        env.pop("TV_VIDEO", None)
        if n in ALL_TASKS and takes_video(n) and self.video and (VIDEO_DIR / self.video).is_file():
            env["TV_VIDEO"] = str(VIDEO_DIR / self.video)
            used = self.video
        t0 = time.time()
        self.stopping = False
        try:
            self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                         errors="replace", bufsize=1)
            for line in self.proc.stdout:
                with self.lock:
                    self.logs[n] += line
            code = self.proc.wait()
        except OSError as e:
            code = -1
            with self.lock:
                self.logs[n] += f"\nIshga tushirib bo'lmadi: {e}\n"
        log = self.logs.get(n, "")
        if self.stopping:
            status = "stopped"
        elif code != 0 or "-topshiriqda xato" in log or "Bajarilmagan topshiriqlar" in log \
                or "XATO:" in log or "Traceback (most recent call last)" in log:
            status = "error"
        else:
            status = "ok"
        with self.lock:
            self.info[n] = {"status": status, "seconds": round(time.time() - t0, 1),
                            "finished": time.time(), "video": used}


RUNNER = Runner()



# ---------------------------------------------------------------------------
# Kirish videolari: ro'yxat, texnik ma'lumot, brauzer uchun ko'rinish nusxasi
# ---------------------------------------------------------------------------
_PROBE = {}                    # (name, mtime) -> info
_PREVIEW = {}                  # name -> "building" | "ready" | "error"
_PREVIEW_LOCK = threading.Lock()
BROWSER_CODECS = {"h264", "vp8", "vp9", "av1"}


def safe_video_name(raw):
    """Yuklangan fayl nomini xavfsiz ko'rinishga keltiradi; kengaytma mos kelmasa None."""
    name = Path(str(raw).replace("\\", "/")).name
    stem, ext = os.path.splitext(name)
    if ext.lower() not in VIDEO_EXTS:
        return None
    stem = "".join(c if (c.isalnum() or c in "-_ .") else "_" for c in stem).strip(" .")
    return (stem[:80] or "video") + ext.lower()


def probe(path):
    """ffprobe orqali qisqa texnik ma'lumot (kesh bilan)."""
    path = Path(path)
    key = (str(path), path.stat().st_mtime)
    if key in _PROBE:
        return _PROBE[key]
    info = {"codec": None, "width": 0, "height": 0, "fps": 0, "duration": 0, "audio": False}
    if shutil.which("ffprobe"):
        try:
            out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                                  "-show_format", "-show_streams", str(path)],
                                 capture_output=True, timeout=30).stdout
            meta = json.loads(out or b"{}")
            for st in meta.get("streams", []):
                if st.get("codec_type") == "video" and info["codec"] is None:
                    num, _, den = str(st.get("r_frame_rate", "0/1")).partition("/")
                    fps = float(num) / float(den or 1) if float(den or 1) else 0
                    info.update(codec=st.get("codec_name"), width=int(st.get("width", 0)),
                                height=int(st.get("height", 0)), fps=round(fps, 2),
                                pix_fmt=st.get("pix_fmt"),
                                duration=float(st.get("duration") or 0))
                elif st.get("codec_type") == "audio":
                    info["audio"] = True
            if not info["duration"]:
                info["duration"] = float(meta.get("format", {}).get("duration") or 0)
            info["duration"] = round(info["duration"], 2)
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
    _PROBE[key] = info
    return info


def browser_playable(path, info):
    return (Path(path).suffix.lower() in (".mp4", ".webm") and info.get("codec") in BROWSER_CODECS
            and str(info.get("pix_fmt", "yuv420p")).startswith("yuv420"))


def preview_path(name):
    return PREVIEW_DIR / (name + ".mp4")


def ensure_preview(name, src=None):
    """Brauzer ijro eta olmaydigan video uchun fon rejimida H.264 ko'rinish nusxasini yasaydi."""
    src, dst = (src or VIDEO_DIR / name), preview_path(name)
    with _PREVIEW_LOCK:
        if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
            _PREVIEW[name] = "ready"
            return "ready"
        if _PREVIEW.get(name) in ("building", "error"):
            return _PREVIEW[name]
        if not shutil.which("ffmpeg"):
            return "error"
        _PREVIEW[name] = "building"

    def work():
        PREVIEW_DIR.mkdir(exist_ok=True)
        tmp = dst.with_suffix(".tmp.mp4")
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
                            "-vf", "scale='min(960,iw)':-2", "-c:v", "libx264", "-crf", "26",
                            "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                            "-movflags", "+faststart", str(tmp)], capture_output=True)
        ok = r.returncode == 0 and tmp.is_file()
        if ok:
            tmp.replace(dst)
        else:
            tmp.unlink(missing_ok=True)
        with _PREVIEW_LOCK:
            _PREVIEW[name] = "ready" if ok else "error"
    threading.Thread(target=work, daemon=True).start()
    return "building"


def video_list():
    out = []
    for p in sorted(VIDEO_DIR.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        info = probe(p)
        st = p.stat()
        item = {"name": p.name, "size": st.st_size, "mtime": st.st_mtime, **info,
                "builtin": p.name in (STREET, PEDESTRIANS, FACES)}
        if browser_playable(p, info):
            item["play"] = "/video/" + p.name
            item["preview"] = "direct"
        else:
            item["preview"] = ensure_preview(p.name)
            item["play"] = "/preview/" + p.name + ".mp4" if item["preview"] == "ready" else ""
        out.append(item)
    return out


CAPTURE = {"status": "idle", "msg": "", "name": ""}        # jonli oqimdan yozib olish holati


def start_capture(url, seconds):
    """RTSP / HLS / MJPEG / YouTube Live oqimidan `seconds` soniyalik parchani Video/ ga yozadi (fon rejimida)."""
    if CAPTURE["status"] == "running":
        return "Yozib olish allaqachon ketmoqda"
    if not url.lower().startswith(("http://", "https://", "rtsp://", "rtmp://")):
        return "Manzil http://, https://, rtsp:// yoki rtmp:// bilan boshlanishi kerak"
    if not shutil.which("ffmpeg"):
        return "ffmpeg topilmadi"
    CAPTURE.update(status="running", msg="Oqimga ulanilmoqda…", name="")

    def work():
        src = url
        try:
            if "youtube.com" in url or "youtu.be" in url:            # YouTube Live -> to'g'ridan-to'g'ri HLS
                if not shutil.which("yt-dlp"):
                    raise RuntimeError("YouTube uchun yt-dlp kerak: pip install yt-dlp")
                out = subprocess.run(["yt-dlp", "-g", "-f", "best[height<=720]", url], capture_output=True,
                                     text=True, timeout=40)
                src = (out.stdout.strip().splitlines() or [""])[0]
                if not src.startswith("http"):
                    raise RuntimeError("yt-dlp oqim manzilini aniqlay olmadi")
            name = time.strftime("live_%Y%m%d_%H%M%S.mp4")
            dst = VIDEO_DIR / name
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
            if src.lower().startswith("rtsp://"):
                cmd += ["-rtsp_transport", "tcp"]
            cmd += ["-t", str(seconds), "-i", src, "-an", "-c:v", "libx264", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-movflags", "+faststart", str(dst)]
            CAPTURE["msg"] = f"{seconds} soniya yozib olinmoqda…"
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds * 4 + 60)
            if r.returncode != 0 or not dst.is_file() or dst.stat().st_size < 2000:
                dst.unlink(missing_ok=True)
                raise RuntimeError((r.stderr.strip().splitlines() or ["oqim ochilmadi"])[-1][:200])
            RUNNER.video = name                                       # darhol sinov videosi bo'ladi
            with RUNNER.lock:
                RUNNER._save()
            CAPTURE.update(status="ok", name=name,
                           msg=f"{name} yozib olindi va sinov videosi qilib tanlandi.")
        except subprocess.TimeoutExpired:
            CAPTURE.update(status="error", msg="Vaqt tugadi: oqim javob bermadi.")
        except Exception as e:
            CAPTURE.update(status="error", msg=f"Yozib olib bo'lmadi: {e}")
    threading.Thread(target=work, daemon=True).start()
    return ""


def upload_video_item(name):
    """Uploads/ dagi (Optika) videoning pleyer uchun tavsifi; fayl yo'q bo'lsa None."""
    p = UP_DIR / name
    if not p.is_file():
        return None
    info = probe(p)
    st = p.stat()
    item = {"name": name, "size": st.st_size, "mtime": st.st_mtime, **info, "builtin": True}
    if browser_playable(p, info):
        item.update(play="/uploads/" + name, preview="direct")
    else:
        key = "up__" + name
        item["preview"] = ensure_preview(key, p)
        item["play"] = "/preview/" + key + ".mp4" if item["preview"] == "ready" else ""
    return item


def synthetic_names():
    try:
        return set(json.loads((UP_DIR / ".synthetic.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return set()


def optika_input(n, vids, chosen):
    """Optika topshirig'ining kirish ma'lumoti: video, rasmlar yoki sintetik."""
    kind, val = MEDIA[n]
    syn = synthetic_names()
    if kind == "video":
        over = bool(chosen and any(v["name"] == chosen for v in vids))
        video = next(v for v in vids if v["name"] == chosen) if over else upload_video_item(val)
        note = "" if (over or video) else ("Uploads/" + val + " hali yo'q — topshiriq ishga tushganda "
                                           "yuklab olinadi yoki sintetik nusxasi yaratiladi.")
        return {"kind": "video", "single": True, "default": val, "active": chosen if over else val,
                "overridden": over, "video": video, "note": note, "animal": False,
                "synthetic": (not over) and val in syn, "folder": "Uploads"}
    if kind == "images":
        imgs = []
        for name in val:
            p = UP_DIR / name
            imgs.append({"name": name, "exists": p.is_file(), "synthetic": name in syn,
                         "url": "/uploads/" + name + ("?v=%d" % p.stat().st_mtime if p.is_file() else "")})
        return {"kind": "images", "single": False, "images": imgs, "default": ", ".join(val),
                "note": "", "folder": "Uploads"}
    return {"kind": "none", "single": False, "note": val, "default": ""}


def m_input(n):
    """M1/M2 topshirig'ining kirish ma'lumoti: M_Data/ rasmlari yoki 'fayl kerak emas'."""
    names, note, needs = M_IN[n]
    extra = ("Bu topshiriq uchun qo'shimcha kutubxona kerak: pip install " + needs) if needs else ""
    if not names:
        return {"kind": "none", "single": False, "default": "",
                "note": " ".join(x for x in (MM.NO_INPUT, extra) if x)}
    imgs = []
    for name in names:
        p = M_DATA / name
        imgs.append({"name": name, "exists": p.is_file(), "synthetic": False,
                     "url": "/mdata/" + name + ("?v=%d" % p.stat().st_mtime if p.is_file() else "")})
    return {"kind": "images", "single": False, "images": imgs, "default": ", ".join(names),
            "note": " ".join(x for x in (note, extra) if x), "folder": MM.DATA_DIR}


def default_input(n, videos):
    """Topshiriqning standart kirish videosi (nomi) yoki None."""
    names = [v["name"] for v in videos]
    want = INPUTS.get(n)
    if want is None:
        return None
    if want == ANIMAL:
        keys = ("animal", "hayvon", "dog", "cat", "pet", "horse", "bird", "zoo", "farm")
        hit = next((x for x in names if any(k in x.lower() for k in keys)), None)
        return hit or (FACES if (n != 35 and FACES in names) else STREET if STREET in names
                       else (names[0] if names else None))
    return want if want in names else (names[0] if names else None)


# ---------------------------------------------------------------------------
# Ma'lumot yig'ish
# ---------------------------------------------------------------------------
def file_entry(p, part):
    rel = p.relative_to(part["out"]).as_posix()
    st = p.stat()
    return {"path": rel, "name": p.name, "kind": KINDS.get(p.suffix.lower(), "other"),
            "size": st.st_size, "mtime": st.st_mtime, "url": part["url"] + rel}


def outputs_for(n):
    """Topshiriqning diskda mavjud natija fayllari."""
    found, missing = [], []
    part = part_of(n)
    for item in OUTPUTS.get(n, []):
        p = part["out"] / item
        if item.endswith("/"):
            if p.is_dir():
                files = sorted(f for f in p.rglob("*") if f.is_file()
                               and not f.name.endswith("_raw.mp4"))
                found.append({"dir": item, "total": len(files),
                              "files": [file_entry(f, part) for f in files[:MAX_DIR_ITEMS]]})
            else:
                missing.append(item)
        elif p.is_file():
            found.append(file_entry(p, part))
        else:
            missing.append(item)
    return found, missing


def error_reason(log):
    """Jurnaldan xato sababini bir qatorda ajratib oladi (panelda ko'rsatish uchun)."""
    lines = [ln.strip() for ln in (log or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if "topshiriqda xato:" in ln:
            return ln.split("topshiriqda xato:", 1)[1].strip()[:300]
    for ln in reversed(lines):
        if "XATO:" in ln:
            return ln.split("XATO:", 1)[1].strip()[:300]
    for ln in reversed(lines):
        if "Error" in ln or "Exception" in ln:
            return ln[:300]
    return lines[-1][:300] if lines else "Jurnal bo'sh — jarayon ishga tushmadi."


def task_list():
    out = []
    with RUNNER.lock:
        info = dict(RUNNER.info)
        logs = {n: RUNNER.logs.get(n, "") for n, v in info.items() if v.get("status") == "error"}
    for n in ALL_TASKS:
        part = part_of(n)
        st = info.get(n, {}).get("status", "idle")
        if st == "idle" and OUTPUTS.get(n):
            if all((part["out"] / i).exists() for i in OUTPUTS[n]):
                st = "has"                      # terminaldan bajarilgan, natija diskda bor
        out.append({"n": n, "label": label(n), "title": TITLES.get(n, f"Topshiriq {label(n)}"),
                    "part": part["id"], "cat": part["cat"],
                    "status": st, "seconds": info.get(n, {}).get("seconds"),
                    "reason": error_reason(logs[n]) if n in logs and st == "error" else ""})
    return out


def env_info():
    importlib.invalidate_caches()                 # paneldan yangi o'rnatilgan kutubxonalar ko'rinishi uchun
    mods = {m: importlib.util.find_spec(m) is not None
            for m in ("cv2", "numpy", "pandas", "matplotlib", "scipy", "torch", "ultralytics",
                      "transformers", "sklearn", "skimage")}
    vids = sorted(p.name for p in VIDEO_DIR.iterdir()
                  if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"))
    return {"python": sys.version.split()[0], "ffmpeg": bool(shutil.which("ffmpeg")),
            "ffprobe": bool(shutil.which("ffprobe")), "modules": mods, "videos": vids,
            "uploads": sorted(q.name for q in UP_DIR.iterdir() if q.is_file() and not q.name.startswith(".")),
            "synthetic": sorted(synthetic_names()),
            "mdata": sorted(q.name for q in M_DATA.iterdir() if q.is_file()) if M_DATA.is_dir() else [],
            "winget": os.name == "nt" and bool(shutil.which("winget")),
            "pyexe": sys.executable, "venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
            "root": str(ROOT)}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):          # konsolni to'ldirmaslik uchun
        pass

    def _json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, rel, base=OUT_DIR):
        try:
            p = (base / rel).resolve()
            p.relative_to(base.resolve())               # papkadan tashqariga chiqmaslik
        except ValueError:
            return self._json({"error": "ruxsat yo'q"}, 403)
        if not p.is_file():
            return self._json({"error": "topilmadi"}, 404)
        size = p.stat().st_size
        ctype = {".mp4": "video/mp4", ".webm": "video/webm", ".png": "image/png", ".jpg": "image/jpeg",
                 ".jpeg": "image/jpeg", ".wav": "audio/wav", ".zip": "application/zip",
                 ".ply": "application/octet-stream"}.get(p.suffix.lower()) \
            or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        if p.suffix.lower() in (".csv", ".json", ".srt", ".md", ".log", ".txt"):
            ctype = "text/plain; charset=utf-8"
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):                    # video oldinga/orqaga surish uchun
            a, _, b = rng[6:].partition("-")
            try:
                if a:
                    start = int(a)
                    end = int(b) if b else size - 1
                elif b:
                    start = max(size - int(b), 0)
                end = min(end, size - 1)
                if start > end:
                    raise ValueError
                code = 206
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(p, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(256 * 1024, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionError):
            pass

    def _upload(self, length):
        """Brauzerdan video qabul qiladi (so'rov tanasi = fayl, nomi X-Filename sarlavhasida)."""
        name = safe_video_name(unquote(self.headers.get("X-Filename", "")))
        if not name or length <= 0 or length > MAX_UPLOAD:
            self.close_connection = True
            msg = ("Faqat .mp4, .avi, .mov, .mkv, .webm fayllar qabul qilinadi" if not name
                   else "Fayl bo'sh yoki 2 GB dan katta")
            return self._json({"error": msg}, 400)
        dst = VIDEO_DIR / name
        i = 1
        while dst.exists():                                   # mavjud faylni ustidan yozmaslik
            dst = VIDEO_DIR / f"{Path(name).stem}_{i}{Path(name).suffix}"
            i += 1
        tmp = dst.with_name(dst.name + ".part")
        left = length
        try:
            with open(tmp, "wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(1024 * 1024, left))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            self.close_connection = True
            return self._json({"error": f"Saqlab bo'lmadi: {e}"}, 500)
        if left > 0:
            tmp.unlink(missing_ok=True)
            self.close_connection = True
            return self._json({"error": "Yuklash uzilib qoldi"}, 400)
        tmp.replace(dst)
        info = probe(dst)
        if shutil.which("ffprobe") and not info.get("codec"):
            dst.unlink(missing_ok=True)
            return self._json({"error": "Faylda video oqimi topilmadi"}, 400)
        self._json({"name": dst.name, **info})

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/tasks":
            with RUNNER.lock:
                cur, queue, mf = RUNNER.current, list(RUNNER.queue), RUNNER.max_frames
                dl = RUNNER.info.get(DL_VIDEO, {}).get("status", "idle")
                dl_opt = RUNNER.info.get(DL_OPTIKA, {}).get("status", "idle")
                dl_m = RUNNER.info.get(DL_M, {}).get("status", "idle")
                dl_all = {str(k): {"status": RUNNER.info.get(k, {}).get("status", "idle"),
                                   "seconds": RUNNER.info.get(k, {}).get("seconds"),
                                   "log": RUNNER.logs.get(k, "")[-4000:]} for k in JOBS}
                video = RUNNER.video
                recent = sorted(((n, v) for n, v in RUNNER.info.items()
                                 if n in ALL_TASKS and v.get("finished")),
                                key=lambda x: -x[1]["finished"])[:8]
            self._json({"tasks": task_list(), "current": cur, "queue": queue,
                        "max_frames": mf, "video": video, "download": dl, "download_optika": dl_opt, "download_m": dl_m, "dl": dl_all,
                        "cats": CATS, "capture": dict(CAPTURE),
                        "videos": video_list(),
                        "recent": [{"n": n, "label": label(n), "cat": part_of(n)["cat"],
                                    "title": TITLES.get(n, ""), "status": v["status"],
                                    "seconds": v.get("seconds"), "finished": v["finished"],
                                    "video": v.get("video", "")} for n, v in recent],
                        "parts": [{"id": p["id"], "title": p["title"], "from": p["range"][0],
                                   "to": p["range"][1], "file": p["file"], "cat": p["cat"]}
                                  for p in PARTS]})
        elif u.path == "/api/task":
            try:
                n = int(q.get("n", ["0"])[0])
                off = int(q.get("from", ["0"])[0])
            except ValueError:
                return self._json({"error": "noto'g'ri so'rov"}, 400)
            with RUNNER.lock:
                log = RUNNER.logs.get(n, "")
                info = dict(RUNNER.info.get(n, {"status": "idle"}))
            if off > len(log):
                off = 0
            if n not in ALL_TASKS:
                return self._json({"error": "bunday topshiriq yo'q"}, 404)
            part = part_of(n)
            found, missing = outputs_for(n)
            vids = video_list()
            with RUNNER.lock:
                chosen = RUNNER.video
            if n in MEDIA:                                    # Optika kategoriyasi
                inp = optika_input(n, vids, chosen)
            elif n in M_IN:                                   # 3D rekonstruksiya / Sahna tahlili
                inp = m_input(n)
            elif part["cat"] == "dl":                         # Deep Learning asoslari
                inp = dl_input(n)
            else:
                dflt = default_input(n, vids)
                single = n not in NO_SINGLE_INPUT
                active = (chosen if (single and chosen and any(v["name"] == chosen for v in vids))
                          else dflt)
                inp = {"kind": "video" if single else "none", "single": single,
                       "note": NO_SINGLE_INPUT.get(n, ""), "default": dflt, "active": active,
                       "overridden": bool(single and chosen and active == chosen),
                       "video": next((v for v in vids if v["name"] == active), None),
                       "animal": INPUTS.get(n) == ANIMAL, "folder": "Video"}
            optika = part["cat"] == "optika"
            mcat = "key" in part
            dlx = DLX.get(n, {}) if part["cat"] == "dl" else {}
            fx = dlx.get("formula_details") or [{"formula": f, "explanation": "", "python_code": ""} for f in dlx.get("formulas", [])]
            self._json({"n": n, "label": label(n), "cat": part["cat"], "part_title": part["title"],
                        "title": TITLES.get(n, ""), "goal": GOALS.get(n, ""),
                        "goal_label": "Topshiriq sharti" if mcat else "Kutilayotgan natija" if optika else "Maqsad",
                        "steps_label": "Yechish algoritmi" if dlx else "Yechim usuli" if mcat else "Ko'rsatma" if optika else "Bajarish qadamlari",
                        "formulas": fx, "expected_out": dlx.get("expected_output", ""),
                        "given": GIVEN.get(n, ""),
                        "reason": error_reason(log) if info.get("status") == "error" else "",
                        "steps": STEPS.get(n, []), "expected": OUTPUTS.get(n, []),
                        "out_dir": part["out"].name,
                        "script": part["file"], "func": f"task{local_no(n):02d}",
                        "info": info, "log": log[off:], "log_len": len(log), "reset": off == 0,
                        "files": found, "missing": missing, "input": inp,
                        "command": f"python Scripts/{part['file']} --task {local_no(n)}"})
        elif u.path == "/api/env":
            self._json(env_info())
        elif u.path.startswith("/files/"):
            self._file(unquote(u.path[len("/files/"):]))
        elif u.path.startswith("/ofiles/"):
            self._file(unquote(u.path[len("/ofiles/"):]), OPT_OUT)
        elif u.path.startswith("/uploads/"):
            self._file(unquote(u.path[len("/uploads/"):]), UP_DIR)
        elif u.path.startswith("/mdata/"):
            self._file(unquote(u.path[len("/mdata/"):]), M_DATA)
        elif any(u.path.startswith(k) for k in FILE_ROUTES):
            pref = next(k for k in FILE_ROUTES if u.path.startswith(k))
            self._file(unquote(u.path[len(pref):]), FILE_ROUTES[pref])
        elif u.path.startswith("/video/"):
            self._file(unquote(u.path[len("/video/"):]), VIDEO_DIR)
        elif u.path.startswith("/preview/"):
            self._file(unquote(u.path[len("/preview/"):]), PREVIEW_DIR)
        else:
            self._json({"error": "topilmadi"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query, keep_blank_values=True)   # 'video=' (bo'sh) = standartga qaytish
        length = int(self.headers.get("Content-Length") or 0)
        if u.path == "/api/upload":
            return self._upload(length)
        if length:
            self.rfile.read(length)
        if u.path == "/api/run":
            try:
                nums = [int(x) for x in q.get("n", [""])[0].split(",") if x.strip()]
            except ValueError:
                return self._json({"error": "noto'g'ri raqam"}, 400)
            nums = [n for n in nums if n in ALL_TASKS or n in JOBS]
            if os.name != "nt":
                nums = [n for n in nums if n != INSTALL_FFMPEG]
            RUNNER.enqueue(nums)
            self._json({"queued": nums})
        elif u.path == "/api/capture":
            try:
                seconds = min(max(int(q.get("seconds", ["8"])[0]), 2), 120)
            except ValueError:
                seconds = 8
            err = start_capture(q.get("url", [""])[0].strip(), seconds)
            self._json({"error": err} if err else {"ok": True}, 400 if err else 200)
        elif u.path == "/api/stop":
            RUNNER.stop()
            self._json({"ok": True})
        elif u.path == "/api/settings":
            try:
                if "max_frames" in q:
                    RUNNER.max_frames = max(int(q["max_frames"][0]), 0)
            except ValueError:
                return self._json({"error": "noto'g'ri qiymat"}, 400)
            if "video" in q:
                name = q["video"][0]
                if name and not (VIDEO_DIR / Path(name).name).is_file():
                    return self._json({"error": "video topilmadi"}, 404)
                RUNNER.video = Path(name).name if name else ""
            with RUNNER.lock:
                RUNNER._save()
            self._json({"max_frames": RUNNER.max_frames, "video": RUNNER.video})
        elif u.path == "/api/video/delete":
            name = Path(q.get("name", [""])[0]).name
            p = VIDEO_DIR / name
            if not name or not p.is_file():
                return self._json({"error": "video topilmadi"}, 404)
            if name in (STREET, PEDESTRIANS, FACES):
                return self._json({"error": "Standart test videosini paneldan o'chirib bo'lmaydi"}, 403)
            with RUNNER.lock:
                busy = RUNNER.current is not None
                if RUNNER.video == name:
                    RUNNER.video = ""
            if busy:
                return self._json({"error": "Topshiriq bajarilayotganda o'chirib bo'lmaydi"}, 409)
            p.unlink()
            preview_path(name).unlink(missing_ok=True)
            _PREVIEW.pop(name, None)
            self._json({"ok": True})
        else:
            self._json({"error": "topilmadi"}, 404)


# ---------------------------------------------------------------------------
# Sahifa
# ---------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="uz">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deep Learning Lab — amaliy topshiriqlar paneli</title>
<script>window.MathJax = {tex:{inlineMath:[['\\(','\\)']]}, startup:{typeset:false, ready(){ MathJax.startup.defaultReady(); const p = document.getElementById('page'); if (p) MathJax.typesetPromise([p]).catch(() => {}); }}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<link href="https://fonts.googleapis.com/css?family=Montserrat:300,400,500,600|Roboto:400,500" rel="stylesheet">
<style>
/* BonVue admin shabloni uslubida: gradient navbar, oq sidebar, tekis oq vidjetlar */
:root{
  --scheme:#8253eb; --scheme2:#835c9e; --scheme-l:#f1ecfd;
  --bg:#f5f7fa; --panel:#fff; --line:#eef1f2; --line2:#e4e9f0;
  --head:#444; --text:#6c7480; --menu:#3e4b5b; --muted:#98a2ad;
  --success:#38d57a; --danger:#e6614f; --warning:#ffcc02; --info:#03a9f3;
  --hf:"Montserrat","Segoe UI",system-ui,sans-serif; --bf:"Roboto","Segoe UI",system-ui,sans-serif;
  --nav-h:5rem; --side-w:17.5rem;
}
*{box-sizing:border-box}
html{font-size:clamp(15px, 13px + .25vw, 20px);-webkit-text-size-adjust:100%}   /* ekran kengligiga qarab silliq o'sadi */
body{margin:0;background:var(--bg);color:var(--text);font:400 .875rem/1.7 var(--bf);overflow-wrap:break-word}
img,video{max-width:100%}
h1,h2,h3,h4,h5,h6{font-family:var(--hf);color:var(--head);font-weight:500;letter-spacing:-.02em;margin:0;line-height:1.25}
button,input,select{font:inherit;color:inherit}
a{color:var(--scheme);text-decoration:none}
code{font:.8rem Consolas,"Cascadia Mono",monospace}
svg.ic{width:1.15em;height:1.15em;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;vertical-align:-.18em;flex:none}
:focus-visible{outline:2px solid var(--info);outline-offset:2px}
@media (prefers-reduced-motion: reduce){*{animation:none!important;transition:none!important}}

/* ---------- navbar ---------- */
.navbar{position:fixed;top:0;left:0;right:0;z-index:99;height:var(--nav-h);display:flex;align-items:stretch;color:#fff;
  background:linear-gradient(90deg,var(--scheme2),var(--scheme))}
.navbar-header{width:var(--side-w);flex:none;display:flex;align-items:center;gap:.75rem;padding:0 1.5rem;background:rgba(0,0,0,.08)}
.navbar-header .mark{width:2.4rem;height:2.4rem;border-radius:50%;background:#fff;color:var(--scheme);display:grid;place-items:center}
.navbar-header b{font:600 1.08rem var(--hf);letter-spacing:-.03em;white-space:nowrap}
.navbar-header small{display:block;font:400 .7rem var(--hf);opacity:.75;letter-spacing:.06em;text-transform:uppercase}
.menu-btn{display:none;background:none;border:0;color:#fff;padding:0 1rem;cursor:pointer;font-size:1.3rem}
.nav-mid{flex:1;display:flex;align-items:center;padding:0 1.5rem;min-width:0}
.nav-run{font:400 .85rem var(--hf);opacity:.92;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.nav-run i{display:inline-block;width:.55rem;height:.55rem;border-radius:50%;background:var(--warning);margin-right:.5rem;animation:blink 1s infinite}
@keyframes blink{50%{opacity:.25}}
.nav-right{display:flex;align-items:center;gap:.75rem;padding:0 1.5rem}
.nav-right label{font:400 .78rem var(--hf);opacity:.85}
.nav-right input{width:4.6rem;padding:.4rem .6rem;border-radius:.25rem;border:1px solid rgba(255,255,255,.35);background:rgba(255,255,255,.12);color:#fff}

/* ---------- buttons / badges ---------- */
.btn{display:inline-flex;align-items:center;gap:.45rem;font:500 .82rem var(--hf);padding:.5rem 1.1rem;border-radius:.25rem;
  border:2px solid transparent;cursor:pointer;white-space:nowrap;transition:all .2s;background:#fff;color:var(--menu);border-color:var(--line2)}
.btn:hover:not(:disabled){border-color:var(--scheme);color:var(--scheme)}
.btn:disabled{opacity:.5;cursor:default}
.btn-primary{background:var(--scheme);border-color:var(--scheme);color:#fff}
.btn-primary:hover:not(:disabled){background:#6f3fe0;border-color:#6f3fe0;color:#fff}
.btn-success{background:var(--success);border-color:var(--success);color:#fff}
.btn-outline-light{background:transparent;border-color:rgba(255,255,255,.55);color:#fff}
.btn-outline-light:hover:not(:disabled){background:#fff;color:var(--scheme);border-color:#fff}
.btn-danger-o{border-color:var(--danger);color:var(--danger)}
.btn-danger-o:hover:not(:disabled){background:var(--danger);border-color:var(--danger);color:#fff}
.navbar .btn-danger-o{background:transparent;border-color:#ffc4bb;color:#ffd9d3}
.btn-sm{padding:.25rem .7rem;font-size:.75rem}
.btn-lg{padding:.7rem 1.6rem;font-size:.9rem}
.badge{display:inline-block;font:500 .68rem/1 var(--hf);letter-spacing:.04em;text-transform:uppercase;padding:.4em .75em;border-radius:10rem;
  background:#e9edf2;color:var(--menu);white-space:nowrap}
.badge.ok,.badge.has{background:var(--success);color:#fff}
.badge.error{background:var(--danger);color:#fff}
.badge.running{background:var(--warning);color:#5a4500}
.badge.queued{background:var(--info);color:#fff}
.badge.scheme{background:var(--scheme);color:#fff}

/* ---------- sidebar ---------- */
.site-sidebar{position:fixed;top:var(--nav-h);bottom:0;left:0;width:var(--side-w);z-index:50;background:#fff;border-right:1px solid var(--line);
  display:flex;flex-direction:column}
.side-user{padding:1.4rem 1.5rem 1.2rem;color:#fff;background:linear-gradient(135deg,rgba(131,92,158,.95),rgba(130,83,235,.95)),
  repeating-linear-gradient(45deg,transparent 0 14px,rgba(255,255,255,.07) 14px 28px)}
.side-user h6{color:#fff;font-weight:500;font-size:.95rem}
.side-user p{margin:.15rem 0 .8rem;font-size:.75rem;opacity:.85}
.progress{height:.33rem;background:rgba(120,130,140,.16);overflow:hidden}
.progress i{display:block;height:100%;background:var(--scheme);transition:width .4s}
.side-user .progress{background:rgba(255,255,255,.25)} .side-user .progress i{background:#fff}
.side-search{padding:.9rem 1.1rem .4rem}
.side-search input{width:100%;padding:.5rem .8rem;border:1px solid var(--line2);border-radius:.25rem;background:var(--bg)}
.sidebar-nav{flex:1;overflow:auto;padding:0 .9rem 1.5rem}
.side-menu,.sub-menu{list-style:none;margin:0;padding:0}
.menu-title{font:500 .68rem var(--hf);letter-spacing:.12em;text-transform:uppercase;color:var(--muted);padding:1.1rem .6rem .35rem}
.side-menu>li>a,.side-menu>li>button{display:flex;align-items:center;gap:.8rem;width:100%;text-align:left;background:none;border:0;cursor:pointer;
  font:500 .86rem var(--hf);color:var(--menu);padding:.72rem .6rem;border-radius:.25rem}
.side-menu>li>a:hover,.side-menu>li>button:hover{color:var(--scheme)}
.side-menu>li.active>a,.side-menu>li.active>button{color:var(--scheme)}
.side-menu>li.active>a svg,.side-menu>li.active>button svg{color:var(--scheme)}
.side-menu .grow{flex:1}
.side-menu .chev{transition:transform .2s;opacity:.6}
.side-menu li.open .chev{transform:rotate(90deg)}
.sub-menu{display:none;padding:.1rem 0 .5rem 1.25rem;border-left:1px solid var(--line2);margin-left:1.1rem}
.side-menu li.open>.sub-menu{display:block}
.sub-menu a{display:grid;grid-template-columns:minmax(1.6rem,auto) 1fr .6rem;gap:.4rem;align-items:start;padding:.32rem .5rem;border-radius:.25rem;
  color:var(--text);font-size:.8rem;line-height:1.4;cursor:pointer}
.sub-menu a:hover{color:var(--scheme)}
.sub-menu a.sel{color:var(--scheme);background:var(--scheme-l);font-weight:500}
.sub-menu .n{font:500 .75rem var(--hf);color:var(--muted);white-space:nowrap}
.sub-menu a.sel .n{color:var(--scheme)}
.dot{width:.55rem;height:.55rem;border-radius:50%;background:#d5dbe2;margin-top:.42rem}
.dot.ok,.dot.has{background:var(--success)} .dot.error{background:var(--danger)}
.dot.queued{background:var(--info)} .dot.running{background:var(--warning);animation:blink 1s infinite}

/* ---------- main ---------- */
.main-wrapper{margin-left:var(--side-w);padding:var(--nav-h) 1.9rem 0;min-height:100vh;min-height:100dvh;display:flex;flex-direction:column}
#page{flex:1;min-width:0;padding-bottom:1.5rem}
.page-title{margin:0 -1.9rem 1.5rem;padding:.9rem 1.9rem;min-height:3.9rem;background:#fff;border-bottom:1px solid var(--line);
  display:flex;align-items:center;gap:1rem;flex-wrap:wrap}
.page-title h6{font-size:1.12rem;font-weight:500}
.page-title p{margin:0;color:var(--muted);font-size:.82rem}
.page-title .right{margin-left:auto;display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}
.breadcrumb{font:400 .78rem var(--hf);color:var(--muted)} .breadcrumb b{color:var(--scheme);font-weight:500}
.row{display:grid;gap:1.5rem;margin-bottom:1.5rem}
.c2{grid-template-columns:repeat(2,minmax(0,1fr))} .c3{grid-template-columns:repeat(3,minmax(0,1fr))} .c4{grid-template-columns:repeat(4,minmax(0,1fr))}
.c75{grid-template-columns:minmax(0,7fr) minmax(0,5fr)}
.cfit{grid-template-columns:repeat(auto-fit,minmax(min(17rem,100%),1fr))}      /* bo'lim kartalari: ekranga sig'ganicha ustun */
.widget-bg{background:#fff;border-radius:.25rem;box-shadow:0 1px 3px rgba(60,72,88,.06);min-width:0}
.widget-heading{display:flex;align-items:center;gap:.7rem;padding:1.1rem 1.4rem 0}
.widget-heading h5{font-size:1rem;font-weight:500}
.widget-heading .right{margin-left:auto;display:flex;gap:.5rem;align-items:center}
.widget-body{padding:1.25rem 1.4rem}
.sec-label{display:flex;align-items:center;gap:.8rem;margin:2rem 0 1rem;font:500 .75rem var(--hf);letter-spacing:.14em;text-transform:uppercase;color:var(--scheme)}
.sec-label span{width:1.9rem;height:1.9rem;border-radius:50%;display:grid;place-items:center;background:var(--scheme);color:#fff;letter-spacing:0;font-size:.85rem}
.sec-label::after{content:"";flex:1;height:1px;background:var(--line2)}
.sec-label small{color:var(--muted);letter-spacing:0;text-transform:none;font:400 .8rem var(--bf)}

/* stat widgets */
.stat{display:flex;align-items:center;gap:1.1rem;padding:1.4rem}
.stat .ico{width:3.4rem;height:3.4rem;border-radius:50%;display:grid;place-items:center;font-size:1.3rem;color:#fff;background:var(--scheme);flex:none}
.stat .ico.g{background:var(--success)} .stat .ico.r{background:var(--danger)} .stat .ico.b{background:var(--info)}
.stat b{display:block;font:300 2.1rem/1.1 var(--hf);color:var(--head);letter-spacing:-.04em}
.stat span{font:400 .78rem var(--hf);color:var(--muted)}
.part-w h5{font-size:.95rem} .part-w .big{font:300 2rem var(--hf);color:var(--head)} .part-w .big small{font-size:.9rem;color:var(--muted)}
.part-w .progress{margin:.6rem 0 1rem}
.part-w.p2 .progress i,.part-w.p5 .progress i{background:var(--info)} .part-w.p3 .progress i,.part-w.p6 .progress i{background:var(--success)}
.sec-label span svg{font-size:.95rem}
.sec-label .btn{letter-spacing:0;text-transform:none}
.runall{display:flex;align-items:center;gap:1.5rem;flex-wrap:wrap;padding:1.3rem 1.4rem;border-left:3px solid var(--scheme)}
.runall h5{font-size:1.05rem;font-weight:500}
.runall p{margin:.2rem 0 0;font-size:.84rem;max-width:62ch}
.runall .acts{margin-left:auto;display:flex;gap:.6rem;flex-wrap:wrap}

/* tables */
table{border-collapse:collapse;width:100%;font-size:.82rem}
th{font:500 .7rem var(--hf);letter-spacing:.08em;text-transform:uppercase;color:var(--muted);text-align:left;padding:.55rem .8rem;border-bottom:2px solid var(--line);
  position:sticky;top:0;background:#fff}
td{padding:.55rem .8rem;border-bottom:1px solid var(--line);white-space:nowrap;font-variant-numeric:tabular-nums}
tbody tr:hover{background:#fafbfd}
td.wrap{white-space:normal}
.tbl{max-height:22rem;overflow:auto}
.kv{display:grid;grid-template-columns:auto 1fr;gap:.2rem 1rem;margin:0;font-size:.82rem}
.kv dt{color:var(--muted)} .kv dd{margin:0;color:var(--head);font-weight:500}
.checks{list-style:none;margin:0;padding:0}
.checks li{display:flex;align-items:center;gap:.6rem;padding:.42rem 0;border-bottom:1px solid var(--line)}
.checks li:last-child{border:0} .checks .y{color:var(--success)} .checks .n{color:var(--danger)}
.checks li>span:not(.y):not(.n){flex:1;min-width:0}
.checks code{margin-left:auto;color:var(--muted);text-align:right}

/* task page */
.t-head{display:flex;align-items:center;gap:1.2rem;padding:1.4rem}
.t-num{width:4.2rem;height:4.2rem;border-radius:50%;flex:none;display:grid;place-items:center;color:#fff;font:300 1.9rem var(--hf);
  background:linear-gradient(135deg,var(--scheme2),var(--scheme))}
.t-num.sm{font-size:1.45rem} .t-num.xs{font-size:1.15rem;font-weight:400}
.media.lite{background:#fafbfd;aspect-ratio:auto;min-height:7rem} .media.lite .ph{color:var(--menu);font-size:.88rem;line-height:1.6;max-width:60ch}
.outtxt pre{margin:0;padding:.9rem 1rem;font:.78rem/1.55 Consolas,"Cascadia Mono",monospace;white-space:pre-wrap;word-break:break-word;color:var(--menu);max-height:24rem;overflow:auto}
.imgs{display:grid;gap:2px;background:#111}
.imgs.n2{grid-template-columns:1fr 1fr}
.imgs.n3{grid-template-columns:1fr 1fr 1fr}
.imgs a{display:block;position:relative}
.imgs img{display:block;width:100%;max-height:22rem;object-fit:contain;background:#111}
.imgs span{position:absolute;left:0;bottom:0;background:rgba(0,0,0,.6);color:#fff;font-size:.72rem;padding:.15rem .5rem}
.imgs .ph{color:#9aa3ad;text-align:center;padding:3rem 1rem;font-size:.85rem}
.t-head h4{font-size:1.25rem;font-weight:500;text-wrap:balance}
.t-head p{margin:.2rem 0 0;color:var(--muted);font-size:.8rem}
.t-head .right{margin-left:auto}
.box-title{font:500 .7rem var(--hf);letter-spacing:.12em;text-transform:uppercase;color:var(--scheme);margin:0 0 .5rem}
.goal{font-size:.95rem;color:var(--menu);margin:0;max-width:80ch;white-space:pre-line}
.goal code{font-size:.85em;background:rgba(120,130,140,.14);padding:.08rem .3rem;border-radius:.2rem;word-break:break-word}
ol.steps{margin:0;padding:0;list-style:none;counter-reset:s}
ol.steps li{counter-increment:s;position:relative;padding:.25rem 0 .25rem 2rem;color:var(--menu)}
ol.steps li::before{content:counter(s);position:absolute;left:0;top:.3rem;width:1.35rem;height:1.35rem;border-radius:50%;display:grid;place-items:center;
  font:500 .7rem var(--hf);background:var(--scheme-l);color:var(--scheme)}
.pill{display:inline-block;background:var(--bg);border:1px solid var(--line2);border-radius:.25rem;padding:.1rem .55rem;margin:.15rem .3rem .15rem 0;color:var(--menu)}
.ctrl{display:flex;align-items:flex-end;gap:1rem;flex-wrap:wrap}
.ctrl .fld{flex:1;min-width:min(15rem,100%)}
.ctrl .fld-s{width:8rem}
.ctrl input[type=url]{width:100%;padding:.55rem .7rem;border:1px solid var(--line2);border-radius:.25rem;background:#fff;color:var(--menu)}
.ctrl label{display:block;font:500 .7rem var(--hf);letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin-bottom:.3rem}
select{width:100%;padding:.55rem .7rem;border:1px solid var(--line2);border-radius:.25rem;background:#fff;color:var(--menu)}
.hint{font-size:.78rem;color:var(--muted);margin:.5rem 0 0}
.hint.warn{color:#a8651a}
.media{background:#111;display:grid;place-items:center;aspect-ratio:16/9;overflow:hidden}
.media video,.media img{width:100%;height:100%;object-fit:contain;display:block}
.media .ph{color:#9aa3ad;text-align:center;padding:1.5rem;font-size:.85rem}
.cap{display:flex;align-items:center;gap:.6rem;padding:.8rem 1.4rem;border-bottom:1px solid var(--line)}
.cap h5{font-size:.92rem;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cap .tag{font:500 .66rem var(--hf);letter-spacing:.1em;text-transform:uppercase;padding:.25rem .6rem;border-radius:.2rem;background:var(--scheme-l);color:var(--scheme)}
.cap .tag.out{background:#e3f9ec;color:#1c9a55}
.cap .right{margin-left:auto;font-size:.76rem;color:var(--muted);white-space:nowrap}
.meta{padding:.8rem 1.4rem;font-size:.78rem;color:var(--muted);display:flex;gap:1.2rem;flex-wrap:wrap}
.meta b{color:var(--head);font-weight:500}
.term{background:#1e1b2e;border-radius:.25rem;overflow:hidden}
.term-hd{padding:.55rem 1rem;background:#16132280;color:#b9aee6;font:.75rem Consolas,monospace;border-bottom:1px solid #2c2845}
pre.log{color:#ddd7f5;padding:.9rem 1rem;margin:0;font:.78rem/1.55 Consolas,"Cascadia Mono",monospace;max-height:21rem;min-height:4rem;overflow:auto;
  white-space:pre-wrap;word-break:break-word}
pre.log:empty::before{content:"Jurnal bo'sh. \"Ishga tushirish\" tugmasini bosing.";color:#7d76a0}
.grid{display:grid;gap:1.5rem;grid-template-columns:repeat(auto-fill,minmax(min(24rem,100%),1fr))}
.fcard.wide{grid-column:1/-1}
.fcard pre{margin:0;padding:1rem 1.4rem;font:.78rem/1.5 Consolas,monospace;max-height:20rem;overflow:auto;white-space:pre-wrap;word-break:break-word;color:var(--menu)}
.fcard audio{display:block;width:100%;padding:1rem 1.4rem}
.thumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(8rem,1fr));gap:.6rem;padding:1rem 1.4rem}
.thumbs a{display:block;border-radius:.25rem;overflow:hidden;border:1px solid var(--line)}
.thumbs img{width:100%;height:6rem;object-fit:cover;background:#111;display:block}
.thumbs span{display:block;font-size:.68rem;padding:.2rem .4rem;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.note{font-size:.8rem;color:var(--muted);padding:.7rem 1.4rem}
.empty{padding:2.5rem 1.4rem;text-align:center;color:var(--muted)}

/* videos page */
.drop{border:2px dashed #cfc1f7;border-radius:.25rem;background:var(--scheme-l);padding:2rem 1.5rem;text-align:center;cursor:pointer;transition:all .2s}
.drop:hover,.drop.over{border-color:var(--scheme);background:#e8defd}
.drop svg{font-size:2.2rem;color:var(--scheme)}
.drop h5{margin:.5rem 0 .2rem;font-size:1rem} .drop p{margin:0;font-size:.8rem}
.up-row{margin-top:1rem;font-size:.82rem} .up-row .progress{margin-top:.35rem}
.vcard .body{padding:1rem 1.4rem 1.2rem}
.vcard h5{font-size:.92rem;font-weight:500;word-break:break-all}
.vcard .acts{display:flex;gap:.5rem;margin-top:.9rem;flex-wrap:wrap}
.vcard.active{box-shadow:0 0 0 2px var(--scheme)}
.alert{padding:.8rem 1.1rem;border-radius:.25rem;background:var(--scheme-l);color:#5b3cb0;font-size:.84rem;margin-bottom:1.5rem;border-left:3px solid var(--scheme)}
.alert.err{background:#fdecea;color:#a63a2b;border-color:var(--danger)}

.footer{margin:auto -1.9rem 0;padding:1.1rem 1.9rem;color:#fff;font-size:.8rem;background:linear-gradient(90deg,var(--scheme2),var(--scheme))}

/* ================= bloklar (bosh sahifa va topshiriq sahifasi) ================= */
.sec-label,.blk{scroll-margin-top:calc(var(--nav-h) + 1rem)}
.blk{--acc:var(--scheme);background:#fff;border-radius:.5rem;box-shadow:0 1px 3px rgba(60,72,88,.08);margin-bottom:1.5rem;overflow:hidden;border-top:3px solid var(--acc);min-width:0;scroll-margin-top:calc(var(--nav-h) + 4.2rem)}
.blk-h{display:flex;align-items:center;gap:.8rem;padding:.85rem 1.4rem;border-bottom:1px solid var(--line);flex-wrap:wrap}
.blk-h .num{width:2.1rem;height:2.1rem;border-radius:.5rem;flex:none;display:grid;place-items:center;font:600 .9rem var(--hf);color:var(--acc);background:var(--scheme-l);background:color-mix(in srgb,var(--acc) 13%,#fff)}
.blk-h .grow{flex:1;min-width:0}
.blk-h h5{font-size:1rem;font-weight:500}
.blk-h small{display:block;color:var(--muted);font:400 .78rem/1.4 var(--bf)}
.blk-h .right{margin-left:auto;display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}
.blk-b{padding:1.25rem 1.4rem}
.blk-b.flush{padding:0}
.blk .row:last-child,.blk .grid:last-child{margin-bottom:0}
.blk.danger{--acc:var(--danger)} .blk.ok{--acc:#1fae62} .blk.info{--acc:#0b94d6} .blk.gray{--acc:#8894a3}
.sub{border:1px solid var(--line2);border-radius:.4rem;overflow:hidden;min-width:0;background:#fff}
.sub .box-title{margin:0;padding:.6rem 1rem;background:#fafbfd;border-bottom:1px solid var(--line)}
.sub .sub-b{padding:.9rem 1rem}
.btn-light{background:#fff;border-color:#fff;color:var(--scheme)} .btn-light:hover:not(:disabled){background:var(--scheme-l);border-color:var(--scheme-l);color:var(--scheme)}

/* bosh sahifa: umumiy holat bloki */
.hero{display:flex;align-items:center;gap:1.6rem;flex-wrap:wrap;padding:1.6rem 1.8rem;margin-bottom:1.5rem;border-radius:.5rem;color:#fff;
  background:linear-gradient(120deg,var(--scheme2),var(--scheme)),repeating-linear-gradient(45deg,transparent 0 14px,rgba(255,255,255,.07) 14px 28px);background-blend-mode:normal}
.ring{--p:0;width:6.2rem;height:6.2rem;border-radius:50%;flex:none;display:grid;place-items:center;background:conic-gradient(#fff calc(var(--p)*1%),rgba(255,255,255,.22) 0)}
.ring b{width:4.9rem;height:4.9rem;border-radius:50%;display:grid;place-items:center;background:#7a52d6;font:500 1.35rem var(--hf);letter-spacing:-.03em}
.hero-t{flex:1 1 24rem;min-width:0} .hero-t h3{color:#fff;font-size:1.35rem;font-weight:500} .hero-t p{margin:.25rem 0 0;opacity:.92;font-size:.9rem;max-width:70ch}
.hero-t .hero-s{font-size:.8rem;opacity:.8}
.hero-a{display:flex;gap:.7rem;flex-wrap:wrap}
.legend{display:flex;gap:.4rem 1.1rem;flex-wrap:wrap;align-items:center;font-size:.78rem;color:var(--muted);margin:-.4rem 0 1.2rem}
.legend span{display:inline-flex;align-items:center;gap:.4rem}
.sq{display:block;width:1.05rem;height:1.05rem;border-radius:.2rem;background:#e1e6ec;transition:transform .12s}
a.sq:hover{transform:scale(1.25);outline:2px solid rgba(0,0,0,.12)}
.sq.ok,.sq.has{background:var(--success)} .sq.error{background:var(--danger)} .sq.queued{background:var(--info)} .sq.running{background:var(--warning);animation:blink 1s infinite} .sq.stopped{background:#b8c0ca}
.legend .sq{width:.8rem;height:.8rem}
.cat .pct{font:500 .82rem var(--hf);color:var(--acc);white-space:nowrap}
.cat .progress{height:.25rem} .cat .progress i{background:var(--acc)}
.ptiles{display:grid;gap:1rem;grid-template-columns:repeat(auto-fit,minmax(min(17.5rem,100%),1fr))}
.ptile{border:1px solid var(--line2);border-radius:.45rem;padding:1rem;display:flex;flex-direction:column;gap:.8rem;min-width:0;background:#fff}
.ptile-h{display:flex;gap:.7rem;align-items:flex-start}
.ptile .pn{width:1.7rem;height:1.7rem;border-radius:50%;flex:none;display:grid;place-items:center;font:600 .78rem var(--hf);color:#fff;background:var(--acc)}
.ptile h6{font-size:.9rem;font-weight:500;line-height:1.3} .ptile small{display:block;color:var(--muted);font-size:.72rem;margin-top:.15rem;word-break:break-word}
.ptile .grow{flex:1;min-width:0}
.ptile .cnt{font:300 1.5rem/1 var(--hf);color:var(--head);white-space:nowrap} .ptile .cnt i{font-style:normal;font-size:.8rem;color:var(--muted)}
.sqs{display:flex;flex-wrap:wrap;gap:.28rem}
.ptile-f{display:flex;gap:.5rem;flex-wrap:wrap;margin-top:auto} .ptile-f .btn{flex:1 1 auto;justify-content:center}

/* ---------- bosh sahifa infografikasi ---------- */
.how{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0;margin-bottom:1.5rem;background:#fff;border-radius:.5rem;box-shadow:0 1px 3px rgba(60,72,88,.08);padding:1.1rem .6rem}
.how .st{position:relative;display:flex;flex-direction:column;align-items:center;text-align:center;gap:.45rem;padding:0 .8rem;color:inherit}
.how a.st:hover h6{color:var(--scheme)}
.how .st::after{content:"";position:absolute;top:1.35rem;left:calc(50% + 1.9rem);right:calc(-50% + 1.9rem);height:2px;background:repeating-linear-gradient(90deg,#cfc1f7 0 6px,transparent 6px 11px)}
.how .st:last-child::after{display:none}
.how .bub{position:relative;width:2.8rem;height:2.8rem;border-radius:50%;display:grid;place-items:center;font-size:1.15rem;color:#fff;background:linear-gradient(135deg,var(--scheme2),var(--scheme))}
.how .bub em{position:absolute;top:-.3rem;right:-.3rem;width:1.15rem;height:1.15rem;border-radius:50%;background:#fff;color:var(--scheme);font:600 .65rem/1.15rem var(--hf);font-style:normal;box-shadow:0 0 0 2px var(--scheme-l)}
.how h6{font-size:.86rem;font-weight:500} .how p{margin:0;font-size:.76rem;line-height:1.45;color:var(--muted);max-width:26ch}
.info3{display:grid;gap:1.5rem;margin-bottom:1.5rem;grid-template-columns:minmax(0,5fr) minmax(0,6fr) minmax(0,5fr)}
.info3 .blk{margin:0;display:flex;flex-direction:column} .info3 .blk-b{flex:1}
.donut-w{display:flex;align-items:center;gap:1.3rem;flex-wrap:wrap;justify-content:center}
.donut{width:9rem;height:9rem;flex:none}
.donut text{font-family:var(--hf);fill:var(--head)}
.lg{flex:1;min-width:9rem;list-style:none;margin:0;padding:0;font-size:.82rem}
.lg li{display:flex;align-items:center;gap:.55rem;padding:.28rem 0;border-bottom:1px dashed var(--line2)} .lg li:last-child{border:0}
.lg i{width:.75rem;height:.75rem;border-radius:.2rem;flex:none} .lg b{margin-left:auto;color:var(--head);font-weight:500} .lg small{color:var(--muted);min-width:2.6rem;text-align:right}
.cbar{display:grid;grid-template-columns:auto 1fr auto;gap:.2rem .7rem;align-items:center;padding:.5rem 0;border-bottom:1px dashed var(--line2);color:inherit}
.cbar:last-child{border:0} a.cbar:hover .nm{color:var(--scheme)}
.cbar .ci{width:1.9rem;height:1.9rem;border-radius:.45rem;display:grid;place-items:center;color:#fff;background:var(--acc);grid-row:1/3}
.cbar .nm{font:500 .84rem var(--hf);color:var(--head)} .cbar .vl{font:500 .8rem var(--hf);color:var(--acc);white-space:nowrap}
.cbar .tr{grid-column:2/4;display:flex;height:.55rem;border-radius:1rem;overflow:hidden;background:#e9edf2}
.cbar .tr i{display:block;height:100%} .cbar .tr .e{background:var(--danger)} .cbar .tr .q{background:var(--info)}
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:.8rem;height:100%}
.kpi{border:1px solid var(--line2);border-radius:.45rem;padding:.8rem .9rem;display:flex;flex-direction:column;gap:.15rem;min-width:0}
.kpi .ic{font-size:1.15rem;color:var(--k,var(--scheme))} .kpi b{font:300 1.6rem/1.15 var(--hf);color:var(--head);letter-spacing:-.03em;word-break:break-word} .kpi span{font-size:.74rem;line-height:1.35;color:var(--muted)}
.hbar{display:grid;grid-template-columns:3.4rem 1fr auto;gap:.6rem;align-items:center;padding:.38rem 0;font-size:.8rem;color:inherit}
.hbar .lb{font:500 .76rem var(--hf);color:var(--muted)} .hbar .tt{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--menu)} a.hbar:hover .tt{color:var(--scheme)}
.hbar .bw{grid-column:2/3;height:.45rem;border-radius:1rem;background:#e9edf2;overflow:hidden} .hbar .bw i{display:block;height:100%;border-radius:1rem;background:linear-gradient(90deg,var(--scheme2),var(--scheme))}
.hbar .sec{grid-row:1/3;grid-column:3;font:500 .82rem var(--hf);color:var(--head);white-space:nowrap} .hbar .lb{grid-row:1/3}
.envgrid{list-style:none;margin:0;padding:0;display:grid;gap:.6rem;grid-template-columns:repeat(auto-fill,minmax(min(15.5rem,100%),1fr))}
.envgrid li{display:flex;gap:.6rem;align-items:flex-start;padding:.6rem .75rem;border:1px solid var(--line2);border-radius:.45rem;font-size:.82rem;line-height:1.4;min-width:0}
.envgrid li.y{background:#f3fcf7;border-color:#c9eedb} .envgrid li.n{background:#fef5f3;border-color:#f6cfc8}
.envgrid .ic{font-size:1.1rem;margin-top:.05rem} .envgrid li.y .ic{color:#1fae62} .envgrid li.n .ic{color:var(--danger)}
.envgrid li>div{flex:1;min-width:0} .envgrid .btn{margin-top:.5rem} .envgrid li .btn .ic{color:inherit;font-size:1em;margin:0}
.envgrid li.w{background:#fff9e8;border-color:#f0dca0} .envgrid li.w .ic{color:#c98a00}
.envgrid code{display:block;margin-top:.2rem;color:#a63a2b;word-break:break-word;white-space:normal}
.dlbox{margin-top:1.1rem;padding-top:1rem;border-top:1px solid var(--line)}
.dlbtns{display:flex;gap:.5rem;flex-wrap:wrap}
.dlres{margin-top:.6rem;border:1px solid var(--line2);border-radius:.45rem;overflow:hidden;font-size:.82rem}
.dlres summary{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;padding:.55rem .8rem;cursor:pointer;list-style:none;background:#fafbfd}
.dlres summary::-webkit-details-marker{display:none}
.dlres summary .msg{flex:1;min-width:12rem;color:var(--menu)} .dlres summary u{color:var(--scheme);text-decoration:none;font-size:.76rem;white-space:nowrap}
.dlres pre{margin:0;padding:.7rem .9rem;font:.74rem/1.5 Consolas,monospace;white-space:pre-wrap;word-break:break-word;max-height:14rem;overflow:auto;border-top:1px solid var(--line);color:var(--menu)}
.dlres.warn{border-color:#f0d9a8} .dlres.warn summary{background:#fff8e6}

/* topshiriq sahifasi */
.thead{display:flex;gap:1.2rem;align-items:center;flex-wrap:wrap;padding:1.3rem 1.4rem;margin-bottom:1rem;border-radius:.5rem;background:#fff;box-shadow:0 1px 3px rgba(60,72,88,.08);border-left:4px solid var(--scheme)}
.thead .tx{flex:1;min-width:13rem}
.thead h4{font-size:1.25rem;font-weight:500;text-wrap:balance}
.chips{display:flex;flex-wrap:wrap;gap:.35rem;margin-top:.55rem}
.chip{display:inline-flex;align-items:center;gap:.35rem;font-size:.74rem;line-height:1.3;padding:.2rem .6rem;border-radius:10rem;background:var(--bg);border:1px solid var(--line2);color:var(--menu);max-width:100%;word-break:break-word}
.chip b{font-weight:500;color:var(--muted)}
.thead .act{display:flex;flex-direction:column;align-items:flex-end;gap:.6rem}
.stepnav{display:flex;gap:.4rem;overflow-x:auto;padding:.5rem;margin-bottom:1.3rem;background:#fff;border-radius:.5rem;box-shadow:0 1px 3px rgba(60,72,88,.08);position:sticky;top:calc(var(--nav-h) + .4rem);z-index:30;scrollbar-width:thin}
.stepnav a{display:inline-flex;align-items:center;gap:.45rem;white-space:nowrap;font:500 .78rem var(--hf);color:var(--menu);padding:.35rem .8rem .35rem .4rem;border-radius:10rem;cursor:pointer}
.stepnav a:hover{background:var(--scheme-l);color:var(--scheme)}
.stepnav a i{font-style:normal;width:1.45rem;height:1.45rem;border-radius:50%;display:grid;place-items:center;background:var(--scheme-l);color:var(--scheme);font-size:.72rem}
.callout{display:flex;gap:.9rem;padding:1rem 1.2rem;border-radius:.45rem;background:#eafaf1;border:1px solid #bfe9d2;color:#1d5c3d;font-size:.9rem;line-height:1.6;margin-top:1rem}
.callout .ic{font-size:1.3rem;color:#1fae62;margin-top:.15rem}
.callout b{display:block;font:600 .7rem var(--hf);letter-spacing:.1em;text-transform:uppercase;color:#1fae62;margin-bottom:.15rem}
.callout p{margin:0} .callout p+p{margin-top:.4rem}
.callout.err{background:#fdecea;border-color:#f5c4bd;color:#8f3125} .callout.err .ic,.callout.err b{color:var(--danger)}
.io{display:grid;gap:1rem;grid-template-columns:repeat(2,minmax(0,1fr))}
.io .widget-bg{box-shadow:none;border:1px solid var(--line2);border-radius:.4rem;overflow:hidden}
.blk-b .term{border-radius:.4rem}

/* ---------- yon menyu: kategoriya bloklari va alohida topshiriq kartalari ---------- */
.cgroup{--acc:var(--scheme);margin:.85rem 0 0;border:1px solid var(--line2);border-radius:.6rem;overflow:hidden;background:#fff;box-shadow:0 1px 2px rgba(60,72,88,.06)}
.cg-h{display:flex;align-items:center;gap:.6rem;padding:.6rem .7rem;font:600 .76rem/1.25 var(--hf);letter-spacing:.04em;text-transform:uppercase;color:var(--acc);
  background:var(--scheme-l);background:color-mix(in srgb,var(--acc) 10%,#fff);border-bottom:1px solid var(--line2)}
.cg-h .grow{flex:1;min-width:0}
.cg-i{width:1.75rem;height:1.75rem;border-radius:.4rem;flex:none;display:grid;place-items:center;background:var(--acc);color:#fff;font-size:.95rem}
.cg-c{font:600 .7rem var(--hf);letter-spacing:0;background:#fff;border:1px solid var(--line2);color:var(--acc);border-radius:10rem;padding:.12rem .5rem;white-space:nowrap}
.cg-b{list-style:none;margin:0;padding:.2rem .4rem .35rem}
.cg-b>li+li{border-top:1px dashed var(--line2)}
.cg-b>li>button{display:flex;align-items:center;gap:.6rem;width:100%;text-align:left;background:none;border:0;cursor:pointer;font:600 .84rem var(--hf);color:var(--menu);padding:.62rem .35rem;border-radius:.3rem}
.cg-b>li>button:hover,.cg-b>li.active>button{color:var(--acc)}
.cg-b>li>button svg{color:var(--acc)}
.cg-b .badge{background:#eef1f5}
.cg-b .sub-menu{padding:.1rem 0 .45rem;margin:0;border:0}
.cg-b .sub-menu li{margin:.32rem 0}
.cg-b .sub-menu a{grid-template-columns:auto 1fr .6rem;gap:.5rem;padding:.5rem .55rem;border:1px solid var(--line2);border-left:3px solid #d5dbe2;border-radius:.4rem;background:#fafbfd;
  font-weight:600;font-size:.8rem;line-height:1.35;color:var(--menu);transition:box-shadow .15s,transform .15s}
.cg-b .sub-menu a:hover{box-shadow:0 2px 6px rgba(60,72,88,.12);transform:translateX(2px);color:var(--acc)}
.cg-b .sub-menu a.ok,.cg-b .sub-menu a.has{border-left-color:var(--success)} .cg-b .sub-menu a.error{border-left-color:var(--danger)}
.cg-b .sub-menu a.running{border-left-color:var(--warning)} .cg-b .sub-menu a.queued{border-left-color:var(--info)}
.cg-b .sub-menu .n{font:600 .7rem/1.5 var(--hf);color:var(--acc);background:#fff;border:1px solid var(--line2);border-radius:.3rem;padding:0 .32rem}
.cg-b .sub-menu a.sel{background:var(--scheme-l);background:color-mix(in srgb,var(--acc) 10%,#fff);border-color:var(--acc);color:var(--acc);box-shadow:0 0 0 1px var(--acc)}
.sidebar-nav{padding:0 .7rem 1.5rem;background:#f8f9fc}
.side-menu>li>a{font-weight:600}

/* ---------- umumiy sayqal ---------- */
body{background:linear-gradient(180deg,#f3f1fb 0,#f5f7fa 22rem) fixed,var(--bg)}
.widget-bg{border-radius:.5rem} .vcard{overflow:hidden} .t-num{box-shadow:0 4px 12px rgba(130,83,235,.3)}
.page-title{box-shadow:0 1px 0 var(--line)} .page-title h6{font-weight:600}
.btn{border-radius:.4rem} .btn-primary{box-shadow:0 2px 6px rgba(130,83,235,.25)}
.blk,.hero,.how,.thead,.stepnav{box-shadow:0 2px 10px rgba(60,72,88,.07)}
.hero{border-radius:.75rem} .blk{border-radius:.6rem}

/* ---------- formulalar (Deep Learning asoslari) ---------- */
.fx{display:grid;gap:.7rem;margin-top:1.1rem}
.fx-r{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);border:1px solid var(--line2);border-radius:.45rem;overflow:hidden}
.fx-f{padding:.8rem 1rem;background:#faf8ff;border-right:1px solid var(--line2);display:flex;flex-direction:column;gap:.45rem;justify-content:center;min-width:0}
.fx-f .tex{font-size:1.02rem;color:var(--head);overflow-x:auto;overflow-y:hidden;max-width:100%}
.fx-f small{color:var(--muted);font-size:.78rem;line-height:1.45}
.fx-c{margin:0;padding:.8rem 1rem;font:.78rem/1.55 Consolas,"Cascadia Mono",monospace;white-space:pre-wrap;word-break:break-word;color:#3a2f6b;background:#fff;align-self:center}
.exp{margin:0;padding:.8rem 1rem;font:.76rem/1.5 Consolas,monospace;white-space:pre-wrap;word-break:break-word;color:var(--menu);max-height:14rem;overflow:auto}

/* ---------- kategoriya kartalari (bosh sahifa) va kategoriya sahifasi ---------- */
.ring.sm{width:3.5rem;height:3.5rem;background:conic-gradient(var(--acc) calc(var(--p)*1%),#e9edf2 0)}
.ring.sm b{width:2.7rem;height:2.7rem;background:#fff;color:var(--head);font:600 .78rem var(--hf);letter-spacing:0}
.ctiles{display:grid;gap:1.3rem;margin-bottom:1.5rem;grid-template-columns:repeat(auto-fit,minmax(min(21rem,100%),1fr))}
.ctile{--acc:var(--scheme);display:flex;flex-direction:column;background:#fff;border-radius:.7rem;overflow:hidden;box-shadow:0 2px 10px rgba(60,72,88,.07);border-top:4px solid var(--acc);min-width:0;transition:transform .15s,box-shadow .15s}
.ctile:hover{transform:translateY(-3px);box-shadow:0 8px 22px rgba(60,72,88,.13)}
.ctile-h{display:flex;align-items:center;gap:.9rem;padding:1.1rem 1.2rem .9rem;color:inherit}
.cti{width:2.9rem;height:2.9rem;border-radius:.7rem;flex:none;display:grid;place-items:center;font-size:1.35rem;color:#fff;background:var(--acc);box-shadow:0 4px 10px color-mix(in srgb,var(--acc) 35%,transparent)}
.ctile-h .grow{flex:1;min-width:0} .ctile-h h5{font-size:1.08rem;font-weight:600} .ctile-h small{display:block;margin-top:.15rem;color:var(--muted);font-size:.76rem;line-height:1.4}
.ctile-b{padding:0 1.2rem 1rem;flex:1}
.cstats{display:grid;grid-template-columns:repeat(3,1fr);gap:.5rem;margin-bottom:.8rem}
.cstats span{padding:.45rem .6rem;border-radius:.45rem;background:#f6f7fb;font-size:.72rem;color:var(--muted);line-height:1.3}
.cstats b{display:block;font:600 1.1rem var(--hf);color:var(--head)} .cstats .e b{color:var(--danger)} .cstats .g b{color:#1fae62}
.prow{display:grid;grid-template-columns:1fr auto;gap:.15rem .7rem;padding:.42rem 0;color:inherit;border-top:1px dashed var(--line2)}
.prow .pt{font:500 .8rem/1.35 var(--hf);color:var(--menu)} a.prow:hover .pt{color:var(--acc)} .prow .pv{font:600 .76rem var(--hf);color:var(--acc);white-space:nowrap}
.prow .tr{grid-column:1/3;height:.35rem;border-radius:1rem;background:#e9edf2;overflow:hidden} .prow .tr i{display:block;height:100%;background:var(--acc)}
.ctile-f{display:flex;gap:.6rem;padding:.9rem 1.2rem 1.1rem;border-top:1px solid var(--line);background:#fbfbfe} .ctile-f .btn{flex:1;justify-content:center}
.ctile .btn-primary,.tcards .btn-primary,.blk-h .btn-primary[data-runpart]{background:var(--acc);border-color:var(--acc);box-shadow:none}
.ctile .btn-primary:hover:not(:disabled),.tcards .btn-primary:hover:not(:disabled),.blk-h .btn-primary[data-runpart]:hover:not(:disabled){background:var(--acc);border-color:var(--acc);filter:brightness(.92)}
.chero{--acc:var(--scheme);display:flex;align-items:center;gap:1.4rem;flex-wrap:wrap;padding:1.5rem 1.7rem;margin-bottom:1.2rem;border-radius:.75rem;color:#fff;
  background:linear-gradient(120deg,color-mix(in srgb,var(--acc) 78%,#1e1b2e),var(--acc));box-shadow:0 6px 20px color-mix(in srgb,var(--acc) 30%,transparent)}
.chero .cti{width:3.6rem;height:3.6rem;font-size:1.7rem;background:rgba(255,255,255,.18);box-shadow:none}
.chero .tx{flex:1 1 20rem;min-width:0} .chero h3{color:#fff;font-size:1.4rem;font-weight:600} .chero p{margin:.25rem 0 0;font-size:.88rem;opacity:.92}
.chero .nums{display:flex;gap:.6rem;flex-wrap:wrap;margin-top:.8rem}
.chero .nums span{padding:.3rem .75rem;border-radius:10rem;background:rgba(255,255,255,.16);font-size:.78rem} .chero .nums b{font-weight:600}
.chero .acts{display:flex;gap:.6rem;flex-wrap:wrap} .chero .btn-light{color:var(--acc)}
.fchips{display:flex;gap:.5rem;flex-wrap:wrap;margin-bottom:1.2rem}
.fchips button{font:500 .8rem var(--hf);padding:.42rem .95rem;border-radius:10rem;border:1px solid var(--line2);background:#fff;color:var(--menu);cursor:pointer}
.fchips button b{font-weight:600;opacity:.65;margin-left:.3rem} .fchips button:hover{border-color:var(--scheme);color:var(--scheme)}
.fchips button.on{background:var(--scheme);border-color:var(--scheme);color:#fff}
.tcards{display:grid;gap:.9rem;grid-template-columns:repeat(auto-fill,minmax(min(16.5rem,100%),1fr))}
.tcard{display:flex;flex-direction:column;border:1px solid var(--line2);border-left:4px solid #d5dbe2;border-radius:.55rem;background:#fff;min-width:0;transition:box-shadow .15s,transform .15s}
.tcard:hover{box-shadow:0 5px 14px rgba(60,72,88,.12);transform:translateY(-2px)}
.tcard.ok,.tcard.has{border-left-color:var(--success)} .tcard.error{border-left-color:var(--danger)} .tcard.running{border-left-color:var(--warning)} .tcard.queued{border-left-color:var(--info)}
.tc-m{display:flex;flex-direction:column;gap:.4rem;padding:.85rem .9rem .6rem;color:inherit;flex:1}
.tc-n{align-self:flex-start;font:600 .7rem/1.6 var(--hf);color:var(--acc);background:color-mix(in srgb,var(--acc) 10%,#fff);border-radius:.3rem;padding:0 .45rem}
.tc-m b{font:600 .88rem/1.35 var(--hf);color:var(--head)} .tc-m:hover b{color:var(--acc)}
.tc-m small{font-size:.74rem;line-height:1.4;color:#a63a2b;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.tc-f{display:flex;align-items:center;gap:.4rem;padding:.55rem .9rem .75rem} .tc-f .badge{margin-right:auto}
a.cg-h:hover{filter:brightness(.97)} a.cg-h.on{box-shadow:inset 3px 0 0 var(--acc)}
.chip a{color:var(--scheme);font-weight:500}

.run-strip{display:none}
.backdrop{display:none}
.lbl-s{display:none}

/* ================= moslashuvchanlik ================= */
/* juda keng ekran (2K/4K, televizor): matn satrlari haddan tashqari cho'zilmasin */
@media (min-width:1800px){ .goal,.runall p{max-width:95ch} .tbl{max-height:28rem} pre.log{max-height:28rem} }

/* kichik noutbuk */
@media (max-width:1280px){
  :root{--side-w:15.5rem}
  .main-wrapper{padding-left:1.4rem;padding-right:1.4rem} .page-title{margin:0 -1.4rem 1.4rem;padding:.9rem 1.4rem} .footer{margin:auto -1.4rem 0;padding:1rem 1.4rem}
  .row,.grid{gap:1.1rem} .row{margin-bottom:1.1rem}
  .c4{grid-template-columns:repeat(2,minmax(0,1fr))} .c3{grid-template-columns:repeat(2,minmax(0,1fr))} .c75{grid-template-columns:1fr}
  .info3{grid-template-columns:repeat(2,minmax(0,1fr));gap:1.1rem;margin-bottom:1.1rem} .info3 .blk:first-child{grid-column:1/-1}
}

/* planshet va telefon: yon menyu tugma bilan ochiladigan panelga aylanadi */
@media (max-width:960px){
  :root{--nav-h:3.75rem}
  .menu-btn{display:grid;place-items:center;min-width:3.25rem;padding:0;font-size:1.35rem}
  .navbar-header{width:auto;background:none;padding:0 .5rem 0 0;gap:.55rem;min-width:0} .navbar-header small{display:none}
  .navbar-header .mark{width:2rem;height:2rem} .navbar-header b{font-size:1.05rem}
  .nav-mid{display:none} .nav-right{margin-left:auto;padding:0 .8rem 0 .4rem;gap:.5rem}
  .site-sidebar{width:min(20rem,86vw);z-index:120;transform:translateX(-102%);transition:transform .25s;box-shadow:0 0 30px rgba(0,0,0,.25)}
  body.side-open .site-sidebar{transform:none}
  .backdrop{display:block;position:fixed;inset:var(--nav-h) 0 0 0;z-index:110;background:rgba(30,27,46,.45);opacity:0;pointer-events:none;transition:opacity .25s}
  body.side-open .backdrop{opacity:1;pointer-events:auto} body.side-open{overflow:hidden}
  .main-wrapper{margin-left:0;padding-left:1.1rem;padding-right:1.1rem} .page-title{margin:0 -1.1rem 1.2rem;padding:.75rem 1.1rem;min-height:0} .footer{margin:auto -1.1rem 0;padding:1rem 1.1rem}
  .run-strip:not(:empty){display:block;position:sticky;top:var(--nav-h);z-index:40;margin:0 -1.1rem;padding:.45rem 1.1rem;background:#fff8dc;color:#5a4500;
    font:500 .78rem var(--hf);border-bottom:1px solid #f0e2a8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .run-strip i{display:inline-block;width:.55rem;height:.55rem;border-radius:50%;background:#e0a800;margin-right:.5rem;animation:blink 1s infinite}
  .t-head{flex-wrap:wrap} .t-head .right{margin-left:0}
  .thead .act{align-items:flex-start}
  .sec-label{flex-wrap:wrap;gap:.5rem .8rem} .sec-label small{flex:1 1 14rem} .sec-label:has(.btn)::after{display:none}
  .sub-menu a{padding:.55rem .5rem} .side-menu>li>a,.side-menu>li>button{padding:.8rem .6rem}       /* barmoq uchun kattaroq nishon */
}

/* telefon */
@media (max-width:640px){
  .main-wrapper{padding-left:.8rem;padding-right:.8rem} .page-title{margin:0 -.8rem 1rem;padding:.7rem .8rem;gap:.35rem .8rem} .footer{margin:auto -.8rem 0;padding:.9rem .8rem;font-size:.74rem}
  .run-strip:not(:empty){margin:0 -.8rem;padding:.45rem .8rem}
  .row,.grid{gap:.8rem} .row{margin-bottom:.8rem}
  .c2,.c3,.c75{grid-template-columns:1fr} .c4{grid-template-columns:repeat(2,minmax(0,1fr))}
  .widget-body{padding:1rem} .widget-heading{padding:1rem 1rem 0} .cap,.meta,.note{padding-left:1rem;padding-right:1rem} .fcard pre{padding:.8rem 1rem}
  .page-title h6{font-size:1.05rem} .page-title p{flex-basis:100%;font-size:.78rem} .page-title .breadcrumb{display:none}
  .page-title .right{margin-left:0;flex-basis:100%} .page-title .right .btn{flex:1;justify-content:center}
  .stat{flex-direction:column;align-items:flex-start;gap:.6rem;padding:1rem} .stat .ico{width:2.6rem;height:2.6rem;font-size:1.05rem} .stat b{font-size:1.7rem}
  .sec-label{flex-wrap:wrap;gap:.5rem .7rem;margin:1.5rem 0 .8rem;letter-spacing:.1em} .sec-label::after{display:none}
  .sec-label small{flex-basis:100%;order:3} .sec-label .btn{order:4;flex:1 1 100%;justify-content:center;white-space:normal;padding:.55rem .8rem;font-size:.8rem}
  .runall{flex-direction:column;align-items:stretch;gap:1rem;padding:1.1rem 1rem} .runall .acts{margin-left:0} .runall .acts .btn{flex:1 1 100%;justify-content:center;white-space:normal}
  .t-head{padding:1rem;gap:.8rem;flex-wrap:nowrap;align-items:flex-start;position:relative} .t-num{width:3.2rem;height:3.2rem;font-size:1.35rem} .t-num.sm{font-size:1rem}
  .t-head h4{font-size:1.05rem} .t-head .right{position:static;flex-basis:100%} .t-head{flex-wrap:wrap} .t-head>div:nth-child(2){flex:1;min-width:0}
  .t-head p{font-size:.74rem;word-break:break-word}
  .goal{font-size:.9rem}
  .ctrl{gap:.7rem} .ctrl .fld,.ctrl .fld-s{flex:1 1 100%;width:auto} .ctrl .btn{flex:1 1 100%;justify-content:center}
  .btn{min-height:2.5rem} .btn-sm{min-height:2.2rem;padding:.3rem .8rem} .btn-lg{padding:.7rem 1rem}
  .part-w .btn{flex:1 1 0;justify-content:center;white-space:normal;text-align:center;line-height:1.25;font-size:.72rem;padding:.3rem .5rem}
  .part-w .big{font-size:1.5rem;line-height:1.2} .part-w .progress{margin:.4rem 0 .7rem} .part-w .hint{display:none}
  .imgs.n2,.imgs.n3{grid-template-columns:1fr} .imgs img{max-height:16rem}
  .checks li{flex-wrap:wrap;gap:.2rem .6rem} .checks code{flex-basis:100%;margin-left:1.75rem;text-align:left;white-space:normal}
  .vcard .acts .btn{flex:1;justify-content:center} .drop{padding:1.4rem 1rem}
  pre.log{font-size:.72rem;max-height:18rem} .term-hd{font-size:.7rem;word-break:break-all}
  .cap{flex-wrap:wrap;gap:.3rem .6rem} .cap h5{white-space:normal;word-break:break-word;flex:1;min-width:0} .cap .right{margin-left:0}
  .thumbs{grid-template-columns:repeat(auto-fill,minmax(6rem,1fr));padding:.8rem 1rem}
  .navbar-header b{display:none} .lbl-l{display:none} .lbl-s{display:inline}
  .nav-right label{display:inline;font-size:.72rem} .nav-right input{width:3.9rem;padding:.35rem .45rem}
  .blk{margin-bottom:1rem} .blk-h{padding:.75rem 1rem;gap:.6rem} .blk-b{padding:1rem} .blk-h .right{margin-left:0;flex-basis:100%} .blk-h .right .btn{flex:1;justify-content:center;white-space:normal}
  .hero{padding:1.2rem 1rem;gap:1rem;margin-bottom:1rem} .ring{width:4.6rem;height:4.6rem} .ring b{width:3.6rem;height:3.6rem;font-size:1.05rem} .hero-t{min-width:0;flex:1} .hero-t h3{font-size:1.1rem}
  .hero-a{flex-basis:100%} .hero-a .btn{flex:1 1 100%;justify-content:center;white-space:normal}
  .ptiles{gap:.7rem} .ptile{padding:.85rem} .sq{width:1.25rem;height:1.25rem} .legend .sq{width:.8rem;height:.8rem}
  .thead{padding:1rem;gap:.8rem} .thead h4{font-size:1.05rem} .thead .tx{min-width:0;flex:1} .thead .act{flex-basis:100%;flex-direction:row;align-items:center;justify-content:space-between}
  .thead .act .btn{flex:1;justify-content:center}
  .stepnav{margin-bottom:1rem;top:calc(var(--nav-h) + .3rem)} .io{grid-template-columns:1fr}
  .callout{padding:.85rem 1rem;font-size:.86rem}
  .how{grid-template-columns:1fr 1fr;gap:1rem 0;padding:1rem .3rem;margin-bottom:1rem} .how .st::after{display:none} .how .st{padding:0 .5rem}
  .info3{grid-template-columns:1fr;gap:.8rem;margin-bottom:1rem} .donut{width:7.5rem;height:7.5rem} .kpi b{font-size:1.35rem}
  .dlbtns .btn{flex:1 1 100%;justify-content:center;white-space:normal}
  .fx-r{grid-template-columns:1fr} .fx-f{border-right:0;border-bottom:1px solid var(--line2)}
  .ctiles{gap:.8rem;margin-bottom:1rem} .chero{padding:1.1rem 1rem;gap:.9rem;margin-bottom:1rem} .chero h3{font-size:1.15rem} .chero .cti{width:2.8rem;height:2.8rem;font-size:1.3rem}
  .chero .tx{flex:1 1 0} .chero .acts{flex-basis:100%} .chero .acts .btn{flex:1 1 100%;justify-content:center;white-space:normal}
  .fchips{flex-wrap:nowrap;overflow-x:auto;padding-bottom:.2rem;margin-bottom:.9rem} .fchips button{white-space:nowrap;flex:none}
  .tcards{gap:.6rem}
  /* jadvallar kartochka ko'rinishiga o'tadi: har qator alohida blok, ustun nomi chapda */
  table.rt thead{display:none} table.rt,table.rt tbody,table.rt tr,table.rt td{display:block;width:100%}
  table.rt tr{padding:.55rem 0;border-bottom:1px solid var(--line)} table.rt tr:last-child{border:0}
  table.rt td{display:flex;gap:.8rem;padding:.15rem 0;border:0;white-space:normal;min-width:0!important}
  table.rt td::before{content:attr(data-l);flex:0 0 5.5rem;font:500 .66rem/1.9 var(--hf);letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
  .tbl:has(table.rt){max-height:none}
}

/* juda tor telefon */
@media (max-width:360px){
  .c4{grid-template-columns:1fr} .stat{flex-direction:row;align-items:center}
  .nav-right label{display:none} .nav-right{gap:.35rem;padding-right:.5rem} .menu-btn{min-width:2.75rem}
}

/* yotiq telefon: balandlik kam, navbar ixchamlashadi */
@media (max-height:480px) and (max-width:960px){
  :root{--nav-h:3rem} .side-user{padding:.7rem 1.2rem .6rem} .side-user p{margin-bottom:.4rem} .side-search{padding:.5rem 1rem .2rem}
  .media{aspect-ratio:auto;height:70vh} pre.log{max-height:60vh}
}

/* sichqonchasiz (sensorli) qurilma: hover holati yopishib qolmasin */
@media (hover:none){ .btn:hover:not(:disabled){border-color:var(--line2);color:var(--menu)} .btn-primary:hover:not(:disabled){background:var(--scheme);border-color:var(--scheme);color:#fff}
  .btn-danger-o:hover:not(:disabled){background:#fff;border-color:var(--danger);color:var(--danger)} tbody tr:hover{background:none} }

/* chop etish: faqat mazmun */
@media print{ .navbar,.site-sidebar,.backdrop,.run-strip,.footer,.ctrl,.page-title .right{display:none!important} .main-wrapper{margin:0;padding:0} .widget-bg{box-shadow:none;border:1px solid #ddd;break-inside:avoid}
  pre.log,.tbl,.fcard pre{max-height:none;overflow:visible} pre.log{background:#fff;color:#000} .term{background:#fff;border:1px solid #ddd} }
</style>
</head>
<body>
<nav class="navbar">
  <button class="menu-btn" id="menuBtn" aria-label="Menyu" aria-controls="sidebar" aria-expanded="false">☰</button>
  <div class="navbar-header">
    <span class="mark"><svg class="ic" viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4" fill="currentColor" stroke="none"/></svg></span>
    <div><b>Deep Learning Lab</b><small>amaliy topshiriqlar paneli</small></div>
  </div>
  <div class="nav-mid"><span class="nav-run" id="navRun"></span></div>
  <div class="nav-right">
    <label for="mf" title="0 = cheklovsiz (tavsiya). Tez sinash uchun 100-150 qo'ying; 30 dan kichik qiymat kuzatish topshiriqlarini buzadi"><span class="lbl-l">Kadrlar chegarasi</span><span class="lbl-s">Kadr</span></label>
    <input id="mf" type="number" min="0" step="50" value="0">
    <button class="btn btn-danger-o btn-sm" id="stop" disabled>To'xtatish</button>
  </div>
</nav>

<aside class="site-sidebar" id="sidebar">
  <div class="side-user">
    <h6 id="sideTitle">Amaliy topshiriqlar</h6>
    <p id="sideProg">0 / 60 bajarildi</p>
    <div class="progress"><i id="sideBar" style="width:0"></i></div>
  </div>
  <div class="side-search"><input id="q" type="search" placeholder="Topshiriqni qidirish…" aria-label="Topshiriqni qidirish"></div>
  <nav class="sidebar-nav"><ul class="side-menu" id="menu"></ul></nav>
</aside>

<div class="backdrop" id="backdrop"></div>

<main class="main-wrapper">
  <div class="run-strip" id="runStrip" role="status"></div>
  <div id="page"></div>
  <footer class="footer">Deep Learning Lab · Deep Learning asoslari, Video tahlili, Optika, 3D rekonstruksiya, Sahna tahlili · natijalar <code>Output_DL/</code>, <code>Output_Video/</code>, <code>Output_Optika/</code>, <code>Output_M1/</code>, <code>Output_M2/</code> papkalarida</footer>
</main>

<script>
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const pad = n => String(n).padStart(2,'0');
const LABEL = {idle:'Bajarilmagan', has:'Natija bor', queued:'Navbatda', running:'Bajarilmoqda', ok:'Bajarildi', error:'Xato', stopped:"To'xtatilgan"};
const P = {
  home:'<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/>', film:'<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M8 4v16M16 4v16M3 9h5M3 15h5M16 9h5M16 15h5"/>',
  layers:'<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>', play:'<polygon points="7 4 20 12 7 20 7 4"/>', chev:'<path d="M9 6l6 6-6 6"/>', eye:'<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  check:'<circle cx="12" cy="12" r="9"/><path d="M8 12l3 3 5-6"/>', x:'<circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/>',
  clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>', upload:'<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v4h16v-4"/>',
  net:'<circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="6" r="2"/><circle cx="19" cy="18" r="2"/><path d="M6.6 7.4l3.8 3.2M6.6 16.6l3.8-3.2M13.6 10.6l3.8-3.2M13.6 13.4l3.8 3.2"/>',
  cube:'<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/><path d="M4 7.5l8 4.5 8-4.5M12 12v9"/>', scan:'<path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4"/><rect x="8" y="9" width="8" height="6" rx="1"/>',
  down:'<path d="M12 4v12M7 11l5 5 5-5"/><path d="M4 20h16"/>', trash:'<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>', redo:'<path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/>'
};
const ic = n => `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true">${P[n]}</svg>`;
const CAT_IC = {dl:'net', video:'film', optika:'eye', m1:'cube', m2:'scan'};
const catIc = id => CAT_IC[id] || 'layers';
const rich = s => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>');     // shartdagi `kod` bo'laklari
const api = (url, method='GET') => fetch(url, {method}).then(r => r.json());
const fmtSize = b => b > 1048576 ? (b/1048576).toFixed(1)+' MB' : b > 1024 ? (b/1024).toFixed(0)+' KB' : b+' B';
const fmtDur = s => s ? (s >= 60 ? Math.floor(s/60)+' daq '+Math.round(s%60)+' s' : s.toFixed(1)+' s') : '—';
const furl = f => f.url.split('/').map(encodeURIComponent).join('/') + '?v=' + Math.round(f.mtime);
const T = n => D.tasks.find(t => t.n === n);
const vurl = v => v.play ? v.play.split('/').map(encodeURIComponent).join('/') + '?v=' + Math.round(v.mtime) : '';
const isDone = t => t.status === 'ok' || t.status === 'has';

let D = null;                                   // /api/tasks javobi
let S = {route:{page:'home'}, open:{}, keys:{}, logLen:0, filesKey:'', inputKey:'', env:null, msg:null};

/* ---------------- yo'naltirish ---------------- */
function parseRoute(){
  const h = location.hash.replace(/^#\/?/, '');
  const m = h.match(/^task\/(\d+)$/);
  if (m) return {page:'task', n:+m[1]};
  if (h === 'videos') return {page:'videos'};
  const c = h.match(/^cat\/(\w+)$/);
  if (c) return {page:'cat', id:c[1]};
  return {page:'home'};
}
window.addEventListener('hashchange', () => { S.route = parseRoute(); S.keys = {}; S.logLen = 0; setSide(false); render(true); window.scrollTo(0,0); });

/* ---------------- sidebar ---------------- */
function renderSidebar(){
  const q = $('#q').value.trim().toLowerCase();
  const r = S.route;
  const key = JSON.stringify([D.tasks.map(t => t.status), r, S.open, q, D.videos.length]);
  if (key === S.keys.side) return; S.keys.side = key;
  let h = `<li class="${r.page==='home'?'active':''}"><a href="#/">${ic('home')}<span class="grow">Bosh sahifa</span></a></li>
           <li class="${r.page==='videos'?'active':''}"><a href="#/videos">${ic('film')}<span class="grow">Videolar</span><span class="badge scheme">${D.videos.length}</span></a></li>`;
  for (const c of D.cats){
    let block = '';
    for (const p of D.parts.filter(x => x.cat === c.id)){
      const all = D.tasks.filter(t => t.part === p.id);
      const items = all.filter(t => !q || t.label.includes(q) || t.title.toLowerCase().includes(q));
      if (q && !items.length) continue;
      const here = r.page === 'task' && r.n >= p.from && r.n <= p.to;
      const open = q ? true : (S.open[p.id] ?? here);
      const short = l => l.replace(/^(M\d|DL)\./, '');            // yon menyuda "M1.1–M1.10" o'rniga "1–10"
      const first = short(all[0].label), last = short(all[all.length - 1].label);
      block += `<li class="${open?'open':''} ${here?'active':''}"><button data-part="${p.id}">${ic(c.id === 'video' ? 'layers' : catIc(c.id))}<span class="grow">${esc(p.title.split(':')[0])} <small style="font-weight:400;color:var(--muted)">(${first}–${last})</small></span>
              <span class="badge">${all.filter(isDone).length}/${all.length}</span><span class="chev">${ic('chev')}</span></button><ul class="sub-menu">` +
           items.map(t => `<li><a href="#/task/${t.n}" class="${t.status} ${r.page==='task'&&r.n===t.n?'sel':''}" title="${esc(LABEL[t.status])}">
              <span class="n">${t.label}</span><span>${esc(t.title)}</span><i class="dot ${t.status}"></i></a></li>`).join('') + '</ul></li>';
    }
    const call = D.tasks.filter(t => t.cat === c.id);
    if (block) h += `<li class="cgroup" style="--acc:${ACC[c.id] || '#8253eb'}"><a class="cg-h ${r.page === 'cat' && r.id === c.id ? 'on' : ''}" href="#/cat/${c.id}" title="Kategoriya sahifasini ochish"><span class="cg-i">${ic(catIc(c.id))}</span><span class="grow">${esc(c.title)}</span>
        <span class="cg-c">${call.filter(isDone).length} / ${call.length}</span></a><ul class="cg-b">${block}</ul></li>`;
  }
  $('#menu').innerHTML = h;
}
$('#menu').addEventListener('click', ev => {
  const b = ev.target.closest('[data-part]'); if (!b) return;
  const id = +b.dataset.part, li = b.parentElement;
  S.open[id] = !li.classList.contains('open'); renderSidebar();
});
$('#q').addEventListener('input', renderSidebar);
const setSide = on => { document.body.classList.toggle('side-open', on); $('#menuBtn').setAttribute('aria-expanded', on ? 'true' : 'false'); };
$('#menuBtn').onclick = () => setSide(!document.body.classList.contains('side-open'));
$('#backdrop').onclick = () => setSide(false);
document.addEventListener('keydown', e => { if (e.key === 'Escape') setSide(false); });
window.addEventListener('resize', () => { if (window.innerWidth > 960) setSide(false); });

/* ---------------- umumiy qismlar ---------------- */
function renderChrome(){
  const done = D.tasks.filter(isDone).length;
  $('#sideProg').textContent = `${done} / ${D.tasks.length} bajarildi`;
  $('#sideBar').style.width = (done/D.tasks.length*100) + '%';
  $('#sideTitle').textContent = `${D.tasks.length} ta amaliy topshiriq`;
  const cur = D.current ? T(D.current) : null;
  const runTxt = D.current === 0 ? '<i></i>Test videolari yuklanmoqda…'
    : D.current === 100 ? '<i></i>Optika media fayllari tayyorlanmoqda…'
    : D.current === 200 ? '<i></i>M_Data rasmlari yuklanmoqda…'
    : D.current >= 900 ? '<i></i>Kutubxona o\'rnatilmoqda… (jarayon «Muhit holati» blokida)'
    : cur ? `<i></i>Bajarilmoqda: ${cur.label} · ${esc(cur.title)}${D.queue.length ? ' (navbatda yana ' + D.queue.length + ' ta)' : ''}` : '';
  if ($('#navRun').innerHTML !== runTxt){ $('#navRun').innerHTML = runTxt; $('#runStrip').innerHTML = runTxt; }
  $('#stop').disabled = D.current === null && !D.queue.length;
  if (document.activeElement !== $('#mf')) $('#mf').value = D.max_frames;
}
function pageTitle(h, sub, right){
  return `<div class="page-title"><h6>${h}</h6><p>${sub || ''}</p><div class="right">${right || ''}</div></div>`;
}
function runMany(list, what){
  if (!list.length){ alert('Ishga tushiriladigan topshiriq yo\'q — hammasi bajarilgan.'); return; }
  if (!confirm(`${what}: ${list.length} ta topshiriq navbat bilan ishga tushirilsinmi?\n\nBu uzoq davom etishi mumkin. Istalgan payt yuqoridagi "To'xtatish" tugmasi bilan to'xtatasiz.`)) return;
  api('/api/run?n=' + list.map(t => t.n).join(','), 'POST').then(tick);
}
function runPart(id){
  const p = D.parts.find(x => x.id === id);
  if (!confirm(`${p.title}: ${p.to - p.from + 1} ta topshiriq navbat bilan ishga tushirilsinmi?`)) return;
  const ns = []; for (let i = p.from; i <= p.to; i++) ns.push(i);
  api('/api/run?n=' + ns.join(','), 'POST').then(tick);
}

/* ---------------- bosh sahifa ---------------- */
const ACC = {dl:'#d6336c', video:'#8253eb', optika:'#0b94d6', m1:'#12a182', m2:'#e08a0b'};
const fmtTime = s => s >= 3600 ? (s / 3600).toFixed(1) + ' soat' : s >= 90 ? Math.round(s / 60) + ' daq' : (s >= 10 ? Math.round(s) : Math.round(s * 10) / 10) + ' s';
function donut(segs, big, small){                       // segs: [[son, rang], …]
  const R = 42, C = 2 * Math.PI * R, tot = segs.reduce((a, x) => a + x[0], 0) || 1;
  let off = 0, h = `<circle cx="60" cy="60" r="${R}" fill="none" stroke="#e9edf2" stroke-width="14"/>`;
  for (const [v, col] of segs){
    if (!v) continue;
    const len = v / tot * C;
    h += `<circle cx="60" cy="60" r="${R}" fill="none" stroke="${col}" stroke-width="14" stroke-dasharray="${len} ${C - len}" stroke-dashoffset="${-off}" transform="rotate(-90 60 60)"/>`;
    off += len;
  }
  return `<svg class="donut" viewBox="0 0 120 120" role="img" aria-label="${esc(big + ' ' + small)}">${h}
    <text x="60" y="60" text-anchor="middle" font-size="22" font-weight="500">${esc(big)}</text><text x="60" y="76" text-anchor="middle" font-size="8.5" opacity=".6">${esc(small)}</text></svg>`;
}
function renderHome(){
  const e = S.env || {modules:{}, videos:[], uploads:[], synthetic:[], mdata:[]};
  const key = JSON.stringify([D.tasks.map(t => [t.status, t.reason]), D.current, D.queue, D.recent, D.videos.map(v => v.name), D.video, D.download, D.download_optika, D.download_m, D.dl, e]);
  if (key === S.keys.page) return; S.keys.page = key;
  const cnt = st => D.tasks.filter(t => st.includes(t.status)).length;
  const total = D.tasks.length, done = cnt(['ok', 'has']), err = cnt(['error']), inq = cnt(['running', 'queued']), rest = total - done - err - inq;
  const pct = total ? Math.round(done / total * 100) : 0, pc = v => (total ? Math.round(v / total * 100) : 0) + '%';
  const timed = D.tasks.filter(t => t.seconds), secs = timed.reduce((a, t) => a + t.seconds, 0);
  const busy = st => st === 'running' || st === 'queued';
  const curT = D.current ? T(D.current) : null;
  const runBusy = D.current !== null || D.queue.length > 0;
  const todo = D.tasks.filter(t => !isDone(t));
  const errs = D.tasks.filter(t => t.status === 'error');
  const hasM = D.cats.some(c => c.id === 'm1');
  const jobSt = n => ((D.dl || {})[n] || {}).status;
  const chk = (ok, t, cmd, inst) => { const run = inst && busy(jobSt(inst));
    return `<li class="${ok ? 'y' : run ? 'w' : 'n'}">${ic(ok ? 'check' : run ? 'clock' : 'x')}<div>${t}${ok ? '' : `<code>${esc(cmd)}</code>` +
      (inst ? `<button class="btn btn-sm btn-primary" data-inst="${inst}" data-cmd="${esc(cmd)}" ${run ? 'disabled' : ''}>${ic('down')} ${run ? "O'rnatilmoqda…" : "O'rnatish"}</button>` : '')}</div></li>`; };
  const envOk = [e.ffmpeg && e.ffprobe, e.modules.cv2 && e.modules.numpy, e.modules.pandas && e.modules.matplotlib, e.modules.scipy, e.modules.ultralytics,
                 e.modules.transformers && e.modules.torch, D.videos.length > 0, e.uploads.length > 0].concat(hasM ? [(e.mdata || []).length >= 18] : []).concat(D.cats.some(c => c.id === 'dl') ? [e.modules.sklearn && e.modules.skimage] : []);
  const envBad = envOk.filter(x => !x).length;

  const catTile = c => {
    const all = D.tasks.filter(t => t.cat === c.id), n = all.length || 1, k = all.filter(isDone).length, ce = all.filter(t => t.status === 'error').length;
    return `<article class="ctile" id="cat-${c.id}" style="--acc:${ACC[c.id] || '#8253eb'}">
      <a class="ctile-h" href="#/cat/${c.id}"><span class="cti">${ic(catIc(c.id))}</span><div class="grow"><h5>${esc(c.title)}</h5><small>${esc(c.sub)}</small></div>
        <div class="ring sm" style="--p:${Math.round(k / n * 100)}"><b>${Math.round(k / n * 100)}%</b></div></a>
      <div class="ctile-b"><div class="cstats"><span class="g"><b>${k}</b>bajarilgan</span><span class="e"><b>${ce}</b>xato</span><span><b>${all.length - k - ce}</b>qolgan</span></div>` +
        D.parts.filter(p => p.cat === c.id).map(p => { const pa = all.filter(t => t.part === p.id), pk = pa.filter(isDone).length;
          return `<a class="prow" href="#/cat/${c.id}"><span class="pt">${esc(p.title)}</span><span class="pv">${pk} / ${pa.length}</span><span class="tr"><i style="width:${pk / pa.length * 100}%"></i></span></a>`; }).join('') + `</div>
      <div class="ctile-f"><a class="btn btn-sm" href="#/cat/${c.id}">Kategoriyani ochish →</a>
        <button class="btn btn-sm btn-primary" data-runcat="${c.id}" ${runBusy ? 'disabled' : ''}>${ic('play')} Ishga tushirish</button></div></article>`; };
  const catBar = c => {
    const all = D.tasks.filter(t => t.cat === c.id), n = all.length || 1, k = all.filter(isDone).length, ce = all.filter(t => t.status === 'error').length, q = all.filter(t => busy(t.status)).length;
    return `<a class="cbar" href="#/cat/${c.id}" style="--acc:${ACC[c.id] || '#8253eb'}"><span class="ci">${ic(catIc(c.id))}</span>
      <span class="nm">${esc(c.title)}</span><span class="vl">${k} / ${all.length} · ${Math.round(k / n * 100)}%</span>
      <span class="tr"><i style="width:${k / n * 100}%;background:var(--acc)"></i><i class="e" style="width:${ce / n * 100}%"></i><i class="q" style="width:${q / n * 100}%"></i></span></a>`; };
  const slow = timed.slice().sort((a, b) => b.seconds - a.seconds).slice(0, 6), smax = slow.length ? slow[0].seconds : 1;
  const dlJobs = [[0, 'Video'], [100, 'Optika'], [200, 'M1, M2'], [901, "O'rnatish · OpenCV, NumPy"], [902, "O'rnatish · pandas, matplotlib"], [903, "O'rnatish · scipy"],
                  [904, "O'rnatish · ultralytics"], [905, "O'rnatish · torch + transformers"], [906, "O'rnatish · scikit-learn, scikit-image"], [907, "O'rnatish · FFmpeg"]].map(([n, nm]) => Object.assign({n, nm}, (D.dl || {})[n] || {})).filter(x => x.status && x.status !== 'idle');
  const dlCard = x => {
    const lines = (x.log || '').split('\n').map(l => l.replace(/^\[[^\]]+\]\s*/, '').trim()).filter(Boolean);
    const res = lines.slice().reverse().find(l => l.startsWith('NATIJA:'));
    const inst = x.n >= 900;
    const bad = x.status === 'error' || (!inst && /yuklanmadi|bo'lmadi|XATO/.test(x.log || ''));
    const msg = busy(x.status) ? (lines[lines.length - 1] || 'boshlanmoqda…')
      : inst ? (bad ? "o'rnatib bo'lmadi — sababi «batafsil» da: " + (lines.slice().reverse().find(l => /error|xato|not found|denied/i.test(l)) || lines[lines.length - 1] || '')
                    : "o'rnatildi" + (x.seconds ? ` (${fmtTime(x.seconds)})` : '') + '. ' + (lines.slice().reverse().find(l => /^Successfully installed/.test(l)) || (lines.some(l => /already satisfied/.test(l)) ? 'Kutubxona allaqachon o\'rnatilgan edi.' : '')).slice(0, 220))
      : (res ? res.replace('NATIJA:', '').trim() : (lines[lines.length - 1] || 'jurnal bo\'sh'));
    return `<details class="dlres ${bad ? 'warn' : ''}"><summary><span class="badge ${busy(x.status) ? 'running' : bad ? 'error' : 'ok'}">${busy(x.status) ? (inst ? "o'rnatilmoqda" : 'yuklanmoqda') : bad ? (inst ? 'xato' : 'diqqat') : 'tayyor'}</span>
      <span class="msg"><b>${x.nm}:</b> ${esc(msg)}</span><u>batafsil</u></summary><pre>${esc(lines.join('\n'))}</pre></details>`; };

  $('#page').innerHTML = pageTitle('Bosh sahifa', 'umumiy holat, kategoriyalar va muhit',
      `<span class="breadcrumb">DL Lab / <b>Bosh sahifa</b></span>`) + `
    <section class="hero">
      <div class="ring" style="--p:${pct}" role="img" aria-label="${pct}% bajarildi"><b>${pct}%</b></div>
      <div class="hero-t"><h3>Deep Learning Lab</h3>
        <p>${D.cats.length} ta kategoriya · ${total} ta topshiriqdan <b>${done}</b> tasi bajarildi${err ? ` · ${err} tasi xato bilan tugagan` : ''}</p>
        <p class="hero-s">${runBusy ? `Navbat ishlamoqda: hozir ${curT ? curT.label + ' · ' + esc(curT.title) : 'tayyorgarlik'}${D.queue.length ? `, yana ${D.queue.length} ta kutmoqda` : ''}.`
                     : `Topshiriqlar navbat bilan, birin-ketin bajariladi. Xato bergani to'xtatmaydi — keyingisiga o'tiladi.`}</p></div>
      <div class="hero-a">
        <button class="btn btn-light btn-lg" id="runAll" ${runBusy ? 'disabled' : ''}>${ic('play')} Barchasini ishga tushirish (${total})</button>
        <button class="btn btn-outline-light btn-lg" id="runTodo" ${runBusy || !todo.length ? 'disabled' : ''}>Faqat bajarilmaganlarini (${todo.length})</button>
      </div></section>

    <div class="how" aria-label="Panel qanday ishlatiladi">
      <a class="st" data-jump="b-env"><span class="bub">${ic('check')}<em>1</em></span><h6>Muhitni tekshiring</h6><p>${envBad ? `${envBad} ta band tayyor emas — pastdagi «Muhit holati» ga qarang` : 'Hamma dastur va media fayllar tayyor'}</p></a>
      <a class="st" data-jump="b-cats"><span class="bub">${ic('layers')}<em>2</em></span><h6>Topshiriqni tanlang</h6><p>Kategoriya kartasini oching yoki chap menyudagi nomni bosing</p></a>
      <a class="st" data-jump="b-cats"><span class="bub">${ic('play')}<em>3</em></span><h6>Ishga tushiring</h6><p>Bitta topshiriq, butun bo'lim, kategoriya yoki hammasini navbat bilan</p></a>
      <a class="st" data-jump="b-recent"><span class="bub">${ic('eye')}<em>4</em></span><h6>Natijani ko'ring</h6><p>Video, rasm, jadval va xulosa topshiriq sahifasida chiqadi</p></a>
    </div>

    <div class="info3">
      <section class="blk"><div class="blk-h"><span class="num">${ic('clock')}</span><div class="grow"><h5>Topshiriqlar holati</h5><small>jami ${total} ta topshiriq taqsimoti</small></div></div>
        <div class="blk-b"><div class="donut-w">${donut([[done, '#38d57a'], [err, '#e6614f'], [inq, '#03a9f3']], pct + '%', 'bajarildi')}
          <ul class="lg"><li><i style="background:#38d57a"></i>Bajarilgan<b>${done}</b><small>${pc(done)}</small></li>
            <li><i style="background:#e6614f"></i>Xato<b>${err}</b><small>${pc(err)}</small></li>
            <li><i style="background:#03a9f3"></i>Navbatda<b>${inq}</b><small>${pc(inq)}</small></li>
            <li><i style="background:#e1e6ec"></i>Bajarilmagan<b>${rest}</b><small>${pc(rest)}</small></li></ul></div></div></section>
      <section class="blk info"><div class="blk-h"><span class="num">${ic('layers')}</span><div class="grow"><h5>Kategoriyalar bo'yicha</h5><small>yashil — bajarilgan, qizil — xato; bosilsa kategoriya ochiladi</small></div></div>
        <div class="blk-b">${D.cats.map(catBar).join('')}</div></section>
      <section class="blk ok"><div class="blk-h"><span class="num">${ic('scan')}</span><div class="grow"><h5>Raqamlarda</h5><small>hozirgi holat</small></div></div>
        <div class="blk-b"><div class="kpis">
          <div class="kpi" style="--k:#1fae62">${ic('check')}<b>${done}<small style="font-size:.8rem;color:var(--muted)"> / ${total}</small></b><span>bajarilgan topshiriq</span></div>
          <div class="kpi" style="--k:var(--danger)">${ic('x')}<b>${err}</b><span>xato bilan tugagan</span></div>
          <div class="kpi" style="--k:#0b94d6">${ic('clock')}<b>${secs ? fmtTime(secs) : '—'}</b><span>${timed.length ? `${timed.length} ta ishga tushirishga sarflangan vaqt` : 'hali paneldan ishga tushirilmagan'}</span></div>
          <div class="kpi" style="--k:#e08a0b">${ic(curT ? 'play' : 'film')}<b>${curT ? curT.label : D.videos.length}</b><span>${curT ? 'hozir bajarilmoqda' + (D.queue.length ? `, navbatda ${D.queue.length}` : '') : 'video (Video/ papkasida)'}</span></div>
        </div></div></section>
    </div>

    <div class="sec-label" id="b-cats"><span>${ic('layers')}</span>Kategoriyalar <small>kartani oching — ichida bo'limlar va barcha topshiriqlar alohida kartochkalarda</small></div>
    <div class="ctiles">${D.cats.map(catTile).join('')}</div>
    ${errs.length ? `<section class="blk danger"><div class="blk-h"><span class="num">${ic('x')}</span><div class="grow"><h5>Xato bergan topshiriqlar</h5><small>${errs.length} ta · sababi jurnaldan olingan</small></div></div>
      <div class="blk-b"><div class="tbl"><table class="rt"><thead><tr><th>№</th><th>Topshiriq</th><th>Xato sababi</th></tr></thead><tbody>` +
      errs.map(t => `<tr><td data-l="№">${t.label}</td><td class="wrap" data-l="Topshiriq" style="min-width:14rem"><a href="#/task/${t.n}">${esc(t.title)}</a></td><td class="wrap" data-l="Sababi">${esc(t.reason)}</td></tr>`).join('') +
      `</tbody></table></div></div></section>` : ''}
    <div class="row c75" style="align-items:start" id="b-recent">
      <section class="blk info" style="margin:0"><div class="blk-h"><span class="num">${ic('clock')}</span><div class="grow"><h5>So'nggi bajarilgan topshiriqlar</h5><small>paneldan ishga tushirilgan oxirgi 8 tasi</small></div></div><div class="blk-b">` +
        (D.recent.length ? `<div class="tbl"><table class="rt"><thead><tr><th>№</th><th>Kategoriya</th><th>Topshiriq</th><th>Video</th><th>Vaqt</th><th>Holat</th></tr></thead><tbody>` +
          D.recent.map(r => `<tr><td data-l="№">${r.label}</td><td data-l="Kategoriya">${esc((D.cats.find(c => c.id === r.cat) || {}).title || '')}</td><td class="wrap" data-l="Topshiriq"><a href="#/task/${r.n}">${esc(r.title)}</a></td><td data-l="Video">${esc(r.video || 'standart')}</td>
             <td data-l="Vaqt">${r.seconds ?? '—'} s</td><td data-l="Holat"><span class="badge ${r.status}">${LABEL[r.status]}</span></td></tr>`).join('') + '</tbody></table></div>'
          : '<div class="empty">Hali hech bir topshiriq paneldan ishga tushirilmagan.<br>Kategoriyani oching yoki chap menyudan topshiriqni tanlang.</div>') + `</div></section>
      <section class="blk" style="margin:0"><div class="blk-h"><span class="num">${ic('redo')}</span><div class="grow"><h5>Eng uzoq bajarilganlar</h5><small>bajarilish vaqti bo'yicha birinchi ${slow.length || 6} ta</small></div></div><div class="blk-b">` +
        (slow.length ? slow.map(t => `<a class="hbar" href="#/task/${t.n}"><span class="lb">${t.label}</span><span class="tt" title="${esc(t.title)}">${esc(t.title)}</span><span class="sec">${fmtTime(t.seconds)}</span>
            <span class="bw"><i style="width:${Math.max(4, t.seconds / smax * 100)}%"></i></span></a>`).join('')
          : '<div class="empty">Vaqt statistikasi topshiriqlar paneldan ishga tushirilgach paydo bo\'ladi.</div>') + `</div></section>
    </div>
    <section class="blk gray" id="b-env" style="margin-top:1.5rem"><div class="blk-h"><span class="num">${ic('check')}</span><div class="grow"><h5>Muhit holati</h5>
        <small>${envBad ? `${envOk.length} banddan ${envBad} tasi tayyor emas` : `hamma ${envOk.length} band tayyor`} · dasturlar, kutubxonalar va media fayllar</small></div></div>
      <div class="blk-b"><ul class="envgrid">` +
        chk(envOk[0], '<b>FFmpeg / FFprobe</b><br>video kesish va o\'lchash', 'winget install Gyan.FFmpeg', e.winget ? 907 : 0) +
        chk(envOk[1], '<b>OpenCV, NumPy</b><br>hamma kategoriyalar', 'pip install opencv-python', 901) +
        chk(envOk[2], '<b>pandas, matplotlib</b><br>jadval va grafiklar', 'pip install pandas matplotlib', 902) +
        chk(envOk[3], '<b>scipy</b><br>Optika, M1, M2 (bo\'lmasa zaxira ishlaydi)', 'pip install scipy', 903) +
        chk(envOk[4], '<b>ultralytics (YOLO)</b><br>Video 19, 21–60; M2.10, M2.17, M2.50', 'pip install ultralytics lapx', 904) +
        chk(envOk[5], '<b>torch + transformers</b><br>torch: DL.17–19, 23–27, 29, 30, 36; CLIP: Video 41–60', 'pip install torch transformers', 905) +
        chk(envOk[6], `<b>Video/</b> — ${D.videos.length} ta video<br>Video tahlili kirishi`, 'pastdagi «Video» tugmasi') +
        chk(envOk[7], `<b>Uploads/</b> — ${e.uploads.length} ta fayl<br>Optika kirishi` + (e.synthetic.length ? ` (${e.synthetic.length} tasi sintetik)` : ''), 'pastdagi «Optika» tugmasi') +
        (hasM ? chk(envOk[8], `<b>M_Data/</b> — ${(e.mdata || []).length} ta fayl<br>M1, M2 rasmlari`, 'pastdagi «M1, M2» tugmasi') : '') +
        (D.cats.some(c => c.id === 'dl') ? chk(envOk[envOk.length - 1], '<b>scikit-learn, scikit-image</b><br>DL.22, 23, 28, 30, 35, 36', 'pip install scikit-learn scikit-image', 906) : '') + `</ul>
        <p class="hint" style="margin:.8rem 0 0">Qizil kartadagi «O'rnatish» tugmasi kutubxonani shu panel ishlayotgan Python muhitiga o'rnatadi: <code>${esc(e.pyexe || 'python')}</code>${e.venv ? ' (virtual muhit)' : ''}. Jarayon va natija pastda chiqadi.</p>
        <div class="dlbox"><h6 class="box-title">Media fayllarni loyiha papkasiga yuklab olish</h6>
          <p class="hint" style="margin:0 0 .7rem">Tugma yetishmayotgan fayllarni internetdan loyihaning <code>Video/</code>, <code>Uploads/</code>, <code>M_Data/</code> papkalariga yuklaydi. Mavjud fayllar qayta yuklanmaydi; natija shu yerda, tugmalar ostida chiqadi.</p>
          <div class="dlbtns">
            <button class="btn btn-sm btn-primary" id="dl" ${busy(D.download) ? 'disabled' : ''}>${ic('down')} ${busy(D.download) ? 'Yuklanmoqda…' : 'Video: test videolarini yuklash'}</button>
            <button class="btn btn-sm btn-primary" id="dlo" ${busy(D.download_optika) ? 'disabled' : ''}>${ic('down')} ${busy(D.download_optika) ? 'Tayyorlanmoqda…' : 'Optika: media fayllarni tayyorlash'}</button>
            ${hasM ? `<button class="btn btn-sm btn-primary" id="dlm" ${busy(D.download_m) ? 'disabled' : ''}>${ic('down')} ${busy(D.download_m) ? 'Yuklanmoqda…' : 'M1, M2: rasmlarni yuklash'}</button>` : ''}
            <a class="btn btn-sm" href="#/videos">${ic('upload')} O'z videongizni yuklash</a></div>
          <div id="dlres">${dlJobs.map(dlCard).join('')}</div>
          <p class="hint">Sinov videosi: <b>${esc(D.video || 'standart (har topshiriq o\'z videosida)')}</b></p></div></div></section>`;
  const dlRun = n => { $('#dlres').insertAdjacentHTML('afterbegin', '<div class="dlres"><summary style="cursor:default"><span class="badge queued">yuborildi</span><span class="msg">So\'rov yuborildi, natija bir necha soniyada shu yerda chiqadi…</span></summary></div>');
    S.dlOpen = n; api('/api/run?n=' + n, 'POST').then(tick); };
  document.querySelectorAll('[data-inst]').forEach(b => b.onclick = () => {
    if (!confirm(`Quyidagi buyruq shu panel ishlayotgan Python muhitida bajariladi:\n\n${b.dataset.cmd}\n\nInternet kerak; katta kutubxonalar (masalan torch) bir necha daqiqa va yuzlab MB olishi mumkin. Davom etilsinmi?`)) return;
    dlRun(+b.dataset.inst); document.getElementById('b-env').scrollIntoView({behavior:'smooth', block:'start'}); });
  $('#dl').onclick = () => dlRun(0);
  $('#dlo').onclick = () => dlRun(100);
  if ($('#dlm')) $('#dlm').onclick = () => dlRun(200);
  document.querySelectorAll('[data-jump]').forEach(a => a.onclick = () => { const el = document.getElementById(a.dataset.jump); if (el) el.scrollIntoView({behavior:'smooth', block:'start'}); });
  document.querySelectorAll('[data-runpart]').forEach(b => b.onclick = () => runPart(+b.dataset.runpart));
  document.querySelectorAll('[data-runcat]').forEach(b => b.onclick = () => {
    const c = D.cats.find(x => x.id === b.dataset.runcat);
    runMany(D.tasks.filter(t => t.cat === c.id), c.title);
  });
  $('#runAll').onclick = () => runMany(D.tasks, 'Barcha topshiriqlar');
  $('#runTodo').onclick = () => runMany(D.tasks.filter(t => !isDone(t)), 'Bajarilmagan topshiriqlar');
}

/* ---------------- kategoriya sahifasi ---------------- */
function renderCat(){
  const c = D.cats.find(x => x.id === S.route.id);
  if (!c){ location.hash = '#/'; return; }
  const f = S.catFilter || 'all';
  const all = D.tasks.filter(t => t.cat === c.id);
  const key = JSON.stringify([c.id, f, all.map(t => [t.status, t.seconds, t.reason]), D.current, D.queue.length]);
  if (key === S.keys.page) return; S.keys.page = key;
  const acc = ACC[c.id] || '#8253eb';
  const k = all.filter(isDone).length, ce = all.filter(t => t.status === 'error').length, td = all.length - k - ce;
  const pct = all.length ? Math.round(k / all.length * 100) : 0;
  const secs = all.reduce((a, t) => a + (t.seconds || 0), 0);
  const runBusy = D.current !== null || D.queue.length > 0;
  const kind = t => isDone(t) ? 'done' : t.status === 'error' ? 'error' : 'todo';
  const match = t => f === 'all' || kind(t) === f;
  const ci = D.cats.findIndex(x => x.id === c.id), pc = D.cats[ci - 1], nc = D.cats[ci + 1];
  const tcard = t => `<article class="tcard ${t.status}">
      <a class="tc-m" href="#/task/${t.n}"><span class="tc-n">${t.label}</span><b>${esc(t.title)}</b>${t.status === 'error' && t.reason ? `<small title="${esc(t.reason)}">${esc(t.reason)}</small>` : ''}</a>
      <div class="tc-f"><span class="badge ${t.status}">${LABEL[t.status]}${t.seconds ? ' · ' + fmtTime(t.seconds) : ''}</span>
        <button class="btn btn-sm" data-run="${t.n}" title="Shu topshiriqni ishga tushirish" aria-label="${t.label} ni ishga tushirish" ${t.status === 'running' || t.status === 'queued' ? 'disabled' : ''}>${ic('play')}</button>
        <a class="btn btn-sm btn-primary" href="#/task/${t.n}">Ochish</a></div></article>`;
  const partBlock = (p, i) => {
    const pa = all.filter(t => t.part === p.id), items = pa.filter(match), pk = pa.filter(isDone).length;
    if (f !== 'all' && !items.length) return '';
    return `<section class="blk" style="--acc:${acc}"><div class="blk-h"><span class="num">${i + 1}</span>
        <div class="grow"><h5>${esc(p.title)}</h5><small>${pa[0].label} – ${pa[pa.length - 1].label} · <code>Scripts/${esc(p.file)}</code></small></div>
        <div class="right"><span class="pct" style="font:600 .82rem var(--hf);color:${acc}">${pk} / ${pa.length} bajarildi</span>
          <button class="btn btn-sm btn-primary" data-runpart="${p.id}">${ic('play')} Bo'limni ishga tushirish</button></div></div>
      <div class="progress" style="height:.25rem"><i style="width:${pk / pa.length * 100}%;background:${acc}"></i></div>
      <div class="blk-b"><div class="tcards" style="--acc:${acc}">${items.map(tcard).join('')}</div></div></section>`; };
  const blocks = D.parts.filter(p => p.cat === c.id).map(partBlock).join('');
  const chip = (id, name, n) => `<button class="${f === id ? 'on' : ''}" data-f="${id}">${name}<b>${n}</b></button>`;
  $('#page').innerHTML = pageTitle(esc(c.title), 'bo\'limlar va barcha topshiriqlar',
      `<span class="breadcrumb"><a href="#/">DL Lab</a> / <b>${esc(c.title)}</b></span>
       <a class="btn btn-sm" ${pc ? `href="#/cat/${pc.id}"` : 'style="opacity:.4;pointer-events:none"'}>← Oldingi</a>
       <a class="btn btn-sm" ${nc ? `href="#/cat/${nc.id}"` : 'style="opacity:.4;pointer-events:none"'}>Keyingi →</a>`) + `
    <section class="chero" style="--acc:${acc}"><span class="cti">${ic(catIc(c.id))}</span>
      <div class="tx"><h3>${esc(c.title)}</h3><p>${esc(c.sub)}</p>
        <div class="nums"><span><b>${pct}%</b> bajarildi</span><span><b>${k}</b> / ${all.length} topshiriq</span>${ce ? `<span><b>${ce}</b> ta xato</span>` : ''}<span><b>${td}</b> ta qolgan</span>${secs ? `<span>sarflangan vaqt <b>${fmtTime(secs)}</b></span>` : ''}</div></div>
      <div class="acts"><button class="btn btn-light btn-lg" id="catRun" ${runBusy ? 'disabled' : ''}>${ic('play')} Hammasini ishga tushirish (${all.length})</button>
        <button class="btn btn-outline-light btn-lg" id="catTodo" ${runBusy || !(td + ce) ? 'disabled' : ''}>Faqat bajarilmaganlarini (${td + ce})</button></div></section>
    <div class="fchips" role="tablist" aria-label="Topshiriqlarni saralash">${chip('all', 'Hammasi', all.length)}${chip('done', 'Bajarilgan', k)}${chip('error', 'Xato', ce)}${chip('todo', 'Bajarilmagan', td)}</div>
    ${blocks || '<div class="widget-bg empty">Bu saralash bo\'yicha topshiriq yo\'q.</div>'}`;
  document.querySelectorAll('[data-f]').forEach(b => b.onclick = () => { S.catFilter = b.dataset.f; S.keys.page = ''; renderCat(); });
  document.querySelectorAll('[data-run]').forEach(b => b.onclick = () => api('/api/run?n=' + b.dataset.run, 'POST').then(tick));
  document.querySelectorAll('[data-runpart]').forEach(b => b.onclick = () => runPart(+b.dataset.runpart));
  $('#catRun').onclick = () => runMany(all, c.title);
  $('#catTodo').onclick = () => runMany(all.filter(t => !isDone(t)), c.title + ': bajarilmaganlar');
}

/* ---------------- videolar sahifasi ---------------- */
function renderVideos(){
  const key = JSON.stringify([D.videos, D.video, S.msg, D.current !== null, D.capture]);
  if (key === S.keys.page) return; S.keys.page = key;
  const cards = D.videos.map(v => {
    const on = D.video === v.name;
    return `<div class="widget-bg vcard ${on ? 'active' : ''}">
      <div class="media">${v.play ? `<video controls preload="metadata" src="${vurl(v)}"></video>`
        : `<div class="ph">${v.preview === 'building' ? 'Brauzer uchun ko\'rinish nusxasi tayyorlanmoqda…' : 'Bu formatni brauzer ijro eta olmaydi'}</div>`}</div>
      <div class="body"><h5>${esc(v.name)}</h5>
        <div class="meta" style="padding:.5rem 0 0"><span><b>${v.width}×${v.height}</b></span><span><b>${v.fps}</b> FPS</span><span><b>${fmtDur(v.duration)}</b></span>
          <span>${esc(v.codec || '?')}</span><span>${fmtSize(v.size)}</span>${v.preview !== 'direct' ? '<span>ko\'rinish nusxasi orqali</span>' : ''}</div>
        <div class="acts">${on ? `<button class="btn btn-sm btn-success" data-pick="">${ic('check')} Sinov videosi (bekor qilish)</button>`
                               : `<button class="btn btn-sm btn-primary" data-pick="${esc(v.name)}">Shu videoda sinash</button>`}
          ${v.builtin ? '<span class="badge">standart</span>' : `<button class="btn btn-sm btn-danger-o" data-del="${esc(v.name)}">${ic('trash')} O'chirish</button>`}</div>
      </div></div>`; }).join('');
  $('#page').innerHTML = pageTitle('Videolar', 'kirish videolari, yuklash va sinov videosini tanlash',
      `<span class="breadcrumb">DL Lab / <b>Videolar</b></span>`) +
    (S.msg ? `<div class="alert ${S.msg.err ? 'err' : ''}">${esc(S.msg.text)}</div>` : '') + `
    <div class="alert">${D.video ? `Hozir barcha bir videoli topshiriqlar <b>${esc(D.video)}</b> videosida ishga tushadi. Standartga qaytish uchun yashil tugmani bosing.`
        : 'Hozir har bir topshiriq qo\'llanmada ko\'rsatilgan o\'z standart videosida ishlaydi. Boshqa videoda tekshirish uchun videoni yuklang va "Shu videoda sinash" ni bosing.'}</div>
    <div class="row"><div class="blk" style="margin:0"><div class="blk-h"><span class="num">${ic('upload')}</span><div class="grow"><h5>Yangi video yuklash</h5><small>o'z videongizni qo'shib, topshiriqlarni unda sinang</small></div></div><div class="blk-b">
      <div class="drop" id="drop" tabindex="0" role="button">${ic('upload')}<h5>Videoni shu yerga tashlang yoki bosing</h5>
        <p>.mp4, .avi, .mov, .mkv, .webm · 2 GB gacha · fayl <code>Video/</code> papkasiga saqlanadi</p></div>
      <input type="file" id="file" accept=".mp4,.avi,.mov,.mkv,.webm,video/*" hidden>
      <div class="up-row" id="up" hidden><span id="upTxt"></span><div class="progress"><i id="upBar" style="width:0"></i></div></div>
    </div></div></div>
    <div class="row"><div class="blk info" style="margin:0"><div class="blk-h"><span class="num">${ic('eye')}</span><div class="grow"><h5>Jonli oqimdan yozib olish</h5><small>kamera yoki ochiq oqimdan qisqa parcha</small></div></div><div class="blk-b">
      <div class="ctrl">
        <div class="fld"><label for="curl">Oqim manzili (RTSP, HLS .m3u8, MJPEG yoki YouTube Live)</label>
          <input id="curl" type="url" placeholder="rtsp://192.168.1.10:554/stream1  yoki  https://…/index.m3u8" value="${esc(S.curl || '')}"></div>
        <div class="fld-s"><label for="csec">Davomiyligi</label>
          <select id="csec">${[5, 8, 15, 30, 60].map(x => `<option value="${x}" ${x === 8 ? 'selected' : ''}>${x} soniya</option>`).join('')}</select></div>
        <button class="btn btn-primary" id="cap" ${D.capture.status === 'running' ? 'disabled' : ''}>${ic('down')} ${D.capture.status === 'running' ? 'Yozilmoqda…' : 'Yozib olish'}</button>
      </div>
      <p class="hint ${D.capture.status === 'error' ? 'warn' : ''}">${esc(D.capture.msg || 'Kuzatuv kamerasi yoki ochiq oqimdan qisqa parcha Video/ papkasiga yoziladi va sinov videosi bo\'ladi. YouTube Live uchun yt-dlp o\'rnatilgan bo\'lishi kerak.')}</p>
    </div></div></div>
    <div class="sec-label"><span>${ic('film')}</span>Videolar ro'yxati <small>${D.videos.length} ta · Video/ papkasida</small></div>
    <div class="row c3">${cards || '<div class="widget-bg empty" style="grid-column:1/-1">Video yo\'q. Bosh sahifadan test videolarini yuklang yoki o\'z videongizni qo\'shing.</div>'}</div>`;
  $('#curl').oninput = e => { S.curl = e.target.value; };
  $('#cap').onclick = async () => {
    const r = await api('/api/capture?url=' + encodeURIComponent($('#curl').value.trim()) + '&seconds=' + $('#csec').value, 'POST');
    if (r.error) S.msg = {err:true, text:r.error}; else S.msg = null;
    tick();
  };
  const drop = $('#drop'), file = $('#file');
  drop.onclick = () => file.click();
  drop.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); };
  file.onchange = () => { if (file.files[0]) upload(file.files[0]); };
  document.querySelectorAll('[data-pick]').forEach(b => b.onclick = () => setVideo(b.dataset.pick));
  document.querySelectorAll('[data-del]').forEach(b => b.onclick = async () => {
    if (!confirm(`"${b.dataset.del}" videosi Video/ papkasidan o'chirilsinmi?`)) return;
    const r = await api('/api/video/delete?name=' + encodeURIComponent(b.dataset.del), 'POST');
    S.msg = r.error ? {err:true, text:r.error} : {text:`"${b.dataset.del}" o'chirildi.`}; tick();
  });
}
function upload(f){
  $('#up').hidden = false; $('#upTxt').textContent = `Yuklanmoqda: ${f.name}`;
  const x = new XMLHttpRequest();
  x.open('POST', '/api/upload');
  x.setRequestHeader('X-Filename', encodeURIComponent(f.name));
  x.upload.onprogress = e => { if (e.lengthComputable){ const p = Math.round(e.loaded/e.total*100); $('#upBar').style.width = p + '%'; $('#upTxt').textContent = `Yuklanmoqda: ${f.name} — ${p}%`; } };
  x.onload = async () => {
    let r = {}; try{ r = JSON.parse(x.responseText); }catch(e){}
    if (x.status === 200 && r.name){
      await api('/api/settings?video=' + encodeURIComponent(r.name), 'POST');
      S.msg = {text:`"${r.name}" yuklandi (${r.width}×${r.height}, ${r.fps} FPS) va sinov videosi qilib tanlandi. Endi istalgan topshiriqni ochib ishga tushiring.`};
    } else S.msg = {err:true, text:r.error || 'Yuklab bo\'lmadi.'};
    tick();
  };
  x.onerror = () => { S.msg = {err:true, text:'Server bilan aloqa uzildi.'}; tick(); };
  x.send(f);
}
async function setVideo(name){ await api('/api/settings?video=' + encodeURIComponent(name), 'POST'); S.msg = null; S.inputKey = ''; await tick(); }

/* ---------------- topshiriq sahifasi ---------------- */
function parseCSV(text){
  const rows = []; let row = [], cur = '', inQ = false;
  for (let i = 0; i < text.length; i++){
    const c = text[i];
    if (inQ){ if (c === '"'){ if (text[i+1] === '"'){ cur += '"'; i++; } else inQ = false; } else cur += c; }
    else if (c === '"') inQ = true;
    else if (c === ','){ row.push(cur); cur = ''; }
    else if (c === '\n'){ row.push(cur); rows.push(row); row = []; cur = ''; }
    else if (c !== '\r') cur += c;
  }
  if (cur !== '' || row.length){ row.push(cur); rows.push(row); }
  return rows;
}
const KIND = {video:'Video', image:'Rasm', audio:'Audio', csv:'Jadval', json:'JSON', text:'Matn', other:'Fayl'};
function fhead(f){
  return `<div class="cap"><span class="tag out">${KIND[f.kind]}</span><h5 title="${esc(f.path)}">${esc(f.path)}</h5>
          <span class="right">${fmtSize(f.size)} · <a href="${furl(f)}" target="_blank" rel="noopener">ochish</a></span></div>`;
}
function fcard(f){
  const u = furl(f);
  if (f.kind === 'video') return `<div class="widget-bg fcard">${fhead(f)}<div class="media"><video controls preload="metadata" src="${u}"></video></div>
     <div class="note">Qora ekran chiqsa: fayl brauzer qo'llamaydigan kodekda (masalan mp4v yoki H.265).</div></div>`;
  if (f.kind === 'image') return `<div class="widget-bg fcard">${fhead(f)}<a href="${u}" target="_blank" rel="noopener"><img src="${u}" alt="${esc(f.name)}" style="display:block;width:100%"></a></div>`;
  if (f.kind === 'audio') return `<div class="widget-bg fcard">${fhead(f)}<audio controls src="${u}"></audio></div>`;
  if (f.kind === 'csv' || f.kind === 'json' || f.kind === 'text')
    return `<div class="widget-bg fcard wide">${fhead(f)}<div data-load="${f.kind}" data-url="${u}"><div class="note">Yuklanmoqda…</div></div></div>`;
  return `<div class="widget-bg fcard">${fhead(f)}<div class="note">Bu turdagi faylni "ochish" orqali yuklab oling.</div></div>`;
}
function dirCard(d){
  const imgs = d.files.filter(f => f.kind === 'image'), rest = d.files.filter(f => f.kind !== 'image');
  let h = `<div class="widget-bg fcard wide"><div class="cap"><span class="tag out">Papka</span><h5>${esc(d.dir)}</h5>
           <span class="right">${d.total} ta fayl${d.total > d.files.length ? ', birinchi ' + d.files.length + ' tasi' : ''}</span></div>`;
  if (imgs.length) h += '<div class="thumbs">' + imgs.map(f =>
      `<a href="${furl(f)}" target="_blank" rel="noopener" title="${esc(f.path)}"><img loading="lazy" src="${furl(f)}" alt="${esc(f.name)}"><span>${esc(f.path.slice(d.dir.length))}</span></a>`).join('') + '</div>';
  if (!d.files.length) h += '<div class="note">Papka bo\'sh.</div>';
  return h + '</div>' + rest.map(fcard).join('');
}
async function fillLoaders(){
  for (const el of document.querySelectorAll('[data-load]')){
    const kind = el.dataset.load; el.removeAttribute('data-load');
    try{
      const text = await fetch(el.dataset.url).then(r => r.text());
      if (kind === 'csv'){
        const rows = parseCSV(text), max = 200;
        el.innerHTML = '<div class="tbl"><table><thead><tr>' + (rows[0]||[]).map(c => `<th>${esc(c)}</th>`).join('') +
          '</tr></thead><tbody>' + rows.slice(1, max+1).map(r => '<tr>' + r.map(c => `<td>${esc(c)}</td>`).join('') + '</tr>').join('') +
          '</tbody></table></div>' + (rows.length-1 > max ? `<div class="note">Jami ${rows.length-1} qator, birinchi ${max} tasi ko'rsatildi.</div>` : '');
      } else {
        let t = text;
        if (kind === 'json'){ try{ t = JSON.stringify(JSON.parse(text), null, 2); }catch(e){} }
        el.innerHTML = '<pre>' + esc(t.length > 12000 ? t.slice(0, 12000) + '\n… (qisqartirildi)' : t) + '</pre>';
      }
    }catch(e){ el.innerHTML = '<div class="note">O\'qib bo\'lmadi.</div>'; }
  }
}

function taskShell(d){
  const exp = d.expected.length ? d.expected.map(e => `<code class="pill">${esc(e)}</code>`).join('') : 'Fayl yaratilmaydi, natija jurnalda chiqadi.';
  const same = D.tasks.filter(t => t.cat === d.cat), i = same.findIndex(t => t.n === d.n);
  const prev = same[i - 1], next = same[i + 1];
  const catTitle = (D.cats.find(c => c.id === d.cat) || {}).title || '';
  const acc = ACC[d.cat] || '#8253eb';
  const steps = [['b-shart', 'Topshiriq'], ['b-usul', 'Yechim va fayllar'], ['b-run', 'Ishga tushirish'], ['b-natija', 'Kirish va natija'], ['b-log', 'Jurnal'], ['b-files', 'Natija fayllari']];
  $('#page').innerHTML = pageTitle(`Topshiriq ${d.label}`, esc(catTitle + ' · ' + d.part_title),
      `<span class="breadcrumb"><a href="#/">DL Lab</a> / <a href="#/cat/${d.cat}">${esc(catTitle)}</a> / ${esc(d.part_title.split(':')[0])} / <b>${d.label}</b></span>
       <a class="btn btn-sm" ${prev ? `href="#/task/${prev.n}"` : 'style="opacity:.4;pointer-events:none"'}>← Oldingi</a>
       <a class="btn btn-sm" ${next ? `href="#/task/${next.n}"` : 'style="opacity:.4;pointer-events:none"'}>Keyingi →</a>`) + `
    <header class="thead" style="border-left-color:${acc}"><span class="t-num${d.label.length > 4 ? ' xs' : d.label.length > 3 ? ' sm' : ''}">${d.label}</span>
      <div class="tx"><h4>${esc(d.title)}</h4>
        <div class="chips"><span class="chip"><b>Kategoriya</b> <a href="#/cat/${d.cat}">${esc(catTitle)}</a></span><span class="chip"><b>Bo'lim</b> ${esc(d.part_title)}</span>
          <span class="chip"><b>Kod</b> <code>Scripts/${esc(d.script)}</code> → <code>${esc(d.func)}()</code></span><span class="chip"><b>Natijalar</b> <code>${esc(d.out_dir)}/</code></span></div></div>
      <div class="act"><span class="badge" id="st"></span><button class="btn btn-primary" id="run2">${ic('play')} Ishga tushirish</button></div></header>
    <nav class="stepnav" aria-label="Sahifa bo'limlari">${steps.map((s, k) => `<a data-go="${s[0]}"><i>${k + 1}</i>${s[1]}</a>`).join('')}</nav>

    <section class="blk" id="b-shart"><div class="blk-h"><span class="num">1</span><div class="grow"><h5>Topshiriq</h5><small>nima qilish kerak</small></div></div>
      <div class="blk-b">${d.given ? `<div class="row c2">
        <div class="sub"><h6 class="box-title">Kirish ma'lumoti</h6><div class="sub-b"><p class="goal">${esc(d.given)}</p></div></div>
        <div class="sub"><h6 class="box-title">${esc(d.goal_label)}</h6><div class="sub-b"><p class="goal">${rich(d.goal)}</p></div></div></div>`
      : `<h6 class="box-title">${esc(d.goal_label)}</h6><p class="goal">${rich(d.goal)}</p>`}</div></section>

    <section class="blk info" id="b-usul"><div class="blk-h"><span class="num">2</span><div class="grow"><h5>Yechim va fayllar</h5><small>qanday bajariladi, nima kiradi va nima chiqadi</small></div></div>
      <div class="blk-b"><div class="row c2">
        <div class="sub"><h6 class="box-title">${esc(d.steps_label)}</h6><div class="sub-b"><ol class="steps">${d.steps.map(x => `<li>${esc(x)}</li>`).join('')}</ol></div></div>
        <div class="sub"><h6 class="box-title">Kirish va chiqish</h6><div class="sub-b">
          <p class="hint" style="margin:0 0 .25rem">Standart kirish</p><p style="margin:0 0 .9rem" id="dfl"></p>
          <p class="hint" style="margin:0 0 .25rem">Yaratiladigan natija fayllari</p><p style="margin:0">${exp}</p></div></div>
      </div>${(d.formulas || []).length ? `<div class="fx"><h6 class="box-title" style="margin:0">Formulalar va ularning koddagi ko'rinishi</h6>` + d.formulas.map(f => `<div class="fx-r">
          <div class="fx-f"><div class="tex">\\(${esc(f.formula)}\\)</div>${f.explanation ? `<small>${esc(f.explanation)}</small>` : ''}</div>
          <pre class="fx-c">${esc(f.python_code || '—')}</pre></div>`).join('') + '</div>' : ''}
      ${d.expected_out ? `<div class="sub" style="margin-top:1rem"><h6 class="box-title">Kutilgan natija (namuna)</h6><pre class="exp">${esc(d.expected_out)}</pre></div>` : ''}</div></section>

    <section class="blk" id="b-run" style="--acc:#e08a0b"><div class="blk-h"><span class="num">3</span><div class="grow"><h5>Ishga tushirish</h5><small>kirishni tanlang va topshiriqni bajaring</small></div></div>
      <div class="blk-b"><div class="ctrl">
        <div class="fld"><label for="vsel">Qaysi videoda tekshiriladi</label><select id="vsel"></select></div>
        <a class="btn" href="#/videos">${ic('upload')} Boshqa video yuklash</a>
        <button class="btn btn-primary btn-lg" id="run">${ic('play')} Ishga tushirish</button>
      </div>
      <p class="hint" id="vhint"></p></div></section>

    <section class="blk ok" id="b-natija"><div class="blk-h"><span class="num">4</span><div class="grow"><h5>Kirish va natija</h5><small>chapda — nima berildi, o'ngda — nima olindi</small></div></div>
      <div class="blk-b"><div class="io">
        <div class="widget-bg" id="inBox"></div>
        <div class="widget-bg" id="outBox"></div></div>
        <div id="why"></div><div id="xulosa"></div></div></section>

    <section class="blk gray" id="b-log"><div class="blk-h"><span class="num">5</span><div class="grow"><h5>Bajarilish jurnali</h5><small>kod ekranga chiqargan hamma narsa</small></div>
      <div class="right"><button class="btn btn-sm" id="copyLog">Jurnalni nusxalash</button></div></div>
      <div class="blk-b"><div class="term"><div class="term-hd">&gt; ${esc(d.command)}</div><pre class="log" id="log" tabindex="0" aria-live="polite"></pre></div></div></section>

    <section class="blk" id="b-files" style="--acc:#12a182"><div class="blk-h"><span class="num">6</span><div class="grow"><h5>Natija fayllari</h5><small id="miss"></small></div></div>
      <div class="blk-b"><div class="grid" id="files"></div><div class="empty" id="nofiles" hidden>Qo'shimcha fayl yo'q.</div></div></section>`;
  if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([$('#page')]).catch(() => {});
  const run = () => api('/api/run?n=' + d.n, 'POST').then(tick);
  $('#run').onclick = run; $('#run2').onclick = run;
  document.querySelectorAll('[data-go]').forEach(a => a.onclick = () => { const el = document.getElementById(a.dataset.go); if (el) el.scrollIntoView({behavior:'smooth', block:'start'}); });
  $('#vsel').onchange = e => setVideo(e.target.value);
  $('#copyLog').onclick = async () => {
    const text = `Topshiriq ${d.label}: ${d.title}\n> ${d.command}\n\n` + $('#log').textContent;
    try{ await navigator.clipboard.writeText(text); }
    catch(e){ const r = document.createRange(); r.selectNodeContents($('#log')); const s = getSelection(); s.removeAllRanges(); s.addRange(r); document.execCommand('copy'); }
    $('#copyLog').textContent = 'Nusxalandi ✓'; setTimeout(() => { const b = $('#copyLog'); if (b) b.textContent = 'Jurnalni nusxalash'; }, 1800);
  };
}

function renderInput(d){
  const inp = d.input, v = inp.video;
  const key = JSON.stringify([inp, D.videos.map(x => [x.name, x.play])]);
  if (key === S.inputKey) return; S.inputKey = key;
  const syn = '<br><span class="hint warn">Sintetik nusxa: real fayl yuklanmagan (internet bo\'lmagan). Bosh sahifadagi "Optika: media fayllarni tayyorlash" tugmasi real fayllarni yuklab olishga urinadi.</span>';
  $('#dfl').innerHTML = inp.kind === 'none' ? esc(inp.note)
    : (inp.default ? `<code class="pill">${esc((inp.folder || 'Video') + '/')}</code>` + inp.default.split(', ').map(x => `<code class="pill">${esc(x)}</code>`).join('') : 'Video topilmadi') +
      (inp.animal ? '<br><span class="hint warn">Bu topshiriq hayvonli video talab qiladi. Nomida "animal" yoki "hayvon" bo\'lgan video yuklang yoki uni sinov videosi qilib tanlang.</span>' : '') +
      (inp.synthetic || (inp.images || []).some(x => x.synthetic) ? syn : '');
  const sel = $('#vsel');
  sel.disabled = !inp.single;
  sel.innerHTML = inp.single
    ? `<option value="">Standart — ${esc(inp.default || 'video yo\'q')}</option>` + D.videos.map(x => `<option value="${esc(x.name)}" ${D.video === x.name ? 'selected' : ''}>${esc(x.name)} (${x.width}×${x.height}, ${fmtDur(x.duration)})</option>`).join('')
    : `<option>${inp.kind === 'images' ? 'Bu topshiriq video emas, rasmlar bilan ishlaydi' : 'Bu topshiriq bitta videoga bog\'lanmagan'}</option>`;
  $('#vhint').textContent = inp.single ? (inp.overridden ? `Tanlangan video barcha bir videoli topshiriqlarga qo'llanadi. Tanlov o'zgargach natijani yangilash uchun topshiriqni qayta ishga tushiring.` : (inp.note || ''))
    : (inp.kind === 'images' ? `Rasmlar ${inp.folder || 'Uploads'}/ papkasidan olinadi; o'z rasmlaringizni shu nomlar bilan almashtirib sinashingiz mumkin.` + (inp.note ? ' ' + inp.note : '') : inp.note);
  if (inp.kind === 'images'){
    $('#inBox').innerHTML = `<div class="cap"><span class="tag">Kirish rasmlari</span><h5>${esc(inp.default)}</h5></div>
      <div class="imgs n${inp.images.length}">` + inp.images.map(x => x.exists
        ? `<a href="${x.url}" target="_blank" rel="noopener"><img src="${x.url}" alt="${esc(x.name)}"><span>${esc(x.name)}${x.synthetic ? ' · sintetik' : ''}</span></a>`
        : `<div class="ph">${esc(x.name)}<br>hali yo'q — topshiriq ishga tushganda tayyorlanadi</div>`).join('') + '</div>';
    return;
  }
  $('#inBox').innerHTML = `<div class="cap"><span class="tag">${inp.kind === 'none' ? 'Kirish' : 'Kirish videosi'}</span><h5>${esc(v ? v.name : (inp.single ? inp.default || 'video yo\'q' : (d.cat !== 'video' ? 'hisoblab yaratiladi' : 'video kerak emas')))}</h5>${inp.synthetic ? '<span class="right">sintetik</span>' : ''}</div>
    <div class="media${!inp.single ? ' lite' : ''}">${v && v.play ? `<video controls preload="metadata" src="${vurl(v)}"></video>`
       : `<div class="ph">${!inp.single ? esc(inp.note) : v ? (v.preview === 'building' ? 'Brauzer uchun ko\'rinish nusxasi tayyorlanmoqda…' : 'Bu formatni brauzer ijro eta olmaydi')
            : esc(inp.note || 'Video topilmadi. Bosh sahifadan test videolarini yuklang.')}</div>`}</div>` +
    (v ? `<div class="meta"><span>O'lcham <b>${v.width}×${v.height}</b></span><span>FPS <b>${v.fps}</b></span><span>Davomiylik <b>${fmtDur(v.duration)}</b></span>
          <span>Kodek <b>${esc(v.codec || '?')}</b></span><span>Hajm <b>${fmtSize(v.size)}</b></span></div>` : '');
}

async function loadTask(full){
  const n = S.route.n;
  const d = await api(`/api/task?n=${n}&from=${full ? 0 : S.logLen}`);
  if (S.route.page !== 'task' || n !== S.route.n) return;
  if (d.error){ location.hash = '#/'; return; }
  if (full || !$('#log')){ taskShell(d); S.filesKey = ''; S.inputKey = ''; S.xulosaKey = null; }
  renderInput(d);
  const log = $('#log');
  const stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
  if (d.reset) log.textContent = d.log; else if (d.log) log.textContent += d.log;
  if (stick) log.scrollTop = log.scrollHeight;
  S.logLen = d.log_len;
  let st = d.info.status || 'idle';
  if (st === 'idle' && d.files.length && !d.missing.length) st = 'has';
  $('#st').className = 'badge ' + st;
  $('#st').textContent = LABEL[st] + (d.info.seconds ? ` · ${d.info.seconds} s` : '');
  const busy = st === 'running' || st === 'queued';
  $('#why').innerHTML = st === 'error' ? `<div class="callout err">${ic('x')}<div><b>Xato sababi</b><p>${esc(d.reason)}</p></div></div>` : '';
  const xl = busy ? [] : ($('#log').textContent.match(/^\s*Xulosa:\s*(.+)$/gm) || []).map(x => x.replace(/^\s*Xulosa:\s*/, ''));
  const xk = xl.join('|');
  if (xk !== S.xulosaKey){ S.xulosaKey = xk;
    $('#xulosa').innerHTML = xl.length ? `<div class="callout">${ic('check')}<div><b>Xulosa</b>${xl.map(x => `<p>${esc(x)}</p>`).join('')}</div></div>` : ''; }
  const runHtml = busy ? LABEL[st] + '…' : (st === 'ok' || st === 'error' || d.files.length ? ic('redo') + ' Qayta ishga tushirish' : ic('play') + ' Ishga tushirish');
  for (const id of ['#run', '#run2']){ $(id).disabled = busy; if ($(id).innerHTML !== runHtml) $(id).innerHTML = runHtml; }

  const flat = d.files.filter(f => !f.dir);
  const main = flat.find(f => f.kind === 'video') || flat.find(f => f.kind === 'image')
    || d.files.filter(f => f.dir).flatMap(f => f.files).find(x => x.kind === 'image');   // papkadagi birinchi rasm
  const mainTxt = main ? null : flat.find(f => f.kind === 'text' || f.kind === 'csv' || f.kind === 'json');
  const key = JSON.stringify([d.files.map(f => f.dir ? [f.dir, f.total, f.files.map(x => x.mtime)] : [f.path, f.mtime, f.size]), busy, d.info.video]);
  if (key !== S.filesKey){                     // faqat o'zgarganda qayta chiziladi (video ijrosi uzilmasligi uchun)
    S.filesKey = key;
    const used = d.info.video ? ` · ${esc(d.info.video)} videosidan` : '';
    if (mainTxt && !busy){
      $('#outBox').innerHTML = `<div class="cap"><span class="tag out">Natija</span><h5>${esc(mainTxt.path)}</h5><span class="right">${fmtSize(mainTxt.size)}${used}</span></div>
        <div class="outtxt" data-load="${mainTxt.kind}" data-url="${furl(mainTxt)}"><div class="note">Yuklanmoqda…</div></div>`;
    } else {
    $('#outBox').innerHTML = `<div class="cap"><span class="tag out">Natija</span><h5>${esc(main ? main.path : 'hali yo\'q')}</h5>${main ? `<span class="right">${fmtSize(main.size)}${used}</span>` : ''}</div>
      <div class="media${main && !busy ? '' : ' lite'}">${busy ? '<div class="ph">Topshiriq bajarilmoqda…<br>Jurnalni pastda kuzating.</div>'
        : main ? (main.kind === 'video' ? `<video controls preload="metadata" src="${furl(main)}"></video>` : `<a href="${furl(main)}" target="_blank" rel="noopener" style="display:contents"><img src="${furl(main)}" alt="${esc(main.name)}"></a>`)
        : `<div class="ph">${d.expected.length ? (flat.length ? 'Bu topshiriq natijasi video emas — pastdagi fayllarga qarang.' : 'Natija hali yaratilmagan.<br>"Ishga tushirish" tugmasini bosing.') : 'Bu topshiriq fayl yaratmaydi — natija jurnalda.'}</div>`}</div>` +
      (main ? `<div class="meta"><span>Fayl <b>${esc(main.path)}</b></span><a href="${furl(main)}" target="_blank" rel="noopener">Alohida oynada ochish</a></div>` : '');
    }
    const rest = d.files.filter(f => f !== main && f !== mainTxt);
    $('#files').innerHTML = busy ? '' : rest.map(f => f.dir ? dirCard(f) : fcard(f)).join('');
    if (!busy) fillLoaders();
    $('#nofiles').hidden = busy || rest.length > 0;
    $('#nofiles').textContent = d.files.length ? "Boshqa fayl yo'q — natija yuqoridagi «Kirish va natija» blokida." : "Hali natija yo'q. Topshiriqni ishga tushiring.";
  }
  $('#miss').textContent = d.missing.length ? 'hali yaratilmagan: ' + d.missing.join(', ') : (d.files.length ? `${d.files.length} ta natija` : '');
}

/* ---------------- asosiy sikl ---------------- */
async function render(full){
  if (!D) return;
  renderChrome(); renderSidebar();
  if (S.route.page === 'home') renderHome();
  else if (S.route.page === 'videos') renderVideos();
  else if (S.route.page === 'cat') renderCat();
  else await loadTask(full);
}
async function tick(){
  try{
    const d = await api('/api/tasks');
    const dlDone = D && D.download === 'running' && d.download !== 'running';
    const doDone = D && (D.download_optika === 'running' && d.download_optika !== 'running' || D.download_m === 'running' && d.download_m !== 'running');
    D = d;
    S.ticks = (S.ticks || 0) + 1;
    const jb = Object.values(d.dl || {}).some(x => x.status === 'running' || x.status === 'queued'), jobEnd = S.jobsBusy && !jb;
    S.jobsBusy = jb;
    if (dlDone || doDone || jobEnd || !S.env || S.ticks % 8 === 0) S.env = await api('/api/env');
    await render(false);
  }catch(e){}
}
$('#stop').onclick = () => api('/api/stop', 'POST').then(tick);
$('#mf').addEventListener('change', () => api('/api/settings?max_frames=' + (parseInt($('#mf').value) || 0), 'POST'));

(async () => {
  S.route = parseRoute();
  S.env = await api('/api/env');
  D = await api('/api/tasks');
  await render(true);
  setInterval(tick, 1000);
})();
</script>
</body>
</html>
"""


def main():
    for stream in (sys.stdout, sys.stderr):           # eski Windows konsol kodirovkasida ham yiqilmaslik
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
    ap = argparse.ArgumentParser(description="Deep Learning Lab veb paneli")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="brauzerni avtomatik ochmaslik")
    a = ap.parse_args()
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError as e:
        sys.exit(f"{a.port}-port band ({e}). Boshqa port: python Scripts/web_app.py --port 8080")
    url = f"http://127.0.0.1:{a.port}"
    print(f"Deep Learning Lab paneli ishga tushdi: {url}")
    print("To'xtatish uchun: Ctrl+C")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nTo'xtatildi.")
        RUNNER.stop()


if __name__ == "__main__":
    main()
