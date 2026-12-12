# Deep Learning Lab — besh kategoriya, 240 ta topshiriq

Loyihada bir-biridan mustaqil besh kategoriya bor: har birining o'z skriptlari, o'z media va natija papkalari.
Panelni ishga tushirish: `python Scripts/web_app.py` (brauzerda http://127.0.0.1:8000 ochiladi).

Kutubxonalarni paneldan o'rnatish mumkin: bosh sahifadagi «Muhit holati» blokida yetishmayotgan kutubxona
kartasidagi «O'rnatish» tugmasi `python -m pip install …` ni panel ishlayotgan muhitda bajaradi (FFmpeg — Windows'da
`winget` orqali). O'rnatiladigan paketlar ro'yxati kod ichida qat'iy belgilangan.

Panel tuzilishi: **Bosh sahifa** (umumiy holat, infografika, kategoriya kartalari) → **Kategoriya sahifasi**
(bo'limlar va har topshiriq alohida kartochkada, saralash bilan) → **Topshiriq sahifasi** (shart, yechim, ishga
tushirish, natija, jurnal, fayllar).

## Deep Learning asoslari (DL.17–DL.36) — ro'yxatda birinchi

"Deep Learning Practice" saytidagi mashqlar: aktivatsiyalar, softmax, backpropagation, optimizatorlar,
sensor shovqini, aliasing, NumPy'da CNN va MNIST; hamda ikkita misol to'plami (M01 Camera, M02 Digital).

| Fayl / papka | Vazifasi |
|---|---|
| `Scripts/dl_lab.py` | mashqlarni ishga tushiradi (`--task 20`, `--all`, `--list`) |
| `DL_Lab/exercises/17.py … 34.py` | mashqlarning asl kodi |
| `DL_Lab/exercises.json` | shartlar, formulalar, algoritmlar (panel shundan o'qiydi) |
| `DL_Lab/examples/m01_camera`, `m02_digital` | misol to'plamlari (DL.35, DL.36) |

Natijalar: `Output_DL/` · Kutubxonalar: `pip install torch scikit-learn scikit-image`
(torch: DL.17–19, 23–27, 29, 30, 36; scikit-learn: DL.22, 23, 28, 30; scikit-image: DL.35, 36).
Formulalar panelda MathJax bilan chiziladi (internet kerak; bo'lmasa LaTeX matni ko'rinadi).
`22.py` dagi massiv o'lchami xatosi tuzatilgan (uch satr, izoh bilan belgilangan).

## 1-kategoriya: Video tahlili (01–60)

| Fayl | Topshiriqlar | Mavzu |
|---|---|---|
| `Scripts/part1_ffmpeg.py` | 01–20 | Video asoslari, FPS, kodeklar, FFmpeg |
| `Scripts/part2_tracking.py` | 21–40 | YOLOv8 + ByteTrack/BoT-SORT, sanash |
| `Scripts/part3_emotion.py` | 41–60 | YOLOv8 + CLIP emotsiya tahlili |
| `Scripts/common.py` | — | Umumiy yordamchilar |

Media: `Video/` · Natijalar: `Output_Video/`

## 2-kategoriya: Optika (1.1–3.20)

| Fayl | Topshiriqlar | Mavzu |
|---|---|---|
| `Scripts/optika1_flow.py` | 1.1–1.20 | Optik oqim, Lucas-Kanade, Horn-Schunck, video stabilizatsiya |
| `Scripts/optika2_tracking.py` | 2.1–2.20 | MOG2 detektor, Kalman, SORT, tezlik (BEV + metrik Kalman) |
| `Scripts/optika3_stereo.py` | 3.1–3.20 | Kalibrlash, epipolyar geometriya, SGBM, 3D nuqtalar buluti |
| `Scripts/optika_common.py` | — | Media yuklash, sintetik zaxira, umumiy yordamchilar |
| `Scripts/optika_meta.py` | — | Topshiriq tavsiflari (veb panel uchun) |

Media: `Uploads/` · Natijalar: `Output_Optika/` · Kutubxonalar: `numpy opencv-python matplotlib scipy`
(YOLO va GPU kerak emas).

```
pip install scipy
python Scripts/optika1_flow.py --download     # Uploads/ ni tayyorlash
python Scripts/optika1_flow.py --all          # 1.1-1.20
python Scripts/optika2_tracking.py --task 17  # 2.17
python Scripts/optika3_stereo.py --all        # 3.1-3.20
```

- `Uploads/` ichida kurs arxividagi tayyor media bor (frame1/2.png, stereo juftlik, shaxmat taxtasi,
  ikkita video) — internet kerak emas. Fayl yo'q bo'lsa, rasmiy OpenCV / Intel manzilidan yuklanadi,
  u ham bo'lmasa sintetik nusxa yaratiladi (jurnalda "SINTETIK" deb yoziladi). Mavjud fayl hech qachon
  ustidan yozilmaydi.
- Video topshiriqlari standart holda birinchi 300 kadrni oladi (`TV_MAX_FRAMES` bilan o'zgaradi).
- Haqiqiy javobi ma'lum bo'lishi kerak bo'lgan topshiriqlar (2.14 va 2.19 ning GT qismi, 2.17 sinovi,
  3.8, 3.9, 3.13, 3.17) hisoblab yaratilgan sahnada bajariladi.
- 3.2 (kalibrlash): kursdagi bitta old tomondan olingan tasvirdan fokusni aniqlab bo'lmaydi, shuning
  uchun xuddi shu taxtaning 5 ta sintetik ko'rinishi qo'shiladi (`calib_02..06.png`).

- Yakuniy mini-loyihalar (1.20, 2.20) jonli kameradan ham o'qiy oladi: `TV_STREAM` muhit o'zgaruvchisiga
  RTSP / HLS / MJPEG / YouTube Live manzilini bering (`TV_STREAM_SECONDS` — necha soniya, standart 10).
  PowerShell: `$env:TV_STREAM="rtsp://..."; python Scripts/optika2_tracking.py --task 20`.
  Manzil berilmasa yoki oqim ochilmasa, fayldagi video ishlatiladi.
- `scipy` o'rnatilmagan bo'lsa ham ishlaydi (NumPy zaxira algoritmlari), lekin kurs talabi uchun
  `pip install scipy` tavsiya etiladi. CSRT/KCF trekerlari faqat `opencv-contrib-python` da bor.

### Kurs daftarlari bilan moslik

`Solutions/Universal_Detector_Speed_Engine.py` va `Uploads/media_helper.py` ga qo'shilgan funksiyalar
(`select_media_source`, `capture_live_stream`, `capture_youtube_live`) tufayli kursning `Main.ipynb`
daftari shu papkada to'liq ishlaydi (asl arxivda bu qismlar yo'q edi):

```python
from Solutions.Universal_Detector_Speed_Engine import run_highway_speed_benchmark, analyze_any_video
print(run_highway_speed_benchmark()["overall_mae_kmh"])      # ~0.2 km/soat
```

## Veb panel (brauzerda ko'rish va ishga tushirish)

```
python Scripts/web_app.py
```

Brauzerda http://127.0.0.1:8000 ochiladi (BonVue admin shabloni uslubida). Chap menyuda ikki
kategoriya alohida bo'limlarda turadi: "Video tahlili" va "Optika".

- **Bosh sahifa**: statistika, uch qism bo'yicha progress, so'nggi natijalar, muhit holati.
- **Videolar**: kirish videolarini ko'rish, o'z videongizni yuklash, jonli oqimdan (RTSP / HLS / MJPEG /
  YouTube Live) qisqa parcha yozib olish va sinov videosini tanlash.
- **Topshiriq sahifasi**: 1) Topshiriq (maqsad, qadamlar, kutilayotgan natija), 2) Bajarilishi
  (kirish videosi va natija videosi yonma-yon, jonli jurnal), 3) Natija fayllari (jadval, grafik, JSON).

Sinov videosi tanlansa, skriptlar `TV_VIDEO` muhit o'zgaruvchisi orqali shu videoda ishlaydi.

## Video tahlili: Google Colab'da ishga tushirish (Runtime -> T4 GPU)

```
!unzip -q Task_Video_Scripts.zip -d Task_Video
%cd Task_Video
!pip install -q ultralytics lapx transformers
!python Scripts/part1_ffmpeg.py --download      # 3 ta real test videosi -> ./Video/
!python Scripts/part1_ffmpeg.py --all           # 01-20
!python Scripts/part2_tracking.py --all         # 21-40
!python Scripts/part3_emotion.py --all          # 41-60
```

Alohida topshiriq: `!python Scripts/part2_tracking.py --task 27 28`
Ro'yxat: `!python Scripts/part3_emotion.py --list`
Tez sinov (faqat 150 kadr): `!TV_MAX_FRAMES=150 python Scripts/part2_tracking.py --all`

Barcha natijalar `./Output_Video/` ga yoziladi. `Config/*.json` fayllari bo'lsa o'qiladi,
bo'lmasa kod ichidagi standart qiymatlar ishlatiladi.

## Eslatmalar
- 35, 44, 52-topshiriqlar hayvonli video talab qiladi: `./Video/` ga nomida `animal` yoki
  `hayvon` so'zi bor video joylang (masalan `animals.mp4`).
- 18 va 36-topshiriqlar NVIDIA GPU talab qiladi (GPU bo'lmasa xabar berib o'tkazib yuboriladi).
- 13-topshiriq (sahna almashinuvi) `./Video/` dagi turli videolardan ulangan `merged.mp4` da ishlaydi.


## 3-kategoriya: 3D rekonstruksiya (M1.1–M1.50)

Kurs arxivi `Video_4` (`M1_Topshiriqlar_Talaba.ipynb`) dagi 50 ta topshiriq: kamera modeli, kalibrlash,
xususiyat nuqtalari, epipolyar geometriya, triangulyatsiya, PnP, bundle adjustment, yo'l gomografiyasi.

| Fayl | Topshiriqlar | Mavzu |
|---|---|---|
| `Scripts/m1_rekon.py` | M1.1–M1.50 | 3D rekonstruksiya asoslari |
| `Scripts/m_common.py` | — | M1 va M2 uchun umumiy yordamchilar |
| `Scripts/m_meta.py` | — | Topshiriq shartlari (veb panel uchun) |

Media: `M_Data/` (shaxmat taxtasi `left*.jpg`, Sceaux qasri `100_71xx.JPG`, `K.txt`) · Natijalar: `Output_M1/`
Kutubxonalar: `numpy opencv-python matplotlib scipy` (YOLO kerak emas).

```
python Scripts/m1_rekon.py --list
python Scripts/m1_rekon.py --task 17
python Scripts/m1_rekon.py --all
```

## 4-kategoriya: Sahna tahlili (M2.1–M2.50)

Kurs arxivi `Video_5` (`M2_Topshiriqlar_Talaba.ipynb`) dagi 50 ta topshiriq: IoU/NMS/AP, segmentatsiya
niqoblari, Kalman va Venger, MOTA/IDF1, tezlik, TTC, transport oqimi, CLIP ehtimolliklari, yuk baholash.

| Fayl | Topshiriqlar | Mavzu |
|---|---|---|
| `Scripts/m2_sahna.py` | M2.1–M2.50 | Tasvirni tushunish va sahna tahlili |

Media: `M_Data/bus.jpg` · Natijalar: `Output_M2/`

```
python Scripts/m2_sahna.py --all
python Scripts/m2_sahna.py --task 19
```

- M2.10, M2.17, M2.50 YOLO11 modelini ishlatadi: `pip install ultralytics` (vazn birinchi ishga tushishda
  o'zi yuklanadi). Qolgan 47 tasi faqat NumPy/OpenCV bilan ishlaydi.
- Har topshiriq natijasi `Output_M*/m*_tNN.txt` ga, rasm/grafigi `m*_tNN.png|jpg` ga yoziladi.
- `M_Data/` da fayl bo'lmasa, kurs daftaridagi manzildan yuklanadi (`--download` yoki paneldagi tugma).
- `scipy` bo'lmasa ham ishlaydi (NumPy zaxira algoritmlari).
