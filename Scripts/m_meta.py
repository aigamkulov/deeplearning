# -*- coding: utf-8 -*-
"""
m_meta.py — "3D rekonstruksiya" (M1) va "Sahna tahlili" (M2) kategoriyalarining tavsifi (veb panel uchun).

Topshiriq shartlari kurs daftarlaridan (M1_Topshiriqlar_Talaba.ipynb, M2_Topshiriqlar_Talaba.ipynb) olingan;
formulalar brauzerda qo'shimcha kutubxonasiz o'qilishi uchun oddiy Unicode matnga o'girilgan.
"""

# Kategoriyalar: id, raqam prefiksi, skript, natija papkasi, raqamlar bazasi (panel ichki raqami = base + k)
CATS = [
    {"id": "m1", "key": "M1", "title": "3D rekonstruksiya", "base": 200, "file": "m1_rekon.py", "out": "Output_M1",
     "sub": "kamera modeli, kalibrlash, epipolyar geometriya, SfM · M1.1–M1.50",
     "parts": [(1, 10, "1-bo'lim: Kamera modeli va proyeksiya"),
               (11, 20, "2-bo'lim: Kamerani kalibrlash"),
               (21, 30, "3-bo'lim: Xususiyat nuqtalari va epipolyar geometriya"),
               (31, 40, "4-bo'lim: Triangulyatsiya, PnP, bundle adjustment"),
               (41, 50, "5-bo'lim: SfM amaliyoti va yo'l geometriyasi")]},
    {"id": "m2", "key": "M2", "title": "Sahna tahlili", "base": 300, "file": "m2_sahna.py", "out": "Output_M2",
     "sub": "detektsiya, segmentatsiya, kuzatish, tezlik, xavf tahlili · M2.1–M2.50",
     "parts": [(1, 10, "1-bo'lim: Detektsiya va metrikalar"),
               (11, 20, "2-bo'lim: Segmentatsiya, Kalman va Venger"),
               (21, 30, "3-bo'lim: Kuzatish metrikalari va tezlik"),
               (31, 40, "4-bo'lim: Xavfsizlik, oqim, CLIP, sahna grafi"),
               (41, 50, "5-bo'lim: Real vaqt, yuk baholash, statistika")]},
]

DATA_DIR = "M_Data"                      # kirish rasmlari papkasi
NO_INPUT = "Tashqi fayl kerak emas: boshlang'ich ma'lumotlar shartda berilgan, kerakli sahna kod ichida yaratiladi."

# Kirish rasmlari (M_Data/ ichida); ro'yxatda yo'q topshiriqlar tashqi faylsiz ishlaydi
IMAGES = {
    ("M1", 12): ["left01.jpg", "left02.jpg", "left03.jpg"], ("M1", 19): ["left01.jpg", "left02.jpg", "left03.jpg"],
    ("M1", 16): ["left01.jpg"], ("M1", 17): ["left01.jpg"],
    ("M1", 22): ["100_7100.JPG"], ("M1", 23): ["100_7100.JPG", "100_7101.JPG"], ("M1", 44): ["100_7100.JPG", "100_7101.JPG"],
    ("M2", 10): ["bus.jpg"], ("M2", 16): ["bus.jpg"], ("M2", 17): ["bus.jpg"], ("M2", 42): ["bus.jpg"], ("M2", 50): ["bus.jpg"],
}
IMAGE_NOTE = {
    ("M1", 12): "OpenCV namunaviy shaxmat taxtasi rasmlari: jami 13 ta (left01…left14.jpg), bu yerda dastlabki uchtasi ko'rsatilgan.",
    ("M1", 19): "OpenCV namunaviy shaxmat taxtasi rasmlari: jami 13 ta (left01…left14.jpg), bu yerda dastlabki uchtasi ko'rsatilgan.",
}

# Matnli natijadan (m*_tNN.txt) tashqari saqlanadigan rasm/grafik kengaytmasi
EXTRA = {
    ("M1", 16): ".png", ("M1", 17): ".png", ("M1", 35): ".png", ("M1", 41): ".png", ("M1", 44): ".jpg", ("M1", 50): ".png",
    ("M2", 5): ".png", ("M2", 10): ".jpg", ("M2", 14): ".png", ("M2", 16): ".jpg", ("M2", 17): ".jpg", ("M2", 18): ".png",
    ("M2", 25): ".png", ("M2", 42): ".jpg", ("M2", 47): ".png", ("M2", 48): ".png",
}

# Qo'shimcha kutubxona talab qiladigan topshiriqlar
NEEDS = {("M2", 10): "ultralytics", ("M2", 17): "ultralytics", ("M2", 50): "ultralytics"}

# Topshiriq shartlari
STATEMENTS = {
    ('M1', 1): 'K=[800 0 320; 0 800 240; 0 0 1], R=I, t=(0,0,0)ᵀ. 3D nuqtalar X₁=(0.5,-0.2,4), X₂=(-1,0.5,10), X₃=(0,0,2) ning piksel koordinatalarini toping. Qaysi nuqta tasvir markaziga eng yaqin?',
    ('M1', 2): "K 1-topshiriqdagidek, R — y o'qi atrofida 30° burilish, t=(0.2,0,5). (a) P=K[R| t] ni tuzing. (b) X=(1,1,1) ni P bilan proyeksiya qiling. (c) Kamera markazi C ni P ning nol fazosi sifatida toping va C=-Rᵀ t bilan solishtiring.",
    ('M1', 3): "Kamera matritsasining kengligi W=1920 px, gorizontal ko'rish burchagi HFOV=70°. (a) f_x ni toping. (b) Agar sensor kengligi 6.4 mm bo'lsa, fokus masofasi necha mm? (c) Tasvir 1280 px ga kichraytirilsa f_x qanday o'zgaradi?",
    ('M1', 4): "K=[1000 0 960; 0 1000 540; 0 0 1] (1920×1080). (a) Tasvir chap-yuqoridan (x₀,y₀)=(200,100) dan boshlab kesildi. Yangi K? (b) So'ng 2 marta kichraytirildi. Yangi K? (c) Bir 3D nuqtaning asl tasvirdagi pikseli (1100,600) — yangi tasvirda qayerda? Formulani son bilan tekshiring.",
    ('M1', 5): "K 4-topshiriqdagidek, R=I, t=0. Piksel (1260,840) ga mos keluvchi nur yo'nalishini toping. Agar nuqta kameradan Z=12 m chuqurlikda bo'lsa, uning 3D koordinatasi qanday? Yerdan balandligi h=1.5 m bo'lgan kamera uchun (y pastga) shu nur yerni qayerda kesadi?",
    ('M1', 6): "K=[600 0 320; 0 600 240; 0 0 1], k₁=-0.3, k₂=0.1, qolganlari 0. Normallangan nuqta (x,y)=(0.4,0.3). (a) Distorsiyalangan pikselni qo'lda (formula bilan) va `cv2.projectPoints` bilan toping. (b) `cv2.undistortPoints` bilan teskari tiklang va xatoni baholang.",
    ('M1', 7): "K 1-topshiriqdagidek, R — x o'qi atrofida -10° (kamera pastga qaragan). Dunyo yo'nalishlari d₁=(0,0,1) (yo'l bo'ylab) va d₂=(1,0,0). Ularning yo'qolish nuqtalari v=KRd ni toping. Qaysi biri cheksizlikda (tasvirda chekli emas)? Nega?",
    ('M1', 8): "Tasvirda ikki yo'l chizig'i: birinchisi (100,700) va (500,300) nuqtalardan, ikkinchisi (1180,700) va (780,300) dan o'tadi. Bir jinsli koordinatalarda chiziqlarni l=p× q, kesishishni x=l₁× l₂ bilan toping (bu — yo'qolish nuqtasi).",
    ('M1', 9): "Aylanish vektori r=(0.1,-0.2,0.3). (a) θ=‖r‖ va o'q k=r/θ. (b) R=I+sinθ[k]×+(1-cosθ)[k]×² ni qo'lda hisoblang va `cv2.Rodrigues` bilan solishtiring. (c) Rᵀ R=I, det R=1 ni tekshiring.",
    ('M1', 10): "Balandligi 1 m bo'lgan ustun kameradan Z=5,10,20,40 m masofada turibdi, f=1000 px. Perspektiv proyeksiyada tasvirdagi balandligi qancha piksel? Ortografik (masshtab s=f/Z₀, Z₀=10) bilan solishtiring va farqni jadval qilib chiqaring.",
    ('M1', 11): "9×6 ichki burchakli, katak 25 mm taxta. Haqiqiy K=[700 0 330; 0 705 245; 0 0 1], distorsiya (-0.2,0.05,0,0,0). 12 ta tasodifiy pozada burchaklarni proyeksiya qiling, 0.3 px Gauss shovqini qo'shing va `cv2.calibrateCamera` bilan K ni tiklang (`CALIB_FIX_K3` bayrog'i bilan, chunki taxta chetlarni qamramasa k₂,k₃ o'zaro bog'lanib noaniq chiqadi). Nisbiy xatolarni chiqaring.",
    ('M1', 12): "OpenCV ning `left*.jpg` rasmlaridan (SETUP da yuklangan) 4, 7, 10 va 13 tasini olib, har safar kalibrlang. f_x, c_x va RMS qanday o'zgaradi? Jadval chiqaring va xulosa yozing.",
    ('M1', 13): "Taxta tekisligi uchun H=K[r₁ r₂ t]. K ma'lum: f=800, c=(320,240); R = Rodrigues(0.2,-0.3,0.1), t=(0.1,0.2,3). (a) H ni tuzing. (b) h₁ᵀω h₂=0 va h₁ᵀω h₁=h₂ᵀω h₂ (ω=K⁻ᵀK⁻¹) shartlarini son bilan tekshiring.",
    ('M1', 14): 'Uchta har xil pozada (13-topshiriqdagi K bilan) gomografiyalar tuzing. Har biridan V b=0 tenglamalarini yozing (b — ω ning 6 elementi), SVD bilan b ni toping va undan K ni tiklang (Zhang, 2000, B ilova formulalari).',
    ('M1', 15): "11-topshiriqdagi sintetik ma'lumotlar bilan kalibrlang, so'ng har bir rasm uchun RMS qayta proyeksiya xatosini `cv2.projectPoints` orqali qo'lda hisoblang va `calibrateCamera` qaytargan umumiy RMS bilan solishtiring.",
    ('M1', 16): "1-shaxmat rasmi va 12-topshiriqdagi to'liq kalibrlash natijasidan foydalanib `cv2.initUndistortRectifyMap` + `cv2.remap` bilan rasmni tuzating. `alpha=0` va `alpha=1` uchun yaroqli soha (ROI) o'lchamlarini chiqaring va ikki natijani yonma-yon ko'rsating.",
    ('M1', 17): "1-shaxmat rasmida burchaklarni toping, 12-topshiriqdagi K,d bilan `cv2.solvePnP` orqali taxtaning pozasini toping (katak 25 mm deb oling). Kamera markazi C=-Rᵀ t (mm) va kameradan taxtagacha masofani chiqaring. Taxta koordinata o'qlarini rasmga chizing.",
    ('M1', 18): "Ma'lum balandlikdagi obyekt (H=1.7 m) tasvirda h=170 px. Haqiqiy f=1000 px. Agar kalibrlashda f 3% xato bilan topilgan bo'lsa, Z=fH/h bo'yicha masofa xatosi qancha? f xatosi ±1%,±3%,±5% uchun jadval tuzing.",
    ('M1', 19): "12-topshiriqdagi haqiqiy kalibrlashdan f_x/f_y nisbatini, bosh nuqtaning tasvir markazidan siljishini (px va %) va diagonal ko'rish burchagini toping.",
    ('M1', 20): 'Kamera 4000×3000 rasmda f=3200, c=(2000,1500) ga ega. Shu kamera 16:9 video rejimida 1920×1080 chiqaradi: avval 4000×2250 qilib markazdan kesib, keyin 1920 ga masshtablaydi. Video uchun K ni toping.',
    ('M1', 21): 'Strukturaviy tenzor M=Σ w[I_x² I_xI_y; I_xI_y I_y²] uch holat uchun berilgan: M₁=[50 0; 0 48], M₂=[60 0; 0 1], M₃=[1 0.2; 0.2 1.5]. R=det M-k(tr M)², k=0.05. Har biri burchak, chekka yoki tekis sohami?',
    ('M1', 22): "Sceaux qasrining birinchi rasmini (SETUP) 2000, 1000 va 500 px kenglikka keltirib, har birida SIFT nuqtalari sonini va o'rtacha masshtab (`kp.size`) ni toping. Natijani izohlang.",
    ('M1', 23): 'Sceaux ning 1- va 2-rasmlari (1000 px) orasida SIFT mosliklarini topib, nisbat chegarasi 0.6, 0.7, 0.8, 0.9 uchun mosliklar sonini va `findFundamentalMat` (RANSAC, 1 px) inlier ulushini hisoblang.',
    ('M1', 24): "N= log(1-p)/ log(1-w^s). p=0.99 va p=0.999 uchun w∈{0.3,0.5,0.7}, s∈{4 (gomografiya),5 (E),8 (F)} bo'yicha jadval tuzing.",
    ('M1', 25): "To'rt juft nuqta: (0,0)→(10,20), (1,0)→(110,25), (1,1)→(105,130), (0,1)→(5,120). DLT (har juftdan 2 qator, SVD) bilan H ni toping, H₃₃=1 ga normallang va `cv2.getPerspectiveTransform` bilan solishtiring. (0.5,0.5) qayerga o'tadi?",
    ('M1', 26): 'Sintetik sahna: 50 ta tasodifiy 3D nuqta, K (f=800, c=(320,240)), ikkinchi kamera R=Rodrigues(0,0.1,0), t=(-1,0,0.1). Hartley normallashtirishi bilan 8 nuqta algoritmini yozing, rank F=2 ni majburlang va x₂ᵀ Fx₁ qoldiqlarini tekshiring.',
    ('M1', 27): "R=Rodrigues(0.05,-0.2,0.02), t=(1,0.1,0.2). (a) E=[t]× R ni tuzing; singulyar qiymatlari (σ,σ,0) ekanini tekshiring. (b) SVD dan 4 ta (R,t) nomzodni hosil qiling va qaysi biri haqiqiyga mos kelishini ko'rsating.",
    ('M1', 28): "27-topshiriqdagi R,t va K (f=800, c=(320,240)) uchun F=K⁻ᵀEK⁻¹ ni tuzing. 3D nuqta X=(0.3,-0.2,5) ning ikki tasviri uchun x₂ᵀ Fx₁ ni, so'ng x₂ ni 3 px vertikal surganda nuqtadan epipolyar chiziqqacha masofani toping.",
    ('M1', 29): "K (f=800, c=(320,240)), P₁=K[I|0], P₂=K[R|t], R=Rodrigues(0,-0.15,0), t=(-0.8,0,0). X=(0.4,0.1,6) ni proyeksiya qilib, tasvirlarga 0.5 px shovqin qo'shing; SVD bilan triangulyatsiya qiling va xatoni (m) toping. `cv2.triangulatePoints` bilan solishtiring.",
    ('M1', 30): "Rektifikatsiya qilingan stereo juftlik: f=700 px, baza B=0.12 m. Disparitet d=5,10,20,40,80 px uchun Z=fB/d ni toping. Disparitet xatosi σ_d=0.5 px bo'lsa, chuqurlik xatosi σ_Z≈ Z²σ_d/(fB) ni hisoblang.",
    ('M1', 31): "29-topshiriqdagi sahnada 3D nuqtalarni ham, t ni ham s=2 ga ko'paytiring. Ikkala kamerada proyeksiyalar o'zgarmasligini son bilan isbotlang. Bundan monokulyar SfM uchun qanday xulosa chiqadi?",
    ('M1', 32): "Sintetik sahnada (26-topshiriq parametrlari, 50 nuqta) `cv2.findEssentialMat` va `cv2.decomposeEssentialMat` dan 4 ta (R,t) ni oling. Har biri uchun triangulyatsiya qilib, ikkala kamera oldida bo'lgan nuqtalar sonini sanang. `cv2.recoverPose` natijasi bilan solishtiring.",
    ('M1', 33): 'Nuqta Z=10 m da, ikki kamera orasidagi baza B=0.1, 0.5, 2 m (yonma-yon). Har holat uchun parallaks burchagini va 0.5 px shovqinda 200 marta triangulyatsiya qilib, chuqurlik standart chetlanishini toping (f=800).',
    ('M1', 34): "29-topshiriq sahnasida 20 ta nuqta va ularning ikki tasviri bor. 3 ta moslikni ataylab buzing (ikkinchi tasvirda 30 px vertikal suring). Triangulyatsiyadan keyingi qayta proyeksiya xatosi bo'yicha (chegara 2 px) buzilganlarni aniqlang.",
    ('M1', 35): "Tasodifiy tekstura (320×240) yarating. O'ng tasvirni chap tasvirdan 12 px chapga surib hosil qiling. `cv2.StereoBM` (numDisparities=32, blockSize=15) bilan disparitetni hisoblang; markaziy sohada median disparitet 12 ga yaqinmi? f=500, B=0.1 bo'lsa chuqurlik qancha?",
    ('M1', 36): '27-topshiriqdagi E va K (f=800, c=(320,240)) dan F ni tuzing. Epipollar e₁ (Fe₁=0) va e₂ (Fᵀ e₂=0) ni SVD bilan toping. e₂ ikkinchi tasvirda birinchi kamera markazining proyeksiyasi ekanini tekshiring.',
    ('M1', 37): "30 ta 3D nuqta va K (f=800, c=(320,240)). Haqiqiy poza r=(0.1,-0.2,0.05), t=(0.3,-0.1,6). Proyeksiyalarga 0.5 px shovqin va 5 ta chetga chiquvchi (50 px) qo'shing. `solvePnPRansac` bilan pozani toping; aylanish xatosi (gradus) va siljish xatosini chiqaring.",
    ('M1', 38): "3 ta kamera, 40 ta nuqta (sintetik). Kameralar pozalariga va nuqtalarga kichik xatolar qo'shib boshlang'ich taxmin hosil qiling. 1-kamerani qotirib, `least_squares` bilan barcha qolgan parametrlarni aniqlashtiring. BA dan oldingi va keyingi RMS qayta proyeksiya xatosini chiqaring.",
    ('M1', 39): "m=50 kamera (har biri 6 parametr), n=10000 nuqta (3 parametr), har nuqta o'rtacha 4 kamerada ko'rinadi. (a) Qoldiqlar soni, parametrlar soni, Yakobianning to'liq va nolmas elementlari sonini hisoblang. (b) Shur to'ldiruvchisi bilan yechiladigan kamera tizimi o'lchami qancha?",
    ('M1', 40): "Kamera aylana bo'ylab 36 qadam yuradi (har qadam 10°). Har qadamda nisbiy aylanishga σ=0.3° va nisbiy siljishga 1% xato qo'shilsa, to'liq aylanadan keyin boshlang'ich nuqtaga qaytish xatosi (pozitsiya, yo'nalish) qancha? 100 marta simulyatsiya qilib o'rtachasini toping.",
    ('M1', 41): "Har bir 3D nuqta nechta rasmda ko'ringanini (trek uzunligi) ifodalovchi ro'yxat berilgan: `[2,2,3,2,5,4,2,3,6,2,2,3,4,7,2,3,2,2,5,3]`. O'rtacha, median, gistogrammani chiqaring. Nima uchun uzun treklar BA da muhimroq?",
    ('M1', 42): "1000 ta nuqta: 950 tasi sfera sirtida (radius 1, shovqin 0.01), 50 tasi [-3,3]³ da tasodifiy. Har nuqta uchun k=10 eng yaqin qo'shnigacha o'rtacha masofani toping (scipy `cKDTree`), μ+2σ dan kattalarini olib tashlang. Nechta chetga chiquvchi to'g'ri topildi?",
    ('M1', 43): "37-topshiriq sahnasida (chetga chiquvchilarsiz) shovqin σ=0.2,1,3 px uchun `SOLVEPNP_EPNP` va `SOLVEPNP_ITERATIVE` natijalarining aylanish xatosini (100 tajribada o'rtacha) solishtiring.",
    ('M1', 44): "Sceaux ning 1- va 2-rasmlarini 1000 px ga keltiring, K ni moslang (`K_SCEAUX` ni masshtablang). SIFT + nisbat testi + `findEssentialMat` + `recoverPose` + triangulyatsiya bajaring. 3D nuqtalar soni, kameralar orasidagi aylanish burchagi va o'rtacha qayta proyeksiya xatosini chiqaring.",
    ('M1', 45): "Kuzatuv kamerasida yo'lning to'rtburchak qismi (eni 7 m, uzunligi 40 m) burchaklari tasvirda: (560,300),(720,300),(1180,700),(100,700) (chap-yuqori, o'ng-yuqori, o'ng-past, chap-past). H ni toping. Piksellar (640,500) va (640,350) yo'lning qaysi nuqtalariga mos keladi va ular orasidagi masofa qancha?",
    ('M1', 46): "45-topshiriqdagi H bilan avtomobilning yer nuqtasi 25 kadr/s videoda quyidagi piksellarda kuzatildi (har 5 kadrda): (643,330),(644,347),(645,373),(646,412),(648,483),(653,641). Har oraliqdagi tezlikni va o'rtacha tezlikni km/soatda toping. Nima uchun piksel siljishlari teng emas, tezlik esa deyarli o'zgarmas?",
    ('M1', 47): "46-topshiriqdagi trek uchun har nuqtaga σ=2 px Gauss shovqini qo'shib, 1000 marta o'rtacha tezlikni (birinchi va oxirgi nuqta bo'yicha) va qo'shni nuqtalar bo'yicha (0.2 s baza) tezlikni hisoblang. Ikki usulning standart chetlanishini solishtiring.",
    ('M1', 48): "Tasodifiy silliq tekstura (400×300) yarating va uni (d_x,d_y)=(3.4,-1.7) px ga suring (`cv2.warpAffine`). `goodFeaturesToTrack` + `calcOpticalFlowPyrLK` bilan siljishni o'lchang: o'rtacha va median xatolarni chiqaring.",
    ('M1', 49): "Kamera tezligi o'zgaruvchan bo'lgan 1D sintetik ketma-ketlik: har kadrdagi median optik oqim (px) `[1,1,2,2,3,5,8,8,6,2,1,1,1,4,9,9,3,1]`. Yig'ilgan siljish chegaradan (15 px) oshganda yangi kalit kadr olinadi. Kalit kadrlar indekslarini toping. Chegarani 10 va 25 px qilganda nima o'zgaradi?",
    ('M1', 50): "45-topshiriqdagi yo'l (7 m × 40 m) uchun qush ko'zi tasviri: 1 m = 20 px. Tasvir o'lchamini, mos `dst` nuqtalarini va H ni yozing. Sintetik kulrang kadr (1280×720) ustiga yo'l chiziqlarini chizib, `warpPerspective` bilan qush ko'zi tasvirini hosil qiling va ko'rsating.",
    ('M2', 1): "Haqiqiy quti G=[50,60,200,220] va bashorat qutilari B₁=[60,70,210,230], B₂=[120,140,260,300], B₃=[300,300,350,360]. Har biri uchun IoU ni hisoblang. IoU≥0.5 chegarasida qaysilari to'g'ri topilma (TP)?",
    ('M2', 2): "GIoU=IoU-(|C ∖ (A∪ B)|) / |C|, C — ikkala qutini o'z ichiga olgan eng kichik quti. 1-topshiriqdagi G va B₃ uchun IoU va GIoU ni toping. Kesishmaydigan qutilarda IoU=0 bo'lsa, GIoU nima beradi?",
    ('M2', 3): "Qutilar va ishonchlar: [100,100,200,200] 0.9; [110,105,205,210] 0.8; [300,300,400,400] 0.75; [105,95,195,190] 0.6; [310,305,405,410] 0.5. IoU chegarasi 0.5 bilan NMS ni qo'lda yozing va qolgan qutilarni toping. `torchvision.ops.nms` bilan solishtiring.",
    ('M2', 4): "Rasmda 12 ta haqiqiy avtomobil bor. Detektor 15 ta quti berdi, ulardan 10 tasi IoU≥0.5 bilan haqiqiylarga mos (har biri alohida). Precision, recall, F1 ni toping. Detektor 5 ta qutini ko'proq ishonch chegarasi bilan olib tashlasa (ulardan 1 tasi TP), metrikalar qanday o'zgaradi?",
    ('M2', 5): "Bitta sinf bo'yicha 8 ta bashorat ishonch bo'yicha tartiblangan, TP(1)/FP(0): `[1,1,0,1,0,1,0,0]`; haqiqiy obyektlar soni 5. (a) Har qadamda precision/recall. (b) Interpolatsiyalangan PR egri chizig'i ostidagi maydon (barcha nuqtalar bo'yicha, COCO/VOC2010 uslubi) — AP. (c) PR grafigini chizing.",
    ('M2', 6): 'Uch sinf uchun turli IoU chegaralaridagi AP lar jadvali berilgan (qatorlar — sinflar: avtomobil, odam, yuk mashinasi; ustunlar — IoU 0.50, 0.55, …, 0.95):\navtomobil `[0.92,0.90,0.88,0.85,0.81,0.76,0.68,0.55,0.38,0.12]`, odam `[0.85,0.82,0.78,0.73,0.67,0.60,0.50,0.38,0.22,0.06]`, yuk mashinasi `[0.70,0.68,0.65,0.61,0.56,0.50,0.42,0.31,0.18,0.04]`. mAP@0.5 va mAP@[0.5:0.95] ni toping.',
    ('M2', 7): '100×100 binar niqoblar: haqiqiy — markazi (50,50), radiusi 25 doira; bashorat — markazi (55,52), radiusi 23 doira. Niqob IoU va Dice =2|A∩ B|/(|A|+|B|) ni hisoblang; Dice=2IoU/(1+IoU) ekanini tekshiring.',
    ('M2', 8): 'Bir sinf uchun mosliklar (IoU>0.5): TP lar IoU qiymatlari `[0.82,0.75,0.91,0.66,0.58]`, FP=2, FN=1. PQ = Σ_TP IoU / (|TP| + ½|FP| + ½|FN|) = SQ × RQ. PQ, SQ, RQ ni toping.',
    ('M2', 9): '10 ta bashorat ishonchi va TP/FP belgisi: ishonch `[0.95,0.91,0.88,0.80,0.72,0.65,0.55,0.43,0.35,0.22]`, TP `[1,1,1,0,1,1,0,1,0,0]`, haqiqiy obyektlar 7. Har chegara uchun F1 ni hisoblab, eng yaxshi chegarani toping.',
    ('M2', 10): '`bus.jpg` (SETUP) rasmida `yolo11n.pt` bilan detektsiya qiling (conf=0.25). Har bir topilmaning sinfi, ishonchi va qutisini jadval qilib chiqaring. Eng katta qutining maydoni rasm maydonining necha foizi?',
    ('M2', 11): "3 sinfli semantik segmentatsiya (yo'l, avtomobil, osmon) uchun piksellar bo'yicha chalkashlik matritsasi (qator — haqiqiy, ustun — bashorat): [5000 200 50; 300 1200 20; 40 10 3000]. Piksel aniqligi, har sinf IoU, mIoU va chastota bilan vaznlangan IoU (FWIoU) ni toping.",
    ('M2', 12): 'Niqob poligoni: (10,10),(60,15),(70,50),(35,70),(5,45). Shoelace formulasi bilan maydonni toping, `cv2.contourArea` va `cv2.fillPoly` dan keyingi piksellar soni bilan solishtiring. Farq nimadan?',
    ('M2', 13): '7-topshiriqdagi bashorat niqobi (doira, markaz (55,52), r=23) uchun: chegaraviy quti, og\'irlik markazi (momentlar orqali, `cv2.moments`), ekvivalent diametr va "yerga tegish nuqtasi" (qutining pastki o\'rtasi) ni toping.',
    ('M2', 14): "Doiraviy niqobga (r=25) 3% tuz-murch shovqini qo'shing. `MORPH_OPEN` va `MORPH_CLOSE` (5×5 ellips) ketma-ketligi bilan tozalang. Toza niqobga nisbatan IoU tozalashdan oldin va keyin qanday?",
    ('M2', 15): "6×5 binar niqobni ustun bo'yicha (Fortran tartibi) tekislab, COCO uslubidagi RLE (birinchi son — nollar uzunligi) ga kodlang va qayta dekodlang. Niqob: 2-4 qatorlar, 1-3 ustunlar 1 (0 dan sanaganda).",
    ('M2', 16): "`bus.jpg` ga sun'iy niqob (markaz (400,500), yarim o'qlar (150,90) ellips) ni ko'k rang (BGR 255,140,30) bilan α=0.45 shaffoflikda chizing: I'=α C+(1-α)I niqob ichida. Natijani ko'rsating va niqob ichidagi o'rtacha rangni chiqaring.",
    ('M2', 17): "`bus.jpg` da `yolo11n-seg.pt` bilan instance segmentatsiya qiling (`retina_masks=True`). Har obyekt uchun niqob maydoni (piksel), quti maydoni va to'ldirish nisbati (niqob/quti) ni chiqaring. Qaysi sinfda nisbat eng kichik va nega?",
    ('M2', 18): 'Instance niqoblar (3 ta avtomobil) berilgan: 100×100 rasmda to\'rtburchaklar [10,10,40,40], [35,20,70,55] (1-siga qisman kirib turadi), [60,60,90,95]. Semantik "avtomobil" xaritasini (birlashma) va har pikselni qaysi nusxa egallashini (ustma-ust tushganda keyingi nusxa ustun) hosil qiling. Har nusxaning ko\'rinadigan maydonini toping.',
    ('M2', 19): "Holat x=(p,v), Δt=0.04 s, F=[1 Δt; 0 1], H=(1 0), Q=diag(0.01,0.1), R=4 (piksel²). Boshlang'ich x₀=(100,0), P₀=diag(10,100). O'lchovlar: `[101.8,104.1,105.7,108.3,110.2,111.9,114.0,116.1]`. Har qadamda bashorat va yangilashni bajarib, tezlik bahosini chiqaring.",
    ('M2', 20): "Oldingi kadrdagi 3 trek bashorati: T₁=[10,10,50,50], T₂=[60,20,100,70], T₃=[150,150,190,200]. Yangi topilmalar: D₁=[62,24,103,72], D₂=[12,14,52,55], D₃=[300,300,340,350]. Xarajat 1-IoU bilan `linear_sum_assignment` qo'llang; IoU<0.3 juftlarni rad eting. Yangi trek va yo'qolgan trek qaysilar?",
    ('M2', 21): "Treklar: T₁=[10,10,50,50], T₂=[60,20,100,70]. Topilmalar (ishonch bilan): D₁=[12,13,51,52] 0.9, D₂=[63,25,102,74] 0.3 (to'silgan obyekt). Oddiy usul faqat ishonch≥0.5 larni oladi. ByteTrack avval yuqori, keyin past ishonchlilarni qolgan treklar bilan moslaydi. Ikki usul natijasini solishtiring.",
    ('M2', 22): "5 kadr bo'yicha natijalar: haqiqiy obyektlar soni `[4,4,5,5,4]`, FN `[0,1,1,0,0]`, FP `[1,0,0,2,0]`, ID almashishlar `[0,0,1,0,1]`. MOTA=1-(Σ(FN+FP+IDSW)) / (Σ GT) ni toping.",
    ('M2', 23): 'Global ID moslashtirishdan keyin: IDTP=380, IDFP=45, IDFN=60. IDF1=(2IDTP) / (2IDTP+IDFP+IDFN), shuningdek IDP va IDR ni toping. MOTA dan farqi nima?',
    ('M2', 24): 'Bitta haqiqiy obyektga 12 kadrda berilgan trek ID lari: `[3,3,3,3,7,7,7,3,3,9,9,9]`. Necha marta ID almashgan (oldingi kadrdagi ID dan farq qilsa)? Eng uzun uzluksiz segment qaysi ID ga tegishli?',
    ('M2', 25): 'Xom tezliklar (km/soat): `[92,110,85,101,97,120,95,99,104,93]`. EMA v̂_t=βv̂_(t-1)+(1-β)v_t ni β=0.7 va β=0.9 bilan hisoblang. Har ketma-ketlikning standart chetlanishini va oxirgi qiymatini chiqaring; grafik chizing.',
    ('M2', 26): "Trek nuqtalari metrda (har 0.2 s): (0,0),(0.3,4.8),(0.5,9.9),(0.6,15.1),(0.6,20.0),(0.4,25.2). Yo'l uzunligini (siniq chiziq), siljish (boshi–oxiri) va o'rtacha tezliklarni km/soatda toping. Egrilik indeksi (yo'l/siljish) qancha?",
    ('M2', 27): "Yo'l zonasi: tasvirdagi burchaklar (420,260),(770,265),(1680,720),(-180,720) ↔ metr (0,0),(25,0),(25,250),(0,250). Avtomobil yer nuqtasi t=0 s da (905,430), t=1.2 s da (990,560) piksel. Metrik koordinatalar va tezlikni (km/soat) toping.",
    ('M2', 28): "Video metama'lumotida 30 kadr/s deb yozilgan, aslida 25 kadr/s. Tezlik kadrlar soni orqali hisoblangan (Δt=N/FPS). Haqiqiy 90 km/soat qanday ko'rinadi? Teskari holat (aslida 30, yozilgan 25) uchun ham hisoblang.",
    ('M2', 29): "Qush ko'zi bo'lmagan oddiy kadrda bir chiziq bo'ylab (bir xil chuqurlikda) yo'lak chiziqlari orasidagi masofa 140 px. Yo'lak eni 3.75 m. Shu chuqurlikda harakatlanayotgan mashinaning gorizontal siljishi 0.5 s da 52 px. Ko'ndalang tezlik (km/soat) qancha? Bu usulning cheklovi nima?",
    ('M2', 30): "Bir yo'lakda orqadagi mashina 108 km/soat, oldindagisi 72 km/soat; ular orasidagi bo'shliq 25 m. TTC ni toping. Agar orqadagi mashina a=-4 m/s² bilan tormozlasa, to'qnashuv bo'ladimi (minimal masofa)?",
    ('M2', 31): 'Tezliklar 50, 90, 130 km/soat uchun "2 soniya qoidasi" bo\'yicha xavfsiz masofa va to\'xtash masofasi d=vt_r+(v²) / (2μ g) (t_r=1 s, μ=0.7, g=9.81) ni toping.',
    ('M2', 32): "Piyodalar o'tish joyi poligoni: (300,400),(700,400),(760,480),(240,480). Nuqtalar (500,440),(250,410),(740,470),(800,450) uchun `cv2.pointPolygonTest` bilan ichida/tashqarida ekanini va chegaragacha masofani toping.",
    ('M2', 33): "Hisoblash chizig'i y=500. Uch trekning ketma-ket yer nuqtalari y koordinatalari: A `[420,460,495,520,560]`, B `[600,560,520,480,450]`, C `[300,350,400,450,490]`. Har trek chiziqni qaysi yo'nalishda (pastga/yuqoriga) kesib o'tdi? Jami hisob.",
    ('M2', 34): "Uzunligi 200 m bo'lgan uchastkada bir lahzada 14 ta avtomobil (zichlik). Ularning o'rtacha tezligi 72 km/soat. Oqim intensivligi q=kv (avt/soat) ni toping. 10 daqiqada chiziqdan 830 avtomobil o'tgan bo'lsa (uchastka 3 yo'lakli), q ni to'g'ridan-to'g'ri hisoblang va solishtiring.",
    ('M2', 35): 'Obyektlar (tur, tezlik km/soat, eng yaqin transportgacha masofa m): `odam,3,6.5`; `avtomobil,128,30`; `avtomobil,95,12`; `it,8,4.2`; `yuk mashinasi,80,40`. Qoidalar (limit 110): transport tezligi > limit → 1, > 1.2·limit → 2; piyoda/hayvon uchun masofa < 8 m → 2. Har biriga xavf darajasi va sababini chiqaring.',
    ('M2', 36): 'Tasvir va 5 ta matn ("highway", "city street", "intersection", "parking lot", "forest") orasidagi kosinus o\'xshashliklar: `[0.312,0.268,0.255,0.221,0.105]`. Harorat τ=0.01 (logit masshtabi 100) bilan softmax ehtimolliklarini toping. τ=0.1 da nima o\'zgaradi?',
    ('M2', 37): 'Uch tasvir uchun kuzov turi ehtimolliklari: p₁=(0.92,0.04,0.02,0.02), p₂=(0.40,0.35,0.15,0.10), p₃=(0.25,0.25,0.25,0.25). Shennon entropiyasi H=-Σ p ln p va normallashgan entropiya H/ ln K ni toping. Qaysi natijani "aniqlanmadi" deb belgilash kerak (chegara 0.7)?',
    ('M2', 38): "20 ta kesma uchun haqiqiy va CLIP bashorat qilgan kuzov turlari berilgan: haqiqiy `['sedan']*8+['SUV']*6+['truck']*6`, bashorat `['sedan']*6+['SUV']*2+['SUV']*5+['sedan']+['truck']*5+['SUV']`. Umumiy aniqlik, har sinf bo'yicha recall va chalkashlik matritsasini chiqaring.",
    ('M2', 39): 'Obyektlar qutilari: avtomobil [100,300,260,400], odam [280,250,320,390], svetofor [400,50,430,140], it [330,350,380,395]. Har juftlik uchun "chapda/o\'ngda", "yuqorida/pastda" (markazlar bo\'yicha) va "yaqin" (markazlar orasidagi masofa < 120 px) munosabatlarini chiqaring.',
    ('M2', 40): "8×10 semantik xarita (0 — yo'l, 1 — piyodalar yo'lagi, 2 — o't) berilgan: yuqori 3 qator o't, keyingi 2 qator piyodalar yo'lagi, pastki 3 qator yo'l. Obyektlarning yer nuqtalari (qator, ustun): odam (4,3), avtomobil (6,7), it (1,2). Har biri qaysi yuzada turibdi? Qaysi holat xavfli?",
    ('M2', 41): "Oqim 30 kadr/s. Model kechikishi 55 ms, oldindan va keyingi ishlov 10 ms. (a) Maksimal ishlov tezligi (kadr/s)? (b) Har necha kadrdan biri ishlanadi? (c) Agar navbat tashlanmasa, 60 s dan keyin kechikish qancha bo'ladi?",
    ('M2', 42): '`bus.jpg` ning o\'rtacha yorug\'ligini (kulrang) hisoblang. So\'ng uni gamma =2.5 bilan qorong\'ilashtiring (`LUT`) va yana hisoblang. Chegara 60 dan past bo\'lsa "tun" deb belgilang. Nega kamera tunda detektsiya sifati pasayadi?',
    ('M2', 43): "Kuzov turlari ichki o'lchamlari: samosval 5.0×2.3×1.2 m, furgon 6.0×2.4×2.4 m, yarim tirkama 13.6×2.45×2.7 m. Hajmlarni toping. Gomografiya bo'yicha o'lchangan en 2.70 m (standart 2.55 m) bo'lsa, masshtab s=clip(2.70/2.55,0.85,1.15) bilan tuzatilgan hajmlar qanday?",
    ('M2', 44): 'Samosval (V=13.8 m³) qum (ρ=1600 kg/m³) tashiydi, CLIP "yuklangan" ehtimolligi p=0.8, to\'ldirish f=0.05+0.85p, yuk ko\'tarish chegarasi 15 t. Massa m=min(V fρ,m_maks) ni toping. Agar yuk shag\'al (ρ=1500) yoki tuproq (ρ=1300) bo\'lsa-chi?',
    ('M2', 45): 'm=V fρ; nisbiy xatolar: V — 15%, f — 30%, ρ — 15% (mustaqil). Kichik xatolar uchun σ_m / m≈√(Σ(σ_i/x_i)²). 44-topshiriqdagi qum holati uchun m±σ_m ni toping va 10 000 ta Monte-Karlo namuna bilan tekshiring.',
    ('M2', 46): "Gomografiya bilan o'lchangan uzunliklar (m): `[4.3,4.7,5.9,7.8,12.1,16.5,2.1,4.9,10.2]`. Qoida: <3 m — mototsikl, 3–5.5 — yengil avtomobil, 5.5–8 — mikroavtobus/kichik yuk, 8–13 — avtobus/yuk mashinasi, >13 — tirkamali yuk. Har biriga sinf bering va taqsimotni chiqaring.",
    ('M2', 47): 'Bir soatlik videoda treklar bo\'yicha sinflar: avtomobil 1240, yuk mashinasi 210, avtobus 35, mototsikl 48, velosiped 12. Ulushlarni (%) va "og\'ir transport ulushi" (yuk + avtobus) ni toping, ustunli diagramma chizing.',
    ('M2', 48): "200 ta avtomobil tezligi normal taqsimotda deb oling: μ=104, σ=14 km/soat (urug' 0). Limit 110: buzuvchilar ulushi, 85-persentil tezlik (yo'l muhandisligida limit tanlash uchun) va >1.2·limit ulushini toping.",
    ('M2', 49): "2 o'qli yuk mashinasining o'z massasi 7.5 t, yuki (44-topshiriqdan qum uchun) m kg. Massa o'qlarga 35% (old) / 65% (orqa) taqsimlanadi. O'q yuklamalarini (t) toping va 11.5 t ruxsat etilgan orqa o'q chegarasi bilan solishtiring.",
    ('M2', 50): "`bus.jpg` da `yolo11n.pt` bilan topilgan avtobus qutisining eni/balandlik nisbatini va odamlarning o'rtacha balandligini (px) toping. Odam balandligi 1.7 m deb olib, avtobus qutisi balandligini metrda taxminiy baholang (bir xil chuqurlik farazi — TAXMIN). Natijaning cheklovini yozing.",
}
