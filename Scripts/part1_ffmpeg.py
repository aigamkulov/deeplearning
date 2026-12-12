# -*- coding: utf-8 -*-
"""
1-QISM (Topshiriq 01-20): Video asoslari, FPS, kodeklar va FFmpeg muhandisligi.

Ishga tushirish:
    python Scripts/part1_ffmpeg.py --download        # real videolarni yuklash
    python Scripts/part1_ffmpeg.py --list            # topshiriqlar ro'yxati
    python Scripts/part1_ffmpeg.py --task 1 5 11     # tanlangan topshiriqlar
    python Scripts/part1_ffmpeg.py --all             # 01-20 hammasi
"""
import csv
import json
import re
import time
import tracemalloc
from pathlib import Path

import cv2
import numpy as np

from common import (OUT_DIR, VIDEO_DIR, STREET, PEDESTRIANS, VIDEO_EXTS, ffmpeg, ffprobe_json,
                    get_video, list_videos, log, need_ffmpeg, run, run_tasks, save_json,
                    size_kb, to_h264, video_info, frac)

need_ffmpeg()


def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    log(f"Saqlandi: {path}  ({len(rows)} qator)")


def _table(header, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = " | ".join(str(h).ljust(w) for h, w in zip(header, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print(" | ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def _timed_encode(src, dst, *enc_args):
    t0 = time.time()
    ffmpeg("-i", src, *enc_args, "-an", dst)
    return time.time() - t0


# ---------------------------------------------------------------------------
def task01():
    """FFprobe orqali video texnik pasportini JSON formatida olish"""
    src = get_video(STREET)
    meta = ffprobe_json(src)                                       # 1-qadam
    v = next(s for s in meta["streams"] if s["codec_type"] == "video")   # 2-qadam
    fps = frac(v["r_frame_rate"])                                  # 3-qadam: "30000/1001" -> 29.97
    info = video_info(src)
    info["fps"] = round(fps, 3)
    save_json(OUT_DIR / "video_metadata.json", info)               # 4-qadam
    print(json.dumps(info, indent=2, ensure_ascii=False))


def task02():
    """CFR va VFR kadr chastotalarini tekshirish hamda aniq vaqt shkalasi"""
    src = get_video(STREET)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    rows, idx = [], 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        # POS_MSEC read() dan keyin KEYINGI kadr vaqtini ko'rsatishi mumkin,
        # shuning uchun birinchi kadr siljishini (offset) ayirib tashlaymiz.
        real = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        rows.append([idx, idx / fps, real])
        idx += 1
    cap.release()
    off = rows[0][2] if rows else 0.0
    out = []
    for i, theo, real in rows:
        real -= off
        out.append([i, f"{theo:.6f}", f"{real:.6f}", f"{(real - theo) * 1000:.3f}"])
    _write_csv(OUT_DIR / "timestamps_check.csv",
               ["frame_idx", "nazariy_s", "haqiqiy_s", "delta_ms"], out)
    deltas = np.abs([float(r[3]) for r in out]) if out else np.array([0.0])
    kind = "CFR (doimiy)" if deltas.max() < 1000.0 / fps / 2 else "VFR (o'zgaruvchan)"
    log(f"FPS={fps:.3f}, kadrlar={idx}, max |delta|={deltas.max():.3f} ms -> {kind}")


def task03():
    """Dataset yig'ish uchun videoni kadrlarga ajratish (Frame Extraction)"""
    src = get_video(PEDESTRIANS)
    d = OUT_DIR / "extracted_frames"
    d.mkdir(exist_ok=True)
    for old in d.glob("frame_*.jpg"):
        old.unlink()
    ffmpeg("-i", src, "-vf", "fps=2", "-q:v", "2", d / "frame_%04d.jpg")
    n = len(list(d.glob("frame_*.jpg")))
    dur = video_info(src)["duration_s"]
    log(f"Ajratildi: {n} ta rasm. Kutilgan: davomiylik x 2 = {dur:.2f} x 2 ~ {dur * 2:.0f}")
    log("TEKSHIRUV: " + ("OK" if abs(n - dur * 2) <= 2 else "farq bor (video oxiri/VFR)"))


def task04():
    """OpenCV yozgan videoni brauzerga mos H.264 (yuv420p) formatga o'tkazish"""
    raw = OUT_DIR / "raw.mp4"
    w, h, fps = 640, 360, 25
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(fps * 4):                                       # 4 soniyalik xom video
        frame = np.zeros((h, w, 3), np.uint8)
        frame[:] = (40 + i, 60, 120 - i % 120)
        cv2.circle(frame, (int(w / 2 + 200 * np.sin(i / 12)), h // 2), 40, (0, 220, 255), -1)
        cv2.putText(frame, f"Kadr {i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        vw.write(frame)
    vw.release()
    out = OUT_DIR / "browser_ready.mp4"
    ffmpeg("-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
           "-movflags", "+faststart", out)
    a, b = video_info(raw), video_info(out)
    log(f"raw.mp4:           codec={a['codec']}, pix_fmt={a['pix_fmt']}, {a['size_mb']} MB")
    log(f"browser_ready.mp4: codec={b['codec']}, pix_fmt={b['pix_fmt']}, {b['size_mb']} MB")
    try:                                                           # 3-qadam: Colab ichida ijro
        get_ipython()                                              # noqa: F821
        from IPython.display import Video, display
        display(Video(str(out), embed=True, width=480))
    except NameError:
        log("Colab'da ko'rish: from IPython.display import Video; "
            "Video('Output_Video/browser_ready.mp4', embed=True)")


def task05():
    """Stream Copy (-c copy) orqali videoni qayta kodlamasdan qirqish"""
    src = get_video(STREET)
    out = OUT_DIR / "fast_clip.mp4"
    t0 = time.time()
    ffmpeg("-ss", "00:00:03", "-i", src, "-t", "00:00:08", "-c", "copy", out)
    dt = time.time() - t0
    a, b = video_info(src), video_info(out)
    log(f"Bajarilish vaqti: {dt:.3f} s (qayta kodlash yo'q)")
    log(f"Klip davomiyligi: {b['duration_s']} s (so'ralgan 8 s; -c copy kalit kadrdan kesadi)")
    log(f"Bitreyt: asl {a['bitrate_kbps']} kbps -> klip {b['bitrate_kbps']} kbps")


def task06():
    """H.264 (AVC) va H.265 (HEVC) kodeklarini siqish va tezlik bo'yicha solishtirish"""
    src = get_video(STREET)
    rows = []
    orig_kb = size_kb(src)
    for name, enc in (("H.264", "libx264"), ("H.265", "libx265")):
        out = OUT_DIR / f"out_{name.lower().replace('.', '')}.mp4"
        dt = _timed_encode(src, out, "-c:v", enc, "-crf", "23", "-pix_fmt", "yuv420p")
        rows.append([name, enc, size_kb(out), f"{dt:.2f}",
                     f"{(1 - size_kb(out) / orig_kb) * 100:.1f}"])
    h264_kb, h265_kb = rows[0][2], rows[1][2]
    header = ["kodek", "enkoder", "hajm_KB", "vaqt_s", "aslga_nisbatan_siqish_%"]
    _table(header, rows)
    _write_csv(OUT_DIR / "codec_comparison.csv", header, rows)
    diff = (1 - h265_kb / h264_kb) * 100
    log(f"Asl fayl: {orig_kb} KB. H.265 fayli H.264 dan {abs(diff):.1f}% "
        + ("kichik." if diff >= 0 else "KATTA (sintetik/juda qisqa videolarda shunday bo'lishi mumkin)."))


def _quality(comp, orig):
    """FFmpeg ssim va psnr filtrlari orqali sifat metrikalari."""
    _, _, err = ffmpeg("-i", comp, "-i", orig, "-lavfi",
                       "[0:v][1:v]ssim;[0:v][1:v]psnr", "-f", "null", "-")
    ssim = re.search(r"SSIM.*All:([\d.]+)", err)
    psnr = re.search(r"PSNR.*average:([\d.]+|inf)", err)
    return (float(ssim.group(1)) if ssim else None,
            float(psnr.group(1)) if psnr else None)


def task07():
    """CRF (18, 23, 28) qiymatlarida tasvir sifati (PSNR/SSIM) va hajm tahlili"""
    src = get_video(STREET)
    rows = []
    for crf in (18, 23, 28):
        out = OUT_DIR / f"crf_{crf}.mp4"
        dt = _timed_encode(src, out, "-c:v", "libx264", "-crf", crf, "-pix_fmt", "yuv420p")
        ssim, psnr = _quality(out, src)
        rows.append([crf, round(size_kb(out) / 1024, 3), ssim, psnr, f"{dt:.2f}"])
    header = ["crf", "hajm_MB", "ssim", "psnr_dB", "kodlash_s"]
    _table(header, rows)
    _write_csv(OUT_DIR / "crf_analysis.csv", header, rows)
    log("Xulosa: CRF oshgani sari hajm kamayadi, SSIM/PSNR ham pasayadi (Rate-Distortion).")


def task08():
    """Hisoblash tezligini oshirish uchun videoni proporsional kichraytirish (Scale)"""
    src = get_video(STREET)
    out = OUT_DIR / "scaled_640.mp4"
    ffmpeg("-i", src, "-vf", "scale=640:-2", "-c:v", "libx264", "-crf", "23",
           "-pix_fmt", "yuv420p", "-an", out)
    a, b = video_info(src), video_info(out)
    log(f"Asl:   {a['width']}x{a['height']}  (nisbat {a['width'] / a['height']:.4f})")
    log(f"Yangi: {b['width']}x{b['height']}  (nisbat {b['width'] / b['height']:.4f}), "
        f"pix_fmt={b['pix_fmt']}")
    log("TEKSHIRUV: balandlik juft son — " + ("HA" if b["height"] % 2 == 0 else "YO'Q"))


def _video_with_audio():
    """Ovozli video qaytaradi; ovoz bo'lmasa sinus signal qo'shilgan test video yaratadi."""
    src = get_video(STREET)
    if video_info(src)["has_audio"]:
        return src
    out = OUT_DIR / "video_with_sine.mp4"
    if True:                                   # har safar joriy videodan qayta yaratiladi
        log("Videoda ovoz yo'q — test uchun 440 Hz sinus audio qo'shilmoqda.")
        ffmpeg("-i", src, "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
               "-c:v", "copy", "-c:a", "aac", "-shortest", out)
    return out


def task09():
    """Videodan audio ajratish va EBU R128 (loudnorm) me'yorlashtirish"""
    src = _video_with_audio()
    raw, norm = OUT_DIR / "raw_audio.wav", OUT_DIR / "norm_audio.wav"
    ffmpeg("-i", src, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", raw)
    ffmpeg("-i", raw, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "44100", norm)

    def lufs(p):                                      # integrallangan balandlikni o'lchash
        _, _, err = ffmpeg("-i", p, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
                           "-f", "null", "-")
        m = re.search(r'"input_i"\s*:\s*"(-?[\d.]+|-inf)"', err)
        return m.group(1) if m else "?"
    log(f"raw_audio.wav : {lufs(raw)} LUFS")
    log(f"norm_audio.wav: {lufs(norm)} LUFS  (maqsad: -16 LUFS)")


def _srt_time(sec):
    """Sekundlarni HH:MM:SS,mmm formatiga o'tkazadi."""
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def task10():
    """Video, audio va .srt subtitrlarni yagona MP4 faylga sinxron birlashtirish"""
    src = get_video(STREET)
    audio = OUT_DIR / "norm_audio.wav"
    task09()                                   # audio joriy videodan olinishi uchun
    dur = video_info(src)["duration_s"]
    step = max(min(dur / 3, 4.0), 1.0)
    texts = ["Video tahlili: 1-qism", "FFmpeg bilan audio va subtitr birlashtirildi",
             "Ovoz va tagyozuv kadr bilan sinxron"]
    srt = OUT_DIR / "captions.srt"
    with open(srt, "w", encoding="utf-8") as f:
        for i, t in enumerate(texts):
            f.write(f"{i + 1}\n{_srt_time(i * step)} --> {_srt_time((i + 1) * step - 0.2)}\n{t}\n\n")
    # subtitles filtri yo'ldagi ':' va '\' belgilariga sezgir, shuning uchun
    # buyruq Output_Video papkasi ichidan nisbiy nom bilan ishga tushiriladi.
    ffmpeg("-i", src.resolve(), "-i", audio.name, "-map", "0:v:0", "-map", "1:a:0",
           "-vf", "subtitles=captions.srt", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-shortest", "final_subtitled.mp4", cwd=OUT_DIR)
    info = video_info(OUT_DIR / "final_subtitled.mp4")
    log(f"final_subtitled.mp4: {info['duration_s']} s, audio={info['audio_codec']}")


def task11():
    """Kadrlar farqi (Frame Differencing) orqali harakat faolligi grafigi"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    src = get_video(STREET)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    prev, energy = None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if prev is not None:
            energy.append(float(cv2.absdiff(prev, gray).mean()))
        prev = gray
    cap.release()
    t = np.arange(1, len(energy) + 1) / fps
    e = np.array(energy)
    plt.figure(figsize=(11, 4))
    plt.plot(t, e, lw=0.8, color="tab:blue", label="|I_t - I_(t-1)| o'rtacha")
    k = max(int(fps), 1)
    if len(e) >= k:
        plt.plot(t[k - 1:], np.convolve(e, np.ones(k) / k, "valid"), color="tab:red",
                 lw=2, label="1 s sirpanuvchi o'rtacha")
    plt.xlabel("Vaqt (s)"); plt.ylabel("Harakat energiyasi"); plt.grid(alpha=0.3)
    plt.title("Kadrlar farqi orqali harakat faolligi"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT_DIR / "motion_energy.png", dpi=130); plt.close()
    log(f"Saqlandi: {OUT_DIR / 'motion_energy.png'}")
    if len(e):
        log(f"Eng kuchli harakat: {t[e.argmax()]:.2f}-sekundda (energiya {e.max():.2f})")


def task12():
    """Zich optik oqim (Farneback Optical Flow) harakat vektori maydoni"""
    src = get_video(PEDESTRIANS)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("video o'qilmadi")
    scale = 640 / frame.shape[1] if frame.shape[1] > 640 else 1.0    # tezlik uchun
    size = (int(frame.shape[1] * scale) // 2 * 2, int(frame.shape[0] * scale) // 2 * 2)
    prev = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY)
    hsv = np.zeros((size[1], size[0], 3), np.uint8)
    hsv[..., 1] = 255
    raw = OUT_DIR / "optical_flow_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2                  # burchak -> Hue
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)   # uzunlik -> Value
        vw.write(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        prev = gray
        n += 1
    cap.release(); vw.release()
    to_h264(raw, OUT_DIR / "optical_flow.mp4", remove_src=True)
    log(f"Saqlandi: {OUT_DIR / 'optical_flow.mp4'} ({n} kadr)")


def _make_clips(n_max=3, seconds=3):
    """Bir xil parametrli (640x360, 25 FPS, H.264) qisqa kliplar tayyorlaydi."""
    d = OUT_DIR / "clips"
    d.mkdir(exist_ok=True)
    vids = list_videos()[:n_max] or [get_video(STREET)]
    clips = []
    if len(vids) >= 2:                                   # turli videolardan bittadan
        jobs = [(v, 1) for v in vids]
    else:                                                # bitta videoning turli joylaridan
        dur = video_info(vids[0])["duration_s"]
        jobs = [(vids[0], s) for s in (0, dur / 3, 2 * dur / 3)]
    for i, (v, start) in enumerate(jobs, 1):
        c = d / f"clip{i}.mp4"
        ffmpeg("-ss", f"{start:.2f}", "-i", v, "-t", seconds, "-an",
               "-vf", "scale=640:360:force_original_aspect_ratio=decrease,"
                      "pad=640:360:(ow-iw)/2:(oh-ih)/2,fps=25,format=yuv420p",
               "-c:v", "libx264", "-crf", "23", c)
        clips.append(c)
    return clips


def task14():
    """FFmpeg concat demuxer orqali videolarni qayta kodlamasdan ulash"""
    clips = _make_clips()
    lst = OUT_DIR / "concat_list.txt"
    lst.write_text("".join(f"file '{c.resolve().as_posix()}'\n" for c in clips), encoding="utf-8")
    out = OUT_DIR / "merged.mp4"
    t0 = time.time()
    ffmpeg("-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out)
    total = sum(video_info(c)["duration_s"] for c in clips)
    log(f"{len(clips)} ta klip {time.time() - t0:.2f} s da ulandi. "
        f"Kliplar yig'indisi {total:.2f} s, merged.mp4 = {video_info(out)['duration_s']} s")
    return out, clips


def task13():
    """Sahna almashinuvini aniqlash (Shot Boundary Detection)"""
    merged = OUT_DIR / "merged.mp4"
    if not merged.exists():
        task14()                                           # bir nechta klip ulangan test video
    cap = cv2.VideoCapture(str(merged))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    prev, cuts, idx = None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        if prev is not None:
            corr = cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL)
            if corr < 0.65:
                cuts.append({"frame": idx, "time_s": round(idx / fps, 3),
                             "correlation": round(float(corr), 4)})
        prev = hist
        idx += 1
    cap.release()
    save_json(OUT_DIR / "scene_cuts.json",
              {"video": merged.name, "fps": fps, "threshold": 0.65, "cuts": cuts})
    log(f"Topilgan sahna almashinuvlari: {[c['frame'] for c in cuts]}")
    log("Eslatma: bitta videoning qismlaridan ulangan bo'lsa (ranglar o'xshash), "
        "kesishlar topilmasligi mumkin — ./Video/ ga 2-3 xil video joylang.")


def _find_font():
    for pat in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(pat).is_file():
            return pat
    for root in ("/usr/share/fonts", "/usr/local/share/fonts"):
        if Path(root).is_dir():
            for f in Path(root).rglob("*.ttf"):
                return str(f)
    return None


def task15():
    """Videoga dinamik vaqt tamg'asi (Timecode) va suv belgisi qo'shish"""
    src = get_video(STREET)
    logo = np.zeros((48, 150, 4), np.uint8)                       # shaffof fonli PNG logotip
    cv2.rectangle(logo, (0, 0), (149, 47), (180, 90, 0, 200), -1)
    cv2.putText(logo, "TASK_VIDEO", (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT_DIR / "logo.png"), logo)
    font = _find_font()
    # fontfile yo'li ham Output_Video ichiga nusxalanadi — Windows'dagi "C:" muammosidan qochish
    font_opt = ""
    if font:
        import shutil
        shutil.copy(font, OUT_DIR / "_font.ttf")
        font_opt = "fontfile=_font.ttf:"
    fc = ("[0:v][1:v]overlay=W-w-15:15,"
          f"drawtext={font_opt}text='%{{pts\\:hms}}':x=w-tw-15:y=h-th-15:"
          "fontsize=28:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6[v]")
    ffmpeg("-i", src.resolve(), "-i", "logo.png", "-filter_complex", fc, "-map", "[v]",
           "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-an",
           "watermarked.mp4", cwd=OUT_DIR)
    (OUT_DIR / "_font.ttf").unlink(missing_ok=True)
    log(f"Saqlandi: {OUT_DIR / 'watermarked.mp4'} (logotip — yuqori o'ng, sekundomer — pastki o'ng)")


def task16():
    """Fonni ayirish (Background Subtraction — MOG2) bilan harakat niqobi"""
    src = get_video(STREET)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    size = (int(cap.get(3)), int(cap.get(4)))
    fgbg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw = OUT_DIR / "mog2_mask_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        mask = fgbg.apply(frame)
        mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]     # soyalarni (127) olib tashlash
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)          # shovqinni tozalash
        vw.write(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    cap.release(); vw.release()
    to_h264(raw, OUT_DIR / "mog2_mask.mp4", remove_src=True)
    log(f"Saqlandi: {OUT_DIR / 'mog2_mask.mp4'}")


class VideoStream:
    """Kontekst menejer: `with VideoStream(path) as vs: for frame in vs.frames(): ...`"""

    def __init__(self, video_path, resize=(1280, 720)):
        self.path, self.resize, self.cap = str(video_path), resize, None

    def __enter__(self):
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise IOError(f"Video ochilmadi: {self.path}")
        return self

    def __exit__(self, *exc):
        self.cap.release()
        return False

    def frames(self, limit=None):
        i = 0
        while limit is None or i < limit:
            ok, frame = self.cap.read()
            if not ok:
                break
            if self.resize:
                frame = cv2.resize(frame, self.resize)
            yield i, frame                                  # xotirada faqat BITTA kadr turadi
            i += 1


def stream_frames(video_path, resize=(1280, 720), limit=None):
    """Kadrlarni birma-bir beruvchi generator funksiya."""
    with VideoStream(video_path, resize) as vs:
        yield from vs.frames(limit)


def task17():
    """Xotirani tejash uchun Python Generator (yield) asosida oqimli video o'quvchi"""
    src = get_video(STREET)
    limit = 120                                             # ro'yxat usuli RAMni to'ldirmasligi uchun

    tracemalloc.start()
    frames = [f for _, f in stream_frames(src, limit=limit)]        # 1) hammasini ro'yxatga
    s1 = sum(float(f.mean()) for f in frames)
    _, peak_list = tracemalloc.get_traced_memory()
    n = len(frames)
    del frames
    tracemalloc.stop()

    tracemalloc.start()
    s2 = 0.0
    for _, f in stream_frames(src, limit=limit):                     # 2) generator
        s2 += float(f.mean())
    _, peak_gen = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rows = [["list (hammasi RAMda)", n, f"{peak_list / 1e6:.1f}"],
            ["generator (yield)", n, f"{peak_gen / 1e6:.1f}"]]
    header = ["usul", "kadrlar", "maks_RAM_MB"]
    _table(header, rows)
    _write_csv(OUT_DIR / "memory_comparison.csv", header, rows)
    log(f"Natijalar bir xil: {abs(s1 - s2) < 1e-6}. Generator {peak_list / max(peak_gen, 1):.0f} "
        f"barobar kam xotira ishlatdi; 50 MB chegarasi: "
        + ("bajarildi" if peak_gen / 1e6 < 50 else "oshdi"))


def task18():
    """GPU apparat tezlatish (NVENC) va CPU (libx264) kodlash tezligini solishtirish"""
    src = get_video(STREET)
    frames = max(video_info(src)["total_frames"], 1)
    _, encoders, _ = run(["ffmpeg", "-hide_banner", "-encoders"])
    has = "h264_nvenc" in encoders
    log(f"h264_nvenc ffmpeg ro'yxatida: {'bor' if has else 'yo`q'}")
    rows = []
    dt = _timed_encode(src, OUT_DIR / "enc_cpu_x264.mp4", "-c:v", "libx264", "-preset", "medium",
                       "-pix_fmt", "yuv420p")
    rows.append(["CPU libx264", f"{dt:.2f}", f"{dt / frames * 1000:.2f}", f"{frames / dt:.1f}"])
    if has:
        try:
            dt = _timed_encode(src, OUT_DIR / "enc_gpu_nvenc.mp4", "-c:v", "h264_nvenc",
                               "-pix_fmt", "yuv420p")
            rows.append(["GPU h264_nvenc", f"{dt:.2f}", f"{dt / frames * 1000:.2f}",
                         f"{frames / dt:.1f}"])
        except RuntimeError:
            (OUT_DIR / "enc_gpu_nvenc.mp4").unlink(missing_ok=True)
            log("NVENC ishga tushmadi: NVIDIA GPU yo'q. Colab'da Runtime -> T4 GPU ni tanlang.")
    header = ["enkoder", "umumiy_s", "ms_kadr", "fps"]
    _table(header, rows)
    _write_csv(OUT_DIR / "nvenc_vs_cpu.csv", header, rows)


def task19():
    """Kadr tashlab o'tish (vid_stride=2, 3, 5) strategiyasining ta'siri"""
    from common import load_yolo
    src = get_video(STREET)
    rows = []
    for s in (1, 2, 3, 5):
        model = load_yolo("yolov8n.pt")                    # har safar toza tracker
        ids, n = set(), 0
        t0 = time.time()
        for r in model.track(source=str(src), vid_stride=s, stream=True, persist=True,
                             tracker="bytetrack.yaml", conf=0.30, verbose=False):
            n += 1
            if r.boxes.id is not None:
                ids.update(r.boxes.id.int().tolist())
        dt = time.time() - t0
        rows.append([s, n, f"{dt:.2f}", len(ids)])
    header = ["vid_stride", "qayta_ishlangan_kadr", "vaqt_s", "noyob_ID"]
    _table(header, rows)
    _write_csv(OUT_DIR / "vid_stride_analysis.csv", header, rows)
    log("Xulosa: stride oshsa vaqt kamayadi, lekin kadrlararo siljish kattalashib "
        "ID uzilishi/obyekt o'tkazib yuborilishi ko'payadi.")


def task20(target=(1280, 720), fps=25):
    """Batch FFmpeg Pipeline: papkadagi barcha videolarni avtomatik standartlashtirish"""
    import logging
    out_dir = OUT_DIR / "Standardized"
    out_dir.mkdir(exist_ok=True)
    lg = logging.getLogger("pipeline")
    lg.handlers.clear()
    lg.setLevel(logging.INFO)
    fh = logging.FileHandler(OUT_DIR / "pipeline.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    lg.addHandler(fh)
    lg.addHandler(logging.StreamHandler())
    vids = [p for p in VIDEO_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTS]
    lg.info(f"Topildi: {len(vids)} ta video. Standart: {target[0]}x{target[1]}, {fps} FPS, H.264")
    for v in vids:
        dst = out_dir / (v.stem + ".mp4")
        try:
            i = video_info(v)                                     # 1) avval ffprobe
        except Exception as e:
            lg.error(f"{v.name}: o'qib bo'lmadi ({e})")
            continue
        ok = (i["codec"] == "h264" and (i["width"], i["height"]) == target
              and abs(i["fps"] - fps) < 0.01 and i["pix_fmt"] == "yuv420p"
              and v.suffix.lower() == ".mp4")
        desc = f"{i['codec']} {i['width']}x{i['height']} {i['fps']}fps {i['pix_fmt']}"
        if ok:                                                    # 2) mos bo'lsa — faqat nusxa
            import shutil
            shutil.copy2(v, dst)
            lg.info(f"{v.name}: [{desc}] standartga mos -> nusxalandi")
            continue
        t0 = time.time()
        try:
            ffmpeg("-i", v, "-vf",
                   f"scale={target[0]}:{target[1]}:force_original_aspect_ratio=decrease,"
                   f"pad={target[0]}:{target[1]}:(ow-iw)/2:(oh-ih)/2,fps={fps}",
                   "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-movflags", "+faststart", dst)
            lg.info(f"{v.name}: [{desc}] -> konvertatsiya qilindi ({time.time() - t0:.1f} s)")
        except RuntimeError as e:
            lg.error(f"{v.name}: konvertatsiya xatosi: {str(e)[-200:]}")
    lg.info(f"Tayyor. Natijalar: {out_dir}")
    fh.close()
    lg.handlers.clear()


TASKS = {1: task01, 2: task02, 3: task03, 4: task04, 5: task05, 6: task06, 7: task07,
         8: task08, 9: task09, 10: task10, 11: task11, 12: task12, 13: task13, 14: task14,
         15: task15, 16: task16, 17: task17, 18: task18, 19: task19, 20: task20}

if __name__ == "__main__":
    run_tasks(TASKS, title="1-QISM: Video asoslari, FPS, kodeklar va FFmpeg (01-20)")
