# -*- coding: utf-8 -*-
"""
Universal_Detector_Speed_Engine — qo'llanmadagi (Kod 2.1 va Kod A.1) funksiyalar:

    from Solutions.Universal_Detector_Speed_Engine import run_highway_speed_benchmark, analyze_any_video

Kurs arxivida bu modul yo'q edi (Main.ipynb uning o'rniga soxta natija qaytaruvchi
"fallback" yaratardi). Bu yerda u Scripts/optika2_tracking.py dagi haqiqiy hisob-kitobga
ulangan: MOG2 detektor + SORT + BEV gomografiya + metrik Kalman.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "Scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "Scripts"))

CALIBRATED_NAME = "calibrated_highway.mp4"


def run_highway_speed_benchmark(save_visuals=True):
    """
    Kalibrlangan avtomagistral sinovi (haqiqiy tezliklar 36, 54, 72 km/soat).
    Qaytaradi: {"gt_speeds_kmh", "measured_tracks": [{track_id, median_kf_kmh, std_kf_kmh,
    std_raw_kmh, ...}], "overall_mae_kmh"}.  save_visuals=True -> Output_Optika/t2_17_benchmark.mp4
    """
    from optika2_tracking import highway_benchmark
    return highway_benchmark(save=save_visuals)


def make_calibrated_video():
    """Kalibrlangan sinov videosini (annotatsiyasiz) Uploads/ ga yozadi va yo'lini qaytaradi."""
    from optika2_tracking import highway_benchmark
    from optika_common import UP
    path = UP / CALIBRATED_NAME
    if not path.is_file():
        highway_benchmark(save=False, raw_path=path)
    return str(path)


def analyze_any_video(video_path, max_frames=120, out_video_name="interactive_speed_out.mp4"):
    """
    Istalgan videoni tahlil qiladi: barcha harakatlanuvchi obyektlar, ID va tezlik (km/soat).
    Kalibrlangan sinov videosi berilsa — aniq kalibrlash va haqiqiy tezliklar bilan taqqoslanadi;
    boshqa videolarda yo'l o'lchami TAXMINIY (8 m x 30 m) olinadi, natija ham taxminiy.
    Annotatsiyali video: Output_Optika/<out_video_name>
    """
    from optika2_tracking import highway_benchmark, speed_video
    p = Path(video_path)
    if p.name == CALIBRATED_NAME:
        s = highway_benchmark(save=True)
        return {"mode": "calibrated", "gt_speeds_kmh": s["gt_speeds_kmh"],
                "measured_kmh": [t["median_kf_kmh"] for t in s["measured_tracks"]],
                "overall_mae_kmh": s["overall_mae_kmh"], "video": "Output_Optika/t2_17_benchmark.mp4"}
    r = speed_video(p, out_video_name, frame_limit=max_frames)
    return {"mode": "taxminiy kalibrlash", "processed_frames": r["kadrlar"],
            "tracks": len(r["mediana_tezlik_kmh"]), "median_speed_kmh": r["mediana_tezlik_kmh"],
            "video": f"Output_Optika/{out_video_name}"}
