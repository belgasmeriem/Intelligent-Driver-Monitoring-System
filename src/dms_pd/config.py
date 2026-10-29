"""Chargement de config.yaml fusionné avec les valeurs par défaut."""
import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DEFAULTS = {
    "models": {"face": "models/face_landmarker.task", "hand": "models/hand_landmarker.task"},
    "yolo": {
        "weights": "yolov8n.pt", "imgsz": 640, "run_every_n": 3, "hold_s": 0.6,
        "device": "cpu", "trigger_on_hands": False,
        "conf": {"phone": 0.30, "bottle": 0.25, "cup": 0.25, "wine glass": 0.25},
        "container_hold_s": 0.8, "roi_enabled": True, "roi_trigger": 1.3, "roi_half": 1.1,
        "roi_conf": 0.15, "roi_imgsz": 480, "roi_always": False,
    },
    "quality": {"face_hold_s": 0.5, "min_face_ratio": 0.08, "max_face_ratio": 0.70,
                "dark_lum": 50, "very_dark_lum": 30},
    "calibration": {"neutral_s": 3.0, "down_s": 2.0, "min_delta_deg": 5.0, "default_down_sign": 1},
    "phone": {
        "overlap_min": 2, "ear_radius": 0.75, "ear_alone_conf": 0.45, "near_face": 1.8,
        "head_down_deg": 15.0, "head_turn_deg": 30.0, "hand_ear_radius": 0.8,
        "probable_enabled": True, "box_min_on_s": 0.5, "box_max_gap_s": 0.8,
        "probable_min_on_s": 2.5, "probable_max_gap_s": 0.8,
        "level1_s": 1.0, "level2_s": 2.0, "probable_max_level": 1,
    },
    "drink": {
        "mouth_radius": 1.1, "mouth_rect_w": 0.6, "mouth_rect_h": 0.5, "hand_mouth": 0.8,
        "head_back_deg": 8.0, "active_level": 1,
        "min_on_s": 0.35, "max_gap_s": 0.5, "min_event_s": 0.6,
        "prolonged_s": 3.0, "prolonged2_s": 6.0, "repeat_count": 3, "repeat_window_s": 60.0,
    },
}


def _merge(base, over):
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None):
    cfg = copy.deepcopy(DEFAULTS)
    p = Path(path) if path else ROOT / "config" / "phone_drink.yaml"
    if p.exists():
        import yaml
        with open(p, "r", encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    return cfg


def resolve(path_str):
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p