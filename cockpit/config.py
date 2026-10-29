"""Lecture de config/cockpit.yaml (valeurs par défaut intégrées si le fichier manque)."""
from __future__ import annotations

import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: dict = {
    "cameras": {"front": 0, "rear": 1},
    "publish_hz": 15,
    "frames": {"front_width": 640, "rear_width": 320},
    "layout": {"rear_stretch": 2, "front_stretch": 3, "camera_gap_px": 12, "camera_radius_px": 18,
               "video_fit": "smart", "max_crop": 0.25, "left_column_px": 330},
    "car": {"driver_side": "left",
            "head": [0.384, 0.58], "eyes": [0.384, 0.47], "hands": [0.384, 0.37]},
    "pill": {"max_width_ratio": 0.8, "height_px": 54, "min_font_px": 16, "max_font_px": 24},
    "stats": {"score_weights": {"drowsy": 0.5, "head_down": 0.3, "hands": 0.3, "distraction": 0.3,
                                "n1": 2.0, "n2": 5.0, "n3": 10.0, "microsleep": 8.0}},
}


def _merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load(path: str | Path | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    p = Path(path) if path else ROOT / "config" / "cockpit.yaml"
    if p.is_file():
        try:
            import yaml
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            _merge(cfg, data)
        except Exception as exc:                       # un YAML cassé ne doit pas empêcher de lancer l'application
            print(f"[cockpit] {p.name} illisible ({exc}) : valeurs par défaut")
    return cfg
