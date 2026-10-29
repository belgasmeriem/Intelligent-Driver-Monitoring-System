import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DEFAULTS = {
    "models": {"face": "models/face_landmarker.task", "hand": "models/hand_landmarker.task"},
    "quality": {"face_hold_s": 0.5, "min_face_ratio": 0.08, "max_face_ratio": 0.70,
                "dark_lum": 50, "very_dark_lum": 30},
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
    p = Path(path) if path else ROOT / "config" / "smoking.yaml"
    if p.exists():
        import yaml
        with open(p, "r", encoding="utf-8") as f:
            _merge(cfg, yaml.safe_load(f) or {})
    return cfg


def resolve(path_str):
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p