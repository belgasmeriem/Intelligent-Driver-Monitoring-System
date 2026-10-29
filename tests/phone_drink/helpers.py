"""Scènes synthétiques : visage de face 200 px de large, mains et objets placés à la main."""
import numpy as np

from dms_pd.config import load_config
from dms_pd.geometry import FaceGeometry, hand_from_points
from dms_pd.objects import Detection
from dms_pd.pipeline import PhoneDrinkMonitor

FPS = 30.0


def face(pitch=0.0, yaw=0.0, jaw=0.0, found=True):
    if not found:
        return FaceGeometry(found=False)
    return FaceGeometry(found=True, center=(320, 240), width=200.0, bbox=(220, 120, 420, 360),
                        mouth=(320, 300), ear_a=(220, 240), ear_b=(420, 240),
                        pitch=pitch, yaw=yaw, jaw_open=jaw)


def hand_at(cx, cy, r=25):
    rng = np.random.default_rng(0)
    pts = np.column_stack([cx + rng.uniform(-r, r, 21), cy + rng.uniform(-r, r, 21)])
    pts[0] = (cx, cy + r)   # poignet
    return hand_from_points(pts)


def phone_at(cx, cy, conf=0.7, w=70, h=130):
    return Detection("phone", "cell phone", conf, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))


def bottle_at(cx, cy, conf=0.7, w=60, h=140):
    return Detection("container", "bottle", conf, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))


def make_monitor(calibrated=True, **over):
    cfg = load_config()
    for k, v in over.items():
        cfg[k.split(".")[0]][k.split(".")[1]] = v
    m = PhoneDrinkMonitor(cfg, calibrate=False)
    if calibrated:
        m.calib.neutral_pitch, m.calib.neutral_yaw = 0.0, 0.0
        m.calib.down_sign = 1
        m.calib.phase = "done"
    return m


def run(m, seconds, t0, **scene):
    """Rejoue une scène constante pendant `seconds` ; retourne (dernier résultat, tous les événements)."""
    evs, res = [], None
    n = int(round(seconds * FPS))
    for i in range(n):
        t = t0 + i / FPS
        res = m.process_features(
            t, scene.get("face", face()), scene.get("hands", []), scene.get("dets", []),
            scene.get("lum", 120.0), 640)
        evs += res.events
    return res, evs, t0 + n / FPS
