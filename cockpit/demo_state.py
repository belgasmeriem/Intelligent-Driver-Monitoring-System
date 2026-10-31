"""États factices pour développer et présenter SANS caméra (plan 7.7) : `python app_qt.py --fake`.

- `DemoStateService` a la même interface que `DetectionService` (signaux et commandes) : l'interface ne voit pas la
  différence. Il rejoue un scénario de 44 s en boucle qui passe par toutes les alertes du tableau 6.2.
- `fixed_state(name)` fabrique un état figé (une alerte à la fois) : sert aux tests et aux captures d'écran.
- `SyntheticFront` est une fausse webcam avant (visage stylisé animé) utilisée par `--demo` quand aucune caméra n'est
  branchée.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from .alert_mapping import BLINK, BLINK_NO_CONTROL
from .state import Alert, UiState
from .stats import StatsTracker

# BGR, tons bleus uniquement
_BG_TOP, _BG_BOTTOM = (60, 28, 8), (30, 16, 6)
_SHOULDER, _FACE, _FACE_EDGE = (120, 78, 34), (170, 128, 84), (210, 170, 110)


def _background(w: int, h: int) -> np.ndarray:
    top, bot = np.array(_BG_TOP, np.float32), np.array(_BG_BOTTOM, np.float32)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.repeat((top * (1 - t) + bot * t).astype(np.uint8), w, axis=1)


def draw_face(img: np.ndarray, pitch: float, closure: float, detections: bool = True) -> np.ndarray:
    """Visage stylisé : la tête s'incline avec `pitch` (degrés, > 0 = vers le bas), les paupières avec `closure` (0 à 1)."""
    h, w = img.shape[:2]
    cx, cy = w // 2, int(h * 0.44 + pitch * h * 0.006)
    s = h / 540.0
    cv2.ellipse(img, (cx, int(h * 1.02)), (int(250 * s), int(190 * s)), 0, 0, 360, _SHOULDER, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - int(34 * s), cy + int(100 * s)), (cx + int(34 * s), int(h * 0.80)), _FACE_EDGE, -1)
    ax = (int(105 * s), int((140 - pitch * 0.5) * s))
    cv2.ellipse(img, (cx, cy), ax, 0, 0, 360, _FACE, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), ax, 0, 0, 360, _FACE_EDGE, 2, cv2.LINE_AA)
    ey = cy - int(18 * s) + int(pitch * 0.35 * s)
    for dx in (-42, 42):
        ex = cx + int(dx * s)
        eh = max(1, int(13 * s * (1.0 - closure)))
        cv2.ellipse(img, (ex, ey), (int(20 * s), eh), 0, 0, 360, (255, 244, 232), -1, cv2.LINE_AA)
        if eh > 4:
            cv2.circle(img, (ex, ey + int(2 * s)), max(2, int(6 * s)), (160, 90, 20), -1, cv2.LINE_AA)
        cv2.line(img, (ex - int(24 * s), ey - int(20 * s)), (ex + int(24 * s), ey - int(20 * s)), _FACE_EDGE, max(1, int(3 * s)), cv2.LINE_AA)
    cv2.line(img, (cx - int(24 * s), cy + int(60 * s)), (cx + int(24 * s), cy + int(60 * s)), _FACE_EDGE, max(1, int(3 * s)), cv2.LINE_AA)
    if detections:                                   # « détections » : cadre du visage et points des yeux, en cyan
        cv2.rectangle(img, (cx - ax[0] - 8, cy - ax[1] - 8), (cx + ax[0] + 8, cy + ax[1] + 8), (255, 213, 56), 1, cv2.LINE_AA)
        for dx in (-42, 42):
            cv2.circle(img, (cx + int(dx * s), ey), int(24 * s), (255, 213, 56), 1, cv2.LINE_AA)
    return img


class SyntheticFront:
    """Fausse webcam avant pour `--demo` sans caméra. Même interface que main.FrameSource."""

    live = True

    def __init__(self, demo_script, width: int = 960, height: int = 540, fps: float = 30.0):
        self.script, self.w, self.h, self.fps = demo_script, width, height, fps
        self._bg = _background(width, height)
        self._t0 = time.monotonic()
        self._next = self._t0

    def read(self):
        now = time.monotonic()
        if now < self._next:                          # cadence de 30 images par seconde
            time.sleep(self._next - now)
        self._next = max(self._next + 1.0 / self.fps, time.monotonic())
        t = time.monotonic() - self._t0
        pitch, closure, _look = self.script.sample(t)
        return True, draw_face(self._bg.copy(), pitch, closure), t

    def release(self):
        pass


def synthetic_rear_view(w: int = 320, h: int = 180, hands_on: bool = True, t: float = 0.0) -> np.ndarray:
    """Vue arrière factice en bleu : volant + deux mains. Sert à --fake et aux captures."""
    img = _background(w, h).copy()
    cx, cy, rx, ry = w // 2, int(h * 0.55), int(w * 0.30), int(h * 0.32)
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (150, 100, 50), max(5, w // 40), cv2.LINE_AA)
    cv2.line(img, (cx - rx, cy), (cx + rx, cy), (120, 80, 40), max(3, w // 70), cv2.LINE_AA)
    cv2.line(img, (cx, cy), (cx, cy + ry), (120, 80, 40), max(3, w // 70), cv2.LINE_AA)
    bob = int(2 * np.sin(2 * np.pi * 0.7 * t))
    spots = ([(cx - rx, cy - int(ry * 0.25) + bob), (cx + rx, cy - int(ry * 0.25) - bob)] if hands_on
             else [(int(w * 0.16), int(h * 0.74) + bob), (int(w * 0.84), int(h * 0.74) - bob)])
    for sx, sy in spots:
        cv2.circle(img, (sx, sy), max(9, w // 28), (230, 190, 130) if hands_on else (255, 244, 232), -1, cv2.LINE_AA)
    zone = np.array([[cx + rx * np.cos(a), cy + ry * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)], np.int32)
    cv2.polylines(img, [zone], True, (255, 213, 56) if hands_on else (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------- états figés (tests, captures)
def _alert(code: str, msg: str, level: int, no_control: bool = False) -> Alert:
    return Alert(code=code, message=msg, level=level, blink_s=BLINK_NO_CONTROL if no_control else BLINK.get(level),
                 no_control=no_control)


FIXED = {
    "normal": None,
    "l1": _alert("hands_1", "HANDS OFF WHEEL!", 1),
    "l2": _alert("head_nodding", "HEAD NODDING!", 2),
    "l3": _alert("head_drop", "HEAD DROP - WAKE UP!", 3),
    "nocontrol": _alert("no_control", "NO CONTROL!", 3, True),
    "phone": _alert("extra_phone_call", "PHONE CALL!", 1),
    "drink": _alert("extra_drinking", "DRINKING!", 1),
    "smoke": _alert("extra_smoking", "SMOKING - PUT IT OUT!", 3),
    "long": _alert("drinking", "DRINKING - BOTH HANDS ON THE WHEEL! KEEP YOUR EYES ON THE ROAD AHEAD AT ALL TIMES!", 2),
}


def fixed_state(name: str = "normal", t: float = 0.0, with_stats: bool = True) -> UiState:
    alert = FIXED.get(name)
    s = UiState(
        t=t, front_frame=draw_face(_background(640, 360).copy(), 0.0, 0.05), rear_frame=synthetic_rear_view(hands_on=True),
        front_ok=True, rear_ok=True, rear_requested=True, fps=24.0, demo=True, face=True, driver_state="NORMAL",
        head_text="HEAD FORWARD", yaw=-3.0, pitch=4.0, ear=0.29, mar=0.31, yawn_count=2, gaze="FORWARD", hands_on=True,
        perclos=6.0, phone_state="ON", drink_state="ON", smoke_state="ON",
        fatigue=22.0, attention=94.0, sleep_risk=8.0, nods_60s=1, alert=alert, driver_name="Guest")
    if name == "l1":
        s.hands_on, s.hands_off_s, s.hands_level = False, 2.4, 1
        s.rear_frame = synthetic_rear_view(hands_on=False)
    elif name == "l2":
        s.head_status, s.head_text, s.pitch, s.nods_60s, s.fatigue = "HEAD_NODDING", "HEAD NODDING", 22.0, 2, 48.0
    elif name == "l3":
        s.head_status, s.head_text, s.pitch, s.cause, s.eyes_closed = "HEAD_DROP", "HEAD DROP", 34.0, "ASLEEP", True
        s.head_down_s, s.fatigue, s.sleep_risk, s.driver_state = 3.4, 71.0, 82.0, "DROWSY"
        s.head_drop, s.perclos, s.eyes_closed_s = True, 22.0, 2.1
    elif name == "nocontrol":
        s.head_status, s.head_text, s.pitch, s.cause, s.eyes_closed = "HEAD_DROP", "HEAD DROP", 35.0, "ASLEEP", True
        s.hands_on, s.hands_off_s, s.hands_level = False, 8.2, 3
        s.driver_state, s.fatigue, s.sleep_risk, s.head_down_s = "MICROSLEEP", 88.0, 95.0, 4.1
        s.sleep_posture, s.head_drop, s.no_control, s.perclos, s.eyes_closed_s = True, True, True, 38.0, 4.1
        s.rear_frame = synthetic_rear_view(hands_on=False)
    elif name == "phone":
        s.phone_level, s.phone_subtype, s.phone_s, s.attention, s.gaze_away = 1, "call", 6.0, 70.0, False
    elif name == "drink":
        s.drink_level, s.drink_s, s.drink_count = 1, 3.0, 2
    elif name == "smoke":
        s.smoke_level, s.smoke_s, s.smoke_puffs, s.hands_on, s.hands_level, s.hands_off_s = 2, 8.0, 4, False, 1, 2.0
        s.rear_frame = synthetic_rear_view(hands_on=False)
    elif name == "rearlost":
        s.rear_ok, s.rear_lost, s.rear_frame, s.hands_on = False, True, None, None
    elif name == "calibrating":
        s.calibrating, s.calib_message, s.calib_progress = True, "CALIBRATING - LOOK STRAIGHT AHEAD", 0.4
    if with_stats:
        st = StatsTracker()
        for i in range(120):
            st.update(UiState(face=True, alert=(FIXED["l1"] if 30 < i < 36 else FIXED["l2"] if 70 < i < 76 else
                                                FIXED["l3"] if 100 < i < 104 else None),
                              fatigue=10 + i * 0.4, driver_state="DROWSY" if 100 < i < 106 else "NORMAL",
                              hands_level=1 if 30 < i < 36 else 0, nods_60s=1 if 70 < i < 80 else 0,
                              head_status="HEAD_DOWN" if 100 < i < 104 else "OK", yawn_count=1 if i > 50 else 0), float(i))
        s.stats = st.snapshot()
    return s


# ----------------------------------------------------------------------------- service factice
class DemoStateService(QObject):
    """Même interface que DetectionService, sans caméra ni détection. Scénario de 44 s en boucle."""

    state_ready = Signal(object)
    fatal = Signal(str)
    zone_needed = Signal()

    # (début, fin, scénario)
    SCRIPT = [(0, 3, "normal"), (3, 7, "l1"), (7, 10, "l2"), (10, 13, "l3"), (13, 17, "nocontrol"),
              (17, 21, "rearlost"), (21, 26, "calibrating"), (26, 29, "phone"), (29, 32, "drink"), (32, 35, "smoke"),
              (35, 38, "l2"), (38, 44, "normal")]

    def __init__(self, hz: int = 12, parent=None):
        super().__init__(parent)
        self._t0 = time.monotonic()
        self._sound, self._rear_visible, self._name = True, True, "Guest"
        self._stats = StatsTracker()
        self._timer = QTimer(self)
        self._timer.setInterval(int(1000 / hz))
        self._timer.timeout.connect(self._tick)

    def start(self):
        self._timer.start()

    def stop(self):
        self._timer.stop()

    def wait(self, *_a):
        return True

    # commandes
    def set_sound(self, on): self._sound = on
    def set_rear_visible(self, v): self._rear_visible = v
    def set_driver_name(self, n): self._name = n or "Guest"
    def recalibrate(self): pass
    def rear_snapshot(self): return synthetic_rear_view(640, 360, True, 0.0)
    def apply_zone(self, polygon, size): print("[fake] zone", len(polygon), "points", size)

    def _tick(self):
        t = time.monotonic() - self._t0
        tt = t % 44.0
        name = next(n for a, b, n in self.SCRIPT if a <= tt < b)
        s = fixed_state(name, t, with_stats=False)
        s.front_frame = draw_face(_background(640, 360).copy(), float(s.pitch or 0.0), 0.85 if s.eyes_closed else 0.05)
        if s.rear_frame is not None:
            s.rear_frame = synthetic_rear_view(hands_on=bool(s.hands_on), t=t)
        s.sound_enabled, s.rear_visible, s.driver_name = self._sound, self._rear_visible, self._name
        s.fps = 24.0 + 2.0 * np.sin(t)
        self._stats.update(s, t)
        s.stats = self._stats.snapshot()
        self.state_ready.emit(s)