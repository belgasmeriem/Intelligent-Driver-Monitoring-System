"""Caméra ARRIÈRE + détection « mains hors du volant », branchées sur le moniteur de la caméra AVANT.

    caméra avant  (grande)  : visage, yeux, tête      -> main.py (DriverMonitor)
    caméra arrière (petite) : volant et mains         -> ce fichier (WheelMonitor)

La logique des mains vient du projet hands_off (src/dms/...) et n'a pas été modifiée : zone du volant dessinée à la
souris, suivi du contact, niveaux 1 / 2 / 3 (2 s, 4 s, 7 s, voir config/hands_off.yaml). Ce fichier ne fait que
la relier à main.py : lecture de la deuxième caméra sans bloquer la première, création du détecteur, dessin.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dms.calibration.wheel_zone import WheelZone, calibrate_interactively  # noqa: E402
from dms.core.config import load as load_config  # noqa: E402
from dms.core.types import ChannelValue  # noqa: E402
from dms.events.distraction.hands_off.detector import HandsOffDetector  # noqa: E402
from dms.events.distraction.hands_off.signals import WheelContactTracker  # noqa: E402

# Messages à l'écran (même langue que le reste de l'interface). Les originaux français du projet hands_off :
# « Remets les mains sur le volant » / « Reprends le volant ! » / « Reprends le volant maintenant ! »
HANDS_MESSAGES = {
    1: ("HANDS OFF WHEEL", "Put your hands back on the wheel"),
    2: ("TAKE THE WHEEL!", "Hands off the wheel - take it back"),
    3: ("TAKE THE WHEEL NOW!", "Hands off the wheel for too long"),
}
# Couleurs BGR : mêmes teintes que ui.py (orange, orange foncé, rouge)
LEVEL_COLORS = {0: (0, 200, 0), 1: (0, 165, 255), 2: (0, 110, 255), 3: (0, 0, 255)}


# ==========================================
# CAMÉRA ARRIÈRE
# ==========================================
class RearSource:
    """Deuxième caméra (ou vidéo). Une caméra réelle est lue dans un thread à part : sinon deux `read()` bloquants
    à la suite diviseraient le FPS de la caméra avant. `poll()` ne bloque jamais.

    poll(now) -> (image BGR ou None, nouvelle_image: bool, perdue: bool)
    `perdue` = aucune image depuis `lost_after_s` secondes (câble débranché, application Iriun fermée...).
    """

    def __init__(self, camera: int | None = None, video: str | None = None, width: int = 640, height: int = 480,
                 no_dshow: bool = False, lost_after_s: float = 1.5):
        self.live = video is None
        self.lost_after_s = lost_after_s
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._seen = 0
        self._last_ok = time.monotonic()
        self._stop = False
        self._thread = None
        self._fps = 30.0
        self._idx = 0
        self._t0: float | None = None
        if self.live:
            if camera is None:
                raise RuntimeError("Caméra arrière : numéro manquant")
            if os.name == "nt" and hasattr(cv2, "CAP_DSHOW") and not no_dshow:
                self._cap = cv2.VideoCapture(int(camera), cv2.CAP_DSHOW)   # DirectShow : plus fiable avec 2 caméras
                if not self._cap.isOpened():
                    self._cap = cv2.VideoCapture(int(camera))
            else:
                self._cap = cv2.VideoCapture(int(camera))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if not self._cap.isOpened():
                raise RuntimeError(f"Impossible d'ouvrir la caméra arrière {camera}")
            self._thread = threading.Thread(target=self._reader, name="adas-rear-cam", daemon=True)
            self._thread.start()
        else:
            self._cap = cv2.VideoCapture(video)
            if not self._cap.isOpened():
                raise RuntimeError(f"Impossible d'ouvrir la vidéo arrière : {video}")
            self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0

    def _reader(self) -> None:
        fails = 0
        while not self._stop:
            ok, frame = self._cap.read()
            if not ok:
                fails += 1
                time.sleep(0.05 if fails < 40 else 0.5)
                continue
            fails = 0
            with self._lock:
                self._frame, self._seq, self._last_ok = frame, self._seq + 1, time.monotonic()

    def poll(self, now: float):
        if not self.live:                      # vidéo : suit l'horloge de la caméra avant, et recommence à la fin
            if self._t0 is None:
                self._t0 = now
            while self._idx / self._fps <= now - self._t0:
                ok, frame = self._cap.read()
                if not ok:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self._cap.read()
                    if not ok:
                        break
                self._frame, self._seq = frame, self._seq + 1
                self._idx += 1
            self._last_ok = time.monotonic()
        with self._lock:
            frame, seq, last_ok = self._frame, self._seq, self._last_ok
        fresh = seq != self._seen
        self._seen = seq
        lost = frame is None or (time.monotonic() - last_ok) > self.lost_after_s
        return frame, fresh, lost

    def wait_first(self, timeout_s: float = 4.0):
        """Attend la première image (une caméra met quelques instants à démarrer). Sert à la calibration."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            frame, _, lost = self.poll(0.0)
            if frame is not None and not lost:
                return frame.copy()
            time.sleep(0.05)
        return None

    def release(self) -> None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._cap.release()


# ==========================================
# MAINS HORS DU VOLANT
# ==========================================
def build_hands_detector(cfg: dict, backend: str | None = None):
    """MediaPipe (par défaut, sans entraînement) ou YOLO (après entraînement, voir training/)."""
    backend = backend or cfg["detection"]["backend"]
    if backend == "yolo":
        from dms.perception.hands_yolo import YoloHands
        return YoloHands(**cfg["detection"]["yolo"])
    from dms.perception.hands import MediaPipeHands
    return MediaPipeHands(**cfg["detection"]["mediapipe"])


def zone_file(cfg: dict, override: str | None = None) -> Path:
    p = Path(override or cfg["zone"]["file"])
    return p if p.is_absolute() else ROOT / p


def ensure_zone(frame, path: Path, force: bool = False, interactive: bool = True) -> WheelZone | None:
    """Charge la zone du volant, ou la fait dessiner à la souris sur l'image de la caméra arrière."""
    h, w = frame.shape[:2]
    if path.is_file() and not force:
        zone = WheelZone.load(path)
        return zone if zone.image_size == (w, h) else zone.scaled(w, h)
    if not interactive:
        return None
    zone = calibrate_interactively(frame)
    if zone is not None:
        zone.save(path)
        print(f"Zone du volant enregistrée : {path}")
    return zone


class WheelMonitor:
    """Reçoit les images de la caméra arrière, produit : mains sur le volant ou non, durée, niveau d'alerte 0 à 3."""

    def __init__(self, cfg: dict, zone: WheelZone, hands_detector=None, zone_path: Path | None = None):
        self.cfg = cfg
        self.zone = zone
        self.zone_path = zone_path
        self.hands_det = hands_detector
        self.tracker = WheelContactTracker.from_config(zone, cfg)
        self.detector = HandsOffDetector.from_config(cfg)
        self.min_hands_on = cfg["contact"]["min_hands_on"]
        self.channels: dict | None = None
        self.hands: list = []
        self.flags: list[bool] = []
        self.on_wheel = True        # inconnu = on ne dit rien
        self.rear_ok = True
        self.last_event = None

    # ------------------------------------------------------------------ état
    @property
    def level(self) -> int:
        """Niveau d'alerte 0 à 3. Toujours 0 tant qu'une main est sur le volant (comme dans hands_off)."""
        return 0 if (self.on_wheel or not self.rear_ok) else self.detector.level

    @property
    def off_s(self) -> float:
        return self.detector.off_duration_s

    def set_zone(self, zone: WheelZone) -> None:
        self.zone = zone
        self.tracker = WheelContactTracker.from_config(zone, self.cfg)
        self.detector.reset()
        if self.zone_path is not None:
            zone.save(self.zone_path)

    # ------------------------------------------------------------------ une image
    def update(self, frame, t_ms: int, fresh: bool, lost: bool, forced_on: bool | None = None):
        """Renvoie un EventRecord quand une période « hors volant » vient de se terminer (sinon None).

        forced_on : utilisé par --demo, impose « mains sur le volant » ou non sans détecter de vraies mains.
        """
        if lost and forced_on is None:
            if self.rear_ok:                       # la caméra vient de disparaître : on oublie l'état, aucune alerte
                self.detector.reset()
                self.tracker.reset()
            self.rear_ok, self.on_wheel, self.hands, self.flags = False, True, [], []
            return None
        self.rear_ok = True
        if forced_on is not None:
            self.channels = {"hands_on_wheel": ChannelValue(1.0 if forced_on else 0.0, 0.9),
                             "hands_detected": ChannelValue(1.0 if forced_on else 0.0, 0.9)}
            self.hands, self.flags = [], [forced_on, forced_on]
        elif fresh and frame is not None and self.hands_det is not None:
            self.hands = self.hands_det.detect(frame, int(t_ms))
            self.channels = self.tracker.update(self.hands, int(t_ms))
            self.flags = list(self.tracker.last_flags)
        if self.channels is None:
            return None
        self.on_wheel = self.channels["hands_on_wheel"].value >= self.min_hands_on
        event = self.detector.update(self.channels, int(t_ms))
        self.last_event = event or self.last_event
        return event

    def reset(self) -> None:
        self.detector.reset()
        self.tracker.reset()
        self.channels, self.hands, self.flags, self.on_wheel = None, [], [], True

    # ------------------------------------------------------------------ dessin sur l'image arrière
    def annotate(self, frame, demo_hands: bool = False):
        """Trace la zone du volant et les mains sur une COPIE de l'image arrière."""
        view = frame.copy()
        color = LEVEL_COLORS[self.level] if not self.on_wheel else LEVEL_COLORS[0]
        th = max(2, view.shape[1] // 320)
        cv2.polylines(view, [self.zone.polygon.astype(np.int32)], True, color, th)
        for hand, on in zip(self.hands, self.flags):
            c = (0, 200, 0) if on else (0, 120, 255)
            if hand.box is not None:
                x1, y1, x2, y2 = (int(v) for v in hand.box)
                cv2.rectangle(view, (x1, y1), (x2, y2), c, th)
            else:
                for p in hand.points:
                    cv2.circle(view, (int(p[0]), int(p[1])), th, c, -1)
            cv2.circle(view, (int(hand.palm_center[0]), int(hand.palm_center[1])), 3 * th, c, -1)
        return view

    def status_text(self) -> tuple[str, tuple[int, int, int]]:
        if not self.rear_ok:
            return "REAR CAM LOST", (200, 200, 200)
        if self.on_wheel:
            return "HANDS ON WHEEL", LEVEL_COLORS[0]
        lvl = self.level
        if lvl == 0:
            return f"HANDS OFF: {self.off_s:.1f}s", (0, 215, 255)
        return f"LEVEL {lvl} - OFF {self.off_s:.1f}s", LEVEL_COLORS[lvl]


# ==========================================
# SCÈNE SYNTHÉTIQUE POUR --demo (aucune caméra arrière nécessaire)
# ==========================================
def demo_zone(w: int = 640, h: int = 360) -> WheelZone:
    """Anneau du volant vu de l'arrière (ellipse) : zone utilisée par la démo."""
    cx, cy, rx, ry = w / 2, h * 0.55, w * 0.34, h * 0.36
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    return WheelZone(np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], axis=1), (w, h))


def synthetic_rear(w: int, h: int, on_wheel: bool, t: float) -> np.ndarray:
    """Image arrière fabriquée : volant + deux mains (sur le volant, ou posées sur les genoux)."""
    img = np.full((h, w, 3), (48, 44, 40), np.uint8)
    cv2.rectangle(img, (0, int(h * 0.80)), (w, h), (38, 36, 34), -1)               # tableau de bord / genoux
    cx, cy, rx, ry = int(w / 2), int(h * 0.55), int(w * 0.30), int(h * 0.32)
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (95, 95, 100), max(6, w // 40))   # jante
    cv2.line(img, (cx - rx, cy), (cx + rx, cy), (80, 80, 85), max(4, w // 70))        # branches
    cv2.line(img, (cx, cy), (cx, cy + ry), (80, 80, 85), max(4, w // 70))
    skin = (120, 150, 205)
    bob = int(3 * np.sin(2 * np.pi * 0.7 * t))
    if on_wheel:
        spots = [(cx - rx, cy - int(ry * 0.25) + bob), (cx + rx, cy - int(ry * 0.25) - bob)]
    else:
        spots = [(int(w * 0.16), int(h * 0.74) + bob), (int(w * 0.84), int(h * 0.74) - bob)]
    for sx, sy in spots:
        cv2.circle(img, (sx, sy), max(10, w // 28), skin, -1)
        cv2.circle(img, (sx, sy), max(10, w // 28), (60, 80, 120), 2)
    return img