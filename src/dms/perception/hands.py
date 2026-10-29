"""Hand Landmarker (MediaPipe Tasks) : 21 points par main, en pixels.

Utilise l'API Tasks de MediaPipe (l'ancienne API mp.solutions n'existe plus dans les versions récentes).
Le modèle hand_landmarker.task est téléchargé au premier lancement dans weights/.
"""
from __future__ import annotations

import hashlib
import time
import urllib.request
from pathlib import Path

import numpy as np

from dms.perception.hand_types import HandObservation

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
PALM_IDS = (0, 5, 9, 13, 17)  # poignet et base des quatre doigts


def resolve(path: str | Path) -> Path:
    """Chemin relatif à la racine du dépôt."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def ensure_model(path: str | Path) -> Path:
    """Renvoie le chemin du modèle, en le téléchargeant s'il est absent."""
    p = resolve(path)
    if p.is_file():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    for attempt in range(3):                      # réseau parfois instable (échecs DNS ponctuels)
        try:
            urllib.request.urlretrieve(MODEL_URL, p)
            last_exc = None
            break
        except Exception as exc:  # réseau coupé, proxy, etc.
            last_exc = exc
            if p.exists():
                p.unlink()
            time.sleep(2 * (attempt + 1))
    if last_exc is not None:
        exc = last_exc
        raise RuntimeError(
            f"Téléchargement impossible ({exc}). Téléchargez le fichier à la main :\n"
            f"  {MODEL_URL}\net placez-le ici : {p}"
        ) from exc
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        print(f"[avertissement] empreinte inattendue pour {p.name} : {digest}")
    return p


def observation_from_landmarks(norm_xy: np.ndarray, width: int, height: int,
                               score: float = 1.0, label: str = "any") -> HandObservation:
    """Convertit 21 points normalisés (0..1) en pixels. Fonction pure, testable sans MediaPipe."""
    pts = np.asarray(norm_xy, dtype=float).reshape(-1, 2) * np.array([width, height], dtype=float)
    palm = pts[list(PALM_IDS)].mean(axis=0)
    return HandObservation(points=pts, palm_center=(float(palm[0]), float(palm[1])),
                           score=float(score), label=label)


class MediaPipeHands:
    """Détecteur de mains MediaPipe. detect() attend une image BGR non retournée."""

    def __init__(self, model_path: str = "weights/hand_landmarker.task", num_hands: int = 2,
                 min_detection_confidence: float = 0.5, min_presence_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, t_ms: int) -> list[HandObservation]:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(t_ms), self._last_ts + 1)  # MediaPipe exige des horodatages strictement croissants
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        hands = []
        for i, lms in enumerate(result.hand_landmarks):
            xy = np.array([[lm.x, lm.y] for lm in lms])
            cat = result.handedness[i][0] if result.handedness else None
            hands.append(observation_from_landmarks(
                xy, w, h, score=cat.score if cat else 1.0, label=cat.category_name if cat else "any"))
        return hands

    def close(self) -> None:
        self._landmarker.close()
