"""Détecteur de mains YOLOv8, entraîné avec training/train_hands_yolo.py (voie de secours à MediaPipe)."""
from __future__ import annotations

import numpy as np

from dms.perception.hand_types import HandObservation
from dms.perception.hands import resolve


def observation_from_box(box_xyxy, score: float, grid: int = 5) -> HandObservation:
    """Transforme une boîte en main : centre de la boîte et grille de points à l'intérieur."""
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    xs = np.linspace(x1, x2, grid)
    ys = np.linspace(y1, y2, grid)
    pts = np.array([[x, y] for y in ys for x in xs])
    return HandObservation(points=pts, palm_center=((x1 + x2) / 2, (y1 + y2) / 2),
                           score=float(score), label="any", box=(x1, y1, x2, y2))


class YoloHands:
    """detect() attend une image BGR non retournée."""

    def __init__(self, weights: str = "weights/hands_yolov8n.pt", conf: float = 0.35,
                 imgsz: int = 640, max_hands: int = 2, device: str | None = None):
        from ultralytics import YOLO

        path = resolve(weights)
        if not path.is_file():
            raise FileNotFoundError(
                f"Poids introuvables : {path}\nEntraînez le détecteur (training/train_hands_yolo.py) "
                "ou utilisez backend: mediapipe dans config/hands_off.yaml.")
        self._model = YOLO(str(path))
        self._conf, self._imgsz, self._max, self._device = conf, imgsz, max_hands, device

    def detect(self, frame_bgr: np.ndarray, t_ms: int) -> list[HandObservation]:
        kwargs = {"conf": self._conf, "imgsz": self._imgsz, "verbose": False}
        if self._device:
            kwargs["device"] = self._device
        res = self._model.predict(frame_bgr, **kwargs)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        order = np.argsort(-scores)[: self._max]
        return [observation_from_box(boxes[i], scores[i]) for i in order]
