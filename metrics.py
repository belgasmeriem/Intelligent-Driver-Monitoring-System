"""Mesures calculées à partir des points MediaPipe (EAR, MAR, regard, PERCLOS).

Même logique que le projet d'origine ; deux corrections :
  * regard : l'iris est mesuré par rapport aux COINS DE L'ŒIL (et non par rapport à l'image entière,
    ce qui faisait dépendre le "regard" de la position du visage dans la caméra) ;
  * PERCLOS : calculé sur une fenêtre glissante de 60 s (et non cumulé depuis le lancement).
"""
from __future__ import annotations

from collections import deque

import numpy as np

# Yeux (6 points chacun : coin, 2 points haut, coin, 2 points bas)
LEFT_EYE = [33, 160, 158, 133, 153, 144]     # œil situé à GAUCHE de l'image
RIGHT_EYE = [362, 385, 387, 263, 373, 380]   # œil situé à DROITE de l'image

# Iris (centre + 4 points du contour)
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

# Bouche
UPPER_LIP = 13
LOWER_LIP = 14
LEFT_MOUTH = 78
RIGHT_MOUTH = 308
MOUTH_OUTLINE = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]


def distance(p1, p2) -> float:
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def compute_ear(eye) -> float:
    a = distance(eye[1], eye[5])
    b = distance(eye[2], eye[4])
    c = distance(eye[0], eye[3])
    return (a + b) / (2 * c) if c != 0 else 0.0


def compute_mar(landmarks) -> float:
    upper = np.array([landmarks[UPPER_LIP].x, landmarks[UPPER_LIP].y])
    lower = np.array([landmarks[LOWER_LIP].x, landmarks[LOWER_LIP].y])
    left = np.array([landmarks[LEFT_MOUTH].x, landmarks[LEFT_MOUTH].y])
    right = np.array([landmarks[RIGHT_MOUTH].x, landmarks[RIGHT_MOUTH].y])
    vertical = np.linalg.norm(upper - lower)
    horizontal = np.linalg.norm(left - right)
    return float(vertical / horizontal) if horizontal != 0 else 0.0


def iris_center(landmarks, indices, w, h):
    pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in indices])
    return np.mean(pts, axis=0)


def get_blendshape_score(blendshapes, name: str) -> float:
    for item in blendshapes:
        if item.category_name == name:
            return item.score
    return 0.0


def _eye_ratio(landmarks, iris_idx, corner_a: int, corner_b: int) -> float:
    """Position de l'iris entre deux coins de l'œil : 0 = sur corner_a, 1 = sur corner_b."""
    xa, xb = landmarks[corner_a].x, landmarks[corner_b].x
    span = xb - xa
    if abs(span) < 1e-6:
        return 0.5
    ix = float(np.mean([landmarks[i].x for i in iris_idx]))
    return (ix - xa) / span


def gaze_ratio(landmarks) -> float:
    """Regard horizontal dans l'image : 0.5 = droit devant, < 0.5 = vers la GAUCHE de l'image,
    > 0.5 = vers la DROITE de l'image (l'image étant en miroir, c'est aussi la gauche / droite
    du conducteur telle qu'il la voit à l'écran). Moyenne des deux yeux.
    """
    left = _eye_ratio(landmarks, LEFT_IRIS, 33, 133)     # coin extérieur -> coin intérieur
    right = _eye_ratio(landmarks, RIGHT_IRIS, 362, 263)  # coin intérieur -> coin extérieur
    return 0.5 * (left + right)


def classify_gaze(ratio: float, left_below: float = 0.40, right_above: float = 0.60) -> str:
    if ratio < left_below:
        return "LOOKING LEFT"
    if ratio > right_above:
        return "LOOKING RIGHT"
    return "FORWARD"


class PerclosWindow:
    """PERCLOS = pourcentage d'images « yeux fermés » sur les `window_s` dernières secondes."""

    def __init__(self, window_s: float = 60.0):
        self.window_s = float(window_s)
        self._items: deque[tuple[float, bool]] = deque()
        self._closed = 0

    def add(self, t: float, closed: bool) -> None:
        self._items.append((t, bool(closed)))
        self._closed += int(closed)
        while self._items and t - self._items[0][0] > self.window_s:
            _, c = self._items.popleft()
            self._closed -= int(c)

    def reset(self) -> None:
        self._items.clear()
        self._closed = 0

    @property
    def value(self) -> float:
        return 100.0 * self._closed / len(self._items) if self._items else 0.0
