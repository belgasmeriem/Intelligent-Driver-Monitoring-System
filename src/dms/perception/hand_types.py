"""Format commun des mains détectées, quel que soit le détecteur (MediaPipe ou YOLO)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(eq=False)
class HandObservation:
    """Une main dans l'image courante, en pixels.

    points : tableau (N, 2). 21 points pour MediaPipe, une grille de points dans la boîte pour YOLO.
    palm_center : centre de la paume (x, y).
    score : confiance du détecteur, entre 0 et 1.
    label : "Left", "Right" ou "any" (YOLO ne distingue pas gauche et droite).
    box : (x1, y1, x2, y2) si le détecteur en fournit une.
    """
    points: np.ndarray
    palm_center: tuple[float, float]
    score: float
    label: str = "any"
    box: tuple[float, float, float, float] | None = None
