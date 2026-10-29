"""Score de 0 à 100 de l'axe mains hors du volant, selon la durée sans contact."""
from __future__ import annotations

import numpy as np


def score_from_duration(off_s: float, level_1_s: float = 2.0, level_2_s: float = 4.0,
                        level_3_s: float = 7.0) -> float:
    """0 avec contact, 35 au niveau 1, 70 au niveau 2, 100 au niveau 3, linéaire entre les deux."""
    return float(np.interp(off_s, [0.0, level_1_s, level_2_s, level_3_s], [0.0, 35.0, 70.0, 100.0]))
