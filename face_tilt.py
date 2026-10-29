"""Inclinaison « visible » du visage : distingue la tête qui regarde un TÉLÉPHONE de la tête qui TOMBE (sommeil / nodding).

Idée (celle de l'équipe) :
  - téléphone : les yeux regardent en bas, la tête s'incline PEU, presque tout le visage reste visible ;
  - nodding / endormissement : la tête s'incline BEAUCOUP : le front et les cheveux prennent une grande part de
    l'image, la bouche et le menton disparaissent.

Mesure (indépendante de solvePnP, donc valable aussi quand la pose est rejetée) : sur l'image du visage,
        ratio = distance(front -> bout du nez) / distance(bout du nez -> menton)
Visage de face le ratio vaut ~1,4 ; plus la tête s'incline vers le bas, plus le front prend de place et le menton
se rapproche du nez (simulé avec le modèle 3D de head_pose.py : 20° -> x1,3 ; 30° -> x1,5 ; 40° -> x1,8 ; 50° -> x2,2).
Le ratio est comparé à celui du CONDUCTEUR (médiane mesurée quand sa tête est droite), donc pas de réglage par personne.

    tilt = 0  : visage presque entier (téléphone possible)        <- ratio relatif <= lo
    tilt = 1  : front / cheveux dominants, bouche cachée          <- ratio relatif >= hi

Quand le visage disparaît complètement, tilt reste à sa dernière valeur pendant `hold_s` (puis 1.0 si la tête était
déjà inclinée : un visage perdu tête basse est un indice de sommeil, géré aussi par head_down_cause.py).
Sans dépendance : numpy seulement. Testable seul.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

FOREHEAD, NOSE, CHIN = 10, 1, 152


@dataclass
class FaceTiltConfig:
    lo: float = 1.45            # ratio relatif (par rapport au conducteur) où l'inclinaison commence à compter (~28°)
    hi: float = 2.10            # ratio relatif où le visage est « presque caché » (~48°)
    neutral_pitch_deg: float = 8.0   # la baseline n'est apprise que tête droite (|pitch| sous cette valeur)
    baseline_n: int = 150       # nombre d'échantillons de la baseline (médiane glissante)
    min_baseline_n: int = 15
    hold_s: float = 2.0         # visage perdu : on garde la dernière valeur ce temps


def face_ratio(px) -> float | None:
    """front->nez / nez->menton dans l'image ; None si un point manque ou si c'est dégénéré."""
    try:
        top = abs(float(px[NOSE][1]) - float(px[FOREHEAD][1]))
        bot = abs(float(px[CHIN][1]) - float(px[NOSE][1]))
    except (IndexError, TypeError, ValueError):
        return None
    if not (np.isfinite(top) and np.isfinite(bot)) or bot < 1.0 or top < 1.0:
        return None
    return top / bot


class FaceTilt:
    def __init__(self, config: FaceTiltConfig | None = None):
        self.cfg = config or FaceTiltConfig()
        self.reset()

    def reset(self) -> None:
        self._base: deque[float] = deque(maxlen=self.cfg.baseline_n)
        self._last = 0.0
        self._last_t: float | None = None

    @property
    def baseline(self) -> float | None:
        return float(np.median(self._base)) if len(self._base) >= self.cfg.min_baseline_n else None

    def update(self, t: float, face: bool, px, pitch_rel: float | None) -> float:
        """-> tilt 0..1. pitch_rel (degrés, > 0 = tête vers le bas) sert uniquement à apprendre la baseline."""
        c = self.cfg
        r = face_ratio(px) if (face and px is not None) else None
        if r is None:
            if self._last_t is not None and t - self._last_t <= c.hold_s:
                return self._last
            return self._last if self._last >= 0.5 else 0.0   # tête déjà très inclinée : on ne « rassure » pas
        if pitch_rel is not None and abs(pitch_rel) <= c.neutral_pitch_deg:
            self._base.append(r)
        base = self.baseline
        if base is None:
            return 0.0
        rel = r / base
        tilt = float(np.clip((rel - c.lo) / (c.hi - c.lo), 0.0, 1.0))
        self._last, self._last_t = tilt, t
        return tilt
