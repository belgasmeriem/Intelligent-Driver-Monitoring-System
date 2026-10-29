"""Détection de la tête qui tombe (head drop) et des hochements (head nodding).

Entrée : le pitch RELATIF de la tête en degrés (pitch mesuré moins pitch neutre calibré),
positif quand la tête descend. Les durées se calculent sur l'horodatage en secondes,
jamais sur un nombre d'images, pour que les seuils restent valables quel que soit le FPS.

Règles (valeurs de départ INDICATIVES, reprises de config/thresholds.yaml du squelette DMS) :

    excursion   = la tête passe sous  +nod_deg  (15°)  et revient sous  nod_deg * exit_ratio
    hochement   = excursion qui dure entre nod_min_s (0,2 s) et nod_max_s (1,5 s)
    head drop   = excursion qui dure au moins head_down_s (3 s)
    nodding     = au moins nods_for_alert (2) hochements dans les nods_window_s (60 s)
    entre 1,5 s et 3 s : on ne conclut rien (coup d'œil au tableau de bord, par exemple)

Sans dépendance : ni OpenCV, ni MediaPipe. Le fichier peut donc se tester seul
(tests/test_logic.py) et se copier plus tard dans
src/dms/events/fatigue/head_drop/detector.py et scoring.py.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

OK = "OK"
NO_FACE = "NO_FACE"
HEAD_DOWN = "HEAD_DOWN"          # tête baissée, durée pas encore suffisante
HEAD_DROP = "HEAD_DROP"          # tête baissée au moins head_down_s : ALERTE
HEAD_NODDING = "HEAD_NODDING"    # hochements répétés : ALERTE


@dataclass
class HeadDropConfig:
    nod_deg: float = 15.0            # descente minimale pour parler d'excursion
    exit_ratio: float = 0.5          # hystérésis : la tête est « remontée » sous 50 % du seuil
    nod_min_s: float = 0.2           # en dessous : bruit de mesure
    nod_max_s: float = 1.5           # au dessus : ce n'est plus un hochement
    head_down_s: float = 3.0         # tête baissée de façon soutenue
    nods_for_alert: int = 2
    nods_window_s: float = 60.0
    alert_hold_s: float = 5.0        # l'alerte « nodding » reste affichée ce temps après le dernier hochement
    lost_down_max_s: float = 6.0     # visage perdu alors que la tête descendait : on suppose qu'elle reste basse


@dataclass
class HeadDropState:
    status: str = NO_FACE
    pitch_rel: float | None = None   # degrés, > 0 = tête vers le bas
    down_s: float = 0.0              # durée de l'excursion en cours
    nods_in_window: int = 0
    score: float = 0.0               # 0 à 100, indicatif
    face_lost_while_down: bool = False
    events: list[str] = field(default_factory=list)  # 'nod', 'head_drop', 'head_drop_end'

    @property
    def alert(self) -> bool:
        return self.status in (HEAD_DROP, HEAD_NODDING)


class HeadDropDetector:
    def __init__(self, config: HeadDropConfig | None = None):
        self.cfg = config or HeadDropConfig()
        self.reset()

    def reset(self) -> None:
        """Remise à zéro (changement de conducteur, nouvelle calibration)."""
        self._in_exc = False
        self._t0 = 0.0
        self._peak = 0.0
        self._drop_announced = False
        self._last_valid_t = None
        self._last_pitch = 0.0
        self._nods: deque[float] = deque()
        self._nod_alert_until = -1.0

    def update(self, t: float, pitch_rel: float | None) -> HeadDropState:
        """t en secondes (croissant). pitch_rel = None quand le visage ou la pose manquent."""
        c = self.cfg
        events: list[str] = []
        lost = pitch_rel is None

        if lost:
            can_hold = (
                self._in_exc
                and self._last_valid_t is not None
                and (t - self._last_valid_t) <= c.lost_down_max_s
            )
            if can_hold:
                pitch = self._last_pitch  # on garde la dernière valeur : la tête était en train de descendre
            else:
                self._end_excursion(t, events, count_nod=False)
                self._prune(t)
                return HeadDropState(
                    status=NO_FACE, pitch_rel=None, nods_in_window=len(self._nods),
                    score=self._score(0.0), events=events,
                )
        else:
            pitch = float(pitch_rel)
            self._last_valid_t, self._last_pitch = t, pitch

        enter = c.nod_deg
        leave = c.nod_deg * c.exit_ratio

        if not self._in_exc:
            if pitch >= enter:
                self._in_exc, self._t0, self._peak, self._drop_announced = True, t, pitch, False
        else:
            self._peak = max(self._peak, pitch)
            if pitch <= leave and not lost:
                self._end_excursion(t, events, count_nod=True)

        down_s = (t - self._t0) if self._in_exc else 0.0
        if self._in_exc and down_s >= c.head_down_s and not self._drop_announced:
            self._drop_announced = True
            events.append("head_drop")

        self._prune(t)
        status = OK
        if self._in_exc and down_s >= c.head_down_s:
            status = HEAD_DROP
        elif t < self._nod_alert_until:
            status = HEAD_NODDING
        elif self._in_exc:
            status = HEAD_DOWN

        return HeadDropState(
            status=status, pitch_rel=pitch, down_s=down_s, nods_in_window=len(self._nods),
            score=self._score(down_s), face_lost_while_down=lost, events=events,
        )

    # ------------------------------------------------------------------ interne
    def _end_excursion(self, t: float, events: list[str], count_nod: bool) -> None:
        if not self._in_exc:
            return
        c = self.cfg
        dur = t - self._t0
        if count_nod and c.nod_min_s <= dur <= c.nod_max_s:
            self._nods.append(t)
            events.append("nod")
            self._prune(t)
            if len(self._nods) >= c.nods_for_alert:
                self._nod_alert_until = t + c.alert_hold_s
        elif self._drop_announced:
            events.append("head_drop_end")
        self._in_exc = False
        self._drop_announced = False

    def _prune(self, t: float) -> None:
        w = self.cfg.nods_window_s
        while self._nods and t - self._nods[0] > w:
            self._nods.popleft()

    def _score(self, down_s: float) -> float:
        """Score 0-100 : le plus grand entre « durée de tête baissée » et « nombre de hochements »."""
        c = self.cfg
        s_down = min(1.0, down_s / c.head_down_s)
        s_nod = min(1.0, len(self._nods) / c.nods_for_alert)
        return round(100.0 * max(s_down, s_nod), 1)


class PitchBaseline:
    """Pitch « neutre » du conducteur, mesuré à la calibration (médiane, donc insensible aux sursauts)."""

    def __init__(self, neutral: float = 0.0):
        self.neutral = float(neutral)

    @staticmethod
    def from_samples(samples) -> "PitchBaseline":
        vals = sorted(float(v) for v in samples)
        if not vals:
            return PitchBaseline(0.0)
        mid = len(vals) // 2
        med = vals[mid] if len(vals) % 2 else 0.5 * (vals[mid - 1] + vals[mid])
        return PitchBaseline(med)

    def relative(self, pitch: float | None) -> float | None:
        return None if pitch is None else pitch - self.neutral
