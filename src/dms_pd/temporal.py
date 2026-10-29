"""Outils temporels : épisodes avec entrée retardée et tolérance de trous, lissage asymétrique.

Tous les seuils sont en SECONDES (temps réel), jamais en nombre d'images : le FPS varie.
"""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class EpisodeUpdate:
    active: bool
    started: bool
    ended: bool
    start: Optional[float]
    end: Optional[float]      # renseigné seulement si ended
    duration: float           # durée en cours, ou durée finale si ended


class Episode:
    """Condition booléenne -> épisode.

    - L'épisode démarre quand la condition est vraie depuis `min_on_s`.
    - Il se termine quand la condition est fausse depuis plus de `max_gap_s`
      (les petits trous, ex. main mal détectée sur 2 images, sont tolérés).
    """

    def __init__(self, min_on_s: float, max_gap_s: float):
        self.min_on = min_on_s
        self.max_gap = max_gap_s
        self.reset()

    def reset(self):
        self._cand = None
        self._last_true = None
        self._active = False
        self._start = None

    @property
    def active(self):
        return self._active

    def update(self, t: float, cond: bool) -> EpisodeUpdate:
        started = False
        if cond:
            self._last_true = t
            if self._cand is None:
                self._cand = t
            if not self._active and (t - self._cand) >= self.min_on:
                self._active = True
                self._start = self._cand
                started = True
        elif self._cand is not None and (t - self._last_true) > self.max_gap:
            if self._active:
                start, end = self._start, self._last_true
                self.reset()
                return EpisodeUpdate(False, False, True, start, end, end - start)
            self.reset()
            return EpisodeUpdate(False, False, False, None, None, 0.0)
        dur = (self._last_true - self._start) if (self._active and self._start is not None) else 0.0
        return EpisodeUpdate(self._active, started, False, self._start, None, dur)

    def force_end(self) -> Optional[EpisodeUpdate]:
        """Ferme un épisode actif (fin de vidéo)."""
        if not self._active:
            self.reset()
            return None
        start, end = self._start, self._last_true
        self.reset()
        return EpisodeUpdate(False, False, True, start, end, end - start)


class AsymEMA:
    """Moyenne exponentielle qui monte vite et redescend lentement (constantes de temps en s)."""

    def __init__(self, tau_up=0.15, tau_down=0.8):
        self.tau_up, self.tau_down = tau_up, tau_down
        self.value = 0.0
        self._t = None

    def update(self, t: float, x: float) -> float:
        if self._t is None:
            self._t = t
            self.value = x
            return self.value
        dt = max(t - self._t, 0.0)
        self._t = t
        tau = self.tau_up if x > self.value else self.tau_down
        a = 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
        self.value += a * (x - self.value)
        return self.value
