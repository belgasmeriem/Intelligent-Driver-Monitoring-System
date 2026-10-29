"""Mains hors du volant : durée sans main sur le volant, niveaux 1 à 3, événement à la reprise.

Entrée : le canal hands_on_wheel de signals.py. Sortie : un EventRecord quand une période sans
contact se termine après avoir atteint le niveau 1. L'état courant reste lisible à tout moment.
Après une reprise, l'état ne redescend qu'au bout de recover_s de contact (hystérésis).
"""
from __future__ import annotations

from dms.core.types import ChannelValue, EventRecord
from dms.events.distraction.hands_off.scoring import score_from_duration

AXIS_ID = 7


class HandsOffDetector:
    def __init__(self, level_1_s: float = 2.0, level_2_s: float = 4.0, level_3_s: float = 7.0,
                 recover_s: float = 0.5, min_hands_on: int = 1):
        if not 0 < level_1_s < level_2_s < level_3_s:
            raise ValueError("Les seuils doivent vérifier 0 < level_1_s < level_2_s < level_3_s.")
        self.level_1_s, self.level_2_s, self.level_3_s = level_1_s, level_2_s, level_3_s
        self.recover_s = recover_s
        self.min_hands_on = min_hands_on
        self.reset()

    @classmethod
    def from_config(cls, cfg: dict) -> HandsOffDetector:
        d = cfg["decision"]
        return cls(d["level_1_s"], d["level_2_s"], d["level_3_s"], d["recover_s"],
                   cfg["contact"]["min_hands_on"])

    def reset(self) -> None:
        self._off_since: int | None = None
        self._on_since: int | None = None
        self._off_s = 0.0
        self._peak_s = 0.0
        self._conf_sum = 0.0
        self._n = 0

    @property
    def off_duration_s(self) -> float:
        return self._off_s

    @property
    def level(self) -> int:
        if self._off_s >= self.level_3_s:
            return 3
        if self._off_s >= self.level_2_s:
            return 2
        return 1 if self._off_s >= self.level_1_s else 0

    @property
    def state(self) -> str:
        return "ok" if self.level == 0 else f"niveau_{self.level}"

    @property
    def score(self) -> float:
        return score_from_duration(self._off_s, self.level_1_s, self.level_2_s, self.level_3_s)

    def update(self, channels: dict[str, ChannelValue], t_ms: int) -> EventRecord | None:
        ch = channels["hands_on_wheel"]
        t = int(t_ms)
        if ch.value < self.min_hands_on:                    # pas de contact
            self._on_since = None
            if self._off_since is None:
                self._off_since = t
            self._off_s = (t - self._off_since) / 1000.0
            self._peak_s = max(self._peak_s, self._off_s)
            self._conf_sum += ch.confidence
            self._n += 1
            return None
        if self._off_since is None:                         # contact normal, rien à signaler
            return None
        if self._on_since is None:                          # reprise : début de la récupération
            self._on_since = t
        if (t - self._on_since) / 1000.0 >= self.recover_s:  # reprise confirmée
            return self._close(self._on_since)
        return None                                         # l'état reste figé pendant la récupération

    def flush(self, t_ms: int) -> EventRecord | None:
        """À appeler en fin de vidéo : clôt une période sans contact encore ouverte."""
        return self._close(int(t_ms)) if self._off_since is not None else None

    def _close(self, t_end: int) -> EventRecord | None:
        event = None
        if self._peak_s >= self.level_1_s:
            event = EventRecord(
                axe=AXIS_ID, t_debut_ms=self._off_since, t_fin_ms=t_end,
                duree_s=(t_end - self._off_since) / 1000.0, valeur=self._peak_s,
                seuil=self.level_1_s, confiance=self._conf_sum / max(self._n, 1))
        self.reset()
        return event
