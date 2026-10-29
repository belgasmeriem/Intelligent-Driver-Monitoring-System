"""Signaux de l'axe mains hors du volant : une main est-elle sur le volant ?

Entrée : les mains détectées (perception/) et la zone du volant (calibration/wheel_zone.py).
Sortie : deux canaux au format du contrat de données.
  hands_detected : nombre de mains vues dans l'image.
  hands_on_wheel : nombre de mains sur le volant, lissé sur loss_tolerance_s.
Une main perdue moins de loss_tolerance_s compte encore : le suivi perd souvent une image isolée.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from dms.calibration.wheel_zone import WheelZone
from dms.core.types import ChannelValue
from dms.perception.hand_types import HandObservation


def hand_on_wheel(hand: HandObservation, zone: WheelZone,
                  min_inside_ratio: float = 0.35, margin_px: float = 25.0) -> bool:
    """Vrai si le centre de la paume est dans la zone, ou si assez de points de la main le sont."""
    pts = np.asarray(hand.points, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return False
    if zone.contains(hand.palm_center, margin_px):
        return True
    return bool(zone.contains_many(pts, margin_px).mean() >= min_inside_ratio)


class WheelContactTracker:
    def __init__(self, zone: WheelZone, min_inside_ratio: float = 0.35, margin_px: float = 25.0,
                 loss_tolerance_s: float = 0.25, no_hand_confidence: float = 0.6):
        self.zone = zone
        self.min_inside_ratio = min_inside_ratio
        self.margin_px = margin_px
        self.loss_tolerance_ms = int(loss_tolerance_s * 1000)
        self.no_hand_confidence = no_hand_confidence
        self.last_flags: list[bool] = []          # pour l'affichage : main i sur le volant ou non
        self._window: deque[tuple[int, int]] = deque()

    @classmethod
    def from_config(cls, zone: WheelZone, cfg: dict) -> WheelContactTracker:
        return cls(zone, cfg["contact"]["min_inside_ratio"], cfg["zone"]["margin_px"],
                   cfg["contact"]["loss_tolerance_s"], cfg["contact"]["no_hand_confidence"])

    def update(self, hands: list[HandObservation], t_ms: int) -> dict[str, ChannelValue]:
        t = int(t_ms)
        self.last_flags = [hand_on_wheel(h, self.zone, self.min_inside_ratio, self.margin_px)
                           for h in hands]
        self._window.append((t, sum(self.last_flags)))
        while self._window and t - self._window[0][0] > self.loss_tolerance_ms:
            self._window.popleft()
        smoothed = max(count for _, count in self._window)
        conf = float(np.mean([h.score for h in hands])) if hands else self.no_hand_confidence
        conf = min(max(conf, 0.0), 1.0)
        return {"hands_detected": ChannelValue(float(len(hands)), conf),
                "hands_on_wheel": ChannelValue(float(smoothed), conf)}

    def reset(self) -> None:
        self._window.clear()
        self.last_flags = []
