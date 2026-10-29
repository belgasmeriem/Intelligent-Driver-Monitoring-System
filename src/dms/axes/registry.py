"""Remplacement minimal de `dms.axes.registry` : seul l'axe hands_off est connu.

Messages identiques à config/axes.yaml du dépôt principal (axe 7, mains_hors_volant).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Axis:
    id: int
    nom: str
    code: str
    messages: dict

    def message(self, niveau: int) -> str:
        return self.messages[f"niveau_{niveau}"]


def load_axes(path=None) -> list:
    return [
        Axis(
            id=7,
            nom="mains_hors_volant",
            code="hands_off",
            messages={
                "niveau_1": "Remets les mains sur le volant",
                "niveau_2": "Reprends le volant !",
                "niveau_3": "Reprends le volant maintenant !",
            },
        )
    ]
