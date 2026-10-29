"""Texte et couleur de l'état affiché (écran et terminal) pour l'axe mains hors du volant.

Règle : si au moins `min_hands_on` main est sur le volant, on affiche « MAINS SUR LE VOLANT » et AUCUNE durée
« hors volant ». La durée n'apparaît que lorsque les mains ne sont réellement plus sur le volant.
"""
from __future__ import annotations

import unicodedata
from typing import Callable


def ascii_text(text: str) -> str:
    """OpenCV ne dessine pas les accents : on les retire pour l'affichage à l'écran."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def hud_status(on_wheel: bool, level: int, off_s: float, messages: dict[int, str]) -> tuple[str, str]:
    """Renvoie (clé de couleur, texte ASCII) pour l'affichage à l'écran."""
    if on_wheel:
        return "ok", "MAINS SUR LE VOLANT"
    if level == 0:
        return "off", f"MAINS HORS DU VOLANT : {off_s:.1f} s"
    return f"niveau_{level}", ascii_text(f"NIVEAU {level} | HORS VOLANT {off_s:.1f} s | {messages.get(level, '')}")


class AlertLog:
    """Écrit une ligne à chaque alerte (niveaux 1 à 3) et à la reprise du volant, sans répéter chaque image."""

    def __init__(self, messages: dict[int, str], emit: Callable[[str], None] = print):
        self.messages = messages
        self.emit = emit
        self._announced = 0       # plus haut niveau déjà annoncé pour la période hors volant en cours
        self._was_on = True

    def update(self, on_wheel: bool, level: int, off_s: float, stamp: str) -> list[str]:
        lines: list[str] = []
        if on_wheel:
            if not self._was_on:
                if self._announced >= 1:
                    lines.append(f"[{stamp}] MAINS SUR LE VOLANT - reprise après {off_s:.1f} s hors volant")
                self._announced = 0
            self._was_on = True
        else:
            self._was_on = False
            if level > self._announced:
                self._announced = level
                lines.append(f"[{stamp}] ALERTE niveau {level} : {self.messages.get(level, '')} "
                             f"(hors volant depuis {off_s:.1f} s)")
        for line in lines:
            self.emit(line)
        return lines
