"""Contrats de données échangés entre les modules (voir les formats d'interface)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ETATS = ("ok", "niveau_1", "niveau_2", "niveau_3", "incertain")


@dataclass(frozen=True)
class FramePacket:
    """capture -> perception : image non retournée (BGR), horodatage en ms, numéro."""
    image: np.ndarray
    t_ms: int
    index: int


@dataclass(frozen=True)
class ChannelValue:
    """perception -> events / quality : valeur d'un canal et confiance entre 0 et 1."""
    value: float
    confidence: float


@dataclass(frozen=True)
class EventRecord:
    """events -> fusion : un événement détecté sur un axe."""
    axe: int
    t_debut_ms: int
    t_fin_ms: int
    duree_s: float
    valeur: float
    seuil: float
    confiance: float


@dataclass(frozen=True)
class AxisOutput:
    """fusion -> alerts / dashboard : sortie d'un axe, même forme pour les 9 axes."""
    axe: int
    code: str
    etat: str
    score: float
    confiance: float
    message: str
    contributeurs: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Alert:
    """alerts -> voice / dashboard / storage : alerte émise."""
    axe: int
    niveau: int
    message: str
    texte_vocal: str
    t_ms: int
    explication: str = ""
