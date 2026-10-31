"""Le contrat entre la détection et l'interface (plan, section 6.1).

Le service de détection publie un `UiState` ; l'interface le lit et ne calcule rien de lourd.
Un champ ne change que par une ligne du journal des décisions (plan, section 15).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Alert:
    code: str                    # identifiant stable (sert à compter les débuts d'alerte)
    message: str                 # texte affiché dans la pilule, se termine par « ! »
    level: int                   # 1 à 3
    subtitle: str = ""           # conservé dans le contrat, NON affiché (plan 6.2)
    blink_s: float | None = None  # période de clignotement en secondes, None = fixe
    no_control: bool = False     # NO CONTROL : la plus grave (bordures des webcams blanches)
    severity: int = 0            # rang interne, sert à choisir l'alerte la plus grave


@dataclass
class UiState:
    # --- horloge
    t: float = 0.0
    # --- images (BGR, déjà réduites, détections seules) ou None
    front_frame: np.ndarray | None = None
    rear_frame: np.ndarray | None = None
    # --- caméras
    front_ok: bool = True
    rear_ok: bool = True            # la caméra arrière fournit des images
    rear_requested: bool = False    # une caméra arrière est voulue (sinon : pas de panneau d'erreur)
    rear_lost: bool = False
    rear_msg: str = ""              # explication affichée dans le panneau arrière (ex. « no wheel zone »)
    fps: float = 0.0
    demo: bool = False
    # --- conducteur
    face: bool = False
    driver_state: str = "NORMAL"    # NORMAL, DROWSY, MICROSLEEP, NO FACE
    head_text: str = "HEAD FORWARD"
    head_dir: str = "FORWARD"       # FORWARD / LEFT / RIGHT / UP / DOWN / TILTED / NO FACE : jamais « -- »
    head_live: bool = True          # False = direction gardée (visage perdu depuis quelques secondes)
    yaw: float | None = None
    pitch: float | None = None
    head_down_s: float = 0.0
    head_down_limit_s: float = 3.0
    head_status: str = "OK"         # OK, HEAD_DOWN, HEAD_DROP, HEAD_NODDING, NO_FACE
    ear: float = 0.0
    mar: float = 0.0
    yawn_count: int = 0
    eyes_closed: bool = False
    gaze: str = "FORWARD"
    cause: str = "NONE"             # NONE, ANALYSING, PHONE, ASLEEP
    perclos: float = 0.0
    eyes_closed_s: float = 0.0
    gaze_away: bool = False
    head_calib_done: bool = True
    # --- modules téléphone / boisson / cigarette ("OFF", "CALIB", "ON")
    phone_state: str = "OFF"
    drink_state: str = "OFF"
    smoke_state: str = "OFF"
    phone_level: int = 0
    phone_subtype: str = ""
    phone_s: float = 0.0
    phone_head_down: bool = False
    drink_level: int = 0
    drink_s: float = 0.0
    drink_count: int = 0
    smoke_level: int = 0
    smoke_s: float = 0.0
    smoke_puffs: int = 0
    # --- mains
    hands_on: bool | None = None    # None = inconnu (pas de caméra arrière, caméra perdue)
    hands_off_s: float = 0.0
    hands_level: int = 0
    # --- barres 0 à 100
    fatigue: float = 0.0
    attention: float = 100.0
    sleep_risk: float = 0.0
    nods_60s: int = 0
    # --- drapeaux d'événements (servent aux statistiques)
    sleep_posture: bool = False
    head_drop: bool = False
    no_control: bool = False
    distraction: bool = False       # téléphone, regard hors route, boisson, cigarette
    # --- alerte active et calibration
    alert: Alert | None = None
    calibrating: bool = False
    calib_progress: float = 0.0
    calib_message: str = ""
    # --- commandes reflétées
    sound_enabled: bool = True
    rear_visible: bool = True
    driver_name: str = "Guest"
    zone_missing: bool = False      # la zone du volant n'est pas encore dessinée
    # --- statistiques (sortie de StatsTracker.snapshot())
    stats: dict[str, Any] | None = None
    # --- message fatal (le service n'a pas pu démarrer)
    error: str = ""

    @property
    def level(self) -> int:
        """Niveau d'alerte 0 à 3 (0 = aucune alerte)."""
        return self.alert.level if self.alert else 0