"""Direction de la tête pour l'interface : toujours un MOT (FORWARD / LEFT / RIGHT / DOWN / UP / TILTED), jamais « -- ».

Pourquoi ce module existe
-------------------------
`main.py` calcule `head_pose_state` (HEAD LEFT, HEAD RIGHT, HEAD DOWN...) avec la pose solvePnP RELATIVE au neutre
calibré. Mais deux situations donnent « rien » à l'interface :

  1. la tête tourne beaucoup : les points de tempe utilisés par solvePnP se cachent, la pose est REJETÉE
     (yaw_rel et pitch_rel restent None, head_pose_state = « HEAD TURNED » sans sens) ;
  2. la tête tourne encore plus : MediaPipe perd complètement le visage (face = False).

Ici on garde la même règle que main.py quand la pose existe, et sinon :
  - pose rejetée, visage visible : le sens (gauche / droite) vient de la position du nez entre les deux bords du visage,
    recalée en continu sur la vraie pose (le biais de chaque conducteur disparaît tout seul) ;
  - visage perdu : on GARDE la dernière direction (LEFT / RIGHT / DOWN / UP) pendant `hold_s` secondes (la tête est
    très probablement toujours tournée de ce côté), puis on écrit NO FACE. Une tête qui était DE FACE quand le visage
    disparaît (main sur la caméra, conducteur parti) donne tout de suite NO FACE : on ne devine pas.

Aucune dépendance à Qt, OpenCV ou MediaPipe : testable seul (tests/test_head_direction.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FORWARD, LEFT, RIGHT, DOWN, UP, TILTED, NO_FACE = "FORWARD", "LEFT", "RIGHT", "DOWN", "UP", "TILTED", "NO FACE"
HELD_DIRECTIONS = (LEFT, RIGHT, DOWN, UP)

# Points FaceMesh : bout du nez, bords gauche / droit du visage (dans l'image donnée à FaceMesh)
NOSE, FACE_L, FACE_R = 1, 234, 454
YAW_PER_RATIO = 75.0     # degrés de yaw par unité de décalage du nez (mesuré sur le modèle 3D du visage, ±40°)


def nose_yaw_estimate(px) -> float | None:
    """Yaw (degrés) estimé avec le nez entre les bords du visage. > 0 = nez vers la GAUCHE de l'image = HEAD LEFT
    (même signe que `classify_head_pose` de head_pose.py). None si les points manquent ou sont dégénérés."""
    try:
        width = float(px[FACE_R, 0] - px[FACE_L, 0])
        if not np.isfinite(width) or abs(width) < 8.0:
            return None
        ratio = float(px[NOSE, 0] - px[FACE_L, 0]) / width
        return float(np.clip((0.5 - ratio) * YAW_PER_RATIO, -90.0, 90.0))
    except (IndexError, TypeError, ValueError):
        return None


def direction_word(yaw: float, pitch: float, roll: float = 0.0, pitch_deg: float = 15.0, yaw_deg: float = 20.0,
                   roll_deg: float = 20.0) -> str:
    """Même seuils et même ordre que classify_head_pose (main.py) : le haut / bas gagne sur gauche / droite."""
    if pitch < -pitch_deg:
        return UP
    if pitch > pitch_deg:
        return DOWN
    if yaw > yaw_deg:
        return LEFT
    if yaw < -yaw_deg:
        return RIGHT
    if abs(roll) > roll_deg:
        return TILTED
    return FORWARD


@dataclass(frozen=True)
class HeadView:
    direction: str          # un des mots ci-dessus
    yaw: float              # degrés (la dernière valeur connue si le visage est perdu)
    pitch: float
    live: bool              # True = mesuré à cet instant ; False = valeur gardée (visage perdu)


class HeadDirection:
    def __init__(self, hold_s: float = 10.0, pitch_deg: float = 15.0, yaw_deg: float = 20.0, roll_deg: float = 20.0):
        self.hold_s = float(hold_s)
        self.th = (pitch_deg, yaw_deg, roll_deg)
        self.reset()

    def reset(self) -> None:
        self._bias: float | None = None          # estimation par le nez moins vraie pose (en degrés)
        self._yaw = 0.0
        self._pitch = 0.0
        self._dir = FORWARD
        self._seen_t: float | None = None        # dernier instant avec un visage

    def update(self, now: float, face: bool, yaw_rel: float | None, pitch_rel: float | None, roll_rel: float | None = None,
               px=None) -> HeadView:
        est = nose_yaw_estimate(px) if (face and px is not None) else None
        if face:
            self._seen_t = now
            if yaw_rel is not None and pitch_rel is not None:                 # pose valide : on s'y fie, et on recale le nez
                yaw, pitch, roll = float(yaw_rel), float(pitch_rel), float(roll_rel or 0.0)
                if est is not None and abs(yaw) < 25.0:                       # biais mesuré près du neutre uniquement
                    d = est - yaw
                    self._bias = d if self._bias is None else self._bias + 0.05 * (d - self._bias)
            else:                                                             # pose rejetée (ou calibration en cours)
                pitch, roll = self._pitch if pitch_rel is None else float(pitch_rel), 0.0
                yaw = (est - (self._bias or 0.0)) if est is not None else self._yaw
            self._yaw, self._pitch = yaw, pitch
            self._dir = direction_word(yaw, pitch, roll, *self.th)
            return HeadView(self._dir, yaw, pitch, True)
        # visage perdu
        lost_for = float("inf") if self._seen_t is None else now - self._seen_t
        if self._dir in HELD_DIRECTIONS and lost_for <= self.hold_s:
            return HeadView(self._dir, self._yaw, self._pitch, False)
        return HeadView(NO_FACE, self._yaw, self._pitch, False)
