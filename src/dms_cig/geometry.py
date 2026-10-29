"""Géométrie pure (numpy) : pose de la tête, boîtes, distances. Aucune dépendance caméra."""
import math
from dataclasses import dataclass, field
import numpy as np

# Indices MediaPipe Face Mesh
IDX_EAR_A = 234      # bord du visage côté image gauche (zone de l'oreille)
IDX_EAR_B = 454      # bord du visage côté image droite
IDX_MOUTH_UP = 13
IDX_MOUTH_LOW = 14
HAND_PALM = (0, 5, 9, 13, 17)


@dataclass
class FaceGeometry:
    found: bool = False
    stale: bool = False                 # donnée conservée après perte du visage
    center: tuple = (0.0, 0.0)
    width: float = 0.0                  # distance entre les deux bords du visage (px)
    bbox: tuple = (0.0, 0.0, 0.0, 0.0)
    mouth: tuple = (0.0, 0.0)
    ear_a: tuple = (0.0, 0.0)
    ear_b: tuple = (0.0, 0.0)
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    jaw_open: float = 0.0


@dataclass
class HandInfo:
    points: np.ndarray = field(default_factory=lambda: np.zeros((21, 2)))
    palm: tuple = (0.0, 0.0)
    bbox: tuple = (0.0, 0.0, 0.0, 0.0)
    label: str = ""


def hand_from_points(points, label=""):
    pts = np.asarray(points, dtype=float)
    palm = tuple(float(v) for v in pts[list(HAND_PALM)].mean(axis=0))
    bbox = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))
    return HandInfo(points=pts, palm=palm, bbox=bbox, label=label)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def box_center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def point_in_box(p, b, margin=0.0):
    return (b[0] - margin) <= p[0] <= (b[2] + margin) and (b[1] - margin) <= p[1] <= (b[3] + margin)


def hand_points_in_box(hand, box, margin=0.0):
    """Nombre de points de la main (sur 21) situés dans la boîte (élargie de margin px)."""
    p = hand.points
    inside = ((p[:, 0] >= box[0] - margin) & (p[:, 0] <= box[2] + margin) &
              (p[:, 1] >= box[1] - margin) & (p[:, 1] <= box[3] + margin))
    return int(inside.sum())


def hand_min_dist(hand, point):
    """Distance minimale entre un point et n'importe quel point de la main (paume incluse)."""
    d = float(np.hypot(hand.points[:, 0] - point[0], hand.points[:, 1] - point[1]).min())
    return min(d, dist(hand.palm, point))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def euler_from_matrix(m):
    """Angles (yaw, pitch, roll) en degrés depuis la matrice 4x4 (ou 3x3) de MediaPipe.

    Seuls les ÉCARTS par rapport au neutre calibré sont utilisés : l'origine et le signe
    absolus n'ont pas d'importance (le signe du pitch est détecté à la calibration).
    """
    m = np.asarray(m, dtype=float)
    r = m[:3, :3].copy()
    for i in range(3):                      # retire l'échelle éventuelle
        n = np.linalg.norm(r[:, i])
        if n > 1e-9:
            r[:, i] /= n
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-r[1, 2], r[1, 1]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = 0.0
    pitch = wrap180(pitch)
    if pitch > 90:                           # convention d'axes retournés (y bas / z vers l'avant)
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return yaw, pitch, roll
