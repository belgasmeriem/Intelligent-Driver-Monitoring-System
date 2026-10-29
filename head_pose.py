"""Position de la tête (pitch, yaw, roll) à partir des points MediaPipe FaceMesh.

Idée reprise du projet « driver-drowsiness-detection » (modèle 3D du visage + solvePnP),
mais réécrite pour MediaPipe : aucune dépendance à dlib, imutils, scipy ni playsound.
Il suffit de numpy et d'OpenCV, déjà utilisés par le projet de base.

Convention de signe (importante pour la suite) :
    pitch > 0  : la tête s'incline vers le BAS (menton vers la poitrine)  -> hochement, head drop
    pitch < 0  : la tête se renverse vers l'arrière (par exemple pour boire)
    yaw        : rotation gauche / droite (le signe dépend du miroir, utiliser abs())
    roll       : inclinaison de l'oreille vers l'épaule

Ce fichier est pensé pour être copié tel quel plus tard dans
src/dms/events/fatigue/head_drop/signals.py (voir README, section « Intégration »).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# Points FaceMesh utilisés : 18 points RIGIDES du visage (front, arête du nez, narines, coins des
# yeux, tempes). On évite volontairement la bouche, le menton et les paupières, qui bougent quand on
# bâille, parle ou cligne et fausseraient l'angle (un bâillement ne doit pas ressembler à une tête qui tombe).
#
# Coordonnées 3D : modèle canonique du visage de MediaPipe (canonical_face_model.obj, licence
# Apache 2.0), converties en millimètres et dans le repère de la caméra :
#   x vers la droite de l'image, y vers le BAS, z qui s'éloigne de la caméra, origine = bout du nez.
# Visage de face = aucune rotation. Cela évite l'astuce abs(-180 - angle) du projet d'origine,
# qui perdait le signe de l'angle et sautait entre 1° et 359°.
#
# Pourquoi 18 points et pas les 6 classiques (nez, menton, coins des yeux et de la bouche) ?
# Test à bruit égal (1 pixel sur chaque point) : écart-type du pitch 0,4° avec ces 18 points,
# 1,9° avec les 6 points génériques.
LANDMARK_IDS = [10, 168, 6, 197, 195, 5, 4, 1, 98, 327, 33, 133, 362, 263, 234, 454, 127, 356]
MODEL_POINTS = np.array(
    [
        (0.0, -93.9, 29.9),     # 10  front
        (0.0, -44.0, 22.4),     # 168 haut du nez
        (0.0, -36.0, 16.9),     # 6   pont du nez
        (0.0, -28.6, 11.6),     # 197 pont du nez
        (0.0, -21.9, 7.0),      # 195 pont du nez
        (0.0, -14.9, 2.3),      # 5   nez
        (0.0, -6.6, -1.1),      # 4   nez
        (0.0, 0.0, 0.0),        # 1   bout du nez
        (-14.1, 5.9, 22.3),     # 98  narine, côté gauche de l'image
        (14.1, 5.9, 22.3),      # 327 narine, côté droit de l'image
        (-44.5, -37.9, 43.0),   # 33  coin externe de l'œil, côté gauche de l'image
        (-18.6, -37.1, 37.2),   # 133 coin interne de l'œil, côté gauche
        (18.6, -37.1, 37.2),    # 362 coin interne de l'œil, côté droit
        (44.5, -37.9, 43.0),    # 263 coin externe de l'œil, côté droit de l'image
        (-76.6, -18.0, 99.1),   # 234 tempe, côté gauche
        (76.6, -18.0, 99.1),    # 454 tempe, côté droit
        (-77.4, -34.9, 94.8),   # 127 tempe (haut), côté gauche
        (77.4, -34.9, 94.8),    # 356 tempe (haut), côté droit
    ],
    dtype=np.float64,
)
# Dans l'image donnée à FaceMesh, 33, 133, 98, 234, 127 sont toujours du côté GAUCHE de l'image,
# 263, 362, 327, 454, 356 du côté DROIT (vérifié avec et sans miroir sur les images de B pour 33, 263, 61 et 291 ; les autres suivent la symétrie du modèle).
_EYE_L, _EYE_R = LANDMARK_IDS.index(33), LANDMARK_IDS.index(263)


@dataclass(frozen=True)
class HeadPose:
    pitch: float  # degrés, > 0 = tête vers le bas
    yaw: float
    roll: float


def rotation_to_euler_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Matrice de rotation -> (pitch, yaw, roll) en degrés, pour R = Rz(roll) . Ry(yaw) . Rx(pitch)."""
    sy = -float(R[2, 0])
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, sy))))
    pitch = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return pitch, yaw, roll


class HeadPoseEstimator:
    """Estime la pose de la tête image par image, avec lissage exponentiel.

    smoothing : 0 = aucun lissage, 0.5 = lissage léger (par défaut), 0.9 = très lent.
    """

    def __init__(self, smoothing: float = 0.5):
        self.smoothing = float(smoothing)
        self._rvec = None
        self._tvec = None
        self._smooth: tuple[float, float, float] | None = None

    def reset(self) -> None:
        self._rvec = self._tvec = None
        self._smooth = None

    def estimate(self, landmarks_px: np.ndarray, frame_w: int, frame_h: int) -> HeadPose | None:
        """landmarks_px : tableau (N, 2 ou 3) des points FaceMesh en PIXELS (comme dans B).

        Renvoie None si la pose n'est pas fiable (point manquant, solveur en échec,
        tête « derrière » la caméra).
        """
        if landmarks_px is None or len(landmarks_px) <= max(LANDMARK_IDS):
            return None
        image_points = np.ascontiguousarray(landmarks_px[LANDMARK_IDS, :2], dtype=np.float64)
        if not np.all(np.isfinite(image_points)):
            return None

        focal = float(frame_w)
        camera_matrix = np.array(
            [[focal, 0, frame_w / 2.0], [0, focal, frame_h / 2.0], [0, 0, 1]], dtype=np.float64
        )
        dist_coeffs = np.zeros((4, 1))

        solved = None
        if self._rvec is not None:  # 1er essai : on repart de la pose précédente (plus stable)
            solved = self._solve(image_points, camera_matrix, dist_coeffs, self._rvec, self._tvec)
        if solved is None:  # 2e essai : sans point de départ
            solved = self._solve(image_points, camera_matrix, dist_coeffs, None, None)
        if solved is None:
            self._rvec = self._tvec = None
            return None
        rvec, tvec = solved
        self._rvec, self._tvec = rvec, tvec

        R, _ = cv2.Rodrigues(rvec)
        pitch, yaw, roll = rotation_to_euler_deg(R)

        if self._smooth is None or self.smoothing <= 0:
            self._smooth = (pitch, yaw, roll)
        else:
            a = self.smoothing
            sp, sy, sr = self._smooth
            self._smooth = (a * sp + (1 - a) * pitch, a * sy + (1 - a) * yaw, a * sr + (1 - a) * roll)
        return HeadPose(*self._smooth)

    @staticmethod
    def _solve(image_points, camera_matrix, dist_coeffs, rvec0, tvec0):
        """Un appel à solvePnP, avec contrôle : tête devant la caméra et erreur de reprojection faible."""
        use_guess = rvec0 is not None
        ok, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
            rvec0.copy() if use_guess else None, tvec0.copy() if use_guess else None, use_guess,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or tvec[2, 0] <= 0:  # tête « derrière » la caméra = solution fausse
            return None
        proj, _ = cv2.projectPoints(MODEL_POINTS, rvec, tvec, camera_matrix, dist_coeffs)
        err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - image_points, axis=1)))
        face_w = float(np.linalg.norm(image_points[_EYE_L] - image_points[_EYE_R]))
        if err > max(6.0, 0.15 * face_w):  # modèle qui colle mal aux points : on rejette
            return None
        return rvec, tvec

    def draw_axis(self, image: np.ndarray, length_mm: float = 120.0) -> None:
        """Dessine une ligne qui sort du nez dans la direction du visage (aide au réglage)."""
        if self._rvec is None:
            return
        h, w = image.shape[:2]
        focal = float(w)
        camera_matrix = np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]], dtype=np.float64)
        pts, _ = cv2.projectPoints(
            np.array([(0.0, 0.0, 0.0), (0.0, 0.0, -length_mm)]), self._rvec, self._tvec,
            camera_matrix, np.zeros((4, 1)),
        )
        p0, p1 = tuple(int(v) for v in pts[0].ravel()), tuple(int(v) for v in pts[1].ravel())
        cv2.line(image, p0, p1, (255, 128, 0), 2)


# ======================================================================================
# Ajouts pour l'intégration dans l'ADAS (projet 1)
# ======================================================================================
class HeadCalibrator:
    """Mesure la position NEUTRE de la tête du conducteur (médiane sur ~2 s de poses valides).

    Tous les angles affichés et toutes les alertes sont ensuite RELATIFS à cette position :
    un conducteur assis de travers ou une caméra posée en hauteur ne déclenche donc rien.
    Le temps de calibration ne compte que quand la pose est valide (visage visible).
    """

    def __init__(self, duration_s: float = 2.0, min_samples: int = 15):
        self.duration_s = float(duration_s)
        self.min_samples = int(min_samples)
        self.reset()

    def reset(self) -> None:
        self._samples: list[tuple[float, float, float]] = []
        self._valid_s = 0.0
        self._last_t: float | None = None
        self.done = False
        self.neutral = (0.0, 0.0, 0.0)  # pitch, yaw, roll

    def force(self, pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0) -> None:
        """Impose une position neutre (mode démo, tests)."""
        self.neutral = (float(pitch), float(yaw), float(roll))
        self.done = True

    @property
    def progress(self) -> float:
        if self.done:
            return 1.0
        return min(1.0, self._valid_s / self.duration_s) if self.duration_s > 0 else 1.0

    def add(self, t: float, pose: "HeadPose | None") -> bool:
        """À appeler à chaque image pendant la calibration. Renvoie True quand elle est terminée."""
        if self.done:
            return True
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.2)
        self._last_t = t
        if pose is not None:
            self._samples.append((pose.pitch, pose.yaw, pose.roll))
            self._valid_s += dt
        if self._valid_s >= self.duration_s and len(self._samples) >= self.min_samples:
            arr = np.array(self._samples, dtype=np.float64)
            self.neutral = tuple(float(v) for v in np.median(arr, axis=0))
            self.done = True
        return self.done

    def relative(self, pose: "HeadPose | None") -> tuple[float, float, float] | None:
        """(pitch, yaw, roll) relatifs à la position neutre, ou None."""
        if pose is None:
            return None
        return (pose.pitch - self.neutral[0], pose.yaw - self.neutral[1], pose.roll - self.neutral[2])


def classify_head_pose(pitch_rel: float, yaw_rel: float, roll_rel: float,
                       pitch_deg: float = 15.0, yaw_deg: float = 20.0, roll_deg: float = 20.0) -> str:
    """Même étiquettes que le projet d'origine, mais sur des angles RELATIFS à la position neutre.

    HEAD LEFT / HEAD RIGHT sont donnés comme ce que l'on voit à l'écran (image miroir) :
    yaw > 0 = le nez se déplace vers la GAUCHE de l'image = la tête tourne vers la gauche du conducteur.
    """
    if pitch_rel < -pitch_deg:
        return "HEAD UP"
    if pitch_rel > pitch_deg:
        return "HEAD DOWN"
    if yaw_rel > yaw_deg:
        return "HEAD LEFT"
    if yaw_rel < -yaw_deg:
        return "HEAD RIGHT"
    if abs(roll_rel) > roll_deg:
        return "HEAD TILTED"
    return "HEAD FORWARD"
