"""Perception MediaPipe (API Tasks) : visage (points, blendshapes, pose) + mains.

Les calculs se font sur l'image NON retournée ; le miroir n'est appliqué qu'à l'affichage.
"""
import time
from pathlib import Path

import cv2
import numpy as np

from .geometry import (FaceGeometry, euler_from_matrix, hand_from_points,
                       IDX_EAR_A, IDX_EAR_B, IDX_MOUTH_UP, IDX_MOUTH_LOW)


class Perception:
    def __init__(self, face_model, hand_model, num_hands=2):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        for p in (face_model, hand_model):
            if not Path(p).exists():
                raise FileNotFoundError(
                    f"Modèle introuvable : {p}\nLancez d'abord : python download_models.py")
        self._mp = mp
        # model_asset_buffer : évite les problèmes de chemins (accents, espaces) sous Windows
        face_opts = vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_buffer=Path(face_model).read_bytes()),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
        hand_opts = vision.HandLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_buffer=Path(hand_model).read_bytes()),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self._face = vision.FaceLandmarker.create_from_options(face_opts)
        self._hand = vision.HandLandmarker.create_from_options(hand_opts)
        self._last_ts = -1

    def process(self, frame_bgr, t_ms):
        """Retourne (FaceGeometry, [HandInfo], luminosité moyenne 0-255)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        ts = max(int(t_ms), self._last_ts + 1)       # timestamps strictement croissants
        self._last_ts = ts
        fres = self._face.detect_for_video(img, ts)
        hres = self._hand.detect_for_video(img, ts)

        face = self._face_geometry(fres, w, h)
        hands = []
        for i, lms in enumerate(hres.hand_landmarks or []):
            pts = np.array([[lm.x * w, lm.y * h] for lm in lms])
            label = ""
            if hres.handedness and i < len(hres.handedness) and hres.handedness[i]:
                label = hres.handedness[i][0].category_name
            hands.append(hand_from_points(pts, label))

        small = cv2.resize(frame_bgr, (160, 120))
        lum = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
        return face, hands, lum

    @staticmethod
    def _face_geometry(fres, w, h):
        if not fres.face_landmarks:
            return FaceGeometry(found=False)
        lms = fres.face_landmarks[0]
        pts = np.array([[lm.x * w, lm.y * h] for lm in lms])
        ear_a, ear_b = pts[IDX_EAR_A], pts[IDX_EAR_B]
        mouth = (pts[IDX_MOUTH_UP] + pts[IDX_MOUTH_LOW]) / 2.0
        bbox = (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))
        yaw = pitch = roll = 0.0
        if fres.facial_transformation_matrixes:
            yaw, pitch, roll = euler_from_matrix(fres.facial_transformation_matrixes[0])
        jaw = 0.0
        if fres.face_blendshapes:
            for c in fres.face_blendshapes[0]:
                if c.category_name == "jawOpen":
                    jaw = float(c.score)
                    break
        width = float(np.hypot(*(ear_a - ear_b)))
        return FaceGeometry(
            found=True, center=(float(pts[:, 0].mean()), float(pts[:, 1].mean())), width=width,
            bbox=bbox, mouth=(float(mouth[0]), float(mouth[1])),
            ear_a=(float(ear_a[0]), float(ear_a[1])), ear_b=(float(ear_b[0]), float(ear_b[1])),
            yaw=yaw, pitch=pitch, roll=roll, jaw_open=jaw)

    def close(self):
        self._face.close()
        self._hand.close()
