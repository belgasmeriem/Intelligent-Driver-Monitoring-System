"""Source vidéo unique : webcam ou fichier. La démo et l'évaluation utilisent le même code."""
import os
import time

import cv2


class VideoSource:
    def __init__(self, source=0, width=640, height=480):
        self.is_camera = str(source).isdigit()
        if self.is_camera:
            idx = int(source)
            cap = None
            if os.name == "nt":                          # DirectShow : ouverture plus rapide sous Windows
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    cap = None
            self.cap = cap or cv2.VideoCapture(idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        else:
            self.cap = cv2.VideoCapture(str(source))
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Impossible d'ouvrir la source '{source}'. "
                "Webcam : essayez --source 1 et fermez Zoom/Teams/l'appli Caméra.")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 30.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.is_camera else 0
        self._t0 = None
        self.idx = -1

    def read(self):
        """(ok, frame, t_s, idx) ; t_s = temps réel (webcam) ou idx/fps (fichier, déterministe)."""
        ok, frame = self.cap.read()
        if not ok:
            return False, None, 0.0, self.idx
        self.idx += 1
        if self.is_camera:
            now = time.perf_counter()
            if self._t0 is None:
                self._t0 = now
            return True, frame, now - self._t0, self.idx
        return True, frame, self.idx / self.fps, self.idx

    def release(self):
        self.cap.release()
