import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ROOT


@dataclass
class Detection:
    kind: str
    label: str
    conf: float
    box: tuple


YOLO_DEFAULTS = {
    "weights": "smoking_model/weights/best.pt",
    "device": "cpu",
    "min_conf": 0.25,
    "imgsz_full": 640,
    "imgsz_roi_min": 480,
    "imgsz_roi_max": 640,
    "roi_half": 1.6,
    "roi_every_n_busy": 1,
    "roi_every_n_idle": 3,
    "full_every_s": 1.5,
    "noface_every_s": 0.5,
    "hold_s": 0.8,
    "merge_iou": 0.5,
    "async_mode": True,
}


def yolo_config(cfg):
    out = dict(YOLO_DEFAULTS)
    out.update((cfg or {}).get("smoking_yolo") or {})
    return out


class CigaretteDetector:
    def __init__(self, cfg):
        from ultralytics import YOLO
        self.cfg = cfg
        w = Path(cfg["weights"])
        w = w if w.is_absolute() else ROOT / w
        if not w.exists():
            raise FileNotFoundError(f"Poids introuvables : {w}")
        self.model = YOLO(str(w), task="detect")
        names = self.model.names
        ids = [i for i, n in names.items() if "cig" in str(n).lower() or "smok" in str(n).lower()]
        self.class_ids = ids or None
        self.device = cfg["device"]
        self.min_conf = float(cfg["min_conf"])
        self.async_mode = bool(cfg["async_mode"])
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._job = None
        self._results = deque(maxlen=16)
        self._stop = False
        self._thread = None
        self._warmup()
        if self.async_mode:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _warmup(self):
        sizes = {int(self.cfg["imgsz_full"]), int(self.cfg["imgsz_roi_min"]), int(self.cfg["imgsz_roi_max"])}
        for size in sizes:
            self._infer(np.zeros((size, size, 3), dtype=np.uint8), size)

    def _infer(self, img, imgsz):
        return self.model.predict(img, imgsz=imgsz, conf=self.min_conf, classes=self.class_ids,
                                  device=self.device, max_det=10, verbose=False)[0]

    def _roi_size(self, w, h):
        side = ((int(max(w, h)) + 31) // 32) * 32
        return int(min(max(side, int(self.cfg["imgsz_roi_min"])), int(self.cfg["imgsz_roi_max"])))

    def _predict(self, frame, region):
        h, w = frame.shape[:2]
        ox = oy = 0
        img, imgsz = frame, int(self.cfg["imgsz_full"])
        if region is not None:
            x1, y1 = int(max(0, region[0])), int(max(0, region[1]))
            x2, y2 = int(min(w, region[2])), int(min(h, region[3]))
            if x2 - x1 < 48 or y2 - y1 < 48:
                return []
            img, imgsz, ox, oy = frame[y1:y2, x1:x2], self._roi_size(x2 - x1, y2 - y1), x1, y1
        res = self._infer(img, imgsz)
        if res.boxes is None or len(res.boxes) == 0:
            return []
        out = []
        for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            out.append(Detection("cigarette", "cigarette", float(c),
                                 (float(b[0]) + ox, float(b[1]) + oy, float(b[2]) + ox, float(b[3]) + oy)))
        return out

    def _loop(self):
        while not self._stop:
            self._event.wait(0.2)
            with self._lock:
                job, self._job = self._job, None
                self._event.clear()
            if job is None:
                continue
            frame, region, t, kind = job
            dets = self._predict(frame, region)
            with self._lock:
                self._results.append((t, kind, dets))

    def submit(self, frame, region, t, kind):
        if not self.async_mode:
            self._results.append((t, kind, self._predict(frame, region)))
            return
        with self._lock:
            self._job = (frame, region, t, kind)
            self._event.set()

    def poll(self):
        with self._lock:
            out = list(self._results)
            self._results.clear()
        return out

    def close(self):
        self._stop = True
        self._event.set()
        if self._thread:
            self._thread.join(timeout=1.0)