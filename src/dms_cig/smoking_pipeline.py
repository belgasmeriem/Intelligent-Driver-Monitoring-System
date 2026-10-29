from dataclasses import dataclass, field, replace
from typing import List, Optional

from .config import load_config, resolve
from .geometry import FaceGeometry, HandInfo, hand_min_dist
from .smoking_event import SmokingAnalyzer, SmokingState
from .smoking_objects import yolo_config


@dataclass
class SmokingResult:
    t: float
    smoking: SmokingState
    quality: dict
    face: FaceGeometry
    hands: List[HandInfo]
    detections: list
    events: list = field(default_factory=list)

    def to_dict(self):
        def r(v, n=3):
            return None if v is None else round(float(v), n)
        s = self.smoking
        return {
            "t": r(self.t),
            "smoking": {"score": r(s.score), "confidence": r(s.confidence), "active": s.active,
                        "duration": r(s.duration, 2), "level": s.level, "puff_count": s.puff_count,
                        "hand_over_mouth": s.hand_over_mouth, "message": s.message,
                        "debug": {"detections": s.n_detections, "accepted": s.n_accepted,
                                  "near_mouth": s.near_mouth, "in_hand": s.in_hand,
                                  "best_conf": r(s.best_conf, 2)}},
            "quality": {"confidence": r(self.quality["confidence"]), "reasons": self.quality["reasons"]},
            "events": self.events,
        }


def _iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class SmokingMonitor:
    def __init__(self, cfg=None, perception=None, detector=None):
        self.cfg = cfg or load_config()
        self.yc = yolo_config(self.cfg)
        self.perception = perception
        self.detector = detector
        self.analyzer = SmokingAnalyzer(self.cfg.get("smoking"))
        self._face_last: Optional[FaceGeometry] = None
        self._face_last_t = -1e9
        self._bank = {}
        self._last_full_t = -1e9
        self._last_seen_t = -1e9
        self._last_t = 0.0
        self.frame_w = 640

    @classmethod
    def from_config(cls, cfg=None):
        from .perception import Perception
        from .smoking_objects import CigaretteDetector
        cfg = cfg or load_config()
        per = Perception(resolve(cfg["models"]["face"]), resolve(cfg["models"]["hand"]))
        det = CigaretteDetector(yolo_config(cfg))
        return cls(cfg, per, det)

    def process(self, frame_bgr, t_s, frame_idx):
        self.frame_w = frame_bgr.shape[1]
        face, hands, lum = self.perception.process(frame_bgr, t_s * 1000.0)
        if self.detector:
            self._schedule(frame_bgr, face, hands, t_s, frame_idx)
            for t_res, kind, dets in self.detector.poll():
                self._bank[kind] = (t_s, dets)
        dets = self._collect(t_s)
        if dets:
            self._last_seen_t = t_s
        return self.process_features(t_s, face, hands, dets, lum, self.frame_w)

    def _schedule(self, frame, face, hands, t, idx):
        yc = self.yc
        ref = face if face.found else (
            self._face_last if self._face_last is not None
            and (t - self._face_last_t) <= self.cfg["quality"]["face_hold_s"] else None)
        if ref is None or ref.width <= 1:
            if t - self._last_full_t >= yc["noface_every_s"]:
                self.detector.submit(frame, None, t, "full")
                self._last_full_t = t
            return
        if t - self._last_full_t >= yc["full_every_s"]:
            self.detector.submit(frame, None, t, "full")
            self._last_full_t = t
            return
        near_hand = any(hand_min_dist(h, ref.mouth) / ref.width < 1.5 for h in hands)
        busy = self.analyzer.ep.active or near_hand or (t - self._last_seen_t) < 2.0
        n = yc["roi_every_n_busy"] if busy else yc["roi_every_n_idle"]
        if idx % max(1, int(n)) == 0:
            half = yc["roi_half"] * ref.width
            region = (ref.mouth[0] - half, ref.mouth[1] - half, ref.mouth[0] + half, ref.mouth[1] + half)
            self.detector.submit(frame, region, t, "roi")

    def _collect(self, t):
        pool = []
        for tt, dets in self._bank.values():
            if t - tt <= self.yc["hold_s"]:
                pool += dets
        pool.sort(key=lambda d: d.conf, reverse=True)
        kept = []
        for d in pool:
            if all(_iou(d.box, k.box) < self.yc["merge_iou"] for k in kept):
                kept.append(d)
        return kept

    def process_features(self, t, face, hands, detections, brightness, frame_w=640):
        qc = self.cfg["quality"]
        events = []
        self._last_t = t
        if face.found:
            self._face_last, self._face_last_t = face, t
        elif self._face_last is not None and (t - self._face_last_t) <= qc["face_hold_s"]:
            face = replace(self._face_last, stale=True)
        quality = self._quality(face, brightness, frame_w)
        state = self.analyzer.update(t, face, hands, detections, quality["confidence"], events)
        return SmokingResult(t=t, smoking=state, quality=quality, face=face, hands=hands,
                             detections=detections, events=events)

    def _quality(self, face, lum, frame_w):
        qc = self.cfg["quality"]
        q, reasons = 1.0, []
        if not face.found:
            return {"confidence": 0.4, "reasons": ["visage non detecte"]}
        if face.stale:
            q *= 0.6
            reasons.append("visage perdu (valeurs conservees)")
        ratio = face.width / max(frame_w, 1)
        if ratio < qc["min_face_ratio"]:
            q *= 0.5
            reasons.append("visage trop petit")
        elif ratio > qc["max_face_ratio"]:
            q *= 0.6
            reasons.append("visage trop grand")
        if lum < qc["very_dark_lum"]:
            q *= 0.4
            reasons.append("image tres sombre")
        elif lum < qc["dark_lum"]:
            q *= 0.7
            reasons.append("faible luminosite")
        return {"confidence": q, "reasons": reasons}

    def finalize(self, t=None):
        events = []
        self.analyzer.finalize(self._last_t if t is None else t, events)
        return events

    @property
    def episodes(self):
        return self.analyzer.episodes

    def close(self):
        if self.detector:
            self.detector.close()
        if self.perception:
            self.perception.close()