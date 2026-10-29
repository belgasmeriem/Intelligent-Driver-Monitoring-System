"""Orchestration : perception -> objets -> calibration -> analyseurs téléphone / boisson.

Interface de sortie pour la fusion du projet (`FrameResult.to_dict()`), à chaque image :

    {"t": 12.4,
     "phone":    {"score", "confidence", "active", "subtype", "duration", "level", "message"},
     "drinking": {"score", "confidence", "active", "duration", "level", "count_window",
                  "hand_over_mouth", "message"},
     "quality":  {"confidence", "reasons": [...]},
     "head":     {"pitch_down", "yaw_rel"},
     "events":   [ {...}, ... ]}      # événements survenus à CETTE image

Logique pure dans `process_features` (testable sans caméra) ; `process` y ajoute MediaPipe + YOLO.
"""
from dataclasses import dataclass, field, replace
from typing import List, Optional

from .calibration import Calibration
from .config import load_config, resolve
from .drink_event import DrinkAnalyzer, DrinkState
from .geometry import FaceGeometry, HandInfo, hand_min_dist
from .phone_event import PhoneAnalyzer, PhoneState


@dataclass
class FrameResult:
    t: float
    phone: PhoneState
    drink: DrinkState
    quality: dict
    face: FaceGeometry
    hands: List[HandInfo]
    detections: list
    calib_msg: str = ""
    calib_progress: float = 1.0
    pitch_down: Optional[float] = None
    yaw_rel: Optional[float] = None
    events: list = field(default_factory=list)

    def to_dict(self):
        def r(v, n=3):
            return None if v is None else round(float(v), n)
        p, d = self.phone, self.drink
        return {
            "t": r(self.t),
            "phone": {"score": r(p.score), "confidence": r(p.confidence), "active": p.active,
                      "subtype": p.subtype, "duration": r(p.duration, 2), "level": p.level,
                      "message": p.message},
            "drinking": {"score": r(d.score), "confidence": r(d.confidence), "active": d.active,
                         "duration": r(d.duration, 2), "level": d.level,
                         "count_window": d.count_window, "hand_over_mouth": d.hand_over_mouth,
                         "message": d.message,
                         "debug": {"containers": d.n_containers, "near": d.near,
                                   "hand": d.hand_ok, "head_back": d.head_back}},
            "quality": {"confidence": r(self.quality["confidence"]), "reasons": self.quality["reasons"]},
            "head": {"pitch_down": r(self.pitch_down, 1), "yaw_rel": r(self.yaw_rel, 1)},
            "events": self.events,
        }


class PhoneDrinkMonitor:
    def __init__(self, cfg=None, perception=None, detector=None, calibrate=True,
                 with_down=True, profile=None):
        self.cfg = cfg or load_config()
        self.perception = perception
        self.detector = detector
        self.calib = Calibration(self.cfg["calibration"])
        if profile:
            self.calib.load_profile(profile)
        self.phone = PhoneAnalyzer(self.cfg["phone"])
        self.drink = DrinkAnalyzer(self.cfg["drink"])
        self._auto_calibrate = calibrate
        self._with_down = with_down and not profile
        self._face_last: Optional[FaceGeometry] = None
        self._face_last_t = -1e9
        self._phone_dets, self._phone_t = [], -1e9
        self._cont_dets, self._cont_t = [], -1e9
        self._last_t = 0.0
        self.frame_w = 640

    @classmethod
    def from_config(cls, cfg=None, **kw):
        """Construit le moniteur complet (MediaPipe + YOLO) à partir de la configuration."""
        from .objects import ObjectDetector
        from .perception import Perception
        cfg = cfg or load_config()
        per = Perception(resolve(cfg["models"]["face"]), resolve(cfg["models"]["hand"]))
        det = ObjectDetector(cfg["yolo"])
        return cls(cfg, per, det, **kw)

    def start_calibration(self, t, with_down=True):
        self.calib.start(t, with_down=with_down)

    # ---- entrée caméra ----------------------------------------------------------------
    def process(self, frame_bgr, t_s, frame_idx):
        self.frame_w = frame_bgr.shape[1]
        face, hands, lum = self.perception.process(frame_bgr, t_s * 1000.0)
        yc = self.cfg["yolo"]
        det = self.detector
        if det:
            active = self.phone.ep.active or self.drink.ep.active
            ran_full = det.should_run(frame_idx, bool(hands), active)
            if ran_full:                                                # passe plein écran
                full = det.detect(frame_bgr)
                self._phone_dets = [d for d in full if d.kind == "phone"]
                self._phone_t = t_s
                self._cont_dets = [d for d in full if d.kind == "container"]
                self._cont_t = t_s
            # passe dédiée autour de la bouche dès qu'une main s'en approche (récipient incliné,
            # partiellement caché par la main : le plein écran le rate souvent)
            hand_near = bool(hands) and face.found and face.width > 1 and any(
                hand_min_dist(h, face.mouth) / face.width < yc.get("roi_trigger", 1.3) for h in hands)
            roi_due = hand_near or (yc.get("roi_always", False) and ran_full and face.found and face.width > 1)
            if getattr(det, "roi_enabled", False) and roi_due:
                roi = det.detect_roi(frame_bgr, face.mouth, yc.get("roi_half", 1.1) * face.width)
                fresh = self._cont_dets if self._cont_t == t_s else []
                self._cont_dets = fresh + roi
                self._cont_t = t_s
        dets = []
        if t_s - self._phone_t <= yc["hold_s"]:
            dets += self._phone_dets
        if t_s - self._cont_t <= yc.get("container_hold_s", yc["hold_s"]):
            dets += self._cont_dets
        return self.process_features(t_s, face, hands, dets, lum, self.frame_w)

    # ---- logique pure -----------------------------------------------------------------
    def process_features(self, t, face, hands, detections, brightness, frame_w=640):
        qc = self.cfg["quality"]
        events = []
        self._last_t = t

        # visage perdu : on garde le dernier visage un court instant (récipient devant la bouche...)
        if face.found:
            self._face_last, self._face_last_t = face, t
        elif self._face_last is not None and (t - self._face_last_t) <= qc["face_hold_s"]:
            face = replace(self._face_last, stale=True)

        # calibration (démarre automatiquement au premier visage)
        if self._auto_calibrate and self.calib.phase == "idle" and face.found:
            self.calib.start(t, with_down=self._with_down)
            self._auto_calibrate = False
        was_done = self.calib.done
        cmsg, cprog = self.calib.update(t, face)
        if self.calib.done and not was_done:
            events.append(dict(t=t, module="calibration", type="calibration_done", subtype="",
                               level=0, duration=0.0))

        pitch_down = self.calib.pitch_down(face)
        yaw_rel = self.calib.yaw_rel(face)
        quality = self._quality(face, yaw_rel, brightness, frame_w)

        phones = [d for d in detections if d.kind == "phone"]
        conts = [d for d in detections if d.kind == "container"]
        ps = self.phone.update(t, face, hands, phones, pitch_down, yaw_rel, quality["confidence"], events)
        ds = self.drink.update(t, face, hands, conts, pitch_down, quality["confidence"], events)
        return FrameResult(t=t, phone=ps, drink=ds, quality=quality, face=face, hands=hands,
                           detections=detections, calib_msg=cmsg, calib_progress=cprog,
                           pitch_down=pitch_down, yaw_rel=yaw_rel, events=events)

    def _quality(self, face, yaw_rel, lum, frame_w):
        qc = self.cfg["quality"]
        q, reasons = 1.0, []
        if not face.found:
            return {"confidence": 0.4, "reasons": ["visage non détecté"]}
        if face.stale:
            q *= 0.6
            reasons.append("visage perdu (valeurs conservées)")
        ratio = face.width / max(frame_w, 1)
        if ratio < qc["min_face_ratio"]:
            q *= 0.5
            reasons.append("visage trop petit : rapprochez la caméra")
        elif ratio > qc["max_face_ratio"]:
            q *= 0.6
            reasons.append("visage trop grand : reculez la caméra")
        if yaw_rel is not None:
            if abs(yaw_rel) > 60:
                q *= 0.6
                reasons.append("tête très tournée")
            elif abs(yaw_rel) > 45:
                q *= 0.8
                reasons.append("tête tournée")
        if lum < qc["very_dark_lum"]:
            q *= 0.4
            reasons.append("image très sombre")
        elif lum < qc["dark_lum"]:
            q *= 0.7
            reasons.append("faible luminosité")
        return {"confidence": q, "reasons": reasons}

    # ---- fin de vidéo -----------------------------------------------------------------
    def finalize(self, t=None):
        """Ferme les épisodes en cours ; retourne les événements générés."""
        events = []
        t = self._last_t if t is None else t
        self.phone.finalize(t, events)
        self.drink.finalize(t, events)
        return events

    @property
    def episodes(self):
        return self.phone.episodes + self.drink.episodes

    def close(self):
        if self.perception:
            self.perception.close()