"""Phone, drinking and cigarette detection layered on the front camera of the ADAS monitor.

Packages dms_pd (phone / drink) and dms_cig (cigarette) are used unchanged. MediaPipe face and hand
landmarks are computed once per frame and shared by both. Every failure (missing weights, missing
ultralytics, runtime error) switches only the affected module off; the rest of the ADAS keeps running.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import cv2

import ui
from audio_alerts import PATTERNS

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.join(ROOT_DIR, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

PROFILE_PATH = os.path.join(ROOT_DIR, "profiles", "phone_drink.json")

PATTERNS.update({
    "drink": (12, 3.0, [(850, 110), (0, 50), (850, 110)]),
    "drink_2": (22, 2.0, [(1100, 130), (0, 60), (1100, 130), (0, 60), (1100, 130)]),
    "smoking": (21, 3.0, [(1200, 120), (0, 50), (1500, 120), (0, 50), (1200, 120)]),
    "smoking_2": (23, 1.8, [(1300, 100), (1700, 100)] * 3),
})

ORANGE_BANNER = (0, 140, 255)
DEEP_ORANGE = (0, 110, 255)
BOX_COLORS = {"phone": (0, 140, 255), "container": (255, 120, 0), "cigarette": (0, 0, 255)}
PHONE_LABELS = {"call": "PHONE CALL", "use": "PHONE IN HAND", "call_probable": "PHONE CALL (PROBABLE)"}
PHONE_LABELS_L2 = {"call": "PHONE CALL - HANG UP!", "use": "PHONE IN HAND - EYES ON THE ROAD!",
                   "call_probable": "PHONE CALL? - HANG UP!"}
PHONE_SHORT = {"call": "CALL", "use": "HAND", "call_probable": "CALL?"}


class SharedPerception:
    """Lets two monitors call the same MediaPipe perception for one frame and run it only once."""

    def __init__(self, inner):
        self._inner = inner
        self._key = None
        self._value = None
        self._closed = False

    def process(self, frame_bgr, t_ms):
        key = (id(frame_bgr), t_ms)
        if key != self._key:
            self._value = self._inner.process(frame_bgr, t_ms)
            self._key = key
        return self._value

    def close(self):
        if not self._closed:
            self._closed = True
            self._inner.close()


@dataclass
class BehaviorState:
    phone_level: int = 0
    phone_subtype: str = ""
    phone_s: float = 0.0
    drink_level: int = 0
    drink_s: float = 0.0
    drink_count: int = 0
    smoke_level: int = 0
    smoke_s: float = 0.0
    smoke_puffs: int = 0
    face_found: bool = False


class BehaviorMonitor:
    def __init__(self, pd=None, sm=None, shared=None, live=True, need_down=False, profile_path=PROFILE_PATH):
        self.pd = pd
        self.sm = sm
        self.shared = shared
        self.live = live
        self.profile_path = profile_path
        self.state = BehaviorState()
        self.detections = []
        self._idx = 0
        self._need_down = bool(need_down and pd is not None)
        self._profile_saved = pd is not None and pd.calib.sign_detected
        self._calib_progress = 0.0
        self.debug = False
        self._drink_diag = None
        self._last_t = 0.0

    @classmethod
    def create(cls, args, live=True):
        use_pd = not getattr(args, "no_phone_drink", False)
        use_sm = not getattr(args, "no_smoking", False)
        if not (use_pd or use_sm):
            return None
        try:
            from dms_pd.config import load_config as pd_load, resolve
            from dms_pd.perception import Perception
        except ImportError as exc:
            print(f"[behaviors] package import failed: {exc}")
            return None
        pd_cfg = pd_load()
        try:
            shared = SharedPerception(Perception(resolve(pd_cfg["models"]["face"]), resolve(pd_cfg["models"]["hand"])))
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            print(f"[behaviors] {exc}")
            print("[behaviors] phone / drink / cigarette detection disabled (python download_models.py)")
            return None
        device = getattr(args, "yolo_device", None)

        pd = None
        need_down = False
        if use_pd:
            try:
                from dms_pd.objects import ObjectDetector
                from dms_pd.pipeline import PhoneDrinkMonitor
                if device:
                    pd_cfg["yolo"]["device"] = device
                profile = PROFILE_PATH if os.path.exists(PROFILE_PATH) else None
                demo = bool(getattr(args, "demo", False))
                need_down = bool(live and not demo and profile is None)
                pd = PhoneDrinkMonitor(pd_cfg, shared, ObjectDetector(pd_cfg["yolo"]), calibrate=True,
                                       with_down=need_down, profile=profile)
            except (ImportError, FileNotFoundError, RuntimeError, OSError, ValueError, KeyError) as exc:
                print(f"[phone/drink] unavailable: {exc}")
                print("[phone/drink] detection disabled (pip install ultralytics, python download_models.py)")
                pd = None

        sm = None
        if use_sm:
            try:
                from dms_cig.config import load_config as sm_load
                from dms_cig.smoking_objects import CigaretteDetector, yolo_config
                from dms_cig.smoking_pipeline import SmokingMonitor
                sm_cfg = sm_load()
                ycfg = sm_cfg.setdefault("smoking_yolo", {})
                if getattr(args, "smoking_weights", None):
                    ycfg["weights"] = args.smoking_weights
                if device:
                    ycfg["device"] = device
                if not live:
                    ycfg["async_mode"] = False
                sm = SmokingMonitor(sm_cfg, shared, CigaretteDetector(yolo_config(sm_cfg)))
            except (ImportError, FileNotFoundError, RuntimeError, OSError, ValueError, KeyError) as exc:
                print(f"[smoking] unavailable: {exc}")
                print("[smoking] cigarette detection disabled (weights in smoking_model/weights/best.pt)")
                sm = None

        if pd is None and sm is None:
            shared.close()
            return None
        return cls(pd, sm, shared, live=live, need_down=need_down)

    @property
    def calibrating(self) -> bool:
        return self.pd is not None and self.pd.calib.phase in ("neutral", "down")

    @property
    def hold_main(self) -> bool:
        return bool(self.pd is not None and self._need_down and not self.pd.calib.done)

    @property
    def phone_active(self) -> bool:
        return self.state.phone_level >= 1

    @property
    def critical(self) -> bool:
        s = self.state
        return max(s.phone_level, s.drink_level, s.smoke_level) >= 2

    @property
    def warning(self) -> bool:
        s = self.state
        return max(s.phone_level, s.drink_level, s.smoke_level) >= 1

    def recalibrate(self, now: float = 0.0):
        if self.pd is None:
            return
        self._need_down = bool(self.live and not self.pd.calib.sign_detected)
        self.pd.start_calibration(self._last_t if self._last_t else now, with_down=self._need_down)

    def process(self, frame, now: float):
        """Analyse one frame (BGR, same orientation as shown). Returns the feed entries (label, colour, detail)."""
        entries = []
        snap = frame.copy()
        idx = self._idx
        self._idx += 1
        self._last_t = now
        face_found = False
        self.detections = []
        s = self.state

        if self.pd is not None:
            try:
                r = self.pd.process(snap, now, idx)
            except Exception as exc:
                print(f"[phone/drink] stopped: {exc}")
                self._drop_pd()
            else:
                face_found = face_found or r.face.found
                s.phone_level, s.phone_subtype, s.phone_s = r.phone.level, r.phone.subtype, r.phone.duration
                s.drink_level, s.drink_s, s.drink_count = r.drink.level, r.drink.duration, r.drink.count_window
                self._calib_progress = r.calib_progress
                self._drink_diag = (r.drink.n_containers, r.drink.near, r.drink.hand_ok, r.drink.head_back,
                                    r.pitch_down)
                self.detections += [(d.box, d.label, d.conf, BOX_COLORS.get(d.kind, ui.WHITE)) for d in r.detections]
                entries += self._pd_entries(r)
        if self.sm is not None:
            try:
                r = self.sm.process(snap, now, idx)
            except Exception as exc:
                print(f"[smoking] stopped: {exc}")
                self._drop_sm()
            else:
                face_found = face_found or r.face.found
                s.smoke_level, s.smoke_s, s.smoke_puffs = r.smoking.level, r.smoking.duration, r.smoking.puff_count
                self.detections += [(d.box, d.label, d.conf, BOX_COLORS["cigarette"]) for d in r.detections]
                entries += self._sm_entries(r)
        s.face_found = face_found
        return entries

    def _drop_pd(self):
        self.pd = None
        self._need_down = False
        s = self.state
        s.phone_level = s.drink_level = s.drink_count = 0
        s.phone_subtype = ""
        s.phone_s = s.drink_s = 0.0

    def _drop_sm(self):
        self.sm = None
        s = self.state
        s.smoke_level = s.smoke_puffs = 0
        s.smoke_s = 0.0

    def _pd_entries(self, r):
        out = []
        for e in r.events:
            kind = e["type"]
            if kind == "calibration_done":
                out.append(("PHONE/DRINK CALIBRATED", ui.CYAN, ""))
                if self.pd.calib.sign_detected and not self._profile_saved:
                    try:
                        self.pd.calib.save_profile(self.profile_path)
                        self._profile_saved = True
                        print(f"[phone/drink] calibration profile saved: {self.profile_path}")
                    except OSError as exc:
                        print(f"[phone/drink] profile not saved: {exc}")
            elif kind == "phone_level":
                label = PHONE_LABELS.get(e["subtype"], "PHONE")
                out.append((label, ui.ORANGE if e["level"] < 2 else ui.RED, f"{e['duration']:.1f}s"))
            elif kind == "phone_end":
                out.append(("PHONE ENDED", ui.GREEN, f"{e['duration']:.1f}s"))
            elif kind == "drink_start":
                out.append(("DRINKING", ui.ORANGE, ""))
            elif kind == "drink_prolonged":
                out.append(("DRINKING - PROLONGED", ui.ORANGE, f"{e['duration']:.1f}s"))
            elif kind == "drink_repeated":
                out.append(("REPEATED DRINKING", ui.ORANGE, f"{self.state.drink_count} sips in 60 s"))
        if self.pd.calib.warning:
            print(f"[phone/drink] {self.pd.calib.warning}")
            self.pd.calib.warning = ""
            out.append(("CALIB: HEAD NOT LOWERED", ui.ORANGE, "press R to retry"))
        return out

    def _sm_entries(self, r):
        out = []
        for e in r.events:
            kind = e["type"]
            if kind == "smoke_start":
                out.append(("CIGARETTE", ui.ORANGE, ""))
            elif kind == "smoke_prolonged":
                out.append(("SMOKING - PROLONGED", ui.RED, f"{e['duration']:.1f}s"))
            elif kind == "smoke_repeated":
                out.append(("SMOKING - REPEATED", ui.RED, f"{self.state.smoke_puffs} puffs in 60 s"))
        return out

    def banners(self, now: float, blink: float, skip_phone: bool = False):
        """Entries (severity, title, subtitle, colour, alpha) in the scale used by the ADAS banners."""
        s = self.state
        out = []
        if s.phone_level >= 1 and not skip_phone:
            sub_type = s.phone_subtype or "use"
            if s.phone_level >= 2:
                out.append((40, PHONE_LABELS_L2.get(sub_type, "PHONE - EYES ON THE ROAD!"),
                            f"Phone detected for {s.phone_s:.1f}s", ui.RED, blink))
            else:
                hint = "hand at the ear, phone probably hidden" if sub_type == "call_probable" else "keep your eyes on the road"
                out.append((26, PHONE_LABELS.get(sub_type, "PHONE"), f"{s.phone_s:.1f}s - {hint}", ORANGE_BANNER, 0.6))
        if s.drink_level >= 1:
            repeat = self.pd.cfg["drink"]["repeat_count"] if self.pd is not None else 3
            if s.drink_level >= 2:
                out.append((30, "DRINKING - BOTH HANDS ON THE WHEEL!", f"{s.drink_s:.1f}s", DEEP_ORANGE, blink))
            elif s.drink_count >= repeat and s.drink_s <= 0.0:
                out.append((14, "REPEATED DRINKING", f"{s.drink_count} sips in the last 60 s", ORANGE_BANNER, 0.6))
            else:
                out.append((12, "DRINKING", f"{s.drink_count} sip(s) in the last 60 s", ORANGE_BANNER, 0.6))
        if s.smoke_level >= 1:
            if s.smoke_level >= 2:
                out.append((44, "SMOKING - PUT IT OUT!", f"repeated or prolonged use - {s.smoke_puffs} puffs in 60 s",
                            ui.RED, blink))
            else:
                out.append((22, "CIGARETTE DETECTED", f"{s.smoke_s:.1f}s - no smoking while driving", ORANGE_BANNER, 0.6))
        return out

    def pick_sound(self, current):
        s = self.state
        wanted = []
        if s.phone_level >= 1:
            wanted.append("phone_critical" if s.phone_level >= 2 else "phone")
        if s.drink_level >= 1:
            wanted.append("drink_2" if s.drink_level >= 2 else "drink")
        if s.smoke_level >= 1:
            wanted.append("smoking_2" if s.smoke_level >= 2 else "smoking")
        best = current
        for name in wanted:
            if best is None or PATTERNS[name][0] > PATTERNS[best][0]:
                best = name
        return best

    def draw_detections(self, frame):
        for box, label, conf, color in self.detections:
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(y1 - 6, 12)), ui.FONT, 0.5, color, 1)

    def draw_status(self, frame):
        h, w = frame.shape[:2]
        x0 = 340
        x1 = w - 320 if h >= 560 else w - 10
        if x1 - x0 < 270:
            return
        ui.draw_transparent_panel(frame, x0, h - 32, x1 - x0, 24, ui.BLACK, 0.6)
        if self.debug and self._drink_diag is not None:
            n, near, hand, back, pitch = self._drink_diag
            yn = lambda v: "YES" if v else "no"
            pit = "--" if pitch is None else f"{pitch:+.0f}"
            ui.draw_transparent_panel(frame, x0, h - 58, x1 - x0, 24, ui.BLACK, 0.6)
            cv2.putText(frame, f"DRINK dbg: containers={n} near_mouth={yn(near)} hand={yn(hand)} head_back={yn(back)} pitch={pit}",
                        (x0 + 8, h - 41), ui.FONT, 0.42, ui.YELLOW, 1)
        s = self.state
        items = []
        if self.pd is None:
            items += [("PHONE: OFF", ui.GREY), ("DRINK: OFF", ui.GREY)]
        elif self.calibrating:
            items += [("PHONE: CALIB", ui.CYAN), ("DRINK: CALIB", ui.CYAN)]
        else:
            tag = PHONE_SHORT.get(s.phone_subtype, "") if s.phone_level else ""
            items.append((f"PHONE: {tag} {s.phone_s:.0f}s" if s.phone_level else "PHONE: OK", self._level_color(s.phone_level)))
            items.append((f"DRINK: {s.drink_count}/60s", self._level_color(s.drink_level)))
        if self.sm is None:
            items.append(("SMOKE: OFF", ui.GREY))
        else:
            txt = {0: "SMOKE: OK", 1: "SMOKE: CIG", 2: "SMOKE: REPEAT"}[min(2, s.smoke_level)]
            items.append((txt, self._level_color(s.smoke_level)))
        cell = (x1 - x0) / 3.0
        for i, (text, color) in enumerate(items):
            scale = 0.45
            while scale > 0.3 and ui.text_width(text, scale) > cell - 12:
                scale -= 0.03
            cv2.putText(frame, text, (int(x0 + 8 + i * cell), h - 14), ui.FONT, scale, color, 1)

    def draw_calibration(self, frame):
        h, w = frame.shape[:2]
        pw, ph = 500, 120
        x, y = (w - pw) // 2, int(h * 0.12)
        ui.draw_transparent_panel(frame, x, y, pw, ph, ui.BLACK, 0.7)
        cv2.rectangle(frame, (x, y), (x + pw, y + ph), ui.WHITE, 1)
        ui.put_text_centered(frame, "PHONE / DRINK CALIBRATION", w / 2, y + 32, 0.8, ui.WHITE, 2)
        phase = self.pd.calib.phase if self.pd is not None else "idle"
        if not self.state.face_found:
            msg, color = "No face detected - face the camera", ui.ORANGE
        elif phase == "down":
            msg, color = "Step 2/2: LOWER your head (look at your knees)", ui.YELLOW
        else:
            msg, color = "Step 1/2: look straight ahead, head upright", ui.GREY
        ui.put_text_centered(frame, msg, w / 2, y + 60, 0.55, color, 1)
        prog = self._calib_progress if phase in ("neutral", "down") else 0.0
        ui.draw_progress_bar(frame, x + 30, y + 78, pw - 60, 18, prog, fill_color=ui.CYAN, text=f"{int(prog * 100)}%")
        ui.put_text_centered(frame, "(done once: the head-down step is skipped on later runs)", w / 2, y + 112, 0.4,
                             (150, 150, 150), 1)

    @staticmethod
    def _level_color(level: int):
        return ui.RED if level >= 2 else (ui.ORANGE if level == 1 else ui.GREEN)

    def close(self):
        for mon in (self.pd, self.sm):
            if mon is not None:
                try:
                    mon.close()
                except Exception as exc:
                    print(f"[behaviors] close: {exc}")
        if self.shared is not None:
            self.shared.close()