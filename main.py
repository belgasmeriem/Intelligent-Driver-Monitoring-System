"""
Advanced Driver Monitoring System (ADAS)  -  version avec HEAD DROP / HEAD NODDING

Features:
- Drowsiness Detection (EAR + blink blendshapes)
- Microsleep Detection
- Yawning Detection (MAR + jaw open)
- Head Pose Estimation (solvePnP, relative to a calibrated neutral position)
- HEAD DROP detection        (head held down >= 3 s)
- HEAD NODDING detection     (2 nods within 60 s)
- SLEEP POSTURE fusion       (head down + eyes closed)
- Gaze / Attention Monitoring, PERCLOS, Fatigue Analysis
- HANDS-OFF-WHEEL detection from a second (rear) camera, shown as a small picture-in-picture
- PHONE (call / in hand), DRINKING and CIGARETTE detection from the front camera (driver_behaviors.py)
- Non-blocking audio alerts, a different sound for each alert

Tech Stack: Python, OpenCV, MediaPipe, NumPy, PySide6 (cockpit interface)

Usage:
    python main.py                 # PySide6 cockpit interface (pages Live + Statistiques)
    python main.py --cv            # the original OpenCV window (R / M / V / C keys)
    python main.py --demo          # scripted demo, no camera needed in the cockpit interface
    python main.py --fake          # cockpit with fake states (no camera, no model): to tune the display

Original author: Sai Sourav Panigrahi
Head drop / nodding logic: "Drowsiness-Detection-Mediapipe-HeadPose" (head_pose.py, head_drop.py)
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))   # the hands-off package (dms) lives in src/

import ui
from audio_alerts import AlertSounds
from driver_behaviors import BehaviorMonitor
from head_drop import HEAD_DOWN, HEAD_DROP, HEAD_NODDING, HeadDropConfig, HeadDropDetector
from head_down_cause import PHONE, SLEEP, UNKNOWN, CauseConfig, HeadDownClassifier
from face_tilt import FaceTilt
from head_pose import HeadCalibrator, HeadPoseEstimator, classify_head_pose
from dms.calibration.wheel_zone import calibrate_interactively
from wheel import (HANDS_MESSAGES, LEVEL_COLORS, RearSource, WheelMonitor, build_hands_detector, demo_zone,
                   ensure_zone, load_config, synthetic_rear, zone_file)
from metrics import (
    LEFT_EYE, LEFT_IRIS, MOUTH_OUTLINE, RIGHT_EYE, RIGHT_IRIS, PerclosWindow,
    classify_gaze, compute_ear, compute_mar, gaze_ratio, get_blendshape_score, iris_center,
)

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task")

# Eye thresholds
EAR_THRESHOLD = 0.20
BLINK_THRESHOLD = 0.60

# Yawning thresholds
MAR_THRESHOLD = 0.60
JAW_OPEN_THRESHOLD = 0.40
YAWN_DURATION_THRESH = 1.0  # seconds to confirm a yawn

# Time thresholds
DROWSY_TIME = 1.5
MICROSLEEP_TIME = 3.0
AWAY_TIME_THRESH = 2.0
FACE_LOST_GRACE = 0.5       # seconds: short detection drop-outs do not reset the eye timers

# Gaze thresholds (iris position between the eye corners, 0.5 = straight ahead)
GAZE_LEFT_RATIO = 0.40
GAZE_RIGHT_RATIO = 0.60

# Head pose thresholds (degrees, relative to the calibrated neutral position)
HEAD_PITCH_DEG = 15.0
HEAD_YAW_DEG = 20.0
HEAD_ROLL_DEG = 20.0
HEAD_WARN_S = 1.5           # head down this long -> early warning (before HEAD DROP at 3 s)
SLEEP_POSTURE_HEAD_S = 1.0  # head down + eyes closed for this long -> SLEEP POSTURE
PHONE_WARN_S = 1.0          # head down + eyes open on a screen this long -> PHONE DISTRACTION
CALIB_SECONDS = 2.0

# Head-down cause (phone or asleep ?)
EYELID_FOLLOW = 0.35        # eyelids follow the eyes when looking down: this share of eyeLookDown is removed from the blink score
LOOK_DOWN_MIN = 0.40        # eyes looking down at least this much (and eyelids not really closed) -> not a closed-eye frame

FONT = ui.FONT


# ==========================================
# VIDEO SOURCE
# ==========================================
class FrameSource:
    """Webcam, video file, or a still image repeated (handy for tests).

    `t` is in seconds. For a webcam it is the real clock; for a file it is frame_index / fps, so the
    time-based thresholds behave the same however fast the file is processed.
    """

    IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")

    def __init__(self, camera: int = 0, video: str | None = None, width: int = 1280, height: int = 720):
        self.live = video is None
        self._image = None
        self._cap = None
        self._idx = 0
        self._fps = 30.0
        self._t0 = time.monotonic()
        if video and video.lower().endswith(self.IMAGE_EXT):
            self._image = cv2.imread(video)
            if self._image is None:
                raise RuntimeError(f"Cannot read image: {video}")
        elif video:
            self._cap = cv2.VideoCapture(video)
            self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        else:
            self._cap = cv2.VideoCapture(camera)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if self._cap is not None and not self._cap.isOpened():
            raise RuntimeError("Cannot open camera" if self.live else f"Cannot open video: {video}")

    def read(self):
        if self._image is not None:
            frame, ok = self._image.copy(), True
        else:
            ok, frame = self._cap.read()
        if not ok:
            return False, None, 0.0
        t = (time.monotonic() - self._t0) if self.live else self._idx / self._fps
        self._idx += 1
        return True, frame, t

    def release(self):
        if self._cap is not None:
            self._cap.release()


# ==========================================
# DEMO SCRIPT  (--demo : preview the alerts without moving your head)
# ==========================================
class DemoScript:
    """Scripted scenario, looping every 44 s. Shows BOTH causes of a lowered head:
        3 - 10 s  PHONE : slow, voluntary head down, eyes open and looking at a screen
       13 - 17 s  two quick NODS
       21 - 29 s  ASLEEP : fast passive fall, eyes close  ->  SLEEP POSTURE, then HEAD DROP
    HANDS (rear camera) : off the wheel 22 - 29.5 s (together with the sleep episode -> NO CONTROL)
                          and 33 - 42 s alone (levels 1, 2, 3 at 2 s, 4 s, 7 s)
    """

    PITCH_KEYS = [(0, 0), (3.0, 0), (3.8, 24), (10.0, 24), (10.6, 0), (13.0, 0), (13.3, 25), (13.9, 25), (14.3, 0),
                  (16.0, 0), (16.3, 25), (16.9, 25), (17.3, 0), (21.0, 0), (21.3, 33), (28.5, 36), (29.2, 0), (32.0, 0)]
    # (time, eyelid closure 0..1) -- while looking at the phone the lids are half lowered (0.35), not closed
    CLOSURE_KEYS = [(0, 0.05), (3.0, 0.05), (3.8, 0.35), (10.0, 0.35), (10.6, 0.05), (22.5, 0.05), (23.0, 0.85), (28.0, 0.85),
                    (28.6, 0.05), (32.0, 0.05)]
    LOOK_KEYS = [(0, 0.0), (3.0, 0.0), (3.8, 0.70), (10.0, 0.70), (10.6, 0.0), (32.0, 0.0)]
    PERIOD = 44.0
    HANDS_OFF = [(22.0, 29.5), (33.0, 42.0)]

    def hands_on(self, t: float) -> bool:
        tt = t % self.PERIOD
        return not any(a <= tt < b for a, b in self.HANDS_OFF)

    @staticmethod
    def _interp(keys, t):
        xs, ys = zip(*keys)
        return float(np.interp(t, xs, ys))

    def sample(self, t: float):
        """-> (pitch deg, eyelid closure, eyes-looking-down)"""
        tt = t % self.PERIOD
        return self._interp(self.PITCH_KEYS, tt), self._interp(self.CLOSURE_KEYS, tt), self._interp(self.LOOK_KEYS, tt)


# ==========================================
# THE MONITOR
# ==========================================
class DriverMonitor:
    def __init__(self, detector, sounds: AlertSounds, args, wheel: WheelMonitor | None = None,
                 rear_requested: bool = False, rear_msg: str = "", extra: BehaviorMonitor | None = None):
        self.detector = detector
        self.extra = extra
        self.wheel = wheel
        self.rear_requested = rear_requested or wheel is not None
        self.rear_msg = rear_msg
        self.rear_scale = float(getattr(args, "rear_size", 0.25))
        self.rear_visible = True
        self.rear_frame = None
        self.rear_raw = None
        self._hands_announced = 0
        self.sounds = sounds
        self.args = args
        self.pose_est = HeadPoseEstimator(smoothing=0.5)
        self.calib = HeadCalibrator(duration_s=CALIB_SECONDS)
        self.hd = HeadDropDetector(HeadDropConfig(
            nod_deg=args.nod_deg, head_down_s=args.head_down_seconds, nods_for_alert=args.nods_for_alert))
        self.perclos = PerclosWindow(60.0)
        self.cause_clf = HeadDownClassifier(CauseConfig(decide_by_s=args.head_down_seconds))
        self.face_tilt = FaceTilt()
        self.tilt = 0.0
        self.demo = DemoScript() if args.demo else None
        self.demo_t0: float | None = None
        if self.demo:
            self.calib.force(0.0, 0.0, 0.0)
        # --- interface PySide6 (cockpit/) : en mode ui_mode, _draw() ne dessine plus les panneaux OpenCV,
        #     l'interface lit les valeurs ci-dessous. Valeur par defaut False = main.py se comporte comme avant.
        self.ui_mode = False
        self.last_px = None
        self.last_landmarks = None
        self.last_calibrating = False
        self.last_away = 0.0

        # state (same names as the original project)
        self.closed_start = None
        self.driver_state = "NORMAL"
        self.yawn_start = None
        self.is_yawning = False
        self.yawn_count = 0
        self.away_start = None
        self.attention_score = 100.0
        self.fatigue_score = 0.0
        self.last_face_t = -1e9
        self.prev_t: float | None = None
        self.prev_wall = time.perf_counter()
        self.fps = 0.0
        # new state
        self.events = deque(maxlen=8)
        self._prev = {"state": "NORMAL", "hd": "OK", "sleep": False, "phone": False, "away": False, "cause": "NONE", "phone_crit": False, "nocontrol": False}
        self._drop_pending = False
        self.csv = None
        if args.log:
            self._csv_file = open(args.log, "w", newline="", encoding="utf-8")
            self.csv = csv.writer(self._csv_file)
            self.csv.writerow(["time_s", "event", "detail"])
        # per-frame values used by the drawing code
        self._reset_frame_values()

    # ----------------------------------------------------------------------------- helpers
    def _reset_frame_values(self):
        self.avg_ear = self.mar = self.jaw_open = 0.0
        self.pitch_rel = self.yaw_rel = self.roll_rel = None
        self.gaze_distraction = "FORWARD"
        self.head_pose_state = "HEAD FORWARD"
        self.eye_closed_duration = 0.0
        self.yawn_progress = 0.0
        self.phone_distraction = False
        self.sleep_posture = False
        self.phone_critical = False
        self.drop_alert = False
        self.hands_level = 0
        self.hands_on = True
        self.hands_off_s = 0.0
        self.no_control = False
        self.closure = None
        self.look_down = 0.0
        self.cause = None
        self.hd_state = None
        self.face = False

    def log_event(self, now: float, label: str, color, detail: str = ""):
        self.events.append((f"{now:6.1f}s", label, color))
        print(f"[{now:7.2f}s] {label} {detail}".rstrip())
        if self.csv:
            self.csv.writerow([f"{now:.2f}", label, detail])
            self._csv_file.flush()

    def recalibrate(self, now: float = 0.0):
        self.calib.reset()
        self.hd.reset()
        self.cause_clf.reset()
        self.face_tilt.reset()
        self.pose_est.reset()
        if self.extra is not None:
            self.extra.recalibrate(now)
        self.log_event(now, "RECALIBRATION", ui.CYAN)

    # ----------------------------------------------------------------------------- hands (rear camera)
    def _update_hands(self, now: float, rear_frame, fresh: bool, lost: bool):
        self.rear_raw = rear_frame
        self.rear_frame = rear_frame
        wm = self.wheel
        if wm is None:
            return
        forced = None
        if self.demo:                                   # scripted hands, drawn on a synthetic rear view if no real one
            if self.demo_t0 is None:
                self.demo_t0 = now
            forced = self.demo.hands_on(now - self.demo_t0)
            if rear_frame is None:
                self.rear_frame = synthetic_rear(640, 360, forced, now)
        event = wm.update(rear_frame, int(now * 1000), fresh, lost, forced)
        self.hands_level, self.hands_on, self.hands_off_s = wm.level, wm.on_wheel, wm.off_s
        if wm.off_s == 0.0 and wm.on_wheel:
            self._hands_announced = 0
        if self.hands_level > self._hands_announced:
            self._hands_announced = self.hands_level
            self.fatigue_score = min(100.0, self.fatigue_score + 3.0)
            self.log_event(now, f"HANDS OFF L{self.hands_level}", ui.ORANGE if self.hands_level < 3 else ui.RED,
                           f"{wm.off_s:.1f}s - {HANDS_MESSAGES[self.hands_level][0]}")
        if event is not None:
            self._hands_announced = 0
            self.log_event(now, "HANDS ON WHEEL", ui.GREEN, f"back after {event.duree_s:.1f}s")

    # ----------------------------------------------------------------------------- one frame
    def process(self, frame, now: float, rear_frame=None, rear_fresh: bool = False, rear_lost: bool = False):
        """Analyse one (already mirrored) front BGR frame (+ the latest rear-camera frame), draw the dashboard, return it."""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        wall = time.perf_counter()
        inst = 1.0 / max(wall - self.prev_wall, 1e-6)
        self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self.prev_wall = wall
        dt = 1 / 30 if self.prev_t is None else min(max(now - self.prev_t, 1e-3), 0.25)
        self.prev_t = now

        self._reset_frame_values()
        self._update_hands(now, rear_frame, rear_fresh, rear_lost)
        if self.extra is not None:
            for label, color, detail in self.extra.process(frame, now):
                self.log_event(now, label, color, detail)
        px = None
        eye_closed = False
        landmarks = results.face_landmarks[0] if results.face_landmarks else None
        self.face = landmarks is not None

        if landmarks is not None:
            self.last_face_t = now
            px = np.array([[l.x * w, l.y * h, l.z * w] for l in landmarks])

            # ---- eyes & blendshapes
            left_pts = [(landmarks[i].x, landmarks[i].y) for i in LEFT_EYE]
            right_pts = [(landmarks[i].x, landmarks[i].y) for i in RIGHT_EYE]
            self.avg_ear = (compute_ear(left_pts) + compute_ear(right_pts)) / 2.0
            left_blink = right_blink = 0.0
            have_bs = bool(results.face_blendshapes)
            if have_bs:
                bs = results.face_blendshapes[0]
                left_blink = get_blendshape_score(bs, "eyeBlinkLeft")
                right_blink = get_blendshape_score(bs, "eyeBlinkRight")
                self.jaw_open = get_blendshape_score(bs, "jawOpen")
                self.look_down = (get_blendshape_score(bs, "eyeLookDownLeft") + get_blendshape_score(bs, "eyeLookDownRight")) / 2.0
            eye_closed = (self.avg_ear < EAR_THRESHOLD) or (left_blink > BLINK_THRESHOLD and right_blink > BLINK_THRESHOLD)
            if have_bs:
                # when we look down the eyelids follow the eyes: that is NOT a closed eye (reading the phone != microsleep)
                self.closure = min(1.0, max(0.0, (left_blink + right_blink) / 2.0 - EYELID_FOLLOW * self.look_down))
                if self.look_down >= LOOK_DOWN_MIN and self.closure < 0.5:
                    eye_closed = False
            else:
                self.closure = 1.0 if eye_closed else 0.0

        # demo mode: scripted head pitch and eye closure
        demo_pitch = None
        if self.demo:
            if self.demo_t0 is None:
                self.demo_t0 = now
            demo_pitch, self.closure, self.look_down = self.demo.sample(now - self.demo_t0)
            eye_closed = self.closure >= 0.5

        face_ok = self.face or (now - self.last_face_t) <= FACE_LOST_GRACE or self.demo is not None
        calibrating = not self.calib.done

        # ---- drowsiness (EAR & blinks)
        if face_ok:
            if self.face or self.demo:
                self.perclos.add(now, eye_closed)
            if eye_closed:
                if self.closed_start is None:
                    self.closed_start = now
                self.eye_closed_duration = now - self.closed_start
            else:
                self.closed_start = None
            if self.eye_closed_duration > MICROSLEEP_TIME:
                self.driver_state = "MICROSLEEP"
                self.fatigue_score = min(100.0, self.fatigue_score + 30.0 * dt)
            elif self.eye_closed_duration > DROWSY_TIME:
                self.driver_state = "DROWSY"
                self.fatigue_score = min(100.0, self.fatigue_score + 15.0 * dt)
            else:
                self.driver_state = "NORMAL"
                self.fatigue_score = max(0.0, self.fatigue_score - 3.0 * dt)
        else:
            self.closed_start = None
            self.driver_state = "NO FACE"
            self.away_start = None

        # ---- yawning (MAR + jaw open)
        if landmarks is not None:
            self.mar = compute_mar(landmarks)
            self.yawn_progress = min(1.0, self.jaw_open / JAW_OPEN_THRESHOLD)
            if self.mar > MAR_THRESHOLD or self.jaw_open > JAW_OPEN_THRESHOLD:
                if self.yawn_start is None:
                    self.yawn_start = now
                elif now - self.yawn_start > YAWN_DURATION_THRESH and not self.is_yawning:
                    self.is_yawning = True
                    self.yawn_count += 1
                    self.fatigue_score = min(100.0, self.fatigue_score + 5.0)
                    self.log_event(now, "YAWN", ui.ORANGE, f"#{self.yawn_count}")
                    self.sounds.request("yawn")
            else:
                self.yawn_start = None
                self.is_yawning = False

        # ---- head pose (solvePnP) + calibration
        pose = self.pose_est.estimate(px, w, h) if px is not None else None
        if calibrating:
            held = self.extra is not None and self.extra.hold_main
            if not held and self.calib.add(now, pose if self.face else None):
                self.hd.reset()
                n = self.calib.neutral
                self.log_event(now, "CALIBRATED", ui.CYAN, f"neutral pitch {n[0]:+.1f} yaw {n[1]:+.1f} roll {n[2]:+.1f}")
                self.sounds.request("calibrated")
            self.head_pose_state = "CALIBRATING"
        else:
            rel = self.calib.relative(pose)
            if rel is not None:
                self.pitch_rel, self.yaw_rel, self.roll_rel = rel
                self.head_pose_state = classify_head_pose(*rel, HEAD_PITCH_DEG, HEAD_YAW_DEG, HEAD_ROLL_DEG)
            elif self.face:
                self.head_pose_state = "HEAD TURNED"  # pose rejected by the solver: head turned a lot
            if demo_pitch is not None:
                self.pitch_rel = demo_pitch
                self.head_pose_state = classify_head_pose(demo_pitch, self.yaw_rel or 0.0, self.roll_rel or 0.0,
                                                          HEAD_PITCH_DEG, HEAD_YAW_DEG, HEAD_ROLL_DEG)

            # ---- HEAD DROP / NODDING (logic of the head-drop project)
            self.hd_state = self.hd.update(now, self.pitch_rel)
            for ev in self.hd_state.events:
                if ev == "nod":
                    self.fatigue_score = min(100.0, self.fatigue_score + 4.0)
                    self.log_event(now, "NOD", ui.ORANGE, f"{self.hd_state.nods_in_window} in 60 s")
                elif ev == "head_drop":
                    # the cause is decided just after this loop: the log line is written there
                    self._drop_pending = True
                elif ev == "head_drop_end":
                    self.log_event(now, "HEAD UP AGAIN", ui.GREEN)
            if self.hd_state.status == HEAD_NODDING and self._prev["hd"] != HEAD_NODDING:
                self.log_event(now, "HEAD NODDING", ui.ORANGE, f"{self.hd_state.nods_in_window} nods")
            if self.hd_state.status == HEAD_DROP and self._prev["cause"] == SLEEP:
                self.fatigue_score = min(100.0, self.fatigue_score + 10.0 * dt)
            self._prev["hd"] = self.hd_state.status

        hd = self.hd_state
        down_s = hd.down_s if hd else 0.0

        # ---- WHY is the head down?  phone (eyes open, looking at a screen)  or  asleep (eyes closing, passive fall)
        head_down = bool(hd and down_s > 0.0)
        context = max(self.fatigue_score / 60.0, self.perclos.value / 20.0,
                      0.8 * (hd.nods_in_window if hd else 0) / max(1, self.args.nods_for_alert))
        self.tilt = self.face_tilt.update(now, bool(self.face), px, self.pitch_rel)
        if self.demo is not None and self.pitch_rel is not None:      # demo : pas de landmarks, on déduit du pitch simulé
            self.tilt = min(1.0, max(0.0, (self.pitch_rel - 28.0) / 20.0))
        cs = self.cause_clf.update(now, self.pitch_rel, self.face or self.demo is not None, self.closure,
                                   self.look_down, head_down, min(1.0, context), self.tilt)
        self.cause = cs
        if cs.changed and cs.cause in (PHONE, SLEEP):
            self.log_event(now, "CAUSE: " + ("PHONE" if cs.cause == PHONE else "ASLEEP"),
                           ui.ORANGE if cs.cause == PHONE else ui.RED, cs.reason)
        cause = cs.cause
        self._prev["cause"] = cause
        if self._drop_pending:
            self._drop_pending = False
            if cause == SLEEP:
                self.fatigue_score = min(100.0, self.fatigue_score + 10.0)
                self.log_event(now, "HEAD DROP", ui.RED, f"head down {down_s:.1f}s, asleep")
        # HEAD DROP (wake up) only when the head fell because of sleep; a phone is a distraction, not a sleep alert
        drop_alert = bool(hd and hd.status == HEAD_DROP and cause == SLEEP)
        self.drop_alert = drop_alert

        # ---- fusion: head down AND the cause is sleep AND eyes really closed = sleep posture
        self.sleep_posture = bool(cause == SLEEP and down_s >= SLEEP_POSTURE_HEAD_S and cs.closed >= 0.6)

        # ---- gaze
        if landmarks is not None:
            ratio = gaze_ratio(landmarks)
            self.gaze_distraction = "FORWARD" if eye_closed else classify_gaze(ratio, GAZE_LEFT_RATIO, GAZE_RIGHT_RATIO)
            if self.gaze_distraction == "FORWARD" and not eye_closed and self.look_down >= LOOK_DOWN_MIN:
                self.gaze_distraction = "LOOKING DOWN"

        # ---- attention & phone distraction
        away_duration = 0.0
        if not calibrating and face_ok:
            is_distracted = (self.head_pose_state not in ("HEAD FORWARD", "HEAD UP")) or (self.gaze_distraction != "FORWARD")
            # phone = head down, eyes OPEN and looking down at a screen (decided by the cause classifier)
            self.phone_distraction = bool(cause == PHONE and down_s >= PHONE_WARN_S)
            self.phone_critical = bool(self.phone_distraction and down_s >= self.args.head_down_seconds)
            if is_distracted:
                if self.away_start is None:
                    self.away_start = now
                away_duration = now - self.away_start
                self.attention_score = max(0.0, self.attention_score - 15.0 * dt)
            else:
                self.away_start = None
                self.attention_score = min(100.0, self.attention_score + 15.0 * dt)
        # the phone / sleep alerts already say "eyes off the road": no second alert on top of them
        away_alarm = away_duration > AWAY_TIME_THRESH and cause not in (PHONE, SLEEP)

        if self.hands_level >= 1:
            self.attention_score = max(0.0, self.attention_score - 6.0 * dt)

        # ---- fusion: asleep / unresponsive AND hands off the wheel = nobody is driving
        self.no_control = bool(self.hands_level >= 1 and (self.sleep_posture or self.drop_alert
                                                          or self.driver_state == "MICROSLEEP"))
        if self.no_control and not self._prev["nocontrol"]:
            self.log_event(now, "NO CONTROL", ui.RED, "driver unresponsive + hands off the wheel")
        self._prev["nocontrol"] = self.no_control

        # ---- one-shot events for the feed
        if self.driver_state != self._prev["state"] and self.driver_state in ("DROWSY", "MICROSLEEP"):
            self.log_event(now, self.driver_state, ui.ORANGE if self.driver_state == "DROWSY" else ui.RED,
                           f"eyes closed {self.eye_closed_duration:.1f}s")
        self._prev["state"] = self.driver_state
        if self.sleep_posture and not self._prev["sleep"]:
            self.log_event(now, "SLEEP POSTURE", ui.RED, "head down + eyes closed")
        self._prev["sleep"] = self.sleep_posture
        if self.phone_distraction and not self._prev["phone"]:
            self.log_event(now, "PHONE DISTRACTION", ui.ORANGE, f"head down {down_s:.1f}s, eyes open")
        self._prev["phone"] = self.phone_distraction
        if self.phone_critical and not self._prev["phone_crit"]:
            self.log_event(now, "PHONE - EYES OFF ROAD", ui.RED, f"{down_s:.1f}s")
        self._prev["phone_crit"] = self.phone_critical
        if away_alarm and not self._prev["away"]:
            self.log_event(now, "EYES OFF ROAD", ui.RED, f"{away_duration:.1f}s")
        self._prev["away"] = away_alarm

        # ---- sound: only the most important active alert plays
        if not calibrating:
            status = hd.status if hd else "OK"
            if self.no_control:
                sound = "no_control"
            elif self.sleep_posture:
                sound = "sleep_posture"
            elif self.drop_alert:
                sound = "head_drop"
            elif self.hands_level >= 3:
                sound = "hands_3"
            elif self.driver_state == "MICROSLEEP":
                sound = "microsleep"
            elif status == HEAD_NODDING:
                sound = "nodding"
            elif self.driver_state == "DROWSY":
                sound = "drowsy"
            elif self.hands_level == 2:
                sound = "hands_2"
            elif self.phone_critical:
                sound = "phone_critical"
            elif self.phone_distraction:
                sound = "phone"
            elif away_alarm:
                sound = "distraction"
            elif self.hands_level == 1:
                sound = "hands_1"
            elif status == HEAD_DOWN and down_s >= HEAD_WARN_S:
                sound = "head_down"
            else:
                sound = None
            if self.extra is not None:
                sound = self.extra.pick_sound(sound)
            self.sounds.request(sound)

        self.last_px, self.last_landmarks = px, landmarks
        self.last_calibrating, self.last_away = calibrating, away_duration
        if not self.ui_mode:                       # l'interface PySide6 dessine elle-meme (cockpit/)
            self._draw(frame, now, px, landmarks, calibrating, away_duration)
        return frame

    # ----------------------------------------------------------------------------- drawing
    def _draw(self, frame, now, px, landmarks, calibrating, away_duration):
        h, w = frame.shape[:2]
        hd = self.hd_state
        status = hd.status if hd else "OK"
        down_s = hd.down_s if hd else 0.0
        head_s = self.args.head_down_seconds
        extra = self.extra
        phone_seen = extra is not None and extra.phone_active

        if landmarks is not None:
            # face box, eyes, iris, mouth box (as in the original project)
            x_min, y_min = int(px[:, 0].min()), int(px[:, 1].min())
            x_max, y_max = int(px[:, 0].max()), int(px[:, 1].max())
            box_color = ui.WHITE
            if self.drop_alert or self.sleep_posture or self.phone_critical:
                box_color = ui.RED
            elif status in (HEAD_DOWN, HEAD_NODDING) or self.phone_distraction:
                box_color = ui.ORANGE
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), box_color, 2 if box_color != ui.WHITE else 1)
            for idx in LEFT_EYE + RIGHT_EYE:
                cv2.circle(frame, (int(px[idx, 0]), int(px[idx, 1])), 1, ui.YELLOW, -1)
            for iris in (LEFT_IRIS, RIGHT_IRIS):
                c = iris_center(landmarks, iris, w, h)
                cv2.circle(frame, (int(c[0]), int(c[1])), 3, ui.RED, -1)
            mx0 = int(min(px[i, 0] for i in MOUTH_OUTLINE)); mx1 = int(max(px[i, 0] for i in MOUTH_OUTLINE))
            my0 = int(min(px[i, 1] for i in MOUTH_OUTLINE)); my1 = int(max(px[i, 1] for i in MOUTH_OUTLINE))
            cv2.rectangle(frame, (mx0, my0), (mx1, my1), ui.RED if self.is_yawning else ui.GREEN, 1)
        if extra is not None:
            extra.draw_detections(frame)

        # ---- critical alerts: pulsing border + banner
        critical = (self.sleep_posture or self.drop_alert or self.phone_critical or self.no_control
                    or self.hands_level >= 3 or self.driver_state == "MICROSLEEP" or bool(extra and extra.critical))
        warning = (status == HEAD_NODDING or self.phone_distraction or self.hands_level >= 1
                   or bool(extra and extra.warning))
        if not calibrating:
            if critical:
                ui.draw_alert_border(frame, ui.RED, ui.pulse(now, 2.5, 0.15, 0.55))
            elif warning:
                ui.draw_alert_border(frame, ui.ORANGE, ui.pulse(now, 1.5, 0.10, 0.35))

        perclos = self.perclos.value
        head_color = ui.GREY
        head_text = self.head_pose_state
        if self.drop_alert:
            head_color, head_text = ui.RED, "HEAD DROP"
        elif self.phone_distraction:
            head_color, head_text = (ui.RED if self.phone_critical else ui.ORANGE), "HEAD DOWN - PHONE"
        elif status == HEAD_NODDING:
            head_color, head_text = ui.ORANGE, "HEAD NODDING"
        elif status == HEAD_DOWN and down_s >= HEAD_WARN_S:
            head_color = ui.ORANGE

        # ---- main status panel (top left)
        ui.draw_transparent_panel(frame, 10, 10, 320, 282, ui.BLACK, 0.6)
        cv2.putText(frame, "ADAS DRIVER MONITOR", (20, 35), FONT, 0.7, ui.WHITE, 2)
        cv2.line(frame, (15, 45), (320, 45), ui.WHITE, 1)
        state_color = ui.GREEN
        if self.driver_state == "DROWSY":
            state_color = ui.ORANGE
        elif self.driver_state == "MICROSLEEP":
            state_color = ui.RED
        elif self.driver_state == "NO FACE":
            state_color = ui.GREY
        cv2.putText(frame, f"STATE: {self.driver_state}", (20, 75), FONT, 0.8, state_color, 2)
        cv2.putText(frame, f"HEAD : {head_text}", (20, 105), FONT, 0.6, head_color, 1)
        cv2.putText(frame, f"GAZE : {self.gaze_distraction}", (20, 135), FONT, 0.6, ui.GREY, 1)
        cv2.putText(frame, f"PERCLOS : {perclos:.1f}%", (20, 165), FONT, 0.6, ui.CYAN, 1)
        needed = self.args.nods_for_alert
        cv2.putText(frame, "NODS  :", (20, 195), FONT, 0.6, ui.GREY, 1)
        ui.draw_nod_dots(frame, 125, 190, hd.nods_in_window if hd else 0, needed)
        cause = self.cause.cause if self.cause else "NONE"
        if cause == SLEEP:
            ctxt, ccol = "ASLEEP (eyes closing)", ui.RED
        elif cause == PHONE:
            ctxt, ccol = "PHONE (eyes open, down)", ui.ORANGE
        elif cause == UNKNOWN:
            ctxt, ccol = "ANALYSING...", ui.YELLOW
        else:
            ctxt, ccol = "-", ui.GREY
        cv2.putText(frame, f"CAUSE: {ctxt}", (20, 218), FONT, 0.5, ccol, 1)
        if self.wheel is not None and self.wheel.rear_ok:
            if self.hands_on:
                htxt, hcol = "ON WHEEL", ui.GREEN
            elif self.hands_level == 0:
                htxt, hcol = f"OFF {self.hands_off_s:.1f}s", ui.YELLOW
            else:
                htxt, hcol = f"OFF {self.hands_off_s:.1f}s  LEVEL {self.hands_level}", LEVEL_COLORS[self.hands_level]
        elif self.wheel is not None:
            htxt, hcol = "REAR CAM LOST", ui.GREY
        elif self.rear_requested:
            htxt, hcol = "DISABLED", ui.GREY
        else:
            htxt, hcol = "no rear camera", ui.GREY
        cv2.putText(frame, f"HANDS : {htxt}", (20, 243), FONT, 0.5, hcol, 1)
        cv2.putText(frame, f"FPS: {int(self.fps)}", (20, 269), FONT, 0.5, ui.GREEN, 1)
        cv2.putText(frame, "R head | C wheel | V/+/- rear | M mute | ESC", (122, 269), FONT, 0.38, (150, 150, 150), 1)

        # ---- metrics panel (top right)
        mx = w - 280
        ui.draw_transparent_panel(frame, mx, 10, 270, 215, ui.BLACK, 0.6)
        cv2.putText(frame, "METRICS", (mx + 10, 35), FONT, 0.6, ui.WHITE, 2)
        cv2.putText(frame, f"EAR: {self.avg_ear:.3f}", (mx + 10, 65), FONT, 0.5, ui.GREY, 1)
        cv2.putText(frame, f"MAR: {self.mar:.3f}", (mx + 10, 90), FONT, 0.5, ui.GREY, 1)
        yaw_txt = f"{self.yaw_rel:+.0f}" if self.yaw_rel is not None else "--"
        pit_txt = f"{self.pitch_rel:+.0f}" if self.pitch_rel is not None else "--"
        cv2.putText(frame, f"Yaw/Pitch: {yaw_txt}/{pit_txt}", (mx + 10, 115), FONT, 0.5, ui.GREY, 1)
        cv2.putText(frame, f"Yawn Count: {self.yawn_count}", (mx + 10, 140), FONT, 0.5, (255, 100, 100), 1)
        dcol = ui.RED if (self.drop_alert or self.phone_critical) else (ui.ORANGE if down_s >= HEAD_WARN_S else ui.GREY)
        cv2.putText(frame, f"Head Down: {down_s:.1f}s / {head_s:.0f}s", (mx + 10, 165), FONT, 0.5, dcol, 1)
        cv2.putText(frame, f"Nods (60s): {hd.nods_in_window if hd else 0}", (mx + 10, 190), FONT, 0.5, ui.GREY, 1)
        snd = "SOUND ON" if self.sounds.enabled else "SOUND OFF"
        cv2.putText(frame, snd, (mx + 175, 212), FONT, 0.4, ui.GREEN if self.sounds.enabled else (120, 120, 120), 1)

        # ---- progress bars (bottom left)
        draw = ui.draw_progress_bar
        ui.draw_transparent_panel(frame, 10, h - 175, 320, 165, ui.BLACK, 0.6)
        draw(frame, 20, h - 155, 200, 15, self.fatigue_score / 100.0, fill_color=ui.RED, text="Fatigue")
        draw(frame, 20, h - 125, 200, 15, self.attention_score / 100.0, fill_color=ui.GREEN, text="Attention")
        draw(frame, 20, h - 95, 200, 15, self.yawn_progress, fill_color=(255, 165, 0), text="Yawn Lvl")
        frac = down_s / head_s if head_s else 0.0
        bar_color = ui.GREEN if frac < 0.5 else (ui.ORANGE if frac < 1.0 else ui.RED)
        draw(frame, 20, h - 65, 200, 15, frac, fill_color=bar_color, text="Head Down")
        if down_s > 0:
            cv2.putText(frame, f"{down_s:.1f}s", (230, h - 53), FONT, 0.5, bar_color, 1)
        risk = self.cause.sleep_score if (self.cause and self.cause.cause != "NONE") else 0.0
        rcol = ui.RED if risk >= 0.5 else (ui.ORANGE if risk >= 0.3 else ui.GREEN)
        draw(frame, 20, h - 35, 200, 15, risk, fill_color=rcol, text="Sleep Risk")
        if self.cause and self.cause.cause == PHONE:
            cv2.putText(frame, "phone", (230, h - 23), FONT, 0.5, ui.ORANGE, 1)
        elif self.cause and self.cause.cause == SLEEP:
            cv2.putText(frame, "asleep", (230, h - 23), FONT, 0.5, ui.RED, 1)

        # ---- pitch gauge (right edge)
        if h >= 480:
            avail = (h - 136) - 235 - 62
            gh = int(max(80, min(240, avail)))
            gcolor = ui.RED if (self.drop_alert or self.phone_critical) else (ui.ORANGE if status in (HEAD_DOWN, HEAD_NODDING) else ui.GREEN)
            ui.draw_pitch_gauge(frame, w - 100, 235, gh, self.pitch_rel, self.args.nod_deg, gcolor,
                                active=not calibrating)

        # ---- event feed (bottom right)
        if h >= 560:
            ui.draw_event_feed(frame, w - 310, h - 126, 300, self.events)
        if extra is not None:
            extra.draw_status(frame)

        # ---- rear camera (small picture-in-picture, left column)
        self._draw_rear(frame, now)

        # ---- banners (top centre)
        if calibrating:
            if extra is not None and extra.hold_main:
                extra.draw_calibration(frame)
            else:
                ui.draw_calibration(frame, self.calib.progress, self.face)
        else:
            tscale = 0.95 if w >= 1100 else 0.7
            blink = ui.pulse(now, 2.0, 0.55, 0.85)
            lost = " (pose lost while head down)" if (hd and hd.face_lost_while_down) else ""
            banners = []   # (severity, title, subtitle, colour, alpha) : the two most severe are stacked
            if self.no_control:
                banners.append((100, "NO CONTROL!", "Driver asleep + hands off the wheel - PULL OVER NOW!", ui.RED, blink))
            else:
                if self.sleep_posture:
                    banners.append((90, "SLEEP POSTURE DETECTED", "Head down + eyes closed - PULL OVER NOW!", ui.RED, blink))
                elif self.drop_alert:
                    banners.append((70, "HEAD DROP - WAKE UP!", f"Head down for {down_s:.1f}s{lost}", ui.RED, blink))
                elif self.phone_critical:
                    banners.append((35, "PHONE USE - EYES ON THE ROAD!", f"Eyes open, looking down for {down_s:.1f}s",
                                    ui.RED, blink))
                elif status == HEAD_NODDING:
                    banners.append((50, "HEAD NODDING", f"{hd.nods_in_window} nods in 60 s - you are getting sleepy",
                                    (0, 110, 255), blink))
                elif self.phone_distraction and not phone_seen:
                    sub = f"Head down {down_s:.1f}s, eyes open - look at the road"
                    if self.hands_level >= 1:
                        sub = f"Head down {down_s:.1f}s - phone in hand? hands off the wheel"
                    banners.append((25, "PHONE DISTRACTION", sub, (0, 140, 255), 0.6))
                elif status == HEAD_DOWN and down_s >= HEAD_WARN_S:
                    banners.append((10, "HEAD DOWN", f"{down_s:.1f}s / {head_s:.0f}s - lift your head", (0, 140, 255), 0.6))
                if self.hands_level >= 1:
                    title, sub = HANDS_MESSAGES[self.hands_level]
                    hcol = {1: (0, 140, 255), 2: (0, 110, 255), 3: ui.RED}[self.hands_level]
                    banners.append(({1: 18, 2: 38, 3: 62}[self.hands_level], title,
                                    f"{sub} - {self.hands_off_s:.1f}s", hcol, 0.6 if self.hands_level == 1 else blink))
                if extra is not None:
                    banners.extend(extra.banners(now, blink, skip_phone=self.phone_critical))
            banners.sort(key=lambda b: -b[0])
            by = 20
            for _, title, sub, col, alpha in banners[:2]:
                ui.draw_banner(frame, title, sub, col, by, alpha, tscale)
                by += 88

        # ---- bottom-centre text alerts (same style as the original)
        alert_y = h - 50
        suppress = self.sleep_posture or self.drop_alert or self.phone_critical or self.no_control
        if self.is_yawning:
            ui.put_text_centered(frame, "YAWNING DETECTED", w // 2, alert_y, 0.8, ui.ORANGE, 2)
            alert_y -= 40
        if self.phone_distraction and not suppress and not phone_seen:
            ui.put_text_centered(frame, "PHONE DISTRACTION WARNING", w // 2, alert_y, 0.8, ui.RED, 2)
            alert_y -= 40
        if self.away_start is not None and away_duration > 1.0 and not suppress and cause not in (PHONE, SLEEP):
            ui.put_text_centered(frame, "EYES ON ROAD!", w // 2, alert_y, 0.8, ui.RED, 2)


    def _draw_rear(self, frame, now):
        """Rear camera as a small picture-in-picture under the status panel. Size: V hide, + / - resize, --rear-size."""
        h, w = frame.shape[:2]
        if not self.rear_requested or not self.rear_visible or h < 560:
            return
        wm = self.wheel
        raw = self.rear_frame
        ar = (raw.shape[0] / raw.shape[1]) if raw is not None else 9 / 16
        y0 = 302
        avail = (h - 175 - 10) - y0                      # the progress-bar panel starts at h - 175
        pw = int(w * min(0.45, max(0.12, self.rear_scale)))
        ph = int(pw * ar)
        if ph > avail:
            ph, pw = avail, int(avail / ar)
        if pw < 120 or ph < 70:
            return
        if wm is not None and raw is not None and wm.rear_ok:
            view = wm.annotate(raw)
            text, tcol = wm.status_text()
            border = LEVEL_COLORS[wm.level] if wm.level else (ui.GREEN if wm.on_wheel else ui.YELLOW)
            if wm.level >= 2:
                border = tuple(int(c * ui.pulse(now, 2.0, 0.6, 1.0)) for c in border)
            title = "REAR CAM | WHEEL" + (" (DEMO)" if self.demo else "")
            ui.draw_pip(frame, view, 10, y0, pw, ph, border, title, text, tcol)
        elif wm is None and raw is not None:               # rear camera works but the hands detector could not start
            ui.draw_pip(frame, raw, 10, y0, pw, ph, ui.GREY, "REAR CAM | WHEEL", "HANDS-OFF DISABLED", ui.ORANGE)
        else:
            ui.draw_pip(frame, None, 10, y0, pw, ph, ui.GREY, "REAR CAM | WHEEL", "HANDS-OFF OFF", ui.GREY)
            msg = ["REAR CAM LOST"] if (wm is not None and not wm.rear_ok) else (self.rear_msg or "no rear camera").split("|")
            ui.draw_pip_message(frame, 10, y0, pw, ph, [s.strip() for s in msg])


# ==========================================
# ENTRY POINT
# ==========================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Advanced Driver Monitoring System (drowsiness + head drop / nodding)")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--video", help="analyse a video file (or a still image) instead of the webcam")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--mute", action="store_true", help="no sound")
    p.add_argument("--log", metavar="events.csv", help="write the events to a CSV file")
    p.add_argument("--demo", action="store_true",
                   help="scripted head movements to preview the head-drop alerts and sounds (no calibration)")
    g = p.add_argument_group("rear camera / hands off the wheel")
    g.add_argument("--rear-camera", type=int, default=None, metavar="N",
                   help="index of the REAR camera (the one that sees the wheel). Without it, hands-off detection is off")
    g.add_argument("--rear-video", metavar="FILE", help="use a video file as the rear camera (tests)")
    g.add_argument("--rear-size", type=float, default=0.25, help="width of the rear view, as a share of the window (0.12 to 0.45)")
    g.add_argument("--calibrate-wheel", action="store_true", help="draw the wheel zone again on the rear camera image")
    g.add_argument("--zone", help="wheel zone file (default: profiles/wheel_zone.json)")
    g.add_argument("--hands-detector", choices=("mediapipe", "yolo"), default=None)
    g.add_argument("--no-dshow", action="store_true", help="Windows: do not use DirectShow for the rear camera")
    b = p.add_argument_group("phone / drinking / cigarette (front camera)")
    b.add_argument("--no-phone-drink", action="store_true", help="disable phone and drinking detection")
    b.add_argument("--no-smoking", action="store_true", help="disable cigarette detection")
    b.add_argument("--smoking-weights", metavar="best.pt", help="cigarette model (default: smoking_model/weights/best.pt)")
    b.add_argument("--yolo-device", metavar="DEV", help="YOLO device for phone / drink / cigarette: cpu, 0, cuda ...")
    p.add_argument("--nod-deg", type=float, default=HEAD_PITCH_DEG, help="head-down angle that counts (default 15)")
    p.add_argument("--head-down-seconds", type=float, default=3.0, help="head down this long = HEAD DROP (default 3)")
    p.add_argument("--nods-for-alert", type=int, default=2, help="nods in 60 s before HEAD NODDING (default 2)")
    p.add_argument("--cv", action="store_true", help="use the original OpenCV window instead of the PySide6 interface")
    p.add_argument("--no-display", action="store_true", help="no window (tests); sound is muted")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--save-frame", metavar="out.png", help="save the last annotated frame (tests)")
    return p.parse_args(argv)


def create_detector():
    try:
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        return vision.FaceLandmarker.create_from_options(options)
    except Exception as e:
        print(f"Error loading MediaPipe model: {e}")
        print("Please ensure the MODEL_PATH is correct and the .task file exists.")
        sys.exit(1)


def setup_wheel(args):
    """Rear camera + hands detector + wheel zone. Never stops the program: on any problem the hands-off part is
    switched off with a message, and the front-camera monitoring keeps running.
    Returns (WheelMonitor | None, RearSource | None, message shown in the rear view)."""
    wanted = args.rear_camera is not None or args.rear_video
    if not (wanted or args.demo):
        return None, None, "no rear camera|use --rear-camera N"
    if wanted and args.rear_camera is not None and args.rear_camera == args.camera and not args.video:
        print("[rear] the rear camera index is the same as the front camera: hands-off detection disabled")
        return None, None, "same index as front|choose another N"
    try:
        cfg = load_config("hands_off")
    except (FileNotFoundError, OSError) as exc:
        print(f"[rear] {exc}")
        return None, None, "config/hands_off.yaml|not found"

    rear = None
    if wanted:
        try:
            rear = RearSource(args.rear_camera, args.rear_video, no_dshow=args.no_dshow)
        except RuntimeError as exc:
            print(f"[rear] {exc}: hands-off detection disabled")
            if not args.demo:
                return None, None, f"cannot open camera {args.rear_camera}|try another index"
    if args.demo:                                       # scripted hands: no model and no zone needed
        zone = demo_zone()
        sample = rear.wait_first() if rear else None
        if sample is not None:
            zone = ensure_zone(sample, zone_file(cfg, args.zone), interactive=False) or zone
        return WheelMonitor(cfg, zone), rear, ""

    sample = rear.wait_first()
    if sample is None:
        print("[rear] no image received from the rear camera: hands-off detection disabled")
        return None, rear, "no image from rear cam"
    try:
        detector = build_hands_detector(cfg, args.hands_detector)
    except (RuntimeError, FileNotFoundError, ImportError) as exc:
        print(f"[rear] hands detector unavailable: {exc}")
        print("[rear] hands-off detection disabled (front-camera monitoring keeps running). "
              "Fix: python hands_off.py model   or see weights/LISEZ_MOI.txt")
        return None, rear, "hand model missing|python hands_off.py model"
    path = zone_file(cfg, args.zone)
    zone = ensure_zone(sample, path, force=args.calibrate_wheel, interactive=not args.no_display)
    if zone is None:
        print("[rear] no wheel zone: hands-off detection disabled (run with --calibrate-wheel)")
        return None, rear, "no wheel zone|--calibrate-wheel"
    return WheelMonitor(cfg, zone, detector, path), rear, ""


GUI_FLAGS = ("--fake", "--fullscreen", "--no-rear", "--config")      # options that only the cockpit knows
LEGACY_FLAGS = ("--cv", "--no-display", "--max-frames", "--save-frame")  # options that need the OpenCV loop


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    # default: PySide6 cockpit. The OpenCV window stays available with --cv (and for the headless test options).
    if not any(a.split("=")[0] in LEGACY_FLAGS for a in argv):
        try:
            import PySide6                      # noqa: F401  (testé ici : app_qt n'importe Qt qu'à l'intérieur de main())
            import app_qt
        except ImportError as exc:
            print(f"[gui] PySide6 interface unavailable ({exc}); falling back to the OpenCV window. "
                  f"Install it with: pip install PySide6")
        else:
            return app_qt.main(argv)
    if any(a in GUI_FLAGS for a in argv):
        print("--fake / --fullscreen / --no-rear / --config belong to the PySide6 interface (not with --cv)")
        return 2
    args = parse_args(argv)
    detector = create_detector()
    try:
        source = FrameSource(args.camera, args.video, args.width, args.height)
    except RuntimeError as e:
        print(e)
        return 1
    if args.no_display and args.max_frames is None and args.video and args.video.lower().endswith(FrameSource.IMAGE_EXT):
        args.max_frames = 300

    sounds = AlertSounds(enabled=not (args.mute or args.no_display))
    wheel, rear, rear_msg = setup_wheel(args)
    extra = BehaviorMonitor.create(args, live=source.live)
    monitor = DriverMonitor(detector, sounds, args, wheel, rear_requested=bool(args.rear_camera is not None
                            or args.rear_video or args.demo), rear_msg=rear_msg, extra=extra)
    window = "Advanced Driver Monitoring System"
    n = 0
    frame = None
    try:
        while True:
            ok, frame, now = source.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)                         # front camera = mirror; the rear camera is NOT mirrored
            rframe, rfresh, rlost = rear.poll(now) if rear is not None else (None, False, False)
            frame = monitor.process(frame, now, rframe, rfresh, rlost)
            n += 1
            if not args.no_display:
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):  # ESC / q
                    break
                if key in (ord("r"), ord("R")):
                    monitor.recalibrate(now)
                if key in (ord("m"), ord("M")):
                    sounds.set_enabled(not sounds.enabled)
                if key in (ord("d"), ord("D")) and monitor.extra is not None:
                    monitor.extra.debug = not monitor.extra.debug
                if key in (ord("v"), ord("V")):
                    monitor.rear_visible = not monitor.rear_visible
                if key in (ord("+"), ord("=")):
                    monitor.rear_scale = min(0.45, monitor.rear_scale + 0.03)
                if key in (ord("-"), ord("_")):
                    monitor.rear_scale = max(0.12, monitor.rear_scale - 0.03)
                if key in (ord("c"), ord("C")) and wheel is not None and monitor.rear_raw is not None and not args.demo:
                    new_zone = calibrate_interactively(monitor.rear_raw)       # blocking window, like in hands_off
                    if new_zone is not None:
                        wheel.set_zone(new_zone)
                        monitor.log_event(now, "WHEEL ZONE UPDATED", ui.CYAN)
            if args.max_frames is not None and n >= args.max_frames:
                break
    finally:
        if args.save_frame and frame is not None:
            cv2.imwrite(args.save_frame, frame)
        sounds.close()
        source.release()
        if extra is not None:
            extra.close()
        if rear is not None:
            rear.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())