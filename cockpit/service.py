"""Service de détection : DriverMonitor + WheelMonitor + StatsTracker dans un thread, publie un UiState (plan 7.1).

La détection ne change pas : on réutilise `main.DriverMonitor` en mode `ui_mode` (il ne dessine plus ses panneaux
OpenCV). Qt vit dans le fil principal ; ce thread n'appelle AUCUNE fonction Qt, il émet seulement un signal
(`state_ready`) reçu en file d'attente par l'interface. Une seule paire de caméras pour les deux pages.
"""
from __future__ import annotations

import queue
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from . import alert_mapping
from .head_direction import HeadDirection
from .config import ROOT
from .detections import draw_front_detections, draw_rear_detections
from .state import UiState
from .stats import StatsTracker

CAUSE_NAMES = {"PHONE": "PHONE", "SLEEP": "ASLEEP", "UNKNOWN": "ANALYSING"}
AWAY_ALARM_S = 2.0          # main.py : AWAY_TIME_THRESH


class NullDetector:
    """Détecteur de visage factice (démo sans caméra ni modèle) : ne trouve jamais de visage."""

    def detect(self, _mp_image):
        return SimpleNamespace(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])


def resize_to_width(frame: np.ndarray | None, width: int) -> np.ndarray | None:
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


class DetectionService(QThread):
    state_ready = Signal(object)        # UiState
    fatal = Signal(str)
    zone_needed = Signal()              # la caméra arrière marche mais la zone du volant n'est pas dessinée

    def __init__(self, args, cfg: dict, camera_explicit: bool = False, parent=None):
        super().__init__(parent)
        self.args, self.cfg = args, cfg
        self.camera_explicit = camera_explicit
        self._stop = False
        self._cmds: queue.SimpleQueue = queue.SimpleQueue()
        self._monitor = None
        self._sound = not args.mute
        self._rear_visible = True
        self._name = "Guest"
        self._zone_missing = False
        self._hands_cfg = None
        self._warned_draw = False
        self._head = HeadDirection()
        self._held = {"ear": 0.0, "mar": 0.0, "gaze": "FORWARD"}     # dernières valeurs connues (visage perdu)

    # ------------------------------------------------------------------ commandes (appelées depuis le fil Qt)
    def set_sound(self, on: bool):
        self._sound = bool(on)
        self._cmds.put(("sound", bool(on)))

    def set_rear_visible(self, visible: bool):
        self._rear_visible = bool(visible)

    def set_driver_name(self, name: str):
        self._name = name or "Guest"

    def recalibrate(self):
        self._cmds.put(("recalibrate",))

    def rear_snapshot(self):
        m = self._monitor
        if m is None:
            return None
        raw = m.rear_raw if m.rear_raw is not None else m.rear_frame
        return None if raw is None else raw.copy()

    def apply_zone(self, polygon, size):
        self._cmds.put(("zone", list(polygon), tuple(size)))

    def stop(self):
        self._stop = True
        self.wait(4000)

    # ------------------------------------------------------------------ thread
    def run(self):
        try:
            self._run()
        except Exception as exc:                          # jamais de plantage silencieux : l'interface l'affiche
            import traceback
            traceback.print_exc()
            self.fatal.emit(f"{type(exc).__name__}: {exc}")

    def _run(self):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import main as M                                   # le main.py du projet (DriverMonitor, setup_wheel...)
        from audio_alerts import AlertSounds
        from driver_behaviors import BehaviorMonitor

        args = self.args
        synth = bool(args.demo and not self.camera_explicit and not args.video)
        # --- détecteur de visage
        if synth:
            detector = NullDetector()
        else:
            try:
                detector = M.create_detector()
            except SystemExit:
                raise RuntimeError("Face model missing (models/face_landmarker.task). Run: python download_models.py")
        # --- caméra avant
        source = self._open_front(M, synth)
        live = True if source is None else source.live
        # --- son, mains, comportements
        sounds = AlertSounds(enabled=self._sound)
        args.no_display = True                             # aucune fenêtre OpenCV : la zone se dessine dans Qt
        wheel, rear, rear_msg = M.setup_wheel(args)
        self._zone_missing = wheel is None and rear is not None and rear_msg.startswith("no wheel zone")
        if self._zone_missing:
            self._hands_cfg = M.load_config("hands_off")
            self.zone_needed.emit()
        extra = BehaviorMonitor.create(args, live=live)
        monitor = M.DriverMonitor(
            detector, sounds, args, wheel,
            rear_requested=bool(args.rear_camera is not None or args.rear_video or args.demo),
            rear_msg=rear_msg, extra=extra)
        monitor.ui_mode = True
        self._monitor = monitor
        stats = StatsTracker(self.cfg["stats"]["score_weights"])
        period = 1.0 / max(1, int(self.cfg["publish_hz"]))
        fw, rw = int(self.cfg["frames"]["front_width"]), int(self.cfg["frames"]["rear_width"])
        last_pub = 0.0
        front_fail_since = None
        t_start = time.monotonic()
        try:
            while not self._stop:
                t_loop = time.monotonic()
                now_cmd = t_loop - t_start
                self._drain(M, monitor, sounds, rear, now_cmd)
                if source is None:                          # caméra avant absente : NO SIGNAL, on retente toutes les 2 s
                    self.state_ready.emit(self._no_signal(monitor, stats, now_cmd))
                    for _ in range(8):
                        if self._stop:
                            break
                        time.sleep(0.25)
                    source = self._open_front(M, synth)
                    continue
                ok, frame, now = source.read()
                if not ok:
                    if not source.live:                     # fichier vidéo terminé
                        break
                    front_fail_since = front_fail_since or time.monotonic()
                    self.state_ready.emit(self._no_signal(monitor, stats, now_cmd))
                    time.sleep(0.1)
                    if time.monotonic() - front_fail_since > 3.0:      # caméra débranchée : on essaie de la rouvrir
                        source.release()
                        source = self._open_front(M, synth)
                        front_fail_since = None
                    continue
                front_fail_since = None
                if not synth:
                    frame = cv2.flip(frame, 1)               # caméra avant = miroir (comme main.py)
                rframe, rfresh, rlost = rear.poll(now) if rear is not None else (None, False, False)
                frame = monitor.process(frame, now, rframe, rfresh, rlost)
                state = self._snapshot(M, monitor, now)
                stats.update(state, now)
                if t_loop - last_pub >= period:
                    last_pub = t_loop
                    state.stats = stats.snapshot()
                    try:
                        state.front_frame = self._front_image(monitor, frame, state, fw, synth)
                        state.rear_frame = self._rear_image(monitor, rw)
                    except Exception as exc:               # une erreur d'affichage ne doit pas arrêter la détection
                        if not self._warned_draw:
                            self._warned_draw = True
                            import traceback
                            traceback.print_exc()
                            print(f"[cockpit] drawing error ({exc}): raw images are shown instead")
                        state.front_frame = resize_to_width(frame, fw)
                        state.rear_frame = resize_to_width(monitor.rear_frame, rw)
                    self.state_ready.emit(state)
                if not source.live:                          # fichier : à la cadence de la vidéo
                    spent = time.monotonic() - t_loop
                    time.sleep(max(0.0, 1.0 / (getattr(source, "_fps", 30.0) or 30.0) - spent))
        finally:
            sounds.close()
            if source is not None:
                source.release()
            if extra is not None:
                extra.close()
            if rear is not None:
                rear.release()

    def _no_signal(self, monitor, stats, t: float) -> UiState:
        return UiState(front_ok=False, t=t, fps=0.0, demo=bool(self.args.demo), sound_enabled=self._sound,
                       driver_name=self._name, rear_visible=self._rear_visible, rear_requested=monitor.rear_requested,
                       rear_msg=monitor.rear_msg, stats=stats.snapshot(), face=False, driver_state="NO FACE")

    # ------------------------------------------------------------------ caméra avant
    def _open_front(self, M, synth: bool):
        if synth:
            from .demo_state import SyntheticFront
            return SyntheticFront(M.DemoScript())
        try:
            return M.FrameSource(self.args.camera, self.args.video, self.args.width, self.args.height)
        except RuntimeError as exc:
            print(f"[front] {exc}")
            return None

    # ------------------------------------------------------------------ commandes reçues dans le thread
    def _drain(self, M, monitor, sounds, rear, now):
        while True:
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                return
            if cmd[0] == "sound":
                sounds.set_enabled(cmd[1])
            elif cmd[0] == "recalibrate":
                monitor.recalibrate(now)
            elif cmd[0] == "zone":
                self._apply_zone(M, monitor, cmd[1], cmd[2])

    def _apply_zone(self, M, monitor, polygon, size):
        from dms.calibration.wheel_zone import WheelZone
        zone = WheelZone(np.array(polygon, dtype=float), (int(size[0]), int(size[1])))
        if monitor.wheel is not None:
            monitor.wheel.set_zone(zone)                     # enregistre aussi profiles/wheel_zone.json
        elif self._hands_cfg is not None:                     # première fois : on construit le moniteur des mains
            cfg = self._hands_cfg
            path = M.zone_file(cfg, getattr(self.args, "zone", None))
            zone.save(path)
            detector = M.build_hands_detector(cfg, self.args.hands_detector)
            monitor.wheel = M.WheelMonitor(cfg, zone, detector, path)
            monitor.rear_msg = ""
            self._zone_missing = False

    # ------------------------------------------------------------------ images
    def _front_image(self, monitor, frame, state: UiState, width: int, synth: bool):
        if not synth:
            draw_front_detections(frame, monitor, state.level)
        return resize_to_width(frame, width)

    def _rear_image(self, monitor, width: int):
        raw = monitor.rear_frame
        if raw is None:
            return None
        wm = monitor.wheel
        view = draw_rear_detections(wm, raw) if (wm is not None and wm.rear_ok) else raw
        return resize_to_width(view, width)

    # ------------------------------------------------------------------ snapshot (ce que _draw affiche aujourd'hui)
    def _snapshot(self, M, m, now: float) -> UiState:
        hd = m.hd_state
        cause = m.cause.cause if m.cause else "NONE"
        wheel = m.wheel
        rear_lost = wheel is not None and not wheel.rear_ok
        hands_known = wheel is not None and wheel.rear_ok
        extra = m.extra
        alert = None if m.last_calibrating else alert_mapping.compute_alert(m, now)
        down_s = hd.down_s if hd else 0.0
        status = hd.status if hd else "OK"
        head_text = m.head_pose_state
        if m.drop_alert:
            head_text = "HEAD DROP"
        elif m.phone_distraction:
            head_text = "HEAD DOWN - PHONE"
        elif status == M.HEAD_NODDING:
            head_text = "HEAD NODDING"
        hv = self._head.update(now, bool(m.face), m.yaw_rel, m.pitch_rel, m.roll_rel, m.last_px)
        if m.face:
            self._held.update(ear=m.avg_ear, mar=m.mar, gaze=m.gaze_distraction or "FORWARD")
        away_alarm = m.last_away > AWAY_ALARM_S and cause not in (M.PHONE, M.SLEEP)
        bs = extra.state if extra is not None else None
        pd_on = extra is not None and extra.pd is not None
        sm_on = extra is not None and extra.sm is not None
        pd_state = "OFF" if not pd_on else ("CALIB" if extra.calibrating else "ON")
        distraction = bool(m.phone_distraction or away_alarm or (extra is not None and extra.warning))
        calib_msg = ""
        if m.last_calibrating:
            if extra is not None and extra.hold_main:
                phase = extra.pd.calib.phase if extra.pd is not None else "neutral"
                calib_msg = "CALIBRATING - LOWER YOUR HEAD" if phase == "down" else "CALIBRATING - LOOK STRAIGHT AHEAD"
            else:
                calib_msg = "CALIBRATING - LOOK STRAIGHT AHEAD"
            if not m.face and not m.demo:
                calib_msg = "NO FACE - FACE THE CAMERA"
        return UiState(
            t=now, front_ok=True, rear_ok=bool(wheel is not None and wheel.rear_ok), rear_requested=m.rear_requested,
            rear_lost=rear_lost, rear_msg=m.rear_msg if wheel is None else "", fps=m.fps, demo=m.demo is not None,
            face=m.face, driver_state=m.driver_state, head_text=head_text, yaw=hv.yaw, pitch=hv.pitch,
            head_dir=hv.direction, head_live=hv.live,
            head_down_s=down_s, head_down_limit_s=float(self.args.head_down_seconds), head_status=status,
            perclos=float(m.perclos.value), eyes_closed_s=float(m.eye_closed_duration), gaze_away=bool(away_alarm),
            head_calib_done=bool(m.calib.done), phone_state=pd_state, drink_state=pd_state,
            smoke_state="ON" if sm_on else "OFF",
            phone_level=bs.phone_level if bs else 0, phone_subtype=bs.phone_subtype if bs else "",
            phone_s=bs.phone_s if bs else 0.0, phone_head_down=bool(m.phone_distraction),
            drink_level=bs.drink_level if bs else 0, drink_s=bs.drink_s if bs else 0.0,
            drink_count=bs.drink_count if bs else 0, smoke_level=bs.smoke_level if bs else 0,
            smoke_s=bs.smoke_s if bs else 0.0, smoke_puffs=bs.smoke_puffs if bs else 0,
            ear=self._held["ear"], mar=self._held["mar"], yawn_count=m.yawn_count, eyes_closed=bool((m.closure or 0.0) >= 0.5),
            gaze=self._held["gaze"], cause=CAUSE_NAMES.get(cause, "NONE"),
            hands_on=(m.hands_on if hands_known else None), hands_off_s=m.hands_off_s, hands_level=m.hands_level,
            fatigue=m.fatigue_score, attention=m.attention_score,
            sleep_risk=100.0 * (m.cause.sleep_score if (m.cause and m.cause.cause != "NONE") else 0.0),
            nods_60s=hd.nods_in_window if hd else 0,
            sleep_posture=bool(m.sleep_posture), head_drop=bool(m.drop_alert), no_control=bool(m.no_control),
            distraction=distraction, alert=alert, calibrating=bool(m.last_calibrating),
            calib_progress=float(m.calib.progress) if m.last_calibrating else 1.0, calib_message=calib_msg,
            sound_enabled=self._sound, rear_visible=self._rear_visible, driver_name=self._name,
            zone_missing=self._zone_missing)