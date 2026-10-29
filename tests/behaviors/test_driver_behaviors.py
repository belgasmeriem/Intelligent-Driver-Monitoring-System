import json
import os
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

import audio_alerts
import driver_behaviors as db
from dms_cig.config import load_config as sm_load_config
from dms_cig.smoking_objects import Detection as CigDetection
from dms_cig.smoking_pipeline import SmokingMonitor
from dms_pd.config import load_config as pd_load_config
from dms_pd.geometry import FaceGeometry, hand_from_points
from dms_pd.objects import Detection
from dms_pd.pipeline import PhoneDrinkMonitor

FPS = 30.0


def face(pitch=0.0, yaw=0.0):
    return FaceGeometry(found=True, center=(320, 240), width=200.0, bbox=(220, 120, 420, 360), mouth=(320, 300),
                        ear_a=(220, 240), ear_b=(420, 240), pitch=pitch, yaw=yaw, jaw_open=0.0)


def hand_at(cx, cy, r=25):
    rng = np.random.default_rng(0)
    pts = np.column_stack([cx + rng.uniform(-r, r, 21), cy + rng.uniform(-r, r, 21)])
    pts[0] = (cx, cy + r)
    return hand_from_points(pts)


class ScriptedPerception:
    def __init__(self, scene):
        self.scene = scene
        self.calls = 0
        self.closed = 0

    def process(self, frame, t_ms):
        self.calls += 1
        return self.scene(t_ms / 1000.0)

    def close(self):
        self.closed += 1


class FakeObjects:
    roi_enabled = False

    def __init__(self):
        self.dets = []
        self.fail = False

    def should_run(self, idx, hands, active):
        return True

    def detect(self, frame):
        if self.fail:
            raise RuntimeError("boom")
        return list(self.dets)

    def detect_roi(self, frame, center, half):
        return []


class FakeCigarettes:
    def __init__(self):
        self.dets = []
        self.out = []

    def submit(self, frame, region, t, kind):
        self.out.append((t, kind, list(self.dets)))

    def poll(self):
        out, self.out = self.out, []
        return out

    def close(self):
        pass


def phone_at(cx, cy, conf=0.7):
    return Detection("phone", "cell phone", conf, (cx - 35, cy - 65, cx + 35, cy + 65))


def cigarette_at(cx, cy, conf=0.6):
    return CigDetection("cigarette", "cigarette", conf, (cx - 30, cy - 8, cx + 30, cy + 8))


def build(scene, with_pd=True, with_sm=True, with_down=False, profile_path=None):
    per = db.SharedPerception(ScriptedPerception(scene))
    objs, cigs = FakeObjects(), FakeCigarettes()
    pd = PhoneDrinkMonitor(pd_load_config(), per, objs, calibrate=True, with_down=with_down) if with_pd else None
    sm = SmokingMonitor(sm_load_config(), per, cigs) if with_sm else None
    profile_path = profile_path or os.path.join(tempfile.mkdtemp(), "phone_drink.json")
    mon = db.BehaviorMonitor(pd, sm, per, live=True, need_down=with_down, profile_path=profile_path)
    return mon, objs, cigs, per


def run(mon, seconds, t0=0.0, setup=None):
    entries, t = [], t0
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(int(round(seconds * FPS))):
        t = t0 + i / FPS
        if setup:
            setup(t)
        entries += mon.process(frame, t)
    return entries, t0 + seconds


def labels(entries):
    return [e[0] for e in entries]


def test_shared_perception_runs_once_per_frame():
    inner = ScriptedPerception(lambda t: (face(), [], 120.0))
    shared = db.SharedPerception(inner)
    frame = np.zeros((10, 10, 3), np.uint8)
    shared.process(frame, 100.0)
    shared.process(frame, 100.0)
    assert inner.calls == 1
    shared.process(frame, 133.0)
    assert inner.calls == 2
    shared.close()
    shared.close()
    assert inner.closed == 1


def test_new_sounds_are_registered_and_distinct():
    for name in ("drink", "drink_2", "smoking", "smoking_2"):
        assert name in audio_alerts.PATTERNS
    seqs = [tuple(v[2]) for v in audio_alerts.PATTERNS.values()]
    assert len(set(seqs)) == len(seqs)


def test_perception_is_computed_once_for_both_modules():
    mon, _, _, per = build(lambda t: (face(), [], 120.0))
    run(mon, 1.0)
    assert per._inner.calls == int(FPS)


def test_phone_call_escalates_to_level_two_with_banner_and_sound():
    def scene(t):
        if 3.2 <= t < 7.0:
            return face(yaw=30), [hand_at(225, 240)], 120.0
        return face(), [], 120.0

    mon, objs, _, _ = build(scene, with_sm=False)

    def setup(t):
        objs.dets = [phone_at(225, 240)] if 3.2 <= t < 7.0 else []

    entries, _ = run(mon, 6.9, setup=setup)
    assert mon.state.phone_level == 2
    assert "PHONE CALL" in labels(entries)
    assert mon.critical and mon.warning and mon.phone_active
    banners = mon.banners(7.0, 0.7)
    assert banners[0][0] == 40 and banners[0][1] == db.PHONE_LABELS_L2["call"]
    assert mon.pick_sound(None) == "phone_critical"
    assert mon.pick_sound("no_control") == "no_control"
    assert mon.banners(7.0, 0.7, skip_phone=True) == []
    entries, _ = run(mon, 3.0, t0=6.9, setup=setup)
    assert "PHONE ENDED" in labels(entries)
    assert mon.state.phone_level == 0 and not mon.warning


def test_drinking_sip_shows_level_one_and_sound():
    def scene(t):
        if t >= 3.2:
            return face(pitch=-15), [hand_at(320, 310)], 120.0
        return face(), [], 120.0

    mon, objs, _, _ = build(scene, with_sm=False)

    def setup(t):
        objs.dets = [Detection("container", "bottle", 0.7, (290, 250, 350, 390))] if t >= 3.2 else []

    entries, _ = run(mon, 5.0, setup=setup)
    assert mon.state.drink_level == 1
    assert "DRINKING" in labels(entries)
    assert mon.pick_sound(None) == "drink"
    assert mon.banners(5.0, 0.7)[0][1] == "DRINKING"


def test_cigarette_level_one_then_repeated_puffs_level_two():
    def scene(t):
        return face(), [hand_at(320, 300)], 120.0

    mon, _, cigs, _ = build(scene, with_pd=False)
    cigs.dets = [cigarette_at(320, 300)]
    entries, t = run(mon, 1.0)
    assert mon.state.smoke_level == 1
    assert "CIGARETTE" in labels(entries)
    assert mon.pick_sound(None) == "smoking"
    assert mon.banners(t, 0.7)[0][1] == "CIGARETTE DETECTED"
    for _ in range(4):
        cigs.dets = [cigarette_at(320, 300)]
        _, t = run(mon, 1.0, t0=t)
        cigs.dets = []
        _, t = run(mon, 1.2, t0=t)
    cigs.dets = [cigarette_at(320, 300)]
    _, t = run(mon, 1.0, t0=t)
    assert mon.state.smoke_level == 2
    assert mon.pick_sound(None) == "smoking_2"
    assert mon.banners(t, 0.7)[0][1] == "SMOKING - PUT IT OUT!"
    assert mon.critical


def test_main_calibration_is_held_until_head_down_calibration_is_done(tmp_path):
    def scene(t):
        if 3.0 <= t < 7.0:
            return face(pitch=25.0), [], 120.0
        return face(), [], 120.0

    profile = tmp_path / "phone_drink.json"
    mon, _, _, _ = build(scene, with_sm=False, with_down=True, profile_path=str(profile))
    assert mon.hold_main
    run(mon, 2.0)
    assert mon.hold_main and mon.calibrating
    entries, _ = run(mon, 8.0, t0=2.0)
    assert not mon.hold_main and not mon.calibrating
    assert "PHONE/DRINK CALIBRATED" in labels(entries)
    assert json.loads(profile.read_text())["down_sign"] == 1


def test_recalibrate_skips_head_down_once_sign_is_known(tmp_path):
    mon, _, _, _ = build(lambda t: (face(), [], 120.0), with_sm=False, with_down=False)
    mon.pd.calib.sign_detected = True
    run(mon, 4.0)
    assert mon.pd.calib.done
    mon.recalibrate(4.0)
    assert not mon.hold_main
    assert mon.pd.calib.phase == "neutral"


def test_a_failing_module_is_switched_off_and_the_other_keeps_running():
    mon, objs, cigs, _ = build(lambda t: (face(), [hand_at(320, 300)], 120.0))
    objs.fail = True
    cigs.dets = [cigarette_at(320, 300)]
    run(mon, 1.0)
    assert mon.pd is None
    assert not mon.hold_main
    assert mon.state.smoke_level == 1


def test_drawing_helpers_run_on_small_and_large_frames():
    mon, objs, cigs, _ = build(lambda t: (face(), [hand_at(320, 300)], 120.0))
    objs.dets = [phone_at(225, 240)]
    cigs.dets = [cigarette_at(320, 300)]
    run(mon, 4.0)
    for shape in ((720, 1280, 3), (480, 640, 3)):
        frame = np.zeros(shape, np.uint8)
        mon.draw_detections(frame)
        mon.draw_status(frame)
        assert frame.any()
    frame = np.zeros((720, 1280, 3), np.uint8)
    mon.draw_calibration(frame)
    assert frame.any()
    tiny = np.zeros((300, 400, 3), np.uint8)
    mon.draw_status(tiny)
    assert not tiny.any()


def test_driver_monitor_with_extra_modules_logs_and_requests_sounds():
    from main import DriverMonitor, parse_args

    class NoFace:
        def detect(self, _img):
            return SimpleNamespace(face_landmarks=[], face_blendshapes=[])

    mon_extra, _, cigs, _ = build(lambda t: (face(), [hand_at(320, 300)], 120.0), with_pd=False)
    args = parse_args(["--demo", "--no-display"])
    mon = DriverMonitor(NoFace(), audio_alerts.AlertSounds(enabled=False), args, extra=mon_extra)
    log, sounds = [], []
    mon.sounds = SimpleNamespace(request=lambda n, *a, **k: sounds.append((mon.prev_t, n)), enabled=False)
    mon.log_event = lambda now, label, color, detail="": log.append((now, label))
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i in range(int(22 * FPS)):
        t = i / FPS
        cigs.dets = [cigarette_at(320, 300)] if (4.5 <= t < 6.0 or 18.0 <= t < 21.0) else []
        out = mon.process(frame.copy(), t)
    assert "CIGARETTE" in [l for t, l in log if 4.5 <= t < 6.0]
    assert "smoking" in {n for t, n in sounds if n and 4.5 <= t < 6.0}
    late = {n for t, n in sounds if n and 18.0 <= t < 21.0}
    assert "nodding" in late and "smoking" not in late
    assert out.shape == (720, 1280, 3)


def test_parse_args_accepts_the_new_options():
    from main import parse_args
    a = parse_args(["--no-phone-drink", "--no-smoking", "--smoking-weights", "x.pt", "--yolo-device", "cpu"])
    assert a.no_phone_drink and a.no_smoking and a.smoking_weights == "x.pt" and a.yolo_device == "cpu"
    assert db.BehaviorMonitor.create(a) is None
