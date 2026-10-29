"""Tests sans caméra :  python -m unittest discover -s tests -v"""
import math
import os
import sys
import time
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import audio_alerts
from head_down_cause import NONE as CAUSE_NONE, PHONE, SLEEP, UNKNOWN, CauseConfig, HeadDownClassifier
from head_drop import HEAD_DOWN, HEAD_DROP, HEAD_NODDING, OK, HeadDropConfig, HeadDropDetector, PitchBaseline
from head_pose import (LANDMARK_IDS, MODEL_POINTS, HeadCalibrator, HeadPose, HeadPoseEstimator,
                       classify_head_pose)
from metrics import PerclosWindow, classify_gaze, gaze_ratio


# ------------------------------------------------------------------------------ head drop / nodding
def run(det, segments, fps=30.0):
    """segments = [(durée_s, pitch_relatif ou None), ...] -> liste d'états."""
    t, states = 0.0, []
    for dur, pitch in segments:
        for _ in range(int(dur * fps)):
            states.append((t, det.update(t, pitch)))
            t += 1.0 / fps
    return states


class HeadDropLogic(unittest.TestCase):
    def test_head_down_3s_triggers_head_drop(self):
        st = run(HeadDropDetector(), [(2, 0), (4, 30)])
        first = next(t for t, s in st if s.status == HEAD_DROP)
        self.assertAlmostEqual(first, 2 + 3.0, delta=0.1)

    def test_two_nods_trigger_nodding(self):
        nod = [(0.8, 25), (1.0, 0)]
        st = run(HeadDropDetector(), [(1, 0)] + nod + [(2, 0)] + nod + [(1, 0)])
        self.assertTrue(any(s.status == HEAD_NODDING for _, s in st))
        self.assertFalse(any(s.status == HEAD_DROP for _, s in st))

    def test_single_nod_is_not_an_alert(self):
        st = run(HeadDropDetector(), [(1, 0), (0.8, 25), (3, 0)])
        self.assertFalse(any(s.alert for _, s in st))

    def test_glance_at_dashboard_2s_is_ignored(self):
        st = run(HeadDropDetector(), [(1, 0), (2.0, 25), (2, 0)])
        self.assertFalse(any(s.alert for _, s in st))

    def test_head_tilted_back_is_ignored(self):
        st = run(HeadDropDetector(), [(1, 0), (5, -25), (1, 0)])
        self.assertTrue(all(s.status == OK for _, s in st))

    def test_independent_of_fps(self):
        for fps in (10, 30, 60):
            st = run(HeadDropDetector(), [(1, 0), (4, 30)], fps=fps)
            first = next(t for t, s in st if s.status == HEAD_DROP)
            self.assertAlmostEqual(first, 4.0, delta=0.2, msg=f"fps={fps}")

    def test_face_lost_while_head_down_keeps_counting(self):
        st = run(HeadDropDetector(), [(1, 0), (1.0, 30), (3.0, None)])
        self.assertTrue(any(s.status == HEAD_DROP and s.face_lost_while_down for _, s in st))

    def test_baseline_median(self):
        self.assertAlmostEqual(PitchBaseline.from_samples([5, 7, 100, 6, 6.5]).neutral, 6.5)

    def test_demo_script_produces_the_expected_events(self):
        from main import DemoScript
        demo, det = DemoScript(), HeadDropDetector()
        events, t = [], 0.0
        while t < DemoScript.PERIOD:
            pitch, _, _ = demo.sample(t)
            events += [(round(t, 1), e) for e in det.update(t, pitch).events]
            t += 1 / 30
        names = [e for _, e in events]
        self.assertEqual(names.count("nod"), 2)
        self.assertEqual(names.count("head_drop"), 2)   # the phone episode (7 s) and the sleep episode (7 s)


# ------------------------------------------------------------------------------ pose de la tête
def fake_landmarks(pitch=0.0, yaw=0.0, w=1280, h=720, z=600.0):
    """Projette le modèle 3D tourné de (pitch, yaw) : renvoie un tableau (478, 3) de points en pixels."""
    p, y = math.radians(pitch), math.radians(yaw)
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rvec, _ = cv2.Rodrigues(ry @ rx)
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    pts, _ = cv2.projectPoints(MODEL_POINTS, rvec, np.array([0.0, 0.0, z]), cam, np.zeros((4, 1)))
    out = np.zeros((478, 3))
    out[LANDMARK_IDS, :2] = pts.reshape(-1, 2)
    return out


class HeadPoseConvention(unittest.TestCase):
    def estimate(self, **kw):
        return HeadPoseEstimator(smoothing=0).estimate(fake_landmarks(**kw), 1280, 720)

    def test_pitch_down_is_positive(self):
        self.assertAlmostEqual(self.estimate(pitch=20).pitch, 20, delta=1.0)
        self.assertAlmostEqual(self.estimate(pitch=-20).pitch, -20, delta=1.0)

    def test_yaw_positive_moves_nose_to_image_left(self):
        base, turned = fake_landmarks(yaw=0), fake_landmarks(yaw=25)
        nose, face_center = LANDMARK_IDS.index(1), LANDMARK_IDS.index(10)
        # le nez se déplace vers la GAUCHE de l'image, par rapport au centre du visage (tempes)
        left, right = LANDMARK_IDS.index(234), LANDMARK_IDS.index(454)
        mid0 = 0.5 * (base[LANDMARK_IDS[left], 0] + base[LANDMARK_IDS[right], 0])
        mid1 = 0.5 * (turned[LANDMARK_IDS[left], 0] + turned[LANDMARK_IDS[right], 0])
        self.assertLess(turned[1, 0] - mid1, base[1, 0] - mid0)
        self.assertAlmostEqual(self.estimate(yaw=25).yaw, 25, delta=1.5)

    def test_classification_labels(self):
        self.assertEqual(classify_head_pose(20, 0, 0), "HEAD DOWN")
        self.assertEqual(classify_head_pose(-20, 0, 0), "HEAD UP")
        self.assertEqual(classify_head_pose(0, 25, 0), "HEAD LEFT")    # nez vers la gauche de l'écran
        self.assertEqual(classify_head_pose(0, -25, 0), "HEAD RIGHT")
        self.assertEqual(classify_head_pose(0, 0, 25), "HEAD TILTED")
        self.assertEqual(classify_head_pose(5, 5, 5), "HEAD FORWARD")


class Calibration(unittest.TestCase):
    def test_neutral_is_the_median_and_relative_angles_follow(self):
        cal, t = HeadCalibrator(duration_s=1.0, min_samples=10), 0.0
        while not cal.done:
            cal.add(t, HeadPose(8.0, -3.0, 1.0))
            t += 1 / 30
        self.assertEqual(cal.neutral, (8.0, -3.0, 1.0))
        rel = cal.relative(HeadPose(28.0, -3.0, 1.0))
        self.assertAlmostEqual(rel[0], 20.0)

    def test_progress_only_counts_valid_poses(self):
        cal = HeadCalibrator(duration_s=2.0, min_samples=10)
        for i in range(60):                       # 2 s sans visage
            cal.add(i / 30, None)
        self.assertFalse(cal.done)
        self.assertEqual(cal.progress, 0.0)

    def test_reset_restarts(self):
        cal = HeadCalibrator(duration_s=0.5, min_samples=3)
        for i in range(30):
            cal.add(i / 30, HeadPose(1, 1, 1))
        self.assertTrue(cal.done)
        cal.reset()
        self.assertFalse(cal.done)


# ------------------------------------------------------------------------------ regard, PERCLOS
class FakeLm:
    def __init__(self, x, y=0.5):
        self.x, self.y = x, y


def face_with_iris(left_ratio, right_ratio):
    lm = [FakeLm(0.0) for _ in range(478)]
    lm[33], lm[133] = FakeLm(0.40), FakeLm(0.48)      # œil gauche de l'image
    lm[362], lm[263] = FakeLm(0.52), FakeLm(0.60)     # œil droit de l'image
    for i in range(468, 473):
        lm[i] = FakeLm(0.40 + 0.08 * left_ratio)
    for i in range(473, 478):
        lm[i] = FakeLm(0.52 + 0.08 * right_ratio)
    return lm


class GazeAndPerclos(unittest.TestCase):
    def test_gaze_does_not_depend_on_face_position_in_frame(self):
        shifted = face_with_iris(0.5, 0.5)
        for p in shifted:
            p.x += 0.3                               # le visage est décalé dans l'image
        self.assertEqual(classify_gaze(gaze_ratio(shifted)), "FORWARD")

    def test_gaze_left_and_right(self):
        self.assertEqual(classify_gaze(gaze_ratio(face_with_iris(0.1, 0.1))), "LOOKING LEFT")
        self.assertEqual(classify_gaze(gaze_ratio(face_with_iris(0.9, 0.9))), "LOOKING RIGHT")

    def test_perclos_is_a_sliding_window(self):
        pw = PerclosWindow(10.0)
        for i in range(100):                          # 10 s yeux fermés
            pw.add(i / 10, True)
        self.assertAlmostEqual(pw.value, 100.0)
        for i in range(100, 300):                     # 20 s yeux ouverts : les anciennes valeurs sortent de la fenêtre
            pw.add(i / 10, False)
        self.assertLess(pw.value, 2.0)


# ------------------------------------------------------------------------------ sons
class FakeBackend:
    def __init__(self):
        self.beeps = []

    def beep(self, freq, ms):
        self.beeps.append(freq)
        time.sleep(ms / 1000.0 * 0.25)


def wait_for(cond, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


class AudioPriority(unittest.TestCase):
    def setUp(self):
        self.be = FakeBackend()
        self.snd = audio_alerts.AlertSounds(enabled=True, backend=self.be)

    def tearDown(self):
        self.snd.close()

    def test_every_new_alert_has_its_own_pattern(self):
        for name in ("head_down", "nodding", "head_drop", "sleep_posture"):
            self.assertIn(name, audio_alerts.PATTERNS)
        self.assertEqual(len({tuple(v[2]) for v in audio_alerts.PATTERNS.values()}), len(audio_alerts.PATTERNS))

    def test_request_does_not_block(self):
        t0 = time.perf_counter()
        self.snd.request("microsleep", now=0.0)       # 1 s de son d'origine
        self.assertLess(time.perf_counter() - t0, 0.05)

    def test_higher_priority_interrupts_lower(self):
        self.snd.request("drowsy", now=0.0)
        self.assertTrue(wait_for(lambda: self.snd.playing == "drowsy"))
        self.assertTrue(self.snd.request("head_drop", now=0.1))
        self.assertTrue(wait_for(lambda: self.snd.playing == "head_drop"))
        self.assertIn(2200, self.be.beeps) if wait_for(lambda: 2200 in self.be.beeps) else self.fail("sirène non jouée")

    def test_lower_priority_is_ignored_while_higher_plays(self):
        self.snd.request("sleep_posture", now=0.0)
        self.assertTrue(wait_for(lambda: self.snd.playing == "sleep_posture"))
        self.assertFalse(self.snd.request("distraction", now=0.1))

    def test_repeat_interval(self):
        self.assertTrue(self.snd.request("nodding", now=0.0))
        self.assertTrue(wait_for(lambda: self.snd.playing is None and len(self.be.beeps) >= 3))
        self.assertFalse(self.snd.request("nodding", now=1.0))   # trop tôt (répétition 4 s)
        self.assertTrue(self.snd.request("nodding", now=5.0))

    def test_muted_plays_nothing(self):
        self.snd.set_enabled(False)
        self.assertFalse(self.snd.request("head_drop", now=0.0))
        time.sleep(0.1)
        self.assertEqual(self.be.beeps, [])


if __name__ == "__main__":
    unittest.main()


# ------------------------------------------------------------------------------ téléphone ou endormissement ?
def sim_cause(segments, context=0.0, fps=30.0, decide_by=3.0):
    """segments = [(durée, pitch, closure, look_down, face), ...]  ->  [(t, down_s, CauseState)]"""
    det = HeadDropDetector(HeadDropConfig(head_down_s=decide_by))
    clf = HeadDownClassifier(CauseConfig(decide_by_s=decide_by))
    t, out, prev_pitch = 0.0, [], 0.0
    for dur, pitch, closure, look, face in segments:
        n = max(1, int(dur * fps))
        for i in range(n):
            # montée / descente progressive du pitch pendant le segment (pitch = valeur finale, \"None\" = ne bouge pas)
            p = pitch
            hd = det.update(t, p if face else None)
            cs = clf.update(t, p, face, closure if face else None, look, hd.down_s > 0, context)
            out.append((t, hd.down_s, cs))
            t += 1.0 / fps
    return out


def first_time(states, cause):
    return next((t for t, _, cs in states if cs.cause == cause), None)


class HeadDownCause(unittest.TestCase):
    def test_phone_eyes_open_looking_down_is_phone_never_sleep(self):
        st = sim_cause([(2, 0, 0.05, 0.0, True), (7, 25, 0.35, 0.7, True)])   # lids half lowered by the downward gaze
        t_phone = first_time(st, PHONE)
        self.assertIsNotNone(t_phone)
        self.assertLess(t_phone - 2.0, 1.6)
        self.assertIsNone(first_time(st, SLEEP))

    def test_asleep_eyes_closed_is_sleep_fast(self):
        st = sim_cause([(2, 0, 0.05, 0.0, True), (1.0, 12, 0.5, 0.2, True), (6, 33, 0.85, 0.3, True)])
        t_sleep = first_time(st, SLEEP)
        self.assertIsNotNone(t_sleep)
        self.assertLess(t_sleep - 2.0, 2.0)
        self.assertIsNone(first_time(st, PHONE))

    def test_head_not_down_is_none(self):
        st = sim_cause([(3, 5, 0.1, 0.0, True)])
        self.assertTrue(all(cs.cause == CAUSE_NONE for _, _, cs in st))

    def test_undecided_is_resolved_at_the_drop_threshold_on_the_safe_side(self):
        # eyes open, not looking down (no phone clue), already tired before: tipped to SLEEP at 3 s, never silent
        st = sim_cause([(2, 0, 0.05, 0.0, True), (6, 28, 0.30, 0.1, True)], context=0.9)
        t_sleep = first_time(st, SLEEP)
        self.assertIsNotNone(t_sleep)
        self.assertLessEqual(t_sleep - 2.0, 3.3)
        self.assertTrue(any(cs.cause == UNKNOWN for _, _, cs in st))   # it said "I don't know" before that

    def test_face_lost_while_head_down_is_sleep(self):
        st = sim_cause([(2, 0, 0.05, 0.0, True), (0.5, 28, 0.2, 0.0, True), (5, 28, 0.2, 0.0, False)])
        self.assertIsNotNone(first_time(st, SLEEP))

    def test_phone_then_eyes_close_switches_to_sleep(self):
        st = sim_cause([(2, 0, 0.05, 0.0, True), (3, 25, 0.35, 0.7, True), (3, 30, 0.9, 0.3, True)])
        t_phone, t_sleep = first_time(st, PHONE), first_time(st, SLEEP)
        self.assertIsNotNone(t_phone)
        self.assertIsNotNone(t_sleep)
        self.assertGreater(t_sleep, 5.0)
        self.assertLess(t_sleep - 5.0, 1.5)

    def test_sleep_back_to_phone_needs_time_no_flicker(self):
        st = sim_cause([(2, 0, 0.05, 0.0, True), (3, 30, 0.9, 0.3, True), (4, 30, 0.35, 0.7, True)])
        t_back = next(t for t, _, cs in st if t > 5.0 and cs.cause == PHONE)
        self.assertGreaterEqual(t_back - 5.0, 1.9)    # >= switch_to_phone_s
        flips = sum(1 for (_, _, a), (_, _, b) in zip(st, st[1:]) if a.cause != b.cause)
        self.assertLessEqual(flips, 4)

    def test_cause_resets_when_head_comes_back_up(self):
        st = sim_cause([(2, 0, 0.05, 0.0, True), (3, 25, 0.35, 0.7, True), (2, 0, 0.05, 0.0, True)])
        self.assertEqual(st[-1][2].cause, CAUSE_NONE)

    def test_closed_eyes_without_head_drop_do_not_create_a_cause(self):
        st = sim_cause([(5, 0, 0.9, 0.0, True)])
        self.assertTrue(all(cs.cause == CAUSE_NONE for _, _, cs in st))


class _NoFaceDetector:
    def detect(self, _img):
        return SimpleNamespace(face_landmarks=[], face_blendshapes=[])


class DemoEndToEnd(unittest.TestCase):
    """The whole monitor driven by --demo (no camera): phone episode first, then the sleep episode."""

    def run_demo(self):
        from main import DriverMonitor, parse_args
        args = parse_args(["--demo", "--no-display"])
        mon = DriverMonitor(_NoFaceDetector(), audio_alerts.AlertSounds(enabled=False), args)
        frame = np.zeros((720, 1280, 3), np.uint8)
        log, sounds = [], []
        mon.sounds = SimpleNamespace(request=lambda n, *a, **k: sounds.append((mon.prev_t, n)), enabled=False)
        mon.log_event = lambda now, label, color, detail="": log.append((now, label))
        for i in range(int(32 * 30)):
            mon.process(frame.copy(), i / 30.0)
        return log, sounds

    def test_phone_is_not_a_head_drop_and_sleep_is_not_a_phone(self):
        log, sounds = self.run_demo()
        in_phone = [l for t, l in log if 3.0 <= t < 11.0]
        self.assertIn("PHONE DISTRACTION", in_phone)
        self.assertNotIn("HEAD DROP", in_phone)
        self.assertNotIn("SLEEP POSTURE", in_phone)
        self.assertNotIn("MICROSLEEP", in_phone)       # lids lowered by the downward gaze are not a closed eye
        in_sleep = [l for t, l in log if 21.0 <= t < 30.0]
        self.assertIn("SLEEP POSTURE", in_sleep)
        self.assertIn("HEAD DROP", in_sleep)
        self.assertNotIn("PHONE DISTRACTION", in_sleep)
        phone_sounds = {n for t, n in sounds if n and 3.0 <= t < 11.0}
        self.assertTrue(phone_sounds <= {"phone", "phone_critical", "head_down"}, phone_sounds)
        sleep_sounds = {n for t, n in sounds if n and 21.5 <= t < 29.0}
        self.assertTrue({"phone", "phone_critical"}.isdisjoint(sleep_sounds), sleep_sounds)


# ------------------------------------------------------------------------------ caméra arrière + mains hors du volant
class _FakeHandsDetector:
    """Détecteur de mains simulé : `on` = une main au centre de la zone, sinon aucune main."""
    def __init__(self, zone):
        self.zone, self.on = zone, True

    def detect(self, frame, t_ms):
        if not self.on:
            return []
        from dms.perception.hands import observation_from_landmarks
        cx, cy = self.zone.polygon.mean(axis=0)
        w, h = self.zone.image_size
        pts = np.tile(np.array([[cx / w, cy / h]]), (21, 1)) + np.random.default_rng(0).normal(0, 0.003, (21, 2))
        return [observation_from_landmarks(pts, w, h, score=0.9)]


def make_wheel(fake=True):
    from wheel import WheelMonitor, demo_zone, load_config
    zone = demo_zone()
    det = _FakeHandsDetector(zone) if fake else None
    return WheelMonitor(load_config("hands_off"), zone, det), det


class WheelLevels(unittest.TestCase):
    def run_wheel(self, schedule, fps=30):
        """schedule = [(durée_s, mains_sur_volant, caméra_perdue)] -> [(t, niveau, on_wheel, rear_ok)]"""
        wm, det = make_wheel()
        frame = np.zeros((360, 640, 3), np.uint8)
        t, out = 0.0, []
        for dur, on, lost in schedule:
            det.on = on
            for _ in range(int(dur * fps)):
                wm.update(frame, int(t * 1000), True, lost)
                out.append((t, wm.level, wm.on_wheel, wm.rear_ok))
                t += 1 / fps
        return out

    def first(self, out, level):
        return next((t for t, lv, *_ in out if lv >= level), None)

    def test_levels_at_2_4_7_seconds(self):
        out = self.run_wheel([(2, True, False), (9, False, False)])
        for lvl, expected in ((1, 4.0), (2, 6.0), (3, 9.0)):
            self.assertAlmostEqual(self.first(out, lvl), expected, delta=0.25, msg=f"level {lvl}")

    def test_hands_on_wheel_means_level_zero(self):
        out = self.run_wheel([(5, True, False)])
        self.assertTrue(all(lv == 0 and on for _, lv, on, _ in out))

    def test_short_loss_of_a_hand_is_ignored(self):
        out = self.run_wheel([(1, True, False), (0.15, False, False), (3, True, False)])
        self.assertTrue(all(lv == 0 for _, lv, *_ in out))

    def test_taking_the_wheel_back_resets_the_level(self):
        out = self.run_wheel([(1, True, False), (5, False, False), (2, True, False)])
        self.assertEqual(out[-1][1], 0)
        self.assertGreaterEqual(max(lv for _, lv, *_ in out), 2)

    def test_lost_rear_camera_raises_no_alert(self):
        out = self.run_wheel([(1, True, False), (10, False, True)])
        self.assertTrue(all(lv == 0 for _, lv, *_ in out))
        self.assertFalse(out[-1][3])


class RearCameraSource(unittest.TestCase):
    def test_video_file_as_rear_camera(self):
        import tempfile
        from wheel import RearSource
        path = os.path.join(tempfile.mkdtemp(), "rear.mp4")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
        for i in range(60):
            vw.write(np.full((240, 320, 3), i * 4, np.uint8))
        vw.release()
        src = RearSource(video=path)
        frame, fresh, lost = src.poll(0.0)
        self.assertIsNotNone(frame)
        self.assertFalse(lost)
        frame2, fresh2, _ = src.poll(1.0)           # one second later: new frames
        self.assertTrue(fresh2)
        src.release()

    def test_same_index_for_both_cameras_is_refused(self):
        from main import parse_args, setup_wheel
        args = parse_args(["--camera", "1", "--rear-camera", "1", "--no-display"])
        wheel, rear, msg = setup_wheel(args)
        self.assertIsNone(wheel)
        self.assertIsNone(rear)

    def test_no_rear_camera_given_means_hands_off_disabled_not_a_crash(self):
        from main import parse_args, setup_wheel
        wheel, rear, msg = setup_wheel(parse_args(["--no-display"]))
        self.assertIsNone(wheel)
        self.assertIn("--rear-camera", msg)


class DemoWithHands(unittest.TestCase):
    """Demo : the front scenario (phone, nods, asleep) and the rear scenario (hands off) together."""

    def run_demo(self, seconds=44):
        from main import DriverMonitor, parse_args, setup_wheel
        args = parse_args(["--demo", "--no-display"])
        wheel, rear, msg = setup_wheel(args)
        mon = DriverMonitor(_NoFaceDetector(), audio_alerts.AlertSounds(enabled=False), args, wheel, True, msg)
        log, sounds = [], []
        mon.sounds = SimpleNamespace(request=lambda n, *a, **k: sounds.append((mon.prev_t, n)), enabled=False)
        mon.log_event = lambda now, label, color, detail="": log.append((now, label))
        frame = np.zeros((720, 1280, 3), np.uint8)
        last = None
        for i in range(int(seconds * 30)):
            last = mon.process(frame.copy(), i / 30.0)
        return log, sounds, last, mon

    def test_hands_off_levels_alone_then_no_control_with_sleep(self):
        log, sounds, _, _ = self.run_demo()
        alone = [l for t, l in log if 33.0 <= t < 43.0]
        self.assertTrue({"HANDS OFF L1", "HANDS OFF L2", "HANDS OFF L3"} <= set(alone), alone)
        self.assertIn("HANDS ON WHEEL", [l for t, l in log if 42.0 <= t < 44.0])
        self.assertNotIn("NO CONTROL", alone)
        both = [l for t, l in log if 22.0 <= t < 30.0]
        self.assertIn("NO CONTROL", both)
        names = {n for t, n in sounds if n and 38.0 <= t < 42.0}
        self.assertIn("hands_3", names)
        self.assertIn("no_control", {n for t, n in sounds if n and 24.5 <= t < 29.0})

    def test_phone_episode_has_no_hands_alert(self):
        log, sounds, _, _ = self.run_demo(12)
        self.assertFalse([l for t, l in log if l.startswith("HANDS")])

    def test_front_camera_stays_big_and_rear_view_is_small(self):
        _, _, frame, mon = self.run_demo(36)       # hands off, no other alert at 36 s: the rear view is visible
        self.assertEqual(frame.shape, (720, 1280, 3))          # the output is the FRONT camera size
        border = tuple(int(v) for v in frame[302 + 1, 11])      # top-left corner of the rear view : coloured border
        self.assertNotEqual(border, (0, 0, 0))
        pw = int(1280 * mon.rear_scale)
        self.assertLess(pw * int(pw * 0.5625), 0.10 * 1280 * 720)   # < 10 % of the window area

    def test_rear_view_can_be_hidden_and_resized(self):
        _, _, _, mon = self.run_demo(5)
        mon.rear_visible = False
        f1 = mon.process(np.zeros((720, 1280, 3), np.uint8), 5.1)
        self.assertEqual(int(f1[330, 100].sum()), 0)            # nothing drawn where the rear view was
        mon.rear_visible, mon.rear_scale = True, 0.12
        mon.process(np.zeros((720, 1280, 3), np.uint8), 5.2)
