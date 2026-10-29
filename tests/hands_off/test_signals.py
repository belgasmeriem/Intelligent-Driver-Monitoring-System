import numpy as np

from dms.calibration.wheel_zone import WheelZone
from dms.events.distraction.hands_off.signals import WheelContactTracker, hand_on_wheel
from dms.perception.hand_types import HandObservation
from dms.perception.hands import observation_from_landmarks
from dms.perception.hands_yolo import observation_from_box

ZONE = WheelZone(np.array([[100, 100], [300, 100], [300, 200], [100, 200]], float), (640, 480))


def hand(cx, cy, spread=5.0):
    pts = np.array([[cx, cy]] * 21, float) + np.linspace(-spread, spread, 21)[:, None]
    return HandObservation(points=pts, palm_center=(cx, cy), score=0.9)


def test_hand_on_wheel():
    assert hand_on_wheel(hand(200, 150), ZONE)
    assert not hand_on_wheel(hand(500, 400), ZONE)


def test_palm_outside_but_most_points_inside():
    h = hand(340, 150, spread=0)                                        # paume à 40 px du bord
    h.points = np.array([[250, 150]] * 15 + [[340, 150]] * 6, float)    # 15 points sur 21 dans la zone
    assert hand_on_wheel(h, ZONE, min_inside_ratio=0.35, margin_px=10)


def test_observation_from_landmarks_pixels_and_palm():
    xy = np.full((21, 2), 0.5)
    obs = observation_from_landmarks(xy, 640, 480)
    assert obs.palm_center == (320.0, 240.0) and obs.points.shape == (21, 2)


def test_observation_from_box():
    obs = observation_from_box((100, 100, 200, 160), 0.8, grid=3)
    assert obs.palm_center == (150.0, 130.0) and obs.points.shape == (9, 2) and obs.box == (100, 100, 200, 160)


def test_tracker_counts_hands_on_wheel():
    tr = WheelContactTracker(ZONE, loss_tolerance_s=0.25)
    ch = tr.update([hand(150, 150), hand(250, 150), hand(500, 400)], 0)
    assert ch["hands_detected"].value == 3 and ch["hands_on_wheel"].value == 2


def test_tracker_tolerates_short_loss_only():
    tr = WheelContactTracker(ZONE, loss_tolerance_s=0.25)
    tr.update([hand(150, 150)], 0)
    assert tr.update([], 100)["hands_on_wheel"].value == 1             # perte courte : toujours sur le volant
    assert tr.update([], 400)["hands_on_wheel"].value == 0             # perte longue : plus de contact


def test_confidence_without_hands():
    tr = WheelContactTracker(ZONE, no_hand_confidence=0.6)
    assert tr.update([], 0)["hands_on_wheel"].confidence == 0.6
