"""Direction de la tête : jamais de « -- », LEFT / RIGHT même quand la pose est rejetée ou le visage perdu."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cockpit.head_direction import (DOWN, FORWARD, LEFT, NO_FACE, RIGHT, TILTED, UP, HeadDirection,  # noqa: E402
                                    direction_word, nose_yaw_estimate)


def face_px(ratio: float, width: float = 200.0) -> np.ndarray:
    """478 points : seuls le nez et les deux bords du visage comptent ici."""
    px = np.zeros((478, 3))
    px[234] = (500.0, 300.0, 0)
    px[454] = (500.0 + width, 300.0, 0)
    px[1] = (500.0 + ratio * width, 320.0, 0)
    return px


@pytest.mark.parametrize("yaw, pitch, roll, word", [
    (0, 0, 0, FORWARD), (25, 0, 0, LEFT), (-25, 0, 0, RIGHT), (0, 20, 0, DOWN), (0, -20, 0, UP), (0, 0, 30, TILTED),
    (25, 20, 0, DOWN),           # le bas gagne sur la gauche : comme classify_head_pose de main.py
    (19, 14, 19, FORWARD),       # sous les seuils
])
def test_direction_word_matches_main(yaw, pitch, roll, word):
    assert direction_word(yaw, pitch, roll) == word


def test_nose_estimate_sign_and_range():
    assert nose_yaw_estimate(face_px(0.5)) == pytest.approx(0.0)
    assert nose_yaw_estimate(face_px(0.2)) > 20          # nez vers la gauche de l'image : yaw > 0 (HEAD LEFT)
    assert nose_yaw_estimate(face_px(0.8)) < -20
    assert abs(nose_yaw_estimate(face_px(-3.0))) <= 90   # borné
    assert nose_yaw_estimate(face_px(0.5, width=2.0)) is None      # visage dégénéré
    assert nose_yaw_estimate(None) is None


def test_valid_pose_is_used_as_is():
    h = HeadDirection()
    v = h.update(0.0, True, 28.0, 2.0, 0.0, face_px(0.5))
    assert v.direction == LEFT and v.live and v.yaw == pytest.approx(28.0)


def test_rejected_pose_uses_the_nose_for_the_side():
    """Pose rejetée (yaw_rel None) mais visage visible : c'était « HEAD TURNED » sans sens, affiché -- dans Qt."""
    h = HeadDirection()
    for t in range(20):                                   # le conducteur regarde droit devant : le nez se recale
        h.update(t * 0.03, True, 1.0, 0.0, 0.0, face_px(0.49))
    assert h.update(1.0, True, None, None, None, face_px(0.15)).direction == LEFT
    assert h.update(1.1, True, None, None, None, face_px(0.90)).direction == RIGHT
    assert h.update(1.2, True, None, None, None, face_px(0.50)).direction == FORWARD


def test_bias_of_the_driver_is_learned():
    """Un conducteur dont le nez est naturellement décalé n'est pas déclaré « LEFT » dès que la pose saute."""
    h = HeadDirection()
    for t in range(60):
        h.update(t * 0.03, True, 0.0, 0.0, 0.0, face_px(0.40))      # neutre : nez à 0,40 => biais ~ +7,5°
    assert h.update(2.0, True, None, None, None, face_px(0.40)).direction == FORWARD


def test_face_lost_keeps_the_last_side_then_says_no_face():
    h = HeadDirection(hold_s=10.0)
    h.update(0.0, True, 30.0, 0.0, 0.0, face_px(0.5))
    v = h.update(0.5, False, None, None)
    assert v.direction == LEFT and not v.live and v.yaw == pytest.approx(30.0)
    assert h.update(9.9, False, None, None).direction == LEFT
    assert h.update(10.6, False, None, None).direction == NO_FACE


def test_face_lost_while_facing_forward_is_no_face_immediately():
    h = HeadDirection()
    h.update(0.0, True, 2.0, 1.0, 0.0, face_px(0.5))
    assert h.update(0.2, False, None, None).direction == NO_FACE      # on ne devine pas une direction


def test_never_seen_a_face():
    assert HeadDirection().update(0.0, False, None, None).direction == NO_FACE


def test_face_back_resets_live():
    h = HeadDirection()
    h.update(0.0, True, -30.0, 0.0, 0.0, face_px(0.5))
    assert h.update(1.0, False, None, None).direction == RIGHT
    v = h.update(2.0, True, 3.0, 0.0, 0.0, face_px(0.5))
    assert v.direction == FORWARD and v.live


def test_agrees_with_the_real_pose_pipeline():
    """Avec les vrais points 3D du modèle de head_pose.py : le nez donne le bon côté pour 25° et 45°."""
    cv2 = pytest.importorskip("cv2")
    sys.path.insert(0, os.environ.get("DMS_PROJECT", ""))
    hp = pytest.importorskip("head_pose")
    W, H = 1280, 720
    K = np.array([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1.0]])

    def project(yaw_deg):
        y = math.radians(yaw_deg)
        R = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
        rvec, _ = cv2.Rodrigues(R)
        pts, _ = cv2.projectPoints(hp.MODEL_POINTS, rvec, np.array([0, 0, 600.0]), K, np.zeros((4, 1)))
        px = np.tile([W / 2, H / 2, 0.0], (478, 1))
        for i, idx in enumerate(hp.LANDMARK_IDS):
            px[idx, :2] = pts[i].ravel()
        return px
    for yaw, word in ((25, LEFT), (45, LEFT), (-25, RIGHT), (-45, RIGHT)):
        assert direction_word(nose_yaw_estimate(project(yaw)), 0.0) == word, yaw
