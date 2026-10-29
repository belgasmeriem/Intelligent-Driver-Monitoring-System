import math
import numpy as np
from dms_pd.geometry import euler_from_matrix, wrap180


def rot(yaw=0, pitch=0, roll=0):
    y, p, r = map(math.radians, (yaw, pitch, roll))
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = Rz @ Ry @ Rx
    return m


def test_euler_recovery():
    for yaw, pitch, roll in [(0, 0, 0), (20, 10, -5), (-35, -20, 8), (50, 25, 0)]:
        y, p, r = euler_from_matrix(rot(yaw, pitch, roll))
        assert abs(y - yaw) < 0.5 and abs(p - pitch) < 0.5 and abs(r - roll) < 0.5


def test_flipped_axes_convention():
    flip = np.diag([1, -1, -1, 1]).astype(float)       # repère y bas / z avant
    for pitch in (-20, 0, 15):
        m = rot(0, pitch, 0)
        m[:3, :3] = flip[:3, :3] @ m[:3, :3]
        _, p, _ = euler_from_matrix(m)
        assert abs(abs(p) - abs(pitch)) < 0.5            # amplitude correcte, signe réglé par la calibration


def test_scale_ignored():
    m = rot(10, 5, 0)
    m[:3, :3] *= 7.0
    y, p, _ = euler_from_matrix(m)
    assert abs(y - 10) < 0.5 and abs(p - 5) < 0.5


def test_wrap():
    assert wrap180(190) == -170 and wrap180(-190) == 170
