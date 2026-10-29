"""Téléphone (visage presque entier, yeux en bas) vs nodding / chute de tête (visage presque caché)."""
import math, os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from face_tilt import FaceTilt, face_ratio  # noqa: E402
from head_down_cause import PHONE, SLEEP, UNKNOWN, CauseConfig, HeadDownClassifier  # noqa: E402

PTS = {10: (0, -93.9, 29.9), 1: (0, 0, 0), 152: (0, 66, 12)}   # front, nez, menton (modèle de head_pose.py)


def px_at(pitch_deg):
    a = math.radians(pitch_deg); c, s = math.cos(a), math.sin(a)
    px = np.zeros((478, 2))
    for i, (x, y, z) in PTS.items():
        y2, z2 = y * c - z * s, y * s + z * c
        f = 1280.0 / (600.0 + z2)
        px[i] = (640 + x * f, 360 + y2 * f)
    return px


def warm(ft, n=30):
    for i in range(n):
        ft.update(i * 0.03, True, px_at(0.0), 0.0)
    return n * 0.03


def test_tilt_grows_with_pitch():
    ft = FaceTilt(); t = warm(ft)
    vals = [ft.update(t + i, True, px_at(p), p) for i, p in enumerate((0, 15, 25, 35, 45, 55, 65))]
    assert vals == sorted(vals)
    assert vals[0] == 0 and vals[2] < 0.3 and vals[-1] == 1.0     # 25° (téléphone) bas ; 65° (tête tombée) plein


def test_baseline_is_per_driver():
    """Un visage dont le ratio de face est différent ne déclenche rien : on compare au neutre du conducteur."""
    ft = FaceTilt()
    px = px_at(0.0); px[10, 1] -= 20          # front plus haut : ratio neutre plus grand
    for i in range(30):
        ft.update(i * 0.03, True, px, 0.0)
    assert ft.update(2.0, True, px, 0.0) == 0.0


def test_no_baseline_yet_means_zero():
    assert FaceTilt().update(0.0, True, px_at(60), 60.0) == 0.0


def test_lost_face_keeps_a_big_tilt():
    ft = FaceTilt(); t = warm(ft)
    assert ft.update(t, True, px_at(60), 60.0) == 1.0
    assert ft.update(t + 5.0, False, None, None) == 1.0       # visage perdu tête très inclinée : pas de « rassurance »
    ft2 = FaceTilt(); t = warm(ft2)
    ft2.update(t, True, px_at(25), 25.0)
    assert ft2.update(t + 5.0, False, None, None) == 0.0


def run(pitch, closure, look, tilt, secs=4.0, ctx=0.0):
    clf = HeadDownClassifier(CauseConfig()); st = None; t = 0.0
    while t < secs:
        st = clf.update(t, pitch, True, closure, look, True, ctx, tilt); t += 0.05
    return st


def test_phone_small_tilt_eyes_down():
    st = run(pitch=25, closure=0.3, look=0.7, tilt=0.1)
    assert st.cause == PHONE


def test_far_tilt_with_eyes_open_is_not_phone():
    """Cas signalé : tête tombée (front/cheveux dominants), yeux ouverts qui « regardent en bas » : ce n'est PAS le téléphone."""
    st = run(pitch=55, closure=0.1, look=0.7, tilt=1.0)
    assert st.cause == SLEEP and "tilt" in st.reason


def test_medium_tilt_is_not_phone():
    st = run(pitch=38, closure=0.2, look=0.7, tilt=0.6)
    assert st.cause != PHONE


def test_old_callers_unchanged():
    clf = HeadDownClassifier(); st = None; t = 0.0
    while t < 3.0:
        st = clf.update(t, 25, True, 0.3, 0.7, True, 0.0); t += 0.05
    assert st.cause == PHONE
