from helpers import *
from dms_pd.pipeline import PhoneDrinkMonitor
from dms_pd.config import load_config


def test_calibration_detects_sign_and_neutral():
    for true_sign in (+1, -1):
        m = PhoneDrinkMonitor(load_config(), calibrate=True)
        t = 0.0
        res, _, t = run(m, 3.2, t, face=face(pitch=7.0))                     # neutre : pitch brut 7°
        assert m.calib.phase == "down" and abs(m.calib.neutral_pitch - 7.0) < 1e-6
        res, _, t = run(m, 3.2, t, face=face(pitch=7.0 + true_sign * 22))    # tête baissée
        assert m.calib.done and m.calib.down_sign == true_sign
        res, _, t = run(m, 0.2, t, face=face(pitch=7.0 + true_sign * 30))
        assert abs(res.pitch_down - 30) < 1e-6                              # baisser = positif


def test_calibration_restarts_without_face():
    m = PhoneDrinkMonitor(load_config(), calibrate=True)
    run(m, 0.1, 0, face=face())                                              # démarre
    res, _, t = run(m, 4.0, 0.1, face=face(found=False))
    assert not m.calib.done


def test_no_head_cues_before_calibration():
    m = make_monitor(calibrated=False)
    res, _, _ = run(m, 1.0, 0, face=face(pitch=30))
    assert res.pitch_down is None


def test_to_dict_is_json_serialisable():
    import json
    m = make_monitor()
    res, _, _ = run(m, 0.5, 0, face=face(), hands=[hand_at(225, 240)], dets=[phone_at(215, 240)])
    d = res.to_dict()
    json.dumps(d)
    assert set(d) == {"t", "phone", "drinking", "quality", "head", "events"}


def test_quality_dark_and_small_face():
    m = make_monitor()
    res, _, _ = run(m, 0.2, 0, face=face(), lum=20.0)
    assert res.quality["confidence"] < 0.5
    assert any("sombre" in r for r in res.quality["reasons"])
