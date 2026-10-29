import pytest

from dms.core.types import ChannelValue
from dms.events.distraction.hands_off.detector import HandsOffDetector
from dms.events.distraction.hands_off.scoring import score_from_duration

FPS = 30


def run(det, segments):
    """segments : [(durée en s, nombre de mains sur le volant)] ; renvoie les événements."""
    events, t = [], 0
    for dur, on in segments:
        for _ in range(int(dur * FPS)):
            e = det.update({"hands_on_wheel": ChannelValue(float(on), 0.9)}, int(t * 1000 / FPS))
            t += 1
            if e:
                events.append(e)
    return events, det


def test_contact_never_alerts():
    events, det = run(HandsOffDetector(), [(20, 2)])
    assert events == [] and det.state == "ok" and det.score == 0.0


def test_one_hand_is_enough_by_default():
    _, det = run(HandsOffDetector(), [(10, 1)])
    assert det.state == "ok"


def test_levels_follow_duration():
    det = HandsOffDetector(2.0, 4.0, 7.0)
    _, det = run(det, [(1.5, 0)]); assert det.state == "ok"
    det = HandsOffDetector(2.0, 4.0, 7.0)
    _, det = run(det, [(3.0, 0)]); assert det.state == "niveau_1"
    det = HandsOffDetector(2.0, 4.0, 7.0)
    _, det = run(det, [(5.0, 0)]); assert det.state == "niveau_2"
    det = HandsOffDetector(2.0, 4.0, 7.0)
    _, det = run(det, [(8.0, 0)]); assert det.state == "niveau_3"


def test_event_emitted_once_when_contact_resumes():
    events, det = run(HandsOffDetector(), [(2, 2), (8, 0), (3, 2)])
    assert len(events) == 1
    e = events[0]
    assert e.axe == 7 and e.duree_s == pytest.approx(8.0, abs=0.2) and e.valeur >= 7.0
    assert det.state == "ok"


def test_short_period_below_level_1_gives_no_event():
    events, _ = run(HandsOffDetector(), [(2, 2), (1.0, 0), (3, 2)])
    assert events == []


def test_hysteresis_keeps_state_during_recovery():
    det = HandsOffDetector(2.0, 4.0, 7.0, recover_s=0.5)
    run(det, [(3, 0)])
    assert det.state == "niveau_1"
    for i in range(5):                                    # 5 images de contact : moins de 0,5 s
        det.update({"hands_on_wheel": ChannelValue(2.0, 0.9)}, 3000 + i * 33)
    assert det.state == "niveau_1"


def test_flicker_during_recovery_continues_same_period():
    events, _ = run(HandsOffDetector(), [(3, 0), (0.2, 2), (3, 0), (2, 2)])
    assert len(events) == 1 and events[0].duree_s > 6.0


def test_flush_closes_open_period():
    det = HandsOffDetector()
    run(det, [(5, 0)])
    e = det.flush(5000)
    assert e is not None and e.duree_s == pytest.approx(5.0, abs=0.2) and det.state == "ok"


def test_invalid_thresholds_rejected():
    with pytest.raises(ValueError):
        HandsOffDetector(4.0, 2.0, 7.0)


def test_score_curve():
    assert score_from_duration(0) == 0 and score_from_duration(2.0) == 35
    assert score_from_duration(4.0) == 70 and score_from_duration(99) == 100
