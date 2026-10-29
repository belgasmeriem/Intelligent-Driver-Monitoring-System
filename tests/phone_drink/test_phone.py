from helpers import *


def types(evs):
    return [e["type"] for e in evs]


def test_phone_call_at_ear_levels():
    m = make_monitor()
    scene = dict(face=face(yaw=35), hands=[hand_at(225, 240)], dets=[phone_at(215, 240)])
    res, evs, t = run(m, 0.8, 0, **scene)
    assert res.phone.active and res.phone.level == 0 and res.phone.subtype == "call"
    res, evs2, t = run(m, 0.6, t, **scene)               # ~1,4 s
    assert res.phone.level == 1
    res, evs3, t = run(m, 1.0, t, **scene)               # > 2 s
    assert res.phone.level == 2 and res.phone.message == "Téléphone détecté"
    assert "phone_start" in types(evs + evs2 + evs3)
    # fin
    res, evs4, t = run(m, 1.5, t, face=face())
    assert not res.phone.active and "phone_end" in types(evs4)
    assert m.phone.episodes and m.phone.episodes[0]["subtype"] == "call"


def test_phone_use_in_hand_head_down():
    m = make_monitor()
    scene = dict(face=face(pitch=25), hands=[hand_at(320, 430)], dets=[phone_at(320, 430)])
    res, _, _ = run(m, 2.5, 0, **scene)
    assert res.phone.active and res.phone.subtype == "use" and res.phone.level == 2
    assert res.pitch_down == 25


def test_phone_on_desk_not_flagged():
    m = make_monitor()
    res, evs, _ = run(m, 5.0, 0, face=face(), hands=[], dets=[phone_at(500, 440)])
    assert not res.phone.active and evs == []


def test_phone_far_from_face_in_hand_not_flagged():
    m = make_monitor()
    # téléphone tenu en main mais très loin du visage (ex. passager) : near_face échoue
    res, _, _ = run(m, 3.0, 0, face=face(), hands=[hand_at(900, 700)], dets=[phone_at(900, 700)])
    assert not res.phone.active


def test_ear_alone_needs_confidence():
    m = make_monitor()
    res, _, _ = run(m, 3.0, 0, face=face(), hands=[], dets=[phone_at(215, 240, conf=0.35)])
    assert not res.phone.active
    m2 = make_monitor()
    res, _, _ = run(m2, 3.0, 0, face=face(), hands=[], dets=[phone_at(215, 240, conf=0.6)])
    assert res.phone.active


def test_probable_call_hand_at_ear_no_phone():
    m = make_monitor()
    scene = dict(face=face(), hands=[hand_at(225, 250)], dets=[])
    res, _, _ = run(m, 1.5, 0, **scene)
    assert not res.phone.active                          # trop court
    res, _, _ = run(m, 2.0, 1.5, **scene)
    assert res.phone.active and res.phone.subtype == "call_probable" and res.phone.level == 1
    assert res.phone.confidence < 0.6


def test_hand_on_shoulder_not_probable():
    m = make_monitor()
    res, _, _ = run(m, 5.0, 0, face=face(), hands=[hand_at(225, 520)], dets=[])
    assert not res.phone.active


def test_brief_detection_loss_tolerated():
    m = make_monitor()
    scene = dict(face=face(), hands=[hand_at(225, 240)], dets=[phone_at(215, 240)])
    _, _, t = run(m, 1.0, 0, **scene)
    _, _, t = run(m, 0.4, t, face=face(), hands=[], dets=[])       # YOLO rate 0,4 s
    res, evs, t = run(m, 1.5, t, **scene)
    assert res.phone.active and res.phone.level == 2
    assert len(m.phone.episodes) == 0


def test_single_episode_when_detection_flips_between_box_and_probable():
    """Reproduit la session réelle : l'appel ne doit PAS être coupé quand YOLO clignote."""
    m = make_monitor()
    hand = hand_at(225, 250)
    scene_box = dict(face=face(yaw=30), hands=[hand], dets=[phone_at(215, 240)])
    scene_nobox = dict(face=face(yaw=30), hands=[hand], dets=[])
    t = 0.0
    for _ in range(6):                                     # alternance 1,5 s détecté / 1,5 s caché
        _, _, t = run(m, 1.5, t, **scene_box)
        _, _, t = run(m, 1.5, t, **scene_nobox)
    res, evs, t = run(m, 1.5, t, face=face())              # fin de l'appel
    ends = [e for e in evs if e["type"] == "phone_end"]
    assert len(m.phone.episodes) == 1 and len(ends) == 1
    ep = m.phone.episodes[0]
    assert ep["duration"] > 17 and ep["start"] < 0.6       # début réel, pas le début après confirmation


def test_probable_only_stays_capped_at_level_1():
    m = make_monitor()
    res, _, _ = run(m, 8.0, 0, face=face(), hands=[hand_at(225, 250)], dets=[])
    assert res.phone.active and res.phone.subtype == "call_probable" and res.phone.level == 1


def test_box_after_probable_escalates_normally():
    m = make_monitor()
    _, _, t = run(m, 4.0, 0, face=face(), hands=[hand_at(225, 250)], dets=[])
    res, _, t = run(m, 1.0, t, face=face(), hands=[hand_at(225, 250)], dets=[phone_at(215, 240)])
    assert res.phone.level == 2 and res.phone.subtype == "call"
