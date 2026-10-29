from helpers import *


def test_single_sip_counted_not_alerted_plan_strict():
    m = make_monitor(**{"drink.active_level": 0})            # comportement strict du plan
    scene = dict(face=face(pitch=-15), hands=[hand_at(320, 310)], dets=[bottle_at(320, 330)])
    _, evs1, t = run(m, 0.5, 0, face=face())
    res, evs2, t = run(m, 2.0, t, **scene)
    assert res.drink.active and res.drink.level == 0
    res, evs3, t = run(m, 1.0, t, face=face())
    types = [e["type"] for e in evs1 + evs2 + evs3]
    assert "drink" in types and "drink_prolonged" not in types
    assert res.drink.count_window == 1 and res.drink.level == 0
    assert m.drink.episodes[0]["counted"]


def test_yawn_with_hand_is_not_drinking():
    m = make_monitor()
    res, evs, _ = run(m, 3.0, 0, face=face(jaw=0.9), hands=[hand_at(320, 310)], dets=[])
    assert not res.drink.active and evs == []
    assert res.drink.hand_over_mouth                     # exporté pour le module fatigue


def test_prolonged_drinking_alert():
    m = make_monitor()
    scene = dict(face=face(pitch=-12), hands=[hand_at(320, 310)], dets=[bottle_at(320, 330)])
    res, evs, t = run(m, 3.5, 0, **scene)
    assert res.drink.level == 1 and "drink_prolonged" in [e["type"] for e in evs]
    res, _, t = run(m, 3.0, t, **scene)
    assert res.drink.level == 2


def test_repeated_sips_alert():
    m = make_monitor()
    scene = dict(face=face(pitch=-12), hands=[hand_at(320, 310)], dets=[bottle_at(320, 330)])
    t, levels, allev = 0.0, [], []
    for _ in range(3):
        _, e1, t = run(m, 1.5, t, **scene)
        res, e2, t = run(m, 2.0, t, face=face())
        allev += e1 + e2
    assert res.drink.count_window == 3 and res.drink.level == 1
    assert "drink_repeated" in [e["type"] for e in allev]
    res, _, t = run(m, 62.0, t, face=face())             # la fenêtre de 60 s expire
    assert res.drink.count_window == 0 and res.drink.level == 0


def test_bottle_without_head_or_hand_not_drinking():
    m = make_monitor()
    res, _, _ = run(m, 3.0, 0, face=face(), hands=[], dets=[bottle_at(320, 340)])
    assert not res.drink.active                          # bouteille devant la bouche mais ni main ni tête


def test_bottle_on_desk_not_drinking():
    m = make_monitor()
    res, _, _ = run(m, 3.0, 0, face=face(pitch=-12), hands=[hand_at(500, 600)], dets=[bottle_at(500, 600)])
    assert not res.drink.active


def test_face_lost_while_drinking_is_held():
    m = make_monitor()
    scene = dict(face=face(pitch=-12), hands=[hand_at(320, 310)], dets=[bottle_at(320, 330)])
    _, _, t = run(m, 1.0, 0, **scene)
    res, _, t = run(m, 0.3, t, face=face(found=False), hands=[hand_at(320, 310)], dets=[bottle_at(320, 330)])
    assert res.drink.active and "perdu" in " ".join(res.quality["reasons"])


def test_default_gives_warning_as_soon_as_sip_confirmed():
    m = make_monitor()                                        # active_level = 1 par défaut
    scene = dict(face=face(pitch=-15), hands=[hand_at(320, 310)], dets=[bottle_at(320, 330)])
    res, evs, t = run(m, 0.2, 0, **scene)
    assert not res.drink.active and res.drink.level == 0      # < 0,35 s : pas encore confirmé
    res, evs2, t = run(m, 0.8, t, **scene)
    assert res.drink.active and res.drink.level == 1 and res.drink.message == "Boisson détectée"
    assert [e for e in evs2 if e["type"] == "drink_start"][0]["level"] == 1
    res, evs3, t = run(m, 1.5, t, face=face())
    assert res.drink.level == 0 and any(e["type"] == "drink" for e in evs3)


def test_bottle_held_just_below_mouth_is_near():
    m = make_monitor()
    # centre du récipient à ~1,3 x largeur du visage de la bouche, mais la boîte touche la zone de la bouche
    scene = dict(face=face(pitch=-15), hands=[hand_at(320, 380)], dets=[bottle_at(320, 430, h=240)])
    res, _, _ = run(m, 1.0, 0, **scene)
    assert res.drink.near and res.drink.active


def test_diagnostics_exposed():
    m = make_monitor()
    res, _, _ = run(m, 0.5, 0, face=face(pitch=-15), hands=[hand_at(320, 310)], dets=[bottle_at(320, 330)])
    d = res.to_dict()["drinking"]["debug"]
    assert d == {"containers": 1, "near": True, "hand": True, "head_back": True}
