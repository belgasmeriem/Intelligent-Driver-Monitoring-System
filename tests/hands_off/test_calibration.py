import numpy as np

from dms.calibration import wheel_zone
from dms.calibration.wheel_zone import is_self_intersecting, order_by_angle

Z_ORDER = [(100, 100), (300, 100), (100, 300), (300, 300)]      # clics en « Z » : noeud papillon
TOUR = [(100, 100), (300, 100), (300, 300), (100, 300)]         # clics dans l'ordre du contour : carré


def _stub_window(monkeypatch, wait_key):
    import cv2

    handlers = {}
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda w, cb: handlers.update(cb=cb))
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: wait_key(handlers, cv2))


def test_z_order_is_self_intersecting_and_square_is_not():
    assert is_self_intersecting(Z_ORDER)
    assert not is_self_intersecting(TOUR)
    assert not is_self_intersecting(TOUR[:3])                   # un triangle ne se croise jamais


def test_order_by_angle_fixes_crossing_and_keeps_points():
    fixed = order_by_angle(Z_ORDER)
    assert not is_self_intersecting(fixed)
    assert {tuple(p) for p in fixed.astype(int).tolist()} == set(Z_ORDER)


def test_more_than_three_points_are_all_kept(monkeypatch):
    """Simule la fenêtre : 5 clics puis Entrée -> la zone a 5 sommets (pas seulement 3)."""
    clicks = [(100, 100), (300, 100), (350, 200), (300, 300), (100, 300)]
    state = {"i": 0}

    def wait_key(handlers, cv2):
        if state["i"] < len(clicks):
            handlers["cb"](cv2.EVENT_LBUTTONDOWN, *clicks[state["i"]], 0, None)
            state["i"] += 1
            return 255
        return 13                                                # Entrée

    _stub_window(monkeypatch, wait_key)
    zone = wheel_zone.calibrate_interactively(np.zeros((480, 640, 3), np.uint8))
    assert zone is not None and len(zone.polygon) == 5


def test_crossing_blocks_enter_until_reordered(monkeypatch):
    script = [("click", p) for p in Z_ORDER] + [("key", 13), ("key", ord("o")), ("key", 13)]
    state = {"i": 0}

    def wait_key(handlers, cv2):
        kind, val = script[state["i"]]
        state["i"] += 1
        if kind == "click":
            handlers["cb"](cv2.EVENT_LBUTTONDOWN, *val, 0, None)
            return 255
        return val

    _stub_window(monkeypatch, wait_key)
    zone = wheel_zone.calibrate_interactively(np.zeros((480, 640, 3), np.uint8))
    assert zone is not None and not is_self_intersecting(zone.polygon)
    assert state["i"] == len(script)                             # le premier Entrée a bien été refusé
