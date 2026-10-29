import numpy as np
import pytest

from dms.calibration.wheel_zone import WheelZone

SQUARE = [[100, 100], [200, 100], [200, 200], [100, 200]]


def test_inside_outside():
    z = WheelZone(np.array(SQUARE, float), (640, 480))
    assert z.contains((150, 150))
    assert not z.contains((300, 150))


def test_margin_tolerates_close_points():
    z = WheelZone(np.array(SQUARE, float), (640, 480))
    assert not z.contains((210, 150))
    assert z.contains((210, 150), margin_px=15)
    assert not z.contains((230, 150), margin_px=15)


def test_signed_distance_sign_and_value():
    z = WheelZone(np.array(SQUARE, float), (640, 480))
    d = z.signed_distance([(150, 150), (250, 150)])
    assert d[0] == pytest.approx(50) and d[1] == pytest.approx(-50)


def test_concave_polygon():
    poly = [[0, 0], [100, 0], [100, 100], [50, 40], [0, 100]]       # encoche en bas
    z = WheelZone(np.array(poly, float), (200, 200))
    assert z.contains((50, 20)) and not z.contains((50, 80))


def test_minimum_three_points():
    with pytest.raises(ValueError):
        WheelZone(np.array([[0, 0], [1, 1]], float), (10, 10))


def test_scaled_and_save_load(tmp_path):
    z = WheelZone(np.array(SQUARE, float), (640, 480))
    big = z.scaled(1280, 960)
    assert big.contains((300, 300)) and big.image_size == (1280, 960)
    z.save(tmp_path / "zone.json")
    z2 = WheelZone.load(tmp_path / "zone.json")
    assert np.allclose(z2.polygon, z.polygon) and z2.image_size == (640, 480)
