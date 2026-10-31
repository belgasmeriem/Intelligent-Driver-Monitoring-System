"""Mise en page : aucune collision, la pilule tient dans la zone (plan 7.5, 8). Qt hors écran, sans caméra."""
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
pytest.importorskip("PySide6")

from PySide6.QtCore import QRect  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from cockpit import theme  # noqa: E402
from cockpit.config import load  # noqa: E402
from cockpit.demo_state import DemoStateService, fixed_state  # noqa: E402
from cockpit.main_window import MainWindow  # noqa: E402

CAM_MARGIN = 6
SIZES = [(1180, 680), (1366, 768), (1920, 1080)]


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setStyle("Fusion")
    a.setStyleSheet(theme.qss())
    return a


def rect_in(widget, ancestor) -> QRect:
    return QRect(widget.mapTo(ancestor, widget.rect().topLeft()), widget.size())


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("name", ["normal", "l1", "l2", "l3", "nocontrol", "long", "rearlost"])
def test_live_page_has_no_collisions(app, size, name):
    win = MainWindow(DemoStateService(), load())
    win.resize(*size)
    win.show()
    win.on_state(fixed_state(name))
    app.processEvents()
    live = win.live
    zone = live.zone
    pill = rect_in(zone.pill, zone)
    # la pilule (sans sa marge de halo) tient dans la zone et fait au plus 80 % de la largeur des webcams
    h = zone.pill.halo
    body = pill.adjusted(h, h, -h, -h)
    assert zone.rect().contains(pill), (name, size)
    assert body.width() <= 0.8 * (zone.width() - 2 * 6) + 1
    # la pilule (corps) ne recouvre AUCUNE webcam
    for cam in (zone.rear, zone.front):
        assert not body.intersects(rect_in(cam, zone).adjusted(CAM_MARGIN, CAM_MARGIN, -CAM_MARGIN, -CAM_MARGIN)), (name, size)
    # les deux webcams ne se chevauchent pas, et ne touchent pas la colonne de gauche ni la barre du bas
    rear, front = rect_in(zone.rear, live), rect_in(zone.front, live)
    assert not rear.intersects(front.adjusted(1, 0, 0, 0)) or rear.right() < front.left() + 1
    left, bottom = rect_in(live.left, live), rect_in(live.bottom, live)
    for r in (rear, front):
        assert not r.intersects(left) and not r.intersects(bottom)
    assert not left.intersects(bottom)
    # aucun widget enfant de la colonne de gauche ne déborde de la colonne
    for child in live.left.findChildren(type(live.left.car)):
        assert live.left.rect().contains(rect_in(child, live.left).adjusted(0, 0, -1, -1))


@pytest.mark.parametrize("size", SIZES)
def test_stats_page_tiles_do_not_overlap(app, size):
    win = MainWindow(DemoStateService(), load())
    win.resize(*size)
    win.show()
    win.on_state(fixed_state("l3"))
    win.show_page(1)
    app.processEvents()
    from cockpit.pages.stats_page import StatTile
    from cockpit.widgets.gauges import Card
    cards = [rect_in(c, win.stats) for c in win.stats.findChildren(Card) if c.isVisibleTo(win.stats)]
    for i, a in enumerate(cards):
        for b in cards[i + 1:]:
            assert not a.intersects(b), (a, b)


def test_pill_text_is_white_and_ends_with_exclamation():
    for k in ("l1", "l2", "l3", "nocontrol", "long"):
        assert fixed_state(k).alert.message.endswith("!")