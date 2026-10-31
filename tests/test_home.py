import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from cockpit import theme
from cockpit.config import load
from cockpit.demo_state import DemoStateService, fixed_state
from cockpit.main_window import HOME, MainWindow


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    a.setStyle("Fusion")
    a.setStyleSheet(theme.qss())
    return a


def spin(app, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def test_home_starts_then_flies_to_live(app):
    win = MainWindow(DemoStateService(), load(), home=True)
    win.resize(1366, 768)
    win.show()
    assert win.stack.currentIndex() == HOME
    win.on_state(fixed_state("normal"))
    spin(app, 0.2)
    assert win.stack.currentIndex() == HOME
    win._enter_live()
    assert not win.live.left.car.car_visible
    spin(app, 2.2)
    assert win.stack.currentIndex() == 0
    assert win.live.left.car.car_visible
    assert win._flight is None and not win._entering
    win.close()


def test_home_is_skipped_by_default(app):
    win = MainWindow(DemoStateService(), load())
    assert win.stack.currentIndex() == 0
    win.close()


def test_navigation_between_pages_ends_cleanly(app):
    win = MainWindow(DemoStateService(), load())
    win.resize(1366, 768)
    win.show()
    win.on_state(fixed_state("normal"))
    spin(app, 0.2)
    win.show_page(2)
    assert not win.live.left.car.car_visible
    spin(app, 1.4)
    assert win.stack.currentIndex() == 2 and win._trans is None
    assert win.settings_page.showcase.car_visible and win.live.left.car.car_visible
    win.show_page(1)
    spin(app, 0.7)
    assert win.stack.currentIndex() == 1 and win._trans is None
    win.show_page(0)
    win.show_page(2)
    spin(app, 1.4)
    assert win.stack.currentIndex() == 2 and win._trans is None
    win.close()