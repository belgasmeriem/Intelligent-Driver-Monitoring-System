"""Fenêtre principale : un QStackedWidget (Live, Statistiques) lit le même état ; changer de page n'arrête rien."""
from __future__ import annotations

import time

from PySide6.QtCore import QPoint, QRectF, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QMainWindow, QMessageBox, QStackedWidget

from . import history as H
from . import settings as S
from .pages.home_page import HomePage
from .pages.live_page import LivePage
from .pages.settings_page import SettingsPage
from .pages.stats_page import StatsPage
from .state import UiState
from .widgets.flight_overlay import FadeOverlay, FlightOverlay
from .widgets.wheel_zone_dialog import WheelZoneDialog

HOME = 3
HOME_MIN_S = 3.2
HOME_READY_S = 1.0
HOME_MAX_S = 25.0
NAV_FLIGHT_MS = 950


class MainWindow(QMainWindow):
    def __init__(self, service, cfg: dict, fullscreen: bool = False, home: bool = False):
        super().__init__()
        self.service = service
        self.setWindowTitle("DMS - Driver Monitoring System")
        self.setMinimumSize(1180, 680)
        self.resize(1366, 768)
        self.latest: UiState | None = None
        self._zone_prompted = False

        self.stack = QStackedWidget()
        self.live = LivePage(cfg)
        self.stats = StatsPage(cfg)
        self.stack.addWidget(self.live)
        self.stack.addWidget(self.stats)
        self.settings = S.load()
        self.settings_page = SettingsPage(self.settings)
        self.stack.addWidget(self.settings_page)
        self.home = HomePage()
        self.stack.addWidget(self.home)
        self.setCentralWidget(self.stack)
        self._entering = False
        self._flight: FlightOverlay | None = None
        self._trans = None

        # navigation
        self.live.stats_requested.connect(lambda: self.show_page(1))
        self.stats.live_requested.connect(lambda: self.show_page(0))
        self.live.settings_requested.connect(lambda: self.show_page(2))
        self.settings_page.live_requested.connect(lambda: self.show_page(0))
        self.settings_page.changed.connect(self._on_settings_changed)
        self.settings_page.sound_changed.connect(self.live.bottom.sound.setChecked)
        # commandes -> service
        b = self.live.bottom
        b.sound_toggled.connect(service.set_sound)
        b.recalibrate.connect(service.recalibrate)
        b.rear_visibility.connect(service.set_rear_visible)
        b.redraw_wheel.connect(self.open_zone_dialog)
        service.state_ready.connect(self.on_state)
        service.fatal.connect(self.on_fatal)
        service.zone_needed.connect(self._on_zone_needed)

        self._apply_settings()
        self._autosave = QTimer(self)
        self._autosave.setInterval(30000)
        self._autosave.timeout.connect(self._save_session)
        self._autosave.start()

        if home:
            self.stack.setCurrentIndex(HOME)
            self._home_t0 = time.monotonic()
            self._ready_t: float | None = None
            self.home.skip_requested.connect(self._enter_live)
            self._home_timer = QTimer(self)
            self._home_timer.setInterval(150)
            self._home_timer.timeout.connect(self._home_tick)
            self._home_timer.start()

        QShortcut(QKeySequence("F11"), self, self.toggle_fullscreen)
        QShortcut(QKeySequence("Esc"), self, self.exit_fullscreen)
        QShortcut(QKeySequence("Ctrl+Q"), self, self.close)
        if fullscreen:
            self.showFullScreen()

    # ------------------------------------------------------------------ pages
    def show_page(self, index: int):
        cur = self.stack.currentIndex()
        if index == cur:
            self._switch(index)
            return
        if cur == HOME or self._entering:
            return
        self._finish_transition()
        if not self.isVisible():
            self._switch(index)
        elif {cur, index} == {0, 2}:
            self._fly_between(cur, index)
        else:
            self._fade_to(index)

    def _car_widget(self, index: int):
        return self.live.left.car if index == 0 else self.settings_page.showcase

    def _fly_between(self, old: int, new: int):
        src_w, dst_w = self._car_widget(old), self._car_widget(new)
        src_w.set_car_visible(False)
        snap = self.stack.currentWidget().grab()
        origin = src_w.mapTo(self.stack, QPoint(0, 0))
        src = QRectF(src_w.image_rect()).translated(origin.x(), origin.y())
        flight = FlightOverlay(self.stack, snap, self.live.left.car.img, src, NAV_FLIGHT_MS)
        dst_w.set_car_visible(False)
        self._switch(new)
        flight.raise_()

        def restore():
            src_w.set_car_visible(True)
            dst_w.set_car_visible(True)

        self._trans = (flight, restore)
        flight.finished.connect(self._finish_transition)
        QTimer.singleShot(60, lambda: self._launch_nav(flight, dst_w))

    def _launch_nav(self, flight: FlightOverlay, dst_w):
        if self._trans is None or self._trans[0] is not flight:
            return
        origin = dst_w.mapTo(self.stack, QPoint(0, 0))
        flight.launch(QRectF(dst_w.image_rect()).translated(origin.x(), origin.y()))

    def _fade_to(self, index: int):
        fade = FadeOverlay(self.stack, self.stack.currentWidget().grab())
        self._switch(index)
        fade.raise_()
        self._trans = (fade, lambda: None)
        fade.finished.connect(self._finish_transition)
        QTimer.singleShot(0, lambda: self._start_fade(fade))

    def _start_fade(self, fade: FadeOverlay):
        if self._trans is not None and self._trans[0] is fade:
            fade.start(self.stack.currentWidget().grab())

    def _finish_transition(self):
        if self._trans is None:
            return
        overlay, restore = self._trans
        self._trans = None
        overlay.anim.stop()
        overlay.hide()
        overlay.deleteLater()
        restore()

    def _switch(self, index: int):
        self.stack.setCurrentIndex(index)
        if index == 1:
            self._save_session()
            self.stats.set_history(H.load())
        if index == 2 and self.latest is not None:
            self.settings_page.set_sound(self.latest.sound_enabled)
        if self.latest is not None:                       # au retour, la page montre l'état le plus récent
            self._paint(self.latest)

    def on_state(self, s: UiState):
        self.latest = s
        self._paint(s)                                    # une page cachée ne se redessine pas
        if s.zone_missing and not self._zone_prompted and self.stack.currentIndex() != HOME and not self._entering:
            self._zone_prompted = True
            QTimer.singleShot(600, self.open_zone_dialog)

    def _paint(self, s: UiState):
        idx = self.stack.currentIndex()
        if idx == HOME:
            self.home.set_state(s)
            self.live.update_state(s)
        else:
            (self.live, self.stats, self.settings_page)[idx].update_state(s)

    def _home_tick(self):
        if self.stack.currentIndex() != HOME or self._entering:
            return
        now = time.monotonic()
        if self.latest is not None and self._ready_t is None:
            self._ready_t = now
        waited = now - self._home_t0
        if self._ready_t is not None and waited >= HOME_MIN_S and now - self._ready_t >= HOME_READY_S:
            self._enter_live()
        elif waited >= HOME_MAX_S:
            self._enter_live()

    def _enter_live(self):
        if self._entering or self.stack.currentIndex() != HOME:
            return
        self._entering = True
        self._home_timer.stop()
        snapshot = self.home.snapshot_without_car()
        self._flight = FlightOverlay(self.stack, snapshot, self.home.car_image(), self.home.car_rect())
        self.live.left.car.set_car_visible(False)
        self.stack.setCurrentIndex(0)
        if self.latest is not None:
            self.live.update_state(self.latest)
        self._flight.raise_()
        QTimer.singleShot(60, self._launch_flight)

    def _launch_flight(self):
        car = self.live.left.car
        origin = car.mapTo(self.stack, QPoint(0, 0))
        dst = QRectF(car.image_rect()).translated(origin.x(), origin.y())
        self._flight.finished.connect(self._flight_done)
        self._flight.launch(dst)

    def _flight_done(self):
        self.live.left.car.set_car_visible(True)
        if self._flight is not None:
            self._flight.hide()
            self._flight.deleteLater()
            self._flight = None
        self._entering = False
        if self.latest is not None and self.latest.zone_missing and not self._zone_prompted:
            self._zone_prompted = True
            QTimer.singleShot(600, self.open_zone_dialog)

    def keyPressEvent(self, e):
        if self.stack.currentIndex() == HOME and e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self._enter_live()
            return
        super().keyPressEvent(e)

    def _save_session(self):
        if self.latest is not None:
            H.save_session(self.settings["driver_name"], self.latest.stats)

    def _on_settings_changed(self, values: dict):
        self.settings = values
        S.save(values)
        self._apply_settings()

    def _apply_settings(self):
        self.service.set_driver_name(self.settings["driver_name"])
        for page in (self.live, self.stats, self.settings_page):
            page.topbar.apply_settings(self.settings)
        self.home.apply_settings(self.settings)

    # ------------------------------------------------------------------ zone du volant
    def _on_zone_needed(self):
        pass                                              # l'état porte déjà zone_missing ; la fenêtre s'ouvre dans on_state

    def open_zone_dialog(self):
        frame = self.service.rear_snapshot()
        if frame is None:
            QMessageBox.information(self, "Wheel zone", "No rear camera image yet: the wheel zone cannot be drawn.")
            return
        dlg = WheelZoneDialog(frame, self)
        if dlg.exec():
            h, w = frame.shape[:2]
            self.service.apply_zone(dlg.polygon(), (w, h))

    # ------------------------------------------------------------------ divers
    def on_fatal(self, msg: str):
        QMessageBox.critical(self, "DMS", f"The detection service stopped:\n\n{msg}")

    def toggle_fullscreen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def exit_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()

    def closeEvent(self, e):
        self._save_session()
        self.service.stop()
        super().closeEvent(e)