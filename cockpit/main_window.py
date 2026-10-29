"""Fenêtre principale : un QStackedWidget (Live, Statistiques) lit le même état ; changer de page n'arrête rien."""
from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QMainWindow, QMessageBox, QStackedWidget

from .pages.live_page import LivePage
from .pages.stats_page import StatsPage
from .state import UiState
from .widgets.wheel_zone_dialog import WheelZoneDialog


class MainWindow(QMainWindow):
    def __init__(self, service, cfg: dict, fullscreen: bool = False):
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
        self.setCentralWidget(self.stack)

        # navigation
        self.live.stats_requested.connect(lambda: self.show_page(1))
        self.stats.live_requested.connect(lambda: self.show_page(0))
        # commandes -> service
        b = self.live.bottom
        b.sound_toggled.connect(service.set_sound)
        b.recalibrate.connect(service.recalibrate)
        b.rear_visibility.connect(service.set_rear_visible)
        b.name_changed.connect(service.set_driver_name)
        b.redraw_wheel.connect(self.open_zone_dialog)
        service.state_ready.connect(self.on_state)
        service.fatal.connect(self.on_fatal)
        service.zone_needed.connect(self._on_zone_needed)

        QShortcut(QKeySequence("F11"), self, self.toggle_fullscreen)
        QShortcut(QKeySequence("Esc"), self, self.exit_fullscreen)
        QShortcut(QKeySequence("Ctrl+Q"), self, self.close)
        if fullscreen:
            self.showFullScreen()

    # ------------------------------------------------------------------ pages
    def show_page(self, index: int):
        self.stack.setCurrentIndex(index)
        if self.latest is not None:                       # au retour, la page montre l'état le plus récent
            self._paint(self.latest)

    def on_state(self, s: UiState):
        self.latest = s
        self._paint(s)                                    # une page cachée ne se redessine pas
        if s.zone_missing and not self._zone_prompted:
            self._zone_prompted = True
            QTimer.singleShot(600, self.open_zone_dialog)

    def _paint(self, s: UiState):
        (self.live if self.stack.currentIndex() == 0 else self.stats).update_state(s)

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
        self.service.stop()
        super().closeEvent(e)
