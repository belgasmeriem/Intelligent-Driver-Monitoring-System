"""Barre du bas (page Live) : son · recalibrer · volant · cacher la caméra arrière · nom · [STATISTICS ›] (plan 7.3)."""
from __future__ import annotations

from PySide6.QtCore import QSize, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QPushButton

from .. import icons as I


class BottomBar(QFrame):
    sound_toggled = Signal(bool)
    recalibrate = Signal()
    redraw_wheel = Signal()
    rear_visibility = Signal(bool)
    settings_clicked = Signal()
    stats_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("bar")
        self.setFixedHeight(60)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 0, 14, 0)
        lay.setSpacing(10)

        self.sound = QPushButton("SOUND ON")
        self.sound.setCheckable(True)
        self.sound.setChecked(True)
        self.sound.setIcon(I.sound_icon())
        self.sound.setIconSize(QSize(18, 18))
        self.sound.toggled.connect(self._on_sound)
        self.recal = QPushButton("RECALIBRATE")
        self.recal.clicked.connect(self.recalibrate)
        self.wheel = QPushButton("REDRAW WHEEL")
        self.wheel.clicked.connect(self.redraw_wheel)
        self.rear = QPushButton("HIDE REAR CAM")
        self.rear.setCheckable(True)
        self.rear.toggled.connect(self._on_rear)
        self.settings = QPushButton("SETTINGS")
        self.settings.setIcon(I.icon("gear"))
        self.settings.setIconSize(QSize(18, 18))
        self.settings.clicked.connect(self.settings_clicked)
        self.stats = QPushButton("STATISTICS  ›")
        self.stats.setObjectName("primary")
        self.stats.clicked.connect(self.stats_clicked)

        for w in (self.sound, self.recal, self.wheel, self.rear, self.settings):
            lay.addWidget(w)
        lay.addStretch(1)
        lay.addWidget(self.stats)

    def _on_sound(self, on: bool):
        self.sound.setText("SOUND ON" if on else "SOUND OFF")
        self.sound_toggled.emit(on)

    def _on_rear(self, hidden: bool):
        self.rear.setText("SHOW REAR CAM" if hidden else "HIDE REAR CAM")
        self.rear_visibility.emit(not hidden)

    def sync_sound(self, enabled: bool):
        if self.sound.isChecked() != enabled:
            self.sound.blockSignals(True)
            self.sound.setChecked(enabled)
            self.sound.setText("SOUND ON" if enabled else "SOUND OFF")
            self.sound.blockSignals(False)