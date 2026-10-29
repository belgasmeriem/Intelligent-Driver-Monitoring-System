"""Barre du haut : (bouton ‹ LIVE) · marque · heure · nom du conducteur · Front / Rear · FPS (plan 7.3)."""
from __future__ import annotations

from PySide6.QtCore import QDateTime, Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from ..state import UiState


def set_chip(label: QLabel, text: str, ok: bool):
    """Pastille d'état : normale (cyan) ou inversée (blanc glacé) quand ça ne va pas, texte différent dans les deux cas."""
    label.setText(text)
    name = "chip" if ok else "chipLost"
    if label.objectName() != name:
        label.setObjectName(name)
        label.style().unpolish(label)
        label.style().polish(label)


class TopBar(QFrame):
    back_clicked = Signal()

    def __init__(self, with_back: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("bar")
        self.setFixedHeight(54)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 0, 14, 0)
        lay.setSpacing(12)

        left = QWidget()
        ll = QHBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(12)
        self.back = QPushButton("‹  LIVE")
        self.back.setVisible(with_back)
        self.back.setFixedWidth(110)
        self.back.clicked.connect(self.back_clicked)
        brand = QLabel("DMS  ·  DRIVER MONITOR")
        brand.setObjectName("title")
        ll.addWidget(self.back)
        ll.addWidget(brand)
        ll.addStretch(1)

        center = QWidget()
        cl = QHBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(10)
        self.clock = QLabel("--:--")
        self.clock.setStyleSheet("font-size:18px;font-weight:700;")
        self.driver = QLabel("Guest")
        self.driver.setObjectName("chip")
        self.driver.setFixedHeight(28)
        cl.addWidget(self.clock)
        cl.addWidget(self.driver)

        right = QWidget()
        rl = QHBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)
        rl.addStretch(1)
        self.front = QLabel("FRONT OK")
        self.rear = QLabel("REAR OK")
        self.fps = QLabel("FPS 0")
        for w in (self.front, self.rear, self.fps):
            w.setObjectName("chip")
            w.setFixedHeight(28)
            rl.addWidget(w)

        lay.addWidget(left, 1)
        lay.addWidget(center, 0)
        lay.addWidget(right, 1)

        self._tick()
        t = QTimer(self)
        t.timeout.connect(self._tick)
        t.start(1000)

    def _tick(self):
        self.clock.setText(QDateTime.currentDateTime().toString("HH:mm"))

    def update_state(self, s: UiState):
        set_chip(self.front, "FRONT OK" if s.front_ok else "FRONT LOST", s.front_ok)
        if not s.rear_requested:
            set_chip(self.rear, "REAR OFF", True)
        else:
            set_chip(self.rear, "REAR OK" if (s.rear_ok and not s.rear_lost) else "REAR LOST", s.rear_ok and not s.rear_lost)
        self.fps.setText(f"FPS {int(s.fps)}")
        name = s.driver_name or "Guest"
        if self.driver.text() != name:
            self.driver.setText(name)
