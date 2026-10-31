"""Barre du haut : (bouton ‹ LIVE) · marque · heure · nom du conducteur · Front / Rear · FPS (plan 7.3)."""
from __future__ import annotations

from PySide6.QtCore import QDateTime, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from .. import icons as I
from .. import settings as S
from .. import theme as T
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
        logo = QLabel()
        logo.setPixmap(I.pixmap("car", T.CYAN, 1.8, 44))
        logo.setFixedSize(26, 26)
        logo.setScaledContents(True)
        brand = QLabel("DRIVER MONITORING SYSTEM")
        brand.setObjectName("title")
        ll.addWidget(self.back)
        ll.addWidget(logo)
        ll.addWidget(brand)
        ll.addStretch(1)

        center = QWidget()
        cl = QHBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(10)
        self.clock = QLabel("--:--")
        self.clock.setStyleSheet("font-size:18px;font-weight:700;")
        self.driver_chip = QFrame()
        self.driver_chip.setObjectName("driverChip")
        self.driver_chip.setFixedHeight(28)
        self.driver_chip.setStyleSheet(
            "QFrame#driverChip{background:rgba(0,229,255,30);border:1px solid rgba(0,229,255,100);border-radius:6px;}"
            "QFrame#driverChip QLabel{background:transparent;border:none;font-size:11px;font-weight:600;letter-spacing:1px;}")
        dl = QHBoxLayout(self.driver_chip)
        dl.setContentsMargins(10, 0, 12, 0)
        dl.setSpacing(7)
        user = QLabel()
        user.setPixmap(I.pixmap("user", T.CYAN, 1.9, 36))
        user.setFixedSize(16, 16)
        user.setScaledContents(True)
        self.driver = QLabel("Guest")
        dl.addWidget(user)
        dl.addWidget(self.driver)
        cl.addWidget(self.clock)
        cl.addWidget(self.driver_chip)

        right = QWidget()
        rl = QHBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)
        rl.addStretch(1)
        self.front = QLabel("FRONT OK")
        self.rear = QLabel("REAR OK")
        self.fps = QLabel("FPS 0")
        self._chips = (self.front, self.rear, self.fps)
        for w in self._chips:
            w.setObjectName("chip")
            w.setFixedHeight(28)
            rl.addWidget(w)

        lay.addWidget(left, 1)
        lay.addWidget(center, 0)
        lay.addWidget(right, 1)

        self._tz = S.make_timezone("")
        self._clock_fmt = "HH:mm"
        self._tick()
        t = QTimer(self)
        t.timeout.connect(self._tick)
        t.start(1000)

    def _tick(self):
        self.clock.setText(QDateTime.currentDateTimeUtc().toTimeZone(self._tz).toString(self._clock_fmt))

    def apply_settings(self, settings: dict):
        self._tz = S.make_timezone(settings["timezone"])
        self._clock_fmt = "HH:mm" if settings["clock_24h"] else "hh:mm AP"
        for w in self._chips:
            w.setVisible(bool(settings["show_status_chips"]))
        self._tick()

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