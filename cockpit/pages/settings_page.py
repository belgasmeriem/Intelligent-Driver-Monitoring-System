from __future__ import annotations

from PySide6.QtCore import QDateTime, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)

from .. import icons as I
from .. import settings as S
from .. import theme as T
from ..state import UiState
from ..widgets.car_showcase import CarShowcase
from ..widgets.gauges import Card
from ..widgets.topbar import TopBar

CONTENT_WIDTH = 760
SHOWCASE_WIDTH = 300
SHOWCASE_HEIGHT = 470


class SettingRow(QWidget):
    def __init__(self, title: str, hint: str, control: QWidget, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.setSpacing(16)
        text = QVBoxLayout()
        text.setSpacing(2)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-size:13px;font-weight:600;")
        self.hint = QLabel(hint)
        self.hint.setObjectName("dim")
        self.hint.setStyleSheet("font-size:11px;")
        self.hint.setWordWrap(True)
        text.addWidget(self.title)
        text.addWidget(self.hint)
        lay.addLayout(text, 1)
        lay.addWidget(control, 0, Qt.AlignVCenter)


def toggle_button(on: bool) -> QPushButton:
    b = QPushButton("ON" if on else "OFF")
    b.setCheckable(True)
    b.setChecked(on)
    b.setFixedWidth(90)
    b.toggled.connect(lambda v, btn=b: btn.setText("ON" if v else "OFF"))
    return b


class SettingsPage(T.CockpitBackground):
    live_requested = Signal()
    changed = Signal(dict)
    sound_changed = Signal(bool)

    def __init__(self, settings: dict, parent=None):
        super().__init__(parent)
        self._values = dict(settings)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)
        self.topbar = TopBar(with_back=True)
        self.topbar.back_clicked.connect(self.live_requested)
        outer.addWidget(self.topbar)

        holder = QHBoxLayout()
        holder.addStretch(1)
        self.showcase = CarShowcase(self._values["driver_name"])
        self.showcase.setFixedWidth(SHOWCASE_WIDTH)
        self.showcase.setFixedHeight(SHOWCASE_HEIGHT)
        holder.addWidget(self.showcase, 0, Qt.AlignTop)
        column = QVBoxLayout()
        column.setSpacing(12)
        content = QWidget()
        content.setFixedWidth(CONTENT_WIDTH)
        content.setLayout(column)
        holder.addWidget(content)
        holder.addStretch(1)
        outer.addLayout(holder, 1)

        self.name = QLineEdit(self._values["driver_name"])
        self.name.setMaxLength(24)
        self.name.setFixedWidth(220)
        self.name.setPlaceholderText("Driver name")
        self.name.editingFinished.connect(self._on_name)

        self.country = QComboBox()
        self.country.setFixedWidth(220)
        for label, tz_id in S.COUNTRIES:
            self.country.addItem(label, tz_id)
        self.country.setCurrentIndex(max(0, self.country.findData(self._values["timezone"])))
        self.country.currentIndexChanged.connect(self._on_country)

        self.clock = QComboBox()
        self.clock.setFixedWidth(220)
        self.clock.addItem("24 hours", True)
        self.clock.addItem("12 hours (AM/PM)", False)
        self.clock.setCurrentIndex(0 if self._values["clock_24h"] else 1)
        self.clock.currentIndexChanged.connect(self._on_clock)

        self.sound = toggle_button(True)
        self.sound.toggled.connect(self.sound_changed)

        self.chips = toggle_button(bool(self._values["show_status_chips"]))
        self.chips.toggled.connect(self._on_chips)

        self.reset = QPushButton("RESET TO DEFAULTS")
        self.reset.clicked.connect(self._on_reset)

        driver = Card("DRIVER")
        self.name_row = SettingRow("Driver name", "Shown in the top bar and linked to the session statistics.", self.name)
        driver.body.addWidget(self.name_row)

        region = Card("REGION AND TIME")
        self.country_row = SettingRow("Country", "", self.country)
        region.body.addWidget(self.country_row)
        region.body.addWidget(SettingRow("Clock format", "Format of the clock in the top bar.", self.clock))

        alerts = Card("ALERTS")
        alerts.body.addWidget(SettingRow("Alert sounds", "Voice and beep alerts. Same switch as the sound button on the Live page.",
                                         self.sound))

        display = Card("DISPLAY")
        display.body.addWidget(SettingRow("Camera status", "Show the FRONT, REAR and FPS indicators in the top bar.", self.chips))

        for card in (driver, region, alerts, display):
            card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
            column.addWidget(card)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.reset)
        column.addLayout(row)
        column.addStretch(1)

        self._refresh_local_time()
        t = QTimer(self)
        t.timeout.connect(self._refresh_local_time)
        t.start(1000)

    def _emit(self):
        self.changed.emit(dict(self._values))

    def _on_name(self):
        name = self.name.text().strip() or "Guest"
        if self.name.text() != name:
            self.name.setText(name)
        self.showcase.set_caption(name)
        if name != self._values["driver_name"]:
            self._values["driver_name"] = name
            self._emit()

    def _on_country(self):
        self._values["timezone"] = self.country.currentData()
        self._refresh_local_time()
        self._emit()

    def _on_clock(self):
        self._values["clock_24h"] = bool(self.clock.currentData())
        self._refresh_local_time()
        self._emit()

    def _on_chips(self, on: bool):
        self._values["show_status_chips"] = bool(on)
        self._emit()

    def _on_reset(self):
        self.name.setText(S.DEFAULTS["driver_name"])
        self.country.setCurrentIndex(0)
        self.clock.setCurrentIndex(0)
        self.chips.setChecked(bool(S.DEFAULTS["show_status_chips"]))
        self._on_name()

    def _refresh_local_time(self):
        tz = S.make_timezone(self._values["timezone"])
        fmt = "HH:mm:ss" if self._values["clock_24h"] else "hh:mm:ss AP"
        now = QDateTime.currentDateTimeUtc().toTimeZone(tz)
        self.country_row.hint.setText(f"Time zone of the clock in the top bar. Current time there: {now.toString(fmt)}")

    def set_sound(self, on: bool):
        if self.sound.isChecked() != on:
            self.sound.blockSignals(True)
            self.sound.setChecked(on)
            self.sound.setText("ON" if on else "OFF")
            self.sound.blockSignals(False)

    def update_state(self, s: UiState):
        self.topbar.update_state(s)