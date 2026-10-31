"""Colonne de gauche de la page Live : voiture, modules, alertes critiques, télémétrie, barres. Aucun défilement."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ..state import UiState
from .car_view import CarView
from .gauges import GradientBar
from .modules import CriticalLamps, ModuleStrip, SectionHeader


class MetricCell(QWidget):
    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.name = QLabel(name)
        self.name.setObjectName("metricName")
        self.value = QLabel("--")
        self.value.setObjectName("metricValue")
        self.value.setMinimumWidth(10)
        self.value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.name)
        lay.addWidget(self.value)
        self.setFixedHeight(34)

    def set(self, text: str):
        if self.value.text() != text:
            self.value.setText(text)


class LeftColumn(QWidget):
    def __init__(self, car_cfg: dict, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self.car = CarView(car_cfg)
        lay.addWidget(self.car, 1)

        self.modules_header = SectionHeader("MODULES")
        self.modules = ModuleStrip()
        lay.addWidget(self.modules_header)
        lay.addWidget(self.modules)

        lay.addWidget(SectionHeader("CRITICAL"))
        self.lamps = CriticalLamps()
        lay.addWidget(self.lamps)

        lay.addWidget(SectionHeader("TELEMETRY"))
        grid = QGridLayout()
        grid.setContentsMargins(2, 0, 2, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        self.c_state, self.c_cause, self.c_gaze = MetricCell("STATE"), MetricCell("CAUSE"), MetricCell("GAZE")
        self.c_ear, self.c_perclos, self.c_closed = MetricCell("EAR / MAR"), MetricCell("PERCLOS"), MetricCell("EYES CLOSED")
        self.c_angles, self.c_down, self.c_counts = MetricCell("YAW / PITCH"), MetricCell("HEAD DOWN"), MetricCell("NODS / YAWNS")
        cells = [(self.c_state, self.c_cause, self.c_gaze), (self.c_ear, self.c_perclos, self.c_closed),
                 (self.c_angles, self.c_down, self.c_counts)]
        for r, row in enumerate(cells):
            for c, w in enumerate(row):
                grid.addWidget(w, r, c)
                grid.setColumnStretch(c, 1)
        lay.addLayout(grid)

        bars = QVBoxLayout()
        bars.setContentsMargins(2, 2, 2, 0)
        bars.setSpacing(0)
        self.b_fatigue = GradientBar("Fatigue", label_w=74, bar_h=8)
        self.b_attention = GradientBar("Attention", label_w=74, bar_h=8)
        self.b_sleep = GradientBar("Sleep risk", label_w=74, bar_h=8)
        for b in (self.b_fatigue, self.b_attention, self.b_sleep):
            bars.addWidget(b)
        lay.addLayout(bars)

    def update_state(self, s: UiState):
        ds = s.driver_state
        self.c_state.set(ds)
        self.c_cause.set({"NONE": "-", "ANALYSING": "ANALYSING...", "PHONE": "PHONE", "ASLEEP": "ASLEEP"}.get(s.cause, "-"))
        self.c_gaze.set(s.gaze)
        self.c_ear.set(f"{s.ear:.2f} / {s.mar:.2f}")
        self.c_perclos.set(f"{s.perclos:.0f}%")
        self.c_closed.set(f"{s.eyes_closed_s:.1f}s")
        yaw = "--" if s.yaw is None else f"{s.yaw:+.0f}°"
        pitch = "--" if s.pitch is None else f"{s.pitch:+.0f}°"
        self.c_angles.set(f"{yaw} / {pitch}")
        self.c_down.set(f"{s.head_down_s:.1f}s")
        self.c_counts.set(f"{s.nods_60s} / {s.yawn_count}")
        self.b_fatigue.set_value(s.fatigue / 100.0, f"{s.fatigue:.0f}")
        self.b_attention.set_value(s.attention / 100.0, f"{s.attention:.0f}")
        self.b_sleep.set_value(s.sleep_risk / 100.0, f"{s.sleep_risk:.0f}")

        self.modules.update_state(s)
        self.modules_header.set_right("CALIBRATING" if s.calibrating else "CALIBRATED")
        self.lamps.update_state(s)

        face_known = s.face or s.demo
        head_lv = {"HEAD_NODDING": 0.7, "HEAD_DROP": 1.0, "HEAD_DOWN": 0.5}.get(s.head_status, 0.0)
        head_txt = {"HEAD_NODDING": "NODDING", "HEAD_DROP": "DROP"}.get(s.head_status, s.head_dir)
        if head_txt in ("LEFT", "RIGHT", "UP", "DOWN", "TILTED"):
            head_lv = max(head_lv, 0.5)
        elif head_txt == "NO FACE":
            head_lv = max(head_lv, 0.4)
        if not s.head_live and head_txt != "NO FACE":
            head_txt = f"{head_txt} (LAST SEEN)"
        self.car.set_item("head", head_txt, head_lv, True)
        if ds == "MICROSLEEP":
            eyes_txt, eyes_lv = "MICRO-SLEEP", 1.0
        elif ds == "DROWSY":
            eyes_txt, eyes_lv = "DROWSY", 0.7
        elif s.eyes_closed:
            eyes_txt, eyes_lv = "CLOSED", 0.5
        else:
            eyes_txt, eyes_lv = "OPEN", 0.0
        if not face_known:
            eyes_txt, eyes_lv = "NO FACE", 0.4
        self.car.set_item("eyes", eyes_txt, eyes_lv, True)
        if s.hands_on is None:
            self.car.set_item("hands", "REAR LOST" if s.rear_lost else "NO REAR CAM", 0.3 if s.rear_lost else 0.0, True)
        elif s.hands_on:
            self.car.set_item("hands", "ON WHEEL", 0.0, True)
        else:
            lvl = f"  L{s.hands_level}" if s.hands_level else ""
            self.car.set_item("hands", f"OFF {s.hands_off_s:.0f}s{lvl}", min(1.0, 0.35 + 0.22 * s.hands_level), True)