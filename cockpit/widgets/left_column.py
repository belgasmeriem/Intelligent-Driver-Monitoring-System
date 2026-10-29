"""Colonne de gauche de la page Live en style HUD : voiture + liste de métriques SANS cartes. Valeurs absentes : « -- »."""
from __future__ import annotations

from PySide6.QtCore import QLineF, Qt
from PySide6.QtGui import QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from .. import theme as T
from ..state import UiState
from ..theme import qc
from .car_view import CarView
from .gauges import AngleGauge, GradientBar


class MetricRow(QWidget):
    """Une ligne : nom à gauche (gris bleuté), valeur à droite (blanc). Aucun fond."""

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.name = QLabel(name)
        self.name.setObjectName("metricName")
        self.value = QLabel("--")
        self.value.setObjectName("metricValue")
        self.value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay.addWidget(self.name)
        lay.addWidget(self.value, 1)
        self.setFixedHeight(22)

    def set(self, text: str):
        if self.value.text() != text:
            self.value.setText(text)


class HUDDivider(QWidget):
    """Séparateur lumineux, PEINT (un QWidget nu ignore `background` et `opacity` en QSS) : dégradé qui s'efface aux bords."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(9)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def paintEvent(self, _e):
        p = QPainter(self)
        g = QLinearGradient(0, 0, self.width(), 0)
        g.setColorAt(0.0, qc(T.CYAN, 0.0))
        g.setColorAt(0.2, qc(T.CYAN, 0.55))
        g.setColorAt(0.8, qc(T.CYAN, 0.55))
        g.setColorAt(1.0, qc(T.CYAN, 0.0))
        p.setPen(QPen(g, 1))
        p.drawLine(QLineF(0, 4, self.width(), 4))


class LeftColumn(QWidget):
    def __init__(self, car_cfg: dict, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        # 1. la voiture (pas de cadre)
        self.car = CarView(car_cfg)
        lay.addWidget(self.car, 4)

        # 2. titre de section + séparateur : DANS le layout, donc jamais par-dessus la liste
        title = QLabel("LIVE TELEMETRY")
        title.setObjectName("title")
        title.setAlignment(Qt.AlignCenter)
        title.setFixedHeight(20)
        lay.addWidget(title)
        lay.addWidget(HUDDivider())

        # 3. liste de métriques
        self.metrics = QWidget()
        b = QVBoxLayout(self.metrics)
        b.setContentsMargins(6, 4, 6, 4)
        b.setSpacing(2)
        self.r_state, self.r_head, self.r_ear = MetricRow("STATE"), MetricRow("HEAD"), MetricRow("EAR / MAR")
        self.angles = AngleGauge()
        self.r_gaze, self.r_cause, self.r_hands = MetricRow("GAZE"), MetricRow("CAUSE"), MetricRow("HANDS")
        self.r_counts = MetricRow("NODS 60s / YAWNS")
        self.b_fatigue, self.b_attention, self.b_sleep = GradientBar("Fatigue"), GradientBar("Attention"), GradientBar("Sleep risk")
        for w in (self.r_state, self.r_head, self.r_ear, self.angles, self.r_gaze, self.r_cause, self.r_hands,
                  self.r_counts):
            b.addWidget(w)
        b.addWidget(HUDDivider())
        for w in (self.b_fatigue, self.b_attention, self.b_sleep):
            b.addWidget(w)
        b.addStretch(1)

        self.scroll = QScrollArea()                   # sur un petit écran la liste défile au lieu de déborder
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.viewport().setAutoFillBackground(False)
        self.scroll.setStyleSheet("QScrollArea{background:transparent;border:none;}"
                                  "QScrollArea>QWidget>QWidget{background:transparent;}"
                                  "QScrollBar:vertical{width:4px;background:transparent;}"
                                  "QScrollBar::handle:vertical{background:#38D5FF;border-radius:2px;}"
                                  "QScrollBar::add-line,QScrollBar::sub-line{height:0;}")
        self.scroll.setWidget(self.metrics)
        lay.addWidget(self.scroll, 7)

    def update_state(self, s: UiState):
        ds = s.driver_state
        self.r_state.set(ds)
        special = s.head_text if s.head_status in ("HEAD_DROP", "HEAD_NODDING") or "PHONE" in s.head_text else ""
        self.r_head.set(special or (s.head_dir if s.head_live else f"{s.head_dir} (LAST SEEN)" if s.head_dir != "NO FACE" else "NO FACE"))
        self.r_ear.set(f"{s.ear:.2f} / {s.mar:.2f}")
        self.angles.set_angles(s.yaw, s.pitch)
        self.r_gaze.set(s.gaze)
        self.r_cause.set({"NONE": "-", "ANALYSING": "ANALYSING...", "PHONE": "PHONE", "ASLEEP": "ASLEEP"}.get(s.cause, "-"))
        if s.hands_on is None:
            self.r_hands.set("REAR CAM LOST" if s.rear_lost else "NO REAR CAM")
        elif s.hands_on:
            self.r_hands.set("ON WHEEL")
        else:
            self.r_hands.set(f"OFF {s.hands_off_s:.1f}s" + (f"  L{s.hands_level}" if s.hands_level else ""))
        self.b_fatigue.set_value(s.fatigue / 100.0, f"{s.fatigue:.0f}")
        self.b_attention.set_value(s.attention / 100.0, f"{s.attention:.0f}")
        self.b_sleep.set_value(s.sleep_risk / 100.0, f"{s.sleep_risk:.0f}")
        self.r_counts.set(f"{s.nods_60s} / {s.yawn_count}")

        # voyants sur la voiture : plus c'est lumineux, plus c'est préoccupant ; le texte dit la même chose
        face_known = s.face or s.demo
        head_lv = {"HEAD_NODDING": 0.7, "HEAD_DROP": 1.0, "HEAD_DOWN": 0.5}.get(s.head_status, 0.0)
        head_txt = {"HEAD_NODDING": "NODDING", "HEAD_DROP": "DROP"}.get(s.head_status, s.head_dir)
        if head_txt in ("LEFT", "RIGHT", "UP", "DOWN", "TILTED"):
            head_lv = max(head_lv, 0.5)                    # une tête qui ne regarde pas devant s'allume
        elif head_txt == "NO FACE":
            head_lv = max(head_lv, 0.4)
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
            self.car.set_item("hands", f"OFF {s.hands_off_s:.0f}s", min(1.0, 0.35 + 0.22 * s.hands_level), True)