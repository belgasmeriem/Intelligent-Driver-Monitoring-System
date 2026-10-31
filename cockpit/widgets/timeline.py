"""Chronologie colorée de la session : une barre par seconde, bleu / cyan / blanc selon le niveau d'alerte."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme as T
from ..stats import fmt_mmss
from ..theme import font, qc

LEVEL_COLORS = {0: T.BLUE_DEEP, 1: T.BLUE_BRIGHT, 2: T.CYAN, 3: T.WHITE}
LEGEND = [(0, "NORMAL"), (1, "LEVEL 1"), (2, "LEVEL 2"), (3, "LEVEL 3")]


class Timeline(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.levels: list[int] = []
        self.setMinimumHeight(60)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_levels(self, levels: list[int]):
        self.levels = levels
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        legend_h, axis_h = 20, 18
        area = QRectF(0, 0, w, h - legend_h - axis_h - 4)
        p.setPen(Qt.NoPen)
        p.setBrush(qc(T.BLUE_DEEP, 0.12))
        p.drawRoundedRect(area, 6, 6)
        n = len(self.levels)
        if n:
            cols = max(1, int(area.width()))                     # une colonne par pixel au plus : on regroupe au besoin
            per = max(1.0, n / cols)
            ncols = int(min(cols, n))
            bw = area.width() / ncols
            for c in range(ncols):
                a, b = int(c * per), max(int(c * per) + 1, int((c + 1) * per))
                lv = max(self.levels[a:b])
                p.setBrush(qc(LEVEL_COLORS[lv], 0.55 if lv == 0 else 1.0))
                p.drawRect(QRectF(area.x() + c * bw, area.y() + 2, max(1.0, bw), area.height() - 4))
        p.setFont(font(12))
        p.setPen(qc(T.TEXT_DIM))
        y = area.bottom() + 2
        p.drawText(QRectF(0, y, 80, axis_h), Qt.AlignVCenter | Qt.AlignLeft, "00:00")
        p.drawText(QRectF(w - 80, y, 80, axis_h), Qt.AlignVCenter | Qt.AlignRight, fmt_mmss(n))
        x = 0.0
        ly = h - legend_h
        for lv, name in LEGEND:                                  # petite légende : le sens ne repose pas sur la teinte seule
            p.setPen(Qt.NoPen)
            p.setBrush(qc(LEVEL_COLORS[lv]))
            p.drawRoundedRect(QRectF(x, ly + 5, 12, 10), 3, 3)
            p.setPen(qc(T.TEXT_DIM))
            tw = p.fontMetrics().horizontalAdvance(name)
            p.drawText(QRectF(x + 18, ly, tw + 4, legend_h), Qt.AlignVCenter | Qt.AlignLeft, name)
            x += 18 + tw + 20


LANE_COLORS = {1: T.BLUE_BRIGHT, 2: T.CYAN, 3: T.WHITE}
LANE_LABELS = {"CRITICAL": "CRITICAL", "DROWSY": "DROWSY", "HEAD": "HEAD", "HANDS": "HANDS", "PHONE": "PHONE",
               "DRINK": "DRINK", "SMOKE": "CIGARETTE", "GAZE": "GAZE"}


class LaneTimeline(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.lanes: dict[str, list[int]] = {}
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_lanes(self, lanes: dict):
        self.lanes = lanes
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        label_w, axis_h, legend_h = 76, 16, 16
        names = list(LANE_LABELS)
        area = QRectF(label_w, 0, max(10, w - label_w), h - axis_h - legend_h - 2)
        lane_h = area.height() / len(names)
        n = max((len(v) for v in self.lanes.values()), default=0)
        cols = max(1, int(area.width()))
        per = max(1.0, n / cols) if n else 1.0
        ncols = int(min(cols, n)) if n else 0
        bw = area.width() / ncols if ncols else 0
        p.setFont(font(10, True, 0.8))
        for i, name in enumerate(names):
            y = area.y() + i * lane_h
            p.setPen(qc(T.TEXT_DIM))
            p.drawText(QRectF(0, y, label_w - 6, lane_h), Qt.AlignVCenter | Qt.AlignLeft, LANE_LABELS[name])
            p.setPen(Qt.NoPen)
            p.setBrush(qc(T.BLUE_DEEP, 0.14))
            p.drawRoundedRect(QRectF(area.x(), y + 1.5, area.width(), lane_h - 3), 3, 3)
            data = self.lanes.get(name, [])
            for c in range(ncols):
                a, b = int(c * per), max(int(c * per) + 1, int((c + 1) * per))
                lv = max(data[a:b], default=0)
                if lv:
                    p.setBrush(qc(LANE_COLORS[min(3, lv)]))
                    p.drawRect(QRectF(area.x() + c * bw, y + 1.5, max(1.5, bw), lane_h - 3))
        p.setFont(font(11))
        p.setPen(qc(T.TEXT_DIM))
        ay = area.bottom() + 2
        for k in range(5):
            frac = k / 4
            tx = area.x() + frac * area.width()
            p.setPen(QPen(qc(T.CYAN, 0.25), 1))
            p.drawLine(QPointF(tx, area.top()), QPointF(tx, area.bottom() + 2))
            p.setPen(qc(T.TEXT_DIM))
            text = fmt_mmss(n * frac)
            rect = QRectF(tx - 30, ay, 60, axis_h)
            align = Qt.AlignVCenter | (Qt.AlignLeft if k == 0 else Qt.AlignRight if k == 4 else Qt.AlignHCenter)
            if k == 0:
                rect = QRectF(tx, ay, 60, axis_h)
            elif k == 4:
                rect = QRectF(tx - 60, ay, 60, axis_h)
            p.drawText(rect, align, text)
        x = label_w
        ly = h - legend_h
        for lv, name in ((1, "LEVEL 1"), (2, "LEVEL 2"), (3, "LEVEL 3")):
            p.setPen(Qt.NoPen)
            p.setBrush(qc(LANE_COLORS[lv]))
            p.drawRoundedRect(QRectF(x, ly + 4, 11, 9), 2, 2)
            p.setPen(qc(T.TEXT_DIM))
            tw = p.fontMetrics().horizontalAdvance(name)
            p.drawText(QRectF(x + 16, ly, tw + 4, legend_h), Qt.AlignVCenter | Qt.AlignLeft, name)
            x += 16 + tw + 18