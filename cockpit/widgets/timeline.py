"""Chronologie colorée de la session : une barre par seconde, bleu / cyan / blanc selon le niveau d'alerte."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter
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
