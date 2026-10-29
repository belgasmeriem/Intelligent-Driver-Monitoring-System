"""Courbe de fatigue (0 à 100) : polyligne QPainter avec remplissage en dégradé bleu -> transparent."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme as T
from ..theme import font, qc


class FatigueChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.values: list[float] = []
        self.setMinimumHeight(60)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_values(self, values: list[float]):
        self.values = values
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        left, right, top, bottom = 34.0, 6.0, 4.0, 4.0
        area = QRectF(left, top, self.width() - left - right, self.height() - top - bottom)
        p.setFont(font(12))
        for v in (0, 50, 100):                                   # grille
            y = area.bottom() - area.height() * v / 100.0
            p.setPen(QPen(qc(T.CYAN, 0.18), 1))
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            p.setPen(qc(T.TEXT_DIM))
            p.drawText(QRectF(0, y - 9, left - 6, 18), Qt.AlignVCenter | Qt.AlignRight, str(v))
        vals = self.values
        if len(vals) < 2:
            p.setPen(qc(T.TEXT_DIM))
            p.drawText(area, Qt.AlignCenter, "collecting data...")
            return
        n = len(vals)
        step = area.width() / (n - 1)
        pts = [QPointF(area.left() + i * step, area.bottom() - area.height() * max(0.0, min(100.0, v)) / 100.0)
               for i, v in enumerate(vals)]
        if n > area.width() * 2:                                 # trop de points : on en garde environ deux par pixel
            k = int(n / (area.width() * 2)) + 1
            pts = pts[::k] + [pts[-1]]
        line = QPainterPath(pts[0])
        for pt in pts[1:]:
            line.lineTo(pt)
        fill = QPainterPath(line)
        fill.lineTo(QPointF(pts[-1].x(), area.bottom()))
        fill.lineTo(QPointF(pts[0].x(), area.bottom()))
        fill.closeSubpath()
        g = QLinearGradient(0, area.top(), 0, area.bottom())
        g.setColorAt(0.0, qc(T.ICE, 0.45))
        g.setColorAt(1.0, qc(T.BLUE_DEEP, 0.05))
        p.fillPath(fill, g)
        p.setPen(QPen(qc(T.CYAN), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(line)
        p.setPen(Qt.NoPen)
        p.setBrush(qc(T.WHITE))
        p.drawEllipse(pts[-1], 4, 4)
