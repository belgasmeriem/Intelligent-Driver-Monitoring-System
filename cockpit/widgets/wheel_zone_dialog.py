"""Fenêtre Qt pour redessiner la zone du volant sur une image arrière figée (plan 7.9, D15).

Clique les points du contour DANS L'ORDRE. Le polygone se dessine en direct. Le résultat est renvoyé en pixels de
l'image d'origine (conversion entre la taille affichée et la taille réelle faite ici).
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .. import theme as T
from ..theme import font, qc
from .camera_view import bgr_to_qimage


def _crosses(points) -> bool:
    try:
        from dms.calibration.wheel_zone import is_self_intersecting
        return is_self_intersecting(points)
    except Exception:                                          # module absent (tests) : on ne bloque pas
        return False


class ZoneCanvas(QWidget):
    def __init__(self, frame: np.ndarray, parent=None):
        super().__init__(parent)
        self.frame = np.ascontiguousarray(frame)
        self.img: QImage = bgr_to_qimage(self.frame)
        self.points: list[QPointF] = []                       # en pixels de l'image d'origine
        self.setMinimumSize(520, 340)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._mouse: QPointF | None = None

    def _rect(self) -> QRectF:
        s = min(self.width() / self.img.width(), self.height() / self.img.height())
        w, h = self.img.width() * s, self.img.height() * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_image(self, pos: QPointF) -> QPointF | None:
        r = self._rect()
        if not r.contains(pos):
            return None
        return QPointF((pos.x() - r.x()) / r.width() * self.img.width(), (pos.y() - r.y()) / r.height() * self.img.height())

    def _to_widget(self, pt: QPointF) -> QPointF:
        r = self._rect()
        return QPointF(r.x() + pt.x() / self.img.width() * r.width(), r.y() + pt.y() / self.img.height() * r.height())

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            pt = self._to_image(e.position())
            if pt is not None:
                self.points.append(pt)
                self.update()
        elif e.button() == Qt.RightButton:
            self.undo()

    def mouseMoveEvent(self, e):
        self._mouse = e.position()
        self.update()

    def undo(self):
        if self.points:
            self.points.pop()
            self.update()

    def clear(self):
        self.points.clear()
        self.update()

    def polygon_px(self) -> list[tuple[float, float]]:
        return [(p.x(), p.y()) for p in self.points]

    def crossing(self) -> bool:
        return len(self.points) >= 4 and _crosses(self.polygon_px())

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), qc("#030813"))
        r = self._rect()
        p.drawImage(r, self.img)
        pts = [self._to_widget(q) for q in self.points]
        bad = self.crossing()
        col = T.WHITE if bad else T.CYAN
        if len(pts) >= 3:
            p.setPen(Qt.NoPen)
            p.setBrush(qc(col, 0.18))
            p.drawPolygon(QPolygonF(pts))
        p.setPen(QPen(qc(col), 2))
        for a, b in zip(pts, pts[1:]):
            p.drawLine(a, b)
        if len(pts) >= 3:
            pen = QPen(qc(col, 0.8), 1.5, Qt.DashLine)
            p.setPen(pen)
            p.drawLine(pts[-1], pts[0])
        if pts and self._mouse is not None and r.contains(self._mouse):
            p.setPen(QPen(qc(T.ICE, 0.6), 1, Qt.DotLine))
            p.drawLine(pts[-1], self._mouse)
        for i, q in enumerate(pts, 1):
            p.setPen(QPen(qc(T.WHITE), 1.5))
            p.setBrush(qc(T.BLUE_DEEP))
            p.drawEllipse(q, 6, 6)
            p.setPen(qc(T.WHITE))
            p.setFont(font(12, True))
            p.drawText(QRectF(q.x() + 9, q.y() - 20, 30, 18), Qt.AlignLeft | Qt.AlignVCenter, str(i))


class WheelZoneDialog(QDialog):
    def __init__(self, frame: np.ndarray, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Wheel zone")
        self.setModal(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        title = QLabel("DRAW THE WHEEL ZONE")
        title.setObjectName("title")
        self.hint = QLabel("Left click: add a point, in order around the wheel.  Right click: undo.  Need at least 3 points.")
        self.hint.setObjectName("dim")
        self.hint.setWordWrap(True)
        self.canvas = ZoneCanvas(frame)
        lay.addWidget(title)
        lay.addWidget(self.hint)
        lay.addWidget(self.canvas, 1)
        row = QHBoxLayout()
        self.b_undo, self.b_clear = QPushButton("UNDO LAST POINT"), QPushButton("CLEAR")
        self.b_cancel, self.b_ok = QPushButton("CANCEL"), QPushButton("VALIDATE")
        self.b_undo.clicked.connect(self.canvas.undo)
        self.b_clear.clicked.connect(self.canvas.clear)
        self.b_cancel.clicked.connect(self.reject)
        self.b_ok.clicked.connect(self._validate)
        row.addWidget(self.b_undo)
        row.addWidget(self.b_clear)
        row.addStretch(1)
        row.addWidget(self.b_cancel)
        row.addWidget(self.b_ok)
        lay.addLayout(row)
        self.resize(900, 620)

    def _validate(self):
        n = len(self.canvas.points)
        if n < 3:
            self.hint.setText("At least 3 points are needed.")
        elif self.canvas.crossing():
            self.hint.setText("The outline crosses itself: undo the last points and click them in order around the wheel.")
        else:
            self.accept()

    def polygon(self) -> list[tuple[float, float]]:
        return self.canvas.polygon_px()
