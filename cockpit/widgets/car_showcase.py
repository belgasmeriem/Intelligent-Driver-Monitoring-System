from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

from .. import theme as T
from ..theme import font, qc
from .car_view import CAR_IMAGE, scaled_car


class CarShowcase(QWidget):
    def __init__(self, caption: str = "", parent=None):
        super().__init__(parent)
        self.img = QImage(str(CAR_IMAGE)) if Path(CAR_IMAGE).is_file() else QImage()
        self.caption = caption
        self.car_visible = True
        self._cache_key = None
        self._cache_img = QImage()
        self.setMinimumSize(200, 260)

    def set_caption(self, text: str):
        if text != self.caption:
            self.caption = text
            self.update()

    def set_car_visible(self, on: bool):
        if on != self.car_visible:
            self.car_visible = on
            self.update()

    def image_rect(self) -> QRectF:
        ar = self.img.width() / self.img.height() if not self.img.isNull() else 0.58
        ch = max(120.0, min(self.height() * 0.58, 300.0))
        cw = ch * ar
        cx = self.width() / 2
        cy = self.height() * 0.44
        return QRectF(cx - cw / 2, cy - ch / 2, cw, ch)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform, True)
        r = self.image_rect()
        c = r.center()
        radius = min(self.width() * 0.5 - 6, r.height() * 0.75)
        g = QRadialGradient(c, radius * 1.1)
        g.setColorAt(0.0, qc(T.CYAN, 0.16))
        g.setColorAt(1.0, qc(T.CYAN, 0.0))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawEllipse(c, radius * 1.1, radius * 1.1)
        p.setBrush(Qt.NoBrush)
        for k, f in enumerate((0.55, 0.78, 1.0)):
            p.setPen(QPen(qc(T.CYAN, 0.22 - 0.06 * k), 1))
            p.drawEllipse(c, radius * f, radius * f)
        if self.car_visible and not self.img.isNull():
            key = (round(r.width()), round(r.height()), self.devicePixelRatioF())
            if key != self._cache_key:
                self._cache_key = key
                self._cache_img = scaled_car(self.img, r.width(), r.height(), self.devicePixelRatioF())
            p.drawImage(r, self._cache_img)
        if self.caption:
            p.setFont(font(10, True, 2.6))
            p.setPen(qc(T.CYAN))
            p.drawText(QRectF(0, r.bottom() + 22, self.width(), 16), Qt.AlignCenter, "DRIVER")
            p.setFont(font(18, True))
            p.setPen(qc(T.WHITE))
            name = p.fontMetrics().elidedText(self.caption, Qt.ElideRight, int(self.width() - 20))
            p.drawText(QRectF(0, r.bottom() + 40, self.width(), 28), Qt.AlignCenter, name)