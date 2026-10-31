from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from .car_view import scaled_car

FLIGHT_MS = 1600


def smooth(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


class FlightOverlay(QWidget):
    finished = Signal()

    def __init__(self, parent: QWidget, snapshot: QPixmap, car: QImage, src: QRectF, duration_ms: int = FLIGHT_MS):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setGeometry(parent.rect())
        self.snapshot, self.car = snapshot, car
        self.src, self.dst = QRectF(src), QRectF(src)
        self.t = 0.0
        self._scaled = car
        self.anim = QVariantAnimation(self)
        self.anim.setDuration(duration_ms)
        self.anim.setStartValue(0.0)
        self.anim.setEndValue(1.0)
        self.anim.setEasingCurve(QEasingCurve.InOutCubic)
        self.anim.valueChanged.connect(self._on_value)
        self.anim.finished.connect(self.finished)
        self.show()
        self.raise_()

    def launch(self, dst: QRectF):
        self.dst = QRectF(dst)
        big = max(self.src.height(), self.dst.height())
        ratio = self.src.width() / self.src.height() if self.src.height() else 0.58
        self._scaled = scaled_car(self.car, big * ratio, big, self.devicePixelRatioF())
        self.anim.start()

    def _on_value(self, v):
        self.t = float(v)
        self.update()

    def _rect(self) -> QRectF:
        t = self.t
        a, b = self.src, self.dst
        return QRectF(a.x() + (b.x() - a.x()) * t, a.y() + (b.y() - a.y()) * t,
                      a.width() + (b.width() - a.width()) * t, a.height() + (b.height() - a.height()) * t)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform, True)
        p.setOpacity(1.0 - smooth(0.0, 0.85, self.t))
        p.drawPixmap(0, 0, self.snapshot)
        p.setOpacity(1.0)
        p.drawImage(self._rect(), self._scaled)


class FadeOverlay(QWidget):
    finished = Signal()

    def __init__(self, parent: QWidget, old: QPixmap, duration_ms: int = 380):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setGeometry(parent.rect())
        self.old, self.new = old, None
        self.t = 0.0
        self.anim = QVariantAnimation(self)
        self.anim.setDuration(duration_ms)
        self.anim.setStartValue(0.0)
        self.anim.setEndValue(1.0)
        self.anim.setEasingCurve(QEasingCurve.InOutCubic)
        self.anim.valueChanged.connect(self._on_value)
        self.anim.finished.connect(self.finished)
        self.show()
        self.raise_()

    def start(self, new: QPixmap):
        self.new = new
        self.anim.start()

    def _on_value(self, v):
        self.t = float(v)
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform, True)
        p.drawPixmap(0, 0, self.old)
        if self.new is None:
            return
        w, h = self.width(), self.height()
        s = 0.985 + 0.015 * self.t
        p.setOpacity(self.t)
        p.translate(w / 2, h / 2)
        p.scale(s, s)
        p.translate(-w / 2, -h / 2)
        p.drawPixmap(0, 0, self.new)