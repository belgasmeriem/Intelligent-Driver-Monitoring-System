from __future__ import annotations

import math
import time

from PySide6.QtCore import QDateTime, QLocale, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QLinearGradient, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QWidget

from .. import settings as S
from .. import theme as T
from ..config import ROOT
from ..state import UiState
from ..theme import font, qc
from ..widgets.car_view import CAR_IMAGE, scaled_car
from ..widgets.flight_overlay import smooth

HERO_IMAGE = ROOT / "assets" / "home_car.png"
INTRO_S = 1.1


class HomePage(QWidget):
    skip_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hide_car = False
        self.driver = "Guest"
        self._tz = S.make_timezone("")
        self._clock24 = True
        self._t0 = time.monotonic()
        self._ready = False
        self._checks = {"front": None, "rear": None, "models": None}
        self.bg = QImage(str(T.BACKGROUND_IMAGE)) if T.BACKGROUND_IMAGE.is_file() else QImage()
        self.hero = QImage(str(HERO_IMAGE)) if HERO_IMAGE.is_file() else QImage()
        self.car = QImage(str(CAR_IMAGE)) if CAR_IMAGE.is_file() else QImage()
        self._bg_cache: QPixmap | None = None
        self._bg_key = None
        self._hero_cache = QImage()
        self._hero_key = None
        self._car_cache = QImage()
        self._car_key = None
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self.update)

    def showEvent(self, e):
        super().showEvent(e)
        self._t0 = time.monotonic()
        self._timer.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self._timer.stop()

    def mousePressEvent(self, e):
        self.skip_requested.emit()

    def apply_settings(self, settings: dict):
        self.driver = settings["driver_name"]
        self._tz = S.make_timezone(settings["timezone"])
        self._clock24 = bool(settings["clock_24h"])
        self.update()

    def set_state(self, s: UiState):
        self._ready = True
        self._checks["front"] = "ok" if s.front_ok else "off"
        if not s.rear_requested:
            self._checks["rear"] = "off"
        else:
            self._checks["rear"] = "ok" if s.rear_ok else "off"
        n = sum(1 for v in (s.phone_state, s.drink_state, s.smoke_state) if v != "OFF")
        self._checks["models"] = ("ok" if n == 3 else "part" if n else "off", f"{n} / 3")

    def car_image(self) -> QImage:
        return self.car

    def _geometry(self) -> tuple[QRectF, QRectF]:
        w, h = self.width(), self.height()
        hero = QRectF()
        if not self.hero.isNull():
            ar = self.hero.width() / self.hero.height()
            hh = min(h * 0.48, w * 0.68 / ar)
            hero = QRectF((w - hh * ar) / 2, h * 0.11, hh * ar, hh)
        car_ar = self.car.width() / self.car.height() if not self.car.isNull() else 0.58
        ch = h * 0.22
        car = QRectF((w - ch * car_ar) / 2, h * 0.60, ch * car_ar, ch)
        return hero, car

    def car_rect(self) -> QRectF:
        return self._geometry()[1]

    def snapshot_without_car(self) -> QPixmap:
        self.hide_car = True
        pm = self.grab()
        self.hide_car = False
        return pm

    def _background(self) -> QPixmap:
        key = (self.width(), self.height())
        if self._bg_cache is None or self._bg_key != key:
            w, h = key
            pm = QPixmap(w, h)
            pm.fill(qc(T.BG_TOP))
            p = QPainter(pm)
            if not self.bg.isNull():
                img = self.bg.scaled(w, h, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
                p.drawImage((w - img.width()) // 2, (h - img.height()) // 2, img)
            top = QLinearGradient(0, 0, 0, h)
            top.setColorAt(0.0, qc("#020816", 0.55))
            top.setColorAt(0.22, qc("#020816", 0.0))
            top.setColorAt(0.70, qc("#020816", 0.10))
            top.setColorAt(1.0, qc("#020816", 0.70))
            p.fillRect(0, 0, w, h, top)
            p.end()
            self._bg_cache, self._bg_key = pm, key
        return self._bg_cache

    def _greeting(self) -> str:
        hour = QDateTime.currentDateTimeUtc().toTimeZone(self._tz).time().hour()
        return "GOOD MORNING" if hour < 12 else "GOOD AFTERNOON" if hour < 18 else "GOOD EVENING"

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform, True)
        w, h = self.width(), self.height()
        el = time.monotonic() - self._t0
        intro = smooth(0.0, INTRO_S, el)
        p.drawPixmap(0, 0, self._background())
        hero, car = self._geometry()
        self._draw_rings(p, car, el, intro)

        if not hero.isNull():
            key = (round(hero.width()), round(hero.height()), self.devicePixelRatioF())
            if key != self._hero_key:
                self._hero_key = key
                self._hero_cache = scaled_car(self.hero, hero.width(), hero.height(), self.devicePixelRatioF())
            float_y = 3.0 * math.sin(el * 0.9)
            p.setOpacity(intro)
            p.save()
            p.translate(hero.center().x(), hero.bottom() - hero.height() * 0.10)
            p.scale(1.0, 0.10)
            sh = QRadialGradient(QPointF(0, 0), hero.width() * 0.48)
            sh.setColorAt(0.0, qc("#000510", 0.75))
            sh.setColorAt(1.0, qc("#000510", 0.0))
            p.setPen(Qt.NoPen)
            p.setBrush(sh)
            p.drawEllipse(QPointF(0, 0), hero.width() * 0.48, hero.width() * 0.48)
            p.restore()
            p.drawImage(hero.translated(0, float_y + (1 - intro) * 14), self._hero_cache)
            p.setOpacity(1.0)

        self._draw_header(p, w, h, intro)
        self._draw_car(p, car, intro)
        self._draw_status(p, w, h, car, el, intro)

    def _draw_header(self, p: QPainter, w: int, h: int, intro: float):
        p.setOpacity(intro)
        x, y = 40, h * 0.05
        p.setFont(font(12, True, 3.2))
        p.setPen(qc(T.CYAN))
        p.drawText(QRectF(x, y, w * 0.4, 18), Qt.AlignVCenter | Qt.AlignLeft, self._greeting())
        p.setFont(font(30, True))
        p.setPen(qc(T.WHITE))
        name = p.fontMetrics().elidedText(self.driver, Qt.ElideRight, int(w * 0.36))
        p.drawText(QRectF(x, y + 20, w * 0.4, 42), Qt.AlignVCenter | Qt.AlignLeft, name)
        g = QLinearGradient(x, 0, x + 180, 0)
        g.setColorAt(0.0, qc(T.CYAN, 0.8))
        g.setColorAt(1.0, qc(T.CYAN, 0.0))
        p.setPen(QPen(g, 1.5))
        p.drawLine(QPointF(x, y + 68), QPointF(x + 180, y + 68))

        now = QDateTime.currentDateTimeUtc().toTimeZone(self._tz)
        p.setFont(font(30, True))
        p.setPen(qc(T.WHITE))
        p.drawText(QRectF(w - 40 - 300, y + 20, 300, 42), Qt.AlignVCenter | Qt.AlignRight,
                   now.toString("HH:mm" if self._clock24 else "hh:mm AP"))
        p.setFont(font(12, True, 2.4))
        p.setPen(qc(T.TEXT_DIM))
        p.drawText(QRectF(w - 40 - 400, y, 400, 18), Qt.AlignVCenter | Qt.AlignRight,
                   QLocale(QLocale.English).toString(now, "dddd d MMMM").upper())
        p.setOpacity(1.0)

    def _draw_rings(self, p: QPainter, car: QRectF, el: float, intro: float):
        c = car.center()
        base = car.height()
        p.setOpacity(intro)
        g = QRadialGradient(c, base * 1.5)
        g.setColorAt(0.0, qc(T.CYAN, 0.20))
        g.setColorAt(1.0, qc(T.CYAN, 0.0))
        p.setPen(Qt.NoPen)
        p.setBrush(g)
        p.drawEllipse(c, base * 1.5, base * 1.5)
        p.setBrush(Qt.NoBrush)
        for k, r in enumerate((0.70, 1.0, 1.35)):
            pulse = 1.0 + 0.03 * math.sin(el * 1.6 - k * 0.8)
            p.setPen(QPen(qc(T.CYAN, 0.20 - 0.05 * k), 1))
            p.drawEllipse(c, base * r * pulse, base * r * pulse)
        p.setOpacity(1.0)

    def _draw_car(self, p: QPainter, car: QRectF, intro: float):
        if self.hide_car or self.car.isNull():
            return
        key = (round(car.width()), round(car.height()), self.devicePixelRatioF())
        if key != self._car_key:
            self._car_key = key
            self._car_cache = scaled_car(self.car, car.width(), car.height(), self.devicePixelRatioF())
        p.setOpacity(intro)
        p.drawImage(car, self._car_cache)
        p.setOpacity(1.0)

    def _draw_status(self, p: QPainter, w: int, h: int, car: QRectF, el: float, intro: float):
        p.setOpacity(intro)
        y = car.bottom() + h * 0.035
        if self._ready:
            text, color = "SYSTEM READY", T.CYAN
        else:
            text, color = "STARTING SYSTEM" + "." * (int(el * 2.5) % 4), T.TEXT_DIM
        p.setFont(font(12, True, 3.0))
        p.setPen(qc(color))
        p.drawText(QRectF(0, y, w, 20), Qt.AlignCenter, text)

        items = [("SAFETY ", self._checks["front"], None), ("MONITORING ", self._checks["rear"], None)]
        models = self._checks["models"]
        items.append(("AWERENESS ", models[0] if models else None, models[1] if models else None))
        p.setFont(font(10, True, 1.6))
        fm = p.fontMetrics()
        widths = []
        for label, state, extra in items:
            widths.append(16 + fm.horizontalAdvance(label) + (10 + fm.horizontalAdvance(extra) if extra else 0))
        gap = 34
        total = sum(widths) + gap * (len(items) - 1)
        x = (w - total) / 2
        ry = y + 30
        for (label, state, extra), iw in zip(items, widths):
            self._draw_dot(p, QPointF(x + 4, ry + 9), state, el)
            p.setPen(qc(T.WHITE if state == "ok" else T.TEXT_DIM))
            p.drawText(QRectF(x + 16, ry, iw, 18), Qt.AlignVCenter | Qt.AlignLeft, label)
            if extra:
                p.setPen(qc(T.CYAN if state == "ok" else T.TEXT_DIM))
                p.drawText(QRectF(x + 16 + fm.horizontalAdvance(label) + 10, ry, 60, 18), Qt.AlignVCenter | Qt.AlignLeft, extra)
            x += iw + gap
        p.setOpacity(1.0)

    def _draw_dot(self, p: QPainter, c: QPointF, state, el: float):
        if state == "ok":
            p.setPen(Qt.NoPen)
            p.setBrush(qc(T.CYAN, 0.30))
            p.drawEllipse(c, 7, 7)
            p.setBrush(qc(T.CYAN))
            p.drawEllipse(c, 3.5, 3.5)
        elif state == "part":
            p.setPen(QPen(qc(T.CYAN), 1.4))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c, 3.5, 3.5)
        elif state == "off":
            p.setPen(QPen(qc(T.TEXT_DIM, 0.8), 1.2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c, 3.5, 3.5)
        else:
            a = 0.35 + 0.45 * (0.5 + 0.5 * math.sin(el * 5))
            p.setPen(QPen(qc(T.CYAN, a), 1.4))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c, 3.5, 3.5)