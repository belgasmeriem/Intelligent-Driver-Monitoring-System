"""Pilule d'alerte : texte blanc centré en gras, teinte / bordure / halo / clignotement selon le niveau (plan 6.2).

Le widget est un enfant de la zone des caméras ; la page le repositionne à chaque resizeEvent (voir live_page.py).
Le halo est peint à la main dans une marge transparente : pas de QGraphicsEffect.
"""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QFontMetrics, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme as T
from ..theme import font, qc

HALO_MARGIN = 26          # marge transparente autour de la pilule, pour le halo


class AlertPill(QWidget):
    def __init__(self, height_px: int = 54, min_font: int = 16, max_font: int = 24, max_width_ratio: float = 0.8,
                 halo: int = HALO_MARGIN, parent=None):
        super().__init__(parent)
        self.pill_h = height_px
        self.halo = halo
        self.min_font, self.max_font = min_font, max_font
        self.max_width_ratio = max_width_ratio
        self.message = "MONITORING"
        self.level = 0
        self.no_control = False
        self.blink_s: float | None = None
        self.max_pill_w = 600
        self._t0 = time.monotonic()
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self.update)

    # ------------------------------------------------------------------ données
    def set_alert(self, message: str, level: int, no_control: bool = False, blink_s: float | None = None):
        changed = (message, level, no_control, blink_s) != (self.message, self.level, self.no_control, self.blink_s)
        self.message, self.level, self.no_control, self.blink_s = message, level, no_control, blink_s
        if blink_s and not self._timer.isActive():
            self._timer.start()
        elif not blink_s and self._timer.isActive():
            self._timer.stop()
        if changed:
            self.relayout()
            self.update()

    def set_max_width(self, pill_max_w: int):
        """Largeur maximale de la pilule elle-même (80 % de la zone des caméras, calculée par la page)."""
        if pill_max_w != self.max_pill_w:
            self.max_pill_w = pill_max_w
            self.relayout()

    # ------------------------------------------------------------------ taille : le texte rétrécit, la pilule ne dépasse jamais
    def _fit(self) -> tuple[int, int]:
        """-> (taille de police en px, largeur de la pilule)."""
        pad = 56
        for px in range(self.max_font, self.min_font - 1, -1):
            tw = QFontMetrics(font(px, True, 1.0)).horizontalAdvance(self.message)
            if tw + pad <= self.max_pill_w:
                return px, max(260, min(self.max_pill_w, tw + pad))
        return self.min_font, self.max_pill_w

    def relayout(self):
        _px, pw = self._fit()
        self.setFixedSize(pw + 2 * self.halo, self.pill_h + 2 * self.halo)

    def sizeHint(self) -> QSize:
        _px, pw = self._fit()
        return QSize(pw + 2 * self.halo, self.pill_h + 2 * self.halo)

    # ------------------------------------------------------------------ dessin
    def _opacity(self) -> float:
        if not self.blink_s:
            return 1.0
        phase = (time.monotonic() - self._t0) / self.blink_s
        return 0.725 + 0.275 * math.cos(2 * math.pi * phase)          # entre 100 % et environ 45 % (plan 6.2)

    def paintEvent(self, _e):
        key = T.level_key(self.level, self.no_control)
        st = T.LEVEL_STYLE[key]
        font_px, pw = self._fit()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setOpacity(self._opacity())
        rect = QRectF(self.halo, self.halo, pw, self.pill_h)

        # bandeau aux coins coupés (chanfrein), style notification système
        cut = min(15.0, self.pill_h / 3)
        path = QPainterPath()
        path.moveTo(rect.left() + cut, rect.top())
        path.lineTo(rect.right() - cut, rect.top())
        path.lineTo(rect.right(), rect.top() + cut)
        path.lineTo(rect.right(), rect.bottom() - cut)
        path.lineTo(rect.right() - cut, rect.bottom())
        path.lineTo(rect.left() + cut, rect.bottom())
        path.lineTo(rect.left(), rect.bottom() - cut)
        path.lineTo(rect.left(), rect.top() + cut)
        path.closeSubpath()

        if st["halo"]:                                   # halo : le même contour, tracé de plus en plus épais et pâle
            hcol, hr = st["halo"]
            p.setBrush(Qt.NoBrush)
            for i in range(5, 0, -1):
                p.setPen(QPen(qc(hcol, 0.07), i * hr / 5 * 0.9))
                p.drawPath(path)

        g = QLinearGradient(0, rect.top(), 0, rect.bottom())
        g.setColorAt(0, qc(st["grad"][0], st["alpha"]))
        g.setColorAt(1, qc(st["grad"][1], st["alpha"]))
        bcol, bw = st["border"]
        p.setBrush(g)
        p.setPen(QPen(qc(bcol), bw))
        p.drawPath(path)

        p.setPen(qc(T.WHITE))                                          # toujours blanc, en gras, centré
        p.setFont(font(font_px, True, 1.0))
        p.drawText(rect, Qt.AlignCenter, self.message)