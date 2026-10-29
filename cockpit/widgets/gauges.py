"""Jauges et barres (QPainter) : arc, barre en dégradé, jauge d'angle, barres par niveau, carte.

Toutes les valeurs fortes s'éclaircissent (bleu profond -> blanc glacé) au lieu de changer de couleur.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .. import theme as T
from ..theme import font, qc


def lerp_color(c1: str, c2: str, t: float):
    a, b = qc(c1), qc(c2)
    t = max(0.0, min(1.0, t))
    from PySide6.QtGui import QColor
    return QColor(int(a.red() + (b.red() - a.red()) * t), int(a.green() + (b.green() - a.green()) * t),
                  int(a.blue() + (b.blue() - a.blue()) * t))


class Card(QWidget):
    """Carte avec titre en petites capitales. Le contenu va dans `self.body` (un QVBoxLayout)."""

    def __init__(self, title: str = "", radius: float = 14, parent=None):
        super().__init__(parent)
        self.radius = radius
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(6)
        self.title = QLabel(title.upper())
        self.title.setObjectName("title")
        if title:
            lay.addWidget(self.title)
        self.body = QVBoxLayout()
        self.body.setSpacing(6)
        lay.addLayout(self.body, 1)

    def paintEvent(self, _e):
        p = QPainter(self)
        T.paint_panel(p, QRectF(self.rect()), self.radius)


class ArcGauge(QWidget):
    """Grande jauge en arc (240°), dégradé bleu profond -> blanc glacé, valeur au centre."""

    def __init__(self, unit: str = "", parent=None):
        super().__init__(parent)
        self.value, self.maximum, self.text, self.unit = 0.0, 100.0, "--", unit
        self.setMinimumSize(120, 100)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_value(self, value: float, text: str | None = None, maximum: float = 100.0):
        self.value, self.maximum = value, maximum
        self.text = text if text is not None else f"{value:.0f}"
        self.update()

    # Dans la classe ArcGauge, méthode paintEvent :

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        d = max(60.0, min(w, h * 1.12) - 14)
        rect = QRectF((w - d) / 2, (h - d) / 2 + d * 0.06, d, d)
        
        # Jauge beaucoup plus fine
        th = max(4.0, d * 0.04) 
        rect = rect.adjusted(th / 2, th / 2, -th / 2, -th / 2)
        start, span = 210 * 16, -240 * 16
        
        # Fond de la jauge
        p.setPen(QPen(qc(T.PANEL, 0.8), th, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, start, span)
        
        frac = max(0.0, min(1.0, self.value / self.maximum if self.maximum else 0.0))
        if frac > 0.003:
            seg = 120
            n = max(1, int(seg * frac))
            for i in range(n):
                t0 = i / seg
                col = lerp_color(T.BLUE_DEEP, T.CYAN, t0) # Utilise le Cyan lumineux
                p.setPen(QPen(col, th, Qt.SolidLine, Qt.FlatCap if i < n - 1 else Qt.RoundCap))
                a0 = start + int(span * (i / seg))
                p.drawArc(rect, a0, int(span / seg * 1.6))
                
        # Graduations autour de l'arc (petits traits)
        p.setPen(QPen(qc(T.CYAN, 0.3), 1))
        for i in range(11): # 10 segments
            angle = (start + (span * i / 10)) / 16.0
            import math
            rad = math.radians(angle)
            r_inner = (d / 2) - th - 5
            r_outer = (d / 2) - th - 1
            cx, cy = rect.center().x(), rect.center().y()
            x1 = cx + r_inner * math.cos(rad)
            y1 = cy - r_inner * math.sin(rad)
            x2 = cx + r_outer * math.cos(rad)
            y2 = cy - r_outer * math.sin(rad)
            p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # Texte de valeur
        p.setPen(qc(T.WHITE))
        p.setFont(font(int(d * 0.25), True))
        p.drawText(QRectF(0, rect.center().y() - d * 0.20, w, d * 0.36), Qt.AlignCenter, self.text)
        if self.unit:
            p.setPen(qc(T.CYAN))
            p.setFont(font(max(10, int(d * 0.08)), True)) # Unité en cyan
            p.drawText(QRectF(0, rect.center().y() + d * 0.15, w, d * 0.16), Qt.AlignCenter, self.unit)

class GradientBar(QWidget):
    """Barre horizontale : nom à gauche, barre en dégradé au milieu, valeur à droite."""

    def __init__(self, name: str, label_w: int = 78, value_w: int = 46, bar_h: int = 10, parent=None):
        super().__init__(parent)
        self.name, self.frac, self.text = name, 0.0, "--"
        self.label_w, self.value_w, self.bar_h = label_w, value_w, bar_h
        self.setMinimumHeight(max(22, bar_h + 12))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_value(self, frac: float | None, text: str = ""):
        self.frac = 0.0 if frac is None else max(0.0, min(1.0, frac))
        self.text = text if text else ("--" if frac is None else f"{self.frac * 100:.0f}")
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        p.setFont(font(12))
        p.setPen(qc(T.TEXT_DIM))
        p.drawText(QRectF(0, 0, self.label_w, h), Qt.AlignVCenter | Qt.AlignLeft, self.name)
       
        x0, x1 = self.label_w, w - self.value_w
        bar = QRectF(x0, (h - self.bar_h) / 2, max(10, x1 - x0 - 6), self.bar_h)
        r = self.bar_h / 2
        p.setPen(Qt.NoPen)
        p.setBrush(qc(T.CYAN, 0.1)) # Fond très discret
        p.drawRoundedRect(bar, r, r)
        
        if self.frac > 0.004:
            fill = QRectF(bar.x(), bar.y(), max(self.bar_h, bar.width() * self.frac), bar.height())
            g = QLinearGradient(bar.left(), 0, bar.right(), 0)
            # Dégradé vers le blanc/cyan
            g.setColorAt(0.0, qc(T.CYAN))
            g.setColorAt(1.0, qc(T.WHITE))
            p.setBrush(g)
            p.setClipRect(fill)
            p.drawRoundedRect(QRectF(bar.x(), bar.y(), bar.width(), bar.height()), r, r)
            p.setClipping(False)
            
            # Petit point lumineux à la fin de la barre
            p.setPen(Qt.NoPen)
            p.setBrush(qc(T.WHITE))
            p.drawEllipse(QPointF(bar.x() + bar.width() * self.frac, bar.center().y()), r, r)


class AngleGauge(QWidget):
    """Yaw / pitch : deux pistes horizontales avec repère central et point mobile (plage ±40°)."""

    RANGE = 40.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.yaw: float | None = None
        self.pitch: float | None = None
        self.setMinimumHeight(48)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_angles(self, yaw: float | None, pitch: float | None):
        self.yaw, self.pitch = yaw, pitch
        self.update()

    def _track(self, p: QPainter, y: float, label: str, v: float | None):
        w = self.width()
        x0, x1 = 54.0, w - 52.0
        p.setPen(qc(T.TEXT_DIM))
        p.setFont(font(12))
        p.drawText(QRectF(0, y - 10, 52, 20), Qt.AlignVCenter | Qt.AlignLeft, label)
        p.setPen(Qt.NoPen)
        p.setBrush(qc(T.BLUE_DEEP, 0.22))
        p.drawRoundedRect(QRectF(x0, y - 3, x1 - x0, 6), 3, 3)
        p.setPen(QPen(qc(T.CYAN, 0.7), 1))
        cx = (x0 + x1) / 2
        p.drawLine(QPointF(cx, y - 7), QPointF(cx, y + 7))
        txt = "--"
        if v is not None:
            frac = max(-1.0, min(1.0, v / self.RANGE))
            px = cx + frac * (x1 - x0) / 2
            g = lerp_color(T.CYAN, T.WHITE, abs(frac))
            p.setPen(QPen(qc(T.WHITE, 0.9), 1.5))
            p.setBrush(g)
            p.drawEllipse(QPointF(px, y), 6, 6)
            txt = f"{v:+.0f}°"
        p.setPen(qc(T.WHITE))
        p.setFont(font(12, True))
        p.drawText(QRectF(w - 50, y - 10, 50, 20), Qt.AlignVCenter | Qt.AlignRight, txt)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        self._track(p, 12, "YAW", self.yaw)
        self._track(p, 36, "PITCH", self.pitch)


class LevelBars(QWidget):
    """Alertes par niveau : trois barres horizontales N1, N2, N3 en nuances de bleu et de blanc, avec le nombre."""

    COLORS = [(T.BLUE_DEEP, T.CYAN), (T.BLUE_BRIGHT, T.CYAN_SOFT), (T.BLUE_ELEC, T.WHITE)]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.counts = {1: 0, 2: 0, 3: 0}
        self.setMinimumHeight(96)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_counts(self, counts: dict):
        self.counts = {k: int(counts.get(k, 0)) for k in (1, 2, 3)}
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        rows = 3
        rh = h / rows
        mx = max(5, max(self.counts.values()))
        bh = max(10.0, min(18.0, rh * 0.42))
        for i, lvl in enumerate((1, 2, 3)):
            cy = rh * i + rh / 2
            p.setPen(qc(T.TEXT_DIM))
            p.setFont(font(13, True))
            p.drawText(QRectF(0, cy - 12, 34, 24), Qt.AlignVCenter | Qt.AlignLeft, f"N{lvl}")
            bar = QRectF(38, cy - bh / 2, max(20, w - 38 - 40), bh)
            p.setPen(Qt.NoPen)
            p.setBrush(qc(T.BLUE_DEEP, 0.22))
            p.drawRoundedRect(bar, bh / 2, bh / 2)
            n = self.counts[lvl]
            if n > 0:
                fw = max(bh, bar.width() * n / mx)
                g = QLinearGradient(bar.left(), 0, bar.right(), 0)
                c1, c2 = self.COLORS[i]
                g.setColorAt(0, qc(c1))
                g.setColorAt(1, qc(c2))
                p.setBrush(g)
                p.drawRoundedRect(QRectF(bar.x(), bar.y(), fw, bh), bh / 2, bh / 2)
            p.setPen(qc(T.WHITE))
            p.setFont(font(15, True))
            p.drawText(QRectF(w - 36, cy - 12, 36, 24), Qt.AlignVCenter | Qt.AlignRight, str(n))
