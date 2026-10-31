"""Voiture vue de dessus (assets/car_top.png) en style HUD : pas de carte, radar en fond, textes flottants.

Les trois blocs (mains, yeux, tête) sont rangés dans une colonne à GAUCHE avec un espacement FIXE (hauteur de bloc +
intervalle) : ils ne peuvent jamais se chevaucher. Un liseré à gauche de chaque bloc s'allume quand l'état se dégrade.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme as T
from ..config import ROOT
from ..theme import font, qc
from .gauges import lerp_color

CAR_IMAGE = ROOT / "assets" / "car_top.png"
BLOCK_H = 40          # hauteur d'un bloc de texte (nom + valeur)
BLOCK_GAP = 14        # intervalle entre deux blocs
LABEL_X = 10          # marge gauche des textes


def scaled_car(img: QImage, w: float, h: float, dpr: float = 1.0) -> QImage:
    if img.isNull() or w < 1 or h < 1:
        return img
    return img.scaled(int(w * dpr), int(h * dpr), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)


class CarView(QWidget):
    def __init__(self, car_cfg: dict, parent=None):
        super().__init__(parent)
        self.cfg = car_cfg
        self.img = QImage(str(CAR_IMAGE)) if Path(CAR_IMAGE).is_file() else QImage()
        self.items = {
            "hands": {"name": "HANDS", "value": "NO REAR CAM", "level": 0.0, "known": True},
            "eyes": {"name": "EYES", "value": "OPEN", "level": 0.0, "known": True},
            "head": {"name": "HEAD", "value": "FORWARD", "level": 0.0, "known": True},
        }
        self.car_visible = True
        self._cache_key = None
        self._cache_img = QImage()
        self.setMinimumSize(240, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_car_visible(self, on: bool):
        if on != self.car_visible:
            self.car_visible = on
            self.update()

    def image_rect(self) -> QRectF:
        return self._image_rect()

    def _scaled(self, img: QRectF) -> QImage:
        key = (round(img.width()), round(img.height()), self.devicePixelRatioF())
        if key != self._cache_key:
            self._cache_key = key
            self._cache_img = scaled_car(self.img, img.width(), img.height(), self.devicePixelRatioF())
        return self._cache_img

    def set_item(self, key: str, value: str, level: float, known: bool = True):
        it = self.items[key]
        it.update(value=value, level=max(0.0, min(1.0, level)), known=known)
        self.update()

    # ------------------------------------------------------------------ géométrie
    def _image_rect(self) -> QRectF:
        w, h = self.width(), self.height()
        if self.img.isNull():
            return QRectF(w * 0.4, 0, w * 0.5, h)
        ar = self.img.width() / self.img.height()
        ih = h * 0.96
        iw = ih * ar
        iw = min(iw, w * 0.46)                     # on laisse au moins la moitié de la largeur aux textes
        ih = iw / ar
        return QRectF(w - iw - 12, (h - ih) / 2, iw, ih)

    def _pos(self, key: str, img: QRectF) -> QPointF:
        rx, ry = self.cfg[key]
        if self.cfg.get("driver_side", "left") == "right":
            rx = 1.0 - rx
        return QPointF(img.x() + rx * img.width(), img.y() + ry * img.height())

    def label_rects(self, img: QRectF | None = None) -> list[QRectF]:
        """Rectangles des trois blocs de texte (de haut en bas) : espacement fixe, centrés verticalement."""
        img = img or self._image_rect()
        total = 3 * BLOCK_H + 2 * BLOCK_GAP
        y0 = (self.height() - total) / 2
        width = max(70.0, img.x() - LABEL_X - 26)
        return [QRectF(LABEL_X, y0 + i * (BLOCK_H + BLOCK_GAP), width, BLOCK_H) for i in range(3)]

    # ------------------------------------------------------------------ dessin
    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform, True)
        img = self._image_rect()
        cx, cy = img.center().x(), img.center().y()

        # 1. radar derrière la voiture : cercles concentriques (rognés à la zone du widget)
        p.save()
        p.setClipRect(self.rect())
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(qc(T.CYAN, 0.12), 1))
        for r in (img.width() * 0.75, img.width() * 1.15, img.width() * 1.55):
            p.drawEllipse(QPointF(cx, cy), r, r)
        p.setPen(QPen(qc(T.CYAN, 0.06), 1))
        p.drawLine(QLineF(0, cy, self.width(), cy))
        p.drawLine(QLineF(cx, 0, cx, self.height()))
        p.restore()

        # 2. la voiture
        if not self.img.isNull() and self.car_visible:
            p.drawImage(img, self._scaled(img))

        # 3. voyants + traits + textes flottants
        for key, rect in zip(("hands", "eyes", "head"), self.label_rects(img)):
            it = self.items[key]
            self._draw_label(p, rect, it)

    def _draw_label(self, p: QPainter, rect: QRectF, it: dict):
        lv = it["level"] if it["known"] else 0.0
        p.setPen(Qt.NoPen)
        p.setBrush(qc(T.WHITE, 0.95) if lv > 0.3 else qc(T.CYAN, 0.35))
        p.drawRoundedRect(QRectF(rect.x() - 7, rect.y(), 2.5, rect.height()), 1.2, 1.2)
        p.setPen(qc(T.CYAN if it["known"] else T.TEXT_DIM))
        p.setFont(font(10, True, 1.6))
        p.drawText(QRectF(rect.x(), rect.y(), rect.width(), 16), Qt.AlignLeft | Qt.AlignVCenter, it["name"])
        p.setPen(qc(T.WHITE if it["known"] else T.TEXT_DIM))
        p.setFont(font(13, True))
        text = p.fontMetrics().elidedText(it["value"], Qt.ElideRight, int(rect.width()))
        p.drawText(QRectF(rect.x(), rect.y() + 18, rect.width(), 22), Qt.AlignLeft | Qt.AlignVCenter, text)
        p.setPen(QPen(qc(T.CYAN, 0.35), 1))                       # fin soulignement lumineux sous le texte
        p.drawLine(QLineF(rect.x(), rect.bottom() + 3, rect.right(), rect.bottom() + 3))