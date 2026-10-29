"""Webcam à coins arrondis : image (NumPy BGR -> QImage), bordure cyan, halo du niveau d'alerte, titre et voyant.

Le titre et le voyant LIVE / NO SIGNAL sont dans une bande EN BAS de la webcam : la pilule d'alerte chevauche le bord
HAUT, les deux ne peuvent donc jamais se recouvrir.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import theme as T
from ..theme import font, qc


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    """BGR (OpenCV) -> QImage sans copie : l'appelant garde la référence au tableau tant que l'image est dessinée."""
    frame = np.ascontiguousarray(frame)
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888)


class CameraView(QWidget):
    MARGIN = 6          # marge transparente autour du cadre : sert au halo, et fait l'espace entre deux webcams

    def __init__(self, title: str, radius: int = 18, fit: str = "smart", max_crop: float = 0.25, parent=None):
        super().__init__(parent)
        self.title, self.radius, self.fit, self.max_crop = title, radius, fit, max_crop
        self._frame: np.ndarray | None = None
        self._img: QImage | None = None
        self.live = False
        self.level_key = 0
        self.placeholder: list[str] = ["NO SIGNAL"]      # lignes affichées quand il n'y a pas d'image
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # ------------------------------------------------------------------ données
    def set_frame(self, frame: np.ndarray | None, live: bool | None = None):
        self._frame = frame
        self._img = bgr_to_qimage(frame) if frame is not None else None
        self.live = (frame is not None) if live is None else live
        self.update()

    def set_placeholder(self, lines: list[str]):
        if lines != self.placeholder:
            self.placeholder = lines
            self.update()

    def set_level(self, level_key: int):
        if level_key != self.level_key:
            self.level_key = level_key
            self.update()

    # ------------------------------------------------------------------ dessin
    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform, True)
        halo_margin = self.MARGIN
        outer = QRectF(self.rect()).adjusted(halo_margin, halo_margin, -halo_margin, -halo_margin)
        style = T.LEVEL_STYLE[self.level_key]
        bcol, bw = style["border"]
        if self.level_key == 0:                      # repos : cyan fin de 2 px (plan 7.5)
            bcol, bw = T.CYAN, 2

        # halo (peint à la main : jamais d'effet graphique sur la vidéo)
        if style["halo"]:
            hcol, hr = style["halo"]
            for i in range(3):                       # trois anneaux de plus en plus pâles, 6 px au maximum
                grow = 2.0 * i
                p.setPen(QPen(qc(hcol, 0.30 * (3 - i) / 3), 2.2))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(outer.adjusted(-grow - 1, -grow - 1, grow + 1, grow + 1),
                                  self.radius + grow, self.radius + grow)

        path = QPainterPath()
        path.addRoundedRect(outer, self.radius, self.radius)
        p.fillPath(path, qc("#030813"))

        p.save()
        p.setClipPath(path)
        if self._img is not None:
            self._draw_image(p, outer)
            self._draw_hud_overlay(p, outer)
        else:
            p.setPen(qc(T.TEXT_DIM))
            p.setFont(font(15, True, 1.5))
            lines = self.placeholder or [""]
            lh = 26
            y0 = outer.center().y() - lh * len(lines) / 2
            for i, line in enumerate(lines):
                p.drawText(QRectF(outer.x(), y0 + i * lh, outer.width(), lh), Qt.AlignCenter, line)
        # bande basse : titre + voyant
        band_h = 34
        band = QRectF(outer.x(), outer.bottom() - band_h, outer.width(), band_h)
        g = QLinearGradient(0, band.top(), 0, band.bottom())
        g.setColorAt(0, qc("#040B1F", 0.0))
        g.setColorAt(1, qc("#040B1F", 0.88))
        p.fillRect(band, g)
        p.restore()

        p.setPen(qc(T.WHITE))
        p.setFont(font(12, True, 1.2))
        p.drawText(QRectF(outer.x() + 16, band.top(), outer.width() / 2, band_h), Qt.AlignVCenter | Qt.AlignLeft, self.title)
        self._draw_live_badge(p, band)

        # bordure
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(qc(bcol), bw))
        p.drawRoundedRect(outer, self.radius, self.radius)

    def _draw_hud_overlay(self, p: QPainter, outer: QRectF):
        """Effet « vision par ordinateur » : fine grille + coins de visée par-dessus l'image (QLineF : PySide6 refuse
        les nombres décimaux dans drawLine(x1, y1, x2, y2))."""
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(qc(T.CYAN, 0.10), 1))
        step = 40
        x = outer.left() + step
        while x < outer.right():
            p.drawLine(QLineF(x, outer.top(), x, outer.bottom()))
            x += step
        y = outer.top() + step
        while y < outer.bottom():
            p.drawLine(QLineF(outer.left(), y, outer.right(), y))
            y += step
        box = outer.adjusted(10, 10, -10, -46)                   # coins de visée, rentrés pour les coins arrondis
        cl = 20.0
        p.setPen(QPen(qc(T.CYAN, 0.9), 2))
        for cx, cy, dx, dy in ((box.left(), box.top(), 1, 1), (box.right(), box.top(), -1, 1),
                               (box.left(), box.bottom(), 1, -1), (box.right(), box.bottom(), -1, -1)):
            p.drawLine(QLineF(cx, cy, cx + dx * cl, cy))
            p.drawLine(QLineF(cx, cy, cx, cy + dy * cl))

    def _draw_image(self, p: QPainter, outer: QRectF):
        """Ajustement « smart » : l'image est agrandie jusqu'à remplir le cadre, mais on ne rogne jamais plus de
        `max_crop` de sa largeur ou de sa hauteur ; le reste du cadre montre la même image en fond, assombrie.
        (On voit ainsi tout le volant et les mains de la caméra arrière.) `video_fit: cover` remplit sans limite."""
        iw, ih = self._img.width(), self._img.height()
        W, H = outer.width(), outer.height()
        s_contain, s_cover = min(W / iw, H / ih), max(W / iw, H / ih)
        if self.fit == "cover":
            s = s_cover
        elif self.fit == "contain":
            s = s_contain
        else:
            s = max(s_contain, min(s_cover, s_contain / (1.0 - self.max_crop)))
        if s < s_cover - 1e-6:                                   # fond : même image, remplissage total, assombrie
            sw, sh = W / s_cover, H / s_cover
            p.setOpacity(0.28)
            p.drawImage(outer, self._img, QRectF((iw - sw) / 2, (ih - sh) / 2, sw, sh))
            p.setOpacity(1.0)
        vw, vh = min(iw, W / s), min(ih, H / s)                  # partie visible de l'image, en pixels source
        dw, dh = vw * s, vh * s
        target = QRectF(outer.center().x() - dw / 2, outer.center().y() - dh / 2, dw, dh)
        p.drawImage(target, self._img, QRectF((iw - vw) / 2, (ih - vh) / 2, vw, vh))

    def _draw_live_badge(self, p: QPainter, band: QRectF):
        text = "LIVE" if self.live else "NO SIGNAL"
        p.setFont(font(12, True, 1.2))
        tw = p.fontMetrics().horizontalAdvance(text)
        x = band.right() - 16 - tw
        cy = band.center().y()
        p.setPen(Qt.NoPen)
        if self.live:                                 # point plein, lumineux
            p.setBrush(qc(T.CYAN, 0.25))
            p.drawEllipse(QPointF(x - 14, cy), 8, 8)
            p.setBrush(qc(T.ICE))
            p.drawEllipse(QPointF(x - 14, cy), 4.5, 4.5)
        else:                                         # contour vide : la différence ne repose pas sur la teinte
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(qc(T.TEXT_DIM), 1.5))
            p.drawEllipse(QPointF(x - 14, cy), 5, 5)
        p.setPen(qc(T.WHITE if self.live else T.TEXT_DIM))
        p.drawText(QRectF(x, band.top(), tw + 2, band.height()), Qt.AlignVCenter | Qt.AlignLeft, text)