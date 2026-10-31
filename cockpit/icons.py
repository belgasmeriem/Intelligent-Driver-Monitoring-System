from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from . import theme as T

GRID = 24.0
RENDER_PX = 96


def _new_painter(pm: QPixmap, color: str, width: float) -> QPainter:
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.scale(pm.width() / GRID, pm.height() / GRID)
    pen = QPen(QColor(color), width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    return p


def _draw_car(p: QPainter):
    body = QPainterPath()
    body.moveTo(3.6, 16.6)
    body.lineTo(2.4, 16.6)
    body.lineTo(2.4, 12.6)
    body.lineTo(5.0, 11.0)
    body.lineTo(7.4, 7.2)
    body.lineTo(16.2, 7.2)
    body.lineTo(19.0, 11.0)
    body.lineTo(21.6, 12.6)
    body.lineTo(21.6, 16.6)
    body.lineTo(20.4, 16.6)
    p.drawPath(body)
    p.drawLine(QPointF(7.6, 16.6), QPointF(16.4, 16.6))
    p.drawLine(QPointF(5.0, 11.0), QPointF(19.0, 11.0))
    p.drawLine(QPointF(12.0, 7.4), QPointF(12.0, 11.0))
    p.drawEllipse(QPointF(5.6, 16.6), 2.0, 2.0)
    p.drawEllipse(QPointF(18.4, 16.6), 2.0, 2.0)


def _draw_user(p: QPainter):
    p.drawEllipse(QPointF(12.0, 8.0), 3.8, 3.8)
    body = QPainterPath()
    body.moveTo(4.8, 20.2)
    body.cubicTo(4.8, 15.8, 8.0, 14.0, 12.0, 14.0)
    body.cubicTo(16.0, 14.0, 19.2, 15.8, 19.2, 20.2)
    p.drawPath(body)


def _speaker(p: QPainter):
    sp = QPainterPath()
    sp.moveTo(3.6, 9.6)
    sp.lineTo(7.6, 9.6)
    sp.lineTo(12.6, 5.4)
    sp.lineTo(12.6, 18.6)
    sp.lineTo(7.6, 14.4)
    sp.lineTo(3.6, 14.4)
    sp.closeSubpath()
    p.drawPath(sp)


def _draw_sound_on(p: QPainter):
    _speaker(p)
    for r in (4.2, 7.4):
        arc = QPainterPath()
        rect = QRectF(12.6 - r, 12.0 - r, 2 * r, 2 * r)
        arc.arcMoveTo(rect, -42)
        arc.arcTo(rect, -42, 84)
        p.drawPath(arc)


def _draw_sound_off(p: QPainter):
    _speaker(p)
    p.drawLine(QPointF(16.0, 9.4), QPointF(21.0, 14.6))
    p.drawLine(QPointF(21.0, 9.4), QPointF(16.0, 14.6))


def _draw_gear(p: QPainter):
    cx = cy = 12.0
    r_in, r_out = 7.4, 9.8
    path = QPainterPath()
    first = True
    for i in range(8):
        base = i * 45.0
        for off, r in ((-12.0, r_in), (-7.0, r_out), (7.0, r_out), (12.0, r_in)):
            a = math.radians(base + off)
            pt = QPointF(cx + r * math.cos(a), cy + r * math.sin(a))
            if first:
                path.moveTo(pt)
                first = False
            else:
                path.lineTo(pt)
    path.closeSubpath()
    p.drawPath(path)
    p.drawEllipse(QPointF(cx, cy), 3.2, 3.2)


def _draw_phone(p: QPainter):
    p.drawRoundedRect(QRectF(7.0, 2.8, 10.0, 18.4), 2.2, 2.2)
    p.drawLine(QPointF(10.6, 5.6), QPointF(13.4, 5.6))
    p.drawLine(QPointF(10.8, 18.2), QPointF(13.2, 18.2))


def _draw_cup(p: QPainter):
    cup = QPainterPath()
    cup.moveTo(6.0, 8.0)
    cup.lineTo(7.4, 20.4)
    cup.lineTo(16.6, 20.4)
    cup.lineTo(18.0, 8.0)
    cup.closeSubpath()
    p.drawPath(cup)
    p.drawLine(QPointF(5.0, 8.0), QPointF(19.0, 8.0))
    p.drawLine(QPointF(13.0, 8.0), QPointF(15.4, 2.8))
    p.drawLine(QPointF(15.4, 2.8), QPointF(17.4, 2.8))


def _draw_cigarette(p: QPainter):
    p.drawRoundedRect(QRectF(2.6, 14.0, 15.0, 3.8), 1.0, 1.0)
    p.drawLine(QPointF(7.4, 14.0), QPointF(7.4, 17.8))
    s1 = QPainterPath()
    s1.moveTo(20.6, 17.8)
    s1.cubicTo(18.6, 15.0, 22.6, 13.0, 20.6, 9.6)
    p.drawPath(s1)
    s2 = QPainterPath()
    s2.moveTo(17.0, 11.6)
    s2.cubicTo(15.6, 9.6, 18.4, 8.0, 17.0, 5.4)
    p.drawPath(s2)


def _draw_download(p: QPainter):
    p.drawLine(QPointF(12.0, 3.6), QPointF(12.0, 14.6))
    p.drawLine(QPointF(7.6, 10.4), QPointF(12.0, 14.8))
    p.drawLine(QPointF(16.4, 10.4), QPointF(12.0, 14.8))
    tray = QPainterPath()
    tray.moveTo(4.2, 16.4)
    tray.lineTo(4.2, 20.2)
    tray.lineTo(19.8, 20.2)
    tray.lineTo(19.8, 16.4)
    p.drawPath(tray)


def pixmap(name: str, color: str = T.WHITE, width: float = 1.7, size: int = RENDER_PX) -> QPixmap:
    draw = {"car": _draw_car, "user": _draw_user, "sound_on": _draw_sound_on,
            "sound_off": _draw_sound_off, "gear": _draw_gear, "phone": _draw_phone,
            "cup": _draw_cup, "cigarette": _draw_cigarette, "download": _draw_download}[name]
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = _new_painter(pm, color, width)
    draw(p)
    p.end()
    return pm


def icon(name: str, color: str = T.WHITE, width: float = 1.7) -> QIcon:
    return QIcon(pixmap(name, color, width))


def sound_icon() -> QIcon:
    ic = QIcon()
    ic.addPixmap(pixmap("sound_off", T.WHITE), QIcon.Normal, QIcon.Off)
    ic.addPixmap(pixmap("sound_on", T.BG_TOP, 1.9), QIcon.Normal, QIcon.On)
    return ic