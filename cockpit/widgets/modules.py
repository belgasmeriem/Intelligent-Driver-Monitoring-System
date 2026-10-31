from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QWidget

from .. import icons as I
from .. import theme as T
from ..theme import font, qc


class SectionHeader(QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title, self.right = title, ""
        self.setFixedHeight(18)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_right(self, text: str):
        if text != self.right:
            self.right = text
            self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        p.setFont(font(10, True, 1.8))
        p.setPen(qc(T.CYAN))
        tw = p.fontMetrics().horizontalAdvance(self.title) + 10
        p.drawText(QRectF(0, 0, tw, h), Qt.AlignVCenter | Qt.AlignLeft, self.title)
        rw = 0
        if self.right:
            p.setFont(font(10, True, 1.0))
            rw = p.fontMetrics().horizontalAdvance(self.right) + 8
            p.setPen(qc(T.TEXT_DIM))
            p.drawText(QRectF(w - rw, 0, rw, h), Qt.AlignVCenter | Qt.AlignRight, self.right)
        x0, x1 = tw + 6, w - rw - 6
        if x1 > x0:
            g = QLinearGradient(x0, 0, x1, 0)
            g.setColorAt(0.0, qc(T.CYAN, 0.45))
            g.setColorAt(1.0, qc(T.CYAN, 0.0))
            p.setPen(QPen(g, 1))
            p.drawLine(x0, h // 2, x1, h // 2)


class ModuleTile(QWidget):
    def __init__(self, name: str, icon: str, parent=None):
        super().__init__(parent)
        self.name, self.icon = name, icon
        self.mode, self.text, self.level = "OFF", "OFF", 0
        self.setFixedHeight(46)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set(self, mode: str, text: str, level: int = 0):
        if (mode, text, level) != (self.mode, self.text, self.level):
            self.mode, self.text, self.level = mode, text, level
            self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        off = self.mode == "OFF"
        alert2 = self.mode == "ON" and self.level >= 2
        alert1 = self.mode == "ON" and self.level == 1
        if alert2:
            p.setBrush(qc(T.WHITE, 0.92))
            p.setPen(QPen(qc(T.WHITE), 1.5))
            name_c, val_c, icon_c = T.BG_BOTTOM, T.BG_TOP, T.BG_TOP
        elif alert1:
            p.setBrush(qc(T.CYAN, 0.28))
            p.setPen(QPen(qc(T.CYAN_SOFT), 1.8))
            name_c, val_c, icon_c = T.CYAN_SOFT, T.WHITE, T.WHITE
        elif off:
            p.setBrush(qc(T.PANEL, 0.18))
            p.setPen(QPen(qc(T.CYAN, 0.14), 1))
            name_c, val_c, icon_c = T.TEXT_DIM, T.TEXT_DIM, T.TEXT_DIM
        else:
            p.setBrush(qc(T.PANEL, 0.38))
            pen = QPen(qc(T.CYAN, 0.7 if self.mode == "CALIB" else 0.38), 1)
            if self.mode == "CALIB":
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            name_c, val_c, icon_c = T.CYAN, T.WHITE, T.CYAN
        p.drawRoundedRect(rect, 9, 9)
        pm = I.pixmap(self.icon, icon_c, 1.8, 72)
        p.setOpacity(0.55 if off else 1.0)
        p.drawPixmap(QRectF(9, (self.height() - 22) / 2, 22, 22), pm, QRectF(pm.rect()))
        p.setOpacity(1.0)
        tx = 38
        tw = self.width() - tx - 6
        p.setFont(font(9, True, 1.4))
        p.setPen(qc(name_c))
        p.drawText(QRectF(tx, 6, tw, 14), Qt.AlignVCenter | Qt.AlignLeft, self.name)
        p.setFont(font(12, True))
        p.setPen(qc(val_c))
        txt = p.fontMetrics().elidedText(self.text, Qt.ElideRight, int(tw))
        p.drawText(QRectF(tx, 21, tw, 20), Qt.AlignVCenter | Qt.AlignLeft, txt)


class ModuleStrip(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.phone = ModuleTile("PHONE", "phone")
        self.drink = ModuleTile("DRINK", "cup")
        self.smoke = ModuleTile("CIGARETTE", "cigarette")
        for t in (self.phone, self.drink, self.smoke):
            lay.addWidget(t, 1)
        self.setFixedHeight(46)

    def update_state(self, s):
        short = {"call": "CALL", "use": "IN HAND", "call_probable": "CALL?"}
        if s.phone_state == "OFF":
            self.phone.set("OFF", "OFF")
        elif s.phone_state == "CALIB":
            self.phone.set("CALIB", "CALIBRATING")
        elif s.phone_level >= 1:
            self.phone.set("ON", f"{short.get(s.phone_subtype, 'USE')} {s.phone_s:.0f}s", s.phone_level)
        elif s.phone_head_down:
            self.phone.set("ON", "LOOKING DOWN", 1)
        else:
            self.phone.set("ON", "OK")

        if s.drink_state == "OFF":
            self.drink.set("OFF", "OFF")
        elif s.drink_state == "CALIB":
            self.drink.set("CALIB", "CALIBRATING")
        elif s.drink_level >= 1:
            self.drink.set("ON", f"DRINKING {s.drink_s:.0f}s" if s.drink_s >= 1 else f"{s.drink_count} SIPS", s.drink_level)
        elif s.drink_count > 0:
            self.drink.set("ON", f"{s.drink_count} / 60s")
        else:
            self.drink.set("ON", "OK")

        if s.smoke_state == "OFF":
            self.smoke.set("OFF", "OFF")
        elif s.smoke_level >= 2:
            self.smoke.set("ON", "REPEATED", 2)
        elif s.smoke_level == 1:
            self.smoke.set("ON", f"SMOKING {s.smoke_s:.0f}s", 1)
        else:
            self.smoke.set("ON", "OK")


class Lamp(QWidget):
    def __init__(self, text: str, strong: bool = False, parent=None):
        super().__init__(parent)
        self.text, self.strong, self.active = text, strong, False
        self.setFixedHeight(30)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_active(self, on: bool):
        if on != self.active:
            self.active = on
            self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self.active:
            p.setBrush(qc(T.WHITE, 0.95))
            p.setPen(QPen(qc(T.WHITE), 2.0 if self.strong else 1.5))
            color = T.BG_TOP
        else:
            p.setBrush(qc(T.PANEL, 0.22))
            p.setPen(QPen(qc(T.CYAN, 0.2), 1))
            color = T.TEXT_DIM
        p.drawRoundedRect(rect, 8, 8)
        p.setFont(font(9, True, 0.9))
        p.setPen(qc(color))
        p.drawText(rect, Qt.AlignCenter, self.text)


class CriticalLamps(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.drop = Lamp("HEAD DROP")
        self.sleep = Lamp("SLEEP POSTURE")
        self.control = Lamp("NO CONTROL", strong=True)
        for w in (self.drop, self.sleep, self.control):
            lay.addWidget(w, 1)
        self.setFixedHeight(30)

    def update_state(self, s):
        self.drop.set_active(bool(s.head_drop or s.head_status == "HEAD_DROP"))
        self.sleep.set_active(bool(s.sleep_posture))
        self.control.set_active(bool(s.no_control))