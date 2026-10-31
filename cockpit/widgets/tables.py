from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QFrame, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from .. import theme as T
from ..theme import font, qc

SCROLL_QSS = ("QScrollArea{background:transparent;border:none;}"
              "QScrollArea>QWidget>QWidget{background:transparent;}"
              "QScrollBar:vertical{width:5px;background:transparent;}"
              "QScrollBar::handle:vertical{background:#38D5FF;border-radius:2px;}"
              "QScrollBar::add-line,QScrollBar::sub-line{height:0;}")


def column_edges(columns: list, width: float) -> list[float]:
    total = sum(c[1] for c in columns)
    edges, x = [], 0.0
    for c in columns:
        edges.append(x)
        x += width * c[1] / total
    edges.append(width)
    return edges


class _Header(QWidget):
    def __init__(self, columns: list, parent=None):
        super().__init__(parent)
        self.columns = columns
        self.setFixedHeight(24)

    def paintEvent(self, _e):
        p = QPainter(self)
        edges = column_edges(self.columns, self.width())
        p.setFont(font(10, True, 1.2))
        p.setPen(qc(T.CYAN))
        for i, c in enumerate(self.columns):
            p.drawText(QRectF(edges[i] + 8, 0, edges[i + 1] - edges[i] - 12, self.height()),
                       Qt.AlignVCenter | c[2], c[0])
        p.setPen(qc(T.CYAN, 0.35))
        p.drawLine(0, self.height() - 1, self.width(), self.height() - 1)


class _Body(QWidget):
    ROW_H = 28

    def __init__(self, columns: list, empty_text: str, parent=None):
        super().__init__(parent)
        self.columns, self.rows, self.empty_text = columns, [], empty_text
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_rows(self, rows: list):
        self.rows = rows
        self.setFixedHeight(max(1, len(rows) * self.ROW_H))
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        edges = column_edges(self.columns, self.width())
        first = max(0, e.rect().top() // self.ROW_H)
        last = min(len(self.rows), e.rect().bottom() // self.ROW_H + 1)
        for r in range(first, last):
            y = r * self.ROW_H
            if r % 2 == 0:
                p.setPen(Qt.NoPen)
                p.setBrush(qc(T.CYAN, 0.05))
                p.drawRect(QRectF(0, y, self.width(), self.ROW_H))
            for i, c in enumerate(self.columns):
                value = self.rows[r][i]
                rect = QRectF(edges[i] + 8, y, edges[i + 1] - edges[i] - 12, self.ROW_H)
                if c[3] == "pips":
                    self._pips(p, rect, int(value))
                    continue
                p.setFont(font(12, c[3] == "strong"))
                p.setPen(qc(T.TEXT_DIM if c[3] == "dim" else T.WHITE))
                text = p.fontMetrics().elidedText(str(value), Qt.ElideRight, int(rect.width()))
                p.drawText(rect, Qt.AlignVCenter | c[2], text)

    def _pips(self, p: QPainter, rect: QRectF, level: int):
        p.setPen(Qt.NoPen)
        cols = {1: T.BLUE_BRIGHT, 2: T.CYAN, 3: T.WHITE}
        for k in range(3):
            p.setBrush(qc(cols[min(3, max(1, level))]) if k < level else qc(T.CYAN, 0.15))
            p.drawRoundedRect(QRectF(rect.x() + k * 13, rect.center().y() - 4, 10, 8), 2, 2)


class PaintedTable(QWidget):
    def __init__(self, columns: list, empty_text: str = "Nothing to show yet", parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = _Header(columns)
        self.body = _Body(columns, empty_text)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.viewport().setAutoFillBackground(False)
        self.scroll.setStyleSheet(SCROLL_QSS)
        self.scroll.setWidget(self.body)
        lay.addWidget(self.header)
        lay.addWidget(self.scroll, 1)
        self.empty = QLabel(empty_text, self.scroll.viewport())
        self.empty.setObjectName("dim")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setStyleSheet("font-size:13px;")

    def set_rows(self, rows: list):
        old = len(self.body.rows)
        bar = self.scroll.verticalScrollBar()
        keep = bar.value()
        self.body.set_rows(rows)
        if keep > 0 and len(rows) > old:
            bar.setValue(keep + (len(rows) - old) * _Body.ROW_H)
        self.empty.setGeometry(self.scroll.viewport().rect())
        self.empty.setVisible(not rows)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.empty.setGeometry(self.scroll.viewport().rect())