from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from .gauges import Card


class ListCard(Card):
    def __init__(self, title: str, rows: list[tuple[str, str]], parent=None):
        super().__init__(title, radius=14, parent=parent)
        self.body.setSpacing(0)
        self._values: dict[str, QLabel] = {}
        for key, name in rows:
            row = QWidget()
            lay = QHBoxLayout(row)
            lay.setContentsMargins(0, 2, 0, 2)
            n = QLabel(name)
            n.setObjectName("dim")
            n.setStyleSheet("font-size:12px;")
            v = QLabel("--")
            v.setStyleSheet("font-size:13px;font-weight:700;")
            v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            lay.addWidget(n, 1)
            lay.addWidget(v, 0)
            self.body.addWidget(row)
            self._values[key] = v
        self.body.addStretch(1)

    def set(self, key: str, text: str):
        lab = self._values[key]
        if lab.text() != text:
            lab.setText(text)