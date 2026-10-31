"""Page Statistiques : trois onglets (aperçu, événements, historique) et export CSV / PDF."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout,
                               QWidget)

from .. import export as X
from .. import icons as I
from .. import theme as T
from ..state import UiState
from ..stats import fmt_mmss
from ..widgets.alert_pill import AlertPill
from ..widgets.fatigue_chart import FatigueChart
from ..widgets.gauges import ArcGauge, Card, LevelBars
from ..widgets.list_card import ListCard
from ..widgets.tables import PaintedTable
from ..widgets.timeline import LaneTimeline
from ..widgets.topbar import TopBar

EVENT_COLUMNS = [("ELAPSED", 1.0, Qt.AlignLeft, "strong"), ("CLOCK", 1.0, Qt.AlignLeft, "dim"),
                 ("EVENT", 3.0, Qt.AlignLeft, "text"), ("LEVEL", 1.0, Qt.AlignLeft, "pips"),
                 ("DURATION", 1.0, Qt.AlignRight, "dim")]
HISTORY_COLUMNS = [("DATE", 2.0, Qt.AlignLeft, "text"), ("DURATION", 1.2, Qt.AlignLeft, "dim"),
                   ("SCORE", 1.0, Qt.AlignLeft, "strong"), ("ATTENTIVE", 1.2, Qt.AlignLeft, "text"),
                   ("ALERTS N1 / N2 / N3", 2.0, Qt.AlignLeft, "text"), ("MICROSLEEPS", 1.2, Qt.AlignRight, "dim")]


class StatTile(Card):
    """Tuile compacte : titre, grande valeur, légende. Texte jamais sous 12 px."""

    def __init__(self, title: str, parent=None):
        super().__init__(title, radius=14, parent=parent)
        self.body.setSpacing(0)
        self.value = QLabel("00:00")
        self.value.setStyleSheet("font-size:26px;font-weight:700;")
        self.caption = QLabel(" ")
        self.caption.setObjectName("dim")
        self.caption.setStyleSheet("font-size:12px;")
        self.body.addWidget(self.value)
        self.body.addWidget(self.caption)
        self.body.addStretch(1)

    def set(self, value: str, caption: str = " "):
        if self.value.text() != value:
            self.value.setText(value)
        if self.caption.text() != caption:
            self.caption.setText(caption)


def episodes(n: int, seconds: float) -> str:
    return f"{n}  ·  {fmt_mmss(seconds)}"


class StatsPage(T.CockpitBackground):
    live_requested = Signal()

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self._last: UiState | None = None
        self._history: list[dict] = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)
        self.topbar = TopBar(with_back=True)
        self.topbar.back_clicked.connect(self.live_requested)
        outer.addWidget(self.topbar)

        header = QHBoxLayout()
        header.setSpacing(6)
        left = QHBoxLayout()
        left.setSpacing(6)
        self.tab_buttons = []
        group = QButtonGroup(self)
        for i, name in enumerate(("OVERVIEW", "EVENTS", "HISTORY")):
            b = QPushButton(name)
            b.setCheckable(True)
            b.setFixedHeight(32)
            b.setChecked(i == 0)
            group.addButton(b, i)
            left.addWidget(b)
            self.tab_buttons.append(b)
        group.idClicked.connect(self._set_tab)
        left.addStretch(1)
        left_w = QWidget()
        left_w.setLayout(left)

        self.pill = AlertPill(34, 14, 18, 0.8, halo=8)
        self.pill.setVisible(False)
        pill_holder = QWidget()
        pill_holder.setFixedHeight(50)
        phl = QHBoxLayout(pill_holder)
        phl.setContentsMargins(0, 0, 0, 0)
        phl.addWidget(self.pill, 0, Qt.AlignCenter)

        right = QHBoxLayout()
        right.setSpacing(6)
        self.export_msg = QLabel("")
        self.export_msg.setObjectName("dim")
        self.export_msg.setStyleSheet("font-size:11px;")
        self.csv_btn = QPushButton("CSV")
        self.pdf_btn = QPushButton("PDF")
        for b in (self.csv_btn, self.pdf_btn):
            b.setIcon(I.icon("download"))
            b.setIconSize(QSize(16, 16))
            b.setFixedHeight(32)
        self.csv_btn.clicked.connect(lambda: self._export("csv"))
        self.pdf_btn.clicked.connect(lambda: self._export("pdf"))
        right.addStretch(1)
        right.addWidget(self.export_msg)
        right.addWidget(self.csv_btn)
        right.addWidget(self.pdf_btn)
        right_w = QWidget()
        right_w.setLayout(right)

        header.addWidget(left_w, 1)
        header.addWidget(pill_holder, 2)
        header.addWidget(right_w, 1)
        outer.addLayout(header)

        self.pages = QStackedWidget()
        self.pages.setStyleSheet("QStackedWidget{background:transparent;}")
        self.pages.addWidget(self._build_overview())
        self.pages.addWidget(self._build_events())
        self.pages.addWidget(self._build_history())
        outer.addWidget(self.pages, 1)

        self._msg_timer = QTimer(self)
        self._msg_timer.setSingleShot(True)
        self._msg_timer.timeout.connect(lambda: self.export_msg.setText(""))

    def _build_overview(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        row1 = QHBoxLayout()
        row1.setSpacing(12)
        self.score = ArcGauge("/ 100")
        self.attentive = ArcGauge("attentive")
        c1, c2, c3 = Card("SESSION SCORE"), Card("ATTENTIVE %"), Card("ALERTS PER LEVEL")
        c1.body.addWidget(self.score)
        c2.body.addWidget(self.attentive)
        self.levels = LevelBars()
        c3.body.addWidget(self.levels)
        self.summary = ListCard("SESSION", [("driver", "Driver"), ("time", "Session time"), ("attention", "Avg attention"),
                                            ("perclos", "Avg PERCLOS"), ("fatigue", "Max fatigue")])
        for c in (c1, c2, c3, self.summary):
            row1.addWidget(c, 1)
        outer.addLayout(row1, 4)

        row2 = QHBoxLayout()
        row2.setSpacing(12)
        self.drowsy_card = ListCard("DROWSINESS", [("drowsy", "Drowsy time"), ("micro", "Microsleeps"),
                                                    ("yawn", "Yawns"), ("nods", "Head nods")])
        self.dist_card = ListCard("DISTRACTION  ·  COUNT  ·  TIME", [("phone", "Phone"), ("drink", "Drinking"),
                                                                    ("smoke", "Cigarette"), ("gaze", "Eyes off road"),
                                                                    ("total", "Total time")])
        self.control_card = ListCard("CONTROL", [("hands", "Hands off wheel"), ("down", "Head down"),
                                                  ("drops", "Head drops"), ("posture", "Sleep posture"),
                                                  ("nocontrol", "No control")])
        for c in (self.drowsy_card, self.dist_card, self.control_card):
            row2.addWidget(c, 1)
        outer.addLayout(row2, 4)

        row3 = QHBoxLayout()
        row3.setSpacing(12)
        ct, cf = Card("SESSION TIMELINE"), Card("FATIGUE")
        self.timeline, self.fatigue = LaneTimeline(), FatigueChart()
        ct.body.addWidget(self.timeline)
        cf.body.addWidget(self.fatigue)
        row3.addWidget(ct, 3)
        row3.addWidget(cf, 2)
        outer.addLayout(row3, 5)
        return page

    def _build_events(self) -> QWidget:
        card = Card("EVENT LOG  ·  NEWEST FIRST")
        self.events_table = PaintedTable(EVENT_COLUMNS, "No events yet")
        card.body.addWidget(self.events_table)
        return card

    def _build_history(self) -> QWidget:
        card = Card("SESSION HISTORY")
        self.history_label = QLabel("")
        self.history_label.setObjectName("dim")
        self.history_label.setStyleSheet("font-size:12px;")
        self.history_table = PaintedTable(HISTORY_COLUMNS, "No previous session for this driver")
        card.body.addWidget(self.history_label)
        card.body.addWidget(self.history_table, 1)
        return card

    def _set_tab(self, index: int):
        self.pages.setCurrentIndex(index)
        if self._last is not None:
            self._refresh_tab(self._last)

    def set_history(self, entries: list[dict]):
        self._history = entries
        if self._last is not None:
            self._refresh_history(self._last)

    def _export(self, kind: str):
        s = self._last
        if s is None or not s.stats:
            return
        X.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = s.stats["started_at"].replace(":", "").replace("-", "").replace(" ", "_")
        name = "".join(ch for ch in s.driver_name if ch.isalnum() or ch in "-_") or "Guest"
        default = str(X.REPORTS_DIR / f"DMS_{name}_{stamp}.{kind}")
        flt = "CSV (*.csv)" if kind == "csv" else "PDF (*.pdf)"
        path, _ = QFileDialog.getSaveFileName(self, "Export session", default, flt)
        if not path:
            return
        try:
            (X.export_csv if kind == "csv" else X.export_pdf)(path, s.driver_name, s.stats)
            self.export_msg.setText("Saved: " + path.replace("\\", "/").rsplit("/", 1)[-1])
        except OSError:
            self.export_msg.setText("Export failed")
        self._msg_timer.start(5000)

    def update_state(self, s: UiState):
        self._last = s
        self.topbar.update_state(s)
        if s.alert is not None:
            a = s.alert
            self.pill.set_max_width(int(self.width() * 0.4))
            self.pill.set_alert(a.message, a.level, a.no_control, a.blink_s)
            self.pill.setVisible(True)
        else:
            self.pill.setVisible(False)
        if s.stats:
            self._refresh_tab(s)

    def _refresh_tab(self, s: UiState):
        i = self.pages.currentIndex()
        if i == 0:
            self._refresh_overview(s)
        elif i == 1:
            self._refresh_events(s)
        else:
            self._refresh_history(s)

    def _refresh_overview(self, s: UiState):
        st = s.stats
        self.score.set_value(st["score"], f"{st['score']:.0f}")
        self.attentive.set_value(st["attentive_pct"], f"{st['attentive_pct']:.0f}%")
        self.levels.set_counts(st["alerts"])
        sm = self.summary
        sm.set("driver", s.driver_name)
        sm.set("time", fmt_mmss(st["duration_s"]))
        sm.set("attention", f"{st['attention_avg']:.0f}%")
        sm.set("perclos", f"{st['perclos_avg']:.1f}%")
        sm.set("fatigue", f"{st['fatigue_max']:.0f}")
        d = self.drowsy_card
        d.set("drowsy", fmt_mmss(st["drowsy_s"]))
        d.set("micro", str(st["microsleeps"]))
        d.set("yawn", str(st["yawns"]))
        d.set("nods", str(st["nods"]))
        c = self.dist_card
        c.set("phone", episodes(st["phone_events"], st["phone_s"]))
        c.set("drink", episodes(st["drink_events"], st["drink_s"]))
        c.set("smoke", episodes(st["smoke_events"], st["smoke_s"]))
        c.set("gaze", episodes(st["gaze_events"], st["gaze_s"]))
        c.set("total", fmt_mmss(st["distraction_s"]))
        k = self.control_card
        k.set("hands", episodes(st["hands_episodes"], st["hands_off_s"]))
        k.set("down", fmt_mmss(st["head_down_s"]))
        k.set("drops", str(st["head_drops"]))
        k.set("posture", str(st["sleep_postures"]))
        k.set("nocontrol", str(st["no_controls"]))
        self.timeline.set_lanes(st["lanes"])
        self.fatigue.set_values(st["fatigue_series"])

    def _refresh_events(self, s: UiState):
        rows = [(fmt_mmss(e["t"]), e["clock"], e["message"], e["level"], f"{e['dur']:.1f}s" if e["dur"] >= 0.1 else "-")
                for e in reversed(s.stats["events"])]
        self.events_table.set_rows(rows)

    def _refresh_history(self, s: UiState):
        st = s.stats
        if not st:
            return
        current_id = str(st["started_ts"])
        mine = [e for e in self._history if e.get("driver") == s.driver_name and e["id"] != current_id]
        rows = [(f"{st['started_at'][:16]}  (now)", fmt_mmss(st["duration_s"]), f"{st['score']:.0f}",
                 f"{st['attentive_pct']:.0f}%", " / ".join(str(st["alerts"][k]) for k in (1, 2, 3)), str(st["microsleeps"]))]
        for e in reversed(mine):
            a = e.get("alerts", {})
            rows.append((e["started"][:16], fmt_mmss(e["duration_s"]), f"{e['score']:.0f}", f"{e['attentive_pct']:.0f}%",
                         " / ".join(str(a.get(k, 0)) for k in ("1", "2", "3")), str(e.get("microsleeps", 0))))
        scores = [e["score"] for e in mine]
        avg = f"   ·   average score {sum(scores) / len(scores):.0f}" if scores else ""
        self.history_label.setText(f"Driver: {s.driver_name}   ·   {len(mine)} previous session(s){avg}")
        self.history_table.set_rows(rows)