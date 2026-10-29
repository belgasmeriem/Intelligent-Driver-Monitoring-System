"""Page Statistiques : score et % attentif en jauges, alertes par niveau, tuiles, chronologie, courbe (plan 2.2, 7.6)."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .. import theme as T
from ..state import UiState
from ..stats import fmt_mmss
from ..widgets.alert_pill import AlertPill
from ..widgets.fatigue_chart import FatigueChart
from ..widgets.gauges import ArcGauge, Card, LevelBars
from ..widgets.timeline import Timeline
from ..widgets.topbar import TopBar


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


class StatsPage(T.CockpitBackground):
    live_requested = Signal()

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)
        self.topbar = TopBar(with_back=True)
        self.topbar.back_clicked.connect(self.live_requested)
        outer.addWidget(self.topbar)

        # rangée réservée à la petite pilule : elle existe toujours (pas de saut de mise en page) et reste vide sans alerte
        pill_cfg = cfg["pill"]
        self.pill_row = QWidget()
        self.pill_row.setFixedHeight(50)
        prl = QHBoxLayout(self.pill_row)
        prl.setContentsMargins(0, 0, 0, 0)
        self.pill = AlertPill(34, 14, 18, 0.8, halo=8)
        self.pill.setVisible(False)
        prl.addStretch(1)
        prl.addWidget(self.pill)
        prl.addStretch(1)
        outer.addWidget(self.pill_row)

        # rangée 1 : score, % attentif, alertes par niveau
        row1 = QHBoxLayout()
        row1.setSpacing(12)
        self.score = ArcGauge("/ 100")
        self.attentive = ArcGauge("attentive")
        c1, c2, c3 = Card("SESSION SCORE"), Card("ATTENTIVE %"), Card("ALERTS PER LEVEL")
        c1.body.addWidget(self.score)
        c2.body.addWidget(self.attentive)
        self.levels = LevelBars()
        c3.body.addWidget(self.levels)
        for c in (c1, c2, c3):
            row1.addWidget(c, 1)
        outer.addLayout(row1, 5)

        # rangées 2 et 3 : tuiles
        self.t = {k: StatTile(title) for k, title in [
            ("drowsy", "DROWSINESS"), ("micro", "MICROSLEEPS"), ("yawn", "YAWNS"), ("nods", "HEAD NODS"),
            ("down", "HEAD DOWN"), ("hands", "HANDS OFF WHEEL"), ("dist", "DISTRACTION"), ("time", "SESSION TIME")]}
        for keys in (("drowsy", "micro", "yawn", "nods"), ("down", "hands", "dist", "time")):
            row = QHBoxLayout()
            row.setSpacing(12)
            for k in keys:
                row.addWidget(self.t[k], 1)
            outer.addLayout(row, 2)

        # rangée 4 : chronologie et courbe de fatigue
        row4 = QHBoxLayout()
        row4.setSpacing(12)
        ct, cf = Card("SESSION TIMELINE"), Card("FATIGUE")
        self.timeline, self.fatigue = Timeline(), FatigueChart()
        ct.body.addWidget(self.timeline)
        cf.body.addWidget(self.fatigue)
        row4.addWidget(ct, 3)
        row4.addWidget(cf, 2)
        outer.addLayout(row4, 4)

    # ------------------------------------------------------------------ état -> écran
    def update_state(self, s: UiState):
        self.topbar.update_state(s)
        # petite pilule si une alerte est active (plan 7.6, proposition à valider)
        if s.alert is not None:
            a = s.alert
            self.pill.set_max_width(int(self.width() * 0.6))
            self.pill.set_alert(a.message, a.level, a.no_control, a.blink_s)
            self.pill.setVisible(True)
        else:
            self.pill.setVisible(False)

        st = s.stats
        if not st:
            return
        self.score.set_value(st["score"], f"{st['score']:.0f}")
        self.attentive.set_value(st["attentive_pct"], f"{st['attentive_pct']:.0f}%")
        self.levels.set_counts(st["alerts"])
        t = self.t
        t["drowsy"].set(fmt_mmss(st["drowsy_s"]), "eyes closed / asleep")
        t["micro"].set(str(st["microsleeps"]), "eyes closed > 3 s")
        t["yawn"].set(str(st["yawns"]), "since start")
        t["nods"].set(str(st["nods"]), "since start")
        t["down"].set(fmt_mmss(st["head_down_s"]), "head down / drop")
        n = st["hands_episodes"]
        t["hands"].set(fmt_mmss(st["hands_off_s"]), f"{n} episode" + ("" if n == 1 else "s"))
        t["dist"].set(fmt_mmss(st["distraction_s"]), "phone, gaze, drink, cigarette")
        nf = st["no_face_s"]
        t["time"].set(fmt_mmss(st["duration_s"]), f"no face: {fmt_mmss(nf)}" if nf >= 1 else "evaluated time")
        self.timeline.set_levels(st["timeline"])
        self.fatigue.set_values(st["fatigue_series"])
