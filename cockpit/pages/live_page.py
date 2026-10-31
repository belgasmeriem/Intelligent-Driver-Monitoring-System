"""Page Live : barre du haut, colonne de gauche, pilule d'alerte AU-DESSUS des deux webcams, barre du bas (plan 2.1)."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from .. import theme as T
from ..state import UiState
from ..widgets.alert_pill import AlertPill

PILL_HALO = 16          # marge de halo de la pilule principale (px)
PILL_GAP = 8            # espace entre le bas de la pilule et le haut des webcams (px)
from ..widgets.bottom_bar import BottomBar
from ..widgets.camera_view import CameraView
from ..widgets.left_column import LeftColumn
from ..widgets.topbar import TopBar


class CameraZone(QWidget):
    """Les deux webcams côte à côte (arrière à gauche, petite ; avant à droite, grande) + la pilule d'alerte.

    La pilule est un enfant de cette zone, repositionné à chaque resizeEvent : centré au-dessus de l'ensemble des
    webcams, dans une bande réservée en haut (elle ne recouvre plus aucune webcam).
    """

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        lay_cfg, pill_cfg = cfg["layout"], cfg["pill"]
        m = CameraView.MARGIN
        self.top_margin = int(PILL_HALO + pill_cfg["height_px"] + PILL_GAP - m)     # bande réservée à la pilule
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, self.top_margin, 0, 0)
        lay.setSpacing(max(0, int(lay_cfg["camera_gap_px"]) - 2 * m))
        self.rear = CameraView("REAR / WHEEL", lay_cfg["camera_radius_px"], lay_cfg["video_fit"], lay_cfg["max_crop"])
        self.front = CameraView("FRONT / DRIVER", lay_cfg["camera_radius_px"], lay_cfg["video_fit"], lay_cfg["max_crop"])
        lay.addWidget(self.rear, int(lay_cfg["rear_stretch"]))
        lay.addWidget(self.front, int(lay_cfg["front_stretch"]))
        self.pill = AlertPill(pill_cfg["height_px"], pill_cfg["min_font_px"], pill_cfg["max_font_px"],
                              pill_cfg["max_width_ratio"], halo=PILL_HALO, parent=self)
        self.pill.set_alert("MONITORING", 0)
        self._ratio = pill_cfg["max_width_ratio"]
        self.pill.raise_()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.place_pill()

    def place_pill(self):
        m = CameraView.MARGIN
        frame_w = self.width() - 2 * m
        self.pill.set_max_width(int(frame_w * self._ratio))
        pw, ph = self.pill.width(), self.pill.height()
        cx = self.width() / 2
        self.pill.move(int(cx - pw / 2), 0)                 # tout en haut : le corps de la pilule finit PILL_GAP avant les webcams
        self.pill.raise_()


class LivePage(T.CockpitBackground):
    stats_requested = Signal()
    settings_requested = Signal()

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)
        self.topbar = TopBar(with_back=False)
        outer.addWidget(self.topbar)

        body = QHBoxLayout()
        body.setSpacing(16)
        self.left = LeftColumn(cfg["car"])
        self.left.setFixedWidth(360)  # largeur fixe pour la voiture 3D et les métriques
        
        separator = QWidget()
        separator.setFixedWidth(1)
        separator.setStyleSheet(f"background-color: {T.CYAN}; opacity: 0.2;")
        
        self.zone = CameraZone(cfg)
        body.addWidget(self.left)
        body.addWidget(separator)
        body.addWidget(self.zone, 1)
        outer.addLayout(body, 1)

        self.bottom = BottomBar()
        self.bottom.stats_clicked.connect(self.stats_requested)
        self.bottom.settings_clicked.connect(self.settings_requested)
        outer.addWidget(self.bottom)

    # ------------------------------------------------------------------ état -> écran
    def update_state(self, s: UiState):
        self.topbar.update_state(s)
        self.left.update_state(s)
        self.bottom.sync_sound(s.sound_enabled)

        key = T.level_key(s.level, bool(s.alert and s.alert.no_control))
        self.zone.rear.set_level(key)
        self.zone.front.set_level(key)

        # webcam avant
        if s.front_ok and s.front_frame is not None:
            self.zone.front.set_frame(s.front_frame, True)
        else:
            self.zone.front.set_frame(None, False)
            self.zone.front.set_placeholder(["NO SIGNAL", "FRONT CAMERA"])

        # webcam arrière : image, ou message clair (jamais de fausse alerte « mains »)
        self.zone.rear.setVisible(s.rear_visible)
        if s.rear_visible:
            if s.rear_ok and not s.rear_lost and s.rear_frame is not None:
                self.zone.rear.set_frame(s.rear_frame, True)
            else:
                self.zone.rear.set_frame(None, False)
                if s.rear_lost:
                    self.zone.rear.set_placeholder(["REAR CAM LOST"])
                elif s.rear_msg:
                    self.zone.rear.set_placeholder([t.strip().upper() for t in s.rear_msg.split("|")])
                else:
                    self.zone.rear.set_placeholder(["NO REAR CAMERA", "USE --REAR-CAMERA N"])

        # pilule
        if s.alert is not None:
            a = s.alert
            self.zone.pill.set_alert(a.message, a.level, a.no_control, a.blink_s)
        elif s.calibrating and s.calib_message:
            self.zone.pill.set_alert(s.calib_message, 0)
        else:
            self.zone.pill.set_alert("MONITORING", 0)
        self.zone.place_pill()