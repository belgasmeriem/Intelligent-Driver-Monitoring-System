"""Thème bleu et blanc (plan, section 8) : palette, polices, feuille de style QSS, fond en dégradé.

Règle : AUCUNE couleur hors du bleu et du blanc (dégradés compris). Les niveaux d'alerte se lisent à la saturation du
bleu, à la bordure, au halo et au clignotement, jamais à la teinte seule. Les valeurs se règlent ici.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

# ----------------------------------------------------------------------------- palette
BG_TOP = "#020612"          # Bleu nuit très profond
BG_BOTTOM = "#061536"       # Bleu marine
PANEL = "#071A3E"           # Panneaux très sombres
CYAN = "#00E5FF"            # Cyan très lumineux (néon)
CYAN_SOFT = "#80F0FF"
BLUE_DEEP = "#0044FF"       
BLUE_BRIGHT = "#0088FF"
BLUE_NAVY = "#002288"
BLUE_ELEC = "#00A3FF"
BLUE_ELEC_END = "#0055FF"
ICE = "#FFFFFF"
WHITE = "#FFFFFF"
TEXT_DIM = "#8CA9D8"  

FONT_FAMILIES = ["Segoe UI", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]


def qc(hex_color: str, alpha: float = 1.0) -> QColor:
    c = QColor(hex_color)
    c.setAlphaF(max(0.0, min(1.0, alpha)))
    return c


def font(px: int, bold: bool = False, spacing: float = 0.0) -> QFont:
    f = QFont()
    f.setFamilies(FONT_FAMILIES)
    f.setPixelSize(int(px))
    f.setBold(bold)
    if spacing:
        f.setLetterSpacing(QFont.AbsoluteSpacing, spacing)
    return f


# ----------------------------------------------------------------------------- niveaux d'alerte (plan, tableau 6.2)
# gradient (haut, bas), bordure (couleur, épaisseur px), halo (couleur, rayon px)
LEVEL_STYLE = {
    0: {"grad": ("#0D2A66", "#0A1B3D"), "border": (CYAN, 1), "halo": None, "alpha": 0.80},
    1: {"grad": (BLUE_DEEP, "#1546C8"), "border": (CYAN, 2), "halo": None, "alpha": 0.95},
    2: {"grad": (BLUE_BRIGHT, BLUE_NAVY), "border": (CYAN_SOFT, 3), "halo": (CYAN, 14), "alpha": 0.97},
    3: {"grad": (BLUE_ELEC, BLUE_ELEC_END), "border": (WHITE, 3), "halo": (WHITE, 16), "alpha": 1.0},
    4: {"grad": (BLUE_ELEC, BLUE_ELEC_END), "border": (WHITE, 4), "halo": (WHITE, 24), "alpha": 1.0},   # NO CONTROL
}


def level_key(level: int, no_control: bool = False) -> int:
    return 4 if (level >= 3 and no_control) else max(0, min(3, level))


# ----------------------------------------------------------------------------- fond
BACKGROUND_IMAGE = Path(__file__).resolve().parent.parent / "assets" / "background.jpg"
# Voile du fond (réglable) : où la photo apparaît, de gauche (0) à droite (1), et sa force
BG_PHOTO_START = 0.15        # La photo reste invisible jusqu'à 15% de la largeur
BG_PHOTO_FULL = 0.75         # La photo est à 100% de sa force à 75% de la largeur
BG_PHOTO_OPACITY = 1.0       
BG_DARKEN = 0.05 


class CockpitBackground(QWidget):
    """Fond de l'application : bleu nuit très sombre à gauche, qui se fond progressivement vers la droite 
    dans la photo d'aurore boréale."""

    _source: QImage | None = None

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cache: QPixmap | None = None
        self._cache_size = None
        if CockpitBackground._source is None and BACKGROUND_IMAGE.is_file():
            CockpitBackground._source = QImage(str(BACKGROUND_IMAGE))

    def _build(self, w: int, h: int) -> QPixmap:
        pm = QPixmap(w, h)
        p = QPainter(pm)
        
        # 1. Fond de base (Bleu nuit à gauche)
        base = QLinearGradient(0, 0, w, 0)
        base.setColorAt(0.0, qc("#01040A"))  # Quasi noir
        base.setColorAt(0.4, qc("#041024"))  # Bleu très sombre
        base.setColorAt(1.0, qc("#0A2A66"))  # Bleu profond à droite
        p.fillRect(0, 0, w, h, base)
        
        src = CockpitBackground._source
        if src is not None and not src.isNull():
            # 2. On prépare la photo
            photo = QPixmap.fromImage(src.scaled(w, h, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))
            ph = QPixmap(w, h)
            ph.fill(Qt.transparent)
            q = QPainter(ph)
            q.drawPixmap((w - photo.width()) // 2, (h - photo.height()) // 2, photo)
            q.fillRect(0, 0, w, h, qc("#020816", BG_DARKEN))      
            
            # 3. Le masque de fondu (transparent à gauche -> opaque à droite)
            q.setCompositionMode(QPainter.CompositionMode_DestinationIn)
            fade = QLinearGradient(0, 0, w, 0) 
            
            # C'est ici qu'on joue sur la transition :
            fade.setColorAt(0.0, qc("#000000", 0.0))            # Invisible tout à gauche
            fade.setColorAt(BG_PHOTO_START, qc("#000000", 0.0)) # Toujours invisible
            fade.setColorAt(0.40, qc("#000000", 0.3))           # Commence à apparaître
            fade.setColorAt(0.60, qc("#000000", 0.7))           # Bien visible
            fade.setColorAt(BG_PHOTO_FULL, qc("#000000", 1.0))  # 100% visible
            fade.setColorAt(1.0, qc("#000000", 1.0))            # Reste visible tout à droite
            
            q.fillRect(0, 0, w, h, fade)
            q.end()
            
            # 4. On superpose la photo fondue au fond de base
            p.setOpacity(BG_PHOTO_OPACITY)
            p.drawPixmap(0, 0, ph)
            p.setOpacity(1.0)
            
        # 5. Léger voile sombre en haut et en bas pour les barres d'interface
        top = QLinearGradient(0, 0, 0, h)                       
        top.setColorAt(0.0, qc("#020816", 0.45))
        top.setColorAt(0.18, qc("#020816", 0.0))
        top.setColorAt(0.85, qc("#020816", 0.0))
        top.setColorAt(1.0, qc("#020816", 0.40))
        p.fillRect(0, 0, w, h, top)
        p.end()
        return pm

    def paintEvent(self, _e):
        size = (self.width(), self.height())
        if self._cache is None or self._cache_size != size:
            self._cache, self._cache_size = self._build(*size), size
        QPainter(self).drawPixmap(0, 0, self._cache)


def paint_panel(p: QPainter, rect: QRectF, radius: float = 14, border: str = CYAN, border_w: float = 1.0,
                alpha: float = 0.35) -> None: # alpha passé de 0.66 à 0.35
    """Carte : fond translucide (glassmorphism), bordure cyan fine."""
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setBrush(qc(PANEL, alpha))
    p.setPen(QPen(qc(border, 0.4), border_w)) # Bordure moins opaque
    p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)


# ----------------------------------------------------------------------------- QSS
def qss() -> str:
    return f"""
* {{ color: {WHITE}; font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, "DejaVu Sans"; }}
QMainWindow, QStackedWidget {{ background: {BG_TOP}; }}
QToolTip {{ background: {PANEL}; color: {WHITE}; border: 1px solid {CYAN}; padding: 4px; }}
QLabel {{ background: transparent; }}
QLabel#dim {{ color: {TEXT_DIM}; }}
QLabel#title {{ color: {CYAN}; font-size: 11px; font-weight: 700; letter-spacing: 2px; }}
QLabel#metricValue {{ color: {WHITE}; font-size: 14px; font-weight: 700; }}
QLabel#metricName {{ color: {TEXT_DIM}; font-size: 11px; letter-spacing: 1px; }}
QLabel#chip {{ background: rgba(0, 229, 255, 30); border: 1px solid rgba(0, 229, 255, 100); border-radius: 6px;
              padding: 4px 12px; font-size: 11px; font-weight: 600; letter-spacing: 1px; }}
QLabel#chipLost {{ background: rgba(255, 255, 255, 200); color: #020612; border: 1px solid {WHITE}; border-radius: 6px;
                  padding: 4px 12px; font-size: 11px; font-weight: 700; }}
QFrame#bar {{ background: rgba(6, 21, 54, 150); border: 1px solid rgba(0, 229, 255, 60); border-radius: 8px; }}
QPushButton {{ background: transparent; border: 1px solid {CYAN}; border-radius: 6px; padding: 0 16px; min-height: 34px;
              font-size: 11px; font-weight: 700; letter-spacing: 1px; }}
QPushButton:hover {{ background: rgba(0, 229, 255, 40); border-color: {WHITE}; }}
QPushButton:pressed {{ background: rgba(0, 229, 255, 80); }}
QPushButton:checked {{ background: {CYAN}; color: {BG_TOP}; border-color: {WHITE}; }}
QPushButton:disabled {{ background: transparent; color: {TEXT_DIM}; border-color: rgba(0, 229, 255, 40); }}
QPushButton#primary {{ min-width: 150px; border-radius: 6px; }}
QLineEdit {{ background: rgba(0, 0, 0, 150); border: 1px solid rgba(0, 229, 255, 100); border-radius: 6px;
            padding: 0 12px; min-height: 30px; font-size: 12px; }}
QLineEdit:focus {{ border-color: {CYAN}; }}
QDialog {{ background: {BG_TOP}; }}
QComboBox {{ background: rgba(0, 0, 0, 150); border: 1px solid rgba(0, 229, 255, 100); border-radius: 6px;
            padding: 0 12px; min-height: 30px; font-size: 12px; }}
QComboBox:hover, QComboBox:focus {{ border-color: {CYAN}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {CYAN}; outline: 0;
                              selection-background-color: rgba(0, 229, 255, 70); }}
"""