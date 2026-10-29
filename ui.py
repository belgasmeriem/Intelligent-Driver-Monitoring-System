"""Éléments d'interface, dans le style du projet d'origine :
panneaux noirs translucides, texte Hershey Simplex, barres fines, couleurs vert / orange / rouge.
(Les couleurs sont en BGR, comme partout dans OpenCV.)
"""
from __future__ import annotations

import math

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX

WHITE = (255, 255, 255)
GREY = (200, 200, 200)
GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
BLACK = (0, 0, 0)


# ----------------------------------------------------------------------------- briques de base
def draw_progress_bar(img, x, y, w, h, progress, bg_color=(50, 50, 50), fill_color=GREEN, text=""):
    cv2.rectangle(img, (x, y), (x + w, y + h), bg_color, -1)
    fill_w = int(w * max(0.0, min(1.0, progress)))
    cv2.rectangle(img, (x, y), (x + fill_w, y + h), fill_color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 1)
    if text:
        cv2.putText(img, text, (x + 5, y + h - 5), FONT, 0.4, WHITE, 1)


def draw_transparent_panel(img, x, y, w, h, color, alpha=0.5):
    """Rectangle translucide. Ne traite que la zone concernée (plus rapide que de copier l'image)."""
    ih, iw = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(iw, x + w), min(ih, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    overlay = roi.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)


def text_width(text, scale, thickness=1) -> int:
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def put_text_centered(img, text, cx, y, scale, color, thickness=1):
    cv2.putText(img, text, (int(cx - text_width(text, scale, thickness) / 2), int(y)), FONT, scale, color, thickness)


def pulse(t: float, hz: float = 2.0, lo: float = 0.0, hi: float = 1.0) -> float:
    """Valeur qui oscille entre lo et hi, hz fois par seconde."""
    return lo + (hi - lo) * 0.5 * (1.0 + math.sin(2 * math.pi * hz * t))


# ----------------------------------------------------------------------------- éléments ADAS
def draw_alert_border(img, color, intensity: float, thickness: int = 14):
    """Cadre rouge (ou orange) qui pulse sur les bords de l'image pendant une alerte critique."""
    h, w = img.shape[:2]
    a = max(0.0, min(1.0, intensity))
    draw_transparent_panel(img, 0, 0, w, thickness, color, a)
    draw_transparent_panel(img, 0, h - thickness, w, thickness, color, a)
    draw_transparent_panel(img, 0, thickness, thickness, h - 2 * thickness, color, a)
    draw_transparent_panel(img, w - thickness, thickness, thickness, h - 2 * thickness, color, a)


def draw_banner(img, title, subtitle, color, y, alpha=0.65, title_scale=0.95):
    """Bandeau d'alerte centré : fond translucide coloré, titre blanc, sous-titre gris."""
    h, w = img.shape[:2]
    bw = max(text_width(title, title_scale, 2), text_width(subtitle, 0.55, 1)) + 70
    bh = 78 if subtitle else 56
    x = (w - bw) // 2
    draw_transparent_panel(img, x, y, bw, bh, color, alpha)
    cv2.rectangle(img, (x, y), (x + bw, y + bh), WHITE, 1)
    put_text_centered(img, title, w / 2, y + 38, title_scale, WHITE, 2)
    if subtitle:
        put_text_centered(img, subtitle, w / 2, y + 63, 0.55, (235, 235, 235), 1)


def draw_pitch_gauge(img, x, top, height, pitch_rel, down_threshold, status_color, active=True, range_deg=40.0):
    """Jauge verticale de l'inclinaison de la tête, relative à la position neutre.

    Haut = tête relevée, milieu = position neutre calibrée, bas = tête baissée.
    La zone rouge commence au seuil de « tête baissée » (15° par défaut).
    """
    pw, ph = 90, height + 62
    draw_transparent_panel(img, x, top, pw, ph, BLACK, 0.6)
    cv2.putText(img, "PITCH", (x + 17, top + 22), FONT, 0.55, WHITE, 2)
    gx, gy, gw, gh = x + 32, top + 36, 26, height
    mid = gy + gh / 2.0

    def y_of(deg: float) -> int:
        deg = max(-range_deg, min(range_deg, deg))
        return int(mid + (deg / range_deg) * (gh / 2.0))

    cv2.rectangle(img, (gx, gy), (gx + gw, gy + gh), (50, 50, 50), -1)
    cv2.rectangle(img, (gx, gy), (gx + gw, y_of(-down_threshold)), (0, 120, 200), -1)        # relevée : orange sombre
    cv2.rectangle(img, (gx, y_of(-down_threshold)), (gx + gw, y_of(down_threshold)), (0, 150, 0), -1)  # zone sûre
    cv2.rectangle(img, (gx, y_of(down_threshold)), (gx + gw, gy + gh), (0, 0, 190), -1)       # tête baissée : rouge
    cv2.rectangle(img, (gx, gy), (gx + gw, gy + gh), WHITE, 1)
    cv2.line(img, (gx - 6, int(mid)), (gx + gw + 6, int(mid)), WHITE, 1)                      # neutre
    cv2.putText(img, "UP", (x + 3, gy + 10), FONT, 0.35, GREY, 1)
    cv2.putText(img, "DN", (x + 3, gy + gh - 2), FONT, 0.35, GREY, 1)
    if active and pitch_rel is not None:
        py = y_of(pitch_rel)
        tri = [(gx - 9, py - 7), (gx - 9, py + 7), (gx + 1, py)]
        cv2.fillPoly(img, [np.array(tri, dtype="int32")], status_color)
        cv2.line(img, (gx, py), (gx + gw, py), status_color, 2)
        cv2.putText(img, f"{pitch_rel:+.0f}", (x + 26, gy + gh + 22), FONT, 0.55, status_color, 2)
    else:
        cv2.putText(img, "--", (x + 33, gy + gh + 22), FONT, 0.55, GREY, 1)


def draw_nod_dots(img, x, y, count, needed, color=ORANGE):
    """Petits ronds : un rond plein par hochement détecté dans les 60 dernières secondes."""
    for i in range(max(needed, count)):
        c = (x + i * 20, y)
        if i < count:
            cv2.circle(img, c, 6, color, -1)
        cv2.circle(img, c, 6, WHITE, 1)


def draw_event_feed(img, x, y, w, events):
    """Mini journal des derniers événements (heure depuis le lancement + libellé)."""
    h = 28 + 22 * 4
    draw_transparent_panel(img, x, y, w, h, BLACK, 0.6)
    cv2.putText(img, "EVENTS", (x + 10, y + 20), FONT, 0.55, WHITE, 2)
    if not events:
        cv2.putText(img, "no event yet", (x + 10, y + 46), FONT, 0.45, (130, 130, 130), 1)
        return
    for i, (stamp, label, color) in enumerate(list(events)[-4:][::-1]):
        yy = y + 46 + 22 * i
        cv2.putText(img, stamp, (x + 10, yy), FONT, 0.45, (150, 150, 150), 1)
        cv2.putText(img, label, (x + 72, yy), FONT, 0.45, color, 1)


def draw_calibration(img, progress, face_ok):
    h, w = img.shape[:2]
    pw, ph = 460, 120
    x, y = (w - pw) // 2, int(h * 0.12)
    draw_transparent_panel(img, x, y, pw, ph, BLACK, 0.7)
    cv2.rectangle(img, (x, y), (x + pw, y + ph), WHITE, 1)
    put_text_centered(img, "CALIBRATION", w / 2, y + 32, 0.85, WHITE, 2)
    msg = "Look straight ahead, head upright" if face_ok else "No face detected - face the camera"
    put_text_centered(img, msg, w / 2, y + 60, 0.55, GREY if face_ok else ORANGE, 1)
    draw_progress_bar(img, x + 30, y + 78, pw - 60, 18, progress, fill_color=CYAN, text=f"{int(progress * 100)}%")
    put_text_centered(img, "(R = recalibrate at any time)", w / 2, y + 112, 0.4, (150, 150, 150), 1)


# ----------------------------------------------------------------------------- caméra arrière (incrustation)
def draw_pip(img, view, x, y, w, h, color, title, status, status_color=WHITE):
    """Petite fenêtre « caméra arrière » collée sur l'image principale.

    view : image BGR de la caméra arrière (déjà annotée) ou None. Bord coloré selon l'état des mains,
    bandeau titre en haut, ligne d'état en bas, même style translucide que les autres panneaux.
    """
    ih, iw = img.shape[:2]
    x, y = max(0, min(x, iw - w)), max(0, min(y, ih - h))
    if view is None:
        img[y:y + h, x:x + w] = (35, 35, 35)
    else:
        img[y:y + h, x:x + w] = cv2.resize(view, (w, h), interpolation=cv2.INTER_AREA)
    draw_transparent_panel(img, x, y, w, 20, BLACK, 0.65)
    cv2.putText(img, title, (x + 6, y + 14), FONT, 0.42, WHITE, 1)
    draw_transparent_panel(img, x, y + h - 24, w, 24, BLACK, 0.65)
    cv2.putText(img, status, (x + 6, y + h - 8), FONT, 0.5, status_color, 1)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
    return x, y, w, h


def draw_pip_message(img, x, y, w, h, lines, color=GREY):
    """Texte centré dans l'incrustation quand il n'y a pas d'image arrière."""
    for i, line in enumerate(lines):
        put_text_centered(img, line, x + w / 2, y + h / 2 + 8 + 22 * (i - (len(lines) - 1) / 2), 0.5, color, 1)
