"""Détections seules sur la webcam avant (plan 1.1) : cadre du visage, points des yeux, iris, bouche, boîtes YOLO.

Couleurs en bleu et blanc uniquement (la palette vaut aussi pour la vidéo). Le texte et les panneaux d'OpenCV
(main.py `_draw`) ne sont pas dessinés quand `monitor.ui_mode` est vrai.
"""
from __future__ import annotations

import cv2
import numpy as np

# BGR
CYAN = (255, 213, 56)
ICE = (255, 244, 232)
WHITE = (255, 255, 255)
BLUE = (255, 91, 30)
LIGHT_BLUE = (255, 160, 90)


def draw_front_detections(frame, m, alert_level: int = 0) -> None:
    """Dessine sur `frame` (BGR, taille d'origine) à partir de l'état du DriverMonitor `m`."""
    landmarks, px = m.last_landmarks, m.last_px
    if landmarks is not None and px is not None:
        from metrics import LEFT_EYE, LEFT_IRIS, MOUTH_OUTLINE, RIGHT_EYE, RIGHT_IRIS, iris_center   # noqa: WPS433
        h, w = frame.shape[:2]
        x0, y0 = int(px[:, 0].min()), int(px[:, 1].min())
        x1, y1 = int(px[:, 0].max()), int(px[:, 1].max())
        strong = alert_level >= 2
        cv2.rectangle(frame, (x0, y0), (x1, y1), WHITE if strong else CYAN, 3 if strong else 1, cv2.LINE_AA)
        for idx in LEFT_EYE + RIGHT_EYE:
            cv2.circle(frame, (int(px[idx, 0]), int(px[idx, 1])), 1, ICE, -1, cv2.LINE_AA)
        for iris in (LEFT_IRIS, RIGHT_IRIS):
            c = iris_center(landmarks, iris, w, h)
            cv2.circle(frame, (int(c[0]), int(c[1])), 3, LIGHT_BLUE, -1, cv2.LINE_AA)
        mx0 = int(min(px[i, 0] for i in MOUTH_OUTLINE)); mx1 = int(max(px[i, 0] for i in MOUTH_OUTLINE))
        my0 = int(min(px[i, 1] for i in MOUTH_OUTLINE)); my1 = int(max(px[i, 1] for i in MOUTH_OUTLINE))
        yawning = bool(getattr(m, "is_yawning", False))
        cv2.rectangle(frame, (mx0, my0), (mx1, my1), WHITE if yawning else CYAN, 2 if yawning else 1, cv2.LINE_AA)

    extra = getattr(m, "extra", None)
    if extra is not None:                                    # téléphone, boisson, cigarette : boîtes en bleu et blanc
        for box, label, conf, _color in extra.detections:
            x1, y1, x2, y2 = (int(v) for v in box)
            col = WHITE if "cig" in label.lower() or "phone" in label.lower() else LIGHT_BLUE
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def _hand_box(hand, iw: int, ih: int):
    """Cadre d'une main SANS dépendre de wheel.py (les versions du projet diffèrent) : boîte du détecteur si elle
    existe, sinon boîte autour des points, avec une petite marge."""
    box = getattr(hand, "box", None)
    if box is not None:
        x1, y1, x2, y2 = (float(v) for v in box)
    else:
        pts = np.asarray(hand.points, dtype=float)
        x1, y1 = pts[:, 0].min(), pts[:, 1].min()
        x2, y2 = pts[:, 0].max(), pts[:, 1].max()
    pad = max(6.0, 0.15 * max(x2 - x1, y2 - y1))
    return (int(max(0, x1 - pad)), int(max(0, y1 - pad)), int(min(iw - 1, x2 + pad)), int(min(ih - 1, y2 + pad)))


def draw_rear_detections(wheel, raw):
    """Zone du volant + mains sur une COPIE de l'image arrière, en bleu et blanc. En cas de problème de dessin on
    renvoie l'image brute : une erreur d'affichage ne doit jamais arrêter la détection."""
    try:
        view = raw.copy()
        ih, iw = view.shape[:2]
        th = max(2, iw // 320)
        off = (not wheel.on_wheel) and wheel.level >= 1
        cv2.polylines(view, [np.asarray(wheel.zone.polygon).astype(np.int32)], True, WHITE if off else CYAN, th, cv2.LINE_AA)
        for hand, on in zip(wheel.hands, wheel.flags):
            c = CYAN if on else WHITE
            try:
                x1, y1, x2, y2 = _hand_box(hand, iw, ih)
                cv2.rectangle(view, (x1, y1), (x2, y2), c, th + 1, cv2.LINE_AA)
                cv2.circle(view, (int(hand.palm_center[0]), int(hand.palm_center[1])), 3 * th, c, -1, cv2.LINE_AA)
            except Exception:
                continue
        return view
    except Exception as exc:
        print(f"[cockpit] rear overlay skipped: {exc}")
        return raw