"""Zone du volant : polygone dessiné à la souris, sauvegardé dans profiles/wheel_zone.json.

Géométrie en numpy pur. OpenCV n'est utilisé que pour l'écran de calibration interactif.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _inside(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vrai pour les points à l'intérieur du polygone (parité des croisements)."""
    x, y = pts[:, 0], pts[:, 1]
    xi, yi = poly[:, 0], poly[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    dy = np.where(yj - yi == 0, 1e-12, yj - yi)
    crosses = (yi[None, :] > y[:, None]) != (yj[None, :] > y[:, None])
    x_cut = (xj - xi)[None, :] * (y[:, None] - yi[None, :]) / dy[None, :] + xi[None, :]
    return ((crosses & (x[:, None] < x_cut)).sum(axis=1) % 2) == 1


def _distance_to_boundary(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance de chaque point au contour du polygone."""
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(pts[:, None, :] - proj, axis=-1).min(axis=1)


@dataclass
class WheelZone:
    polygon: np.ndarray                 # (N, 2) en pixels, N >= 3
    image_size: tuple[int, int]         # (largeur, hauteur) de l'image de calibration

    def __post_init__(self):
        self.polygon = np.asarray(self.polygon, dtype=float).reshape(-1, 2)
        if len(self.polygon) < 3:
            raise ValueError("La zone du volant demande au moins 3 points.")

    def signed_distance(self, points) -> np.ndarray:
        """Positive à l'intérieur, négative à l'extérieur (en pixels)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        d = _distance_to_boundary(pts, self.polygon)
        return np.where(_inside(pts, self.polygon), d, -d)

    def contains_many(self, points, margin_px: float = 0.0) -> np.ndarray:
        """Vrai pour les points dans la zone, ou à moins de margin_px de son contour."""
        return self.signed_distance(points) >= -float(margin_px)

    def contains(self, point, margin_px: float = 0.0) -> bool:
        return bool(self.contains_many(np.asarray(point, dtype=float).reshape(1, 2), margin_px)[0])

    def scaled(self, width: int, height: int) -> WheelZone:
        """Même zone pour une image d'une autre taille."""
        sx, sy = width / self.image_size[0], height / self.image_size[1]
        return WheelZone(self.polygon * np.array([sx, sy]), (int(width), int(height)))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"polygon": self.polygon.tolist(),
                                 "image_size": list(self.image_size)}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> WheelZone:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(d["polygon"], dtype=float), tuple(d["image_size"]))


def _ccw(a, b, c) -> float:
    return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(p1, p2, p3, p4) -> bool:
    d1, d2 = _ccw(p3, p4, p1), _ccw(p3, p4, p2)
    d3, d4 = _ccw(p1, p2, p3), _ccw(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def is_self_intersecting(points) -> bool:
    """Vrai si le polygone fermé se croise lui-même (ex. 4 points cliqués en « Z » : un noeud papillon)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    n = len(pts)
    if n < 4:
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):      # côtés voisins : ils se touchent par construction
                continue
            if _segments_cross(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                return True
    return False


def order_by_angle(points) -> np.ndarray:
    """Réordonne les points autour de leur centre pour obtenir un contour qui ne se croise pas."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    c = pts.mean(axis=0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]


def _dashed_line(img, p1, p2, color, thickness=1, dash=10):
    import cv2

    p1, p2 = np.array(p1, dtype=float), np.array(p2, dtype=float)
    length = float(np.linalg.norm(p2 - p1))
    if length < 1:
        return
    n = int(length // dash)
    for k in range(0, n, 2):
        a = p1 + (p2 - p1) * (k * dash / length)
        b = p1 + (p2 - p1) * (min((k + 1) * dash, length) / length)
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), color, thickness)


def calibrate_interactively(frame_bgr: np.ndarray, window: str = "Zone du volant") -> WheelZone | None:
    """Dessin du contour du volant, point par point.

    Clic gauche : ajoute un point, relié au point précédent (le trait suit la souris avant le clic).
    Retour arriere ou clic droit : annule le dernier point.   o : reordonner les points automatiquement.
    Entree : valider (3 points ou plus, contour sans croisement).   Echap : quitter.
    Cliquez les points DANS L'ORDRE du contour (tour du volant), sans zigzag.
    """
    import cv2

    h, w = frame_bgr.shape[:2]
    clicks: list[tuple[int, int]] = []
    mouse: list = [None]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and clicks:
            clicks.pop()
        elif event == cv2.EVENT_MOUSEMOVE:
            mouse[0] = (x, y)

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    zone, message, last_n = None, "", 0
    while True:
        view = frame_bgr.copy()
        n = len(clicks)
        if n != last_n:                                         # nouveau clic ou annulation : efface l'ancien message
            message, last_n = "", n
        crossing = is_self_intersecting(clicks)
        if n >= 3:                                              # remplissage léger de la zone
            overlay = view.copy()
            cv2.fillPoly(overlay, [np.array(clicks, dtype=np.int32)], (0, 80, 255) if crossing else (0, 200, 0))
            view = cv2.addWeighted(overlay, 0.25, view, 0.75, 0)
        if n >= 2:                                              # chaque point est relié au précédent
            cv2.polylines(view, [np.array(clicks, dtype=np.int32)], False, (0, 255, 0), 2)
        if n >= 1 and mouse[0] is not None:                     # trait élastique : dernier point -> souris
            cv2.line(view, clicks[-1], mouse[0], (0, 255, 255), 1)
        if n >= 3:                                              # fermeture : dernier point -> premier (pointillés)
            _dashed_line(view, clicks[-1], clicks[0], (0, 165, 255), 2)
        for i, c in enumerate(clicks, 1):
            cv2.circle(view, c, 5, (0, 0, 255), -1)
            cv2.putText(view, str(i), (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.rectangle(view, (0, 0), (w, 52), (30, 30, 30), -1)
        cv2.putText(view, "Clic : ajouter un point (dans l'ordre du contour)   |   Retour ou clic droit : annuler",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(view, "Entree : valider   |   o : reordonner   |   Echap : quitter",
                    (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if crossing:
            message = "Les traits se croisent : appuyez sur o (reordonner) ou Retour"
        elif message.startswith("Les traits"):
            message = ""
        status = message or f"{n} point(s)" + ("  |  Entree pour valider" if n >= 3 else "  |  il en faut 3 au moins")
        cv2.putText(view, status, (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 120, 255) if crossing else (0, 255, 255), 2)
        cv2.imshow(window, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        if key == 8 and clicks:
            clicks.pop()
        elif key == ord("o") and n >= 3:
            clicks[:] = [(int(x), int(y)) for x, y in order_by_angle(clicks)]
            message = "Points reordonnes autour du centre"
        elif key in (13, 10) and n >= 3:
            if crossing:
                message = "Validation impossible : les traits se croisent (o ou Retour)"
            else:
                zone = WheelZone(np.array(clicks, dtype=float), (w, h))
                break
    cv2.destroyWindow(window)
    return zone
