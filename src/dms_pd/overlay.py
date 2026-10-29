"""Affichage OpenCV. Formes dessinées AVANT le miroir, texte APRÈS (sinon il serait inversé)."""
import unicodedata

import cv2

COL = {"phone": (0, 140, 255), "container": (255, 120, 0), "hand": (0, 200, 0),
       "ok": (0, 200, 0), "l1": (0, 220, 255), "l2": (0, 100, 255), "text": (255, 255, 255)}


def ascii_text(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


def draw_shapes(img, res):
    for d in res.detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        col = COL[d.kind]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"{d.label} {d.conf:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    for h in res.hands:
        x1, y1, x2, y2 = (int(v) for v in h.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), COL["hand"], 1)
        cv2.circle(img, (int(h.palm[0]), int(h.palm[1])), 5, COL["hand"], -1)
    f = res.face
    if f.found:
        cv2.circle(img, (int(f.mouth[0]), int(f.mouth[1])), 5, (255, 0, 255), -1)
        for ear in (f.ear_a, f.ear_b):
            cv2.circle(img, (int(ear[0]), int(ear[1])), 5, (255, 255, 0), -1)
        x1, y1, x2, y2 = (int(v) for v in f.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 1)


def _bar(img, x, y, w, h, v, col):
    cv2.rectangle(img, (x, y), (x + w, y + h), (80, 80, 80), 1)
    cv2.rectangle(img, (x, y), (x + int(w * max(0.0, min(1.0, v))), y + h), col, -1)


def draw_hud(img, res, fps=0.0, debug=False):
    h, w = img.shape[:2]
    p, d = res.phone, res.drink
    level = max(p.level, d.level)
    if level >= 1:
        col = COL["l2"] if level >= 2 else COL["l1"]
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), col, 6)
        banner = " | ".join(ascii_text(m) for m in (p.message, d.message) if m)
        cv2.rectangle(img, (0, h - 40), (w, h), col, -1)
        cv2.putText(img, f"ALERTE niveau {level}: {banner}", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)

    y = 22
    for name, st in (("Telephone", p), ("Boisson", d)):
        c = COL["l2"] if st.level >= 2 else (COL["l1"] if st.level == 1 else COL["ok"])
        cv2.putText(img, f"{name}: score {st.score:.2f} conf {st.confidence:.2f}"
                         f"{'  ACTIF' if st.active else ''}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)
        _bar(img, 10, y + 5, 150, 6, st.score, c)
        y += 26
    sub = f" ({p.subtype})" if p.subtype else ""
    cv2.putText(img, f"phone{sub} {p.duration:.1f}s | boissons/60s: {d.count_window}", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL["text"], 1, cv2.LINE_AA)
    y += 22
    if res.quality["reasons"]:
        cv2.putText(img, ascii_text("Qualite: " + ", ".join(res.quality["reasons"])), (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
        y += 22
    if res.calib_msg:
        cv2.rectangle(img, (0, h // 2 - 30), (w, h // 2 + 20), (0, 0, 0), -1)
        cv2.putText(img, res.calib_msg, (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2, cv2.LINE_AA)
        _bar(img, 10, h // 2 + 8, w - 20, 6, res.calib_progress, (0, 255, 255))
    if debug:
        pd = "--" if res.pitch_down is None else f"{res.pitch_down:+.0f}"
        yr = "--" if res.yaw_rel is None else f"{res.yaw_rel:+.0f}"
        yb = h - 50 if level == 0 else h - 55
        cv2.putText(img, f"FPS {fps:.0f} | pitch_bas {pd} | yaw {yr} | jaw {res.face.jaw_open:.2f}",
                    (10, yb), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL["text"], 1, cv2.LINE_AA)
        ok = lambda b: "OUI" if b else "non"
        cv2.putText(img, f"Boisson: recipients={d.n_containers} pres_bouche={ok(d.near)} "
                         f"main={ok(d.hand_ok)} tete_arriere={ok(d.head_back)}",
                    (10, yb - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
