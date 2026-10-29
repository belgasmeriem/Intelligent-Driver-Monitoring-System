"""Démo de l'axe mains hors du volant, avec une webcam ou une vidéo.

    python scripts/hands_off_demo.py --source 0                # webcam
    python scripts/hands_off_demo.py --source video.mp4 --save sortie.mp4
    python scripts/hands_off_demo.py --calibrate               # redessiner la zone du volant
    python scripts/hands_off_demo.py --source 1 --no-dshow     # sans DirectShow si l'image reste noire
    python scripts/hands_off_demo.py --detector yolo           # détecteur entraîné (voir training/)

Au premier lancement (ou avec --calibrate), cliquez les points du contour du volant, dans l'ordre, puis Entrée.
Touches : q ou Echap = quitter, c = redessiner la zone, espace = pause.
À l'écran : « MAINS SUR LE VOLANT » tant qu'une main est sur le volant ; la durée « hors volant » n'apparaît que
lorsque les mains ont quitté le volant. Les alertes sont aussi écrites dans le terminal et dans reports/alerts.log.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dms.axes.registry import load_axes
from dms.calibration.wheel_zone import WheelZone, calibrate_interactively
from dms.core.config import load
from dms.events.distraction.hands_off.detector import HandsOffDetector
from dms.events.distraction.hands_off.signals import WheelContactTracker
from dms.events.distraction.hands_off.status import AlertLog, hud_status

COLORS = {"ok": (0, 200, 0), "off": (0, 215, 255), "niveau_1": (0, 215, 255),
          "niveau_2": (0, 140, 255), "niveau_3": (0, 0, 255)}
ALERT_LOG_FILE = ROOT / "reports" / "alerts.log"


def build_detector(cfg: dict, backend: str):
    if backend == "yolo":
        from dms.perception.hands_yolo import YoloHands
        return YoloHands(**cfg["detection"]["yolo"])
    from dms.perception.hands import MediaPipeHands
    return MediaPipeHands(**cfg["detection"]["mediapipe"])


def axis_messages() -> dict[int, str]:
    try:
        axis = next(a for a in load_axes() if a.code == "hands_off")
        return {n: axis.message(n) for n in (1, 2, 3)}
    except (StopIteration, KeyError, OSError, ValueError):
        return {1: "Remets les mains sur le volant", 2: "Reprends le volant !", 3: "Reprends le volant maintenant !"}


def beep(level: int) -> None:
    try:
        import winsound
        winsound.Beep(800 + 200 * level, 150)
    except ImportError:
        print("\a", end="", flush=True)


def draw_hud(frame, zone, hands, flags, key, text, fps):
    color = COLORS[key]
    cv2.polylines(frame, [zone.polygon.astype(np.int32)], True, color, 2)
    for hand, on in zip(hands, flags):
        c = (0, 200, 0) if on else (0, 120, 255)
        if hand.box is not None:
            x1, y1, x2, y2 = (int(v) for v in hand.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        else:
            for p in hand.points:
                cv2.circle(frame, (int(p[0]), int(p[1])), 2, c, -1)
        cv2.circle(frame, (int(hand.palm_center[0]), int(hand.palm_center[1])), 7, c, -1)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (30, 30, 30), -1)
    cv2.putText(frame, f"Mains vues: {len(hands)}   sur le volant: {sum(flags)}   FPS: {fps:.0f}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(frame, text, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame


def write_log(line: str) -> None:
    ALERT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with ALERT_LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d')} {line}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default="0", help="numéro de caméra ou chemin d'une vidéo")
    ap.add_argument("--detector", choices=("mediapipe", "yolo"), default=None)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--zone", default=None, help="fichier de zone (défaut : config/hands_off.yaml)")
    ap.add_argument("--save", default=None, help="enregistre la vidéo annotée")
    ap.add_argument("--mute", action="store_true", help="pas de bip")
    ap.add_argument("--no-dshow", action="store_true", help="n'utilise pas DirectShow (Windows) si l'image reste noire")
    args = ap.parse_args()

    cfg = load("hands_off")
    backend = args.detector or cfg["detection"]["backend"]
    zone_path = Path(args.zone or cfg["zone"]["file"])
    zone_path = zone_path if zone_path.is_absolute() else ROOT / zone_path
    min_hands_on = cfg["contact"]["min_hands_on"]

    is_cam = args.source.isdigit()
    if is_cam and hasattr(cv2, "CAP_DSHOW") and not args.no_dshow:
        cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW)   # DirectShow : plus fiable sous Windows (Iriun...)
    else:
        cap = cv2.VideoCapture(int(args.source) if is_cam else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source : {args.source}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    for _ in range(15 if is_cam else 1):            # la caméra met quelques images à se stabiliser
        ok, frame = cap.read()
    if not ok:
        raise SystemExit("Aucune image reçue de la source.")
    h, w = frame.shape[:2]

    zone = None
    if zone_path.is_file() and not args.calibrate:
        zone = WheelZone.load(zone_path)
        if zone.image_size != (w, h):
            zone = zone.scaled(w, h)
    if zone is None:
        zone = calibrate_interactively(frame)
        if zone is None:
            raise SystemExit("Calibration annulée.")
        zone.save(zone_path)
        print(f"Zone enregistrée : {zone_path}")

    try:
        detector_hands = build_detector(cfg, backend)
    except (RuntimeError, FileNotFoundError, ImportError) as exc:
        raise SystemExit(f"[ERREUR] {exc}") from None
    tracker = WheelContactTracker.from_config(zone, cfg)
    detector = HandsOffDetector.from_config(cfg)
    messages = axis_messages()
    alerts = AlertLog(messages, emit=lambda line: (print(line, flush=True), write_log(line)))
    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h)) if args.save else None

    events, idx, last_beep, paused, t_ms = [], 0, 0.0, False, 0
    t_start = time.monotonic()                          # les temps affichés partent de 0 au lancement
    last_t, fps, on_wheel = t_start, 0.0, True
    if not is_cam:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print("Démo lancée. q ou Echap pour quitter. Surveillance des mains sur le volant...")
    write_log("--- démo lancée ---")
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = int((time.monotonic() - t_start) * 1000) if is_cam else int(idx * 1000 / fps_src)
            idx += 1
            hands = detector_hands.detect(frame, t_ms)
            channels = tracker.update(hands, t_ms)
            on_wheel = channels["hands_on_wheel"].value >= min_hands_on
            event = detector.update(channels, t_ms)
            if event:
                events.append(event)
            alerts.update(on_wheel, detector.level, detector.off_duration_s, time.strftime("%H:%M:%S"))
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
            last_t = now
            if not args.mute and not on_wheel and detector.level >= 2 and now - last_beep > 1.5:
                beep(detector.level)
                last_beep = now
            key, text = hud_status(on_wheel, detector.level, detector.off_duration_s, messages)
            frame = draw_hud(frame, zone, hands, tracker.last_flags, key, text, fps)
            if writer:
                writer.write(frame)
        cv2.imshow("hands_off", frame)
        k = cv2.waitKey(1 if is_cam else max(int(1000 / fps_src), 1)) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord(" "):
            paused = not paused
        if k == ord("c"):
            new = calibrate_interactively(frame)
            if new:
                zone = new
                zone.save(zone_path)
                tracker = WheelContactTracker.from_config(zone, cfg)
                detector.reset()

    tail = detector.flush(t_ms)
    if tail:
        events.append(tail)
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    summary = [f"{len(events)} événement(s) mains hors du volant."]
    summary += [f"  de {e.t_debut_ms / 1000:6.1f} s à {e.t_fin_ms / 1000:6.1f} s  ({e.duree_s:.1f} s)" for e in events]
    print("\n" + "\n".join(summary))
    write_log("--- fin --- " + summary[0])


if __name__ == "__main__":
    main()
