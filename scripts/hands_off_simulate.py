"""Simulation sans caméra : scénario de mains synthétiques passé dans toute la chaîne de l'axe.

    python scripts/hands_off_simulate.py

Affiche les changements d'état et les événements, et enregistre reports/hands_off_simulation.png.
Sert à vérifier la logique (durées, tolérance aux pertes de suivi, hystérésis) avant la webcam.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dms.calibration.wheel_zone import WheelZone
from dms.core.config import load
from dms.events.distraction.hands_off.detector import HandsOffDetector
from dms.events.distraction.hands_off.signals import WheelContactTracker
from dms.perception.hand_types import HandObservation

FPS = 30
ZONE = WheelZone(np.array([[200, 250], [440, 250], [440, 430], [200, 430]], float), (640, 480))
ON_LEFT, ON_RIGHT = (230.0, 340.0), (410.0, 340.0)          # sur le volant
OFF_LEFT, OFF_RIGHT = (60.0, 100.0), (580.0, 100.0)         # loin du volant

# (début s, fin s, main gauche, main droite, commentaire) ; None = main non détectée
SCENARIO = [
    (0.0, 8.0, "on", "on", "deux mains sur le volant"),
    (8.0, 10.0, "off", "on", "une main lâche le volant (normal)"),
    (10.0, 12.0, "on", "on", "deux mains sur le volant"),
    (12.0, 12.2, None, None, "perte de suivi de 0,2 s : ne doit rien déclencher"),
    (12.2, 15.0, "on", "on", "deux mains sur le volant"),
    (15.0, 23.0, "off", "off", "les deux mains hors du volant pendant 8 s"),
    (23.0, 28.0, "on", "on", "reprise du volant"),
    (28.0, 29.0, "off", "off", "1 s sans volant : sous le niveau 1, aucune alerte"),
    (29.0, 35.0, "on", "on", "deux mains sur le volant"),
]


def make_hand(center: tuple[float, float]) -> HandObservation:
    pts = np.array(center) + np.random.default_rng(0).normal(0, 6, (21, 2))
    return HandObservation(points=pts, palm_center=center, score=0.9)


def hands_at(t: float) -> list[HandObservation]:
    for t0, t1, left, right, _ in SCENARIO:
        if t0 <= t < t1:
            hands = []
            if left:
                hands.append(make_hand(ON_LEFT if left == "on" else OFF_LEFT))
            if right:
                hands.append(make_hand(ON_RIGHT if right == "on" else OFF_RIGHT))
            return hands
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "reports" / "hands_off_simulation.png"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    cfg = load("hands_off")
    tracker = WheelContactTracker.from_config(ZONE, cfg)
    detector = HandsOffDetector.from_config(cfg)

    ts, on_counts, off_secs, scores = [], [], [], []
    last_state, events = "ok", []
    n_frames = int(SCENARIO[-1][1] * FPS)
    print("Scénario :")
    for t0, t1, _, _, text in SCENARIO:
        print(f"  {t0:5.1f}s - {t1:5.1f}s  {text}")
    print("\nÉvolution de l'état :")
    for i in range(n_frames):
        t = i / FPS
        t_ms = int(t * 1000)
        channels = tracker.update(hands_at(t), t_ms)
        event = detector.update(channels, t_ms)
        ts.append(t)
        on_counts.append(channels["hands_on_wheel"].value)
        off_secs.append(detector.off_duration_s)
        scores.append(detector.score)
        if detector.state != last_state:
            print(f"  t = {t:5.2f} s   {last_state:9s} -> {detector.state:9s} "
                  f"(sans contact depuis {detector.off_duration_s:.2f} s)")
            last_state = detector.state
        if event:
            events.append(event)
            print(f"  t = {t:5.2f} s   ÉVÉNEMENT : {event.duree_s:.1f} s sans contact, "
                  f"du début à {event.t_fin_ms / 1000:.2f} s, confiance {event.confiance:.2f}")
    tail = detector.flush(int(n_frames / FPS * 1000))
    if tail:
        events.append(tail)
    print(f"\n{len(events)} événement(s) détecté(s). Attendu : 1 (la période de 8 s).")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        a1.step(ts, on_counts, where="post", color="tab:blue")
        a1.set_ylabel("mains sur le volant")
        a1.set_yticks([0, 1, 2])
        a2.plot(ts, off_secs, color="tab:red", label="durée sans contact (s)")
        for key, c in (("level_1_s", "gold"), ("level_2_s", "orange"), ("level_3_s", "red")):
            a2.axhline(cfg["decision"][key], color=c, linestyle="--", label=key.replace("_s", ""))
        a2.set_ylabel("secondes")
        a2.set_xlabel("temps (s)")
        a2.legend(loc="upper left")
        fig.suptitle("Axe hands_off : simulation")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=120, bbox_inches="tight")
        print(f"Graphique enregistré : {out}")


if __name__ == "__main__":
    main()
