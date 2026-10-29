"""Évaluation du module sur des vidéos annotées (niveau événement).

  python scripts/phone_drink_evaluate.py --videos videos --annotations videos/annotations.csv \
                     --manifest videos/manifest.csv --profile profiles/phone_drink.json

Sorties (dossier results/) : evaluation.json, evaluation_summary.csv, episodes_predits.csv,
et un tableau par condition (lunettes, lumière, yaw...) si un manifest est fourni.
Règle de gel : réglez les seuils (config.yaml) sur un jeu de RÉGLAGE, puis évaluez UNE fois sur le jeu de TEST.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dms_pd import evaluation as ev                           # noqa: E402
from dms_pd.config import ROOT, load_config, resolve         # noqa: E402
from dms_pd.objects import ObjectDetector                     # noqa: E402
from dms_pd.perception import Perception                      # noqa: E402
from dms_pd.pipeline import PhoneDrinkMonitor                 # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:                                             # noqa: BLE001
    pass
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def run_video(path, cfg, detector, profile):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    per = Perception(resolve(cfg["models"]["face"]), resolve(cfg["models"]["hand"]))
    mon = PhoneDrinkMonitor(cfg, per, detector, calibrate=True, with_down=False, profile=profile)
    idx, last_t, lat = 0, 0.0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        t0 = time.perf_counter()
        mon.process(frame, t, idx)
        lat.append(time.perf_counter() - t0)
        last_t = t
        idx += 1
    mon.finalize(last_t)
    mon.close()
    cap.release()
    preds = {"phone": [], "drink": []}
    for e in mon.episodes:
        if e["module"] == "drink" and not e.get("counted", True):
            continue
        preds[e["module"]].append((e["start"], e["end"]))
    return dict(duration_s=idx / fps, preds=preds, episodes=mon.episodes,
                ms_per_frame=1000 * sum(lat) / max(len(lat), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--annotations", default="videos/annotations.csv")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--profile", default=None, help="profil JSON (signe du pitch) ; sinon signe par défaut")
    ap.add_argument("--config", default=None)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    cfg = load_config(a.config)
    gts_all = ev.load_annotations(a.annotations) if Path(a.annotations).exists() else {}
    manifest = ev.load_manifest(a.manifest) if a.manifest and Path(a.manifest).exists() else {}
    files = sorted(p for p in Path(a.videos).iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not files:
        raise SystemExit(f"Aucune vidéo dans {a.videos}")
    if not a.profile:
        print("[!] Pas de --profile : signe du pitch par défaut (les indices 'tête baissée/renversée' "
              "peuvent être inversés). Lancez d'abord scripts/phone_drink_demo.py pour créer profiles/phone_drink.json.")

    detector = ObjectDetector(cfg["yolo"])
    videos, ep_rows, ms = [], [], []
    for p in files:
        print(f"-> {p.name} ...", end=" ", flush=True)
        r = run_video(p, cfg, detector, a.profile)
        gts = {"phone": [], "drink": []}
        for typ, s, e in gts_all.get(p.name, []):
            gts[typ].append((s, e))
        videos.append(dict(video=p.name, duration_s=r["duration_s"], preds=r["preds"], gts=gts))
        for e in r["episodes"]:
            ep_rows.append(dict(video=p.name, **{k: e.get(k, "") for k in
                                                 ("module", "start", "end", "duration", "subtype", "source")}))
        ms.append(r["ms_per_frame"])
        print(f"{r['duration_s']:.0f}s, préd. phone={len(r['preds']['phone'])} "
              f"drink={len(r['preds']['drink'])}, vérité={sum(len(v) for v in gts.values())}, "
              f"{r['ms_per_frame']:.0f} ms/image")

    rows = ev.per_video_counts(videos, a.iou)
    agg = ev.aggregate(rows)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    summary = []
    print(f"\n=== RÉSULTATS (IoU temporel ≥ {a.iou}) | {agg['_meta']['n_videos']} vidéos, "
          f"{agg['_meta']['total_hours'] * 60:.1f} min ===")
    print(f"{'type':6s} {'VP':>3s} {'FP':>3s} {'FN':>3s} {'préc.':>6s} {'rappel':>7s} {'F1':>5s} "
          f"{'délai méd.':>10s} {'FA/h':>6s}   IC95% rappel")
    for t in ev.TYPES:
        m = agg[t]
        lo, hi = ev.bootstrap_ci(rows, "recall", t)
        print(f"{t:6s} {m['tp']:3d} {m['fp']:3d} {m['fn']:3d} {m['precision']:6.2f} {m['recall']:7.2f} "
              f"{m['f1']:5.2f} {m['delay_median_s']:9.2f}s {m['false_alerts_per_hour']:6.1f}   "
              f"[{lo:.2f}, {hi:.2f}]")
        summary.append(dict(type=t, **{k: m[k] for k in ("tp", "fp", "fn", "n_gt", "precision", "recall", "f1",
                                                       "delay_median_s", "delay_p90_s",
                                                       "false_alerts_per_hour",
                                                       "false_alerts_per_hour_negative_clips")},
                            recall_ci_lo=lo, recall_ci_hi=hi))
    print(f"Latence moyenne : {sum(ms) / len(ms):.0f} ms/image (≈ {1000 / max(sum(ms) / len(ms), 1e-6):.0f} FPS)")

    cond = {}
    if manifest:
        cols = sorted({c for r in manifest.values() for c in r if c not in ("video", "subject")})
        for col in cols + ["subject"]:
            cond[col] = ev.by_condition(rows, manifest, col)
            print(f"\n--- par {col} ---")
            for k, v in sorted(cond[col].items()):
                print(f"  {k:10s} phone rappel={v['phone']['recall']:.2f} (FP={v['phone']['fp']})  "
                      f"drink rappel={v['drink']['recall']:.2f} (FP={v['drink']['fp']})")

    (out / "evaluation.json").write_text(json.dumps(
        dict(iou=a.iou, overall=agg, by_condition=cond, ms_per_frame=ms), indent=2, default=str), encoding="utf-8")
    with open(out / "evaluation_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(out / "episodes_predits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "module", "start", "end", "duration", "subtype", "source"])
        w.writeheader()
        w.writerows(ep_rows)
    print(f"\nFichiers écrits dans {out}/ (evaluation.json, evaluation_summary.csv, episodes_predits.csv)")


if __name__ == "__main__":
    main()
