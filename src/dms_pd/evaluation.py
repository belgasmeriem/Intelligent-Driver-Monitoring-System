"""Évaluation au niveau ÉVÉNEMENT (plan 12.3) : un épisode prédit est correct s'il recouvre
l'événement réel d'au moins `iou` (IoU temporel). Fonctions pures, testées.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

GT_TYPE_MAP = {"phone": "phone", "phone_call": "phone", "phone_use": "phone", "telephone": "phone",
               "drink": "drink", "drinking": "drink", "boisson": "drink"}
TYPES = ("phone", "drink")


def load_annotations(path):
    """CSV : video,type,start_s,end_s  ->  {video: [(type, start, end), ...]}"""
    out = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = GT_TYPE_MAP.get(r["type"].strip().lower())
            if t is None:
                raise ValueError(f"Type d'annotation inconnu : {r['type']} (attendu : {sorted(GT_TYPE_MAP)})")
            out[r["video"].strip()].append((t, float(r["start_s"]), float(r["end_s"])))
    return out


def load_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["video"].strip(): r for r in csv.DictReader(f)}


def temporal_iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def match(preds, gts, thr=0.5):
    """Appariement un-à-un glouton par IoU décroissant.
    preds, gts : listes de (start, end). Retourne (paires[(ip, ig, iou)], fp[ip], fn[ig])."""
    cand = sorted(((temporal_iou(p, g), ip, ig) for ip, p in enumerate(preds)
                   for ig, g in enumerate(gts)), reverse=True)
    used_p, used_g, pairs = set(), set(), []
    for iou, ip, ig in cand:
        if iou < thr:
            break
        if ip in used_p or ig in used_g:
            continue
        used_p.add(ip)
        used_g.add(ig)
        pairs.append((ip, ig, iou))
    fp = [i for i in range(len(preds)) if i not in used_p]
    fn = [i for i in range(len(gts)) if i not in used_g]
    return pairs, fp, fn


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else float("nan")
    r = tp / (tp + fn) if (tp + fn) else float("nan")
    f = 2 * p * r / (p + r) if (tp + fp and tp + fn and (p + r) > 0) else float("nan")
    return p, r, f


def per_video_counts(videos, thr=0.5):
    """videos : liste de dict(video, duration_s, preds{type:[(s,e)]}, gts{type:[(s,e)]}).
    Retourne par vidéo et par type : tp, fp, fn, delays."""
    rows = []
    for v in videos:
        row = {"video": v["video"], "duration_s": v["duration_s"], "types": {}}
        for t in TYPES:
            preds, gts = v["preds"].get(t, []), v["gts"].get(t, [])
            pairs, fp, fn = match(preds, gts, thr)
            delays = [preds[ip][0] - gts[ig][0] for ip, ig, _ in pairs]
            row["types"][t] = dict(tp=len(pairs), fp=len(fp), fn=len(fn), delays=delays)
        rows.append(row)
    return rows


def aggregate(rows):
    res = {}
    total_h = sum(r["duration_s"] for r in rows) / 3600.0
    neg_rows = [r for r in rows if all(r["types"][t]["tp"] + r["types"][t]["fn"] == 0 for t in TYPES)]
    neg_h = sum(r["duration_s"] for r in neg_rows) / 3600.0
    for t in TYPES:
        tp = sum(r["types"][t]["tp"] for r in rows)
        fp = sum(r["types"][t]["fp"] for r in rows)
        fn = sum(r["types"][t]["fn"] for r in rows)
        delays = [d for r in rows for d in r["types"][t]["delays"]]
        p, rc, f = _prf(tp, fp, fn)
        res[t] = dict(
            tp=tp, fp=fp, fn=fn, n_gt=tp + fn, precision=p, recall=rc, f1=f,
            delay_median_s=float(np.median(delays)) if delays else float("nan"),
            delay_p90_s=float(np.percentile(delays, 90)) if delays else float("nan"),
            false_alerts_per_hour=(fp / total_h) if total_h > 0 else float("nan"),
            false_alerts_per_hour_negative_clips=(
                sum(r["types"][t]["fp"] for r in neg_rows) / neg_h if neg_h > 0 else float("nan")),
        )
    res["_meta"] = dict(n_videos=len(rows), total_hours=total_h, negative_hours=neg_h)
    return res


def bootstrap_ci(rows, metric, t, n=1000, seed=0):
    """IC à 95 % par bootstrap sur les VIDÉOS (peu de sujets : ne pas donner un score unique)."""
    if not rows:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(rows), len(rows))
        v = aggregate([rows[i] for i in idx])[t][metric]
        if v == v:                              # ignore NaN
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def by_condition(rows, manifest, column):
    groups = defaultdict(list)
    for r in rows:
        key = manifest.get(r["video"], {}).get(column, "?")
        groups[key].append(r)
    return {k: aggregate(v) for k, v in groups.items()}
