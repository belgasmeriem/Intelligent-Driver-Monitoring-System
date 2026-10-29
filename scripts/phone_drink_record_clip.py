"""Enregistre un clip de test ET sa vérité terrain (annotation par touches).

  python record_clip.py --name p1_normal_01 --subject p1 --glasses none --light normal --yaw 0

Les 3 premières secondes : restez NEUTRE (regard sur la route) - elles servent à la calibration.
Touches : 1 = appel téléphone (appuyer au début, ré-appuyer à la fin)
          2 = téléphone en main (usage)    3 = boisson     q = terminer
Un clip sans aucune touche = clip NÉGATIF (sert à mesurer les fausses alertes par heure).
Le temps d'annotation est mesuré en temps VIDÉO (images / fps) : il colle exactement à la vidéo.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dms_pd.video_source import VideoSource    # noqa: E402

KEYS = {ord("1"): "phone_call", ord("2"): "phone_use", ord("3"): "drink"}


def append_row(path, fields, row):
    new = not Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="videos")
    ap.add_argument("--source", default="0")
    ap.add_argument("--subject", default="")
    ap.add_argument("--glasses", default="none", help="none | vue | soleil")
    ap.add_argument("--light", default="normal", help="normal | faible | contrejour")
    ap.add_argument("--yaw", default="0", help="rotation maximale de la tête jouée (0, 20, 40, 60)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    video_path = out / f"{a.name}.mp4"
    src = VideoSource(a.source)

    # mesure du FPS réel (le writer doit avoir le bon fps pour que temps vidéo = temps annoté)
    t0, n = time.perf_counter(), 0
    while n < 30:
        ok, f, _, _ = src.read()
        if not ok:
            raise SystemExit("Caméra muette.")
        n += 1
    fps = n / (time.perf_counter() - t0)
    h, w = f.shape[:2]
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    print(f"FPS mesuré : {fps:.1f} | enregistrement : {video_path} | touches 1/2/3 puis q")

    open_ev, frames = {}, 0
    ann = out / "annotations.csv"
    while True:
        ok, frame, _, _ = src.read()
        if not ok:
            break
        t_video = frames / fps
        writer.write(frame)
        frames += 1

        vis = frame.copy()
        cv2.circle(vis, (20, 20), 8, (0, 0, 255), -1)
        msg = f"REC {t_video:5.1f}s"
        if t_video < 3.0:
            msg += "  -> restez NEUTRE (calibration)"
        cv2.putText(vis, msg, (36, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, "En cours: " + (", ".join(open_ev) or "rien"), (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("record_clip (1 appel, 2 usage, 3 boisson, q fin)", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k in KEYS:
            typ = KEYS[k]
            if typ in open_ev:
                append_row(ann, ["video", "type", "start_s", "end_s"],
                           dict(video=video_path.name, type=typ, start_s=f"{open_ev.pop(typ):.2f}",
                                end_s=f"{t_video:.2f}"))
                print(f"  fin   {typ} à {t_video:.2f}s")
            else:
                open_ev[typ] = t_video
                print(f"  début {typ} à {t_video:.2f}s")

    t_end = frames / fps
    for typ, st in open_ev.items():                      # événements laissés ouverts
        append_row(ann, ["video", "type", "start_s", "end_s"],
                   dict(video=video_path.name, type=typ, start_s=f"{st:.2f}", end_s=f"{t_end:.2f}"))
    writer.release()
    src.release()
    cv2.destroyAllWindows()
    append_row(out / "manifest.csv", ["video", "subject", "glasses", "light", "yaw"],
               dict(video=video_path.name, subject=a.subject, glasses=a.glasses, light=a.light, yaw=a.yaw))
    print(f"OK : {video_path.name} ({t_end:.1f}s). Annotations : {ann}")


if __name__ == "__main__":
    main()
