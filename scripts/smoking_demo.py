import argparse
import sys
import threading
import time
import unicodedata
from pathlib import Path

import cv2
import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dms_cig.config import ROOT, load_config                      # noqa: E402
from dms_cig.logger import SessionLogger                          # noqa: E402
from dms_cig.smoking_pipeline import SmokingMonitor               # noqa: E402
from dms_cig.video_source import VideoSource                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:                                                # noqa: BLE001
    pass

RED = (0, 0, 255)
COL = {"hand": (0, 200, 0), "ok": (0, 200, 0), "l1": (0, 220, 255), "l2": (0, 100, 255), "text": (255, 255, 255)}


def ascii_text(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


def beep():
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(1200, 250), daemon=True).start()
    except Exception:                                            # noqa: BLE001
        print("\a", end="")


def draw_shapes(img, res):
    for d in res.detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), RED, 2)
        cv2.putText(img, f"cigarette {d.conf:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1, cv2.LINE_AA)
    for h in res.hands:
        x1, y1, x2, y2 = (int(v) for v in h.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), COL["hand"], 1)
    f = res.face
    if f.found:
        cv2.circle(img, (int(f.mouth[0]), int(f.mouth[1])), 5, (255, 0, 255), -1)
        x1, y1, x2, y2 = (int(v) for v in f.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 200), 1)


def draw_hud(img, res, fps, debug):
    h, w = img.shape[:2]
    s = res.smoking
    if s.level >= 1:
        col = COL["l2"] if s.level >= 2 else COL["l1"]
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), col, 6)
        cv2.rectangle(img, (0, h - 40), (w, h), col, -1)
        cv2.putText(img, f"ALERTE niveau {s.level}: {ascii_text(s.message)}", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    col = COL["l2"] if s.level >= 2 else (COL["l1"] if s.level == 1 else COL["ok"])
    cv2.putText(img, f"Cigarette: score {s.score:.2f} conf {s.confidence:.2f}"
                     f"{'  ACTIF' if s.active else ''}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    cv2.rectangle(img, (10, 27), (160, 33), (80, 80, 80), 1)
    cv2.rectangle(img, (10, 27), (10 + int(150 * max(0.0, min(1.0, s.score))), 33), col, -1)
    cv2.putText(img, f"duree {s.duration:.1f}s | bouffees/60s: {s.puff_count}", (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL["text"], 1, cv2.LINE_AA)
    if res.quality["reasons"]:
        cv2.putText(img, ascii_text("Qualite: " + ", ".join(res.quality["reasons"])), (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
    if debug:
        yb = h - 50 if s.level == 0 else h - 55
        cv2.putText(img, f"FPS {fps:.0f} | jaw {res.face.jaw_open:.2f}", (10, yb),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL["text"], 1, cv2.LINE_AA)
        ok = lambda b: "OUI" if b else "non"
        cv2.putText(img, f"dets={s.n_detections} acceptees={s.n_accepted} bouche={ok(s.near_mouth)} "
                         f"main={ok(s.in_hand)} conf_max={s.best_conf:.2f}",
                    (10, yb - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--config", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--save-video", default=None)
    ap.add_argument("--log-dir", default=str(ROOT / "logs"))
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--beep", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    yc = cfg.setdefault("smoking_yolo", {})
    if a.weights:
        yc["weights"] = a.weights
    if a.device:
        yc["device"] = a.device
    src = VideoSource(a.source)
    if a.sync or not src.is_camera:
        yc["async_mode"] = False
    mon = SmokingMonitor.from_config(cfg)
    log = SessionLogger(a.log_dir, time.strftime("smoking_%Y%m%d_%H%M%S"))
    print(f"Source : {a.source} | journal : {log.events_path}")
    print("Touches : q quitter | d debug | espace pause")

    debug, fps, last, writer = False, 0.0, time.perf_counter(), None
    try:
        while True:
            ok, frame, t, idx = src.read()
            if not ok:
                break
            res = mon.process(frame, t, idx)
            if res.events:
                log.log_events(res.events)
                for e in res.events:
                    print(f"[{e['t']:7.2f}s] {e['module']:8s} {e['type']} niveau={e.get('level', 0)} "
                          f"duree={e.get('duration', 0):.1f}s")
                    if a.beep and e.get("level", 0) >= 2:
                        beep()
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1.0 / max(now - last, 1e-6)
            last = now
            if not a.no_window or a.save_video:
                vis = frame.copy()
                draw_shapes(vis, res)
                if a.mirror:
                    vis = cv2.flip(vis, 1)
                draw_hud(vis, res, fps, debug)
                if a.save_video:
                    if writer is None:
                        hh, ww = vis.shape[:2]
                        writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src.fps if not src.is_camera else 20.0, (ww, hh))
                    writer.write(vis)
                if not a.no_window:
                    cv2.imshow("DMS - cigarette (q pour quitter)", vis)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("q"):
                        break
                    if k == ord("d"):
                        debug = not debug
                    if k == 32:
                        while cv2.waitKey(50) & 0xFF != 32:
                            pass
    except KeyboardInterrupt:
        pass
    finally:
        log.log_events(mon.finalize())
        log.close()
        src.release()
        if writer:
            writer.release()
        mon.close()
        cv2.destroyAllWindows()
        print(f"Termine. Journal : {log.events_path}")


if __name__ == "__main__":
    main()