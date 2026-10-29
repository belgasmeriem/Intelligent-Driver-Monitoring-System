"""Démo temps réel : détection téléphone (appel / usage) et boisson.

  python scripts/phone_drink_demo.py                      # webcam 0
  python scripts/phone_drink_demo.py --source video.mp4   # relecture d'une vidéo (même code que l'évaluation)

Touches : q quitter | c recalibrer | d infos de debug | espace pause
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dms_pd.config import ROOT, load_config                      # noqa: E402
from dms_pd.logger import SessionLogger                          # noqa: E402
from dms_pd.overlay import draw_hud, draw_shapes                 # noqa: E402
from dms_pd.pipeline import PhoneDrinkMonitor                    # noqa: E402
from dms_pd.video_source import VideoSource                      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:                                                # noqa: BLE001
    pass


def beep():
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(1200, 250), daemon=True).start()
    except Exception:                                            # noqa: BLE001
        print("\a", end="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 = webcam, ou chemin d'une vidéo")
    ap.add_argument("--config", default=None)
    ap.add_argument("--yolo", default=None, help="ex. yolov8s.pt (plus précis, plus lent)")
    ap.add_argument("--profile", default=None, help="profil de calibration JSON (saute l'étape 'tête baissée')")
    ap.add_argument("--profile-out", default=str(ROOT / "profiles" / "phone_drink.json"))
    ap.add_argument("--no-calib", action="store_true", help="calibration neutre seule (3 s), signe du pitch par défaut")
    ap.add_argument("--mirror", action="store_true", help="affichage en miroir (calculs non retournés)")
    ap.add_argument("--save-video", default=None)
    ap.add_argument("--log-dir", default=str(ROOT / "logs"))
    ap.add_argument("--trace", action="store_true", help="écrit aussi une trace image par image (CSV)")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--beep", action="store_true", help="bip sonore au niveau 2 (Windows)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.yolo:
        cfg["yolo"]["weights"] = a.yolo
    src = VideoSource(a.source)
    mon = PhoneDrinkMonitor.from_config(cfg, calibrate=True, with_down=not a.no_calib,
                                        profile=a.profile)
    name = time.strftime("session_%Y%m%d_%H%M%S")
    log = SessionLogger(a.log_dir, name, trace=a.trace)
    writer = None
    print(f"Source : {a.source} | journal : {log.events_path}")
    print("Touches : q quitter | c recalibrer | d debug | espace pause")
    print("Calibration : regardez la route 3 s, puis BAISSEZ la tête 2 s (sauf avec --profile).")

    debug, paused, fps, last = False, False, 0.0, time.perf_counter()
    saved_profile = False
    try:
        while True:
            ok, frame, t, idx = src.read()
            if not ok:
                break
            res = mon.process(frame, t, idx)
            if res.events:
                log.log_events(res.events)
                for e in res.events:
                    extra = f" ({e['subtype']})" if e.get("subtype") else ""
                    print(f"[{e['t']:7.2f}s] {e['module']:11s} {e['type']}{extra} niveau={e.get('level', 0)} "
                          f"durée={e.get('duration', 0):.1f}s")
                    if a.beep and e.get("level", 0) >= 2:
                        beep()
                    if e["type"] == "calibration_done" and not saved_profile and mon.calib.sign_detected:
                        mon.calib.save_profile(a.profile_out)
                        saved_profile = True
                        print(f"Profil de calibration enregistré : {a.profile_out}")
                if mon.calib.warning:
                    print("[!]", mon.calib.warning)
                    mon.calib.warning = ""
            log.log_frame(res)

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
                        h, w = vis.shape[:2]
                        writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src.fps if not src.is_camera else 20.0, (w, h))
                    writer.write(vis)
                if not a.no_window:
                    cv2.imshow("DMS - telephone / boisson (q pour quitter)", vis)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("q"):
                        break
                    if k == ord("c"):
                        mon.start_calibration(t, with_down=not a.no_calib)
                        saved_profile = False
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
        print(f"Terminé. Journal : {log.events_path}")


if __name__ == "__main__":
    main()
