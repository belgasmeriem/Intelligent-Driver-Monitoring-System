"""Chaîne complète sur une vidéo synthétique : VideoSource -> monitor.process -> overlay -> journal.
MediaPipe et YOLO sont remplacés par des doubles scriptés (leur intégration se teste sur la vraie caméra)."""
import csv
import cv2
import numpy as np

from helpers import face, hand_at, phone_at, bottle_at
from dms_pd.config import load_config
from dms_pd.logger import SessionLogger
from dms_pd.overlay import draw_hud, draw_shapes
from dms_pd.pipeline import PhoneDrinkMonitor
from dms_pd.video_source import VideoSource

FPS = 30


class FakePerception:
    """Scénario : 0-3 s neutre | 3-4 s tête baissée (calibration) | 4-6 neutre | 6-9 appel | 9-10 neutre | 10-12 gorgée."""
    def process(self, frame, t_ms):
        t = t_ms / 1000.0
        pitch = 20.0 if 3.0 <= t < 4.0 else 0.0
        if 6.0 <= t < 9.0:
            return face(yaw=30), [hand_at(225, 240)], 120.0
        if 10.0 <= t < 12.0:
            return face(pitch=-15), [hand_at(320, 310)], 120.0
        return face(pitch=pitch), [], 120.0

    def close(self):
        pass


class FakeDetector:
    roi_enabled = True
    roi_calls = 0

    def should_run(self, idx, hands, active):
        return idx % 3 == 0

    def detect_roi(self, frame, center, half):
        FakeDetector.roi_calls += 1
        return self.detect(frame) if 10.0 <= self.t < 12.0 else []

    def detect(self, frame):
        t = self.t
        if 6.0 <= t < 9.0:
            return [phone_at(215, 240)]
        if 10.0 <= t < 12.0:
            return [bottle_at(320, 330)]
        return []


def make_video(path, seconds=13):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    for i in range(seconds * FPS):
        img = np.full((480, 640, 3), 90, np.uint8)
        cv2.putText(img, str(i), (20, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        w.write(img)
    w.release()


def test_full_chain(tmp_path):
    vid = tmp_path / "synthetic.mp4"
    make_video(vid)
    src = VideoSource(str(vid))
    assert abs(src.fps - FPS) < 1
    det = FakeDetector()
    mon = PhoneDrinkMonitor(load_config(), FakePerception(), det, calibrate=True, with_down=True)
    log = SessionLogger(tmp_path, "s", trace=True)
    all_events, last = [], None
    while True:
        ok, frame, t, idx = src.read()
        if not ok:
            break
        det.t = t
        res = mon.process(frame, t, idx)
        vis = frame.copy()
        draw_shapes(vis, res)
        draw_hud(vis, res, 25.0, debug=True)           # ne doit pas lever d'exception
        log.log_events(res.events)
        log.log_frame(res)
        all_events += res.events
        last = res
    all_events += mon.finalize()
    log.log_events(all_events[-0:0])
    log.close()

    types = [(e["module"], e["type"]) for e in all_events]
    assert ("calibration", "calibration_done") in types
    assert mon.calib.down_sign == 1 and abs(mon.calib.neutral_pitch) < 1e-6
    assert ("phone", "phone_start") in types and ("phone", "phone_end") in types
    assert ("drink", "drink") in types
    ph = [e for e in mon.episodes if e["module"] == "phone"]
    dr = [e for e in mon.episodes if e["module"] == "drink"]
    assert len(ph) == 1 and ph[0]["subtype"] == "call" and abs(ph[0]["start"] - 6.0) < 1.0 and ph[0]["max_level"] == 2
    assert len(dr) == 1 and dr[0]["counted"] and 10.0 <= dr[0]["start"] < 11.0
    rows = list(csv.DictReader(open(tmp_path / "s_events.csv", encoding="utf-8")))
    assert any(r["type"] == "phone_level" and r["level"] == "2" for r in rows)
    assert len(list(csv.DictReader(open(tmp_path / "s_trace.csv", encoding="utf-8")))) == 13 * FPS
    d = last.to_dict()
    assert FakeDetector.roi_calls > 0                  # passe bouche déclenchée par la main
    assert d["phone"]["active"] is False and d["drinking"]["active"] is False


def test_container_hold_and_roi_pass_bridge_flickering_bottle(tmp_path):
    """YOLO plein écran ne voit la bouteille qu'1 image sur 6 : la conservation (0,8 s) + la passe bouche
    doivent quand même donner UNE gorgée continue."""
    class Flicker(FakeDetector):
        roi_enabled = False                       # sans passe ROI : seule la conservation travaille
        def detect(self, frame):
            return [bottle_at(320, 330)] if (self.idx % 6 == 0) else []
        def should_run(self, idx, hands, active):
            self.idx = idx
            return True
    class Per(FakePerception):
        def process(self, frame, t_ms):
            return face(pitch=-15), [hand_at(320, 310)], 120.0
    det = Flicker()
    mon = PhoneDrinkMonitor(load_config(), Per(), det, calibrate=False)
    mon.calib.neutral_pitch, mon.calib.neutral_yaw, mon.calib.down_sign, mon.calib.phase = 0.0, 0.0, 1, "done"
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(int(3 * FPS)):
        det.t = i / FPS
        mon.process(frame, i / FPS, i)
    mon.finalize()
    dr = [e for e in mon.episodes if e["module"] == "drink"]
    assert len(dr) == 1 and dr[0]["duration"] > 2.5
