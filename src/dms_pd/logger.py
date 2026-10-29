"""Journaux CSV : événements (alertes) et trace image par image."""
import csv
from datetime import datetime
from pathlib import Path

EVENT_FIELDS = ["t_s", "module", "type", "subtype", "level", "duration_s", "wallclock"]
TRACE_FIELDS = ["t_s", "phone_score", "phone_active", "phone_level", "drink_score", "drink_active",
                "drink_level", "drink_containers", "drink_near", "drink_hand", "drink_head", "quality", "pitch_down", "yaw_rel", "jaw_open"]


class SessionLogger:
    def __init__(self, directory, name, trace=False):
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.events_path = d / f"{name}_events.csv"
        self._fe = open(self.events_path, "w", newline="", encoding="utf-8")
        self._we = csv.DictWriter(self._fe, fieldnames=EVENT_FIELDS)
        self._we.writeheader()
        self._ft = self._wt = None
        self.trace_path = None
        if trace:
            self.trace_path = d / f"{name}_trace.csv"
            self._ft = open(self.trace_path, "w", newline="", encoding="utf-8")
            self._wt = csv.DictWriter(self._ft, fieldnames=TRACE_FIELDS)
            self._wt.writeheader()

    def log_events(self, events):
        for e in events:
            self._we.writerow({"t_s": f"{e['t']:.2f}", "module": e["module"], "type": e["type"],
                               "subtype": e.get("subtype", ""), "level": e.get("level", 0),
                               "duration_s": f"{e.get('duration', 0.0):.2f}",
                               "wallclock": datetime.now().isoformat(timespec="seconds")})
        if events:
            self._fe.flush()

    def log_frame(self, res):
        if not self._wt:
            return
        f = lambda v, n=3: "" if v is None else round(float(v), n)
        self._wt.writerow({
            "t_s": f(res.t, 2), "phone_score": f(res.phone.score), "phone_active": int(res.phone.active),
            "phone_level": res.phone.level, "drink_score": f(res.drink.score),
            "drink_active": int(res.drink.active), "drink_level": res.drink.level,
            "drink_containers": res.drink.n_containers, "drink_near": int(res.drink.near),
            "drink_hand": int(res.drink.hand_ok), "drink_head": int(res.drink.head_back),
            "quality": f(res.quality["confidence"], 2), "pitch_down": f(res.pitch_down, 1),
            "yaw_rel": f(res.yaw_rel, 1), "jaw_open": f(res.face.jaw_open, 2)})

    def close(self):
        self._fe.close()
        if self._ft:
            self._ft.close()
