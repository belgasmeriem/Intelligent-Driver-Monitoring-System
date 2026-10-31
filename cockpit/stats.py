"""Statistiques de session (plan, section 7.2). Remises à zéro à chaque lancement.

On cumule des durées (somme des intervalles entre deux images, plafonnée à 1 s) et on compte des fronts montants
(début d'un événement). Aucune dépendance Qt : tout est testable avec des `UiState` simulés (tests/test_stats.py).
"""
from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timedelta

from .state import UiState

MAX_DT = 1.0                 # un gros trou d'images ne compte pas plus d'une seconde
TIMELINE_MAX = 7200          # une valeur par seconde, deux heures au maximum
EVENTS_MAX = 500
LANES = ("CRITICAL", "DROWSY", "HEAD", "HANDS", "PHONE", "DRINK", "SMOKE", "GAZE")
MODULE_LEVEL = {0: 0, 1: 1, 2: 3}


def lane_levels(s: UiState) -> dict:
    drowsy = 3 if (s.driver_state == "MICROSLEEP" or s.sleep_posture) else 2 if s.driver_state == "DROWSY" else 0
    head = {"HEAD_DROP": 3, "HEAD_NODDING": 2, "HEAD_DOWN": 1}.get(s.head_status, 0)
    phone = MODULE_LEVEL.get(min(2, s.phone_level), 0) or (1 if s.phone_head_down else 0)
    return {
        "CRITICAL": 3 if (s.no_control or s.sleep_posture or s.head_drop) else 0,
        "DROWSY": drowsy,
        "HEAD": head,
        "HANDS": min(3, s.hands_level) if s.rear_ok else 0,
        "PHONE": phone,
        "DRINK": MODULE_LEVEL.get(min(2, s.drink_level), 0),
        "SMOKE": MODULE_LEVEL.get(min(2, s.smoke_level), 0),
        "GAZE": 1 if s.gaze_away else 0,
    }


class StatsTracker:
    def __init__(self, score_weights: dict | None = None):
        w = {"drowsy": 0.5, "head_down": 0.3, "hands": 0.3, "distraction": 0.3,
             "n1": 2.0, "n2": 5.0, "n3": 10.0, "microsleep": 8.0}
        w.update(score_weights or {})
        self.w = w
        self.reset()

    # ------------------------------------------------------------------ état
    def reset(self) -> None:
        self._prev_now: float | None = None
        self._prev_alert_code: str | None = None
        self._prev_microsleep = False
        self._prev_hands = False
        self._prev_nods = 0
        self.duration_s = 0.0          # temps de session (somme des intervalles)
        self.evaluated_s = 0.0         # temps réellement évalué (visage présent, calibration finie)
        self.no_face_s = 0.0           # temps sans visage, hors du dénominateur du % attentif
        self.attentive_s = 0.0
        self.drowsy_s = 0.0
        self.microsleeps = 0
        self.yawns = 0
        self.nods = 0
        self.head_down_s = 0.0
        self.hands_off_s = 0.0
        self.hands_episodes = 0
        self.distraction_s = 0.0
        self.phone_s = self.drink_s = self.smoke_s = self.gaze_s = 0.0
        self.phone_events = self.drink_events = self.smoke_events = self.gaze_events = 0
        self.head_drops = self.sleep_postures = self.no_controls = 0
        self.perclos_sum = self.attention_sum = 0.0
        self.fatigue_max = 0.0
        self.alerts = {1: 0, 2: 0, 3: 0}
        self.started_at = datetime.now()
        self.started_ts = time.time()
        self.events: deque[dict] = deque(maxlen=EVENTS_MAX)
        self._open: dict[str, dict] = {}
        self._prev_yawns = 0
        self.lanes: dict[str, deque[int]] = {k: deque(maxlen=TIMELINE_MAX) for k in LANES}
        self._sec_lanes = {k: 0 for k in LANES}
        self.timeline: deque[int] = deque(maxlen=TIMELINE_MAX)
        self.fatigue_series: deque[float] = deque(maxlen=TIMELINE_MAX)
        self._sec_level = 0
        self._last_sec = -1

    # ------------------------------------------------------------------ mise à jour
    def update(self, s: UiState, now: float) -> None:
        dt = 0.0 if self._prev_now is None else min(max(now - self._prev_now, 0.0), MAX_DT)
        self._prev_now = now
        self.duration_s += dt
        level = s.level

        if s.calibrating:                                   # la calibration n'est ni évaluée ni comptée en alerte
            self._prev_alert_code = None
            self._close_second(level=0, fatigue=s.fatigue)
            self._open.clear()
            return

        no_face = (s.driver_state == "NO FACE") or not s.face and not s.demo
        if no_face:
            self.no_face_s += dt
        else:
            self.evaluated_s += dt
            if level == 0 and not s.distraction:
                self.attentive_s += dt
            if s.driver_state in ("DROWSY", "MICROSLEEP") or s.sleep_posture:
                self.drowsy_s += dt
            if s.head_status in ("HEAD_DOWN", "HEAD_DROP"):
                self.head_down_s += dt
            if s.distraction:
                self.distraction_s += dt
            if s.phone_level >= 1 or s.phone_head_down:
                self.phone_s += dt
            if s.drink_level >= 1:
                self.drink_s += dt
            if s.smoke_level >= 1:
                self.smoke_s += dt
            if s.gaze_away:
                self.gaze_s += dt
            self.perclos_sum += s.perclos * dt
            self.attention_sum += s.attention * dt
        self.fatigue_max = max(self.fatigue_max, s.fatigue)
        self._track_events(s)

        # mains : le temps n'augmente pas si la caméra arrière est perdue
        hands_off = s.hands_level >= 1 and s.rear_ok
        if hands_off:
            self.hands_off_s += dt
            if not self._prev_hands:
                self.hands_episodes += 1
        self._prev_hands = hands_off

        micro = s.driver_state == "MICROSLEEP"
        if micro and not self._prev_microsleep:
            self.microsleeps += 1
        self._prev_microsleep = micro

        self.yawns = max(self.yawns, s.yawn_count)
        if s.nods_60s > self._prev_nods:                    # total depuis le lancement, pas seulement les 60 dernières s
            self.nods += s.nods_60s - self._prev_nods
        self._prev_nods = s.nods_60s

        # début d'alerte = le code change vers une nouvelle alerte
        code = s.alert.code if s.alert else None
        if code is not None and code != self._prev_alert_code:
            self.alerts[min(3, max(1, s.alert.level))] += 1
        self._prev_alert_code = code

        self._close_second(level, s.fatigue, lane_levels(s))

    def _track_events(self, s: UiState) -> None:
        hands_off = s.hands_level >= 1 and s.rear_ok
        specs = [
            ("no_control", bool(s.no_control), "NO CONTROL", 3),
            ("sleep_posture", bool(s.sleep_posture), "SLEEP POSTURE", 3),
            ("head_drop", bool(s.head_drop or s.head_status == "HEAD_DROP"), "HEAD DROP", 3),
            ("microsleep", s.driver_state == "MICROSLEEP", "MICROSLEEP", 3),
            ("drowsy", s.driver_state == "DROWSY", "DROWSY", 2),
            ("nodding", s.head_status == "HEAD_NODDING", "HEAD NODDING", 2),
            ("head_down", s.head_status == "HEAD_DOWN", "HEAD DOWN", 1),
            ("hands", hands_off, "HANDS OFF WHEEL", max(1, min(3, s.hands_level))),
            ("phone", s.phone_level >= 1 or s.phone_head_down, "PHONE", 3 if s.phone_level >= 2 else 1),
            ("drink", s.drink_level >= 1, "DRINKING", 3 if s.drink_level >= 2 else 1),
            ("smoke", s.smoke_level >= 1, "SMOKING", 3 if s.smoke_level >= 2 else 1),
            ("gaze", bool(s.gaze_away), "EYES OFF ROAD", 1),
        ]
        counters = {"phone": "phone_events", "drink": "drink_events", "smoke": "smoke_events", "gaze": "gaze_events",
                    "head_drop": "head_drops", "sleep_posture": "sleep_postures", "no_control": "no_controls"}
        for kind, active, message, lvl in specs:
            ev = self._open.get(kind)
            if active and ev is None:
                ev = self._new_event(message, lvl)
                self._open[kind] = ev
                if kind in counters:
                    setattr(self, counters[kind], getattr(self, counters[kind]) + 1)
            elif active and ev is not None:
                ev["dur"] = self.duration_s - ev["t"]
                ev["level"] = max(ev["level"], lvl)
            elif not active and ev is not None:
                del self._open[kind]
        if s.yawn_count > self._prev_yawns:
            self._new_event("YAWN", 1)
        self._prev_yawns = max(self._prev_yawns, s.yawn_count)

    def _new_event(self, message: str, level: int) -> dict:
        clock = (self.started_at + timedelta(seconds=self.duration_s)).strftime("%H:%M:%S")
        ev = {"t": self.duration_s, "clock": clock, "message": message, "level": level, "dur": 0.0}
        self.events.append(ev)
        return ev

    def _close_second(self, level: int, fatigue: float, lanes: dict | None = None) -> None:
        """Une valeur d'état et une valeur de fatigue par seconde de session."""
        sec = int(self.duration_s)
        self._sec_level = max(self._sec_level, level)
        if lanes:
            for k in LANES:
                self._sec_lanes[k] = max(self._sec_lanes[k], lanes.get(k, 0))
        if sec != self._last_sec:
            if self._last_sec >= 0:
                self.timeline.append(self._sec_level)
                self.fatigue_series.append(float(fatigue))
                for k in LANES:
                    self.lanes[k].append(self._sec_lanes[k])
            self._last_sec = sec
            self._sec_level = level
            self._sec_lanes = {k: (lanes or {}).get(k, 0) for k in LANES}

    # ------------------------------------------------------------------ sorties
    @property
    def attentive_pct(self) -> float:
        return 100.0 * self.attentive_s / self.evaluated_s if self.evaluated_s > 0 else 100.0

    @property
    def score(self) -> float:
        """Score de session 0 à 100. FORMULE INDICATIVE (plan D7) : à ne pas présenter comme une mesure de sécurité."""
        t = max(self.evaluated_s, 1.0)
        w = self.w
        frac = (w["drowsy"] * self.drowsy_s + w["head_down"] * self.head_down_s
                + w["hands"] * self.hands_off_s + w["distraction"] * self.distraction_s) / t
        penalty = (100.0 * min(1.0, frac) + w["n1"] * self.alerts[1] + w["n2"] * self.alerts[2]
                   + w["n3"] * self.alerts[3] + w["microsleep"] * self.microsleeps)
        return max(0.0, min(100.0, 100.0 - penalty))

    def snapshot(self) -> dict:
        return {
            "duration_s": self.duration_s,
            "evaluated_s": self.evaluated_s,
            "no_face_s": self.no_face_s,
            "attentive_pct": self.attentive_pct,
            "score": self.score,
            "drowsy_s": self.drowsy_s,
            "microsleeps": self.microsleeps,
            "yawns": self.yawns,
            "nods": self.nods,
            "head_down_s": self.head_down_s,
            "hands_off_s": self.hands_off_s,
            "hands_episodes": self.hands_episodes,
            "distraction_s": self.distraction_s,
            "phone_s": self.phone_s, "phone_events": self.phone_events,
            "drink_s": self.drink_s, "drink_events": self.drink_events,
            "smoke_s": self.smoke_s, "smoke_events": self.smoke_events,
            "gaze_s": self.gaze_s, "gaze_events": self.gaze_events,
            "head_drops": self.head_drops, "sleep_postures": self.sleep_postures, "no_controls": self.no_controls,
            "perclos_avg": self.perclos_sum / self.evaluated_s if self.evaluated_s > 0 else 0.0,
            "attention_avg": self.attention_sum / self.evaluated_s if self.evaluated_s > 0 else 100.0,
            "fatigue_max": self.fatigue_max,
            "started_at": self.started_at.strftime("%Y-%m-%d %H:%M:%S"),
            "started_ts": self.started_ts,
            "alerts": dict(self.alerts),
            "timeline": list(self.timeline),
            "fatigue_series": list(self.fatigue_series),
            "lanes": {k: list(v) for k, v in self.lanes.items()},
            "events": [dict(e) for e in self.events],
        }


def fmt_mmss(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 60:02d}:{s % 60:02d}"