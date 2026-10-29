"""Statistiques de session (plan, section 7.2). Remises à zéro à chaque lancement.

On cumule des durées (somme des intervalles entre deux images, plafonnée à 1 s) et on compte des fronts montants
(début d'un événement). Aucune dépendance Qt : tout est testable avec des `UiState` simulés (tests/test_stats.py).
"""
from __future__ import annotations

from collections import deque

from .state import UiState

MAX_DT = 1.0                 # un gros trou d'images ne compte pas plus d'une seconde
TIMELINE_MAX = 7200          # une valeur par seconde, deux heures au maximum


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
        self.alerts = {1: 0, 2: 0, 3: 0}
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

        self._close_second(level, s.fatigue)

    def _close_second(self, level: int, fatigue: float) -> None:
        """Une valeur d'état et une valeur de fatigue par seconde de session."""
        sec = int(self.duration_s)
        self._sec_level = max(self._sec_level, level)
        if sec != self._last_sec:
            if self._last_sec >= 0:
                self.timeline.append(self._sec_level)
                self.fatigue_series.append(float(fatigue))
            self._last_sec = sec
            self._sec_level = level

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
            "alerts": dict(self.alerts),
            "timeline": list(self.timeline),
            "fatigue_series": list(self.fatigue_series),
        }


def fmt_mmss(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 60:02d}:{s % 60:02d}"
