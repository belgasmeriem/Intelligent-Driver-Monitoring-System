"""Calibration personnelle (~5 s) : pose neutre de la tête + détection automatique du signe du pitch.

Phase 1 NEUTRAL : regard sur la route, tête droite -> pitch/yaw neutres (médiane).
Phase 2 DOWN    : on baisse la tête -> le signe du changement de pitch donne la convention
                  (l'angle d'Euler dépend du repère MediaPipe ; on évite de la deviner).
Le profil peut être sauvegardé en JSON (un par conducteur).
"""
import json
import statistics
from pathlib import Path

from .geometry import wrap180

IDLE, NEUTRAL, DOWN, DONE = "idle", "neutral", "down", "done"


class Calibration:
    def __init__(self, cfg):
        self.cfg = cfg
        self.phase = IDLE
        self.neutral_pitch = None
        self.neutral_yaw = None
        self.down_sign = cfg["default_down_sign"]
        self.sign_detected = False
        self.warning = ""
        self._t0 = None
        self._pitches, self._yaws, self._down = [], [], []
        self._with_down = True

    # ---- contrôle -------------------------------------------------------------------
    def start(self, t, with_down=True):
        self.phase = NEUTRAL
        self._t0 = t
        self._with_down = with_down
        self._pitches, self._yaws, self._down = [], [], []
        self.warning = ""
        if with_down:
            self.sign_detected = False

    def load_profile(self, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.down_sign = int(d["down_sign"])
        self.sign_detected = True
        if d.get("neutral_pitch") is not None:
            self.neutral_pitch = float(d["neutral_pitch"])
            self.neutral_yaw = float(d["neutral_yaw"])

    def save_profile(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "down_sign": self.down_sign, "neutral_pitch": self.neutral_pitch,
            "neutral_yaw": self.neutral_yaw}, indent=2), encoding="utf-8")

    @property
    def done(self):
        return self.phase == DONE

    # ---- mise à jour ----------------------------------------------------------------
    def update(self, t, face):
        """Retourne (message ASCII, progression 0-1) ; message vide si rien à afficher."""
        if self.phase in (IDLE, DONE):
            return "", 1.0
        el = t - self._t0
        ok = face.found and not face.stale
        n_s, d_s = self.cfg["neutral_s"], self.cfg["down_s"]

        if self.phase == NEUTRAL:
            if ok:
                self._pitches.append(face.pitch)
                self._yaws.append(face.yaw)
            if el >= n_s:
                if len(self._pitches) < 8:          # visage trop peu vu : on recommence
                    self._t0 = t
                    self._pitches, self._yaws = [], []
                    return "Calibration: visage non detecte, regardez la camera", 0.0
                self.neutral_pitch = statistics.median(self._pitches)
                self.neutral_yaw = statistics.median(self._yaws)
                if self._with_down:
                    self.phase, self._t0 = DOWN, t
                else:
                    self.phase = DONE
                return "", 1.0
            return f"Calibration 1/2: regardez la route, tete droite ({n_s - el:.0f}s)", el / n_s

        # phase DOWN : on ignore la 1re seconde (le temps de baisser la tête)
        if ok and el > 1.0:
            self._down.append(face.pitch)
        if el >= d_s + 1.0:
            self._finish_down()
            return "", 1.0
        return f"Calibration 2/2: BAISSEZ la tete (regardez vos genoux) ({d_s + 1.0 - el:.0f}s)", el / (d_s + 1.0)

    def _finish_down(self):
        self.phase = DONE
        if len(self._down) >= 5:
            delta = wrap180(statistics.median(self._down) - self.neutral_pitch)
            if abs(delta) >= self.cfg["min_delta_deg"]:
                self.down_sign = 1 if delta > 0 else -1
                self.sign_detected = True
                return
        self.warning = ("Signe du pitch non detecte (tete pas assez baissee) : "
                        f"valeur par defaut {self.down_sign} conservee. Refaites la calibration (touche c).")

    # ---- angles relatifs ------------------------------------------------------------
    def pitch_down(self, face):
        """Pitch relatif au neutre, POSITIF quand la tête est baissée. None si non calibré."""
        if not self.done or self.neutral_pitch is None or not face.found:
            return None
        return self.down_sign * wrap180(face.pitch - self.neutral_pitch)

    def yaw_rel(self, face):
        if not self.done or self.neutral_yaw is None or not face.found:
            return None
        return wrap180(face.yaw - self.neutral_yaw)
