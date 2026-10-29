"""Pourquoi la tête est-elle baissée ? TÉLÉPHONE (distraction) ou ENDORMISSEMENT (head drop) ?

Un angle de tête seul ne permet pas de répondre : dans les deux cas le pitch dépasse 15°.
Ce module juge donc la tête baissée sur des INDICES, accumulés pendant l'épisode :

    indice                                   téléphone            endormissement
    ---------------------------------------  -------------------  ----------------------
    paupières (blink, corrigé du regard bas) ouvertes              fermées / mi-closes
    regard des yeux vers le bas              OUI (écran)          non
    vitesse de chute de la tête              volontaire, modérée  rapide (chute passive)
    profondeur / tendance du pitch           stable               profonde ou qui s'enfonce
    état avant l'épisode (fatigue, hochements, PERCLOS)   reposé   déjà fatigué
    visage perdu pendant la baisse           non                  plutôt oui (tête très basse)

Règles de décision (tout en secondes d'horloge vidéo, jamais en nombre d'images) :

    SLEEP    yeux nettement fermés, ou score de sommeil >= sleep_score
    PHONE    yeux ouverts qui regardent vers le bas ET score de sommeil bas
    UNKNOWN  indices contradictoires : on n'affirme rien (simple pré-alerte HEAD DOWN)
    à decide_by_s (3 s = seuil du head drop) l'incertitude est tranchée : on préfère SLEEP
    si le score dépasse sleep_score_fallback, car rater un endormissement est pire qu'une fausse alerte.

Une cause décidée ne change pas à chaque image :
    PHONE -> SLEEP  : dès que les yeux restent fermés  switch_to_sleep_s  (rapide : c'est le cas grave)
    SLEEP -> PHONE  : seulement si les yeux restent ouverts ET regardent l'écran  switch_to_phone_s

Sans dépendance (ni OpenCV, ni MediaPipe) : testable seul.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

NONE = "NONE"        # tête pas baissée
UNKNOWN = "UNKNOWN"  # baissée, cause pas encore claire
PHONE = "PHONE"
SLEEP = "SLEEP"


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


@dataclass
class CauseConfig:
    window_s: float = 1.5            # fenêtre « récente » sur laquelle on moyenne les yeux
    min_obs_s: float = 0.5           # il faut au moins ça d'observation avant de décider
    decide_by_s: float = 3.0         # à cette durée de tête baissée, on tranche
    # yeux : fermeture 0.25 -> rien, 0.70 -> fermés à 100 %
    closed_lo: float = 0.25
    closed_hi: float = 0.70
    hard_sleep_closed: float = 0.90  # « fermés » >= 90 % -> SLEEP direct
    # regard des yeux vers le bas : 0.20 -> rien, 0.55 -> regarde clairement vers le bas
    look_lo: float = 0.20
    look_hi: float = 0.55
    phone_min_look: float = 0.40
    # chute
    fall_speed_dps: float = 70.0     # au-dessus, la chute est jugée « passive »
    fall_window_s: float = 0.5
    deep_pitch_deg: float = 35.0
    sink_dps: float = 3.0            # le pitch augmente encore de ce nombre de °/s : la tête s'enfonce
    lost_face_s: float = 1.0         # visage perdu aussi longtemps pendant la baisse -> indice de sommeil
    # poids du score de sommeil (somme des positifs ~ 1.1, volontairement > 1 : un seul indice ne suffit pas)
    w_closed: float = 0.55
    w_fall: float = 0.15
    w_deep: float = 0.10
    w_context: float = 0.20
    w_lost: float = 0.15
    w_phone_eyes: float = 0.30       # retranché quand les yeux ouverts regardent vers le bas
    # décisions
    sleep_score: float = 0.50
    phone_max_score: float = 0.35
    sleep_score_fallback: float = 0.35
    switch_to_sleep_s: float = 0.7
    switch_to_phone_s: float = 2.0
    # inclinaison visible du visage (face_tilt.py) : 0 = visage entier (téléphone), 1 = front/cheveux dominants, bouche cachée
    w_tilt: float = 0.35             # poids dans le score de sommeil
    phone_max_tilt: float = 0.45     # au-dessus, la tête est trop inclinée pour un simple regard sur un téléphone
    sleep_tilt: float = 0.80         # tête très inclinée (visage presque caché) : SLEEP / nodding, même yeux ouverts


@dataclass
class CauseState:
    cause: str = NONE
    sleep_score: float = 0.0
    closed: float = 0.0        # 0..1 : yeux fermés (fenêtre récente)
    looking_down: float = 0.0  # 0..1 : yeux ouverts qui regardent vers le bas
    fall: bool = False         # chute rapide détectée
    deep: bool = False
    tilt: float = 0.0          # 0..1 : inclinaison visible du visage
    reason: str = ""           # courte explication, affichée dans le journal
    changed: bool = False      # la cause vient de changer pendant cette image


class HeadDownClassifier:
    def __init__(self, config: CauseConfig | None = None):
        self.cfg = config or CauseConfig()
        self.reset()

    def reset(self) -> None:
        self._hist: deque[tuple[float, float]] = deque()   # (t, pitch) : historique court, avant même l'épisode
        self._obs: list[tuple[float, float, float]] = []   # (t, closure, look_down) de l'épisode, visage présent
        self._ep_t0: float | None = None
        self._ctx0 = 0.0
        self._lost_since: float | None = None
        self._lost_total = 0.0
        self._peak_speed = 0.0
        self._cause = NONE
        self._sleep_since: float | None = None
        self._phone_since: float | None = None
        self._last = CauseState()

    # ------------------------------------------------------------------ API
    def update(self, t: float, pitch_rel: float | None, face: bool, closure: float | None, look_down: float,
               head_down: bool, context: float = 0.0, tilt: float = 0.0) -> CauseState:
        """
        t           secondes (croissant)
        pitch_rel   pitch relatif en degrés (> 0 = tête vers le bas), None si inconnu
        face        visage visible dans cette image
        closure     fermeture des paupières 0..1 (déjà corrigée du regard bas), None si inconnue
        look_down   regard des yeux vers le bas 0..1 (eyeLookDown), 0 si inconnu
        head_down   la tête est en « excursion vers le bas » (vient de HeadDropDetector : down_s > 0)
        tilt        0..1, inclinaison visible du visage (face_tilt.py) ; 0 si inconnue
        context     0..1, fatigue AVANT l'épisode (fatigue, hochements, PERCLOS) ; figé au début de l'épisode
        """
        c = self.cfg
        if pitch_rel is not None:
            self._hist.append((t, pitch_rel))
        while self._hist and t - self._hist[0][0] > 3.0:
            self._hist.popleft()

        if not head_down:
            changed = self._cause != NONE
            self._end_episode()
            self._last = CauseState(cause=NONE, changed=changed)
            return self._last

        if self._ep_t0 is None:                      # début d'épisode
            self._ep_t0 = t
            self._ctx0 = _clamp01(context)
            self._obs.clear()
            self._lost_total, self._lost_since, self._peak_speed = 0.0, None, 0.0
            self._cause = UNKNOWN
            self._sleep_since = self._phone_since = None

        # visage perdu pendant la baisse
        if face and closure is not None:
            self._obs.append((t, _clamp01(closure), _clamp01(look_down)))
            if self._lost_since is not None:
                self._lost_total += t - self._lost_since
                self._lost_since = None
        elif not face:
            if self._lost_since is None:
                self._lost_since = t
        lost_now = self._lost_total + ((t - self._lost_since) if self._lost_since is not None else 0.0)

        age = t - self._ep_t0
        recent = [o for o in self._obs if t - o[0] <= c.window_s]
        closure_m = sum(o[1] for o in recent) / len(recent) if recent else 0.0
        look_m = sum(o[2] for o in recent) / len(recent) if recent else 0.0
        obs_span = (recent[-1][0] - recent[0][0]) if len(recent) > 1 else 0.0

        closed = _clamp01((closure_m - c.closed_lo) / (c.closed_hi - c.closed_lo))
        looking = _clamp01((look_m - c.look_lo) / (c.look_hi - c.look_lo)) * (1.0 - closed)

        fall = self._fall_speed() >= c.fall_speed_dps
        deep = self._deep(pitch_rel)
        lost = lost_now >= c.lost_face_s

        score = (c.w_closed * closed + c.w_fall * fall + c.w_deep * deep + c.w_context * self._ctx0
                 + c.w_lost * lost + c.w_tilt * tilt - c.w_phone_eyes * looking)
        score = _clamp01(score)

        enough = obs_span >= c.min_obs_s or age >= c.decide_by_s or lost
        raw, reason = UNKNOWN, "mixed clues"
        if enough:
            if closed >= c.hard_sleep_closed:
                raw, reason = SLEEP, "eyes closed"
            elif score >= c.sleep_score:
                raw, reason = SLEEP, "sleep clues"
            elif tilt >= c.sleep_tilt and age >= c.min_obs_s:
                raw, reason = SLEEP, "head tilted far, face hidden"
            elif looking >= c.phone_min_look and score <= c.phone_max_score and tilt <= c.phone_max_tilt:
                raw, reason = PHONE, "eyes open, looking down"
            elif age >= c.decide_by_s and not recent:
                raw, reason = SLEEP, "face lost while head down"
            elif age >= c.decide_by_s and tilt > c.phone_max_tilt:
                raw, reason = SLEEP, "head tilted too far for a phone"
            elif age >= c.decide_by_s:
                raw, reason = (SLEEP, "undecided -> safe side") if score >= c.sleep_score_fallback else (PHONE, "undecided")

        changed_to = self._apply(t, raw, closed, looking)
        self._last = CauseState(cause=self._cause, sleep_score=score, closed=closed, looking_down=looking,
                                fall=fall, deep=deep, tilt=tilt, reason=reason if changed_to else self._last.reason,
                                changed=changed_to)
        return self._last

    # ------------------------------------------------------------------ interne
    def _end_episode(self) -> None:
        self._ep_t0 = None
        self._obs.clear()
        self._cause = NONE
        self._sleep_since = self._phone_since = None
        self._lost_since = None
        self._lost_total = 0.0

    def _apply(self, t: float, raw: str, closed: float, looking: float) -> bool:
        """Applique l'hystérésis ; renvoie True si la cause affichée change."""
        c = self.cfg
        prev = self._cause
        if raw == SLEEP:
            self._phone_since = None
            if self._sleep_since is None:
                self._sleep_since = t
            # UNKNOWN/PHONE -> SLEEP : rapide (c'est le cas grave)
            if prev != SLEEP and (prev == UNKNOWN or t - self._sleep_since >= c.switch_to_sleep_s):
                self._cause = SLEEP
        elif raw == PHONE:
            self._sleep_since = None
            if self._phone_since is None:
                self._phone_since = t
            if prev == UNKNOWN:
                self._cause = PHONE
            elif prev == SLEEP and t - self._phone_since >= c.switch_to_phone_s:
                self._cause = PHONE   # les yeux se sont rouverts ET regardent l'écran, depuis un moment
        else:
            self._sleep_since = self._phone_since = None
        return self._cause != prev

    def _fall_speed(self) -> float:
        """Plus forte vitesse de descente (°/s) mesurée sur fall_window_s dans le dernier historique."""
        h = list(self._hist)
        w = self.cfg.fall_window_s
        best = 0.0
        j = 0
        for i in range(len(h)):
            while h[i][0] - h[j][0] > w:
                j += 1
            dt = h[i][0] - h[j][0]
            if dt >= 0.1:
                best = max(best, (h[i][1] - h[j][1]) / dt)
        self._peak_speed = max(self._peak_speed, best)
        return self._peak_speed

    def _deep(self, pitch_rel: float | None) -> bool:
        if pitch_rel is not None and pitch_rel >= self.cfg.deep_pitch_deg:
            return True
        h = [(t, p) for t, p in self._hist if self._hist[-1][0] - t <= 2.0]
        if len(h) >= 5 and h[-1][0] - h[0][0] >= 1.5:
            n = len(h)
            mt = sum(t for t, _ in h) / n
            mp = sum(p for _, p in h) / n
            den = sum((t - mt) ** 2 for t, _ in h)
            if den > 1e-9:
                slope = sum((t - mt) * (p - mp) for t, p in h) / den
                return slope >= self.cfg.sink_dps
        return False
