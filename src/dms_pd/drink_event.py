"""Boisson : récipient (bouteille / gobelet / verre) à la bouche + main + tête renversée.

Niveaux :
  - dès que la gorgée est confirmée (récipient à la bouche >= min_on_s) : niveau `active_level`
    (1 par défaut = avertissement jaune « Boisson détectée » ; 0 = comportement strict du plan :
    on compte seulement)
  - > prolonged_s  : événement `drink_prolonged` (niveau 1) ; > prolonged2_s : niveau 2
  - >= repeat_count gorgées en repeat_window_s : événement `drink_repeated` (niveau 1)
Pour ne pas confondre avec un bâillement : un récipient détecté est OBLIGATOIRE.
`hand_over_mouth` (main devant la bouche sans récipient) est exporté pour les modules fatigue / cigarette.
`near`, `hand_ok`, `head_back`, `n_containers` : diagnostic (touche d dans la démo).
"""
from collections import deque
from dataclasses import dataclass

from .geometry import box_center, dist, hand_min_dist, hand_points_in_box, point_in_box
from .temporal import AsymEMA, Episode


@dataclass
class DrinkState:
    score: float = 0.0
    confidence: float = 0.0
    active: bool = False
    duration: float = 0.0
    level: int = 0
    count_window: int = 0
    hand_over_mouth: bool = False
    message: str = ""
    # diagnostic
    n_containers: int = 0
    near: bool = False
    hand_ok: bool = False
    head_back: bool = False


def _intersects(box, rect):
    return not (box[2] < rect[0] or box[0] > rect[2] or box[3] < rect[1] or box[1] > rect[3])


class DrinkAnalyzer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ep = Episode(cfg["min_on_s"], cfg["max_gap_s"])
        self.ema = AsymEMA(0.15, 0.8)
        self.sips = deque()          # instants de fin des gorgées comptées
        self.level = 0
        self._repeat_flag = False
        self._prolonged_flag = False
        self.episodes = []

    def update(self, t, face, hands, containers, pitch_down, qconf, events):
        c = self.cfg
        fw = face.width if (face.found and face.width > 1) else None
        mouth = face.mouth if fw else None
        head_back = pitch_down is not None and (-pitch_down) > c["head_back_deg"]

        near, hand_ok, best_conf = False, False, 0.0
        hand_mouth = False
        if fw:
            hand_mouth = any(hand_min_dist(h, mouth) / fw < c["hand_mouth"] for h in hands)
            rect = (mouth[0] - c["mouth_rect_w"] * fw, mouth[1] - c["mouth_rect_h"] * fw,
                    mouth[0] + c["mouth_rect_w"] * fw, mouth[1] + c["mouth_rect_h"] * fw)
            for k in containers:
                ctr = box_center(k.box)
                is_near = (dist(ctr, mouth) / fw < c["mouth_radius"]
                           or point_in_box(mouth, k.box, 0.15 * fw) or _intersects(k.box, rect))
                if not is_near:
                    continue
                near = True
                best_conf = max(best_conf, k.conf)
                size = max(k.box[2] - k.box[0], k.box[3] - k.box[1])
                if hand_mouth or any(hand_points_in_box(h, k.box, 0.08 * size) >= 2 for h in hands):
                    hand_ok = True
        cond = near and (hand_ok or head_back)
        hand_over_mouth = bool(hand_mouth and not near)

        raw = (0.5 + 0.3 * hand_ok + 0.2 * head_back) if cond else (0.3 if near else 0.0)
        score = self.ema.update(t, raw)

        u = self.ep.update(t, cond)
        if u.started:
            events.append(dict(t=t, module="drink", type="drink_start", subtype="",
                               level=c["active_level"], duration=0.0))
        if u.ended:
            counted = u.duration >= c["min_event_s"]
            self.episodes.append(dict(module="drink", start=u.start, end=u.end, duration=u.duration,
                                      subtype="", counted=counted))
            if counted:
                self.sips.append(u.end)
                events.append(dict(t=t, module="drink", type="drink", subtype="",
                                   level=c["active_level"], duration=u.duration))
            self._prolonged_flag = False

        while self.sips and (t - self.sips[0]) > c["repeat_window_s"]:
            self.sips.popleft()
        count = len(self.sips)

        level = 0
        if u.active:
            level = c["active_level"]
            if u.duration >= c["prolonged2_s"]:
                level = 2
            elif u.duration >= c["prolonged_s"]:
                level = max(level, 1)
                if not self._prolonged_flag:
                    self._prolonged_flag = True
                    events.append(dict(t=t, module="drink", type="drink_prolonged", subtype="",
                                       level=1, duration=u.duration))
        repeated = count >= c["repeat_count"]
        if repeated:
            level = max(level, 1)
            if not self._repeat_flag:
                self._repeat_flag = True
                events.append(dict(t=t, module="drink", type="drink_repeated", subtype="",
                                   level=1, duration=0.0))
        else:
            self._repeat_flag = False
        self.level = level

        conf = qconf * (0.6 + 0.4 * best_conf) if near else qconf
        return DrinkState(score=float(score), confidence=float(conf), active=u.active,
                          duration=float(u.duration), level=level, count_window=count,
                          hand_over_mouth=hand_over_mouth,
                          message="Boisson détectée" if level >= 1 else "",
                          n_containers=len(containers), near=near, hand_ok=bool(hand_ok),
                          head_back=bool(head_back))

    def finalize(self, t, events):
        u = self.ep.force_end()
        if u:
            counted = u.duration >= self.cfg["min_event_s"]
            self.episodes.append(dict(module="drink", start=u.start, end=u.end, duration=u.duration,
                                      subtype="", counted=counted))
            if counted:
                events.append(dict(t=t, module="drink", type="drink", subtype="",
                                   level=self.cfg["active_level"], duration=u.duration))
        self.level = 0
