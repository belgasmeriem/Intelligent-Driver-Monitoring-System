from collections import deque
from dataclasses import dataclass

from .geometry import box_center, dist, hand_min_dist, hand_points_in_box, point_in_box
from .temporal import AsymEMA, Episode

DEFAULTS = {
    "mouth_radius": 0.60,
    "mouth_rect_w": 0.45,
    "mouth_rect_h": 0.35,
    "hand_mouth": 0.80,
    "overlap_min": 2,
    "present_min_on_s": 0.0,
    "present_max_gap_s": 1.0,
    "puff_min_on_s": 0.3,
    "puff_max_gap_s": 0.5,
    "puff_min_event_s": 0.5,
    "active_level": 1,
    "prolonged_s": 4.0,
    "repeat_count": 3,
    "repeat_window_s": 60.0,
}


@dataclass
class SmokingState:
    score: float = 0.0
    confidence: float = 0.0
    active: bool = False
    duration: float = 0.0
    level: int = 0
    puff_count: int = 0
    hand_over_mouth: bool = False
    message: str = ""
    n_detections: int = 0
    n_accepted: int = 0
    near_mouth: bool = False
    in_hand: bool = False
    best_conf: float = 0.0


def _intersects(box, rect):
    return not (box[2] < rect[0] or box[0] > rect[2] or box[3] < rect[1] or box[1] > rect[3])


class SmokingAnalyzer:
    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULTS)
        self.cfg.update(cfg or {})
        c = self.cfg
        self.ep = Episode(c["present_min_on_s"], c["present_max_gap_s"])
        self.puff_ep = Episode(c["puff_min_on_s"], c["puff_max_gap_s"])
        self.ema = AsymEMA(0.15, 0.9)
        self.puffs = deque()
        self.level = 0
        self._repeat_flag = False
        self._prolonged_flag = False
        self.episodes = []
        self.last_accepted = []

    def _evaluate(self, face, hands, cigs):
        c = self.cfg
        fw = face.width if (face.found and face.width > 1) else None
        mouth = face.mouth if fw else None
        hand_mouth = bool(fw and any(hand_min_dist(h, mouth) / fw < c["hand_mouth"] for h in hands))
        rect = None
        if fw:
            rect = (mouth[0] - c["mouth_rect_w"] * fw, mouth[1] - c["mouth_rect_h"] * fw,
                    mouth[0] + c["mouth_rect_w"] * fw, mouth[1] + c["mouth_rect_h"] * fw)
        accepted, any_near_mouth, any_in_hand = [], False, False
        for k in cigs:
            size = max(k.box[2] - k.box[0], k.box[3] - k.box[1])
            in_hand = any(hand_points_in_box(h, k.box, 0.15 * size) >= c["overlap_min"] for h in hands)
            near_mouth = False
            if fw:
                ctr = box_center(k.box)
                near_mouth = bool(dist(ctr, mouth) / fw < c["mouth_radius"]
                                  or point_in_box(mouth, k.box, 0.10 * fw)
                                  or _intersects(k.box, rect))
            accepted.append((k, near_mouth, in_hand))
            any_near_mouth = any_near_mouth or near_mouth
            any_in_hand = any_in_hand or in_hand
        return accepted, hand_mouth, any_near_mouth, any_in_hand, 0.0

    def update(self, t, face, hands, cigs, qconf, events):
        c = self.cfg
        accepted, hand_mouth, near_mouth, in_hand, rejected_conf = self._evaluate(face, hands, cigs)
        present = bool(accepted)
        self.last_accepted = [k for k, _, _ in accepted]
        puff_cond = any(nm and (ih or hand_mouth) for _, nm, ih in accepted)
        best_conf = max((k.conf for k, _, _ in accepted), default=0.0)

        if present:
            raw = min(1.0, 0.40 + 0.25 * best_conf + 0.20 * near_mouth + 0.15 * (in_hand or hand_mouth))
        else:
            raw = 0.0
        score = self.ema.update(t, raw)

        u = self.ep.update(t, present)
        if u.started:
            events.append(dict(t=t, module="smoking", type="smoke_start", subtype="",
                               level=c["active_level"], duration=0.0))
        if u.ended:
            self.episodes.append(dict(module="smoking", start=u.start, end=u.end,
                                      duration=u.duration, subtype="", counted=True))
            events.append(dict(t=t, module="smoking", type="smoke", subtype="",
                               level=c["active_level"], duration=u.duration))

        pu = self.puff_ep.update(t, puff_cond)
        if pu.ended:
            if pu.duration >= c["puff_min_event_s"]:
                self.puffs.append(pu.end)
                events.append(dict(t=t, module="smoking", type="smoke_puff", subtype="",
                                   level=0, duration=pu.duration))
            self._prolonged_flag = False
        while self.puffs and (t - self.puffs[0]) > c["repeat_window_s"]:
            self.puffs.popleft()
        count = len(self.puffs)

        level = c["active_level"] if u.active else 0
        if pu.active and pu.duration >= c["prolonged_s"]:
            level = 2
            if not self._prolonged_flag:
                self._prolonged_flag = True
                events.append(dict(t=t, module="smoking", type="smoke_prolonged", subtype="",
                                   level=2, duration=pu.duration))
        if count >= c["repeat_count"]:
            level = 2
            if not self._repeat_flag:
                self._repeat_flag = True
                events.append(dict(t=t, module="smoking", type="smoke_repeated", subtype="",
                                   level=2, duration=0.0))
        else:
            self._repeat_flag = False
        self.level = level

        conf = qconf * (0.6 + 0.4 * best_conf) if present else qconf
        message = ""
        if level >= 2:
            message = "Cigarette : usage repete"
        elif level == 1:
            message = "Cigarette detectee"
        return SmokingState(score=float(score), confidence=float(conf), active=u.active,
                            duration=float(u.duration), level=level, puff_count=count,
                            hand_over_mouth=bool(hand_mouth and not present), message=message,
                            n_detections=len(cigs), n_accepted=len(accepted),
                            near_mouth=bool(near_mouth), in_hand=bool(in_hand), best_conf=float(best_conf))

    def finalize(self, t, events):
        u = self.ep.force_end()
        if u:
            self.episodes.append(dict(module="smoking", start=u.start, end=u.end,
                                      duration=u.duration, subtype="", counted=True))
            events.append(dict(t=t, module="smoking", type="smoke", subtype="",
                               level=self.cfg["active_level"], duration=u.duration))
        pu = self.puff_ep.force_end()
        if pu and pu.duration >= self.cfg["puff_min_event_s"]:
            self.puffs.append(pu.end)
            events.append(dict(t=t, module="smoking", type="smoke_puff", subtype="",
                               level=0, duration=pu.duration))
        self.level = 0