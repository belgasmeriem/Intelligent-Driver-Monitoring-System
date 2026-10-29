"""Téléphone : appel (à l'oreille) et usage (dans la main).

Signaux (plan 7.7) : détection YOLO 'cell phone' + confirmation par la position
(main proche, oreille) + tête baissée ou tournée.

  - 'call'          : téléphone détecté à l'oreille
  - 'use'           : téléphone détecté dans la main (texto, lecture...)
  - 'call_probable' : AUCUN téléphone détecté pendant tout l'épisode, mais main à hauteur d'oreille
                      >= probable_min_on_s (la main cache souvent le téléphone) -> confiance réduite,
                      niveau max `probable_max_level`
Niveaux (plan) : 1 après level1_s, 2 après level2_s (> 2 s).

Un SEUL épisode continu par appel : si la détection YOLO clignote, ou si on passe de « détecté » à
« probable » (téléphone caché par la main), l'épisode n'est pas coupé en morceaux.
"""
from dataclasses import dataclass

from .geometry import box_center, dist, hand_points_in_box, point_in_box
from .temporal import AsymEMA, Episode


@dataclass
class PhoneState:
    score: float = 0.0
    confidence: float = 0.0
    active: bool = False
    subtype: str = ""
    duration: float = 0.0
    level: int = 0
    message: str = ""
    source: str = ""            # 'box' (téléphone vu à cet instant) ou 'probable'


class PhoneAnalyzer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.gate_box = Episode(cfg["box_min_on_s"], cfg["box_max_gap_s"])       # téléphone vu >= 0,5 s
        self.gate_prob = Episode(cfg["probable_min_on_s"], cfg["probable_max_gap_s"])  # main à l'oreille >= 2,5 s
        # épisode maître : les deux portes portent déjà l'entrée retardée ET la tolérance aux trous,
        # donc aucune tolérance supplémentaire ici (sinon elles s'additionnent et la fin est retardée)
        self.ep = Episode(0.0, 0.05)
        self.ema = AsymEMA(0.15, 0.8)
        self.level = 0
        self.subtype = ""
        self.box_seen = False
        self.max_level_ep = 0
        self._start_override = None
        self.episodes = []       # épisodes terminés (pour l'évaluation)

    # ---- indices sur une image -------------------------------------------------------
    def _evidence(self, face, hands, phones, pitch_down, yaw_rel):
        c = self.cfg
        fw = face.width if (face.found and face.width > 1) else None
        head_down = pitch_down is not None and pitch_down > c["head_down_deg"]
        head_turned = yaw_rel is not None and abs(yaw_rel) > c["head_turn_deg"]
        best = None
        for p in phones:
            ctr = box_center(p.box)
            size = max(p.box[2] - p.box[0], p.box[3] - p.box[1])
            in_hand = any(hand_points_in_box(h, p.box, 0.08 * size) >= c["overlap_min"] for h in hands)
            at_ear = False
            near_face = True
            if fw:
                for ear in (face.ear_a, face.ear_b):
                    if dist(ctr, ear) / fw < c["ear_radius"] or point_in_box(ear, p.box, 0.25 * fw):
                        at_ear = True
                near_face = dist(ctr, face.center) / fw < c["near_face"]
            # à l'oreille sans main visible : on exige une confiance plus haute
            ear_ok = at_ear and (in_hand or p.conf >= c["ear_alone_conf"])
            if not ((in_hand and near_face) or ear_ok):
                continue
            raw = 0.5 + (0.2 if at_ear else 0.0) + (0.15 if in_hand else 0.0) \
                + (0.15 if (head_down or head_turned) else 0.0)
            item = dict(raw=min(raw, 1.0), conf=p.conf, at_ear=at_ear, in_hand=in_hand)
            if best is None or item["raw"] > best["raw"]:
                best = item
        probable = False
        if c["probable_enabled"] and fw:
            top, mouth_y = face.bbox[1], face.mouth[1]
            for h in hands:
                d_mouth = dist(h.palm, face.mouth)
                for ear in (face.ear_a, face.ear_b):
                    d_ear = dist(h.palm, ear)
                    # la paume doit être clairement plus près d'une oreille que de la bouche
                    # (sinon bâillement, boisson ou cigarette main devant la bouche)
                    if (d_ear / fw < c["hand_ear_radius"] and d_ear < 0.8 * d_mouth
                            and top <= h.palm[1] <= mouth_y + 0.4 * fw):
                        probable = True
        return best, probable, head_turned

    # ---- mise à jour -------------------------------------------------------------------
    def update(self, t, face, hands, phones, pitch_down, yaw_rel, qconf, events):
        best, probable, head_turned = self._evidence(face, hands, phones, pitch_down, yaw_rel)
        raw = best["raw"] if best else ((0.35 + (0.15 if head_turned else 0.0)) if probable else 0.0)
        score = self.ema.update(t, raw)

        ub = self.gate_box.update(t, best is not None)
        up = self.gate_prob.update(t, probable)               # indépendant de la détection YOLO
        # épisode déjà lancé : une simple preuve présente (téléphone vu OU main à l'oreille) le maintient,
        # sans redemander 2,5 s de « probable » (évite la coupure à la transition détecté -> caché)
        cond = ub.active or up.active or (self.ep.active and (best is not None or probable))
        u = self.ep.update(t, cond)

        if best is not None:
            self.box_seen = True
            self.subtype = "call" if best["at_ear"] else "use"
        elif up.active and not self.box_seen:
            self.subtype = "call_probable"

        if u.started:
            starts = [x.start for x in (ub, up) if x.active and x.start is not None]
            self._start_override = min(starts) if starts else u.start
        active = u.active
        # durée mesurée depuis le vrai début (avant le délai de confirmation)
        dur = (u.duration + ((u.start - self._start_override) if (u.start is not None and self._start_override is not None) else 0.0)) if active else 0.0
        source = ("box" if best is not None else "probable") if active else ""

        level = 0
        if active:
            level = 2 if dur >= self.cfg["level2_s"] else (1 if dur >= self.cfg["level1_s"] else 0)
            if not self.box_seen:
                level = min(level, self.cfg["probable_max_level"])
            self.max_level_ep = max(self.max_level_ep, level)

        if u.started:
            events.append(dict(t=t, module="phone", type="phone_start", subtype=self.subtype,
                               level=level, duration=0.0))
        if active and level > self.level:
            events.append(dict(t=t, module="phone", type="phone_level", subtype=self.subtype,
                               level=level, duration=dur))
        if u.ended:
            self._close(u, t, events)
        self.level = level if active else 0

        if best:
            conf = qconf * (0.5 + 0.5 * best["conf"])
        elif active and not self.box_seen:
            conf = qconf * 0.5
        else:
            conf = qconf
        msg = ""
        if active:
            msg = ("Téléphone détecté" if self.subtype != "call_probable"
                   else "Téléphone probable (main à l'oreille)")
        return PhoneState(score=float(score), confidence=float(conf), active=active,
                          subtype=self.subtype if active else "", duration=float(dur),
                          level=self.level, message=msg, source=source)

    def _close(self, u, t, events):
        start = self._start_override if self._start_override is not None else u.start
        dur = (u.end - start) if start is not None else u.duration
        self.episodes.append(dict(module="phone", start=start, end=u.end, duration=dur,
                                  subtype=self.subtype, source="box" if self.box_seen else "probable",
                                  max_level=self.max_level_ep))
        events.append(dict(t=t, module="phone", type="phone_end", subtype=self.subtype,
                           level=self.max_level_ep, duration=dur))
        self.box_seen = False
        self.max_level_ep = 0
        self.subtype = ""
        self._start_override = None

    def finalize(self, t, events):
        u = self.ep.force_end()
        if u:
            self._close(u, t, events)
        self.gate_box.reset()
        self.gate_prob.reset()
        self.level = 0
