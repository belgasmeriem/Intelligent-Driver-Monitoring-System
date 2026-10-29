"""Alerte active : texte de main.py (+ « ! »), niveau, aspect (plan, section 6.2).

`compute_alert(m)` lit l'état d'un `DriverMonitor` (main.py) sans rien dessiner et renvoie l'alerte la plus grave,
ou None. Le texte vient de main.py / wheel.py / driver_behaviors.py ; ce module ajoute seulement « ! » s'il manque.
"""
from __future__ import annotations

from .state import Alert

# Chaînes de head_drop.py (copiées pour que ce module reste testable sans OpenCV ni MediaPipe)
HEAD_DOWN, HEAD_DROP, HEAD_NODDING = "HEAD_DOWN", "HEAD_DROP", "HEAD_NODDING"
PHONE, SLEEP = "PHONE", "SLEEP"

HEAD_WARN_S = 1.5          # main.py : HEAD DOWN affiché à partir de 1,5 s
AWAY_BANNER_S = 1.0        # main.py : « EYES ON ROAD! » affiché au-delà de 1 s

# Période de clignotement (s) par niveau ; NO CONTROL est la plus rapide
BLINK = {1: None, 2: 1.0, 3: 0.5}
BLINK_NO_CONTROL = 0.25

# Messages de wheel.HANDS_MESSAGES (recopiés ici : on n'importe pas wheel.py dans les tests)
HANDS_TITLES = {1: "HANDS OFF WHEEL", 2: "TAKE THE WHEEL!", 3: "TAKE THE WHEEL NOW!"}


def with_exclamation(message: str) -> str:
    """Ajoute « ! » à la fin d'un message d'alerte s'il manque. « MONITORING » n'est pas une alerte."""
    msg = message.strip()
    return msg if msg.endswith("!") else msg + "!"


def _level_from_extra_severity(sev: int) -> int:
    """Gravité des bandeaux de driver_behaviors.banners() : 40 et plus = niveau 3, 30 = niveau 2, le reste niveau 1."""
    return 3 if sev >= 40 else 2 if sev >= 30 else 1


def _make(code: str, message: str, level: int, severity: int, subtitle: str = "", no_control: bool = False) -> Alert:
    blink = BLINK_NO_CONTROL if no_control else BLINK.get(level)
    return Alert(code=code, message=with_exclamation(message), level=level, subtitle=subtitle, blink_s=blink,
                 no_control=no_control, severity=severity)


def candidate_alerts(m, now: float = 0.0) -> list[Alert]:
    """Toutes les alertes actives en ce moment (plusieurs possibles) ; `m` = DriverMonitor ou objet équivalent."""
    g = lambda name, default=None: getattr(m, name, default)       # noqa: E731
    out: list[Alert] = []
    hd = g("hd_state")
    status = hd.status if hd is not None else "OK"
    down_s = hd.down_s if hd is not None else 0.0
    nods = hd.nods_in_window if hd is not None else 0
    hands_level = int(g("hands_level", 0) or 0)
    extra = g("extra")
    phone_seen = bool(extra is not None and getattr(extra, "phone_active", False))
    cause = g("cause")
    cause_name = getattr(cause, "cause", "NONE") if cause is not None else "NONE"

    if g("no_control", False):
        out.append(_make("no_control", "NO CONTROL!", 3, 100, "Driver asleep + hands off the wheel", no_control=True))
    if g("sleep_posture", False):
        out.append(_make("sleep_posture", "SLEEP POSTURE DETECTED", 3, 90, "Head down + eyes closed"))
    if g("driver_state") == "MICROSLEEP":
        out.append(_make("microsleep", "MICROSLEEP", 3, 80, "Eyes closed too long"))
    if g("drop_alert", False):
        out.append(_make("head_drop", "HEAD DROP - WAKE UP!", 3, 70, f"Head down for {down_s:.1f}s"))
    if hands_level >= 1:
        sev = {1: 18, 2: 38, 3: 62}[hands_level]
        out.append(_make(f"hands_{hands_level}", HANDS_TITLES[hands_level], hands_level, sev,
                         f"Hands off the wheel - {g('hands_off_s', 0.0):.1f}s"))
    if status == HEAD_NODDING:
        out.append(_make("head_nodding", "HEAD NODDING", 2, 50, f"{nods} nods in 60 s"))
    if g("driver_state") == "DROWSY":
        out.append(_make("drowsy", "DROWSY", 2, 45, "Eyes closed"))
    if g("phone_critical", False):
        out.append(_make("phone_critical", "PHONE USE - EYES ON THE ROAD!", 3, 35, f"Eyes open, looking down {down_s:.1f}s"))
    elif g("phone_distraction", False) and not phone_seen:
        out.append(_make("phone_distraction", "PHONE DISTRACTION", 1, 25, f"Head down {down_s:.1f}s, eyes open"))
    if status == HEAD_DOWN and down_s >= HEAD_WARN_S and not g("phone_distraction", False):
        out.append(_make("head_down", "HEAD DOWN", 1, 10, f"{down_s:.1f}s - lift your head"))
    if g("is_yawning", False):
        out.append(_make("yawning", "YAWNING DETECTED", 1, 8, "Yawn"))
    away = float(g("last_away", 0.0) or 0.0)
    suppress = bool(g("sleep_posture", False) or g("drop_alert", False) or g("phone_critical", False) or g("no_control", False))
    if away > AWAY_BANNER_S and not suppress and cause_name not in (PHONE, SLEEP):
        out.append(_make("eyes_off_road", "EYES ON ROAD", 1, 6, f"{away:.1f}s"))
    if extra is not None:
        for sev, title, sub, _col, _alpha in extra.banners(now, 1.0, skip_phone=bool(g("phone_critical", False))):
            code = "extra_" + title.lower().replace(" ", "_")[:24]
            out.append(_make(code, title, _level_from_extra_severity(sev), sev, sub))
    return out


def compute_alert(m, now: float = 0.0) -> Alert | None:
    """L'alerte la plus grave : niveau le plus haut d'abord, puis rang interne. None s'il n'y en a pas."""
    alerts = candidate_alerts(m, now)
    if not alerts:
        return None
    return max(alerts, key=lambda a: (a.no_control, a.level, a.severity))
