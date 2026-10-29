"""Alertes : « ! » à la fin, niveau, priorité (plan, sections 6.2 et 9)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.alert_mapping import HANDS_TITLES, candidate_alerts, compute_alert, with_exclamation  # noqa: E402


def mon(**kw):
    base = dict(no_control=False, sleep_posture=False, drop_alert=False, phone_critical=False,
                phone_distraction=False, hands_level=0, hands_off_s=0.0, driver_state="NORMAL", is_yawning=False,
                last_away=0.0, hd_state=NS(status="OK", down_s=0.0, nods_in_window=0),
                cause=NS(cause="NONE"), extra=None)
    base.update(kw)
    return NS(**base)


def test_exclamation_added_once():
    assert with_exclamation("HEAD DOWN") == "HEAD DOWN!"
    assert with_exclamation("TAKE THE WHEEL!") == "TAKE THE WHEEL!"
    assert with_exclamation("  DROWSY ") == "DROWSY!"


def test_no_alert_is_none():
    assert compute_alert(mon()) is None


def test_every_message_ends_with_exclamation():
    cases = [mon(no_control=True), mon(sleep_posture=True), mon(drop_alert=True), mon(phone_critical=True),
             mon(phone_distraction=True), mon(driver_state="DROWSY"), mon(driver_state="MICROSLEEP"),
             mon(is_yawning=True), mon(last_away=2.0), mon(hands_level=1), mon(hands_level=2), mon(hands_level=3),
             mon(hd_state=NS(status="HEAD_NODDING", down_s=0.0, nods_in_window=2)),
             mon(hd_state=NS(status="HEAD_DOWN", down_s=2.0, nods_in_window=0))]
    for m in cases:
        a = compute_alert(m)
        assert a is not None and a.message.endswith("!"), a


def test_levels_and_blink():
    assert compute_alert(mon(hands_level=1)).level == 1
    a2 = compute_alert(mon(hands_level=2))
    assert a2.level == 2 and a2.blink_s == 1.0
    a3 = compute_alert(mon(hands_level=3))
    assert a3.level == 3 and a3.blink_s == 0.5
    nc = compute_alert(mon(no_control=True))
    assert nc.no_control and nc.level == 3 and nc.blink_s == 0.25


def test_hands_messages_match_wheel_py():
    assert [HANDS_TITLES[i] for i in (1, 2, 3)] == ["HANDS OFF WHEEL", "TAKE THE WHEEL!", "TAKE THE WHEEL NOW!"]
    assert compute_alert(mon(hands_level=1)).message == "HANDS OFF WHEEL!"


def test_most_serious_wins_when_simultaneous():
    m = mon(no_control=True, sleep_posture=True, hands_level=3,
            hd_state=NS(status="HEAD_NODDING", down_s=0.0, nods_in_window=3))
    assert compute_alert(m).code == "no_control"
    assert len(candidate_alerts(m)) >= 3
    m2 = mon(hands_level=1, hd_state=NS(status="HEAD_NODDING", down_s=0.0, nods_in_window=2))
    assert compute_alert(m2).code == "head_nodding"      # niveau 2 devant niveau 1


def test_phone_not_duplicated_when_extra_sees_phone():
    extra = NS(phone_active=True, banners=lambda now, blink, skip_phone=False: [(26, "PHONE CALL", "x", None, 0.6)])
    m = mon(phone_distraction=True, extra=extra)
    codes = [a.message for a in candidate_alerts(m)]
    assert "PHONE DISTRACTION!" not in codes and "PHONE CALL!" in codes


def test_extra_levels():
    mk = lambda sev, title: NS(phone_active=False, banners=lambda now, blink, skip_phone=False: [(sev, title, "", None, 1)])
    assert compute_alert(mon(extra=mk(44, "SMOKING - PUT IT OUT!"))).level == 3
    assert compute_alert(mon(extra=mk(30, "DRINKING - BOTH HANDS ON THE WHEEL!"))).level == 2
    assert compute_alert(mon(extra=mk(12, "DRINKING"))).message == "DRINKING!"
