"""Statistiques : séries d'états simulées (plan, section 9)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.state import Alert, UiState  # noqa: E402
from cockpit.stats import StatsTracker, fmt_mmss  # noqa: E402


def run(tracker, seconds, fps=10, t0=0.0, **fields):
    """Fait tourner `seconds` secondes d'un même état ; renvoie l'horloge finale."""
    n = int(seconds * fps)
    t = t0
    for _ in range(n):
        t += 1.0 / fps
        tracker.update(UiState(face=True, **fields), t)
    return t


def test_normal_minute_is_fully_attentive():
    st = StatsTracker()
    run(st, 60)
    s = st.snapshot()
    assert abs(s["duration_s"] - 60) < 0.2 and s["attentive_pct"] == 100.0 and s["score"] == 100.0
    assert s["alerts"] == {1: 0, 2: 0, 3: 0}


def test_drowsy_10s_counts_time_and_alert_once():
    st = StatsTracker()
    t = run(st, 60)
    alert = Alert(code="drowsy", message="DROWSY!", level=2)
    run(st, 10, t0=t, driver_state="DROWSY", alert=alert)
    s = st.snapshot()
    assert abs(s["drowsy_s"] - 10) < 0.2
    assert s["alerts"] == {1: 0, 2: 1, 3: 0}            # un seul début d'alerte, pas dix
    assert s["attentive_pct"] < 90 and s["score"] < 100


def test_three_hands_off_episodes():
    st = StatsTracker()
    t = 0.0
    for _ in range(3):
        t = run(st, 5, t0=t)
        t = run(st, 4, t0=t, hands_level=1, alert=Alert(code="hands_1", message="HANDS OFF WHEEL!", level=1))
    s = st.snapshot()
    assert s["hands_episodes"] == 3 and abs(s["hands_off_s"] - 12) < 0.3
    assert s["alerts"][1] == 3


def test_face_lost_is_outside_denominator():
    st = StatsTracker()
    t = run(st, 20)
    for _ in range(50):                                   # 5 s sans visage
        t += 0.1
        st.update(UiState(face=False, driver_state="NO FACE"), t)
    s = st.snapshot()
    assert abs(s["no_face_s"] - 5) < 0.2 and s["attentive_pct"] == 100.0 and abs(s["evaluated_s"] - 20) < 0.2


def test_rear_lost_hands_time_does_not_grow():
    st = StatsTracker()
    run(st, 5, hands_level=1, rear_ok=False)
    assert st.snapshot()["hands_off_s"] == 0.0


def test_big_gap_is_capped_to_one_second():
    st = StatsTracker()
    st.update(UiState(face=True), 0.0)
    st.update(UiState(face=True), 30.0)
    assert st.snapshot()["duration_s"] == 1.0


def test_calibration_not_counted():
    st = StatsTracker()
    run(st, 5, calibrating=True)
    s = st.snapshot()
    assert s["evaluated_s"] == 0.0 and s["alerts"] == {1: 0, 2: 0, 3: 0}


def test_microsleep_nods_yawns():
    st = StatsTracker()
    t = run(st, 2)
    t = run(st, 1, t0=t, driver_state="MICROSLEEP")
    t = run(st, 1, t0=t)
    t = run(st, 1, t0=t, driver_state="MICROSLEEP")
    assert st.snapshot()["microsleeps"] == 2
    st.update(UiState(face=True, nods_60s=1, yawn_count=1), t + 0.1)
    st.update(UiState(face=True, nods_60s=2, yawn_count=1), t + 0.2)
    st.update(UiState(face=True, nods_60s=1, yawn_count=2), t + 0.3)      # un hochement sort de la fenêtre de 60 s
    s = st.snapshot()
    assert s["nods"] == 2 and s["yawns"] == 2


def test_timeline_one_value_per_second_and_score_bounds():
    st = StatsTracker()
    t = run(st, 5)
    run(st, 3, t0=t, alert=Alert(code="x", message="X!", level=3))
    s = st.snapshot()
    assert 6 <= len(s["timeline"]) <= 8 and max(s["timeline"]) == 3
    bad = StatsTracker()
    run(bad, 60, driver_state="MICROSLEEP", head_status="HEAD_DROP", hands_level=1, distraction=True,
        alert=Alert(code="m", message="M!", level=3))
    assert 0.0 <= bad.snapshot()["score"] < 50.0


def test_fmt_mmss():
    assert fmt_mmss(0) == "00:00" and fmt_mmss(125.9) == "02:05"
