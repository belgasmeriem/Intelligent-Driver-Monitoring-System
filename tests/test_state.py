"""Contrat d'état : champs et valeurs par défaut (plan, section 6.1)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cockpit.state import Alert, UiState  # noqa: E402


def test_defaults_are_safe():
    s = UiState()
    assert s.front_frame is None and s.rear_frame is None
    assert s.level == 0 and s.alert is None and s.stats is None
    assert s.hands_on is None


def test_level_follows_alert():
    s = UiState(alert=Alert(code="a", message="A!", level=2))
    assert s.level == 2


def test_contract_fields_present():
    required = {"front_frame", "rear_frame", "front_ok", "rear_ok", "rear_requested", "fps", "driver_state", "yaw",
                "pitch", "head_down_s", "ear", "mar", "yawn_count", "gaze", "cause", "hands_on", "hands_off_s",
                "rear_lost", "fatigue", "attention", "sleep_risk", "nods_60s", "alert", "sound_enabled", "stats"}
    assert required <= set(UiState.__dataclass_fields__)
