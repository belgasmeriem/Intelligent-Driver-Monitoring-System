from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QByteArray, QTimeZone

from .config import ROOT

SETTINGS_FILE = ROOT / "profiles" / "settings.json"

COUNTRIES = [
    ("System default", ""),
    ("Morocco", "Africa/Casablanca"),
    ("Algeria", "Africa/Algiers"),
    ("Tunisia", "Africa/Tunis"),
    ("Egypt", "Africa/Cairo"),
    ("France", "Europe/Paris"),
    ("Spain", "Europe/Madrid"),
    ("Germany", "Europe/Berlin"),
    ("Italy", "Europe/Rome"),
    ("Belgium", "Europe/Brussels"),
    ("United Kingdom", "Europe/London"),
    ("Turkey", "Europe/Istanbul"),
    ("Saudi Arabia", "Asia/Riyadh"),
    ("United Arab Emirates", "Asia/Dubai"),
    ("India", "Asia/Kolkata"),
    ("China", "Asia/Shanghai"),
    ("Japan", "Asia/Tokyo"),
    ("Canada (Toronto)", "America/Toronto"),
    ("United States (New York)", "America/New_York"),
]

DEFAULTS = {
    "driver_name": "Guest",
    "timezone": "",
    "clock_24h": True,
    "show_status_chips": True,
}


def load() -> dict:
    data = dict(DEFAULTS)
    if SETTINGS_FILE.is_file():
        try:
            raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            for k in DEFAULTS:
                if k in raw and isinstance(raw[k], type(DEFAULTS[k])):
                    data[k] = raw[k]
        except (OSError, ValueError):
            pass
    return data


def save(data: dict) -> None:
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps({k: data[k] for k in DEFAULTS}, indent=2), encoding="utf-8")
    except OSError:
        pass


def make_timezone(tz_id: str) -> QTimeZone:
    if tz_id:
        tz = QTimeZone(QByteArray(tz_id.encode()))
        if tz.isValid():
            return tz
    return QTimeZone.systemTimeZone()