from __future__ import annotations

import json
from datetime import datetime

from .config import ROOT

HISTORY_FILE = ROOT / "profiles" / "sessions.json"
KEEP = 60
MIN_DURATION_S = 10.0


def load() -> list[dict]:
    if not HISTORY_FILE.is_file():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e for e in data if isinstance(e, dict) and "id" in e] if isinstance(data, list) else []


def entry(driver: str, stats: dict) -> dict:
    return {
        "id": str(stats["started_ts"]),
        "driver": driver,
        "started": stats["started_at"],
        "duration_s": round(stats["duration_s"], 1),
        "score": round(stats["score"], 1),
        "attentive_pct": round(stats["attentive_pct"], 1),
        "alerts": {str(k): v for k, v in stats["alerts"].items()},
        "microsleeps": stats["microsleeps"],
        "distraction_s": round(stats["distraction_s"], 1),
        "saved": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def upsert(item: dict) -> None:
    items = [e for e in load() if e["id"] != item["id"]]
    items.append(item)
    items = items[-KEEP:]
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        HISTORY_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")
    except OSError:
        pass


def save_session(driver: str, stats: dict | None) -> None:
    if stats and stats["duration_s"] >= MIN_DURATION_S:
        upsert(entry(driver, stats))