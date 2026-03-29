"""Simple JSON-backed visit log keyed by patient username (coursework demo — not an EHR)."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

RECORDS_PATH = Path(__file__).resolve().parent / "data" / "patient_records.json"

_VALID_USER = re.compile(r"^[a-zA-Z0-9._-]{2,40}$")


def validate_username(username: str) -> tuple[bool, str]:
    u = username.strip()
    if not u:
        return False, "Enter a patient username to save visits."
    if not _VALID_USER.match(u):
        return False, "Use 2–40 characters: letters, numbers, dot, underscore, or hyphen."
    return True, u


def _load() -> dict[str, Any]:
    if not RECORDS_PATH.is_file():
        return {"patients": {}}
    with open(RECORDS_PATH, encoding="utf-8") as f:
        return json.load(f)


def _save(data: dict[str, Any]) -> None:
    RECORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RECORDS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def ensure_patient(username: str) -> dict[str, Any]:
    data = _load()
    key = username.strip()
    if key not in data["patients"]:
        data["patients"][key] = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "visits": [],
        }
        _save(data)
    return data["patients"][key]


def append_visit(
    username: str,
    *,
    study_id: str,
    body_part: str,
    plain_summary: str,
    predictions_snapshot: list[dict[str, Any]],
) -> None:
    data = _load()
    key = username.strip()
    if key not in data["patients"]:
        ensure_patient(key)
        data = _load()
    visit = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "study_id": study_id,
        "body_part": body_part,
        "plain_summary": plain_summary,
        "top_findings": predictions_snapshot,
    }
    data["patients"][key]["visits"].append(visit)
    _save(data)


def list_visits(username: str, limit: int = 8) -> list[dict[str, Any]]:
    data = _load()
    key = username.strip()
    if key not in data["patients"]:
        return []
    visits = data["patients"][key]["visits"]
    return visits[-limit:][::-1]


def all_visits_chronological(username: str) -> list[dict[str, Any]]:
    """Oldest first (for tables)."""
    data = _load()
    key = username.strip()
    if key not in data["patients"]:
        return []
    return list(data["patients"][key]["visits"])
