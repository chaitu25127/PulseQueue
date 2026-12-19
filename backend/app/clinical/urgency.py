"""Urgency scale helpers and deterministic queue ordering."""
from __future__ import annotations

from .thresholds import URGENCY


def urgency_label(level: int | None) -> str:
    if level is None:
        return "Unassigned"
    return URGENCY[int(level)]["label"]


def urgency_meta(level: int | None) -> dict:
    if level is None:
        return {"level": None, "label": "Unassigned", "short": "—", "hint": "", "color": "gray"}
    meta = dict(URGENCY[int(level)])
    meta["level"] = int(level)
    return meta


def urgency_options() -> list[dict]:
    return [urgency_meta(level) for level in sorted(URGENCY)]


def queue_sort_key(item: dict) -> tuple:
    """Deterministic queue order.

    1. effective urgency (staff override wins over machine urgency); 1 = most urgent
    2. staff-pinned patients first within the same urgency band
    3. calibrated expected urgency (lower = sicker) -> higher-risk patient first in band
    4. arrival time (earlier first) then patient_id (stable total order)
    """
    override = item.get("override") or {}
    return (
        int(item["effective_urgency"]),
        0 if override.get("pin_to_top") else 1,
        float(item.get("expected_level", 3.0)),
        str(item.get("arrival_at", "")),
        str(item.get("patient_id", "")),
    )
