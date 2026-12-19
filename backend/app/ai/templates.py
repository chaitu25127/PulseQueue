"""Deterministic, always-safe English explanation templates.

A template is ALWAYS built first for every score. Gemini may refine it later, but
only if the guardrail accepts the refined sentence; otherwise the template stands.
Templates contain no diagnosis, no drugs/doses and only facts from the score.
"""
from __future__ import annotations

from ..clinical.urgency import urgency_label

MAX_TEMPLATE_LEN = 260

# Plain-English names for clinical shorthand found in vital labels, so the
# one-line reason stays readable for non-clinical staff.
_PLAIN_TERMS = (
    ("SpO2", "oxygen level"),
    ("Systolic BP", "blood pressure"),
    ("Diastolic BP", "blood pressure (bottom)"),
    ("Respiratory rate", "breathing rate"),
    ("SBP", "blood pressure"),
    ("RR", "breathing rate"),
    ("HR", "heart rate"),
    ("Consciousness", "alertness"),
)


def _plain(label: str) -> str:
    out = str(label)
    for short, full in _PLAIN_TERMS:
        out = out.replace(short, full)
    return out


def _parts(facts: dict) -> list[str]:
    parts: list[str] = []

    rf = [str(x) for x in (facts.get("red_flag_labels") or [])]
    if rf:
        parts.append(", ".join(rf[:2]) + " (red flag)")

    crit = [_plain(x) for x in (facts.get("critical_labels") or [])]
    if crit:
        parts.append("critical sign: " + ", ".join(crit[:2]))

    if facts.get("trend_summary"):
        parts.append("worsening compared with the last reading")

    mc = [_plain(x) for x in (facts.get("missing_core_labels") or [])]
    if mc:
        parts.append(f"{len(mc)} core vitals missing ({', '.join(mc[:3])})")

    if not parts:
        cc = facts.get("complaint_category")
        if cc:
            parts.append(f"main complaint ({cc})")
    return parts


def _priority_phrase(urgency: int) -> str:
    label = urgency_label(urgency)
    return label if label.lower().endswith("priority") else f"{label} priority"


def build_template_reason(lang: str, urgency: int, facts: dict) -> str:
    """One plain-English sentence. `lang` is accepted for caller compatibility;
    explanations are English-only."""
    prefix = f"{_priority_phrase(urgency)}: "
    suffix = " - clinician review."
    parts = _parts(facts)
    if not parts:
        return (prefix + "no red flags or critical readings; routine review in queue order" + suffix)[:MAX_TEMPLATE_LEN]

    selected: list[str] = []
    for p in parts:
        cand = prefix + "; ".join(selected + [p]) + suffix
        if len(cand) <= MAX_TEMPLATE_LEN:
            selected.append(p)
    if not selected:
        return (prefix + parts[0] + suffix)[:MAX_TEMPLATE_LEN]
    return prefix + "; ".join(selected) + suffix
