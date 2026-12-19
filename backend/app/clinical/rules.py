"""Deterministic clinical rules: validation, NEWS2, qSOFA, safety floors, trends.

These functions never call an LLM and never diagnose. They raise priority through
explicit, versioned safety floors that the ML model cannot override downward.
"""
from __future__ import annotations

from typing import Any

from . import thresholds as T


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt_num(value: Any) -> str:
    if value is None:
        return "—"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(f - round(f)) < 1e-9:
        return str(int(round(f)))
    return f"{f:.1f}"


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---------------------------------------------------------------------------
# Intake validation
# ---------------------------------------------------------------------------
def validate_intake(data: dict, *, require_vitals: bool = False) -> dict:
    """Validate demographic + physiological data. Missing values are allowed;
    physiologically impossible values are rejected with explicit messages."""
    errors: list[dict] = []

    age = data.get("age")
    if not isinstance(age, int) or isinstance(age, bool):
        errors.append({"field": "age", "message": "Age must be a whole number of years."})
    elif not (T.AGE_RANGE[0] <= age <= T.AGE_RANGE[1]):
        errors.append({
            "field": "age",
            "message": f"Age {age} is outside the supported adult range {T.AGE_RANGE[0]}-{T.AGE_RANGE[1]}.",
        })

    sex = data.get("sex")
    if sex not in T.SEXES:
        errors.append({"field": "sex", "message": f"Sex must be one of: {', '.join(T.SEXES)}."})

    complaint = data.get("complaint_text")
    if not isinstance(complaint, str) or not complaint.strip():
        errors.append({"field": "complaint_text", "message": "Complaint text is required."})
    elif len(complaint) > 600:
        errors.append({"field": "complaint_text", "message": "Complaint text must be 600 characters or fewer."})

    history = data.get("history") or []
    if not isinstance(history, list):
        errors.append({"field": "history", "message": "History must be a list of known history flags."})
    else:
        unknown = [h for h in history if h not in T.HISTORY_FLAGS]
        if unknown:
            errors.append({
                "field": "history",
                "message": f"Unknown history flag(s): {', '.join(map(str, unknown))}. Allowed: {', '.join(T.HISTORY_FLAGS)}.",
            })

    vitals = dict(data.get("vitals") or {})
    for key, (lo, hi) in T.VITAL_RANGES.items():
        val = vitals.get(key)
        if val is None:
            continue
        if not _is_number(val) or val != val:  # NaN guard
            errors.append({"field": f"vitals.{key}", "message": f"{T.VITAL_LABELS[key]} must be a number."})
            continue
        if not (lo <= float(val) <= hi):
            errors.append({
                "field": f"vitals.{key}",
                "message": (
                    f"{T.VITAL_LABELS[key]} {fmt_num(val)} {T.VITAL_UNITS[key]} is outside the plausible range "
                    f"({fmt_num(lo)}-{fmt_num(hi)} {T.VITAL_UNITS[key]}). Check the reading and re-enter."
                ),
            })

    cons = vitals.get("consciousness")
    if cons is not None and cons not in T.CONSCIOUSNESS:
        errors.append({
            "field": "vitals.consciousness",
            "message": f"Consciousness must be one of: {', '.join(T.CONSCIOUSNESS)}.",
        })
    on_ox = vitals.get("on_oxygen")
    if on_ox is not None and not isinstance(on_ox, bool):
        errors.append({"field": "vitals.on_oxygen", "message": "on_oxygen must be true or false."})

    sbp, dbp = vitals.get("sbp"), vitals.get("dbp")
    if _is_number(sbp) and _is_number(dbp) and dbp >= sbp:
        errors.append({
            "field": "vitals.dbp",
            "message": f"Diastolic BP ({fmt_num(dbp)}) must be lower than systolic BP ({fmt_num(sbp)}).",
        })

    if not errors:
        # drop fields irrelevant to scoring before missingness computation
        clean_vitals = {k: vitals.get(k) for k in T.ALL_VITALS}
        if require_vitals and all(clean_vitals.get(k) is None for k in T.VITAL_RANGES):
            errors.append({
                "field": "vitals",
                "message": "At least one vital sign value is required for a new reading.",
            })
        else:
            missing_core = [k for k in T.CORE_VITALS if clean_vitals.get(k) is None]
            missing_any = [k for k in T.ALL_VITALS if clean_vitals.get(k) is None]
            present = len(T.ALL_VITALS) - len(missing_any)
            return {
                "ok": True,
                "errors": [],
                "missing_core": missing_core,
                "missing_any": missing_any,
                "completeness": round(present / len(T.ALL_VITALS), 3),
                "clean_vitals": clean_vitals,
            }

    missing_core = [k for k in T.CORE_VITALS if vitals.get(k) is None]
    missing_any = [k for k in T.ALL_VITALS if vitals.get(k) is None]
    return {
        "ok": False,
        "errors": errors,
        "missing_core": missing_core,
        "missing_any": missing_any,
        "completeness": round((len(T.ALL_VITALS) - len(missing_any)) / len(T.ALL_VITALS), 3),
    }


# ---------------------------------------------------------------------------
# NEWS2
# ---------------------------------------------------------------------------
def _rr_score(v: float) -> int:
    if v <= 8: return 3
    if v <= 11: return 1
    if v <= 20: return 0
    if v <= 24: return 2
    return 3


def _spo2_score(v: float) -> int:
    # Scale 1 (Scale 2 for hypercapnic respiratory failure is out of scope; documented limitation)
    if v <= 91: return 3
    if v <= 93: return 2
    if v <= 95: return 1
    return 0


def _sbp_score(v: float) -> int:
    if v <= 90: return 3
    if v <= 100: return 2
    if v <= 110: return 1
    if v <= 219: return 0
    return 3


def _hr_score(v: float) -> int:
    if v <= 40: return 3
    if v <= 50: return 1
    if v <= 90: return 0
    if v <= 110: return 1
    if v <= 130: return 2
    return 3


def _temp_score(v: float) -> int:
    if v <= 35.0: return 3
    if v <= 36.0: return 1
    if v <= 38.0: return 0
    if v <= 39.0: return 1
    return 2


def compute_news2(vitals: dict) -> dict:
    """NEWS2 total over available parameters. Missing parameters are NOT imputed;
    the score is flagged partial. Total is None when no parameter is available."""
    components: dict[str, int] = {}
    missing: list[str] = []
    assumed_air = False

    if vitals.get("rr") is not None:
        components["rr"] = _rr_score(float(vitals["rr"]))
    else:
        missing.append("rr")
    if vitals.get("spo2") is not None:
        components["spo2"] = _spo2_score(float(vitals["spo2"]))
    else:
        missing.append("spo2")
    if vitals.get("on_oxygen") is None:
        missing.append("on_oxygen")
        assumed_air = True
        components["on_oxygen"] = 0
    else:
        components["on_oxygen"] = 2 if vitals["on_oxygen"] else 0
    if vitals.get("sbp") is not None:
        components["sbp"] = _sbp_score(float(vitals["sbp"]))
    else:
        missing.append("sbp")
    if vitals.get("hr") is not None:
        components["hr"] = _hr_score(float(vitals["hr"]))
    else:
        missing.append("hr")
    if vitals.get("consciousness") is not None:
        components["consciousness"] = 0 if vitals["consciousness"] == "alert" else 3
    else:
        missing.append("consciousness")
    if vitals.get("temp_c") is not None:
        components["temp_c"] = _temp_score(float(vitals["temp_c"]))
    else:
        missing.append("temp_c")

    measured = sum(
        1 for k in ("rr", "spo2", "sbp", "hr", "consciousness", "temp_c") if vitals.get(k) is not None
    )
    if measured == 0:
        # no physiological parameter measured at all (e.g. partial intake with no vitals yet):
        # NEWS2 is unknown, NOT zero — the assumed room-air component must not create a score.
        components = {}
        total = None
    else:
        total = sum(components.values())
    if total is None:
        band = "unknown"
    elif total >= T.NEWS2_HIGH_THRESHOLD:
        band = "high"
    elif total >= T.NEWS2_MEDIUM_THRESHOLD:
        band = "medium"
    else:
        band = "low"

    return {
        "total": total,
        "components": components,
        "missing": missing,
        "partial": bool(missing) and total is not None,
        "band": band,
        "any_three": any(v == 3 for v in components.values()),
        "assumed_air": assumed_air,
    }


# ---------------------------------------------------------------------------
# qSOFA
# ---------------------------------------------------------------------------
def compute_qsofa(vitals: dict) -> dict:
    components: dict[str, int] = {}
    missing: list[str] = []
    if vitals.get("rr") is not None:
        components["rr"] = 1 if float(vitals["rr"]) >= 22 else 0
    else:
        missing.append("rr")
    if vitals.get("sbp") is not None:
        components["sbp"] = 1 if float(vitals["sbp"]) <= 100 else 0
    else:
        missing.append("sbp")
    if vitals.get("consciousness") is not None:
        components["consciousness"] = 1 if vitals["consciousness"] != "alert" else 0
    else:
        missing.append("consciousness")
    score = sum(components.values()) if components else None
    return {
        "score": score,
        "components": components,
        "missing": missing,
        "partial": bool(missing) and score is not None,
        "positive": bool(score is not None and score >= 2),
    }


# ---------------------------------------------------------------------------
# Critical vitals
# ---------------------------------------------------------------------------
def critical_vitals(vitals: dict) -> list[dict]:
    """Returns list of {code, label, level}. level 1 = extreme, 2 = critical."""
    out: list[dict] = []
    c = T.CRITICAL_VITAL

    spo2 = vitals.get("spo2")
    if spo2 is not None:
        if spo2 <= c["spo2_extreme_low"]:
            out.append({"code": "spo2_extreme_low", "label": f"very low SpO2 {fmt_num(spo2)}%", "level": 1})
        elif spo2 <= c["spo2_low"]:
            out.append({"code": "spo2_low", "label": f"low SpO2 {fmt_num(spo2)}%", "level": 2})

    rr = vitals.get("rr")
    if rr is not None:
        if rr >= c["rr_extreme_high"]:
            out.append({"code": "rr_extreme_high", "label": f"very high RR {fmt_num(rr)}/min", "level": 1})
        elif rr >= c["rr_high"]:
            out.append({"code": "rr_high", "label": f"high RR {fmt_num(rr)}/min", "level": 2})

    sbp = vitals.get("sbp")
    if sbp is not None:
        if sbp <= c["sbp_extreme_low"]:
            out.append({"code": "sbp_extreme_low", "label": f"very low SBP {fmt_num(sbp)} mmHg", "level": 1})
        elif sbp <= c["sbp_low"]:
            out.append({"code": "sbp_low", "label": f"low SBP {fmt_num(sbp)} mmHg", "level": 2})

    hr = vitals.get("hr")
    if hr is not None:
        if hr <= c["hr_extreme_low"] or hr >= c["hr_extreme_high"]:
            out.append({"code": "hr_extreme", "label": f"extreme HR {fmt_num(hr)} bpm", "level": 1})
        elif hr <= c["hr_low"] or hr >= c["hr_high"]:
            out.append({"code": "hr_high_low", "label": f"abnormal HR {fmt_num(hr)} bpm", "level": 2})

    temp = vitals.get("temp_c")
    if temp is not None:
        if temp <= c["temp_extreme_low"] or temp >= c["temp_extreme_high"]:
            out.append({"code": "temp_extreme", "label": f"extreme temperature {fmt_num(temp)}°C", "level": 1})
        elif temp <= c["temp_low"] or temp >= c["temp_high"]:
            out.append({"code": "temp_abnormal", "label": f"abnormal temperature {fmt_num(temp)}°C", "level": 2})

    cons = vitals.get("consciousness")
    if cons in T.CRITICAL_CONSCIOUSNESS:
        lvl = 1 if cons in T.EXTREME_CONSCIOUSNESS else 2
        out.append({"code": f"consciousness_{cons}", "label": f"reduced consciousness ({cons})", "level": lvl})

    return out


def build_clinical_context(vitals: dict) -> dict:
    missing_core = [k for k in T.CORE_VITALS if vitals.get(k) is None]
    missing_any = [k for k in T.ALL_VITALS if vitals.get(k) is None]
    return {
        "news2": compute_news2(vitals),
        "qsofa": compute_qsofa(vitals),
        "critical_vitals": critical_vitals(vitals),
        "missing_core": missing_core,
        "missing_any": missing_any,
        "completeness": round((len(T.ALL_VITALS) - len(missing_any)) / len(T.ALL_VITALS), 3),
    }


# ---------------------------------------------------------------------------
# Trend between consecutive readings
# ---------------------------------------------------------------------------
def compute_trend(prev_vitals: dict, new_vitals: dict, prev_news2: int | None,
                  new_news2: int | None, prev_machine_urgency: int | None) -> dict:
    triggers: list[dict] = []
    changes: list[str] = []
    deltas: dict[str, dict] = {}

    def cmp_trigger(key: str, rule: str, label: str, amount: float, *, kind: str) -> None:
        old, new = prev_vitals.get(key), new_vitals.get(key)
        if old is None or new is None:
            return
        old_f, new_f = float(old), float(new)
        deltas[key] = {"from": old_f, "to": new_f, "delta": round(new_f - old_f, 2)}
        hit = False
        if rule == "spo2_drop":
            hit = (old_f - new_f) >= amount
        elif rule in ("rr_rise", "hr_rise", "temp_rise"):
            hit = (new_f - old_f) >= amount
        elif rule == "sbp_drop":
            hit = (old_f - new_f) >= amount
        if hit:
            triggers.append({"rule": rule, "label": label, "from": old_f, "to": new_f})
            changes.append(f"{label} {fmt_num(old_f)}→{fmt_num(new_f)}")

    cmp_trigger("spo2", "spo2_drop", "SpO2", T.TREND["spo2_drop"], kind="drop")
    cmp_trigger("rr", "rr_rise", "RR", T.TREND["rr_rise"], kind="rise")
    cmp_trigger("sbp", "sbp_drop", "SBP", T.TREND["sbp_drop"], kind="drop")
    cmp_trigger("hr", "hr_rise", "HR", T.TREND["hr_rise"], kind="rise")
    cmp_trigger("temp_c", "temp_rise", "Temp", T.TREND["temp_rise"], kind="rise")

    old_c, new_c = prev_vitals.get("consciousness"), new_vitals.get("consciousness")
    if old_c in T.CONSCIOUSNESS_ORD and new_c in T.CONSCIOUSNESS_ORD:
        deltas["consciousness"] = {"from": old_c, "to": new_c}
        if T.CONSCIOUSNESS_ORD[new_c] > T.CONSCIOUSNESS_ORD[old_c]:
            triggers.append({"rule": "consciousness_worse", "label": "Consciousness", "from": old_c, "to": new_c})
            changes.append(f"consciousness {old_c}→{new_c}")

    if prev_news2 is not None and new_news2 is not None:
        deltas["news2"] = {"from": prev_news2, "to": new_news2, "delta": new_news2 - prev_news2}
        if (new_news2 - prev_news2) >= T.TREND["news2_rise"]:
            triggers.append({"rule": "news2_rise", "label": "NEWS2", "from": prev_news2, "to": new_news2})
            changes.append(f"NEWS2 {prev_news2}→{new_news2}")

    deteriorating = bool(triggers)
    escalation_level = None
    if deteriorating and prev_machine_urgency is not None:
        escalation_level = max(1, int(prev_machine_urgency) - T.TREND["escalation_steps"])

    return {
        "has_previous": True,
        "deltas": deltas,
        "triggers": triggers,
        "changes": changes,
        "deteriorating": deteriorating,
        "change_summary": ", ".join(changes) if changes else None,
        "escalation_level": escalation_level,
    }


# ---------------------------------------------------------------------------
# Deterministic safety floors
# ---------------------------------------------------------------------------
def apply_safety_floors(
    ml_level: int,
    *,
    red_flags: list[str],
    clinical: dict,
    trend: dict | None = None,
    previous_machine_urgency: int | None = None,
) -> dict:
    """Apply deterministic floors. machine_urgency = min(ml_level, strongest floor).
    Floors can only raise priority. Returns the full decision trail."""
    triggers: list[dict] = []
    red_flags = list(dict.fromkeys(red_flags or []))
    critical = clinical.get("critical_vitals") or []
    news2 = clinical.get("news2") or {}
    qsofa = clinical.get("qsofa") or {}
    missing_core = clinical.get("missing_core") or []

    if red_flags:
        if len(red_flags) >= 2:
            triggers.append({
                "rule": "red_flag_multiple", "level": T.FLOOR_LEVELS["red_flag_multiple"],
                "detail": "multiple red flags: " + ", ".join(red_flags),
            })
        else:
            triggers.append({
                "rule": "red_flag_single", "level": T.FLOOR_LEVELS["red_flag_single"],
                "detail": "red flag: " + red_flags[0],
            })
        if critical:
            triggers.append({
                "rule": "red_flag_plus_critical_vital", "level": T.FLOOR_LEVELS["red_flag_plus_critical_vital"],
                "detail": "red flag with a critical vital sign",
            })

    if critical:
        worst = min(int(c["level"]) for c in critical)
        triggers.append({
            "rule": "critical_vital", "level": worst,
            "detail": "; ".join(c["label"] for c in critical),
        })
        if len(critical) >= 2:
            triggers.append({
                "rule": "multiple_critical_vitals", "level": T.FLOOR_LEVELS["multiple_critical_vitals"],
                "detail": f"{len(critical)} critical vital signs",
            })

    total = news2.get("total")
    if total is not None:
        if total >= T.NEWS2_CRITICAL_THRESHOLD:
            triggers.append({
                "rule": "news2_critical", "level": T.FLOOR_LEVELS["news2_critical"],
                "detail": f"NEWS2 {total} (>= {T.NEWS2_CRITICAL_THRESHOLD})",
            })
        elif total >= T.NEWS2_HIGH_THRESHOLD:
            triggers.append({
                "rule": "news2_high", "level": T.FLOOR_LEVELS["news2_high"],
                "detail": f"NEWS2 {total} (>= {T.NEWS2_HIGH_THRESHOLD})",
            })

    if qsofa.get("positive"):
        triggers.append({
            "rule": "qsofa_positive", "level": T.FLOOR_LEVELS["qsofa_positive"],
            "detail": f"qSOFA {qsofa.get('score')} (>= 2)",
        })

    if len(missing_core) >= T.MISSING_CORE_COUNT_FLOOR:
        triggers.append({
            "rule": "missing_core_vitals", "level": T.FLOOR_LEVELS["missing_core_vitals"],
            "detail": f"{len(missing_core)} of 5 core vitals missing ({', '.join(missing_core)})",
        })
    elif "spo2" in missing_core or "rr" in missing_core:
        missing_key = [k for k in ("spo2", "rr") if k in missing_core]
        triggers.append({
            "rule": "missing_key_vital", "level": T.FLOOR_LEVELS["missing_key_vital"],
            "detail": f"key vital missing ({', '.join(missing_key)})",
        })

    if trend and trend.get("deteriorating") and previous_machine_urgency is not None:
        lvl = int(trend.get("escalation_level") or max(1, previous_machine_urgency - 1))
        triggers.append({
            "rule": "trend_escalation", "level": lvl,
            "detail": f"deteriorating vs previous reading: {trend.get('change_summary')}",
        })

    floor_level = min((int(t["level"]) for t in triggers), default=None)
    machine_urgency = min(int(ml_level), floor_level) if floor_level is not None else int(ml_level)
    applied = [t for t in triggers if int(t["level"]) < int(ml_level)]

    return {
        "ml_level": int(ml_level),
        "machine_urgency": int(machine_urgency),
        "floor_level": floor_level,
        "triggered": triggers,
        "applied": applied,
        "raised": machine_urgency < int(ml_level),
    }


def missing_labels(missing: list[str]) -> list[str]:
    return [T.VITAL_LABELS.get(k, k) for k in missing]
