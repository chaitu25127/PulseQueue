"""Feature builder shared by cohort generation/training and live inference.

All features are numeric float columns; missing physiologic values stay NaN on
purpose (the HistGradientBoosting model is NaN-native). Missingness indicators
are explicit features so the model can learn uncertainty, and the deterministic
missing-data safety floor (clinical rules) still applies on top.
"""
from __future__ import annotations

import math
from typing import Any

from ..clinical import rules as R
from ..clinical import thresholds as T

FEATURE_VERSION = "features-1.0.0"


def _f(v: Any) -> float:
    return float("nan") if v is None else float(v)


def build_feature_dict(
    *,
    age: int,
    sex: str,
    vitals: dict,
    history: list[str],
    complaint_category: str,
    red_flags: list[str],
) -> dict[str, float]:
    vt = vitals or {}
    news2 = R.compute_news2(vt)
    qsofa = R.compute_qsofa(vt)
    crit = R.critical_vitals(vt)
    missing_core = [k for k in T.CORE_VITALS if vt.get(k) is None]
    missing_any = [k for k in T.ALL_VITALS if vt.get(k) is None]
    history = set(history or [])
    red_flags = set(red_flags or [])

    feats: dict[str, float] = {
        "age": float(age),
        "sex_male": 1.0 if sex == "male" else 0.0,
        "sex_female": 1.0 if sex == "female" else 0.0,
        "sex_other": 1.0 if sex == "other" else 0.0,
        "hr": _f(vt.get("hr")),
        "rr": _f(vt.get("rr")),
        "spo2": _f(vt.get("spo2")),
        "sbp": _f(vt.get("sbp")),
        "dbp": _f(vt.get("dbp")),
        "temp_c": _f(vt.get("temp_c")),
        "consciousness_ord": (
            float(T.CONSCIOUSNESS_ORD[vt["consciousness"]]) if vt.get("consciousness") else float("nan")
        ),
        "on_oxygen": 1.0 if vt.get("on_oxygen") is True else 0.0,
        "news2_total": _f(news2["total"]),
        "qsofa_score": _f(qsofa["score"]),
        "critical_vital_count": float(len(crit)),
        "missing_core_count": float(len(missing_core)),
        "missing_any_count": float(len(missing_any)),
        "n_vitals_present": float(len(T.ALL_VITALS) - len(missing_any)),
        "completeness": round((len(T.ALL_VITALS) - len(missing_any)) / len(T.ALL_VITALS), 3),
        "red_flag_count": float(len(red_flags)),
    }
    for key in ("hr", "rr", "spo2", "sbp", "temp_c"):
        feats[f"missing_{key}"] = 1.0 if vt.get(key) is None else 0.0
    feats["missing_consciousness"] = 1.0 if vt.get("consciousness") is None else 0.0
    for h in T.HISTORY_FLAGS:
        feats[f"hist_{h}"] = 1.0 if h in history else 0.0
    for c in T.COMPLAINT_CATEGORIES:
        feats[f"cat_{c}"] = 1.0 if complaint_category == c else 0.0
    for rf in T.RED_FLAGS:
        feats[f"rf_{rf}"] = 1.0 if rf in red_flags else 0.0
    return feats


FEATURE_COLUMNS: list[str] = list(
    build_feature_dict(
        age=40, sex="other", vitals={}, history=[], complaint_category="other", red_flags=[]
    ).keys()
)

_FEATURE_LABELS: dict[str, str] = {
    "age": "age",
    "sex_male": "sex (male)",
    "sex_female": "sex (female)",
    "sex_other": "sex (other)",
    "hr": "heart rate",
    "rr": "respiratory rate",
    "spo2": "SpO2",
    "sbp": "systolic BP",
    "dbp": "diastolic BP",
    "temp_c": "temperature",
    "consciousness_ord": "consciousness level",
    "on_oxygen": "supplemental oxygen",
    "news2_total": "NEWS2 score",
    "qsofa_score": "qSOFA score",
    "critical_vital_count": "critical vital signs",
    "missing_core_count": "missing core vitals",
    "missing_any_count": "missing readings",
    "n_vitals_present": "number of vitals present",
    "completeness": "data completeness",
    "red_flag_count": "red flags",
    "missing_hr": "heart rate missing",
    "missing_rr": "respiratory rate missing",
    "missing_spo2": "SpO2 missing",
    "missing_sbp": "systolic BP missing",
    "missing_temp_c": "temperature missing",
    "missing_consciousness": "consciousness missing",
}


def feature_label(name: str) -> str:
    if name in _FEATURE_LABELS:
        return _FEATURE_LABELS[name]
    if name.startswith("cat_"):
        return T.HUMAN_LABELS.get(name[4:], name[4:]) + " complaint"
    if name.startswith("rf_"):
        return T.HUMAN_LABELS.get(name[3:], name[3:]) + " red flag"
    if name.startswith("hist_"):
        return "history: " + T.HUMAN_LABELS.get(name[5:], name[5:])
    return name.replace("_", " ")


def feature_dict_is_finite_or_nan(feats: dict[str, float]) -> bool:
    return all(not math.isinf(float(feats[c])) for c in FEATURE_COLUMNS)
