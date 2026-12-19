"""Evaluation utilities for the urgency model (metrics, cost-sensitive decision, floors, stress tests)."""
from __future__ import annotations

from typing import Any

import numpy as np

from backend.app.clinical import rules as R
from backend.app.clinical.urgency import urgency_label
from backend.app.ml.decision import LEVELS, decision_from_proba  # noqa: F401
from backend.app.ml.features import FEATURE_COLUMNS, build_feature_dict


def build_matrix(df) -> np.ndarray:
    """Build the numeric feature matrix for a cohort DataFrame."""
    records = df.to_dict("records")
    rows = []
    for rec in records:
        feats = build_feature_dict(
            age=int(rec["age"]),
            sex=str(rec["sex"]),
            vitals=rec["vitals"],
            history=list(rec["history"]),
            complaint_category=str(rec["complaint_category"]),
            red_flags=list(rec["red_flags"]),
        )
        rows.append([float(feats[c]) for c in FEATURE_COLUMNS])
    return np.asarray(rows, dtype=float)


def ece_score(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """Top-label expected calibration error."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    conf = proba.max(axis=1)
    pred = np.asarray(LEVELS)[proba.argmax(axis=1)]
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float((pred[mask] == y_true[mask]).mean())
        avg_conf = float(conf[mask].mean())
        ece += (cnt / n) * abs(acc - avg_conf)
    return float(ece)


def compute_metrics(
    y_true,
    y_pred,
    proba: np.ndarray | None = None,
    *,
    classes: list[int] | None = None,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score

    classes = classes or LEVELS
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    diff = y_pred - y_true
    under = diff > 0          # predicted less urgent than truth
    severe = diff >= 2
    critical_under = (y_true <= 2) & under
    over = diff < 0           # predicted more urgent than truth

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    recalls = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    out: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)), 4),
        "quadratic_weighted_kappa": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=classes)), 4),
        "under_triage_rate": round(float(under.mean()), 4),
        "severe_under_triage_rate": round(float(severe.mean()), 4),
        "critical_under_triage_rate": round(float(critical_under.mean()), 4),
        "over_triage_rate": round(float(over.mean()), 4),
        "per_level": {
            "under_triage_rate": {str(c): round(float(under[y_true == c].mean()), 4) if (y_true == c).any() else 0.0 for c in classes},
            "recall": {str(c): round(float(recalls[i]), 4) for i, c in enumerate(classes)},
        },
        "confusion_matrix": cm.tolist(),  # rows = true level 1..5, cols = predicted level 1..5
        "level_labels": [f"{c} {urgency_label(c)}" for c in classes],
    }
    if proba is not None:
        out["ece_top_label"] = round(ece_score(y_true, proba), 4)
    return out


def baseline_news2(records: list[dict]) -> np.ndarray:
    """Rule-only baseline: NEWS2 + qSOFA + red-flag count, no ML, no missing-data floor."""
    preds = []
    for rec in records:
        vit = rec["vitals"]
        ctx = R.build_clinical_context(vit)
        news = ctx["news2"]["total"]
        q = ctx["qsofa"]["score"]
        rf = len(rec.get("red_flags") or [])
        if news is None:
            level = 4
        elif news >= 9:
            level = 1
        elif news >= 7:
            level = 2
        elif news >= 5:
            level = 3
        elif news >= 2:
            level = 4
        else:
            level = 5
        if rf >= 2:
            level = 1
        elif rf == 1 or (q is not None and q >= 2):
            level = min(level, 2)
        preds.append(level)
    return np.asarray(preds, dtype=int)


def system_predictions(ml_levels: np.ndarray, records: list[dict]) -> tuple[np.ndarray, int]:
    """Apply deterministic safety floors on top of ML levels (no trend on static test rows)."""
    out = []
    raised = 0
    for lvl, rec in zip(ml_levels, records):
        ctx = R.build_clinical_context(rec["vitals"])
        res = R.apply_safety_floors(
            int(lvl), red_flags=list(rec.get("red_flags") or []), clinical=ctx, trend=None, previous_machine_urgency=None
        )
        if res["raised"]:
            raised += 1
        out.append(int(res["machine_urgency"]))
    return np.asarray(out, dtype=int), raised


def subgroup_metrics(records: list[dict], y_true, y_pred) -> dict[str, dict]:
    """Honest subgroup breakdown: age band, sex, core-vital missingness."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    def agg(idx) -> dict:
        idx = np.asarray(idx)
        if len(idx) == 0:
            return {"n": 0}
        yt, yp = y_true[idx], y_pred[idx]
        diff = yp - yt
        return {
            "n": int(len(idx)),
            "under_triage_rate": round(float((diff > 0).mean()), 4),
            "severe_under_triage_rate": round(float((diff >= 2).mean()), 4),
            "over_triage_rate": round(float((diff < 0).mean()), 4),
            "accuracy": round(float((diff == 0).mean()), 4),
        }

    bands = {
        "18-39": [i for i, r in enumerate(records) if r["age"] < 40],
        "40-64": [i for i, r in enumerate(records) if 40 <= r["age"] < 65],
        "65+": [i for i, r in enumerate(records) if r["age"] >= 65],
    }
    sexes = {s: [i for i, r in enumerate(records) if r["sex"] == s] for s in ["male", "female", "other"]}
    missing_core = [i for i, r in enumerate(records) if len(R.build_clinical_context(r["vitals"])["missing_core"]) > 0]
    complete_core = [i for i, r in enumerate(records) if len(R.build_clinical_context(r["vitals"])["missing_core"]) == 0]
    return {
        "age_band": {k: agg(v) for k, v in bands.items()},
        "sex": {k: agg(v) for k, v in sexes.items()},
        "core_vitals_missing": {"none": agg(complete_core), "any": agg(missing_core)},
    }


def mask_records(df, mode: str, seed: int = 7) -> list[dict]:
    """Create stress-test records with extra missing vitals (copies)."""
    rng = np.random.default_rng(seed)
    records = df.to_dict("records")
    masked = []
    for rec in records:
        rec = dict(rec)
        vit = dict(rec["vitals"])
        if mode == "mask_spo2_rr":
            vit["spo2"] = None
            vit["rr"] = None
        elif mode == "mask_random_40":
            for key in ["hr", "rr", "spo2", "sbp", "dbp", "temp_c", "consciousness"]:
                if rng.random() < 0.40:
                    vit[key] = None
        else:
            raise ValueError(f"unknown mask mode {mode}")
        rec["vitals"] = vit
        masked.append(rec)
    return masked
