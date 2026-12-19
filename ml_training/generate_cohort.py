"""Synthetic adult cohort generator for the PulseQueue urgency model.

This is NOT real patient data and the labels are NOT clinically validated.
A latent severity model draws a true 5-level urgency label, then generates
noisy vitals, complaint categories, history flags and red flags correlated with
severity. Missingness is MCAR (independent of severity) so missing flags do not
leak the label; missing values are kept as None/NaN on purpose.

Run from the repo root:
    python -m ml_training.generate_cohort   # smoke test: prints a summary
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.clinical import thresholds as T

SEED = 20261219
PRIOR = np.array([0.06, 0.12, 0.20, 0.27, 0.35])  # levels 1 (Immediate) .. 5 (Low)
CATEGORIES = list(T.COMPLAINT_CATEGORIES)

# Complaint category distribution per true urgency level (rows sum to 1)
CAT_PROBS: dict[int, np.ndarray] = {
    1: np.array([0.20, 0.20, 0.09, 0.12, 0.10, 0.05, 0.09, 0.02, 0.02, 0.04, 0.00, 0.07]),
    2: np.array([0.16, 0.17, 0.08, 0.07, 0.07, 0.08, 0.09, 0.06, 0.05, 0.07, 0.01, 0.09]),
    3: np.array([0.10, 0.12, 0.05, 0.03, 0.03, 0.12, 0.08, 0.13, 0.11, 0.11, 0.03, 0.09]),
    4: np.array([0.05, 0.06, 0.02, 0.01, 0.01, 0.07, 0.06, 0.20, 0.17, 0.15, 0.12, 0.08]),
    5: np.array([0.01, 0.01, 0.00, 0.00, 0.00, 0.02, 0.03, 0.10, 0.09, 0.14, 0.52, 0.08]),
}

# Base probability that a complaint category carries its characteristic red flag
CATEGORY_RED_FLAG_PROB: dict[str, dict[str, float]] = {
    "chest_pain": {"chest_pain": 0.80},
    "breathlessness": {"severe_breathlessness": 0.65},
    "bleeding": {"active_bleeding": 0.70},
    "altered_consciousness": {"altered_mentality": 0.75},
    "stroke_symptoms": {"stroke_signs": 0.80},
    "severe_abdominal_pain": {"severe_abdominal_pain": 0.70},
    "trauma_injury": {"major_trauma": 0.65},
    "fever_infection": {},
    "vomiting_diarrhoea": {},
    "weakness_dizziness": {},
    "minor_complaint": {},
    "other": {},
}

HISTORY_KEYS = list(T.HISTORY_FLAGS)
VITAL_KEYS = ["hr", "rr", "spo2", "sbp", "dbp", "temp_c", "consciousness", "on_oxygen"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_cohort(
    n: int = 15000,
    seed: int = SEED,
    missing_rate: float = 0.10,
    sparse_rate: float = 0.03,
) -> pd.DataFrame:
    """Generate a synthetic cohort DataFrame (one row per patient encounter)."""
    rng = np.random.default_rng(seed)
    if n != len(PRIOR) and n > 0:
        pass

    # --- labels + latent severity -------------------------------------------------
    levels = rng.choice([1, 2, 3, 4, 5], size=n, p=PRIOR).astype(int)
    s = np.clip((5 - levels).astype(float) + rng.normal(0.0, 0.32, n), 0.0, 4.5)
    # physiologic derangement is coupled to the latent severity but deliberately
    # scaled so that NEWS2 bands roughly track the synthetic urgency label
    # (which is what makes deterministic safety floors coherent rather than random).
    sv = 0.72 * s

    # --- demographics ---------------------------------------------------------------
    ages = np.clip(rng.normal(46.0, 17.0, n), 18, 90).round().astype(int)
    sex = rng.choice(["male", "female", "other"], size=n, p=[0.52, 0.46, 0.02])
    age_eff = (ages - 40.0) / 40.0

    # --- complaint category per level ---------------------------------------------
    cats = np.empty(n, dtype=object)
    for lvl in range(1, 6):
        mask = levels == lvl
        probs = CAT_PROBS[lvl] / CAT_PROBS[lvl].sum()
        cats[mask] = rng.choice(CATEGORIES, size=int(mask.sum()), p=probs)
    is_breath = cats == "breathlessness"
    is_fever = cats == "fever_infection"
    is_altered = cats == "altered_consciousness"

    # --- vitals driven by physiologic severity --------------------------------------
    hr = 72.0 + 13.0 * sv + 3.0 * age_eff + rng.normal(0.0, 8.0, n)
    brady = (sv > 3.0) & (rng.random(n) < 0.08)
    hr = np.where(brady, hr - 45.0, hr)
    rr = 14.0 + 4.0 * sv + rng.normal(0.0, 1.5 + 0.25 * sv, n) + np.where(is_breath, 1.0, 0.0)
    spo2 = 98.5 - 2.6 * sv - np.where(is_breath, 1.0, 0.0) + rng.normal(0.0, 1.1, n)
    sbp = 126.0 - 10.5 * sv + 7.0 * age_eff + rng.normal(0.0, 9.0, n)
    dbp = sbp * (0.62 + rng.normal(0.0, 0.045, n))
    temp = 36.7 + 0.30 * sv + np.where(is_fever, 0.6, 0.0) + rng.normal(0.0, 0.30, n)

    hr = np.clip(hr, 28, 195).round().astype(int)
    rr = np.clip(rr, 5, 48).round().astype(int)
    spo2 = np.clip(np.round(spo2), 58, 100).astype(int)
    sbp = np.clip(sbp, 55, 235).round().astype(int)
    dbp = np.minimum(dbp, sbp - 8.0)
    dbp = np.clip(dbp, 30, 140).round().astype(int)
    temp = np.clip(temp, 33.8, 42.0).round(1)

    # consciousness (AVPU)
    p_non_alert = np.where(is_altered, np.clip(0.50 + 0.09 * s, 0, 0.95), np.clip(0.008 + 0.020 * s ** 2, 0, 0.40))
    non_alert = rng.random(n) < p_non_alert
    cons = np.full(n, "alert", dtype=object)
    for i in np.where(non_alert)[0]:
        if s[i] < 2.2:
            p = [0.70, 0.22, 0.08]
        elif s[i] < 3.2:
            p = [0.50, 0.32, 0.18]
        else:
            p = [0.28, 0.40, 0.32]
        cons[i] = rng.choice(["voice", "pain", "unresponsive"], p=p)

    on_oxygen = rng.random(n) < _sigmoid(0.9 * (s - 2.4))

    # --- missingness (MCAR, independent of severity) --------------------------------
    vit = {
        "hr": hr.astype(float), "rr": rr.astype(float), "spo2": spo2.astype(float),
        "sbp": sbp.astype(float), "dbp": dbp.astype(float), "temp_c": temp.astype(float),
    }
    missing_masks = {k: rng.random(n) < missing_rate for k in vit}
    cons_missing = rng.random(n) < missing_rate
    ox_missing = rng.random(n) < 0.15
    # sparse intakes: 3-4 of the 5 core vitals missing
    sparse = rng.random(n) < sparse_rate
    core = ["hr", "rr", "spo2", "sbp", "consciousness"]
    for i in np.where(sparse)[0]:
        k_drop = int(rng.integers(3, 5))
        for key in rng.choice(core, size=k_drop, replace=False):
            if key == "consciousness":
                cons_missing[i] = True
            else:
                missing_masks[key][i] = True

    # --- history flags ---------------------------------------------------------------
    a = np.maximum(ages - 18, 0).astype(float)
    hist_probs = {
        "diabetes": np.clip(0.03 + 0.0011 * a + 0.010 * s, 0.01, 0.6),
        "hypertension": np.clip(0.04 + 0.0016 * a + 0.008 * s, 0.01, 0.65),
        "heart_disease": np.clip(0.01 + 0.0010 * a + 0.015 * s, 0.005, 0.5),
        "copd_or_asthma": np.clip(0.015 + 0.0008 * a + 0.020 * s + np.where(is_breath, 0.08, 0.0), 0.005, 0.5),
        "kidney_disease": np.clip(0.008 + 0.0007 * a + 0.010 * s, 0.003, 0.4),
        "immunocompromised": np.clip(0.02 + 0.012 * s, 0.01, 0.35),
        "pregnancy": np.where((sex == "female") & (ages <= 45), 0.045, 0.0),
        "bleeding_disorder": np.clip(0.008 + 0.004 * s, 0.004, 0.12),
        "smoker": np.clip(0.10 + 0.001 * a, 0.05, 0.35),
    }
    hist_matrix = np.zeros((n, len(HISTORY_KEYS)), dtype=bool)
    for j, key in enumerate(HISTORY_KEYS):
        hist_matrix[:, j] = rng.random(n) < hist_probs[key]

    # --- red flags ------------------------------------------------------------------
    shock_p = _sigmoid(1.6 * (s - 3.0)) * 0.55
    rf_mod = 0.22 + 0.70 * _sigmoid(1.8 * (s - 1.9))

    # --- assemble rows ---------------------------------------------------------------
    rows = []
    for i in range(n):
        v = {}
        for k in vit:
            val = float(vit[k][i])
            v[k] = None if missing_masks[k][i] else (int(val) if k != "temp_c" else round(val, 1))
        v["consciousness"] = None if cons_missing[i] else str(cons[i])
        v["on_oxygen"] = None if ox_missing[i] else bool(on_oxygen[i])

        hist = [HISTORY_KEYS[j] for j in range(len(HISTORY_KEYS)) if hist_matrix[i, j]]

        cat = str(cats[i])
        rfs: list[str] = []
        for code, p in CATEGORY_RED_FLAG_PROB[cat].items():
            if rng.random() < p * rf_mod[i]:
                rfs.append(code)
        if rng.random() < shock_p[i]:
            rfs.append("shock_signs")
        rfs = list(dict.fromkeys(rfs))

        rows.append({
            "age": int(ages[i]),
            "sex": str(sex[i]),
            "true_urgency": int(levels[i]),
            "complaint_category": cat,
            "complaint_lang": "en",
            "vitals": v,
            "history": hist,
            "red_flags": rfs,
        })

    df = pd.DataFrame(rows)
    return df


def describe_cohort(df: pd.DataFrame) -> dict:
    """Small summary of a generated cohort (for docs/debug)."""
    vc = df["true_urgency"].value_counts().sort_index()
    return {
        "n": int(len(df)),
        "urgency_distribution": {str(int(k)): int(v) for k, v in vc.items()},
        "category_counts": {str(k): int(v) for k, v in df["complaint_category"].value_counts().items()},
        "red_flag_rate": float((df["red_flags"].map(len) > 0).mean()),
    }


if __name__ == "__main__":
    cohort = generate_cohort(3000)
    print(describe_cohort(cohort))
    print(cohort[["age", "sex", "true_urgency", "complaint_category", "vitals"]].head(3).to_string())
