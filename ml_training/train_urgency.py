"""Train, select, calibrate and evaluate the PulseQueue urgency model.

Pipeline:
  1. synthetic cohort (latent-severity labels, MCAR missingness)
  2. stratified train / calibration / test split (60 / 20 / 20)
  3. HistGradientBoostingClassifier (NaN-native); compare raw HGB probabilities
     with Platt/sigmoid-calibrated HGB (cv=3) on the held-out calibration split
     and keep whichever has the lower top-label ECE
  4. cost-sensitive decision policy chosen on the calibration split so that the
     FULL SYSTEM (policy + deterministic floors) holds under-triage low while
     keeping over-triage as small as possible
  5. refit the selected scorer on train+cal; honest holdout report on test:
     raw vs calibrated vs policy vs system(+floors) vs NEWS2-only baseline,
     subgroups, missing-data stress tests, calibration numbers, SHAP check

Run from the repo root:
    python -m ml_training.train_urgency
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from backend.app.clinical.thresholds import RULES_VERSION
from backend.app.ml.features import FEATURE_COLUMNS, FEATURE_VERSION
from ml_training import evaluate as E
from ml_training.generate_cohort import SEED, describe_cohort, generate_cohort

MODEL_VERSION = "urgency-hgb-1.0.1"
N_TOTAL = 15000
TARGET_CAL_UNDER = 0.03        # primary constraint: under-triage of the FULL SYSTEM (policy + floors) on calibration split
TARGET_CAL_SEVERE = 0.004      # severe under-triage (>=2 levels) constraint for the full system
UNDER_GRID = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0, 2.4, 3.0, 4.0, 6.0, 8.0, 12.0]

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "backend" / "app" / "ml" / "artifacts"
REPORTS_DIR = ROOT / "reports"


def _sample_weights(y: np.ndarray, power: float = 0.35) -> np.ndarray:
    counts = np.bincount(y.astype(int), minlength=6)[1:6].astype(float)
    w_map = (len(y) / (5.0 * np.maximum(counts, 1.0))) ** power
    return np.asarray([w_map[int(v) - 1] for v in y], dtype=float)


def _proba(estimator, X: np.ndarray) -> tuple[np.ndarray, list[int]]:
    proba = estimator.predict_proba(X)
    classes = [int(c) for c in estimator.classes_]
    return proba, classes


def _fmt(m: dict) -> str:
    return (f"acc={m['accuracy']:.3f} under={m['under_triage_rate']:.4f} severe={m['severe_under_triage_rate']:.4f} "
            f"over={m['over_triage_rate']:.4f}" + (f" ece={m['ece_top_label']:.4f}" if "ece_top_label" in m else ""))


def main() -> None:
    t0 = time.time()
    print("[train] generating synthetic cohort ...")
    df = generate_cohort(N_TOTAL, SEED)
    print("[train] cohort:", describe_cohort(df))

    df_train, df_tmp = train_test_split(df, test_size=0.40, stratify=df["true_urgency"], random_state=SEED)
    df_cal, df_test = train_test_split(df_tmp, test_size=0.50, stratify=df_tmp["true_urgency"], random_state=SEED)
    df_train = df_train.reset_index(drop=True)
    df_cal = df_cal.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)
    print(f"[train] split sizes: train={len(df_train)} cal={len(df_cal)} test={len(df_test)}")

    X_train, y_train = E.build_matrix(df_train), df_train["true_urgency"].to_numpy()
    X_cal, y_cal = E.build_matrix(df_cal), df_cal["true_urgency"].to_numpy()
    X_test, y_test = E.build_matrix(df_test), df_test["true_urgency"].to_numpy()
    X_fit = np.vstack([X_train, X_cal])
    y_fit = np.concatenate([y_train, y_cal])
    w_train = _sample_weights(y_train)
    w_fit = _sample_weights(y_fit)

    params = dict(
        max_iter=170, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=30,
        l2_regularization=1.0, early_stopping=False, random_state=42,
    )

    # ---- candidate scorers fitted on the training split only ---------------------------
    print("[train] fitting raw HGB and sigmoid-calibrated HGB on the training split ...")
    raw0 = HistGradientBoostingClassifier(**params).fit(X_train, y_train, sample_weight=w_train)
    cal0 = CalibratedClassifierCV(
        HistGradientBoostingClassifier(**params), method="sigmoid", cv=3
    ).fit(X_train, y_train, sample_weight=w_train)

    proba_raw_cal, classes = _proba(raw0, X_cal)
    proba_sig_cal, _ = _proba(cal0, X_cal)
    ece_raw_cal = E.ece_score(y_cal, proba_raw_cal)
    ece_sig_cal = E.ece_score(y_cal, proba_sig_cal)
    if ece_sig_cal < ece_raw_cal - 1e-4:
        scorer_kind = "sigmoid_calibrated"
        proba_cal_cal = proba_sig_cal
        selection_note = f"sigmoid calibration lowered calibration-split ECE ({ece_raw_cal:.4f} -> {ece_sig_cal:.4f})"
    else:
        scorer_kind = "raw_hgb"
        proba_cal_cal = proba_raw_cal
        selection_note = (
            f"sigmoid calibration did not lower calibration-split ECE ({ece_raw_cal:.4f} raw vs {ece_sig_cal:.4f} calibrated); "
            "raw HGB probabilities kept"
        )
    print(f"[train] scorer selected: {scorer_kind} ({selection_note}); classes={classes} t={time.time() - t0:.1f}s")

    # ---- decision-policy selection on calibration split -------------------------------
    # The deployed object is the FULL SYSTEM (cost-sensitive ML policy + safety floors),
    # so policies are compared after floors are applied on the held-out calibration split.
    cal_records = df_cal.to_dict("records")
    grid = []
    for w in UNDER_GRID:
        pol = {"under_cost": w, "critical_under_cost": 2.0 * w, "over_cost": 1.0}
        ml_cal = E.decision_from_proba(proba_cal_cal, classes=classes, **pol)
        sys_cal, raised_cal = E.system_predictions(ml_cal, cal_records)
        mp = E.compute_metrics(y_cal, ml_cal, classes=classes)
        ms = E.compute_metrics(y_cal, sys_cal, classes=classes)
        grid.append({
            **pol,
            "cal_policy_under_triage_rate": mp["under_triage_rate"],
            "cal_policy_over_triage_rate": mp["over_triage_rate"],
            "cal_policy_accuracy": mp["accuracy"],
            "cal_system_under_triage_rate": ms["under_triage_rate"],
            "cal_system_severe_under_triage_rate": ms["severe_under_triage_rate"],
            "cal_system_critical_under_triage_rate": ms["critical_under_triage_rate"],
            "cal_system_over_triage_rate": ms["over_triage_rate"],
            "cal_system_accuracy": ms["accuracy"],
            "cal_floors_raised_fraction": round(raised_cal / len(y_cal), 4),
        })
    feasible = [
        g for g in grid
        if g["cal_system_under_triage_rate"] <= TARGET_CAL_UNDER
        and g["cal_system_severe_under_triage_rate"] <= TARGET_CAL_SEVERE
    ]
    if feasible:
        chosen = min(feasible, key=lambda g: (g["cal_system_over_triage_rate"], -g["cal_system_accuracy"], g["under_cost"]))
        selection = "full system with smallest over-triage meeting calibration under-triage targets"
    else:
        chosen = min(grid, key=lambda g: (
            g["cal_system_under_triage_rate"] * 4 + g["cal_system_severe_under_triage_rate"] * 10
            + g["cal_system_over_triage_rate"] * 0.2
        ))
        selection = "no policy met calibration targets; picked best weighted safety score"
    policy = {"under_cost": chosen["under_cost"], "critical_under_cost": chosen["critical_under_cost"], "over_cost": chosen["over_cost"]}
    print(f"[train] policy chosen: {policy} ({selection})")
    for g in grid:
        print(f"[train]   w={g['under_cost']:<4} cal system under={g['cal_system_under_triage_rate']:.4f} "
              f"severe={g['cal_system_severe_under_triage_rate']:.4f} over={g['cal_system_over_triage_rate']:.4f} "
              f"acc={g['cal_system_accuracy']:.3f} (floors raised {g['cal_floors_raised_fraction']:.3f})")

    # ---- final scorer refit on train + calibration split --------------------------------
    print("[train] refitting selected scorer on train+cal ...")
    raw_final = HistGradientBoostingClassifier(**params).fit(X_fit, y_fit, sample_weight=w_fit)
    if scorer_kind == "sigmoid_calibrated":
        final_scorer = CalibratedClassifierCV(
            HistGradientBoostingClassifier(**params), method="sigmoid", cv=3
        ).fit(X_fit, y_fit, sample_weight=w_fit)
    else:
        final_scorer = raw_final
    print(f"[train] final scorer ready t={time.time() - t0:.1f}s")

    # ---- honest held-out test evaluation ----------------------------------------------
    proba_raw_test, _ = _proba(raw0, X_test)
    proba_sig_test, _ = _proba(cal0, X_test)
    proba_test, classes_final = _proba(final_scorer, X_test)
    assert classes_final == classes
    raw_pred = np.asarray(classes)[proba_raw_test.argmax(axis=1)]
    sig_pred = np.asarray(classes)[proba_sig_test.argmax(axis=1)]
    sel_argmax = np.asarray(classes)[proba_test.argmax(axis=1)]
    ml_policy_pred = E.decision_from_proba(proba_test, classes=classes, **policy)
    test_records = df_test.to_dict("records")
    sys_pred, raised = E.system_predictions(ml_policy_pred, test_records)
    baseline_pred = E.baseline_news2(test_records)

    m_raw = E.compute_metrics(y_test, raw_pred, proba_raw_test, classes=classes)
    m_sig = E.compute_metrics(y_test, sig_pred, proba_sig_test, classes=classes)
    m_sel_argmax = E.compute_metrics(y_test, sel_argmax, proba_test, classes=classes)
    m_policy = E.compute_metrics(y_test, ml_policy_pred, proba_test, classes=classes)
    m_system = E.compute_metrics(y_test, sys_pred, proba_test, classes=classes)
    m_baseline = E.compute_metrics(y_test, baseline_pred, classes=classes)
    print(f"[train] test RAW argmax (train-only)   {_fmt(m_raw)}")
    print(f"[train] test SIGMOID argmax (train-only){_fmt(m_sig)}")
    print(f"[train] test SELECTED argmax (final)   {_fmt(m_sel_argmax)}")
    print(f"[train] test POLICY ml-only            {_fmt(m_policy)}")
    print(f"[train] test SYSTEM (+floors, raised {raised}/{len(y_test)}) {_fmt(m_system)}")
    print(f"[train] test NEWS2-only baseline       {_fmt(m_baseline)}")

    subgroups = E.subgroup_metrics(test_records, y_test, sys_pred)
    subgroups_policy = E.subgroup_metrics(test_records, y_test, ml_policy_pred)

    # ---- missing-data stress tests -----------------------------------------------------
    stress = {}
    for mode in ("mask_spo2_rr", "mask_random_40"):
        masked = E.mask_records(df_test, mode)
        mdf = pd.DataFrame(masked)
        Xm = E.build_matrix(mdf)
        proba_m = final_scorer.predict_proba(Xm)
        ml_m = E.decision_from_proba(proba_m, classes=classes, **policy)
        sys_m, raised_m = E.system_predictions(ml_m, masked)
        base_m = E.baseline_news2(masked)
        stress[mode] = {
            "policy_only": E.compute_metrics(y_test, ml_m, proba_m, classes=classes),
            "system_with_floors": E.compute_metrics(y_test, sys_m, classes=classes),
            "baseline_news2_only": E.compute_metrics(y_test, base_m, classes=classes),
            "floors_raised_fraction": round(raised_m / len(y_test), 4),
        }
        print(f"[train] stress {mode}: policy under={stress[mode]['policy_only']['under_triage_rate']:.4f} "
              f"system under={stress[mode]['system_with_floors']['under_triage_rate']:.4f} "
              f"baseline under={stress[mode]['baseline_news2_only']['under_triage_rate']:.4f}")

    # ---- SHAP explainer model ----------------------------------------------------------
    shap_supported = False
    shap_error = None
    explainer_model = raw_final
    try:
        import shap

        explainer = shap.TreeExplainer(explainer_model)
        sv = explainer.shap_values(X_test[:3])
        print(f"[train] SHAP OK: type={type(sv).__name__}, shape={getattr(sv, 'shape', None)}")
        shap_supported = True
        del explainer
    except Exception as exc:  # pragma: no cover - guard for library API drift
        shap_error = f"{type(exc).__name__}: {str(exc)[:200]}"
        print(f"[train] SHAP unavailable: {shap_error}")

    # ---- persist artifacts -----------------------------------------------------------
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "calibrated": final_scorer,
        "explainer_model": explainer_model,
        "scorer_kind": scorer_kind,
        "feature_columns": FEATURE_COLUMNS,
        "classes": classes,
        "policy": policy,
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "rules_version": RULES_VERSION,
        "shap_supported": shap_supported,
        "shap_error": shap_error,
        "training": {
            "n_total": int(N_TOTAL), "n_train": int(len(df_train)), "n_cal": int(len(df_cal)), "n_test": int(len(df_test)),
            "seed": SEED, "params": params, "target_cal_under": TARGET_CAL_UNDER,
            "target_cal_severe": TARGET_CAL_SEVERE, "scorer_selection": selection_note,
        },
    }
    art_path = ARTIFACTS_DIR / "urgency_model.joblib"
    joblib.dump(artifact, art_path)
    (ARTIFACTS_DIR / "feature_meta.json").write_text(json.dumps({
        "feature_columns": FEATURE_COLUMNS, "feature_version": FEATURE_VERSION, "n_features": len(FEATURE_COLUMNS),
    }, indent=2), encoding="utf-8")

    metrics = {
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "rules_version": RULES_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_seconds": round(time.time() - t0, 1),
        "data_note": (
            "Synthetic cohort only (15000 encounters, latent-severity labels with noise and MCAR missingness). "
            "Not real patient data; metrics are not clinical validation."
        ),
        "dataset": {
            "seed": SEED, "n_total": int(N_TOTAL),
            "label_distribution": {str(k): int(v) for k, v in df["true_urgency"].value_counts().sort_index().items()},
            "split_sizes": {"train": int(len(df_train)), "calibration": int(len(df_cal)), "test": int(len(df_test))},
            "missing_rate_per_vital": 0.10, "sparse_intake_rate": 0.03,
            "latent_noise_sd": 0.32,
        },
        "model": {
            "type": "HistGradientBoostingClassifier (NaN-native, 55 features)",
            "scorer_kind": scorer_kind,
            "scorer_selection_note": selection_note,
            "hyperparameters": params,
            "n_features": len(FEATURE_COLUMNS),
            "class_order": classes,
            "shap_supported": shap_supported,
            "shap_error": shap_error,
        },
        "urgency_scale": {str(k): v for k, v in {
            1: "Immediate", 2: "Emergent", 3: "Urgent", 4: "Standard", 5: "Low priority"}.items()},
        "metric_definitions": {
            "under_triage_rate": "fraction where predicted level is LESS urgent than the synthetic true level (pred > true)",
            "severe_under_triage_rate": "fraction under-triaged by 2 or more levels",
            "critical_under_triage_rate": "fraction with true level 1-2 predicted less urgent",
            "over_triage_rate": "fraction predicted MORE urgent than the synthetic true level (pred < true)",
            "ece_top_label": "top-label expected calibration error (10 bins)",
        },
        "calibration": {
            "selection_split": "calibration (held out from fitting)",
            "ece_raw_hgb_cal": round(float(ece_raw_cal), 4),
            "ece_sigmoid_calibrated_cal": round(float(ece_sig_cal), 4),
            "selected_scorer": scorer_kind,
            "ece_raw_hgb_test": m_raw["ece_top_label"],
            "ece_sigmoid_calibrated_test": m_sig["ece_top_label"],
            "ece_selected_scorer_test": m_sel_argmax["ece_top_label"],
        },
        "policy_selection": {
            "target_cal_under_triage": TARGET_CAL_UNDER,
            "target_cal_severe_under_triage": TARGET_CAL_SEVERE,
            "selection_rule": selection,
            "selected": policy,
            "grid": grid,
        },
        "test": {
            "raw_argmax": m_raw,
            "sigmoid_calibrated_argmax": m_sig,
            "selected_scorer_argmax": m_sel_argmax,
            "cost_policy_ml_only": m_policy,
            "system_with_safety_floors": m_system,
            "floors_raised_fraction": round(raised / len(y_test), 4),
        },
        "baseline_news2_only": m_baseline,
        "subgroups_system": subgroups,
        "subgroups_policy_only": subgroups_policy,
        "missing_data_stress": stress,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[train] saved {art_path} and metrics.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
