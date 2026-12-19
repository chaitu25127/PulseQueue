"""Model artifact, honest evaluation metrics and decision-rule invariants.

The thresholds asserted here are regression gates: they must not silently drift
into a worse safety posture. They are not a claim of clinical validity.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from backend.app.clinical import thresholds as T
from backend.app.config import BASE_DIR
from backend.app.ml.decision import decision_from_proba
from backend.app.ml.features import FEATURE_COLUMNS, build_feature_dict, feature_label
from backend.app.ml.predictor import UrgencyPredictor

ARTIFACTS = BASE_DIR / "backend" / "app" / "ml" / "artifacts"


@pytest.fixture(scope="module")
def metrics():
    return json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def predictor():
    return UrgencyPredictor(ARTIFACTS / "urgency_model.joblib")


def test_metric_file_and_artifact_versions_agree(metrics, predictor):
    report = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    assert report["model_version"] == "urgency-hgb-1.0.1"
    assert predictor.model_version == metrics["model_version"] == "urgency-hgb-1.0.1"
    assert predictor.feature_version == metrics["feature_version"] == "features-1.0.0"
    assert predictor.rules_version == metrics["rules_version"] == T.RULES_VERSION
    assert metrics["dataset"]["split_sizes"] == {"train": 9000, "calibration": 3000, "test": 3000}
    assert "Synthetic cohort only" in metrics["data_note"]
    assert "not clinical validation" in metrics["data_note"].lower()
    # bundled app copy must be identical to the top-level report
    top = json.loads((BASE_DIR / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert top == metrics


def test_predictor_artifact_shape(predictor):
    assert predictor.scorer_kind == "raw_hgb"
    assert predictor.classes == [1, 2, 3, 4, 5]
    assert len(predictor.feature_columns) == 55 == len(FEATURE_COLUMNS)
    assert predictor.shap_supported is True
    assert predictor.policy == {"under_cost": 4.0, "critical_under_cost": 8.0, "over_cost": 1.0}


def test_calibration_was_honestly_rejected_when_it_did_not_help(metrics):
    cal = metrics["calibration"]
    assert cal["ece_sigmoid_calibrated_cal"] > cal["ece_raw_hgb_cal"]
    assert cal["selected_scorer"] == "raw_hgb"
    assert "did not lower" in metrics["model"]["scorer_selection_note"]


def test_policy_selection_targets_safety(metrics):
    sel = metrics["policy_selection"]
    assert sel["selected"] == {"under_cost": 4.0, "critical_under_cost": 8.0, "over_cost": 1.0}
    assert sel["target_cal_under_triage"] == 0.03
    assert sel["target_cal_severe_under_triage"] == 0.004
    assert len(sel["grid"]) >= 2


def test_test_split_metrics_meet_safety_regression_gates(metrics):
    test = metrics["test"]
    sysm = test["system_with_safety_floors"]
    policy = test["cost_policy_ml_only"]
    raw = test["selected_scorer_argmax"]
    baseline = metrics["baseline_news2_only"]

    # The full system catches nearly all severe under-triage at the cost of over-triage.
    assert sysm["severe_under_triage_rate"] <= 0.005
    assert sysm["under_triage_rate"] <= 0.05
    assert sysm["n"] == 3000
    # ML-only policy is already conservative and has zero severe under-triage.
    assert policy["severe_under_triage_rate"] <= 0.004
    assert policy["under_triage_rate"] <= 0.06
    # Deterministic floors must reduce under-triage relative to the ML policy alone.
    assert sysm["under_triage_rate"] < policy["under_triage_rate"]
    assert sysm["severe_under_triage_rate"] <= policy["severe_under_triage_rate"]
    # Over-triage is the deliberate price; accuracy is lower than raw argmax.
    assert sysm["over_triage_rate"] > 0.35
    assert sysm["accuracy"] < raw["accuracy"]
    assert sysm["accuracy"] < policy["accuracy"]
    # The safety floor raises a meaningful fraction of patients, not everything.
    assert 0.1 <= test["floors_raised_fraction"] <= 0.35
    # Full system vs NEWS2-only baseline: far fewer missed urgent patients.
    assert sysm["under_triage_rate"] < baseline["under_triage_rate"] / 5
    assert sysm["severe_under_triage_rate"] < baseline["severe_under_triage_rate"] / 10
    assert baseline["under_triage_rate"] > 0.25
    # Every metric block carries the full confusion data and per-level table.
    for block in (raw, policy, sysm):
        assert [lab.split(" ", 1)[1] for lab in block["level_labels"]] == [
            "Immediate", "Emergent", "Urgent", "Standard", "Low priority",
        ]
        assert len(block["confusion_matrix"]) == 5 and all(len(row) == 5 for row in block["confusion_matrix"])
        assert sum(sum(row) for row in block["confusion_matrix"]) == block["n"]
        assert set(block["per_level"].keys()) == {"under_triage_rate", "recall"}
        for table in block["per_level"].values():
            assert set(table.keys()) == {"1", "2", "3", "4", "5"}


def test_missing_data_stress_tests_show_floors_protect(metrics):
    stress = metrics["missing_data_stress"]
    assert set(stress.keys()) == {"mask_spo2_rr", "mask_random_40"}
    for name, block in stress.items():
        sysm = block["system_with_floors"]
        policy = block["policy_only"]
        baseline = block["baseline_news2_only"]
        assert sysm["under_triage_rate"] < 0.05, name
        assert sysm["severe_under_triage_rate"] <= 0.004, name
        assert sysm["under_triage_rate"] < policy["under_triage_rate"], name
        assert sysm["under_triage_rate"] < baseline["under_triage_rate"] / 5, name
        assert block["floors_raised_fraction"] >= 0.3, name


def test_subgroup_metrics_are_present_for_age_sex_and_missingness(metrics):
    sub = metrics["subgroups_system"]
    assert set(sub.keys()) == {"age_band", "sex", "core_vitals_missing"}
    assert set(sub["age_band"].keys()) == {"18-39", "40-64", "65+"}
    assert sum(v["n"] for v in sub["age_band"].values()) == 3000
    for group in sub.values():
        for block in group.values():
            assert 0.0 <= block["under_triage_rate"] <= 1.0
            assert block["severe_under_triage_rate"] <= 0.01


def test_local_complaint_classifier_metrics_are_honest_about_synthetic_templates():
    nlp_metrics = json.loads((BASE_DIR / "reports" / "complaint_nlp_metrics.json").read_text(encoding="utf-8"))
    assert nlp_metrics["model_version"] == "complaint-nlp-1.0.0"
    assert nlp_metrics["n_train"] > 300 and nlp_metrics["n_test"] > 50
    assert nlp_metrics["holdout_accuracy"] == 1.0
    # 12 complaint categories + macro/weighted averages + accuracy
    assert len(nlp_metrics["classification_report"]) >= 15


# ---------------------------------------------------------------------------
# Runtime predictor
# ---------------------------------------------------------------------------
def _features(**vitals):
    return build_feature_dict(
        age=64, sex="male", vitals=vitals, history=["hypertension"],
        complaint_category="chest_pain", red_flags=["chest_pain"],
    )


def test_predictor_returns_probabilities_cost_sensitive_level_and_shap_factors(predictor):
    feats = _features(hr=118, rr=24, spo2=91, sbp=88, dbp=56, temp_c=37.6, consciousness="voice", on_oxygen=True)
    out = predictor.predict(feats)
    assert set(out["probs"].keys()) == {"1", "2", "3", "4", "5"}
    assert abs(sum(out["probs"].values()) - 1.0) < 0.01
    assert out["ml_level"] in (1, 2, 3, 4, 5)
    assert out["raw_level"] in (1, 2, 3, 4, 5)
    assert 1.0 <= out["expected_level"] <= 5.0
    assert 0.0 <= out["uncertainty"] < 1.0
    assert abs(out["uncertainty"] - (1.0 - max(out["probs"].values()))) < 0.001
    assert out["model_version"] == predictor.model_version
    assert out["scorer_kind"] == "raw_hgb"
    assert 0.0 <= out["probability_next_more_urgent"] <= 1.0
    factors = out["top_factors"]
    assert isinstance(factors, list) and len(factors) <= 3
    for f in factors:
        assert set(f) == {"feature", "label", "contribution"}
        assert f["contribution"] > 0
    # a critically sick synthetic patient should not be scored as low priority by the ML stage
    assert out["ml_level"] <= 3


def test_predictor_handles_all_missing_vitals_and_never_emits_invalid_level(predictor):
    feats = build_feature_dict(
        age=34, sex="female", vitals={}, history=[], complaint_category="minor_complaint", red_flags=[],
    )
    out = predictor.predict(feats)
    assert out["ml_level"] in (1, 2, 3, 4, 5)
    assert sum(1 for v in out["probs"].values() if v > 0) == 5
    assert out["expected_level"] >= 1.0


def test_feature_labels_are_human_readable():
    assert feature_label("spo2") == "SpO2"
    assert feature_label("news2_total") == "NEWS2 score"
    assert feature_label("cat_chest_pain") == "chest pain complaint"
    assert feature_label("rf_major_trauma") == "major trauma red flag"
    assert feature_label("hist_diabetes") == "history: diabetes"


# ---------------------------------------------------------------------------
# Cost-sensitive decision rule
# ---------------------------------------------------------------------------
def test_decision_rule_picks_certain_class_and_leans_to_over_triage_when_uncertain():
    classes = [1, 2, 3, 4, 5]
    for i, level in enumerate(classes):
        row = np.zeros((1, 5))
        row[0, i] = 1.0
        got = decision_from_proba(row, classes=classes, under_cost=4.0, critical_under_cost=8.0, over_cost=1.0)
        assert int(got[0]) == level
    flat = np.full((1, 5), 0.2)
    got = decision_from_proba(flat, classes=classes, under_cost=4.0, critical_under_cost=8.0, over_cost=1.0)
    assert int(got[0]) == 1, "with flat uncertainty the cheaper error is over-triage (predict more urgent)"
    # stronger under-triage penalty can only move the decision toward more urgent levels
    mild = np.array([[0.05, 0.15, 0.30, 0.30, 0.20]])
    p_safe = int(decision_from_proba(mild, classes=classes, under_cost=4.0, critical_under_cost=8.0, over_cost=1.0)[0])
    p_mild = int(decision_from_proba(mild, classes=classes, under_cost=1.0, critical_under_cost=0.0, over_cost=1.0)[0])
    assert p_safe <= p_mild
