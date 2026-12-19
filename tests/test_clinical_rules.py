"""Deterministic clinical rules: validation, NEWS2, qSOFA, critical vitals,
deterioration trends, safety floors and queue ordering. No LLM, no network."""
from __future__ import annotations

import pytest

from backend.app.clinical import rules as R
from backend.app.clinical import thresholds as T
from backend.app.clinical.urgency import queue_sort_key, urgency_label


def _intake(**overrides):
    base = {
        "age": 40, "sex": "male", "complaint_text": "Feeling unwell for two days", "history": [],
        "vitals": {},
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Intake validation
# ---------------------------------------------------------------------------
def test_partial_intake_without_vitals_is_accepted():
    res = R.validate_intake(_intake(vitals={}), require_vitals=False)
    assert res["ok"] is True
    assert res["missing_core"] == T.CORE_VITALS
    assert len(res["missing_any"]) == len(T.ALL_VITALS)
    assert res["completeness"] == 0.0
    assert res["clean_vitals"]["hr"] is None


def test_full_vitals_are_cleaned_to_known_fields():
    res = R.validate_intake(_intake(vitals={"hr": 88, "spo2": 97, "unknown_field": 123}))
    assert res["ok"] is True
    assert "unknown_field" not in res["clean_vitals"]
    assert res["clean_vitals"]["hr"] == 88
    assert "rr" in res["missing_core"]


@pytest.mark.parametrize(
    "vitals, field",
    [
        ({"hr": 420}, "vitals.hr"),
        ({"hr": 10}, "vitals.hr"),
        ({"spo2": 130}, "vitals.spo2"),
        ({"spo2": 10}, "vitals.spo2"),
        ({"rr": 200}, "vitals.rr"),
        ({"sbp": 500}, "vitals.sbp"),
        ({"dbp": 5}, "vitals.dbp"),
        ({"temp_c": 60}, "vitals.temp_c"),
        ({"sbp": 100, "dbp": 120}, "vitals.dbp"),
        ({"hr": "fast"}, "vitals.hr"),
    ],
)
def test_impossible_vitals_are_rejected_with_explicit_field(vitals, field):
    res = R.validate_intake(_intake(vitals=vitals))
    assert res["ok"] is False
    fields = {e["field"] for e in res["errors"]}
    assert field in fields
    for e in res["errors"]:
        assert e["message"]


@pytest.mark.parametrize(
    "overrides, field",
    [
        ({"age": 17}, "age"),
        ({"age": 121}, "age"),
        ({"age": True}, "age"),
        ({"sex": "unknown"}, "sex"),
        ({"complaint_text": "   "}, "complaint_text"),
        ({"complaint_text": "x" * 601}, "complaint_text"),
        ({"history": ["smoking"]}, "history"),
        ({"vitals": {"consciousness": "asleep"}}, "vitals.consciousness"),
        ({"vitals": {"on_oxygen": "maybe"}}, "vitals.on_oxygen"),
    ],
)
def test_impossible_demographics_or_categories_are_rejected(overrides, field):
    res = R.validate_intake(_intake(**overrides))
    assert res["ok"] is False
    assert field in {e["field"] for e in res["errors"]}


def test_reading_requires_at_least_one_vital():
    res = R.validate_intake(_intake(vitals={}), require_vitals=True)
    assert res["ok"] is False
    assert res["errors"][0]["field"] == "vitals"


# ---------------------------------------------------------------------------
# NEWS2
# ---------------------------------------------------------------------------
def test_news2_is_unknown_not_zero_when_nothing_measured():
    res = R.compute_news2({})
    assert res["total"] is None
    assert res["components"] == {}
    assert res["band"] == "unknown"
    assert res["any_three"] is False


def test_news2_normal_vitals_scores_zero():
    res = R.compute_news2({
        "rr": 16, "spo2": 98, "on_oxygen": False, "sbp": 120, "hr": 72,
        "consciousness": "alert", "temp_c": 36.8,
    })
    assert res["total"] == 0
    assert res["band"] == "low"
    assert res["partial"] is False


def test_news2_component_weights_and_bands():
    # rr 26 -> 3, spo2 90 -> 3, on_oxygen True -> 2, sbp 88 -> 3,
    # hr 132 -> 3, consciousness voice -> 3, temp 38.4 -> 1  => total 18
    res = R.compute_news2({
        "rr": 26, "spo2": 90, "on_oxygen": True, "sbp": 88, "hr": 132,
        "consciousness": "voice", "temp_c": 38.4,
    })
    assert res["components"] == {
        "rr": 3, "spo2": 3, "on_oxygen": 2, "sbp": 3, "hr": 3, "consciousness": 3, "temp_c": 1,
    }
    assert res["total"] == 18
    assert res["band"] == "high"
    assert res["any_three"] is True


def test_news2_partial_missing_fields_not_imputed():
    res = R.compute_news2({"hr": 125, "on_oxygen": False})  # hr 111-130 -> 2
    assert res["total"] == 2
    assert res["partial"] is True
    assert set(res["missing"]) == {"rr", "spo2", "sbp", "consciousness", "temp_c"}
    assert res["assumed_air"] is False


def test_news2_missing_on_oxygen_assumes_room_air_and_flags():
    res = R.compute_news2({"rr": 16, "spo2": 98})
    assert res["total"] == 0
    assert res["assumed_air"] is True
    assert "on_oxygen" in res["missing"]
    assert res["partial"] is True


# ---------------------------------------------------------------------------
# qSOFA + critical vitals
# ---------------------------------------------------------------------------
def test_qsofa_scores_three_components_and_positive_flag():
    pos = R.compute_qsofa({"rr": 24, "sbp": 96, "consciousness": "voice"})
    assert pos["score"] == 3 and pos["positive"] is True and pos["partial"] is False
    neg = R.compute_qsofa({"rr": 14, "sbp": 120, "consciousness": "alert"})
    assert neg["score"] == 0 and neg["positive"] is False
    partial = R.compute_qsofa({"rr": 24})
    assert partial["score"] == 1 and partial["partial"] is True
    unknown = R.compute_qsofa({})
    assert unknown["score"] is None and unknown["positive"] is False


def test_critical_vitals_classify_extreme_vs_critical():
    crit = R.critical_vitals({
        "spo2": 87, "rr": 26, "sbp": 78, "hr": 165, "temp_c": 40.5, "consciousness": "pain",
    })
    by_code = {c["code"]: c for c in crit}
    assert by_code["spo2_extreme_low"]["level"] == 1
    assert by_code["rr_high"]["level"] == 2
    assert by_code["sbp_extreme_low"]["level"] == 1
    assert by_code["hr_extreme"]["level"] == 1
    assert by_code["temp_abnormal"]["level"] == 2
    assert by_code["consciousness_pain"]["level"] == 1
    assert R.critical_vitals({"hr": 80, "spo2": 98, "rr": 16, "sbp": 120}) == []


# ---------------------------------------------------------------------------
# Trend / deterioration
# ---------------------------------------------------------------------------
def test_trend_triggers_on_each_threshold_and_sets_escalation():
    prev = {"spo2": 97, "rr": 18, "sbp": 120, "hr": 90, "temp_c": 37.0, "consciousness": "alert"}
    new = {"spo2": 93, "rr": 23, "sbp": 99, "hr": 112, "temp_c": 38.6, "consciousness": "voice"}
    trend = R.compute_trend(prev, new, prev_news2=1, new_news2=9, prev_machine_urgency=4)
    rules = {t["rule"] for t in trend["triggers"]}
    assert rules == {"spo2_drop", "rr_rise", "sbp_drop", "hr_rise", "temp_rise", "consciousness_worse", "news2_rise"}
    assert trend["deteriorating"] is True
    assert trend["escalation_level"] == 3
    assert "SpO2 97→93" in trend["change_summary"]
    assert trend["deltas"]["news2"]["delta"] == 8


def test_trend_below_thresholds_is_not_deteriorating():
    prev = {"spo2": 97, "rr": 18, "sbp": 120, "hr": 90, "temp_c": 37.0, "consciousness": "alert"}
    new = {"spo2": 95, "rr": 21, "sbp": 103, "hr": 109, "temp_c": 38.0, "consciousness": "alert"}
    trend = R.compute_trend(prev, new, prev_news2=2, new_news2=3, prev_machine_urgency=3)
    assert trend["deteriorating"] is False
    assert trend["triggers"] == []
    assert trend["escalation_level"] is None


def test_trend_ignores_missing_previous_or_new_values():
    trend = R.compute_trend({"spo2": 97}, {"spo2": 88, "rr": 30}, None, None, 3)
    assert {t["rule"] for t in trend["triggers"]} == {"spo2_drop"}


# ---------------------------------------------------------------------------
# Safety floors
# ---------------------------------------------------------------------------
def _clinical(**vitals):
    return R.build_clinical_context(vitals)


def test_floor_single_red_flag_at_least_emergent():
    normal = dict(hr=80, rr=16, spo2=98, on_oxygen=False, sbp=120, temp_c=36.8, consciousness="alert")
    res = R.apply_safety_floors(5, red_flags=["chest_pain"], clinical=_clinical(**normal))
    assert res["machine_urgency"] == 2
    assert res["floor_level"] == 2
    assert res["raised"] is True
    assert [t["rule"] for t in res["applied"]] == ["red_flag_single"]
    assert [t["rule"] for t in res["triggered"]] == ["red_flag_single"]


def test_floor_two_red_flags_immediate():
    res = R.apply_safety_floors(5, red_flags=["chest_pain", "shock_signs"], clinical=_clinical(hr=80))
    assert res["machine_urgency"] == 1
    assert "red_flag_multiple" in {t["rule"] for t in res["triggered"]}


def test_floor_red_flag_plus_critical_vital_immediate():
    res = R.apply_safety_floors(5, red_flags=["active_bleeding"], clinical=_clinical(spo2=90))
    assert res["machine_urgency"] == 1
    rules = {t["rule"] for t in res["triggered"]}
    assert {"red_flag_single", "red_flag_plus_critical_vital", "critical_vital"} <= rules


def test_floor_critical_vital_levels():
    critical = R.apply_safety_floors(5, red_flags=[], clinical=_clinical(spo2=89))
    assert critical["machine_urgency"] == 2
    extreme = R.apply_safety_floors(5, red_flags=[], clinical=_clinical(spo2=85))
    assert extreme["machine_urgency"] == 1


def test_floor_multiple_critical_vitals_immediate():
    res = R.apply_safety_floors(5, red_flags=[], clinical=_clinical(spo2=89, sbp=85))
    assert res["machine_urgency"] == 1
    assert "multiple_critical_vitals" in {t["rule"] for t in res["triggered"]}


def test_floor_news2_thresholds():
    # rr 22 -> 2, spo2 93 -> 2, sbp 105 -> 1, hr 115 -> 2, temp 39.4 -> 2 => 9
    c9 = _clinical(rr=22, spo2=93, on_oxygen=False, sbp=105, hr=115, temp_c=39.4, consciousness="alert")
    assert c9["news2"]["total"] == 9
    r9 = R.apply_safety_floors(5, red_flags=[], clinical=c9)
    assert r9["machine_urgency"] == 1
    assert "news2_critical" in {t["rule"] for t in r9["triggered"]}
    # rr 22 -> 2, spo2 95 -> 1, sbp 105 -> 1, hr 125 -> 2, temp 38.6 -> 1 => 7
    c7 = _clinical(rr=22, spo2=95, on_oxygen=False, sbp=105, hr=125, temp_c=38.6, consciousness="alert")
    assert c7["news2"]["total"] == 7
    r7 = R.apply_safety_floors(5, red_flags=[], clinical=c7)
    assert r7["machine_urgency"] == 2
    assert "news2_high" in {t["rule"] for t in r7["triggered"]}


def test_floor_qsofa_positive_at_least_emergent():
    # no critical vitals, qSOFA 2 (rr 22, sbp 100), NEWS2 3 -> floor 2 from qSOFA
    c = _clinical(rr=22, spo2=98, on_oxygen=False, sbp=100, hr=70, temp_c=36.8, consciousness="alert")
    assert c["qsofa"]["score"] == 2
    assert c["qsofa"]["positive"] is True
    res = R.apply_safety_floors(5, red_flags=[], clinical=c)
    assert res["machine_urgency"] == 2
    assert "qsofa_positive" in {t["rule"] for t in res["triggered"]}


def test_floor_missing_data():
    # 3 of 5 core vitals missing -> Urgent (3)
    r3 = R.apply_safety_floors(5, red_flags=[], clinical=_clinical(hr=70, spo2=97))
    assert r3["machine_urgency"] == 3
    assert "missing_core_vitals" in {t["rule"] for t in r3["triggered"]}
    # only SpO2 missing -> cannot be Low priority (4)
    r4 = R.apply_safety_floors(5, red_flags=[], clinical=_clinical(hr=70, rr=16, sbp=118, consciousness="alert"))
    assert r4["machine_urgency"] == 4
    assert {t["rule"] for t in r4["triggered"]} == {"missing_key_vital"}
    # only RR missing likewise
    r4b = R.apply_safety_floors(5, red_flags=[], clinical=_clinical(hr=70, spo2=98, sbp=118, consciousness="alert"))
    assert r4b["machine_urgency"] == 4
    # all vitals present and normal -> no floor, model level stands
    r5 = R.apply_safety_floors(
        5, red_flags=[],
        clinical=_clinical(hr=70, rr=16, spo2=98, sbp=118, temp_c=36.8, consciousness="alert"),
    )
    assert r5["machine_urgency"] == 5
    assert r5["floor_level"] is None
    assert r5["triggered"] == []


def test_floor_trend_escalation_at_least_one_level_above_previous():
    vitals = {"spo2": 94, "rr": 19, "sbp": 122, "hr": 92, "temp_c": 37.0, "consciousness": "alert"}
    prev = {"spo2": 98, "rr": 16, "sbp": 122, "hr": 92, "temp_c": 37.0, "consciousness": "alert"}
    trend = R.compute_trend(prev, vitals, 0, 2, prev_machine_urgency=5)
    assert trend["deteriorating"] is True
    res = R.apply_safety_floors(5, red_flags=[], clinical=_clinical(**vitals), trend=trend, previous_machine_urgency=5)
    assert res["machine_urgency"] == 4
    assert "trend_escalation" in {t["rule"] for t in res["triggered"]}


def test_floors_only_raise_priority_never_lower_it():
    # model already says Immediate; weak floors (missing key vital = 4) must not lower it
    res = R.apply_safety_floors(1, red_flags=[], clinical=_clinical(hr=70, sbp=118, consciousness="alert"))
    assert res["machine_urgency"] == 1
    assert res["raised"] is False
    assert res["applied"] == []
    assert res["triggered"], "triggered still records what was evaluated"


def test_floors_record_full_decision_trail():
    res = R.apply_safety_floors(4, red_flags=["chest_pain"], clinical=_clinical(hr=110, rr=16, spo2=98, sbp=118))
    assert set(res) == {"ml_level", "machine_urgency", "floor_level", "triggered", "applied", "raised"}
    assert res["ml_level"] == 4
    assert res["machine_urgency"] == 2
    assert all("rule" in t and "level" in t and "detail" in t for t in res["triggered"])


# ---------------------------------------------------------------------------
# Queue ordering
# ---------------------------------------------------------------------------
def _item(pid, eff, *, pin=False, expected=3.0, arrival="2026-12-19T10:00:00.000Z"):
    return {
        "patient_id": pid, "effective_urgency": eff, "expected_level": expected,
        "arrival_at": arrival, "override": {"pin_to_top": True} if pin else None,
    }


def test_queue_sort_key_orders_by_urgency_then_pin_then_expected_then_arrival_then_id():
    items = [
        _item("PT-6", 2, expected=1.4, arrival="2026-12-19T10:00:00.000Z"),
        _item("PT-5", 2, pin=True, expected=2.9, arrival="2026-12-19T10:05:00.000Z"),
        _item("PT-1", 1, expected=2.0, arrival="2026-12-19T10:00:00.000Z"),
        _item("PT-3", 2, expected=1.2, arrival="2026-12-19T10:02:00.000Z"),
        _item("PT-2", 2, expected=1.2, arrival="2026-12-19T10:02:00.000Z"),
        _item("PT-4", 2, expected=1.2, arrival="2026-12-19T10:01:00.000Z"),
        _item("PT-7", 5, expected=4.8, arrival="2026-12-19T09:00:00.000Z"),
    ]
    ordered = [it["patient_id"] for it in sorted(items, key=queue_sort_key)]
    assert ordered == ["PT-1", "PT-5", "PT-4", "PT-2", "PT-3", "PT-6", "PT-7"]


def test_urgency_labels_and_options():
    assert [urgency_label(i) for i in (1, 2, 3, 4, 5)] == [
        "Immediate", "Emergent", "Urgent", "Standard", "Low priority",
    ]
    assert urgency_label(None) == "Unassigned"
