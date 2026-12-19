"""End-to-end API, WebSocket and service tests on an offline isolated app.

All Gemini calls are disabled in this fixture, so every intake and simulation
runs deterministically on the local ML model + clinical rules + local NLP +
deterministic templates. Tests in this module are ordered and share one app so
the workflow (intake -> re-score -> override -> surge -> reset) is exercised
against real persisted state.
"""
from __future__ import annotations

import time

import pytest

from backend.app.config import DISCLAIMER

FULL_WORSENING = {
    "hr": 132, "rr": 29, "spo2": 88, "sbp": 82, "dbp": 50, "temp_c": 40.2,
    "consciousness": "voice", "on_oxygen": True,
}

FEVER_INTAKE = {
    "age": 30, "sex": "female",
    "complaint_text": "High fever since two days with chills and burning urine.",
    "vitals": {
        "hr": 108, "rr": 20, "spo2": 96, "sbp": 104, "dbp": 66, "temp_c": 39.4,
        "consciousness": "alert", "on_oxygen": False,
    },
}

MODERATE_FEVER_INTAKE = {
    "age": 45, "sex": "male",
    "complaint_text": "Fever and cough since two days.",
    "vitals": {
        "hr": 96, "rr": 18, "spo2": 97, "sbp": 118, "dbp": 76, "temp_c": 38.0,
        "consciousness": "alert", "on_oxygen": False,
    },
}

MODERATE_WORSENING = {
    "hr": 118, "rr": 24, "spo2": 93, "sbp": 98, "dbp": 64, "temp_c": 39.6,
    "consciousness": "voice", "on_oxygen": True,
}

MILD_INTAKE = {
    "age": 26, "sex": "female",
    "complaint_text": "Mild cold and cough since two days, routine checkup.",
    "vitals": {
        "hr": 76, "rr": 16, "spo2": 98, "sbp": 118, "dbp": 76, "temp_c": 36.8,
        "consciousness": "alert", "on_oxygen": False,
    },
}


def _counts(client) -> dict:
    return client.get("/api/health").json()["database"]["counts"]


def _wait_until(predicate, *, timeout: float = 30.0, interval: float = 0.15, what: str = "condition"):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"Timed out waiting for {what}; last={last!r}")


# ---------------------------------------------------------------------------
# 1. Health + static frontend
# ---------------------------------------------------------------------------
def test_health_reports_model_retriever_and_honest_degraded_mode(api_app):
    client = api_app.client
    assert client.get("/healthz").json() == {"status": "ok"}

    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["database"]["ok"] is True
    assert h["database"]["counts"]["patients"] == 0, "fresh test DB starts empty (seed_on_start=False)"
    assert h["model"]["loaded"] is True and h["model"]["error"] is None
    assert h["model"]["version"] == "urgency-hgb-1.0.1"
    assert h["retriever"]["backend"] == "tfidf+bm25"
    assert h["retriever"]["degraded"] is False and h["retriever"]["dense_available"] is False
    assert h["demo_mode"] is True and h["llm_force_down"] is False and h["seeding"] is False
    assert h["pipeline"]["engine"] == "LangGraph StateGraph"
    assert h["pipeline"]["nodes"] == [
        "validate_intake", "structure_complaint", "build_features", "score_risk",
        "retrieve_evidence", "explain", "guardrail_check", "publish_score",
    ]
    # Gemini is disabled in tests: the mode must say so loudly, not silently.
    mode = h["mode"]
    assert mode["degraded"] is True
    assert mode["reasons"] == ["gemini_unavailable"]
    assert mode["gemini"]["state"] == "unavailable" and mode["gemini"]["enabled"] is False
    assert "DEGRADED MODE" in mode["banner"] and "Nothing is silently failed" in mode["banner"]
    assert mode["embedding_backend"] == "tfidf+bm25"
    assert mode["langfuse"] == "not_configured"
    assert h["surge"]["status"] == "idle"

    # Frontend is served from the same origin (no CDN dependency)
    root = client.get("/")
    assert root.status_code == 200 and "PulseQueue" in root.text
    mc = client.get("/model-card.html")
    assert mc.status_code == 200 and "model" in mc.text.lower()


# ---------------------------------------------------------------------------
# 2. WebSocket snapshot/ping/refresh + partial intake broadcast
# ---------------------------------------------------------------------------
def test_websocket_and_partial_intake_accepted_with_safety_floor(api_app):
    client = api_app.client
    with client.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["queue"] == [] and snap["counts"]["total"] == 0
        assert snap["mode"]["degraded"] is True
        assert snap["disclaimer"] == DISCLAIMER
        assert len(snap["urgency_scale"]) == 5

        ws.send_text("ping")
        pong = ws.receive_json()
        assert pong["type"] == "pong" and pong["server_time"]

        ws.send_text("refresh")
        assert ws.receive_json()["type"] == "snapshot"

        # Partial intake: complaint only, no vitals at all. Must be accepted.
        r = client.post("/api/patients", json={
            "age": 34, "sex": "female",
            "complaint_text": "Mild headache and cold since morning, no chest pain, no breathlessness.",
        })
        assert r.status_code == 201, r.text
        item = r.json()["item"]
        assert item["missing_core_count"] == 5
        assert item["missing_core"] == ["hr", "rr", "spo2", "sbp", "consciousness"]
        assert item["completeness"] == 0.0
        assert item["news2"]["total"] is None
        assert item["qsofa"]["score"] is None
        # The deterministic missing-data floor refuses to leave an unmeasured patient below Urgent:
        # machine urgency is min(model level, floor 3) and the floor only raises priority.
        assert "missing_core_vitals" in item["floors"]["triggered"]
        assert item["floors"]["floor_level"] == 3
        assert item["machine_urgency"] == min(item["ml_level"], 3)
        assert item["machine_urgency"] <= 3
        assert item["effective_urgency"] == item["machine_urgency"]
        assert item["reason_source"] == "template_local"
        assert item["reason"] and "\n" not in item["reason"]
        assert item["reason"] == item["reason_template"]
        assert item["degraded"] is True and "gemini_unavailable" in item["degraded_reasons"]
        assert item["confirm_with_patient"] is True
        assert "local_extraction_low_confidence" in item["quality_flags"]
        assert item["complaint_category"] == "other", "low-confidence local guess must not be shown as a confident category"

        evt = ws.receive_json()
        assert evt["type"] == "score_published" and evt["cause"] == "intake"
        assert evt["alert"] is None
        assert evt["item"]["patient_id"] == item["patient_id"]
        assert len(evt["queue"]) == 1

        # Concurrency: 5 more partial intakes in a row stay ordered and all stored.
        for i in range(4):
            rr = client.post("/api/patients", json={
                "age": 20 + i, "sex": "male", "complaint_text": f"Minor injury to finger, small cut, complaint #{i}",
                "vitals": {"hr": 72 + i},
            })
            assert rr.status_code == 201
            ws.receive_json()  # score_published
        assert client.get("/api/queue").json()["counts"]["total"] == 5
        assert client.get("/api/queue").json()["counts"]["missing_core_any"] == 5

    # Patient detail carries the full audit trail and pipeline payload
    d = client.get(f"/api/patients/{item['patient_id']}").json()
    assert d["patient"]["patient_id"] == item["patient_id"]
    assert len(d["readings"]) == 1 and len(d["score_history"]) == 1
    assert d["overrides"] == [] and d["active_override"] is None
    kinds = [e["event_type"] for e in d["audit"]]
    assert kinds == ["patient_arrived", "reading_recorded", "score_published"]
    pl = d["latest_payload"]
    assert pl["schema"] == "score-payload-1.0"
    assert pl["trace_id"] == item["trace_id"]
    assert pl["llm_policy"]["mode"] == "live"
    assert pl["explanation"]["source"] == "template_local"
    assert pl["explanation"]["template"] == pl["explanation"]["final"]
    assert pl["explanation"]["llm"]["allowed"] is False and pl["explanation"]["llm"]["called"] is False
    assert pl["explanation"]["llm"]["blocked_reason"] == "not_allowed"
    assert pl["extraction"]["llm"]["allowed"] is False and pl["extraction"]["llm"]["called"] is False
    triggered_rules = [f["rule"] for f in pl["floors"]["triggered"]]
    assert "missing_core_vitals" in triggered_rules
    assert pl["floors"]["raised"] == (int(pl["model"]["ml_level"]) > 3)
    assert pl["model"]["ml_level"] == item["ml_level"]
    assert set(pl["model"]["probs"]) == {"1", "2", "3", "4", "5"}
    assert abs(sum(pl["model"]["probs"].values()) - 1.0) < 0.01
    assert 1 <= len(pl["evidence"]) <= 3
    assert pl["retrieval"]["backend"] == "tfidf+bm25"
    assert item["patient_id"] in [e["patient_id"] for e in client.get("/api/audit").json()["entries"]]


# ---------------------------------------------------------------------------
# 3. Impossible values rejected; nothing stored
# ---------------------------------------------------------------------------
def test_impossible_intake_is_rejected_and_never_stored(api_app):
    client = api_app.client
    before = _counts(client)
    r = client.post("/api/patients", json={
        "age": 40, "sex": "female", "complaint_text": "Fever since one day",
        "vitals": {"hr": 420, "spo2": 130, "sbp": 100, "dbp": 120},
    })
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert detail["code"] == "validation_failed"
    assert "not recorded" in detail["message"].lower() or "rejected" in detail["message"].lower()
    fields = {e["field"] for e in detail["errors"]}
    assert {"vitals.hr", "vitals.spo2", "vitals.dbp"} <= fields
    assert all(e["message"] for e in detail["errors"])
    assert _counts(client) == before, "rejected intake must not create patient / reading / audit rows"

    # Later pydantic/schema failures and demographic impossibilities share the clean error shape.
    r2 = client.post("/api/patients", json={"age": "abc", "sex": "female", "complaint_text": "fever"})
    assert r2.status_code == 422 and r2.json()["detail"]["code"] == "validation_failed"
    assert any(e["field"] == "age" for e in r2.json()["detail"]["errors"])

    r3 = client.post("/api/patients", json={
        "age": 12, "sex": "male", "complaint_text": "fever since morning", "vitals": {"hr": 80},
    })
    assert r3.status_code == 422
    assert "age" in {e["field"] for e in r3.json()["detail"]["errors"]}

    r4 = client.post("/api/patients", json={
        "age": 40, "sex": "male", "complaint_text": "fever since morning",
        "vitals": {"consciousness": "asleep"},
    })
    assert r4.status_code == 422
    assert "vitals.consciousness" in {e["field"] for e in r4.json()["detail"]["errors"]}
    assert _counts(client) == before, "no invalid request may mutate persisted state"


# ---------------------------------------------------------------------------
# 4. Re-score on new readings + explicit 'what changed' deterioration alert
# ---------------------------------------------------------------------------
def test_new_reading_rescores_and_broadcasts_what_changed_alert(api_app):
    client = api_app.client
    r = client.post("/api/patients", json=FEVER_INTAKE)
    assert r.status_code == 201, r.text
    p1 = r.json()["item"]
    pid = p1["patient_id"]
    assert p1["machine_urgency"] == 3 and p1["effective_urgency"] == 3
    assert p1["complaint_category"] == "fever_infection"
    assert p1["floors"]["applied"] == []
    assert p1["news2"]["total"] == 4
    assert p1["reason_source"] == "template_local" and p1["degraded"] is True
    assert p1["reading_seq"] == 1 and p1["score_seq"] == 1

    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "snapshot"

        r2 = client.post(f"/api/patients/{pid}/readings", json={"vitals": FULL_WORSENING})
        assert r2.status_code == 200, r2.text
        body = r2.json()
        item = body["item"]
        alert = body["alert"]

        assert item["machine_urgency"] == 1 and item["effective_urgency"] == 1
        assert item["reading_seq"] == 2 and item["score_seq"] == 2
        assert item["deteriorating"] is True
        assert "SpO2 96→88" in item["trend_summary"]

        assert alert is not None
        assert alert["type"] == "deterioration" and alert["severity"] == "critical"
        assert alert["deteriorating"] is True
        assert alert["patient_id"] == pid
        assert alert["from_urgency"] == 3 and alert["to_urgency"] == 1
        assert alert["from_label"] == "Urgent" and alert["to_label"] == "Immediate"
        assert "Deterioration detected" in alert["title"]
        assert "SpO2 96→88" in alert["message"] and "RR 20→29" in alert["message"]
        assert "Urgent→Immediate" in alert["message"]
        assert "NEWS2 4→19" in alert["change_summary"]
        assert alert["alert_id"].startswith("AL-") and alert["trace_id"] == item["trace_id"]
        assert alert["event_id"] == item["score_event_id"]
        assert body["score"]["alert"] == alert

        # WS ordering: score_published first, then the prominent deterioration_alert.
        evt = ws.receive_json()
        assert evt["type"] == "score_published" and evt["cause"] == "reading"
        assert evt["alert"]["alert_id"] == alert["alert_id"]
        assert evt["item"]["effective_urgency"] == 1
        det = ws.receive_json()
        assert det["type"] == "deterioration_alert"
        assert det["alert"]["alert_id"] == alert["alert_id"]
        assert det["alert"]["deteriorating"] is True

    q = client.get("/api/queue").json()
    assert q["queue"][0]["patient_id"] == pid and q["queue"][0]["rank"] == 1
    assert q["alerts"][0]["alert_id"] == alert["alert_id"]
    assert q["counts"]["deteriorating"] >= 1

    d = client.get(f"/api/patients/{pid}").json()
    assert len(d["readings"]) == 2 and len(d["score_history"]) == 2
    h1, h2 = d["score_history"]
    assert h1["machine_urgency"] == 3 and h1["deteriorating"] is False and h1["alert"] is None
    assert h2["machine_urgency"] == 1 and h2["deteriorating"] is True
    assert h2["alert"]["type"] == "deterioration"
    trend_rules = {t["rule"] for t in d["latest_payload"]["trend"]["triggers"]}
    assert {"spo2_drop", "rr_rise", "sbp_drop", "hr_rise", "consciousness_worse", "news2_rise"} <= trend_rules
    # The model itself already escalates to Immediate here; floors still record what they checked.
    assert h2["model_suggestion"] == 1 and h2["machine_urgency"] == 1
    assert d["item"]["floors"]["raised"] is False
    assert d["item"]["floors"]["floor_level"] == 1
    assert {"critical_vital", "multiple_critical_vitals", "news2_critical", "qsofa_positive"} <= set(
        d["item"]["floors"]["triggered"]
    )
    assert d["latest_payload"]["floors"]["raised"] is False
    assert d["latest_payload"]["floors"]["floor_level"] == 1
    assert d["latest_payload"]["previous"]["seq"] == 1
    audit_types = [e["event_type"] for e in d["audit"]]
    assert audit_types.count("reading_recorded") == 2
    assert audit_types.count("score_published") == 2
    # detail audit is chronological: the newest entry is the second score_published
    latest_audit = d["audit"][-1]
    assert latest_audit["event_type"] == "score_published"
    assert latest_audit["data"]["alert_type"] == "deterioration"
    assert latest_audit["data"]["priority_before"] == 3 and latest_audit["data"]["priority_after"] == 1
    assert latest_audit["data"]["reading_seq"] == 2
    first_audit = next(e for e in d["audit"] if e["event_type"] == "score_published")
    assert first_audit["data"]["alert_type"] is None and first_audit["data"]["reading_seq"] == 1
    assert client.get("/api/audit/verify").json()["ok"] is True

    # A mild, non-worsening follow-up reading yields an explicit info alert instead.
    r3 = client.post(f"/api/patients/{pid}/readings", json={"vitals": {
        "hr": 104, "rr": 24, "spo2": 94, "sbp": 104, "dbp": 66, "temp_c": 38.8,
        "consciousness": "alert", "on_oxygen": True,
    }})
    assert r3.status_code == 200
    a3 = r3.json()["alert"]
    assert a3 is not None and a3["alert_id"].startswith("AL-")
    # Improvement must not trigger any deterioration floor; it gets a non-warning alert.
    assert r3.json()["item"]["deteriorating"] is False
    assert a3["severity"] == "info"
    assert a3["type"] in ("priority_reduced", "rescore_unchanged")


# ---------------------------------------------------------------------------
# 5. Overrides: mandatory reason, pin, persistence across re-scores, clear
# ---------------------------------------------------------------------------
def test_override_mandatory_reason_pin_persistence_and_clear(api_app):
    client = api_app.client
    r = client.post("/api/patients", json=MODERATE_FEVER_INTAKE)
    assert r.status_code == 201, r.text
    b1 = r.json()["item"]
    pid = b1["patient_id"]
    assert b1["machine_urgency"] == 3 and b1["effective_urgency"] == 3
    before = _counts(client)

    # Mandatory reason: blank / too-short is rejected and nothing is stored.
    for bad_reason in ("", "  ", "ok", "   x "):
        rb = client.post(f"/api/patients/{pid}/override", json={"new_urgency": 2, "reason": bad_reason})
        assert rb.status_code == 422, (bad_reason, rb.text)
        assert rb.json()["detail"]["code"] == "validation_failed"
        assert "reason" in {e["field"] for e in rb.json()["detail"]["errors"]}
    rb2 = client.post(f"/api/patients/{pid}/override", json={"new_urgency": 6, "reason": "Valid reason"})
    assert rb2.status_code == 422
    assert "new_urgency" in {e["field"] for e in rb2.json()["detail"]["errors"]}
    assert client.post("/api/patients/PT-999/override", json={"new_urgency": 2, "reason": "Valid reason"}).status_code == 404
    assert _counts(client)["overrides"] == before["overrides"]

    # Valid override: effective changes, machine suggestion is preserved, pin recorded.
    rv = client.post(f"/api/patients/{pid}/override", json={
        "new_urgency": 5, "reason": "Clinician reviewed at bedside; lower priority for now",
        "pin_to_top": True, "actor": "Dr Test",
    })
    assert rv.status_code == 200, rv.text
    ov_body = rv.json()
    item = ov_body["item"]
    assert item["effective_urgency"] == 5 and item["effective_label"] == "Low priority"
    assert item["machine_urgency"] == 3 and item["machine_label"] == "Urgent"
    assert item["model_suggestion"] == 3, "override must never overwrite the model suggestion"
    assert item["override_active"] is True and item["pinned"] is True
    assert item["override"]["new_urgency"] == 5 and item["override"]["actor"] == "Dr Test"
    assert item["override"]["pin_to_top"] is True
    assert "bedside" in item["override"]["reason"]
    assert "model suggestion Urgent preserved" in ov_body["notice"]
    assert ov_body["override"]["action"] == "override"
    assert ov_body["override"]["previous_urgency"] == 3 and ov_body["override"]["model_suggestion"] == 3
    assert ov_body["override"]["machine_urgency"] == 3
    override_id = ov_body["override"]["override_id"]

    d = client.get(f"/api/patients/{pid}").json()
    assert d["active_override"]["override_id"] == override_id
    assert len(d["overrides"]) == 1 and d["overrides"][0]["action"] == "override"
    staff_entry = next(e for e in d["audit"] if e["event_type"] == "staff_override")
    assert staff_entry["actor"] == "Dr Test" and staff_entry["patient_id"] == pid
    assert staff_entry["data"]["reason"].startswith("Clinician reviewed at bedside")
    assert staff_entry["data"]["new_urgency"] == 5 and staff_entry["data"]["model_suggestion"] == 3
    assert client.get("/api/audit/verify").json()["ok"] is True

    # A new reading re-scores the machine priority, but the override remains in force
    # and the alert explicitly says so.
    rr = client.post(f"/api/patients/{pid}/readings", json={"vitals": MODERATE_WORSENING})
    assert rr.status_code == 200, rr.text
    rbody = rr.json()
    assert rbody["item"]["ml_level"] == 2
    assert rbody["item"]["machine_urgency"] == 1, "floor raises the ML suggestion (Emergent) to Immediate"
    assert rbody["item"]["floors"]["raised"] is True
    assert "news2_critical" in rbody["item"]["floors"]["applied"]
    assert rbody["item"]["effective_urgency"] == 5, "staff override still governs queue priority"
    assert rbody["item"]["override_active"] is True and rbody["item"]["pinned"] is True
    alert = rbody["alert"]
    assert alert["type"] == "deterioration_observed" and alert["severity"] == "warning"
    assert alert["deteriorating"] is True
    assert alert["from_urgency"] == 5 and alert["to_urgency"] == 5
    assert "priority remains Low priority" in alert["title"]
    assert "(staff override active)" in alert["message"]
    assert "SpO2 97→93" in alert["change_summary"]

    # Patient detail shows latest score vs override separately
    d2 = client.get(f"/api/patients/{pid}").json()
    assert d2["item"]["effective_urgency"] == 5 and d2["item"]["machine_urgency"] == 1
    assert len(d2["score_history"]) == 2 and d2["score_history"][-1]["override_active"] is True
    assert d2["active_override"]["new_urgency"] == 5

    # Clear: append-only clear row; effective returns to current machine priority.
    rc = client.post(f"/api/patients/{pid}/override/clear", json={"actor": "Dr Test", "reason": "Patient reassessed"})
    assert rc.status_code == 200, rc.text
    cbody = rc.json()
    assert cbody["item"]["effective_urgency"] == cbody["item"]["machine_urgency"] == 1
    assert cbody["item"]["override_active"] is False and cbody["item"]["override"] is None
    assert cbody["item"]["pinned"] is False
    assert "returns to machine priority Immediate" in cbody["notice"]
    assert cbody["override"]["action"] == "clear" and cbody["override"]["new_urgency"] is None
    assert cbody["override"]["previous_urgency"] == 5

    # Clearing again is a visible conflict, not a silent no-op.
    rc2 = client.post(f"/api/patients/{pid}/override/clear", json={})
    assert rc2.status_code == 409
    assert rc2.json()["detail"]["code"] == "no_active_override"
    assert client.post("/api/patients/PT-999/override/clear", json={}).status_code == 404

    d3 = client.get(f"/api/patients/{pid}").json()
    assert d3["active_override"] is None
    assert [o["action"] for o in d3["overrides"]] == ["override", "clear"]
    assert d3["overrides"][0]["override_id"] == override_id
    assert d3["overrides"][0]["model_suggestion"] == 3 and d3["overrides"][0]["machine_urgency"] == 3
    assert d3["overrides"][1]["override_id"] != override_id
    assert [e["event_type"] for e in d3["audit"]].count("staff_override") == 1
    assert [e["event_type"] for e in d3["audit"]].count("override_cleared") == 1
    assert client.get("/api/audit/verify").json()["ok"] is True


# ---------------------------------------------------------------------------
# 6. Reading validation & 404s
# ---------------------------------------------------------------------------
def test_reading_and_patient_lookup_errors_are_clean(api_app):
    client = api_app.client
    pid = client.get("/api/queue").json()["queue"][0]["patient_id"]
    before = _counts(client)

    r404 = client.post("/api/patients/PT-999/readings", json={"vitals": {"hr": 80}})
    assert r404.status_code == 404 and r404.json()["detail"]["code"] == "patient_not_found"
    assert client.get("/api/patients/PT-999").status_code == 404
    assert client.get("/api/patients/PT-999").json()["detail"]["code"] == "patient_not_found"

    r_empty = client.post(f"/api/patients/{pid}/readings", json={"vitals": {}})
    assert r_empty.status_code == 422 and r_empty.json()["detail"]["code"] == "validation_failed"
    assert "vitals" in {e["field"] for e in r_empty.json()["detail"]["errors"]}

    r_bad = client.post(f"/api/patients/{pid}/readings", json={"vitals": {"hr": 999, "spo2": 5}})
    assert r_bad.status_code == 422
    fields = {e["field"] for e in r_bad.json()["detail"]["errors"]}
    assert {"vitals.hr", "vitals.spo2"} <= fields

    r_schema = client.post(f"/api/patients/{pid}/readings", json={"vitals": {"on_oxygen": "maybe"}})
    assert r_schema.status_code == 422
    assert "vitals.on_oxygen" in {e["field"] for e in r_schema.json()["detail"]["errors"]}
    assert _counts(client) == before, "invalid readings must not be stored"


# ---------------------------------------------------------------------------
# 7. Audit log filtering, hash chain verification
# ---------------------------------------------------------------------------
def test_audit_endpoints_expose_chain_and_filtering(api_app):
    client = api_app.client
    a = client.get("/api/audit?limit=5").json()
    assert len(a["entries"]) == 5 and a["count"] == 5 and a["total"] > 5
    assert a["chain"]["ok"] is True and a["chain"]["entries"] == a["total"]
    ids = [e["audit_id"] for e in a["entries"]]
    assert ids == sorted(ids, reverse=True)
    for e in a["entries"]:
        assert len(e["entry_hash"]) == 64 and len(e["prev_hash"]) == 64
        assert e["event_type"] in {
            "service_started", "patient_arrived", "reading_recorded", "score_published",
            "staff_override", "override_cleared", "system_mode_changed", "demo_reset",
        }

    v = client.get("/api/audit/verify").json()
    assert v["ok"] is True and v["entries"] == v["checked"] == a["total"]
    assert v["algorithm"].startswith("sha256(")
    assert len(v["head_hash"]) == 64 and v.get("error") is None

    ov = client.get("/api/audit", params={"event_type": "staff_override"}).json()
    assert ov["count"] >= 1 and all(e["event_type"] == "staff_override" for e in ov["entries"])
    first_pid = ov["entries"][0]["patient_id"]
    by_pid = client.get("/api/audit", params={"patient_id": first_pid, "verify": "false"}).json()
    assert by_pid["count"] >= 3 and all(e["patient_id"] == first_pid for e in by_pid["entries"])
    assert "chain" not in by_pid
    after = client.get("/api/audit", params={"after_id": a["entries"][0]["audit_id"]}).json()
    assert after["count"] == 0 and after["entries"] == []

    bad = client.get("/api/audit?limit=0")
    assert bad.status_code == 422


# ---------------------------------------------------------------------------
# 8. Shift brief (template fallback when Gemini is unavailable)
# ---------------------------------------------------------------------------
def test_shift_brief_template_fallback_and_facts(api_app):
    client = api_app.client
    q = client.get("/api/queue").json()
    r = client.post("/api/brief")
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["source"] == "template_local"
    assert b["degraded"] is True and b["degraded_reasons"] == ["gemini_unavailable"]
    assert b["summary"] == b["template"]
    assert b["guardrail"]["checked"] is True and b["guardrail"]["passed"] is True
    facts = b["facts"]
    assert facts["queue_total"] == q["counts"]["total"]
    assert facts["synthetic_patients_only"] is True
    assert facts["by_priority"]["P1"] == q["counts"]["by_effective_urgency"]["1"]
    assert facts["priority_sums"]["immediate_or_emergent"] == (
        facts["by_priority"]["P1"] + facts["by_priority"]["P2"]
    )
    assert facts["staff_overrides_active"] == q["counts"]["override_active"]
    assert facts["with_worsening_trend"] == q["counts"]["deteriorating"]
    assert f"{facts['queue_total']} patients are in the queue" in b["summary"]
    assert "All patients are synthetic; staff make every clinical decision." in b["summary"]
    assert b["brief_id"].startswith("br-") and b["prompt_version"] == "shift-brief-v1"
    assert "\n" not in b["summary"]


# ---------------------------------------------------------------------------
# 9. Model card + trace tail
# ---------------------------------------------------------------------------
def test_model_card_and_trace_tail_endpoints(api_app):
    client = api_app.client
    mc = client.get("/api/model-card").json()
    assert mc["app"]["name"] == "PulseQueue" and mc["app"]["disclaimer"] == DISCLAIMER
    comp = mc["components"]
    assert comp["urgency_model"]["version"] == "urgency-hgb-1.0.1"
    assert comp["urgency_model"]["scorer_kind"] == "raw_hgb"
    assert comp["urgency_model"]["policy"] == {"under_cost": 4.0, "critical_under_cost": 8.0, "over_cost": 1.0}
    assert comp["safety_rules"]["version"] == "clinical-rules-1.0.0"
    assert "ranking" in comp["llm"]["never_used_for"]
    assert comp["llm"]["model"] and comp["llm"]["prompt_versions"]["explain_refine"] == "explain-refine-v2"
    assert comp["retrieval"]["backend"] == "tfidf+bm25"
    assert comp["pipeline"]["engine"].startswith("LangGraph StateGraph")
    metrics = mc["metrics"]
    assert metrics["test"]["system_with_safety_floors"]["under_triage_rate"] <= 0.05
    assert metrics["test"]["system_with_safety_floors"]["severe_under_triage_rate"] <= 0.005
    assert mc["complaint_nlp_metrics"]["holdout_accuracy"] == 1.0
    assert mc["runtime"]["langfuse"] == "not_configured"
    assert any("not a medical device" in x.lower() for x in mc["not_for"])
    assert len(mc["limitations"]) >= 5

    tr = client.get("/api/traces?limit=8").json()
    assert len(tr["entries"]) >= 5
    assert tr["file"].endswith("traces.jsonl")
    for entry in tr["entries"]:
        assert {"ts", "kind", "trace_id", "status", "data"} <= set(entry)
    all_kinds = {e["kind"] for e in client.get("/api/traces?limit=300").json()["entries"]}
    assert "triage_score" in all_kinds
    assert client.get("/api/traces?limit=0").status_code == 422


# ---------------------------------------------------------------------------
# 10. Demo outage toggle -> visible degraded mode
# ---------------------------------------------------------------------------
def test_gemini_outage_toggle_is_audited_broadcast_and_marks_new_scores(api_app):
    client = api_app.client
    before_audit = _counts(client)["audit_log"]
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "snapshot"
        r_on = client.post("/api/system/gemini-outage", json={"down": True})
        assert r_on.status_code == 200, r_on.text
        body = r_on.json()
        assert body["llm_force_down"] is True
        assert body["mode"]["degraded"] is True
        assert "DEGRADED MODE" in body["mode"]["banner"]
        assert body["mode"]["gemini"]["state"] == "unavailable"
        assert "demo_outage" in body["mode"]["gemini"]["last_error"]
        assert body["mode"]["gemini"]["failure_count"] >= 1
        evt = ws.receive_json()
        assert evt["type"] == "mode_changed" and evt["llm_force_down"] is True

        ri = client.post("/api/patients", json=MILD_INTAKE)
        assert ri.status_code == 201, ri.text
        item = ri.json()["item"]
        assert item["reason_source"] == "template_local"
        assert item["degraded"] is True and "gemini_unavailable" in item["degraded_reasons"]
        ev2 = ws.receive_json()
        assert ev2["type"] == "score_published" and ev2["cause"] == "intake"
        assert ev2["mode"]["llm_force_down"] is True
        # Even during a forced outage the ranking still comes from ML + deterministic rules.
        assert 1 <= item["machine_urgency"] <= 5 and item["reason"]

        r_off = client.post("/api/system/gemini-outage", json={"down": False})
        assert r_off.status_code == 200
        assert r_off.json()["llm_force_down"] is False
        assert r_off.json()["mode"]["llm_force_down"] is False
        ev3 = ws.receive_json()
        assert ev3["type"] == "mode_changed" and ev3["llm_force_down"] is False

    ch = client.get("/api/audit", params={"event_type": "system_mode_changed"}).json()
    assert ch["count"] == 2
    assert ch["entries"][0]["data"]["force_gemini_down"] is False
    assert ch["entries"][1]["data"]["force_gemini_down"] is True
    # two mode_changed audits + one intake (patient_arrived, reading_recorded, score_published)
    assert _counts(client)["audit_log"] == before_audit + 2 + 3
    assert client.get("/api/audit/verify").json()["ok"] is True


# ---------------------------------------------------------------------------
# 11. Surge simulator end-to-end (40 patients / 60 simulated min, zero LLM calls)
# ---------------------------------------------------------------------------
def test_surge_simulation_runs_same_pipeline_and_finishes_with_deterioration_alerts(api_app, monkeypatch):
    client = api_app.client
    svc = api_app.service
    q_before = client.get("/api/queue").json()
    c_before = _counts(client)
    n_before = q_before["counts"]["total"]
    alerts_before = len(q_before["alerts"])

    # If any Gemini call were attempted during a featured_gemini=0 surge, fail loudly.
    calls = {"n": 0}

    async def _no_llm_calls(**kwargs):
        calls["n"] += 1
        raise AssertionError("Gemini must not be called during a template-only surge")

    monkeypatch.setattr(svc.gemini, "generate_structured", _no_llm_calls)

    # Input validation on the simulator endpoint
    assert client.post("/api/simulate/surge", json={"real_seconds": 0.1}).status_code == 422
    assert client.post("/api/simulate/surge", json={"featured_gemini": 99}).status_code == 422

    r = client.post("/api/simulate/surge", json={"real_seconds": 1.0, "featured_gemini": 0})
    assert r.status_code == 200, r.text
    st = r.json()["surge"]
    assert st["status"] == "running" and st["total"] == 40 and st["featured_gemini"] == 0
    assert st["followups_total"] == 0  # computed as arrivals happen

    r2 = client.post("/api/simulate/surge", json={"real_seconds": 1.0, "featured_gemini": 0})
    assert r2.status_code == 409 and r2.json()["detail"]["code"] == "surge_running"

    def _done():
        s = client.get("/api/simulate/surge").json()["surge"]
        return s if s["status"] in ("completed", "failed", "cancelled") else None

    final = _wait_until(_done, timeout=40.0, interval=0.2, what="surge completion")
    assert final["status"] == "completed", final
    assert final["error"] is None
    assert final["total"] == 40 and final["arrived"] == 40 and final["scored"] == 40
    assert final["followups_total"] == 8 and final["followups_done"] == 8
    assert final["pending_arrivals"] == 0 and final["pending_followups"] == 0
    assert final["featured_gemini"] == 0 and final["featured_used_live"] == 0
    assert final["sim_minute"] == 60.0 and final["run_id"].startswith("surge-")
    assert calls["n"] == 0, "no Gemini method call may be attempted in template-only mode"

    q = client.get("/api/queue").json()
    assert q["counts"]["total"] == n_before + 40
    counts_now = _counts(client)
    assert counts_now["patients"] == c_before["patients"] + 40
    assert counts_now["readings"] == c_before["readings"] + 48  # 40 arrivals + 8 follow-ups
    assert counts_now["score_events"] == c_before["score_events"] + 48

    surge_items = [it for it in q["queue"] if it["source"] == "surge"]
    assert len(surge_items) == 40
    for it in surge_items:
        assert it["simulated"] is True
        assert it["reason_source"] == "template_only_simulated"
        assert it["llm_mode"] == "template_only"
        assert it["degraded"] is False and it["degraded_reasons"] == []
        assert it["reason"] and it["reason"] == it["reason_template"] and "\n" not in it["reason"]
        assert it["display_label"] and it["label"] == it["display_label"]
        assert 1 <= it["effective_urgency"] <= 5
    # Featured-arrival flag exists in the fixture but template-only mode must override it.
    assert any(it["display_label"] == "Surge-01" for it in surge_items)
    d_surge = client.get(f"/api/patients/{next(it['patient_id'] for it in surge_items if it['display_label'] == 'Surge-01')}").json()
    assert d_surge["latest_payload"]["extraction"]["llm"]["called"] is False
    assert d_surge["latest_payload"]["explanation"]["llm"]["called"] is False
    assert d_surge["latest_payload"]["llm_policy"]["mode"] == "template_only"
    assert d_surge["patient"]["source"] == "surge" and d_surge["patient"]["simulated"] is True

    # Follow-up readings produced real deterioration alerts through the pipeline.
    alerts = q["alerts"]
    assert len(alerts) >= alerts_before + 4
    by_label = {(a["label"], a["type"]): a for a in alerts}
    assert ("Surge-10", "deterioration") in by_label and by_label[("Surge-10", "deterioration")]["severity"] == "critical"
    assert ("Surge-26", "deterioration") in by_label
    assert ("Surge-05", "deterioration") in by_label
    assert ("Surge-18", "deterioration_observed") in by_label
    for a in alerts[:4]:
        assert a["alert_id"].startswith("AL-") and a["change_summary"] and "→" in a["change_summary"]
        assert a["source"] == "surge" or a["source"] == "intake"
    s10 = next(it for it in q["queue"] if it["display_label"] == "Surge-10")
    assert s10["deteriorating"] is True and s10["trend_summary"]
    assert "NEWS2" in s10["trend_summary"] and "SpO2" in s10["trend_summary"]
    assert s10["reading_seq"] == 2 and s10["score_seq"] == 2
    assert s10["alert"]["type"] == "deterioration" and s10["alert"]["severity"] == "critical"
    assert q["counts"]["deteriorating"] >= 5
    if q_before["alerts"]:
        assert q["alerts"][0]["alert_id"] != q_before["alerts"][0]["alert_id"]

    # Queue ordering contract: urgency ascending; pinned first inside a band; ranks 1..N.
    items = q["queue"]
    assert [it["rank"] for it in items] == list(range(1, len(items) + 1))
    effective = [it["effective_urgency"] for it in items]
    assert effective == sorted(effective)
    for band in set(effective):
        flags = [it["pinned"] for it in items if it["effective_urgency"] == band]
        assert flags == sorted(flags, reverse=True), "pinned patients come first within their priority band"

    # After batch 1, the simulator advertises the remaining batches without a reset.
    st_after = client.get("/api/simulate/surge").json()["surge"]
    assert st_after["status"] == "completed" and st_after["batch"] == 1
    assert st_after["batches_total"] == 4
    assert st_after["batches_remaining"] == 3 and st_after["next_batch"] == 2

    def _run_batch(expected_batch: int, expected_total: int):
        rr = client.post("/api/simulate/surge", json={"real_seconds": 0.5, "featured_gemini": 0})
        assert rr.status_code == 200, rr.text
        st_run = rr.json()["surge"]
        assert st_run["status"] == "running" and st_run["batch"] == expected_batch and st_run["total"] == 40

        def _done_batch():
            s = client.get("/api/simulate/surge").json()["surge"]
            return s if s["status"] in ("completed", "failed", "cancelled") else None

        fin_b = _wait_until(_done_batch, timeout=60.0, interval=0.2, what=f"surge batch {expected_batch} completion")
        assert fin_b["status"] == "completed", fin_b
        assert fin_b["error"] is None
        assert fin_b["batch"] == expected_batch and fin_b["arrived"] == 40 and fin_b["scored"] == 40
        assert fin_b["followups_total"] == 8 and fin_b["followups_done"] == 8
        qq = client.get("/api/queue").json()
        assert qq["counts"]["total"] == expected_total
        assert len([it for it in qq["queue"] if it["source"] == "surge"]) == expected_batch * 40
        return fin_b, qq

    # Batches 2-4 load fresh 40-patient cohorts on the same board (surge-41..surge-160).
    fin2, q2 = _run_batch(2, n_before + 80)
    assert fin2["batches_remaining"] == 2 and fin2["next_batch"] == 3
    labels2 = {it["display_label"] for it in q2["queue"] if it["source"] == "surge"}
    assert {"Surge-01", "Surge-41", "Surge-80"} <= labels2
    assert "Surge-50" in {a["label"] for a in q2["alerts"]}  # batch-2 deterioration follow-up

    fin3, _ = _run_batch(3, n_before + 120)
    assert fin3["batches_remaining"] == 1 and fin3["next_batch"] == 4

    fin4, q4 = _run_batch(4, n_before + 160)
    assert fin4["batches_remaining"] == 0 and fin4["next_batch"] is None
    labels4 = {it["display_label"] for it in q4["queue"] if it["source"] == "surge"}
    assert len(labels4) == 160 and "Surge-41" in labels4 and "Surge-160" in labels4
    assert calls["n"] == 0, "no Gemini method call may be attempted in template-only mode"

    # All 4 batches used: further runs are refused explicitly until demo reset.
    r_full = client.post("/api/simulate/surge", json={"real_seconds": 1.0, "featured_gemini": 0})
    assert r_full.status_code == 409
    assert r_full.json()["detail"]["code"] == "surge_batches_exhausted"
    assert client.get("/api/audit/verify").json()["ok"] is True


# ---------------------------------------------------------------------------
# 12. Operator deterioration injector
# ---------------------------------------------------------------------------
def test_operator_deterioration_injector_adds_strong_worsening_reading(api_app):
    client = api_app.client
    r = client.post("/api/patients", json=MILD_INTAKE)
    assert r.status_code == 201, r.text
    p = r.json()["item"]
    pid = p["patient_id"]
    assert p["machine_urgency"] >= 4, "mild synthetic patient starts at low acuity"

    bad = client.post("/api/simulate/deteriorate", json={"patient_id": "PT-999"})
    assert bad.status_code == 404 and bad.json()["detail"]["code"] == "patient_not_found"

    rd = client.post("/api/simulate/deteriorate", json={"patient_id": pid})
    assert rd.status_code == 200, rd.text
    body = rd.json()
    assert body["simulated_change"] == "deterioration_injected"
    item = body["item"]
    alert = body["alert"]
    assert item["patient_id"] == pid
    assert item["reading_seq"] == 2 and item["score_seq"] == 2
    assert item["deteriorating"] is True
    assert item["machine_urgency"] <= 2 and item["effective_urgency"] <= 2
    assert item["machine_urgency"] < p["machine_urgency"]
    assert alert is not None and alert["deteriorating"] is True
    assert alert["type"] in ("deterioration", "priority_escalated")
    assert alert["severity"] in ("warning", "critical")
    assert alert["from_urgency"] == p["machine_urgency"] and alert["to_urgency"] == item["machine_urgency"]
    assert "SpO2" in alert["change_summary"] and "NEWS2" in alert["change_summary"]
    d = client.get(f"/api/patients/{pid}").json()
    assert len(d["readings"]) == 2 and len(d["score_history"]) == 2
    # New reading shows measurable worsening vs the first reading (simulator guarantees strong changes)
    v1 = d["readings"][0]["vitals"]; v2 = d["readings"][1]["vitals"]
    assert v2["spo2"] <= v1["spo2"] - 3 and v2["rr"] >= v1["rr"] + 4
    assert v2["hr"] >= v1["hr"] + 14 and v2["sbp"] <= v1["sbp"] - 8
    assert d["latest_payload"]["reading"]["seq"] == 2
    assert d["latest_payload"]["trend"]["deteriorating"] is True
    # detail audit is chronological (oldest first): the newest entry is the second score_published
    assert d["audit"][-1]["event_type"] == "score_published"
    assert d["audit"][-2]["event_type"] == "reading_recorded"
    assert any("Operator injected a synthetic deterioration reading" in e["summary"] for e in d["audit"])
    assert client.get("/api/audit/verify").json()["ok"] is True

    # Automatic target selection works when no patient_id is supplied.
    ra = client.post("/api/simulate/deteriorate", json={})
    assert ra.status_code == 200 and ra.json()["simulated_change"] == "deterioration_injected"
    assert ra.json()["alert"] is not None


# ---------------------------------------------------------------------------
# 13. Demo reset wipes synthetic data, starts a fresh audit chain and reseeds
# ---------------------------------------------------------------------------
def test_reset_wipes_state_starts_new_chain_and_reseeds_eight_synthetic_patients(api_app):
    client = api_app.client
    r = client.post("/api/simulate/reset")
    assert r.status_code == 200, r.text
    snap = r.json()
    assert snap["type"] == "snapshot"
    assert snap["counts"]["total"] == 0 and snap["queue"] == [] and snap["alerts"] == []
    assert snap["seeding"] is True
    assert snap["surge"]["status"] == "idle" and snap["surge"]["run_id"] is None
    assert snap["queue_version"] >= 1

    # While/after seeding: the old chain is gone, a new one starts at the demo_reset entry.
    a0 = client.get("/api/audit").json()
    # (seeding may already have appended entries; the oldest entry must be demo_reset)
    oldest = a0["entries"][-1]
    assert oldest["event_type"] == "demo_reset" and oldest["prev_hash"] == "0" * 64
    assert oldest["actor"] == "desk"
    assert oldest["data"] == {"reason": "Operator reset via API (synthetic demo data only)"}

    def _seeded():
        q = client.get("/api/queue").json()
        return q if (not q["seeding"] and q["counts"]["total"] == 8) else None

    q = _wait_until(_seeded, timeout=30.0, interval=0.2, what="reseed of 8 initial synthetic patients")
    items = q["queue"]
    assert len(items) == 8
    for it in items:
        assert it["source"] == "seed_demo" and it["simulated"] is True
        assert it["reason_source"] == "template_local"
        assert it["degraded"] is True and "gemini_unavailable" in it["degraded_reasons"]
        assert it["reason"] and it["reason"] == it["reason_template"]
        assert it["label"] and it["reading_seq"] == 1
        assert it["effective_urgency"] == it["machine_urgency"]
    assert {it["effective_urgency"] for it in items} >= {1, 2} or q["counts"]["red_flag_patients"] >= 2

    v = client.get("/api/audit/verify").json()
    assert v["ok"] is True, v
    assert v["entries"] == v["checked"] == 1 + 8 * 3  # demo_reset + 3 events per seeded patient
    assert v.get("error") is None
    counts = _counts(client)
    assert counts["patients"] == 8 and counts["readings"] == 8 and counts["score_events"] == 8
    assert counts["audit_log"] == 25

    # Reset started a new hash chain: the oldest remaining entry links to genesis, not to the old chain.
    tail = client.get("/api/audit?limit=1000").json()["entries"]
    chain_in_order = list(reversed(tail))
    assert chain_in_order[0]["event_type"] == "demo_reset"
    assert chain_in_order[0]["prev_hash"] == "0" * 64
    for prev, cur in zip(chain_in_order, chain_in_order[1:]):
        assert cur["prev_hash"] == prev["entry_hash"]
    assert chain_in_order[-1]["entry_hash"] == v["head_hash"]

    # After reset, the surge fixture is runnable again (not started here to keep the test fast).
    assert client.get("/api/simulate/surge").json()["surge"]["status"] == "idle"
