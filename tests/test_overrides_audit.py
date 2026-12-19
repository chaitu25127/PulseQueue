"""Append-only storage, override history and the SHA-256 hash-chained audit log."""
from __future__ import annotations

import sqlite3

import pytest

from backend.app.db import Database, GENESIS_HASH, compute_entry_hash


def _seed_db(tmp_path, name="chain.db"):
    db = Database(tmp_path / name)
    ev1 = db.append_audit(event_type="service_started", summary="started", data={"version": "1.0.0"})
    ev2 = db.append_audit(event_type="patient_arrived", summary="PT-001 arrived", patient_id="PT-001", data={"age": 40})
    ev3 = db.append_audit(event_type="score_published", summary="scored", patient_id="PT-001", actor="system", data={"priority": 3})
    return db, ev1, ev2, ev3


def test_audit_entries_are_hash_chained_from_genesis(tmp_path):
    db, ev1, ev2, ev3 = _seed_db(tmp_path)
    assert ev1["event_id"] == "EV-000001"
    assert ev1["prev_hash"] == GENESIS_HASH == "0" * 64
    assert ev2["prev_hash"] == ev1["entry_hash"]
    assert ev3["prev_hash"] == ev2["entry_hash"]
    assert len({ev1["entry_hash"], ev2["entry_hash"], ev3["entry_hash"]}) == 3

    v = db.verify_audit_chain()
    assert v["ok"] is True
    assert v["entries"] == 3 and v["checked"] == 3
    assert v["head_hash"] == ev3["entry_hash"]
    assert v["algorithm"].startswith("sha256(")
    assert v["verified_at"]

    # recompute one hash independently to be sure the stored value is honest
    recomputed = compute_entry_hash(
        ev1["prev_hash"], event_id=ev1["event_id"], ts=ev1["ts"], event_type=ev1["event_type"],
        patient_id=ev1["patient_id"], actor=ev1["actor"], summary=ev1["summary"],
        data_canonical='{"version":"1.0.0"}',
    )
    assert recomputed == ev1["entry_hash"]


def test_any_field_change_changes_the_entry_hash():
    base = dict(event_id="EV-000001", ts="2026-12-19T10:00:00.000Z", event_type="staff_override",
                patient_id="PT-001", actor="Dr A", summary="override", data_canonical='{"a":1}')
    h0 = compute_entry_hash(GENESIS_HASH, **base)
    for key, value in [
        ("event_id", "EV-000002"), ("ts", "2026-12-19T10:00:01.000Z"), ("event_type", "override_cleared"),
        ("patient_id", "PT-002"), ("patient_id", None), ("actor", "Dr B"), ("summary", "override "),
        ("data_canonical", '{"a": 1}'),
    ]:
        changed = dict(base)
        changed[key] = value
        assert compute_entry_hash(GENESIS_HASH, **changed) != h0, key
    assert compute_entry_hash("f" * 64, **base) != h0


@pytest.mark.parametrize(
    "table, sql, params",
    [
        ("audit_log", "UPDATE audit_log SET summary='tampered' WHERE audit_id=1", ()),
        ("audit_log", "DELETE FROM audit_log WHERE audit_id=1", ()),
        ("audit_log", "DELETE FROM audit_log", ()),
        ("readings", "UPDATE readings SET vitals_json='{}' WHERE patient_id=?", ("PT-001",)),
        ("readings", "DELETE FROM readings WHERE patient_id=?", ("PT-001",)),
        ("score_events", "UPDATE score_events SET machine_urgency=5 WHERE patient_id=?", ("PT-001",)),
        ("score_events", "DELETE FROM score_events WHERE patient_id=?", ("PT-001",)),
        ("overrides", "UPDATE overrides SET reason='because' WHERE patient_id=?", ("PT-001",)),
        ("overrides", "DELETE FROM overrides WHERE patient_id=?", ("PT-001",)),
    ],
)
def test_append_only_triggers_block_update_and_delete(tmp_path, table, sql, params):
    path = tmp_path / "triggers.db"
    db = Database(path)
    patient = db.create_patient(age=50, sex="male", complaint_text="Chest pain since one hour")
    pid = patient["patient_id"]
    reading = db.add_reading(pid, {"hr": 96, "rr": 18, "spo2": 97})
    db.append_score_event(
        patient_id=pid, reading_id=reading["reading_id"], model_suggestion=3, machine_urgency=3,
        payload={"schema": "score-payload-1.0"}, created_at=None,
    )
    db.append_override(
        patient_id=pid, action="override", new_urgency=2, previous_urgency=3, model_suggestion=3,
        machine_urgency=3, reason="Clinician review", pin_to_top=False, actor="Dr A", score_seq=1,
    )
    db.append_audit(event_type="service_started", summary="started")
    assert table in ("audit_log", "readings", "score_events", "overrides")

    raw = sqlite3.connect(str(path))
    try:
        params = tuple(pid if p == "PT-001" else p for p in params)
        with pytest.raises(sqlite3.IntegrityError) as ei:
            raw.execute(sql, params)
        assert "append_only" in str(ei.value).lower()
    finally:
        raw.rollback()
        raw.close()
    # nothing was altered
    assert db.verify_audit_chain()["ok"] is True
    assert len(db.list_readings(pid)) == 1
    assert len(db.list_overrides(pid)) == 1


def test_tampered_audit_row_is_detected_by_chain_verification(tmp_path):
    path = tmp_path / "tamper.db"
    db, ev1, ev2, ev3 = _seed_db(tmp_path, "tamper.db")
    raw = sqlite3.connect(str(path))
    try:
        raw.execute("DROP TRIGGER audit_log_no_update")
        raw.execute("UPDATE audit_log SET summary='summary after tampering' WHERE audit_id=2")
        raw.commit()
    finally:
        raw.close()
    v = db.verify_audit_chain()
    assert v["ok"] is False
    assert v["entries"] == 3 and v["checked"] == 1
    assert v["error"]["audit_id"] == 2 and v["error"]["event_id"] == "EV-000002"
    assert v["error"]["reason"] == "entry_hash_mismatch"


def test_rehashed_row_breaks_the_next_link_in_the_chain(tmp_path):
    path = tmp_path / "tamper2.db"
    db, ev1, ev2, ev3 = _seed_db(tmp_path, "tamper2.db")
    forged_data = '{"version":"9.9.9"}'
    forged_hash = compute_entry_hash(
        ev1["prev_hash"], event_id=ev1["event_id"], ts=ev1["ts"], event_type=ev1["event_type"],
        patient_id=ev1["patient_id"], actor=ev1["actor"], summary=ev1["summary"],
        data_canonical=forged_data,
    )
    assert forged_hash != ev1["entry_hash"]
    raw = sqlite3.connect(str(path))
    try:
        raw.execute("DROP TRIGGER audit_log_no_update")
        raw.execute(
            "UPDATE audit_log SET data_json=?, entry_hash=? WHERE audit_id=1", (forged_data, forged_hash),
        )
        raw.commit()
    finally:
        raw.close()
    v = db.verify_audit_chain()
    assert v["ok"] is False
    assert v["checked"] == 1
    assert v["error"]["audit_id"] == 2, "row 1 now self-consistently rehashes, so the break surfaces at row 2"
    assert v["error"]["reason"] == "prev_hash_mismatch"


def test_deleting_an_audit_row_breaks_the_chain(tmp_path):
    path = tmp_path / "tamper3.db"
    db, ev1, ev2, ev3 = _seed_db(tmp_path, "tamper3.db")
    raw = sqlite3.connect(str(path))
    try:
        raw.execute("DROP TRIGGER audit_log_no_delete")
        raw.execute("DELETE FROM audit_log WHERE audit_id=2")
        raw.commit()
    finally:
        raw.close()
    v = db.verify_audit_chain()
    assert v["ok"] is False
    assert v["error"]["audit_id"] == 3
    assert v["error"]["reason"] == "prev_hash_mismatch"


def test_override_history_is_append_only_and_latest_entry_wins(tmp_path):
    db = Database(tmp_path / "ov.db")
    patient = db.create_patient(age=45, sex="male", complaint_text="Vomiting and loose motions")
    pid = patient["patient_id"]
    reading = db.add_reading(pid, {"hr": 104, "rr": 20, "spo2": 97})
    score = db.append_score_event(
        patient_id=pid, reading_id=reading["reading_id"], model_suggestion=3, machine_urgency=3,
        payload={"schema": "score-payload-1.0"},
    )
    assert db.get_active_override(pid) is None

    ov = db.append_override(
        patient_id=pid, action="override", new_urgency=4, previous_urgency=3, model_suggestion=3,
        machine_urgency=3, reason="Consultant reviewed at bedside; stable for routine stream",
        pin_to_top=True, actor="Dr Rao", score_seq=int(score["seq"]),
    )
    active = db.get_active_override(pid)
    assert active is not None and active["override_id"] == ov["override_id"]
    assert active["new_urgency"] == 4 and active["pin_to_top"] is True
    assert active["model_suggestion"] == 3 and active["machine_urgency"] == 3

    cleared = db.append_override(
        patient_id=pid, action="clear", new_urgency=None, previous_urgency=4, model_suggestion=3,
        machine_urgency=3, reason="Override cleared", pin_to_top=False, actor="Dr Rao", score_seq=int(score["seq"]),
    )
    assert db.get_active_override(pid) is None
    history = db.list_overrides(pid)
    assert [h["action"] for h in history] == ["override", "clear"]
    assert history[0]["override_id"] == ov["override_id"] and history[1]["override_id"] == cleared["override_id"]
    assert db.latest_overrides_for_all()[pid]["action"] == "clear"
    # clearing did not erase or rewrite the stored model suggestion / machine urgency
    assert history[0]["model_suggestion"] == 3 and history[0]["machine_urgency"] == 3

    audit_types = [e["event_type"] for e in reversed(db.list_audit())]
    assert "staff_override" in audit_types
    assert "override_cleared" in audit_types
    ov_entry = db.list_audit(event_type="staff_override")[0]
    assert ov_entry["patient_id"] == pid and ov_entry["actor"] == "Dr Rao"
    assert ov_entry["data"]["reason"].startswith("Consultant reviewed")
    assert ov_entry["data"]["new_urgency"] == 4 and ov_entry["data"]["model_suggestion"] == 3
    assert "overrode" in ov_entry["summary"]
    assert db.verify_audit_chain()["ok"] is True


def test_audit_listing_filters_and_pagination(tmp_path):
    db, ev1, ev2, ev3 = _seed_db(tmp_path)
    db.append_audit(event_type="patient_arrived", summary="PT-002 arrived", patient_id="PT-002")
    newest = db.list_audit(limit=2)
    assert len(newest) == 2 and newest[0]["event_id"] == "EV-000004" and newest[1]["event_id"] == "EV-000003"
    only_p1 = db.list_audit(patient_id="PT-001")
    assert [e["event_id"] for e in only_p1] == ["EV-000003", "EV-000002"]
    only_type = db.list_audit(event_type="patient_arrived")
    assert [e["patient_id"] for e in only_type] == ["PT-002", "PT-001"]
    after = db.list_audit(after_id=2)
    assert [e["event_id"] for e in after] == ["EV-000004", "EV-000003"]


def test_reset_demo_starts_a_new_chain_and_rearms_triggers(tmp_path):
    path = tmp_path / "reset.db"
    db = Database(path)
    pid = db.create_patient(age=50, sex="male", complaint_text="Synthetic seed")["patient_id"]
    db.add_reading(pid, {"hr": 80})
    db.reset_demo_data(actor="tester", reason="unit test")

    counts = db.counts()
    assert counts["patients"] == 0 and counts["readings"] == 0 and counts["score_events"] == 0
    entries = db.list_audit()
    assert len(entries) == 1 and entries[0]["event_type"] == "demo_reset"
    assert entries[0]["prev_hash"] == GENESIS_HASH and entries[0]["actor"] == "tester"
    v = db.verify_audit_chain()
    assert v["ok"] is True and v["entries"] == 1
    # a new entry links onto the reset genesis
    new = db.append_audit(event_type="service_started", summary="after reset")
    assert new["prev_hash"] == entries[0]["entry_hash"]
    assert db.verify_audit_chain()["ok"] is True
    # append-only triggers must be active again after the reset
    raw = sqlite3.connect(str(path))
    try:
        with pytest.raises(sqlite3.IntegrityError) as ei:
            raw.execute("UPDATE audit_log SET summary='x' WHERE audit_id=1")
        assert "append_only" in str(ei.value).lower()
    finally:
        raw.close()
