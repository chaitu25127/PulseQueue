"""SQLite storage: append-only clinical event log with a SHA-256 hash-chained audit trail.

Design rules:
- patients, readings, score_events, overrides and audit_log are append-only.
  SQLite triggers abort any UPDATE/DELETE on the event tables.
- audit_log entries are hash-chained (prev_hash -> entry_hash). `verify_audit_chain`
  recomputes the whole chain and reports the first broken entry.
- The only deletion path is `reset_demo_data`, which is reachable only in DEMO_MODE
  and explicitly drops the append-only triggers, clears synthetic rows, recreates
  the triggers and starts a new chain with a `demo_reset` genesis entry.
- One connection guarded by a re-entrant lock; WAL journal; FK enforcement on.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from .clinical import thresholds as T

GENESIS_HASH = "0" * 64
EVENT_TABLES = ("readings", "score_events", "overrides", "audit_log")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY,
    seq INTEGER UNIQUE NOT NULL,
    created_at TEXT NOT NULL,
    arrival_at TEXT NOT NULL,
    age INTEGER NOT NULL,
    sex TEXT NOT NULL,
    complaint_text TEXT NOT NULL,
    complaint_lang TEXT NOT NULL DEFAULT 'auto',
    history_json TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT 'intake',
    simulated INTEGER NOT NULL DEFAULT 0,
    external_key TEXT UNIQUE,
    display_label TEXT
);

CREATE TABLE IF NOT EXISTS readings (
    reading_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
    seq INTEGER NOT NULL,
    received_at TEXT NOT NULL,
    vitals_json TEXT NOT NULL,
    core_complete INTEGER NOT NULL DEFAULT 0,
    UNIQUE (patient_id, seq)
);

CREATE TABLE IF NOT EXISTS score_events (
    event_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    reading_id INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    model_suggestion INTEGER NOT NULL,
    machine_urgency INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    UNIQUE (patient_id, seq)
);

CREATE TABLE IF NOT EXISTS overrides (
    override_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('override', 'clear')),
    new_urgency INTEGER,
    previous_urgency INTEGER NOT NULL,
    model_suggestion INTEGER NOT NULL,
    machine_urgency INTEGER NOT NULL,
    reason TEXT NOT NULL,
    pin_to_top INTEGER NOT NULL DEFAULT 0,
    actor TEXT NOT NULL,
    score_seq INTEGER NOT NULL,
    UNIQUE (patient_id, seq)
);

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT UNIQUE NOT NULL,
    ts TEXT NOT NULL,
    event_type TEXT NOT NULL,
    patient_id TEXT,
    actor TEXT NOT NULL,
    summary TEXT NOT NULL,
    data_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_readings_patient ON readings(patient_id, seq);
CREATE INDEX IF NOT EXISTS idx_scores_patient ON score_events(patient_id, seq);
CREATE INDEX IF NOT EXISTS idx_overrides_patient ON overrides(patient_id, seq);
CREATE INDEX IF NOT EXISTS idx_audit_patient ON audit_log(patient_id);
"""

_TRIGGERS = {
    t: (
        f"CREATE TRIGGER IF NOT EXISTS {t}_no_update BEFORE UPDATE ON {t} "
        f"BEGIN SELECT RAISE(ABORT, 'append_only: {t} rows cannot be updated'); END;",
        f"CREATE TRIGGER IF NOT EXISTS {t}_no_delete BEFORE DELETE ON {t} "
        f"BEGIN SELECT RAISE(ABORT, 'append_only: {t} rows cannot be deleted'); END;",
    )
    for t in EVENT_TABLES
}


def compute_entry_hash(prev_hash: str, *, event_id: str, ts: str, event_type: str,
                       patient_id: str | None, actor: str, summary: str, data_canonical: str) -> str:
    blob = "|".join([
        prev_hash, event_id, ts, event_type, patient_id or "", actor, summary, data_canonical,
    ])
    return _sha256(blob)


class Database:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ schema
    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA)
            for pair in _TRIGGERS.values():
                for stmt in pair:
                    self._conn.execute(stmt)
            self._conn.commit()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.commit()

    # ------------------------------------------------------------------ meta / counters
    def _meta_get(self, conn: sqlite3.Connection, key: str, default: str = "0") -> str:
        row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return str(row["value"]) if row else default

    def _meta_set(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def _next_int(self, conn: sqlite3.Connection, key: str) -> int:
        n = int(self._meta_get(conn, key, "0")) + 1
        self._meta_set(conn, key, str(n))
        return n

    def queue_version(self) -> int:
        with self._lock:
            return int(self._meta_get(self._conn, "queue_version", "0"))

    def bump_queue_version(self, conn: sqlite3.Connection | None = None) -> int:
        if conn is None:
            with self._tx() as c:
                return self._next_int(c, "queue_version")
        return self._next_int(conn, "queue_version")

    def is_empty(self) -> bool:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) AS n FROM patients").fetchone()["n"] == 0

    def counts(self) -> dict[str, int]:
        with self._lock:
            out = {}
            for t in ("patients", "readings", "score_events", "overrides", "audit_log"):
                out[t] = int(self._conn.execute(f"SELECT COUNT(*) AS n FROM {t}").fetchone()["n"])
            return out

    # ------------------------------------------------------------------ audit chain
    def _append_audit(
        self,
        conn: sqlite3.Connection,
        *,
        event_type: str,
        summary: str,
        data: dict[str, Any] | None = None,
        patient_id: str | None = None,
        actor: str = "system",
        ts: str | None = None,
    ) -> dict[str, Any]:
        last = conn.execute("SELECT entry_hash FROM audit_log ORDER BY audit_id DESC LIMIT 1").fetchone()
        prev_hash = str(last["entry_hash"]) if last else GENESIS_HASH
        n = self._next_int(conn, "audit_seq")
        ts = ts or now_iso()
        event_id = f"EV-{n:06d}"
        data = data if data is not None else {}
        data_canonical = canonical_json(data)
        entry_hash = compute_entry_hash(
            prev_hash, event_id=event_id, ts=ts, event_type=event_type,
            patient_id=patient_id, actor=actor, summary=summary, data_canonical=data_canonical,
        )
        conn.execute(
            "INSERT INTO audit_log(event_id, ts, event_type, patient_id, actor, summary, data_json, prev_hash, entry_hash) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (event_id, ts, event_type, patient_id, actor, summary, data_canonical, prev_hash, entry_hash),
        )
        return {
            "event_id": event_id, "ts": ts, "event_type": event_type, "patient_id": patient_id,
            "actor": actor, "summary": summary, "prev_hash": prev_hash, "entry_hash": entry_hash,
        }

    def append_audit(self, **kwargs: Any) -> dict[str, Any]:
        with self._tx() as conn:
            return self._append_audit(conn, **kwargs)

    def list_audit(self, *, limit: int = 200, patient_id: str | None = None, event_type: str | None = None,
                   after_id: int | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM audit_log WHERE 1=1"
        args: list[Any] = []
        if patient_id:
            q += " AND patient_id=?"
            args.append(patient_id)
        if event_type:
            q += " AND event_type=?"
            args.append(event_type)
        if after_id is not None:
            q += " AND audit_id>?"
            args.append(int(after_id))
        q += " ORDER BY audit_id DESC LIMIT ?"
        args.append(max(1, min(int(limit), 1000)))
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        return [self._audit_row(r) for r in rows]

    @staticmethod
    def _audit_row(r: sqlite3.Row) -> dict[str, Any]:
        try:
            data = json.loads(r["data_json"])
        except Exception:
            data = {}
        return {
            "audit_id": int(r["audit_id"]), "event_id": r["event_id"], "ts": r["ts"],
            "event_type": r["event_type"], "patient_id": r["patient_id"], "actor": r["actor"],
            "summary": r["summary"], "data": data, "prev_hash": r["prev_hash"], "entry_hash": r["entry_hash"],
        }

    def verify_audit_chain(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM audit_log ORDER BY audit_id ASC").fetchall()
        prev = GENESIS_HASH
        for i, r in enumerate(rows):
            if r["prev_hash"] != prev:
                return {
                    "ok": False, "entries": len(rows), "checked": i,
                    "error": {"audit_id": int(r["audit_id"]), "event_id": r["event_id"],
                              "reason": "prev_hash_mismatch", "detail": "entry does not link to previous entry_hash"},
                }
            expect = compute_entry_hash(
                r["prev_hash"], event_id=r["event_id"], ts=r["ts"], event_type=r["event_type"],
                patient_id=r["patient_id"], actor=r["actor"], summary=r["summary"], data_canonical=r["data_json"],
            )
            if expect != r["entry_hash"]:
                return {
                    "ok": False, "entries": len(rows), "checked": i,
                    "error": {"audit_id": int(r["audit_id"]), "event_id": r["event_id"],
                              "reason": "entry_hash_mismatch", "detail": "stored content no longer matches entry_hash"},
                }
            prev = r["entry_hash"]
        return {
            "ok": True, "entries": len(rows), "checked": len(rows), "head_hash": prev,
            "algorithm": "sha256(prev_hash|event_id|ts|event_type|patient_id|actor|summary|canonical_json(data))",
            "verified_at": now_iso(),
        }

    # ------------------------------------------------------------------ patients
    def create_patient(
        self,
        *,
        age: int,
        sex: str,
        complaint_text: str,
        complaint_lang: str = "auto",
        history: list[str] | None = None,
        source: str = "intake",
        simulated: bool = False,
        external_key: str | None = None,
        display_label: str | None = None,
        arrival_at: str | None = None,
        created_at: str | None = None,
        actor: str = "desk",
        audit_summary: str | None = None,
        audit_data: dict[str, Any] | None = None,
        commit_patient: bool = True,
    ) -> dict[str, Any]:
        """Insert a patient row (+ audit entry). Returns patient dict.
        If commit_patient=False the caller must be inside its own transaction? (kept simple: always own tx)."""
        ts = created_at or now_iso()
        with self._tx() as conn:
            seq = self._next_int(conn, "patient_seq")
            pid = f"PT-{seq:03d}"
            conn.execute(
                "INSERT INTO patients(patient_id, seq, created_at, arrival_at, age, sex, complaint_text, complaint_lang, "
                "history_json, source, simulated, external_key, display_label) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (pid, seq, ts, arrival_at or ts, int(age), sex, complaint_text, complaint_lang,
                 canonical_json(list(history or [])), source, 1 if simulated else 0, external_key, display_label),
            )
            data = {"arrival_at": arrival_at or ts, "source": source, "simulated": bool(simulated), "completeness": None}
            if audit_data:
                data.update(audit_data)
            self._append_audit(
                conn, event_type="patient_arrived", ts=ts, patient_id=pid, actor=actor,
                summary=audit_summary or f"{pid} arrived ({source}); age {age}, complaint recorded",
                data=data,
            )
            self.bump_queue_version(conn)
            row = conn.execute("SELECT * FROM patients WHERE patient_id=?", (pid,)).fetchone()
        return self._patient_row(row)

    @staticmethod
    def _patient_row(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["history"] = json.loads(d.pop("history_json") or "[]")
        d["simulated"] = bool(d["simulated"])
        d["label"] = d.get("display_label") or d["patient_id"]
        return d

    def get_patient(self, patient_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM patients WHERE patient_id=?", (patient_id,)).fetchone()
        return self._patient_row(row) if row else None

    def get_patient_by_external_key(self, external_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM patients WHERE external_key=?", (external_key,)).fetchone()
        return self._patient_row(row) if row else None

    def list_patients(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM patients ORDER BY seq ASC").fetchall()
        return [self._patient_row(r) for r in rows]

    # ------------------------------------------------------------------ readings
    def add_reading(self, patient_id: str, vitals: dict[str, Any], *, received_at: str | None = None,
                    audit_summary: str | None = None, audit_data: dict[str, Any] | None = None,
                    actor: str = "desk") -> dict[str, Any]:
        ts = received_at or now_iso()
        with self._tx() as conn:
            if not conn.execute("SELECT 1 FROM patients WHERE patient_id=?", (patient_id,)).fetchone():
                raise KeyError(f"Unknown patient {patient_id}")
            seq = self._next_int(conn, f"reading_seq:{patient_id}")
            cur = conn.execute(
                "INSERT INTO readings(patient_id, seq, received_at, vitals_json, core_complete) VALUES(?,?,?,?,?)",
                (patient_id, seq, ts, canonical_json(vitals), 1 if all(vitals.get(k) is not None for k in T.CORE_VITALS) else 0),
            )
            rid = int(cur.lastrowid)
            self._append_audit(
                conn, event_type="reading_recorded", ts=ts, patient_id=patient_id, actor=actor,
                summary=audit_summary or f"Reading #{seq} recorded for {patient_id}",
                data={"reading_id": rid, "reading_seq": seq, "vitals": vitals, **(audit_data or {})},
            )
        return {"reading_id": rid, "patient_id": patient_id, "seq": seq, "received_at": ts, "vitals": vitals}

    @staticmethod
    def _reading_row(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["vitals"] = json.loads(d.pop("vitals_json") or "{}")
        d["core_complete"] = bool(d["core_complete"])
        return d

    def get_reading(self, reading_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM readings WHERE reading_id=?", (reading_id,)).fetchone()
        return self._reading_row(row) if row else None

    def get_previous_reading(self, patient_id: str, before_seq: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM readings WHERE patient_id=? AND seq<? ORDER BY seq DESC LIMIT 1", (patient_id, before_seq)
            ).fetchone()
        return self._reading_row(row) if row else None

    def list_readings(self, patient_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM readings WHERE patient_id=? ORDER BY seq ASC", (patient_id,)).fetchall()
        return [self._reading_row(r) for r in rows]

    # ------------------------------------------------------------------ score events
    def append_score_event(
        self,
        *,
        patient_id: str,
        reading_id: int,
        model_suggestion: int,
        machine_urgency: int,
        payload: dict[str, Any],
        created_at: str | None = None,
        audit_summary: str | None = None,
        audit_data: dict[str, Any] | None = None,
        actor: str = "system",
    ) -> dict[str, Any]:
        ts = created_at or now_iso()
        with self._tx() as conn:
            seq = self._next_int(conn, f"score_seq:{patient_id}")
            ev = self._next_int(conn, "score_event_seq")
            event_id = f"SC-{ev:06d}"
            conn.execute(
                "INSERT INTO score_events(event_id, patient_id, reading_id, seq, created_at, model_suggestion, machine_urgency, payload_json) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (event_id, patient_id, int(reading_id), seq, ts, int(model_suggestion), int(machine_urgency), canonical_json(payload)),
            )
            self._append_audit(
                conn, event_type="score_published", ts=ts, patient_id=patient_id, actor=actor,
                summary=audit_summary or f"Score {event_id}: priority {int(machine_urgency)} (model suggested {int(model_suggestion)}) for {patient_id}",
                data={"event_id": event_id, "reading_id": int(reading_id), "score_seq": seq,
                      "model_suggestion": int(model_suggestion), "machine_urgency": int(machine_urgency),
                      **(audit_data or {})},
            )
            self.bump_queue_version(conn)
            row = conn.execute("SELECT * FROM score_events WHERE event_id=?", (event_id,)).fetchone()
        return self._score_row(row)

    @staticmethod
    def _score_row(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["payload"] = json.loads(d.pop("payload_json") or "{}")
        return d

    def get_latest_score_event(self, patient_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM score_events WHERE patient_id=? ORDER BY seq DESC LIMIT 1", (patient_id,)
            ).fetchone()
        return self._score_row(row) if row else None

    def list_score_events(self, patient_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM score_events WHERE patient_id=? ORDER BY seq ASC", (patient_id,)).fetchall()
        return [self._score_row(r) for r in rows]

    def latest_score_events_for_all(self) -> dict[str, dict[str, Any]]:
        """Latest score event per patient (single query, window-free for compatibility)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT s.* FROM score_events s JOIN ("
                "  SELECT patient_id, MAX(seq) AS mseq FROM score_events GROUP BY patient_id"
                ") m ON s.patient_id=m.patient_id AND s.seq=m.mseq"
            ).fetchall()
        return {r["patient_id"]: self._score_row(r) for r in rows}

    # ------------------------------------------------------------------ overrides
    def append_override(
        self,
        *,
        patient_id: str,
        action: str,
        new_urgency: int | None,
        previous_urgency: int,
        model_suggestion: int,
        machine_urgency: int,
        reason: str,
        pin_to_top: bool,
        actor: str,
        score_seq: int,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        ts = created_at or now_iso()
        with self._tx() as conn:
            seq = self._next_int(conn, f"override_seq:{patient_id}")
            ov = self._next_int(conn, "override_event_seq")
            override_id = f"OV-{ov:06d}"
            conn.execute(
                "INSERT INTO overrides(override_id, patient_id, seq, created_at, action, new_urgency, previous_urgency, "
                "model_suggestion, machine_urgency, reason, pin_to_top, actor, score_seq) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (override_id, patient_id, seq, ts, action, new_urgency, int(previous_urgency), int(model_suggestion),
                 int(machine_urgency), reason, 1 if pin_to_top else 0, actor, int(score_seq)),
            )
            if action == "override":
                summary = f"{actor} overrode {patient_id} to priority {new_urgency} (was {previous_urgency}): {reason}"
            else:
                summary = f"{actor} cleared override for {patient_id} (effective priority back to {machine_urgency}): {reason}"
            self._append_audit(
                conn, event_type="staff_override" if action == "override" else "override_cleared",
                ts=ts, patient_id=patient_id, actor=actor, summary=summary,
                data={"override_id": override_id, "action": action, "new_urgency": new_urgency,
                      "previous_urgency": int(previous_urgency), "model_suggestion": int(model_suggestion),
                      "machine_urgency": int(machine_urgency), "reason": reason,
                      "pin_to_top": bool(pin_to_top), "score_seq": int(score_seq)},
            )
            self.bump_queue_version(conn)
            row = conn.execute("SELECT * FROM overrides WHERE override_id=?", (override_id,)).fetchone()
        return self._override_row(row)

    @staticmethod
    def _override_row(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["pin_to_top"] = bool(d["pin_to_top"])
        return d

    def list_overrides(self, patient_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM overrides WHERE patient_id=? ORDER BY seq ASC", (patient_id,)).fetchall()
        return [self._override_row(r) for r in rows]

    def get_active_override(self, patient_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM overrides WHERE patient_id=? ORDER BY seq DESC LIMIT 1", (patient_id,)
            ).fetchone()
        if row is None:
            return None
        d = self._override_row(row)
        return d if d["action"] == "override" else None

    def latest_overrides_for_all(self) -> dict[str, dict[str, Any]]:
        """Latest override row per patient (may be action='clear')."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT o.* FROM overrides o JOIN ("
                "  SELECT patient_id, MAX(seq) AS mseq FROM overrides GROUP BY patient_id"
                ") m ON o.patient_id=m.patient_id AND o.seq=m.mseq"
            ).fetchall()
        return {r["patient_id"]: self._override_row(r) for r in rows}

    # ------------------------------------------------------------------ demo reset
    def reset_demo_data(self, *, actor: str = "demo_reset", reason: str = "Synthetic demo data reset") -> None:
        """Drop append-only triggers, clear ALL synthetic tables, recreate triggers,
        start a fresh audit chain with a demo_reset genesis entry. Local prototype DB only."""
        with self._lock:
            conn = self._conn
            for t in EVENT_TABLES:
                conn.execute(f"DROP TRIGGER IF EXISTS {t}_no_update")
                conn.execute(f"DROP TRIGGER IF EXISTS {t}_no_delete")
            conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            try:
                for t in ("audit_log", "overrides", "score_events", "readings", "patients", "meta"):
                    conn.execute(f"DELETE FROM {t}")
                try:
                    conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('audit_log','readings')")
                except sqlite3.OperationalError:
                    pass
                conn.commit()
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            for pair in _TRIGGERS.values():
                for stmt in pair:
                    conn.execute(stmt)
            conn.commit()
            with self._tx() as c:
                self._append_audit(
                    c, event_type="demo_reset", patient_id=None, actor=actor,
                    summary=f"Demo reset: all synthetic records cleared; new audit chain started ({reason})",
                    data={"reason": reason},
                )
                self.bump_queue_version(c)


def new_uuid() -> str:
    return uuid.uuid4().hex
