"""Surge simulator & deterioration injector for PulseQueue.

Drives the SAME triage pipeline as real intakes on a compressed clock:
  - each surge run adds one fresh batch of 40 synthetic arrivals over 60 simulated minutes
  - up to `surge_batches` batches (default 4 = 160 patients) can be run without a reset
  - each arrival is a real patient + reading + LangGraph score + audit entry
  - the first `featured_gemini` featured arrivals call live Gemini; the bulk use
    the local NLP + deterministic templates and are tagged `template_only_simulated`
  - scheduled follow-up readings simulate deterioration / recovery while waiting
  - ALL patients and events are clearly labelled synthetic (`simulated=true`)

The fixture `data/seed/demo_cohort.json` is deterministic. This module never
invents outcomes: intended labels in the fixture are used only to generate
realistic vitals and are never read by the scoring pipeline.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .clinical import thresholds as T
from .db import new_uuid, now_iso
from .errors import ServiceError

if TYPE_CHECKING:  # pragma: no cover
    from .service import PulseQueueService

log = logging.getLogger("pulsequeue.simulator")


def _deteriorate_vitals(vitals: dict[str, Any], *, seed: int, strong: bool = True) -> dict[str, Any]:
    """Return a clinically plausible worsening set of vitals relative to `vitals`
    (guaranteed to cross several deterministic TREND thresholds)."""
    rng = random.Random(seed)
    v = dict(vitals or {})
    hr = v.get("hr") if v.get("hr") is not None else 92
    rr = v.get("rr") if v.get("rr") is not None else 18
    spo2 = v.get("spo2") if v.get("spo2") is not None else 96
    sbp = v.get("sbp") if v.get("sbp") is not None else 116
    dbp = v.get("dbp") if v.get("dbp") is not None else None
    temp = v.get("temp_c") if v.get("temp_c") is not None else 37.2
    cons = v.get("consciousness") or "alert"
    order = ["alert", "voice", "pain", "unresponsive"]
    if strong:
        spo2_drop = rng.randint(7, 10)
        rr_rise = rng.randint(6, 9)
        hr_rise = rng.randint(20, 28)
        sbp_drop = rng.randint(20, 28)
        temp_rise = rng.uniform(0.2, 0.9)
        cons_steps = 1
    else:
        spo2_drop = rng.randint(3, 5)
        rr_rise = rng.randint(4, 5)
        hr_rise = rng.randint(14, 22)
        sbp_drop = rng.randint(8, 16)
        temp_rise = rng.uniform(0.0, 0.6)
        cons_steps = 0
    out = dict(v)
    out["spo2"] = int(max(62, min(100, int(round(spo2)) - spo2_drop)))
    out["rr"] = int(max(4, min(60, int(round(rr)) + rr_rise)))
    out["hr"] = int(max(30, min(190, int(round(hr)) + hr_rise)))
    new_sbp = int(max(64, min(230, int(round(sbp)) - sbp_drop)))
    out["sbp"] = new_sbp
    if dbp is not None:
        new_dbp = int(round(dbp)) - (sbp_drop // 3 + rng.randint(2, 6))
        out["dbp"] = int(max(30, min(new_sbp - 18, new_dbp)))
    out["temp_c"] = round(min(41.4, float(temp) + temp_rise), 1)
    if cons_steps:
        idx = order.index(cons) if cons in order else 0
        out["consciousness"] = order[min(3, idx + cons_steps)]
    out["on_oxygen"] = True
    return out


class Simulator:
    def __init__(self, service: "PulseQueueService"):
        self.service = service
        self._cohort_path: Path = service.settings.data_file("seed", "demo_cohort.json")
        self._cohort: dict[str, Any] | None = None
        self._cohort_mtime: float | None = None
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self._reset_state()

    # ------------------------------------------------------------------ fixture
    def _reset_state(self) -> None:
        self.run_id: str | None = None
        self.status: str = "idle"
        self.real_seconds: float = 0.0
        self.sim_duration_min: float = 60.0
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.started_mono: float | None = None
        self.elapsed_sim_min: float = 0.0
        self.total: int = 0
        self.arrived: int = 0
        self.scored: int = 0
        self.featured_total: int = 0
        self.featured_gemini: int = 0
        self.featured_used_live: int = 0
        self.followups_total: int = 0
        self.followups_done: int = 0
        self.pending_arrivals: list[dict[str, Any]] = []
        self.pending_followups: list[dict[str, Any]] = []
        self.error: str | None = None
        self._last_progress_sim_min: float = 0.0
        self.batch: int = 0

    def load_cohort(self) -> dict[str, Any]:
        if not self._cohort_path.exists():
            raise ServiceError(500, "cohort_missing", f"Demo cohort fixture not found: {self._cohort_path.name}")
        mtime = self._cohort_path.stat().st_mtime
        if self._cohort is None or self._cohort_mtime != mtime:
            self._cohort = json.loads(self._cohort_path.read_text(encoding="utf-8"))
            self._cohort_mtime = mtime
        return self._cohort

    # ------------------------------------------------------------------ batches
    @staticmethod
    def _batch_records(cohort: dict[str, Any]) -> list[list[dict[str, Any]]]:
        """Group surge fixture records into ordered batches (legacy single-batch fixture = 1 batch)."""
        grouped: dict[int, list[dict[str, Any]]] = {}
        for rec in cohort.get("surge", []):
            grouped.setdefault(int(rec.get("batch") or 1), []).append(rec)
        return [grouped[k] for k in sorted(grouped)]

    @staticmethod
    def _batch_number(batch: list[dict[str, Any]], idx: int) -> int:
        return int(batch[0].get("batch") or idx + 1) if batch else idx + 1

    def _unused_batches(self, cohort: dict[str, Any]) -> list[int]:
        """Batch numbers with no patient on the board yet (in ascending order)."""
        unused: list[int] = []
        for idx, batch in enumerate(self._batch_records(cohort)):
            if not any(self.service.db.get_patient_by_external_key(rec["external_key"]) for rec in batch):
                unused.append(self._batch_number(batch, idx))
        return unused

    # ------------------------------------------------------------------ state
    def _current_sim_min(self) -> float:
        if self.status == "running" and self.started_mono is not None and self.real_seconds > 0:
            elapsed = (time.monotonic() - self.started_mono) / self.real_seconds * self.sim_duration_min
            return max(0.0, min(self.sim_duration_min, elapsed))
        if self.status == "completed":
            return self.sim_duration_min
        return self.elapsed_sim_min

    def state(self) -> dict[str, Any]:
        sim_min = self._current_sim_min()
        batches_total = 0
        unused: list[int] = []
        try:
            cohort = self.load_cohort()
            batches_total = len(self._batch_records(cohort))
            unused = self._unused_batches(cohort)
        except Exception:  # state must stay readable even if the fixture is missing
            log.exception("surge state could not inspect cohort batches")
        return {
            "status": self.status,
            "run_id": self.run_id,
            "batch": self.batch,
            "batches_total": batches_total,
            "batches_remaining": len(unused),
            "next_batch": unused[0] if unused else None,
            "sim_duration_min": self.sim_duration_min,
            "sim_minute": round(sim_min, 1),
            "real_seconds": self.real_seconds,
            "total": self.total,
            "arrived": self.arrived,
            "scored": self.scored,
            "featured_total": self.featured_total,
            "featured_gemini": self.featured_gemini,
            "featured_used_live": self.featured_used_live,
            "followups_total": self.followups_total,
            "followups_done": self.followups_done,
            "pending_followups": len(self.pending_followups),
            "pending_arrivals": len(self.pending_arrivals),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }

    # ------------------------------------------------------------------ seeding
    async def seed_initial_async(self) -> dict[str, int]:
        """Create + score any missing seed patients (idempotent via external_key)."""
        svc = self.service
        cohort = self.load_cohort()
        sem = asyncio.Semaphore(4)
        created = 0
        skipped = 0

        async def _one(rec: dict[str, Any]) -> None:
            nonlocal created, skipped
            async with sem:
                if svc.db.get_patient_by_external_key(rec["external_key"]):
                    skipped += 1
                    return
                try:
                    vitals = svc.validate_vitals(rec.get("vitals") or {}, require_any=False)
                    patient = svc.db.create_patient(
                        age=int(rec["age"]), sex=str(rec["sex"]), complaint_text=str(rec["complaint_text"]),
                        complaint_lang=str(rec.get("complaint_lang") or "auto"),
                        history=list(rec.get("history") or []), source="seed_demo", simulated=True,
                        external_key=str(rec["external_key"]), display_label=rec.get("display_label"),
                        actor="demo_seed",
                        audit_summary=f"Demo seed patient {rec['external_key']} arrived (synthetic fixture)",
                        audit_data={"fixture": cohort.get("version"), "origin": "demo_cohort"},
                    )
                    await svc.score_first_reading(
                        patient, vitals, llm_mode="live", cause="seed", actor="demo_seed",
                    )
                    created += 1
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # keep seeding the rest; surface in logs
                    log.exception("seed patient %s failed: %s", rec.get("external_key"), exc)

        try:
            await asyncio.gather(*(_one(rec) for rec in cohort.get("initial", [])))
        except asyncio.CancelledError:
            raise
        return {"created": created, "skipped": skipped}

    # ------------------------------------------------------------------ surge
    async def start_surge(self, *, real_seconds: float | None = None, featured_gemini: int | None = None) -> dict[str, Any]:
        settings = self.service.settings
        async with self._lock:
            if self.status == "running" and self._task is not None and not self._task.done():
                raise ServiceError(409, "surge_running", "A surge simulation is already running.")
            cohort = self.load_cohort()
            batches = self._batch_records(cohort)
            total_batches = len(batches)
            if not batches:
                raise ServiceError(500, "cohort_empty", "Surge cohort fixture has no arrivals.")
            chosen: tuple[int, list[dict[str, Any]]] | None = None
            for idx, batch in enumerate(batches):
                if any(self.service.db.get_patient_by_external_key(s["external_key"]) for s in batch):
                    continue
                chosen = (idx, batch)
                break
            if chosen is None:
                surge_total = sum(len(b) for b in batches)
                raise ServiceError(
                    409, "surge_batches_exhausted",
                    f"All {total_batches} surge batches have already been run ({surge_total} surge patients on the board). Reset demo data to run them again.",
                    {"batches_total": total_batches, "batches_remaining": 0},
                )
            batch_idx, records = chosen
            batch_no = self._batch_number(records, batch_idx)
            dflt_real = float(settings.simulator_default_real_seconds)
            if real_seconds is None:
                real_s = dflt_real
            else:
                real_s = float(real_seconds)
            real_s = max(0.5, min(real_s, float(settings.simulator_max_real_seconds)))
            dflt_feat = int(settings.simulator_default_featured_gemini)
            feat = int(featured_gemini) if featured_gemini is not None else dflt_feat
            feat = max(0, min(feat, len(records)))

            self._reset_state()
            self.run_id = f"surge-{new_uuid()[:8]}"
            self.batch = batch_no
            self.status = "running"
            self.real_seconds = real_s
            self.sim_duration_min = float(cohort.get("sim_minutes") or 60.0)
            self.started_at = now_iso()
            self.started_mono = time.monotonic()
            self.total = len(records)
            self.featured_gemini = feat
            self.featured_total = min(feat, sum(1 for s in records if s.get("featured")))
            self.pending_arrivals = sorted(
                (dict(s) for s in records),
                key=lambda r: (float(r.get("delay_sim_min", 0.0)), str(r.get("external_key"))),
            )
            run_id = self.run_id
            self._task = asyncio.create_task(self._run(run_id), name=f"pulsequeue-{run_id}")
        await self._broadcast_surge()
        return self.state()

    async def _broadcast_surge(self) -> None:
        try:
            await self.service.manager.broadcast({
                "type": "surge_update", "surge": self.state(), "server_time": now_iso(),
            })
        except Exception:  # broadcasting must never break the simulation
            log.exception("surge broadcast failed")

    async def _run(self, run_id: str) -> None:
        try:
            total_real = max(0.05, float(self.real_seconds))
            while True:
                if run_id != self.run_id:
                    return
                sim_min = self._current_sim_min()
                self.elapsed_sim_min = sim_min
                # --- arrivals due -------------------------------------------------
                while self.pending_arrivals and float(self.pending_arrivals[0].get("delay_sim_min", 0.0)) <= sim_min:
                    rec = self.pending_arrivals.pop(0)
                    await self._arrive(rec)
                # --- follow-ups due -----------------------------------------------
                due = [f for f in self.pending_followups if f["due_sim_min"] <= sim_min]
                if due:
                    self.pending_followups = [f for f in self.pending_followups if f["due_sim_min"] > sim_min]
                    for f in sorted(due, key=lambda x: (x["due_sim_min"], x["key"])):
                        await self._followup(f)
                # --- progress broadcast -------------------------------------------
                if sim_min - self._last_progress_sim_min >= 2.0 or (
                    not self.pending_arrivals and not self.pending_followups and sim_min < self.sim_duration_min
                    and self._last_progress_sim_min < self.sim_duration_min
                ):
                    self._last_progress_sim_min = sim_min
                    await self._broadcast_surge()
                # --- completion ---------------------------------------------------
                if not self.pending_arrivals and not self.pending_followups and sim_min >= self.sim_duration_min:
                    break
                await asyncio.sleep(0.1)
            self.elapsed_sim_min = self.sim_duration_min
            self.status = "completed"
            self.finished_at = now_iso()
            await self._broadcast_surge()
        except asyncio.CancelledError:
            self.elapsed_sim_min = self._current_sim_min()
            self.status = "cancelled"
            self.finished_at = now_iso()
            self._task = None
            raise
        except Exception as exc:  # fail visibly, never silently
            log.exception("surge simulation failed")
            self.elapsed_sim_min = self._current_sim_min()
            self.status = "failed"
            self.error = f"{type(exc).__name__}: {str(exc)[:200]}"
            self.finished_at = now_iso()
            await self._broadcast_surge()

    async def _arrive(self, rec: dict[str, Any]) -> None:
        svc = self.service
        cohort = self.load_cohort()
        label = rec.get("display_label") or rec.get("external_key") or "Surge"
        key = str(rec["external_key"])
        if svc.db.get_patient_by_external_key(key):
            return
        try:
            vitals = svc.validate_vitals(rec.get("vitals") or {}, require_any=False)
        except ServiceError as exc:
            log.warning("surge arrival %s skipped: %s", key, exc.message)
            return
        patient = svc.db.create_patient(
            age=int(rec["age"]), sex=str(rec["sex"]), complaint_text=str(rec["complaint_text"]),
            complaint_lang=str(rec.get("complaint_lang") or "auto"),
            history=list(rec.get("history") or []), source="surge", simulated=True,
            external_key=key, display_label=label, actor="surge_simulator",
            audit_summary=f"Surge arrival {label} registered (synthetic, compressed clock)",
            audit_data={"fixture": cohort.get("version"), "run_id": self.run_id, "batch": self.batch, "featured": bool(rec.get("featured"))},
        )
        use_live = bool(rec.get("featured")) and self.featured_used_live < self.featured_gemini
        if use_live:
            self.featured_used_live += 1
        llm_mode = "live" if use_live else "template_only"
        try:
            await svc.score_first_reading(
                patient, vitals, llm_mode=llm_mode, cause="surge", actor="surge_simulator",
            )
            self.arrived += 1
            self.scored += 1
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("surge arrival scoring failed for %s", key)
            self.arrived += 1
            return
        # queue follow-up readings relative to this arrival's simulated time
        arrival_delay = float(rec.get("delay_sim_min", 0.0))
        for fu in rec.get("followups") or []:
            due = arrival_delay + float(fu.get("after_sim_min", 5.0))
            due = min(self.sim_duration_min - 0.4, due)
            if due <= arrival_delay + 0.05:
                due = min(self.sim_duration_min - 0.2, arrival_delay + 0.15)
            if due <= arrival_delay:
                continue
            self.pending_followups.append({
                "due_sim_min": due, "key": key, "patient_id": patient["patient_id"],
                "label": patient["label"], "kind": fu.get("kind") or "recheck",
                "note": fu.get("note") or "", "vitals": fu.get("vitals") or {},
            })
            self.followups_total += 1

    async def _followup(self, f: dict[str, Any]) -> None:
        svc = self.service
        try:
            # late follow-ups after a manual reset target patients that no longer exist
            if svc.db.get_patient(f["patient_id"]) is None:
                return
            await svc.add_reading(
                f["patient_id"], f.get("vitals") or {},
                llm_mode="template_only", cause="surge_followup", actor="surge_simulator",
                audit_summary=f"Surge follow-up reading for {f['label']} ({f['note']})",
            )
            self.followups_done += 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("surge follow-up for %s skipped: %s", f.get("label"), exc)

    async def cancel(self) -> None:
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None
        if self.status == "running":
            self.status = "cancelled"

    async def reset(self) -> None:
        await self.cancel()
        self._reset_state()

    def next_deterioration_target(self, patient_id: str | None = None) -> str | None:
        """Pick a dramatic-but-plausible patient to deteriorate (operator demo button)."""
        svc = self.service
        if patient_id:
            return patient_id if svc.db.get_patient(patient_id) else None
        snap = svc.build_snapshot()
        queue = snap["queue"]
        if not queue:
            return None
        # prefer non-overridden, not-already-deteriorating patients at P2/P3
        for it in queue:
            if it["effective_urgency"] in (2, 3) and not it["override_active"] and not it["deteriorating"]:
                if it.get("reading_seq") == 1 and it.get("source") != "surge":
                    return it["patient_id"]
        for it in queue:
            if it["effective_urgency"] in (2, 3) and not it["override_active"] and not it["deteriorating"]:
                return it["patient_id"]
        for it in queue:
            if it["effective_urgency"] > 1 and not it["override_active"]:
                return it["patient_id"]
        return queue[0]["patient_id"]
