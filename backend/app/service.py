"""Application service: runtime wiring, triage orchestration, overrides, audit
and demo controls. Read-side snapshot and shift-brief assembly live in
`snapshots.py` and `briefing.py`.

Safety-critical boundaries enforced here:
  * intake / readings are validated deterministically BEFORE anything is recorded
  * the LangGraph pipeline is the only way a score enters the database
  * overrides never call an LLM and never modify stored model suggestions
  * every state change appends to the hash-chained audit log (append-only tables)
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from typing import Any

from .ai.gemini_client import GeminiClient
from .briefing import build_brief as _build_brief
from .clinical import rules as R
from .clinical import thresholds as T
from .clinical.urgency import urgency_label
from .config import APP_NAME, APP_VERSION, BASE_DIR, Settings
from .db import Database, new_uuid, now_iso
from .errors import ServiceError
from .ml.predictor import UrgencyPredictor
from .observability import HealthTracker, Tracer
from .pipeline.context import AppContext
from .pipeline.graph import TriagePipeline
from .pipeline.state import build_initial_state
from .rag.retriever import HybridRetriever, build_default_retriever
from .schemas import GeminiProbe, IntakeIn, OverrideClearIn, OverrideIn, ReadingIn
from .simulator import Simulator, _deteriorate_vitals
from .snapshots import build_queue_item, build_snapshot as _build_snapshot
from .ws import ConnectionManager

log = logging.getLogger("pulsequeue.service")


class PulseQueueService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db = Database(settings.db_file())
        self.manager = ConnectionManager()
        self.alerts: deque[dict[str, Any]] = deque(maxlen=40)
        self._alert_seq = 0
        self._brief_seq = 0
        self._patient_locks: dict[str, asyncio.Lock] = {}
        self._seed_task: asyncio.Task | None = None
        self._recovery_task: asyncio.Task | None = None

        # ---- calibrated ML urgency model (fail-safe to deterministic rules) --------
        self.predictor: UrgencyPredictor | None = None
        self.predictor_error: str | None = None
        try:
            self.predictor = UrgencyPredictor(settings.artifacts_dir / "urgency_model.joblib")
        except Exception as exc:
            self.predictor_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            log.exception("urgency model failed to load; deterministic rule fallback will be flagged")

        # ---- hybrid evidence retriever -------------------------------------------
        self.retriever: HybridRetriever | None = None
        self.retriever_error: str | None = None
        try:
            self.retriever = build_default_retriever(
                BASE_DIR / "data",
                embedding_backend=settings.embedding_backend,
                sentence_model=settings.sentence_model,
            )
        except Exception as exc:
            self.retriever_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            log.exception("retriever failed to initialise; explanations will continue without evidence")

        if self.retriever is None:
            embedding_effective = "unavailable"
        elif self.retriever.degraded:
            embedding_effective = "tfidf_fallback"
        elif self.retriever.dense_model is not None:
            embedding_effective = "dense+bm25"
        else:
            embedding_effective = "tfidf+bm25"

        # ---- health / degraded-mode tracker + Gemini client ------------------------
        self.tracker = HealthTracker(
            gemini_enabled=bool(settings.gemini_api_key) and not settings.gemini_disabled,
            gemini_model=settings.gemini_model,
            embedding_backend=embedding_effective,
            langfuse_configured=bool(settings.langfuse_public_key and settings.langfuse_secret_key),
        )
        self.gemini = GeminiClient(settings, self.tracker)
        if not self.gemini.available:
            self.tracker.gemini_enabled = False
            self.tracker.gemini_state = "unavailable"
            if not self.tracker.last_gemini_error:
                self.tracker.last_gemini_error = "Gemini disabled"
        self.tracer = Tracer(settings.traces_file())

        self.rt = AppContext(
            settings=settings, db=self.db, predictor=self.predictor, retriever=self.retriever,
            gemini=self.gemini, tracker=self.tracker, tracer=self.tracer,
        )
        self.pipeline = TriagePipeline(self.rt)
        self.simulator = Simulator(self)

    # ------------------------------------------------------------------ lifecycle
    async def startup(self) -> None:
        self.db.append_audit(
            event_type="service_started", actor="system",
            summary=f"{APP_NAME} {APP_VERSION} started (demo_mode={str(self.settings.demo_mode).lower()})",
            data={
                "version": APP_VERSION,
                "model_version": self.predictor.model_version if self.predictor else None,
                "predictor_error": self.predictor_error,
                "retriever": self.retriever.stats() if self.retriever else {"error": self.retriever_error},
                "embedding_requested": self.settings.embedding_backend,
                "gemini_enabled": self.gemini.available,
                "gemini_model": self.settings.gemini_model,
                "demo_mode": self.settings.demo_mode,
            },
        )
        if self.settings.seed_on_start and self.db.is_empty():
            self.start_seed()
        self._recovery_task = asyncio.create_task(
            self._gemini_recovery_loop(), name="pulsequeue-gemini-recovery",
        )

    async def shutdown(self) -> None:
        await self._cancel_seed()
        recovery = self._recovery_task
        self._recovery_task = None
        if recovery is not None and not recovery.done():
            recovery.cancel()
            try:
                await recovery
            except (asyncio.CancelledError, Exception):
                pass
        await self.simulator.cancel()
        self.db.close()

    # ------------------------------------------------------------------ Gemini auto-recovery
    GEMINI_RECOVERY_MIN_INTERVAL = 6.0
    GEMINI_RECOVERY_MAX_INTERVAL = 45.0

    async def _probe_gemini_recovery(self) -> bool:
        """One tiny live probe while the tracker is stuck unavailable.

        A probe failure is silent for health counters (does not inflate failure_count)
        and keeps the existing last_error; a success flips the tracker back to ok and
        broadcasts a fresh snapshot so board banners clear without user action.
        """
        if not isinstance(self.gemini, GeminiClient) or not self.gemini.available:
            return False
        if self.tracker.mode()["gemini"]["state"] != "unavailable":
            return False
        try:
            await self.gemini.generate_structured(
                system="Health probe. Return JSON with ok=true.",
                user='Return {"ok": true}.',
                schema_cls=GeminiProbe,
                prompt_version="gemini-probe-v1",
                temperature=0.0,
                max_output_tokens=64,
                trace_kind="gemini_probe",
                track_failure=False,
            )
        except Exception as exc:
            log.info("Gemini recovery probe still failing: %s", str(exc)[:160])
            return False
        self.tracer.record(
            kind="gemini_probe", trace_id="gemini-probe", status="recovered",
            data={"state": "ok"},
        )
        log.info("Gemini recovered via background probe")
        await self.manager.broadcast(self.build_snapshot())
        return True

    async def _gemini_recovery_loop(self) -> None:
        delay = self.GEMINI_RECOVERY_MIN_INTERVAL
        while True:
            await asyncio.sleep(delay)
            try:
                if self.tracker.mode()["gemini"]["state"] == "unavailable":
                    if await self._probe_gemini_recovery():
                        delay = self.GEMINI_RECOVERY_MIN_INTERVAL
                    else:
                        delay = min(delay * 2, self.GEMINI_RECOVERY_MAX_INTERVAL)
                else:
                    delay = self.GEMINI_RECOVERY_MIN_INTERVAL
            except asyncio.CancelledError:
                raise
            except Exception:  # recovery must never break the service
                log.exception("Gemini recovery loop error")
                delay = min(delay * 2, self.GEMINI_RECOVERY_MAX_INTERVAL)

    def start_seed(self) -> None:
        self._seed_task = asyncio.create_task(self._seed_guard(), name="pulsequeue-seed")

    async def _seed_guard(self) -> None:
        try:
            res = await self.simulator.seed_initial_async()
            log.info("demo seeding finished: %s", res)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("demo seeding failed")

    async def _cancel_seed(self) -> None:
        task = self._seed_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._seed_task = None

    def seeding(self) -> bool:
        return bool(self._seed_task is not None and not self._seed_task.done())

    async def wait_for_seed(self, timeout: float = 45.0) -> None:
        task = self._seed_task
        if task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except Exception:
            pass

    def _lock_for(self, pid: str) -> asyncio.Lock:
        lock = self._patient_locks.get(pid)
        if lock is None:
            lock = asyncio.Lock()
            self._patient_locks[pid] = lock
        return lock

    # ------------------------------------------------------------------ validation helpers
    @staticmethod
    def validate_vitals(vitals: dict[str, Any], *, require_any: bool = False) -> dict[str, Any]:
        res = R.validate_intake(
            {"age": 40, "sex": "other", "complaint_text": "vitals", "history": [], "vitals": dict(vitals or {})},
            require_vitals=require_any,
        )
        if not res["ok"]:
            raise ServiceError(
                422, "validation_failed",
                "Plausibility check failed: one or more values are outside the plausible range. Nothing was stored.",
                {"errors": res["errors"], "stage": "reading"},
            )
        return res["clean_vitals"]

    # ------------------------------------------------------------------ snapshot building
    @staticmethod
    def _build_item(patient: dict[str, Any], score: dict[str, Any], latest_override: dict[str, Any] | None) -> dict[str, Any]:
        return build_queue_item(patient, score, latest_override)

    def build_snapshot(self) -> dict[str, Any]:
        return _build_snapshot(self)

    def get_queue(self) -> dict[str, Any]:
        return self.build_snapshot()

    # ------------------------------------------------------------------ scoring (single entry to DB)
    async def _execute(self, *, patient: dict[str, Any], reading: dict[str, Any], llm_mode: str, cause: str,
                       prev_reading: dict[str, Any] | None, prev_score: dict[str, Any] | None) -> dict[str, Any]:
        pid = patient["patient_id"]
        label = patient.get("label") or pid
        trace_id = f"tr-{new_uuid()[:12]}"
        initial = build_initial_state(
            trace_id=trace_id, llm_mode=llm_mode, is_new_reading=int(reading.get("seq", 1)) > 1,
            patient=patient, reading=reading, prev_reading=prev_reading, prev_score=prev_score,
        )
        t0 = time.perf_counter()
        try:
            final_state = await self.pipeline.run(initial, thread_id=pid)
        except Exception as exc:
            log.exception("triage pipeline failed for %s", pid)
            self.tracer.record(
                kind="pipeline_error", trace_id=trace_id, patient_id=pid, status="error",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                data={"error": f"{type(exc).__name__}: {str(exc)[:240]}", "cause": cause},
            )
            raise ServiceError(
                500, "pipeline_error",
                "The triage pipeline failed; nothing was scored. Any previous score is unchanged.",
                {"trace_id": trace_id},
            ) from exc
        if final_state.get("halt") or not final_state.get("published") or not final_state.get("payload"):
            errs = (final_state.get("validation") or {}).get("errors") or [
                {"field": "vitals", "message": "Intake failed validation."}
            ]
            raise ServiceError(422, "validation_failed", "Plausibility check failed; nothing was scored.", {"errors": errs, "stage": "pipeline"})

        payload = final_state["payload"]
        published = final_state["published"]
        alert = final_state.get("alert")
        enriched: dict[str, Any] | None = None
        if alert is not None:
            self._alert_seq += 1
            enriched = dict(alert)
            enriched["alert_id"] = f"AL-{self._alert_seq:04d}"
            enriched["created_at"] = published.get("created_at") or now_iso()
            enriched["event_id"] = published.get("event_id")
            enriched["trace_id"] = trace_id
            enriched["source"] = patient.get("source")
            if enriched.get("severity") in ("warning", "critical"):
                self.alerts.appendleft(enriched)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        expl = payload.get("explanation") or {}
        floors = payload.get("floors") or {}
        model = payload.get("model") or {}
        self.tracer.record(
            kind="triage_score", trace_id=trace_id, patient_id=pid, status="ok", latency_ms=elapsed_ms,
            data={
                "cause": cause, "llm_mode": llm_mode, "event_id": published.get("event_id"),
                "reading_seq": reading.get("seq"), "machine_urgency": payload.get("machine_urgency"),
                "model_suggestion": model.get("ml_level"),
                "floors_applied": [str(t.get("rule")) for t in (floors.get("applied") or [])],
                "degraded": bool(payload.get("degraded")),
                "degraded_reasons": list(payload.get("degraded_reasons") or []),
                "explanation_source": expl.get("source"), "alert_type": (alert or {}).get("type"),
            },
        )

        snap = self.build_snapshot()
        qv = snap["queue_version"]
        item = next((it for it in snap["queue"] if it["patient_id"] == pid), None)
        score_summary = {
            "event_id": published.get("event_id"), "patient_id": pid, "trace_id": trace_id, "cause": cause,
            "label": label, "machine_urgency": payload.get("machine_urgency"),
            "effective_urgency": payload.get("effective_urgency"), "machine_label": payload.get("machine_label"),
            "effective_label": payload.get("effective_label"), "reason": expl.get("final"),
            "reason_lang": expl.get("lang", "en"), "explanation_source": expl.get("source"),
            "degraded": bool(payload.get("degraded")), "degraded_reasons": list(payload.get("degraded_reasons") or []),
            "llm_mode": llm_mode, "alert": enriched,
        }
        await self.manager.broadcast({
            "type": "score_published", "cause": cause, "score": score_summary, "alert": enriched,
            "item": item, "queue": snap["queue"], "counts": snap["counts"], "queue_version": qv,
            "mode": snap["mode"], "surge": snap["surge"], "seeding": snap["seeding"],
            "server_time": snap["server_time"],
        })
        if enriched is not None and enriched.get("severity") in ("warning", "critical"):
            await self.manager.broadcast({
                "type": "deterioration_alert", "alert": enriched, "queue_version": qv,
                "server_time": now_iso(),
            })
        return {
            "patient": patient, "reading": reading, "item": item, "alert": enriched, "score": score_summary,
            "published": {"event_id": published.get("event_id"), "seq": published.get("seq"),
                          "created_at": published.get("created_at")},
            "queue_version": qv, "mode": snap["mode"], "surge": snap["surge"],
        }

    async def score_first_reading(self, patient: dict[str, Any], vitals: dict[str, Any], *, llm_mode: str,
                                  cause: str, actor: str = "system", precleaned: bool = False) -> dict[str, Any]:
        pid = patient["patient_id"]
        clean = vitals if precleaned else self.validate_vitals(vitals, require_any=False)
        async with self._lock_for(pid):
            missing_core = [k for k in T.CORE_VITALS if clean.get(k) is None]
            present = sum(1 for k in T.ALL_VITALS if clean.get(k) is not None)
            if present == 0:
                note = " — partial intake, no vitals measured yet"
            elif missing_core:
                note = f" — partial intake ({len(missing_core)} of 5 core vitals missing)"
            else:
                note = ""
            reading = self.db.add_reading(
                pid, clean, actor=actor,
                audit_summary=f"Reading #1 (initial vitals) recorded for {patient.get('label') or pid}{note}",
                audit_data={
                    "completeness": round(present / len(T.ALL_VITALS), 3),
                    "missing_core": missing_core, "context": cause,
                },
            )
            return await self._execute(
                patient=patient, reading=reading, llm_mode=llm_mode, cause=cause,
                prev_reading=None, prev_score=None,
            )

    async def create_intake(self, payload: IntakeIn) -> dict[str, Any]:
        data = payload.as_state_dict()
        res = R.validate_intake(data, require_vitals=False)
        if not res["ok"]:
            raise ServiceError(
                422, "validation_failed",
                "Intake rejected: implausible values were not recorded. Correct the highlighted fields and resubmit.",
                {"errors": res["errors"], "stage": "intake"},
            )
        patient = self.db.create_patient(
            age=int(payload.age), sex=payload.sex, complaint_text=data["complaint_text"],
            complaint_lang=payload.complaint_lang, history=list(payload.history), source="intake",
            simulated=False, actor="desk",
            audit_summary=f"New intake registered: {payload.age}y {payload.sex}, complaint recorded ({len(res['missing_core'])}/5 core vitals missing)",
            audit_data={"completeness": res["completeness"], "missing_core": res["missing_core"],
                        "partial_intake": len(res["missing_core"]) > 0},
        )
        return await self.score_first_reading(
            patient, res["clean_vitals"], llm_mode="live", cause="intake", actor="desk", precleaned=True,
        )

    async def add_reading(self, patient_id: str, vitals: dict[str, Any], *, llm_mode: str = "live",
                          cause: str = "reading", actor: str = "desk",
                          audit_summary: str | None = None) -> dict[str, Any]:
        patient = self.db.get_patient(patient_id)
        if patient is None:
            raise ServiceError(404, "patient_not_found", f"Patient {patient_id} was not found.")
        clean = self.validate_vitals(vitals, require_any=True)
        async with self._lock_for(patient_id):
            if self.db.get_patient(patient_id) is None:
                raise ServiceError(404, "patient_not_found", f"Patient {patient_id} was not found.")
            missing_core = [k for k in T.CORE_VITALS if clean.get(k) is None]
            present = sum(1 for k in T.ALL_VITALS if clean.get(k) is not None)
            label = patient.get("label") or patient_id
            reading = self.db.add_reading(
                patient_id, clean, actor=actor,
                audit_summary=audit_summary or f"New reading recorded for {label} — re-score triggered",
                audit_data={"completeness": round(present / len(T.ALL_VITALS), 3),
                            "missing_core": missing_core, "context": cause},
            )
            prev_reading = self.db.get_previous_reading(patient_id, reading["seq"])
            prev_score = self.db.get_latest_score_event(patient_id)
            return await self._execute(
                patient=patient, reading=reading, llm_mode=llm_mode, cause=cause,
                prev_reading=prev_reading, prev_score=prev_score,
            )

    async def add_reading_input(self, patient_id: str, payload: ReadingIn) -> dict[str, Any]:
        return await self.add_reading(patient_id, payload.vitals.as_dict(), llm_mode="live", cause="reading", actor="desk")

    # ------------------------------------------------------------------ deterioration injector
    async def inject_deterioration(self, patient_id: str | None = None) -> dict[str, Any]:
        target = self.simulator.next_deterioration_target(patient_id)
        if target is None:
            if patient_id:
                raise ServiceError(404, "patient_not_found", f"Patient {patient_id} was not found.")
            raise ServiceError(409, "no_patients", "There are no patients on the board to deteriorate yet.")
        patient = self.db.get_patient(target)
        if patient is None:
            raise ServiceError(404, "patient_not_found", f"Patient {patient_id} was not found.")
        readings = self.db.list_readings(target)
        if not readings:
            raise ServiceError(409, "no_reading", f"Patient {target} has no reading to update.")
        latest = readings[-1]
        seed = 1000 + int(latest["seq"]) * 97 + int(patient["seq"]) * 13
        new_vitals = _deteriorate_vitals(latest["vitals"], seed=seed, strong=True)
        outcome = await self.add_reading(
            target, new_vitals, llm_mode="live", cause="operator_deterioration", actor="operator",
            audit_summary=f"Operator injected a synthetic deterioration reading for {patient.get('label') or target}",
        )
        outcome["simulated_change"] = "deterioration_injected"
        return outcome

    # ------------------------------------------------------------------ overrides (no LLM)
    async def record_override(self, patient_id: str, payload: OverrideIn) -> dict[str, Any]:
        patient = self.db.get_patient(patient_id)
        if patient is None:
            raise ServiceError(404, "patient_not_found", f"Patient {patient_id} was not found.")
        async with self._lock_for(patient_id):
            latest = self.db.get_latest_score_event(patient_id)
            if latest is None:
                raise ServiceError(409, "score_not_ready", f"Patient {patient_id} has no score yet.")
            active = self.db.get_active_override(patient_id)
            effective_before = int(active["new_urgency"]) if active is not None else int(latest["machine_urgency"])
            row = self.db.append_override(
                patient_id=patient_id, action="override", new_urgency=int(payload.new_urgency),
                previous_urgency=effective_before, model_suggestion=int(latest["model_suggestion"]),
                machine_urgency=int(latest["machine_urgency"]), reason=payload.reason,
                pin_to_top=bool(payload.pin_to_top), actor=payload.actor, score_seq=int(latest["seq"]),
            )
        snap = self.build_snapshot()
        item = next((it for it in snap["queue"] if it["patient_id"] == patient_id), None)
        await self.manager.broadcast({
            "type": "override_recorded", "action": "override", "override": row, "item": item,
            "queue": snap["queue"], "counts": snap["counts"], "queue_version": snap["queue_version"],
            "server_time": snap["server_time"], "mode": snap["mode"],
        })
        return {
            "override": row, "item": item, "queue_version": snap["queue_version"],
            "notice": (
                f"Staff override recorded: {item['label'] if item else patient_id} set to "
                f"{urgency_label(payload.new_urgency)} (model suggestion {urgency_label(int(latest['model_suggestion']))} preserved)."
            ),
        }

    async def clear_override(self, patient_id: str, payload: OverrideClearIn | None = None) -> dict[str, Any]:
        actor = payload.actor if payload else "Staff"
        reason = payload.reason.strip() if payload and payload.reason.strip() else "Override cleared"
        patient = self.db.get_patient(patient_id)
        if patient is None:
            raise ServiceError(404, "patient_not_found", f"Patient {patient_id} was not found.")
        async with self._lock_for(patient_id):
            active = self.db.get_active_override(patient_id)
            if active is None:
                raise ServiceError(409, "no_active_override", f"Patient {patient_id} has no active override to clear.")
            latest = self.db.get_latest_score_event(patient_id)
            if latest is None:
                raise ServiceError(409, "score_not_ready", f"Patient {patient_id} has no score.")
            row = self.db.append_override(
                patient_id=patient_id, action="clear", new_urgency=None,
                previous_urgency=int(active["new_urgency"]), model_suggestion=int(latest["model_suggestion"]),
                machine_urgency=int(latest["machine_urgency"]), reason=reason, pin_to_top=False,
                actor=actor, score_seq=int(latest["seq"]),
            )
        snap = self.build_snapshot()
        item = next((it for it in snap["queue"] if it["patient_id"] == patient_id), None)
        await self.manager.broadcast({
            "type": "override_recorded", "action": "clear", "override": row, "item": item,
            "queue": snap["queue"], "counts": snap["counts"], "queue_version": snap["queue_version"],
            "server_time": snap["server_time"], "mode": snap["mode"],
        })
        return {
            "override": row, "item": item, "queue_version": snap["queue_version"],
            "notice": (
                f"Override cleared: {item['label'] if item else patient_id} returns to machine priority "
                f"{urgency_label(int(latest['machine_urgency']))}."
            ),
        }

    # ------------------------------------------------------------------ patient detail + audit
    def get_patient_detail(self, patient_id: str) -> dict[str, Any]:
        patient = self.db.get_patient(patient_id)
        if patient is None:
            raise ServiceError(404, "patient_not_found", f"Patient {patient_id} was not found.")
        readings = self.db.list_readings(patient_id)
        score_rows = self.db.list_score_events(patient_id)
        overrides = self.db.list_overrides(patient_id)
        active = self.db.get_active_override(patient_id)
        audit = list(reversed(self.db.list_audit(patient_id=patient_id, limit=300)))
        snap = self.build_snapshot()
        item = next((it for it in snap["queue"] if it["patient_id"] == patient_id), None)
        histories: list[dict[str, Any]] = []
        latest_payload: dict[str, Any] | None = None
        for sc in score_rows:
            pl = sc.get("payload") or {}
            expl = pl.get("explanation") or {}
            clin = pl.get("clinical") or {}
            trend = pl.get("trend") or {}
            model = pl.get("model") or {}
            floors = pl.get("floors") or {}
            histories.append({
                "event_id": sc["event_id"], "seq": int(sc["seq"]), "created_at": sc["created_at"],
                "reading_seq": (pl.get("reading") or {}).get("seq"),
                "model_suggestion": int(sc["model_suggestion"]),
                "model_suggestion_label": urgency_label(int(sc["model_suggestion"])),
                "machine_urgency": int(sc["machine_urgency"]),
                "machine_label": urgency_label(int(sc["machine_urgency"])),
                "effective_urgency": pl.get("effective_urgency"),
                "effective_label": pl.get("effective_label"),
                "override_active": bool(pl.get("override_active")),
                "reason": expl.get("final"), "reason_lang": expl.get("lang", "en"),
                "explanation_source": expl.get("source"),
                "degraded": bool(pl.get("degraded")), "degraded_reasons": list(pl.get("degraded_reasons") or []),
                "news2_total": (clin.get("news2") or {}).get("total"),
                "qsofa_score": (clin.get("qsofa") or {}).get("score"),
                "red_flags": list((pl.get("extraction") or {}).get("red_flags") or []),
                "floors_applied": [str(t.get("rule")) for t in (floors.get("applied") or [])],
                "floors_triggered": [str(t.get("rule")) for t in (floors.get("triggered") or [])],
                "trend_summary": trend.get("change_summary") if trend.get("deteriorating") else None,
                "deteriorating": bool(trend.get("deteriorating")),
                "alert": pl.get("alert"), "trace_id": pl.get("trace_id"),
                "top_factors": list(model.get("top_factors") or []),
                "probabilities": model.get("probs") or {},
                "expected_level": model.get("expected_level"), "uncertainty": model.get("uncertainty"),
                "probability_next_more_urgent": model.get("probability_next_more_urgent"),
                "llm": {
                    "extraction": (pl.get("extraction") or {}).get("llm") or {},
                    "explanation": (expl.get("llm") or {}),
                },
                "prompt_versions": pl.get("prompt_versions") or {},
                "scorer_kind": pl.get("scorer_kind"),
                "schema": pl.get("schema"),
            })
            latest_payload = pl
        return {
            "patient": patient,
            "item": item,
            "readings": readings,
            "latest_payload": latest_payload,
            "score_history": histories,
            "overrides": overrides,
            "active_override": active,
            "audit": audit,
            "mode": snap["mode"],
            "queue_version": snap["queue_version"],
        }

    def get_audit(self, *, limit: int = 200, patient_id: str | None = None,
                  event_type: str | None = None, after_id: int | None = None, verify: bool = True) -> dict[str, Any]:
        entries = self.db.list_audit(limit=limit, patient_id=patient_id, event_type=event_type, after_id=after_id)
        out: dict[str, Any] = {"entries": entries, "count": len(entries), "total": self.db.counts()["audit_log"]}
        if verify:
            out["chain"] = self.db.verify_audit_chain()
        return out

    def verify_audit(self) -> dict[str, Any]:
        return self.db.verify_audit_chain()

    # ------------------------------------------------------------------ shift brief
    async def build_brief(self) -> dict[str, Any]:
        return await _build_brief(self)

    # ------------------------------------------------------------------ reset (demo mode only)
    async def reset_demo(self, actor: str = "desk") -> dict[str, Any]:
        if not self.settings.demo_mode:
            raise ServiceError(403, "reset_disabled", "Demo reset is disabled when DEMO_MODE is off.")
        await self._cancel_seed()
        await self.simulator.reset()
        self.db.reset_demo_data(actor=actor, reason="Operator reset via API (synthetic demo data only)")
        self.alerts.clear()
        self._alert_seq = 0
        self._patient_locks.clear()
        self.start_seed()
        snap = self.build_snapshot()
        await self.manager.broadcast(snap)
        return snap
