"""Application service: runtime wiring, triage orchestration, snapshots,
overrides, audit, shift brief and model-card endpoints.

Safety-critical boundaries enforced here:
  * intake / readings are validated deterministically BEFORE anything is recorded
  * the LangGraph pipeline is the only way a score enters the database
  * overrides never call an LLM and never modify stored model suggestions
  * every state change appends to the hash-chained audit log (append-only tables)
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any

from .ai.gemini_client import GeminiClient, GeminiError
from .ai.guardrails import check_brief
from .ai.prompts import (
    BRIEF_PROMPT_VERSION, BRIEF_SYSTEM_PROMPT, EXPLAIN_PROMPT_VERSION, INTAKE_PROMPT_VERSION,
    build_brief_user_prompt,
)
from .clinical import rules as R
from .clinical import thresholds as T
from .clinical.urgency import queue_sort_key, urgency_label, urgency_options
from .config import APP_NAME, APP_VERSION, BASE_DIR, DISCLAIMER, Settings
from .db import Database, new_uuid, now_iso
from .errors import ServiceError
from .ml.predictor import UrgencyPredictor
from .observability import HealthTracker, Tracer
from .pipeline.context import AppContext
from .pipeline.graph import TriagePipeline
from .pipeline.state import build_initial_state
from .rag.retriever import HybridRetriever, build_default_retriever
from .schemas import IntakeIn, OverrideClearIn, OverrideIn, ReadingIn, ShiftBriefOut
from .simulator import Simulator, _deteriorate_vitals
from .ws import ConnectionManager

log = logging.getLogger("pulsequeue.service")

PIPELINE_NODES = [
    "validate_intake", "structure_complaint", "build_features", "score_risk",
    "retrieve_evidence", "explain", "guardrail_check", "publish_score",
]


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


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
            gemini=self.gemini, tracker=self.tracker, tracer=self.tracer, llm_force_down=False,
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

    async def shutdown(self) -> None:
        await self._cancel_seed()
        await self.simulator.cancel()
        self.db.close()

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
        payload = score.get("payload") or {}
        active = latest_override if (latest_override and latest_override.get("action") == "override") else None
        expl = payload.get("explanation") or {}
        clin = payload.get("clinical") or {}
        trend = payload.get("trend") or {}
        floors = payload.get("floors") or {}
        ext = payload.get("extraction") or {}
        model = payload.get("model") or {}
        quality = payload.get("quality") or {}
        scores_now = int(score["machine_urgency"])
        effective = int(active["new_urgency"]) if active is not None else scores_now
        red_flags = list(ext.get("red_flags") or [])
        missing_core = list(clin.get("missing_core") or [])
        override = None
        if active is not None:
            override = {
                "override_id": active["override_id"], "new_urgency": int(active["new_urgency"]),
                "new_label": urgency_label(int(active["new_urgency"])), "reason": active["reason"],
                "actor": active["actor"], "created_at": active["created_at"],
                "pin_to_top": bool(active["pin_to_top"]),
            }
        return {
            "patient_id": patient["patient_id"],
            "label": patient.get("label") or patient["patient_id"],
            "age": patient["age"], "sex": patient["sex"],
            "complaint_text": patient["complaint_text"],
            "complaint_lang": patient.get("complaint_lang") or "auto",
            "complaint_category": ext.get("category"),
            "complaint_category_label": ext.get("category_label"),
            "category_source": ext.get("category_source"),
            "arrival_at": patient["arrival_at"],
            "source": patient.get("source"),
            "simulated": bool(patient.get("simulated")),
            "display_label": patient.get("display_label"),
            # priority
            "effective_urgency": effective,
            "effective_label": urgency_label(effective),
            "machine_urgency": scores_now,
            "machine_label": urgency_label(scores_now),
            "model_suggestion": int(score["model_suggestion"]),
            "model_suggestion_label": urgency_label(int(score["model_suggestion"])),
            "ml_level": model.get("ml_level"),
            "override_active": active is not None,
            "override": override,
            "pinned": bool(active and active.get("pin_to_top")),
            # explanation
            "reason": expl.get("final"),
            "reason_template": expl.get("template"),
            "reason_lang": expl.get("lang", "en"),
            "reason_source": expl.get("source"),
            "citations": list(expl.get("citations") or []),
            "llm_mode": (payload.get("llm_policy") or {}).get("mode"),
            "degraded": bool(payload.get("degraded")),
            "degraded_reasons": list(payload.get("degraded_reasons") or []),
            "quality_flags": list(quality.get("flags") or []),
            "confirm_with_patient": bool(quality.get("confirm_with_patient")),
            "red_flags": red_flags,
            "red_flag_labels": [T.HUMAN_LABELS.get(r, r) for r in red_flags],
            # clinical context
            "news2": clin.get("news2"),
            "qsofa": clin.get("qsofa"),
            "critical_vitals": list(clin.get("critical_vitals") or []),
            "missing_core": missing_core,
            "missing_core_count": len(missing_core),
            "completeness": clin.get("completeness"),
            "deteriorating": bool(trend.get("deteriorating")),
            "trend_summary": trend.get("change_summary"),
            "trend_changes": list(trend.get("changes") or []),
            "floors": {
                "raised": bool(floors.get("raised")),
                "applied": [str(t.get("rule")) for t in (floors.get("applied") or [])],
                "triggered": [str(t.get("rule")) for t in (floors.get("triggered") or [])],
                "floor_level": floors.get("floor_level"),
            },
            # model signals
            "expected_level": model.get("expected_level"),
            "uncertainty": model.get("uncertainty"),
            "probability_next_more_urgent": model.get("probability_next_more_urgent"),
            "top_factors": list(model.get("top_factors") or []),
            # provenance
            "alert": payload.get("alert"),
            "score_event_id": score["event_id"],
            "score_seq": int(score["seq"]),
            "reading_seq": (payload.get("reading") or {}).get("seq"),
            "scored_at": score["created_at"],
            "trace_id": payload.get("trace_id"),
            "model_version": payload.get("model_version"),
            "rules_version": payload.get("rules_version"),
        }

    def build_snapshot(self) -> dict[str, Any]:
        patients = self.db.list_patients()
        scores = self.db.latest_score_events_for_all()
        overrides = self.db.latest_overrides_for_all()
        items: list[dict[str, Any]] = []
        for p in patients:
            sc = scores.get(p["patient_id"])
            if sc is None:
                continue
            items.append(self._build_item(p, sc, overrides.get(p["patient_id"])))
        items.sort(key=queue_sort_key)
        for rank, it in enumerate(items, start=1):
            it["rank"] = rank

        by_eff = {str(k): 0 for k in (1, 2, 3, 4, 5)}
        by_machine = {str(k): 0 for k in (1, 2, 3, 4, 5)}
        for it in items:
            by_eff[str(int(it["effective_urgency"]))] += 1
            by_machine[str(int(it["machine_urgency"]))] += 1
        counts = {
            "total": len(items),
            "by_effective_urgency": by_eff,
            "by_machine_urgency": by_machine,
            "override_active": sum(1 for it in items if it["override_active"]),
            "pinned": sum(1 for it in items if it["pinned"]),
            "deteriorating": sum(1 for it in items if it["deteriorating"]),
            "degraded": sum(1 for it in items if it["degraded"]),
            "confirm_with_patient": sum(1 for it in items if it["confirm_with_patient"]),
            "missing_core_any": sum(1 for it in items if it["missing_core_count"] > 0),
            "red_flag_patients": sum(1 for it in items if it["red_flags"]),
            "floors_raised": sum(1 for it in items if (it.get("floors") or {}).get("raised")),
        }
        mode = self.tracker.mode()
        mode["llm_force_down"] = bool(self.rt.llm_force_down)
        mode["retrieval"] = (
            {"backend": self.retriever.backend, "degraded": self.retriever.degraded,
             "dense_error": self.retriever.dense_error}
            if self.retriever is not None else {"backend": "unavailable", "degraded": False, "error": self.retriever_error}
        )
        return {
            "type": "snapshot",
            "app": APP_NAME, "version": APP_VERSION, "disclaimer": DISCLAIMER,
            "server_time": now_iso(),
            "queue_version": self.db.queue_version(),
            "demo_mode": bool(self.settings.demo_mode),
            "mode": mode,
            "urgency_scale": urgency_options(),
            "queue": items,
            "counts": counts,
            "alerts": list(self.alerts),
            "surge": self.simulator.state(),
            "simulator_defaults": {
                "real_seconds": float(self.settings.simulator_default_real_seconds),
                "featured_gemini": int(self.settings.simulator_default_featured_gemini),
            },
            "seeding": self.seeding(),
            "pipeline": {"engine": "LangGraph StateGraph", "nodes": PIPELINE_NODES},
        }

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
    @staticmethod
    def _brief_facts(snap: dict[str, Any]) -> dict[str, Any]:
        c = snap["counts"]
        surge = snap.get("surge") or {}
        return {
            "queue_total": int(c["total"]),
            "priority_labels": {f"P{k}": urgency_label(k) for k in (1, 2, 3, 4, 5)},
            "by_priority": {f"P{k}": int(c["by_effective_urgency"][str(k)]) for k in (1, 2, 3, 4, 5)},
            # pre-computed sums so a grounded brief never needs to derive numbers itself
            "priority_sums": {
                "immediate_or_emergent": int(c["by_effective_urgency"]["1"]) + int(c["by_effective_urgency"]["2"]),
                "urgent_or_higher": int(c["by_effective_urgency"]["1"]) + int(c["by_effective_urgency"]["2"]) + int(c["by_effective_urgency"]["3"]),
                "standard_or_low": int(c["by_effective_urgency"]["4"]) + int(c["by_effective_urgency"]["5"]),
            },
            "machine_priorities": {f"P{k}": int(c["by_machine_urgency"][str(k)]) for k in (1, 2, 3, 4, 5)},
            "with_worsening_trend": int(c["deteriorating"]),
            "staff_overrides_active": int(c["override_active"]),
            "with_core_vitals_missing": int(c["missing_core_any"]),
            "with_red_flags": int(c["red_flag_patients"]),
            "need_confirmation": int(c["confirm_with_patient"]),
            "scores_flagged_degraded": int(c["degraded"]),
            "mode_degraded": bool((snap.get("mode") or {}).get("degraded")),
            "surge_status": surge.get("status"),
            "surge_arrived": int(surge.get("arrived", 0)),
            "surge_total": int(surge.get("total", 0)),
            "surge_minute": float(surge.get("sim_minute", 0.0)),
            "synthetic_patients_only": True,
        }

    @staticmethod
    def _template_brief(facts: dict[str, Any]) -> str:
        bp = facts["by_priority"]
        parts = [
            f"{facts['queue_total']} patients are in the queue: "
            f"{bp['P1']} Immediate, {bp['P2']} Emergent, {bp['P3']} Urgent, {bp['P4']} Standard, {bp['P5']} Low priority.",
            f"{facts['with_worsening_trend']} have a worsening trend, {facts['staff_overrides_active']} staff override(s) are active, "
            f"and {facts['with_core_vitals_missing']} still have core vitals missing.",
            "All patients are synthetic; staff make every clinical decision.",
        ]
        if facts.get("surge_status") == "running":
            parts.insert(2, f"Surge simulation running: {facts['surge_arrived']} of {facts['surge_total']} simulated arrivals registered.")
        return " ".join(parts)

    async def build_brief(self) -> dict[str, Any]:
        self._brief_seq += 1
        trace_id = f"br-{self._brief_seq:04d}"
        snap = self.build_snapshot()
        facts = self._brief_facts(snap)
        template = self._template_brief(facts)
        base = {
            "brief_id": trace_id, "facts": facts, "template": template, "prompt_version": BRIEF_PROMPT_VERSION,
            "generated_at": now_iso(), "latency_ms": None, "guardrail": {"checked": True, "passed": True, "violations": []},
            "degraded_reasons": [], "degraded": False,
        }
        gemini_down = bool(self.tracker.mode()["gemini"]["state"] == "unavailable" or self.rt.llm_force_down)
        if not self.rt.llm_allowed("live"):
            base.update(summary=template, source="template_local", degraded=gemini_down,
                        degraded_reasons=["gemini_unavailable"] if gemini_down else [])
            return base
        try:
            call = await self.gemini.generate_structured(
                system=BRIEF_SYSTEM_PROMPT, user=build_brief_user_prompt(facts), schema_cls=ShiftBriefOut,
                prompt_version=BRIEF_PROMPT_VERSION, temperature=0.1, max_output_tokens=240,
                trace_kind="shift_brief", trace_id=trace_id, tracer=self.tracer,
            )
            out: ShiftBriefOut = call.parsed
            gr = check_brief(out.summary, facts)
            # The template's own grounded numbers are allowed too (facts only, no free numbers)
            base["latency_ms"] = round(call.latency_ms, 1)
            if gr.passed:
                base.update(summary=gr.cleaned, source="gemini",
                            guardrail={"checked": True, "passed": True, "violations": [], "numbers_found": gr.numbers_found})
                self.tracer.record(kind="guardrail", trace_id=trace_id, status="accepted",
                                   data={"stage": "shift_brief", "prompt_version": BRIEF_PROMPT_VERSION})
            else:
                base.update(summary=template, source="template_guardrail_fallback", degraded=True,
                            degraded_reasons=["llm_output_rejected_by_guardrail"],
                            guardrail={"checked": True, "passed": False, "violations": gr.violations,
                                       "rejected_excerpt": gr.cleaned[:200], "numbers_found": gr.numbers_found})
                self.tracer.record(kind="guardrail", trace_id=trace_id, status="rejected",
                                   data={"stage": "shift_brief", "violations": gr.violations, "rejected_excerpt": gr.cleaned[:200]})
        except GeminiError as exc:
            base.update(summary=template, source="template_fallback", degraded=True,
                        degraded_reasons=["gemini_unavailable"],
                        error={"type": exc.error_type, "message": exc.message[:160]})
            self.tracer.record(kind="fallback", trace_id=trace_id, status="fallback",
                               data={"stage": "shift_brief", "error_type": exc.error_type, "used": "deterministic_template"})
        except Exception as exc:
            base.update(summary=template, source="template_fallback", degraded=True,
                        degraded_reasons=["gemini_unavailable"],
                        error={"type": type(exc).__name__, "message": str(exc)[:160]})
            self.tracer.record(kind="fallback", trace_id=trace_id, status="fallback",
                               data={"stage": "shift_brief", "error_type": type(exc).__name__, "used": "deterministic_template"})
        return base

    # ------------------------------------------------------------------ mode / outage toggle
    async def set_gemini_outage(self, down: bool, actor: str = "operator") -> dict[str, Any]:
        self.rt.llm_force_down = bool(down)
        if down:
            self.tracker.gemini_failure("demo_outage", "Gemini outage simulated by operator for the degraded-mode demo")
        else:
            self.tracker.gemini_restore()
        summary = (
            "Simulated Gemini outage ON — new live intakes use local NLP fallback and deterministic template reasons"
            if down else
            "Simulated Gemini outage OFF — live Gemini calls restored for new intakes"
        )
        self.db.append_audit(event_type="system_mode_changed", actor=actor, summary=summary, data={"force_gemini_down": bool(down)})
        snap = self.build_snapshot()
        await self.manager.broadcast({
            "type": "mode_changed", "mode": snap["mode"], "llm_force_down": bool(down),
            "queue_version": snap["queue_version"], "server_time": snap["server_time"],
        })
        return {"mode": snap["mode"], "llm_force_down": bool(down)}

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

    # ------------------------------------------------------------------ model card
    def get_model_card(self) -> dict[str, Any]:
        metrics = _read_json(self.settings.artifacts_dir / "metrics.json")
        nlp_metrics = (
            _read_json(self.settings.artifacts_dir / "complaint_nlp_metrics.json")
            or _read_json(BASE_DIR / "reports" / "complaint_nlp_metrics.json")
        )
        return {
            "app": {"name": APP_NAME, "version": APP_VERSION, "disclaimer": DISCLAIMER},
            "intended_use": [
                "Research prototype and decision-support demonstration for a hospital casualty desk queue.",
                "Synthetic data only; shows an auditable human-in-the-loop triage workflow.",
                "Ranks queue attention levels and explains the drivers; staff make every decision.",
            ],
            "not_for": [
                "Not a medical device and not clinically validated.",
                "Must not be used for real patient care, diagnosis, or treatment decisions.",
                "Does not diagnose, prescribe or recommend medicines or doses.",
                "The LLM (Gemini) never ranks patients, never sees or sets the final priority, and never diagnoses.",
            ],
            "components": {
                "urgency_model": {
                    "version": self.predictor.model_version if self.predictor else None,
                    "scorer_kind": self.predictor.scorer_kind if self.predictor else None,
                    "feature_version": self.predictor.feature_version if self.predictor else None,
                    "policy": self.predictor.policy if self.predictor else None,
                    "error": self.predictor_error,
                    "type": "HistGradientBoostingClassifier (NaN-native, class-weighted) + cost-sensitive decision policy; deterministic safety floors applied afterwards",
                },
                "safety_rules": {
                    "version": T.RULES_VERSION,
                    "floors": dict(T.FLOOR_LEVELS),
                    "trend_thresholds": dict(T.TREND),
                    "note": "Floors can only raise priority; they never lower it.",
                },
                "local_complaint_nlp": {"version": "complaint-nlp-1.0.0", "type": "char n-gram TF-IDF + logistic regression + English red-flag lexicon (fallback / cross-check)"},
                "llm": {
                    "provider": "Google Gemini", "model": self.settings.gemini_model,
                    "prompt_versions": {"intake_extract": INTAKE_PROMPT_VERSION, "explain_refine": EXPLAIN_PROMPT_VERSION, "shift_brief": BRIEF_PROMPT_VERSION},
                    "used_for": ["structuring complaint text into a controlled vocabulary", "refining a grounded one-line reason that is guardrail-checked", "drafting a shift brief from structured counts"],
                    "never_used_for": ["ranking", "final priority", "diagnosis", "treatment"],
                },
                "retrieval": self.retriever.stats() if self.retriever else {"error": self.retriever_error},
                "pipeline": {"engine": "LangGraph StateGraph (InMemorySaver, thread_id=patient_id)", "nodes": PIPELINE_NODES},
            },
            "urgency_scale": urgency_options(),
            "metrics": metrics,
            "complaint_nlp_metrics": nlp_metrics,
            "runtime": {
                "mode": self.tracker.mode(),
                "langfuse": "configured" if self.tracker.langfuse_configured else "not_configured",
                "trace_mirror": "logs/traces.jsonl",
            },
            "limitations": [
                "All data and labels are synthetic; metrics are not clinical validation.",
                "The urgency model is trained on synthetic latent-severity labels with noise; raw accuracy is not the target — under-triage is.",
                "The deterministic safety floors deliberately trade over-triage for fewer under-triage events; most patients may be ranked more urgently than the synthetic label.",
                "NEWS2 uses Scale 1 only; the hypercapnic respiratory failure Scale 2 is out of scope.",
                "The local complaint classifier is trained on template-generated synthetic phrasing; real-world free text would need external validation.",
                "No authentication/roles in this prototype; audit actor is a self-declared label.",
                "SQLite + in-memory LangGraph checkpointer is a single-process demo deployment.",
            ],
        }
