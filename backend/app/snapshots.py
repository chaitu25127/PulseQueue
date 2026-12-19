"""Read-side snapshot builders for the queue board.

Pure formatting/projection layer: turns database rows into the queue items and
snapshot payload consumed by REST, WebSocket clients and the shift brief.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .clinical import thresholds as T
from .clinical.urgency import queue_sort_key, urgency_label, urgency_options
from .config import APP_NAME, APP_VERSION, DISCLAIMER
from .db import now_iso
from .pipeline.graph import PIPELINE_NODES

if TYPE_CHECKING:  # pragma: no cover
    from .service import PulseQueueService


def build_queue_item(
    patient: dict[str, Any],
    score: dict[str, Any],
    latest_override: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build one queue item from a patient row, latest score event and override."""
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


def build_snapshot(service: "PulseQueueService") -> dict[str, Any]:
    """Assemble the full versioned board snapshot from current service state."""
    patients = service.db.list_patients()
    scores = service.db.latest_score_events_for_all()
    overrides = service.db.latest_overrides_for_all()
    items: list[dict[str, Any]] = []
    for p in patients:
        sc = scores.get(p["patient_id"])
        if sc is None:
            continue
        items.append(build_queue_item(p, sc, overrides.get(p["patient_id"])))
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
    mode = service.tracker.mode()
    mode["llm_force_down"] = bool(service.rt.llm_force_down)
    mode["retrieval"] = (
        {"backend": service.retriever.backend, "degraded": service.retriever.degraded,
         "dense_error": service.retriever.dense_error}
        if service.retriever is not None
        else {"backend": "unavailable", "degraded": False, "error": service.retriever_error}
    )
    return {
        "type": "snapshot",
        "app": APP_NAME, "version": APP_VERSION, "disclaimer": DISCLAIMER,
        "server_time": now_iso(),
        "queue_version": service.db.queue_version(),
        "demo_mode": bool(service.settings.demo_mode),
        "mode": mode,
        "urgency_scale": urgency_options(),
        "queue": items,
        "counts": counts,
        "alerts": list(service.alerts),
        "surge": service.simulator.state(),
        "simulator_defaults": {
            "real_seconds": float(service.settings.simulator_default_real_seconds),
            "featured_gemini": int(service.settings.simulator_default_featured_gemini),
        },
        "seeding": service.seeding(),
        "pipeline": {"engine": "LangGraph StateGraph", "nodes": PIPELINE_NODES},
    }
