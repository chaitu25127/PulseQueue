"""Node 8 — append the immutable score event + audit entry, and build the explicit
'what changed' alert for re-scores. Runs only after all guardrails have passed."""
from __future__ import annotations

from ...ai.prompts import EXPLAIN_PROMPT_VERSION, INTAKE_PROMPT_VERSION
from ...clinical import thresholds as T
from ...clinical.urgency import urgency_label
from ..context import AppContext
from ..state import PipelineState


def _mk_alert(*, kind: str, severity: str, patient: dict, prev_level: int, new_level: int,
              title: str, message: str, change: str | None, deteriorating: bool) -> dict:
    return {
        "type": kind, "severity": severity, "patient_id": patient["patient_id"],
        "label": patient.get("label") or patient["patient_id"],
        "title": title, "message": message, "change_summary": change,
        "from_urgency": int(prev_level), "to_urgency": int(new_level),
        "from_label": urgency_label(prev_level), "to_label": urgency_label(new_level),
        "deteriorating": bool(deteriorating),
    }


def build_alert(patient: dict, *, prev_eff: int, new_eff: int, trend: dict | None, override_active: bool) -> dict:
    label = patient.get("label") or patient["patient_id"]
    pl, nl = urgency_label(prev_eff), urgency_label(new_eff)
    deteriorating = bool(trend and trend.get("deteriorating"))
    change = (trend or {}).get("change_summary")
    if deteriorating and new_eff < prev_eff:
        return _mk_alert(
            kind="deterioration", severity="critical", patient=patient, prev_level=prev_eff, new_level=new_eff,
            title=f"Deterioration detected — {label}: {pl} → {nl}",
            message=f"{change} ⇒ {pl}→{nl}", change=change, deteriorating=True,
        )
    if new_eff < prev_eff:
        return _mk_alert(
            kind="priority_escalated", severity="warning", patient=patient, prev_level=prev_eff, new_level=new_eff,
            title=f"Priority escalated — {label}: {pl} → {nl}",
            message=f"{change or 'new reading'} ⇒ {pl}→{nl}", change=change, deteriorating=deteriorating,
        )
    if deteriorating:
        suffix = " (staff override active)" if override_active else ""
        return _mk_alert(
            kind="deterioration_observed", severity="warning", patient=patient, prev_level=prev_eff, new_level=new_eff,
            title=f"Worsening trend — {label}: priority remains {nl}",
            message=f"{change} ⇒ priority remains {nl}{suffix}", change=change, deteriorating=True,
        )
    if new_eff > prev_eff:
        return _mk_alert(
            kind="priority_reduced", severity="info", patient=patient, prev_level=prev_eff, new_level=new_eff,
            title=f"Priority lowered — {label}: {pl} → {nl}",
            message=f"{change or 'new reading'} ⇒ {pl}→{nl}", change=change, deteriorating=deteriorating,
        )
    return _mk_alert(
        kind="rescore_unchanged", severity="info", patient=patient, prev_level=prev_eff, new_level=new_eff,
        title=f"Re-scored — {label}: {nl} unchanged",
        message=(f"{change} ⇒ priority remains {nl}" if change else f"No priority change on re-score ({nl})"),
        change=change, deteriorating=deteriorating,
    )


async def publish_score(state: PipelineState, rt: AppContext) -> dict:
    patient = state["patient"]
    reading = state["reading"]
    ext = state["extraction"]
    clinical = state["clinical"]
    trend = state.get("trend")
    pred = state["prediction"]
    floors = state["floors"]
    explanation = state["explanation"]
    evidence = list(state.get("evidence") or [])
    retrieval = state.get("retrieval") or {}
    prev_score = state.get("prev_score")
    prev_reading = state.get("prev_reading")
    degraded_reasons = list(state.get("degraded_reasons") or [])
    quality_flags = list(state.get("quality_flags") or [])
    llm_mode = state.get("llm_mode", "live")

    pid = patient["patient_id"]
    ml_level = int(pred["ml_level"])
    machine = int(floors["machine_urgency"])
    active = rt.db.get_active_override(pid)
    effective = int(active["new_urgency"]) if active else machine

    prev_machine = int(prev_score["machine_urgency"]) if prev_score is not None else None
    prev_eff = None
    alert = None
    if prev_score is not None:
        prev_eff = int(active["new_urgency"]) if active else int(prev_score["machine_urgency"])
        alert = build_alert(patient, prev_eff=prev_eff, new_eff=effective, trend=trend, override_active=bool(active))

    payload = {
        "schema": "score-payload-1.0",
        "trace_id": state.get("trace_id"),
        "reading": {
            "reading_id": reading.get("reading_id"), "seq": reading.get("seq"),
            "received_at": reading.get("received_at"), "vitals": reading.get("vitals") or {},
        },
        "model_version": pred.get("model_version"),
        "scorer_kind": pred.get("scorer_kind"),
        "feature_version": rt.predictor.feature_version if rt.predictor is not None else "unavailable",
        "rules_version": T.RULES_VERSION,
        "prompt_versions": {"intake_extract": INTAKE_PROMPT_VERSION, "explain_refine": EXPLAIN_PROMPT_VERSION},
        "llm_policy": {
            "mode": llm_mode,
            "extraction_source": ext.get("category_source"),
            "explanation_source": explanation.get("source"),
        },
        "model": {
            "ml_level": ml_level,
            "ml_label": urgency_label(ml_level),
            "model_suggestion": ml_level,
            "raw_level": pred.get("raw_level"),
            "probs": pred.get("probs"),
            "expected_level": pred.get("expected_level"),
            "probability_next_more_urgent": pred.get("probability_next_more_urgent"),
            "uncertainty": pred.get("uncertainty"),
            "top_factors": pred.get("top_factors") or [],
            "policy": pred.get("policy") or {},
            "fallback_error": pred.get("fallback_error"),
        },
        "floors": floors,
        "machine_urgency": machine,
        "machine_label": urgency_label(machine),
        "effective_urgency": effective,
        "effective_label": urgency_label(effective),
        "override_active": bool(active),
        "clinical": {
            "news2": clinical.get("news2"),
            "qsofa": clinical.get("qsofa"),
            "critical_vitals": clinical.get("critical_vitals") or [],
            "missing_core": clinical.get("missing_core") or [],
            "missing_any": clinical.get("missing_any") or [],
            "completeness": clinical.get("completeness"),
        },
        "extraction": ext,
        "trend": trend,
        "evidence": evidence,
        "retrieval": retrieval,
        "explanation": explanation,
        "alert": alert,
        "degraded": bool(degraded_reasons),
        "degraded_reasons": degraded_reasons,
        "quality": {"flags": quality_flags, "confirm_with_patient": bool(ext.get("confirm_with_patient"))},
        "previous": (
            {"event_id": prev_score["event_id"], "seq": prev_score["seq"], "machine_urgency": prev_machine,
             "reading_seq": prev_reading["seq"] if prev_reading is not None else None}
            if prev_score is not None else None
        ),
        "simulated": bool(patient.get("simulated")),
        "source": patient.get("source"),
    }

    applied_rules = [str(t.get("rule")) for t in (floors.get("applied") or [])]
    audit_data = {
        "reading_seq": reading.get("seq"), "trace_id": state.get("trace_id"),
        "priority_before": prev_eff, "priority_after": effective, "machine_urgency": machine,
        "ml_level": ml_level, "floors_applied": applied_rules, "red_flags": ext.get("red_flags") or [],
        "news2_total": (clinical.get("news2") or {}).get("total"),
        "qsofa_score": (clinical.get("qsofa") or {}).get("score"),
        "explanation_source": explanation.get("source"), "llm_mode": llm_mode,
        "degraded": bool(degraded_reasons), "degraded_reasons": degraded_reasons,
        "alert_type": alert["type"] if alert else None,
    }
    audit_summary = None
    if alert is not None:
        audit_summary = f"Rescore {patient.get('label') or pid}: {alert['message']} (model suggested {urgency_label(ml_level)})"

    row = rt.db.append_score_event(
        patient_id=pid, reading_id=int(reading["reading_id"]), model_suggestion=ml_level,
        machine_urgency=machine, payload=payload, audit_summary=audit_summary, audit_data=audit_data,
    )
    return {
        "payload": payload, "alert": alert,
        "published": {"event_id": row["event_id"], "seq": row["seq"], "created_at": row["created_at"],
                      "patient_id": pid, "machine_urgency": machine, "model_suggestion": ml_level},
    }
