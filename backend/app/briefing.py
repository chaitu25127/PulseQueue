"""Shift-brief assembly: grounded facts, deterministic template, optional Gemini draft.

The deterministic template is always built first and is the guaranteed fallback.
Gemini may only rewrite it from the supplied structured facts, and its output is
guardrail-checked before use.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .ai.gemini_client import GeminiError
from .ai.guardrails import check_brief
from .ai.prompts import BRIEF_PROMPT_VERSION, BRIEF_SYSTEM_PROMPT, build_brief_user_prompt
from .clinical.urgency import urgency_label
from .db import now_iso
from .schemas import ShiftBriefOut

if TYPE_CHECKING:  # pragma: no cover
    from .service import PulseQueueService


def brief_facts(snap: dict[str, Any]) -> dict[str, Any]:
    """Extract the only facts a shift brief is allowed to mention."""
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


def template_brief(facts: dict[str, Any]) -> str:
    """Deterministic, grounded brief used whenever Gemini is unavailable or rejected."""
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


async def build_brief(service: "PulseQueueService") -> dict[str, Any]:
    """Build a shift brief, trying a guardrail-checked Gemini draft when allowed."""
    service._brief_seq += 1
    trace_id = f"br-{service._brief_seq:04d}"
    snap = service.build_snapshot()
    facts = brief_facts(snap)
    template = template_brief(facts)
    base: dict[str, Any] = {
        "brief_id": trace_id, "facts": facts, "template": template, "prompt_version": BRIEF_PROMPT_VERSION,
        "generated_at": now_iso(), "latency_ms": None, "guardrail": {"checked": True, "passed": True, "violations": []},
        "degraded_reasons": [], "degraded": False,
    }
    gemini_down = bool(service.tracker.mode()["gemini"]["state"] == "unavailable" or service.rt.llm_force_down)
    if not service.rt.llm_allowed("live"):
        base.update(summary=template, source="template_local", degraded=gemini_down,
                    degraded_reasons=["gemini_unavailable"] if gemini_down else [])
        return base
    try:
        call = await service.gemini.generate_structured(
            system=BRIEF_SYSTEM_PROMPT, user=build_brief_user_prompt(facts), schema_cls=ShiftBriefOut,
            prompt_version=BRIEF_PROMPT_VERSION, temperature=0.1, max_output_tokens=240,
            trace_kind="shift_brief", trace_id=trace_id, tracer=service.tracer,
        )
        out: ShiftBriefOut = call.parsed
        gr = check_brief(out.summary, facts)
        # The template's own grounded numbers are allowed too (facts only, no free numbers)
        base["latency_ms"] = round(call.latency_ms, 1)
        if gr.passed:
            base.update(summary=gr.cleaned, source="gemini",
                        guardrail={"checked": True, "passed": True, "violations": [], "numbers_found": gr.numbers_found})
            service.tracer.record(kind="guardrail", trace_id=trace_id, status="accepted",
                                  data={"stage": "shift_brief", "prompt_version": BRIEF_PROMPT_VERSION})
        else:
            base.update(summary=template, source="template_guardrail_fallback", degraded=True,
                        degraded_reasons=["llm_output_rejected_by_guardrail"],
                        guardrail={"checked": True, "passed": False, "violations": gr.violations,
                                   "rejected_excerpt": gr.cleaned[:200], "numbers_found": gr.numbers_found})
            service.tracer.record(kind="guardrail", trace_id=trace_id, status="rejected",
                                  data={"stage": "shift_brief", "violations": gr.violations, "rejected_excerpt": gr.cleaned[:200]})
    except GeminiError as exc:
        base.update(summary=template, source="template_fallback", degraded=True,
                    degraded_reasons=["gemini_unavailable"],
                    error={"type": exc.error_type, "message": exc.message[:160]})
        service.tracer.record(kind="fallback", trace_id=trace_id, status="fallback",
                              data={"stage": "shift_brief", "error_type": exc.error_type, "used": "deterministic_template"})
    except Exception as exc:
        base.update(summary=template, source="template_fallback", degraded=True,
                    degraded_reasons=["gemini_unavailable"],
                    error={"type": type(exc).__name__, "message": str(exc)[:160]})
        service.tracer.record(kind="fallback", trace_id=trace_id, status="fallback",
                              data={"stage": "shift_brief", "error_type": type(exc).__name__, "used": "deterministic_template"})
    return base
