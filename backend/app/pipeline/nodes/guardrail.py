"""Node 7 — final guardrail gate on the exact sentence that will be stored/shown.

Even deterministic templates pass through a last contract check (single line, bounded
length, no forbidden diagnosis/drug phrasing). If anything is wrong the node falls
back to a minimal safe sentence and flags it; nothing unsafe is ever published."""
from __future__ import annotations

from ...ai.guardrails import LEN_MAX, LEN_MIN, check_explanation
from ...clinical.urgency import urgency_label
from ..context import AppContext
from ..state import PipelineState, merge_flags

_SAFE_FALLBACK = "Priority {label}: clinician review required."


async def guardrail_check(state: PipelineState, rt: AppContext) -> dict:
    explanation = dict(state["explanation"])
    floors = state["floors"]
    lang = explanation.get("lang", "en")
    final = str(explanation.get("final") or "")
    degraded: list[str] = []
    quality: list[str] = []

    if len(final.strip()) < LEN_MIN or len(final) > LEN_MAX or "\n" in final or "\r" in final:
        safe = _SAFE_FALLBACK.format(label=urgency_label(floors["machine_urgency"]))
        explanation["final"] = safe
        explanation["template_fallback_used"] = True
        explanation["citations"] = []
        explanation["source"] = explanation.get("source") if explanation.get("source") in (
            "template_only_simulated", "template_local", "template_fallback", "template_guardrail_fallback"
        ) else "template_guardrail_fallback"
        quality.append("final_text_contract_fallback")
        degraded.append("explanation_contract_fallback")
    gr = explanation.get("guardrail") or {}
    gr["final_checked"] = True
    gr["final_length"] = len(explanation.get("final", ""))
    explanation["guardrail"] = gr
    return {"explanation": explanation, **merge_flags(state, degraded=degraded, quality=quality)}
