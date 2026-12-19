"""Node 6 — explanation: deterministic template first, optional grounded Gemini
refinement checked by output guardrails. The template always exists; the LLM output
is never shown unless it passes every guardrail check."""
from __future__ import annotations

from ...ai import complaint_nlp
from ...ai.gemini_client import GeminiError
from ...ai.guardrails import allowed_numbers_from, check_explanation
from ...ai.prompts import (
    EXPLAIN_PROMPT_VERSION, EXPLAIN_SYSTEM_PROMPT, build_explain_user_prompt,
)
from ...ai.templates import build_template_reason
from ...clinical import thresholds as T
from ...clinical.urgency import urgency_label
from ...schemas import ExplanationRefinement
from ..context import AppContext
from ..state import PipelineState, merge_flags


def build_facts(
    *,
    urgency: int,
    age: int,
    sex: str,
    clinical: dict,
    ext: dict,
    trend: dict | None,
    prediction: dict,
    floors: dict,
) -> dict:
    news2 = clinical.get("news2") or {}
    qsofa = clinical.get("qsofa") or {}
    red_flags = list(ext.get("red_flags") or [])
    critical = list(clinical.get("critical_vitals") or [])
    missing_core = list(clinical.get("missing_core") or [])
    top_factors = list(prediction.get("top_factors") or [])
    deteriorating = bool(trend and trend.get("deteriorating"))
    return {
        "priority_level": int(urgency),
        "priority_label": urgency_label(urgency),
        "model_suggested_label": urgency_label(prediction.get("ml_level")),
        "red_flag_labels": [T.HUMAN_LABELS.get(r, r) for r in red_flags],
        "critical_labels": [str(c.get("label")) for c in critical],
        "news2_total": news2.get("total"),
        "news2_band": news2.get("band") if news2.get("total") is not None else None,
        "qsofa_score": qsofa.get("score"),
        "missing_core_labels": [T.VITAL_LABELS.get(m, m) for m in missing_core],
        "trend_summary": trend.get("change_summary") if deteriorating else None,
        "deteriorating": deteriorating,
        "top_factor_labels": [str(f.get("label")) for f in top_factors[:3] if f.get("label")],
        "complaint_category": ext.get("category_label"),
        "symptom_summary": ext.get("symptom_summary"),
        "age": int(age),
        "sex": str(sex),
        "floors_applied": [str(t.get("rule")) for t in (floors.get("applied") or [])],
    }


async def explain(state: PipelineState, rt: AppContext) -> dict:
    patient = state["patient"]
    ext = state["extraction"]
    clinical = state["clinical"]
    trend = state.get("trend")
    prediction = state["prediction"]
    floors = state["floors"]
    evidence = list(state.get("evidence") or [])
    urgency = int(floors["machine_urgency"])
    lang = complaint_nlp.detect_language(
        str(patient.get("complaint_text") or ""), str(patient.get("complaint_lang") or "auto")
    )
    facts = build_facts(
        urgency=urgency, age=int(patient["age"]), sex=str(patient["sex"]), clinical=clinical,
        ext=ext, trend=trend, prediction=prediction, floors=floors,
    )
    template = build_template_reason(lang, urgency, facts)
    llm_mode = state.get("llm_mode", "live")
    trace_id = state.get("trace_id", "")
    pid = patient.get("patient_id")

    explanation: dict = {
        "lang": lang, "template": template, "final": template,
        "source": "template_local", "citations": [],
        "guardrail": {"checked": True, "passed": True, "violations": [], "subject": "template", "final_checked": False},
        "prompt_version": EXPLAIN_PROMPT_VERSION, "latency_ms": None,
        "llm": {"allowed": False, "called": False, "ok": False, "error_type": None, "error": None},
    }
    degraded: list[str] = []
    quality: list[str] = []

    if llm_mode == "template_only":
        explanation["source"] = "template_only_simulated"
        return {"explanation": explanation, **merge_flags(state, degraded=degraded, quality=quality)}

    # Skip when Gemini was just seen failing (e.g. intake extraction already timed out):
    # the local template stands, degraded mode is flagged, and the next intake re-probes Gemini.
    if not rt.llm_allowed(llm_mode) or rt.tracker.mode()["gemini"]["state"] == "unavailable":
        explanation["source"] = "template_local"
        explanation["llm"]["blocked_reason"] = "gemini_unavailable" if rt.llm_allowed(llm_mode) else "not_allowed"
        degraded.append("gemini_unavailable")
        return {"explanation": explanation, **merge_flags(state, degraded=degraded, quality=quality)}

    explanation["llm"]["allowed"] = True
    if not evidence:
        explanation["source"] = "template_local"
        quality.append("explanation_no_evidence")
        return {"explanation": explanation, **merge_flags(state, degraded=degraded, quality=quality)}

    explanation["llm"]["called"] = True
    allowed_ids = [str(e["id"]) for e in evidence]
    allowed_numbers = allowed_numbers_from(facts, template)
    try:
        call = await rt.gemini.generate_structured(
            system=EXPLAIN_SYSTEM_PROMPT,
            user=build_explain_user_prompt(lang, facts, template, evidence),
            schema_cls=ExplanationRefinement,
            prompt_version=EXPLAIN_PROMPT_VERSION,
            temperature=0.1,
            max_output_tokens=240,
            trace_kind="explain_refine",
            trace_id=trace_id,
            patient_id=pid,
            tracer=rt.tracer,
        )
        ref: ExplanationRefinement = call.parsed
        explanation["latency_ms"] = round(call.latency_ms, 1)
        explanation["llm"]["ok"] = True
        gr = check_explanation(
            ref.reason, lang=lang, cited_ids=ref.cited_evidence_ids,
            allowed_ids=allowed_ids, allowed_numbers=allowed_numbers,
        )
        if gr.passed:
            explanation.update(
                final=gr.cleaned, source="gemini", citations=gr.cited_evidence_ids,
                guardrail={"checked": True, "passed": True, "violations": [], "subject": "gemini",
                           "numbers_found": gr.numbers_found, "final_checked": False},
            )
            rt.tracer.record(
                kind="guardrail", trace_id=trace_id, patient_id=pid, status="accepted", latency_ms=call.latency_ms,
                data={"stage": "explanation", "prompt_version": EXPLAIN_PROMPT_VERSION, "citations": gr.cited_evidence_ids},
            )
        else:
            explanation.update(
                final=template, source="template_guardrail_fallback", citations=[],
                guardrail={"checked": True, "passed": False, "violations": gr.violations, "subject": "gemini",
                           "rejected_excerpt": gr.cleaned[:200], "final_checked": False},
            )
            quality.append("explanation_guardrail_fallback")
            degraded.append("llm_output_rejected_by_guardrail")
            rt.tracer.record(
                kind="guardrail", trace_id=trace_id, patient_id=pid, status="rejected", latency_ms=call.latency_ms,
                data={"stage": "explanation", "violations": gr.violations, "rejected_excerpt": gr.cleaned[:200],
                      "prompt_version": EXPLAIN_PROMPT_VERSION},
            )
    except GeminiError as exc:
        explanation["source"] = "template_fallback"
        explanation["llm"].update(ok=False, error_type=exc.error_type, error=exc.message[:180])
        degraded.append("gemini_unavailable")
        rt.tracer.record(
            kind="fallback", trace_id=trace_id, patient_id=pid, status="fallback",
            data={"stage": "explanation", "error_type": exc.error_type, "used": "deterministic_template"},
        )
    except Exception as exc:
        explanation["source"] = "template_fallback"
        explanation["llm"].update(ok=False, error_type=type(exc).__name__, error=str(exc)[:180])
        degraded.append("gemini_unavailable")
        rt.tracer.record(
            kind="fallback", trace_id=trace_id, patient_id=pid, status="fallback",
            data={"stage": "explanation", "error_type": type(exc).__name__, "used": "deterministic_template"},
        )
    return {"explanation": explanation, **merge_flags(state, degraded=degraded, quality=quality)}
