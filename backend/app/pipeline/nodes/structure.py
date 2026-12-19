"""Node 2 — complaint structuring: Gemini structured extraction cross-checked with
the local classifier, with deterministic fallback when Gemini is down.

The LLM only maps free text into a controlled vocabulary (category, red flags,
onset, history mentions, summary). It never scores, ranks or diagnoses."""
from __future__ import annotations

from ...ai import complaint_nlp
from ...ai.gemini_client import GeminiError
from ...ai.guardrails import check_extraction
from ...ai.prompts import INTAKE_PROMPT_VERSION, INTAKE_SYSTEM_PROMPT, build_intake_user_prompt
from ...ai.lexicon import normalize_text
from ...clinical import thresholds as T
from ...schemas import ComplaintExtraction
from ..context import AppContext
from ..state import PipelineState, merge_flags


async def structure_complaint(state: PipelineState, rt: AppContext) -> dict:
    patient = state["patient"]
    text = str(patient.get("complaint_text") or "")
    hint = str(patient.get("complaint_lang") or "auto")
    llm_mode = state.get("llm_mode", "live")
    trace_id = state.get("trace_id", "")
    pid = patient.get("patient_id")

    local = complaint_nlp.classify(text)
    local_d = local.to_dict()
    allowed = rt.llm_allowed(llm_mode)
    llm_info = {
        "allowed": allowed, "called": False, "ok": False, "error_type": None, "error": None,
        "latency_ms": None, "prompt_version": INTAKE_PROMPT_VERSION, "model": rt.gemini.model if rt.gemini else None,
        "guardrail_violations": [], "usage": {},
    }
    degraded: list[str] = []
    quality: list[str] = []
    gem = None

    if allowed:
        llm_info["called"] = True
        try:
            call = await rt.gemini.generate_structured(
                system=INTAKE_SYSTEM_PROMPT,
                user=build_intake_user_prompt(text, hint),
                schema_cls=ComplaintExtraction,
                prompt_version=INTAKE_PROMPT_VERSION,
                temperature=0.0,
                max_output_tokens=420,
                trace_kind="intake_extract",
                trace_id=trace_id,
                patient_id=pid,
                tracer=rt.tracer,
            )
            ext = call.parsed
            violations = check_extraction(ext)
            if violations:
                llm_info["error_type"] = "guardrail"
                llm_info["guardrail_violations"] = violations
                llm_info["latency_ms"] = round(call.latency_ms, 1)
                quality.append("llm_extraction_rejected_by_guardrail")
                degraded.append("llm_extraction_guardrail_fallback")
                rt.tracer.record(
                    kind="guardrail", trace_id=trace_id, patient_id=pid, status="rejected",
                    latency_ms=call.latency_ms,
                    data={"stage": "complaint_extraction", "violations": violations,
                          "prompt_version": INTAKE_PROMPT_VERSION},
                )
            else:
                llm_info["ok"] = True
                llm_info["latency_ms"] = round(call.latency_ms, 1)
                llm_info["usage"] = call.usage
                gem = ext
        except GeminiError as exc:
            llm_info["error_type"] = exc.error_type
            llm_info["error"] = exc.message[:180]
            degraded.append("gemini_unavailable")
        except Exception as exc:  # never let LLM failures break triage
            llm_info["error_type"] = type(exc).__name__
            llm_info["error"] = str(exc)[:180]
            degraded.append("gemini_unavailable")

    if gem is not None:
        category = gem.category
        cat_source = "gemini"
        agreement = bool(gem.category == local.category)
        if not agreement:
            quality.append("category_disagreement_gemini_vs_local")
            if local.confident:
                # Local lexicon classifier is confident on a known phrase
                category = local.category
                cat_source = "local_nlp_override"
        red_gem = list(gem.red_flags)
        red_local = list(local.red_flags)
        red_flags = list(dict.fromkeys(red_gem + red_local))
        if set(red_gem) != set(red_local):
            quality.append("red_flag_sets_differ")
        history_mentions = list(dict.fromkeys(gem.history_mentions))
        onset = gem.onset
        symptom_summary = " ".join(gem.symptom_summary.split())[:160]
        confidence = float(gem.confidence)
        if confidence < 0.5:
            quality.append("low_extraction_confidence")
    else:
        agreement = None
        red_local = list(local.red_flags)
        red_gem = []
        red_flags = list(red_local)
        # An unconfident local guess (e.g. negated symptoms confusing the char n-gram model)
        # is not trusted as the complaint category; it falls back to 'other' and is flagged
        # for confirmation. Deterministic red-flag extraction above is unaffected.
        if local.confident and local.category in T.COMPLAINT_CATEGORIES:
            category = local.category
        else:
            category = "other"
        cat_source = "local_nlp"
        history_mentions = []
        onset = "unknown"
        symptom_summary = " ".join(normalize_text(text).split())[:140]
        confidence = float(local.confidence)
        if not local.confident:
            quality.append("local_extraction_low_confidence")
        if llm_mode == "live" and not allowed and "gemini_unavailable" not in degraded:
            degraded.append("gemini_unavailable")

    known_history = list(patient.get("history") or [])
    extra_history = [h for h in history_mentions if h not in known_history]
    if extra_history:
        quality.append("history_mentions_added_from_text")
    history_used = list(dict.fromkeys(known_history + [h for h in history_mentions if h in T.HISTORY_FLAGS]))

    confirm = bool(
        (agreement is False) or ("low_extraction_confidence" in quality) or
        ("local_extraction_low_confidence" in quality) or bool(extra_history)
    )
    extraction = {
        "category": category,
        "category_label": T.HUMAN_LABELS.get(category, category),
        "category_source": cat_source,
        "red_flags": red_flags,
        "red_flags_gemini": red_gem,
        "red_flags_local": red_local,
        "red_flag_matches_local": local.red_flag_matches,
        "onset": onset,
        "history_mentions": history_mentions,
        "history_used": history_used,
        "symptom_summary": symptom_summary,
        "confidence": round(confidence, 3),
        "agreement": agreement,
        "confirm_with_patient": confirm,
        "local": local_d,
        "llm": llm_info,
    }
    return {"extraction": extraction, **merge_flags(state, degraded=degraded, quality=quality)}
