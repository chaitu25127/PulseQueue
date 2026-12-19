"""One-shot Gemini connectivity + structured-output smoke test (never prints secrets).

Run from the repo root:
    python -m scripts.smoke_gemini
"""
from __future__ import annotations

import asyncio
import sys

from backend.app.ai.gemini_client import GeminiClient, GeminiError
from backend.app.ai.guardrails import allowed_numbers_from, check_brief, check_explanation, check_extraction
from backend.app.ai.prompts import (
    BRIEF_PROMPT_VERSION, BRIEF_SYSTEM_PROMPT, EXPLAIN_PROMPT_VERSION, EXPLAIN_SYSTEM_PROMPT,
    INTAKE_PROMPT_VERSION, INTAKE_SYSTEM_PROMPT, build_brief_user_prompt, build_explain_user_prompt,
    build_intake_user_prompt,
)
from backend.app.ai.templates import build_template_reason
from backend.app.config import Settings
from backend.app.observability import HealthTracker, Tracer
from backend.app.rag.retriever import build_default_retriever
from backend.app.schemas import ComplaintExtraction, ExplanationRefinement, ShiftBriefOut


async def main() -> int:
    settings = Settings()
    tracker = HealthTracker(
        gemini_enabled=bool(settings.gemini_api_key) and not settings.gemini_disabled,
        gemini_model=settings.gemini_model, embedding_backend=settings.embedding_backend,
    )
    client = GeminiClient(settings, tracker)
    tracer = Tracer(settings.traces_file())
    print(f"[smoke] model={settings.gemini_model} enabled={client.available} timeout_ms={settings.gemini_timeout_ms}")
    if not client.available:
        print("[smoke] Gemini is not configured/enabled. Set GEMINI_API_KEY in .env")
        return 2
    ok = 0

    # 1) structured intake extraction -------------------------------------------------
    complaint = "Sir, severe chest pain since 40 minutes, heavy pressure in chest and sweating, pain spreading to left arm. History of BP."
    try:
        call = await client.generate_structured(
            system=INTAKE_SYSTEM_PROMPT, user=build_intake_user_prompt(complaint, "en"),
            schema_cls=ComplaintExtraction, prompt_version=INTAKE_PROMPT_VERSION, temperature=0.0,
            max_output_tokens=420, trace_kind="intake_extract", trace_id="smoke-intake", tracer=tracer,
        )
        ext: ComplaintExtraction = call.parsed
        violations = check_extraction(ext)
        print(f"[smoke] intake ok latency={call.latency_ms:.0f}ms usage={call.usage} -> {ext.model_dump()} violations={violations}")
        ok += 0 if violations else 1
    except GeminiError as exc:
        print(f"[smoke] intake FAILED type={exc.error_type} msg={exc.message[:200]}")

    # 2) grounded explanation refinement ------------------------------------------------
    retriever = build_default_retriever(settings.data_file(), embedding_backend="tfidf")
    ret = retriever.retrieve(top_k=3, complaint_category="chest_pain", red_flags=["chest_pain"], news2_total=8, news2_band="high", qsofa_score=2)
    facts = {
        "priority_level": 2, "priority_label": "Emergent", "model_suggested_label": "Emergent",
        "red_flag_labels": ["chest pain"], "critical_labels": ["low SpO2 93%"], "news2_total": 8, "news2_band": "high",
        "qsofa_score": 2, "missing_core_labels": [], "trend_summary": None, "deteriorating": False,
        "top_factor_labels": ["NEWS2 total", "SpO2"], "complaint_category": "chest pain", "age": 64, "sex": "male",
    }
    template = build_template_reason("en", 2, facts)
    allowed_numbers = allowed_numbers_from(facts, template)
    allowed_ids = [e["id"] for e in ret["evidence"]]
    try:
        call = await client.generate_structured(
            system=EXPLAIN_SYSTEM_PROMPT, user=build_explain_user_prompt("en", facts, template, ret["evidence"]),
            schema_cls=ExplanationRefinement, prompt_version=EXPLAIN_PROMPT_VERSION, temperature=0.1,
            max_output_tokens=240, trace_kind="explain_refine", trace_id="smoke-explain", tracer=tracer,
        )
        ref: ExplanationRefinement = call.parsed
        gr = check_explanation(ref.reason, lang="en", cited_ids=ref.cited_evidence_ids, allowed_ids=allowed_ids, allowed_numbers=allowed_numbers)
        print(f"[smoke] explain ok latency={call.latency_ms:.0f}ms -> {ref.reason!r} cited={ref.cited_evidence_ids} passed={gr.passed} violations={gr.violations}")
        ok += 1 if gr.passed else 0
    except GeminiError as exc:
        print(f"[smoke] explain FAILED type={exc.error_type} msg={exc.message[:200]}")

    # 3) shift brief ---------------------------------------------------------------------
    brief_facts = {
        "queue_total": 12, "priority_labels": {"P1": "Immediate", "P2": "Emergent"},
        "by_priority": {"P1": 2, "P2": 3, "P3": 4, "P4": 2, "P5": 1},
        "priority_sums": {"immediate_or_emergent": 5, "urgent_or_higher": 9, "standard_or_low": 3},
        "with_worsening_trend": 2, "staff_overrides_active": 1, "with_core_vitals_missing": 3, "synthetic_patients_only": True,
    }
    try:
        call = await client.generate_structured(
            system=BRIEF_SYSTEM_PROMPT, user=build_brief_user_prompt(brief_facts), schema_cls=ShiftBriefOut,
            prompt_version=BRIEF_PROMPT_VERSION, temperature=0.1, max_output_tokens=240,
            trace_kind="shift_brief", trace_id="smoke-brief", tracer=tracer,
        )
        out: ShiftBriefOut = call.parsed
        gr = check_brief(out.summary, brief_facts)
        print(f"[smoke] brief ok latency={call.latency_ms:.0f}ms -> {out.summary!r} passed={gr.passed} violations={gr.violations}")
        ok += 1 if gr.passed else 0
    except GeminiError as exc:
        print(f"[smoke] brief FAILED type={exc.error_type} msg={exc.message[:200]}")

    print(f"[smoke] passed {ok}/3 checks; health={tracker.mode()['gemini']}")
    return 0 if ok == 3 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
