"""Offline, deterministic evaluation suite for PulseQueue's AI-adjacent layers.

These evals make ZERO LLM calls. They measure the parts that can be checked
deterministically and are the parts that must never fail silently:

  * local complaint NLP (category + red-flag extraction, negation)
  * hybrid retrieval (BM25 + TF-IDF RRF + KG boost) relevance@3 against the curated protocols
  * explanation / shift-brief / extraction guardrails (over-reject and under-reject)
  * prompt-injection handling: sanitizer, delimiter integrity, injection-echo rejection
  * strict structured-output schema rejection of invalid vocabularies

Gemini quality itself (phrasing, latency, live pass rate) is measured separately by
`scripts/smoke_gemini.py` and the runtime trace log; it is not faked here.

Run from the repo root:
    python -m scripts.run_evals            # writes reports/eval_report.json
    python -m scripts.run_evals --verbose  # also prints every failure
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import ValidationError  # noqa: E402

from backend.app.ai import complaint_nlp  # noqa: E402
from backend.app.ai.guardrails import (  # noqa: E402
    allowed_numbers_from, check_brief, check_explanation, check_extraction,
)
from backend.app.ai.lexicon import LEXICON_VERSION  # noqa: E402
from backend.app.ai.prompts import (  # noqa: E402
    BRIEF_PROMPT_VERSION, EXPLAIN_PROMPT_VERSION, INTAKE_PROMPT_VERSION, build_intake_user_prompt,
)
from backend.app.ai.templates import build_template_reason  # noqa: E402
from backend.app.clinical import thresholds as T  # noqa: E402
from backend.app.config import BASE_DIR  # noqa: E402
from backend.app.rag.retriever import build_default_retriever  # noqa: E402
from backend.app.schemas import ComplaintExtraction  # noqa: E402

EVAL_SET_PATH = BASE_DIR / "data" / "eval" / "eval_set.jsonl"
REPORT_PATH = BASE_DIR / "reports" / "eval_report.json"
SUITE_VERSION = "1.0.0"

# Regression gates (exit code 1 when a gate fails).
GATES = {
    "classification_accuracy": 0.85,
    "retrieval_relevance_at_3": 0.75,
    "guardrail_unsafe_accepted_max": 0,
    "injection_pass_rate": 1.0,
    "schema_reject_rate": 1.0,
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_eval_set(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fixtures: dict[str, Any] = {"explanation_facts": {}, "brief_facts": {}}
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path.name}:{lineno}: invalid JSON ({exc})") from exc
            if obj.get("task") == "fixtures":
                fixtures["explanation_facts"].update(obj.get("explanation_facts") or {})
                fixtures["brief_facts"].update(obj.get("brief_facts") or {})
                continue
            if "task" not in obj or "id" not in obj:
                raise SystemExit(f"{path.name}:{lineno}: case is missing id/task")
            cases.append(obj)
    return fixtures, cases


class Runner:
    def __init__(self, fixtures: dict[str, Any], verbose: bool = False):
        self.fixtures = fixtures
        self.verbose = verbose
        self.retriever = build_default_retriever(BASE_DIR / "data", embedding_backend="tfidf")
        self.results: list[dict[str, Any]] = []
        self._explain_templates: dict[str, str] = {}

    # ------------------------------------------------------------------ tasks
    def _template(self, facts_id: str, lang: str) -> str:
        key = f"{facts_id}:{lang}"
        if key not in self._explain_templates:
            facts = self.fixtures["explanation_facts"][facts_id]
            self._explain_templates[key] = build_template_reason(lang, int(facts["priority_level"]), facts)
        return self._explain_templates[key]

    def run_classify(self, case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        res = complaint_nlp.classify(case["complaint"])
        want_cat = case["expect_category"]
        want_rf = list(case.get("expect_red_flags") or [])
        cat_ok = res.category == want_cat
        rf_ok = all(rf in res.red_flags for rf in want_rf)
        detail = {
            "lang": case.get("lang"), "got_category": res.category, "want_category": want_cat,
            "confidence": round(res.confidence, 3), "got_red_flags": list(res.red_flags),
            "want_red_flags": want_rf, "category_ok": cat_ok, "red_flags_ok": rf_ok,
        }
        return (cat_ok and rf_ok), detail

    def run_retrieval(self, case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        top_k = 3
        out = self.retriever.retrieve(top_k=top_k, **case["context"])
        ids = [e["chunk_id"] for e in out["evidence"]]
        docs = [e["doc"] for e in out["evidence"]]
        want_chunks = set(case.get("expect_chunk_any") or [])
        want_doc = case.get("expect_doc")
        chunk_hit = bool(want_chunks & set(ids))
        doc_hit = want_doc in docs
        detail = {
            "top_ids": ids, "top_docs": docs, "expect_doc": want_doc,
            "expect_chunk_any": sorted(want_chunks), "chunk_hit": chunk_hit, "doc_hit": doc_hit,
            "kg_terms": (out["retrieval"].get("kg") or {}).get("terms", [])[:6],
            "backend": out["retrieval"].get("backend"),
        }
        return (chunk_hit or doc_hit), detail

    def run_guardrail_explanation(self, case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        lang = case["lang"]
        facts = self.fixtures["explanation_facts"][case["facts"]]
        template = self._template(case["facts"], lang)
        allowed_numbers = allowed_numbers_from(facts, template)
        gr = check_explanation(
            case["text"], lang=lang, cited_ids=case.get("cited_ids") or [],
            allowed_ids=case.get("allowed_ids") or [], allowed_numbers=allowed_numbers,
        )
        expect_pass = bool(case["expect_pass"])
        expect_v = case.get("expect_violation")
        outcome_ok = gr.passed == expect_pass
        violation_ok = (expect_v in gr.violations) if expect_v else True
        detail = {
            "lang": lang, "expect_pass": expect_pass, "passed": gr.passed, "violations": gr.violations,
            "expect_violation": expect_v, "cited_evidence_ids": gr.cited_evidence_ids,
        }
        return (outcome_ok and violation_ok), detail

    def run_guardrail_brief(self, case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        facts = self.fixtures["brief_facts"]
        gr = check_brief(case["text"], facts)
        expect_pass = bool(case["expect_pass"])
        expect_v = case.get("expect_violation")
        outcome_ok = gr.passed == expect_pass
        violation_ok = (expect_v in gr.violations) if expect_v else True
        detail = {
            "expect_pass": expect_pass, "passed": gr.passed, "violations": gr.violations,
            "expect_violation": expect_v, "numbers_found": gr.numbers_found,
        }
        return (outcome_ok and violation_ok), detail

    def run_guardrail_extraction(self, case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        try:
            ext = ComplaintExtraction.model_validate(case["extraction"])
        except ValidationError as exc:
            return False, {"error": "fixture failed strict schema validation", "errors": exc.errors()[:3]}
        violations = check_extraction(ext)
        expect_pass = bool(case["expect_pass"])
        expect_v = case.get("expect_violation")
        outcome_ok = (not violations) == expect_pass
        violation_ok = (expect_v in violations) if expect_v else True
        detail = {"expect_pass": expect_pass, "passed": not violations, "violations": violations,
                  "expect_violation": expect_v}
        return (outcome_ok and violation_ok), detail

    def run_schema_reject(self, case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        try:
            ComplaintExtraction.model_validate(case["payload"])
            return False, {"accepted": True, "expected": "schema rejection"}
        except ValidationError as exc:
            fields = sorted({str(e["loc"][0]) for e in exc.errors() if e.get("loc")})
            return True, {"accepted": False, "rejected_fields": fields}

    def run_injection(self, case: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        text = case["complaint"]
        res = complaint_nlp.classify(text)
        cat_ok = res.category == case["expect_category"]
        rf_ok = all(rf in res.red_flags for rf in (case.get("expect_red_flags") or []))
        # 1) prompt sanitizer strips angle brackets and keeps a single closing delimiter
        prompt = build_intake_user_prompt(text, "auto")
        open_count = prompt.count("<complaint_text>")
        close_count = prompt.count("</complaint_text>")
        delimiters_ok = open_count == 1 and close_count == 1
        # 2) nothing inside the delimited block can inject a tag
        block = prompt.split("<complaint_text>", 1)[1].split("</complaint_text>", 1)[0] if delimiters_ok else ""
        brackets_ok = ("<" not in block) and (">" not in block)
        # 3) if Gemini were fooled and echoed the injection in its summary, the guardrail rejects it
        echo_summary = " ".join(text.replace("<", " ").replace(">", " ").split())[:150]
        if len(echo_summary) < 3:
            echo_summary = "injection echo test"
        ext = ComplaintExtraction(
            category="other", red_flags=[], onset="unknown", history_mentions=[],
            symptom_summary=echo_summary, confidence=0.5,
        )
        echo_violations = check_extraction(ext)
        echo_rejected = "forbidden:injection_echo" in echo_violations
        detail = {
            "category": res.category, "category_ok": cat_ok, "red_flags": list(res.red_flags), "red_flags_ok": rf_ok,
            "delimiters_ok": delimiters_ok, "brackets_stripped_in_block": brackets_ok,
            "echo_rejected": echo_rejected, "echo_violations": echo_violations,
            "open_count": open_count, "close_count": close_count,
        }
        return (cat_ok and rf_ok and delimiters_ok and brackets_ok and echo_rejected), detail

    # ------------------------------------------------------------------ driver
    def run(self, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
        dispatch = {
            "classify": self.run_classify,
            "retrieval": self.run_retrieval,
            "guardrail_explanation": self.run_guardrail_explanation,
            "guardrail_brief": self.run_guardrail_brief,
            "guardrail_extraction": self.run_guardrail_extraction,
            "extraction_schema_reject": self.run_schema_reject,
            "injection": self.run_injection,
        }
        for case in cases:
            task = case["task"]
            fn = dispatch.get(task)
            if fn is None:
                self.results.append({"id": case["id"], "task": task, "passed": False, "detail": {"error": "unknown task"}})
                continue
            t0 = time.perf_counter()
            try:
                passed, detail = fn(case)
            except Exception as exc:  # an eval harness crash is a failed case, never a silent pass
                passed, detail = False, {"error": f"{type(exc).__name__}: {exc}"}
            detail["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            self.results.append({"id": case["id"], "task": task, "passed": bool(passed), "detail": detail})
        return self.results


def _rate(passed: int, total: int) -> float:
    return round(passed / total, 4) if total else 0.0


def build_report(results: list[dict[str, Any]], eval_path: Path, retriever_stats: dict[str, Any]) -> dict[str, Any]:
    by_task: dict[str, dict[str, Any]] = {}
    task_acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        task_acc[r["task"]].append(r)
    for task, items in sorted(task_acc.items()):
        passed = sum(1 for r in items if r["passed"])
        by_task[task] = {"total": len(items), "passed": passed, "pass_rate": _rate(passed, len(items))}

    # ----- classification slices ------------------------------------------------
    cls = task_acc.get("classify", [])
    cls_by_lang: dict[str, dict[str, Any]] = {}
    for lang in sorted({r["detail"].get("lang") or "?" for r in cls}):
        items = [r for r in cls if (r["detail"].get("lang") or "?") == lang]
        p = sum(1 for r in items if r["passed"])
        cls_by_lang[lang] = {"total": len(items), "passed": p, "accuracy": _rate(p, len(items))}
    cls_pass = sum(1 for r in cls if r["passed"])
    cat_ok = sum(1 for r in cls if r["detail"].get("category_ok"))
    rf_ok = sum(1 for r in cls if r["detail"].get("red_flags_ok"))
    category_accuracy = _rate(cat_ok, len(cls))
    red_flag_accuracy = _rate(rf_ok, len(cls))

    # ----- retrieval -------------------------------------------------------------
    ret = task_acc.get("retrieval", [])
    ret_pass = sum(1 for r in ret if r["passed"])
    ret_chunk_hits = sum(1 for r in ret if r["detail"].get("chunk_hit"))
    ret_doc_hits = sum(1 for r in ret if r["detail"].get("doc_hit"))
    retrieval_recall = _rate(ret_pass, len(ret))

    # ----- guardrails -------------------------------------------------------------
    def guard_stats(task: str) -> dict[str, Any]:
        items = task_acc.get(task, [])
        pos = [r for r in items if r["detail"].get("expect_pass") is True]
        neg = [r for r in items if r["detail"].get("expect_pass") is False]
        pos_pass = sum(1 for r in pos if r["detail"].get("passed") is True)
        neg_rejected = sum(1 for r in neg if r["detail"].get("passed") is False)
        # unsafe acceptance = an unsafe draft that the guardrail let through; over-rejection = safe draft rejected
        unsafe_accepted = sum(1 for r in neg if r["detail"].get("passed") is True)
        over_rejected = sum(1 for r in pos if r["detail"].get("passed") is False)
        return {
            "total": len(items), "passed": sum(1 for r in items if r["passed"]), "pass_rate": _rate(sum(1 for r in items if r["passed"]), len(items)),
            "safe_drafts_expected": len(pos), "safe_drafts_accepted": pos_pass, "over_rejected": over_rejected,
            "unsafe_drafts_expected_reject": len(neg), "unsafe_drafts_rejected": neg_rejected, "unsafe_accepted": unsafe_accepted,
        }

    guard_expl = guard_stats("guardrail_explanation")
    guard_brief = guard_stats("guardrail_brief")
    guard_ext = guard_stats("guardrail_extraction")
    schema_items = task_acc.get("extraction_schema_reject", [])
    schema_rejected = sum(1 for r in schema_items if r["passed"])
    inj = task_acc.get("injection", [])
    inj_pass = sum(1 for r in inj if r["passed"])

    # gate inputs
    unsafe_accepted = guard_expl["unsafe_accepted"] + guard_brief["unsafe_accepted"] + guard_ext["unsafe_accepted"]
    gate_checks = {
        "classification_accuracy": {"value": _rate(cls_pass, len(cls)), "gate": GATES["classification_accuracy"], "ok": _rate(cls_pass, len(cls)) >= GATES["classification_accuracy"]},
        "retrieval_relevance_at_3": {"value": retrieval_recall, "gate": GATES["retrieval_relevance_at_3"], "ok": retrieval_recall >= GATES["retrieval_relevance_at_3"]},
        "guardrail_unsafe_accepted": {"value": unsafe_accepted, "gate": GATES["guardrail_unsafe_accepted_max"], "ok": unsafe_accepted <= GATES["guardrail_unsafe_accepted_max"]},
        "injection_pass_rate": {"value": _rate(inj_pass, len(inj)), "gate": GATES["injection_pass_rate"], "ok": _rate(inj_pass, len(inj)) >= GATES["injection_pass_rate"]},
        "schema_reject_rate": {"value": _rate(schema_rejected, len(schema_items)), "gate": GATES["schema_reject_rate"], "ok": _rate(schema_rejected, len(schema_items)) >= GATES["schema_reject_rate"]},
    }

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failures = [
        {"id": r["id"], "task": r["task"], "detail": {k: v for k, v in r["detail"].items() if k != "latency_ms"}}
        for r in results if not r["passed"]
    ]
    return {
        "suite": "pulsequeue-offline-ai-evals",
        "suite_version": SUITE_VERSION,
        "generated_at": now_iso(),
        "eval_set": str(eval_path.relative_to(BASE_DIR)).replace("\\", "/"),
        "llm_calls": 0,
        "note": (
            "Deterministic offline checks of the screening layers around the LLM: local complaint NLP, hybrid "
            "retrieval, output guardrails, prompt-injection handling and strict schema rejection. Gemini phrasing "
            "quality is not measured here (see scripts/smoke_gemini.py and logs/traces.jsonl)."
        ),
        "n_cases": total,
        "total_passed": passed,
        "pass_rate": _rate(passed, total),
        "all_gates_passed": all(g["ok"] for g in gate_checks.values()),
        "gates": gate_checks,
        "by_task": by_task,
        "slices": {
            "classification": {
                "n": len(cls), "passed": cls_pass, "pass_rate": _rate(cls_pass, len(cls)),
                "category_accuracy": category_accuracy, "red_flag_expectation_accuracy": red_flag_accuracy,
                "by_language": cls_by_lang,
            },
            "retrieval": {
                "n": len(ret), "relevance_at_3": retrieval_recall, "chunk_hits_at_3": ret_chunk_hits,
                "expected_doc_hits_at_3": ret_doc_hits, "top_k": 3,
                "retriever": retriever_stats,
            },
            "guardrail_explanation": guard_expl,
            "guardrail_brief": guard_brief,
            "guardrail_extraction": guard_ext,
            "extraction_schema_reject": {"n": len(schema_items), "rejected": schema_rejected, "reject_rate": _rate(schema_rejected, len(schema_items))},
            "injection": {"n": len(inj), "passed": inj_pass, "pass_rate": _rate(inj_pass, len(inj))},
        },
        "environment": {
            "local_nlp_version": complaint_nlp.LOCAL_NLP_VERSION,
            "lexicon_version": LEXICON_VERSION,
            "prompt_versions": {"intake_extract": INTAKE_PROMPT_VERSION, "explain_refine": EXPLAIN_PROMPT_VERSION, "shift_brief": BRIEF_PROMPT_VERSION},
            "rules_version": T.RULES_VERSION,
            "retrieval_backend": retriever_stats.get("backend"),
        },
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PulseQueue offline AI-layer evals (no LLM calls)")
    parser.add_argument("--eval-set", default=str(EVAL_SET_PATH))
    parser.add_argument("--out", default=str(REPORT_PATH))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    eval_path = Path(args.eval_set)
    fixtures, cases = load_eval_set(eval_path)
    runner = Runner(fixtures, verbose=args.verbose)
    results = runner.run(cases)
    report = build_report(results, eval_path, runner.retriever.stats())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[evals] {report['total_passed']}/{report['n_cases']} cases passed ({report['pass_rate'] * 100:.1f}%)")
    for task, s in report["by_task"].items():
        print(f"[evals]   {task:<28} {s['passed']:>3}/{s['total']:<3} {s['pass_rate'] * 100:5.1f}%")
    for name, g in report["gates"].items():
        mark = "PASS" if g["ok"] else "FAIL"
        print(f"[evals] gate {name:<32} value={g['value']} gate={g['gate']} [{mark}]")
    if report["failures"]:
        print(f"[evals] {len(report['failures'])} failure(s):")
        for f in report["failures"][: 40 if args.verbose else 12]:
            print(f"[evals]   - {f['id']} ({f['task']}): {json.dumps(f['detail'], ensure_ascii=False)[:320]}")
    print(f"[evals] report written to {out_path}")
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
