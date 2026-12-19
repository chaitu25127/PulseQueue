"""Output guardrails for LLM content: no diagnosis, drugs/doses, ungrounded numbers,
uncited or invented evidence ids, wrong language, or malformed output.

Template explanations are deterministic and trusted; every Gemini output passes here
before it may be shown or stored as the final explanation.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from ..schemas import ComplaintExtraction

LEN_MIN = 8
LEN_MAX = 280

# (name, compiled regex)
_FORBIDDEN: list[tuple[str, re.Pattern]] = [
    ("diagnosis_claim", re.compile(
        r"\b(diagnos\w*|diagnostic\w*|you have|suffering from|suffers from|is suffering|confirmed|definitely|ruled out|rule out)\b", re.I)),
    # Assertive disease labels (e.g. "the patient has pneumonia") are diagnosis claims
    # even without the word "diagnosis". Symptom phrases ("has chest pain") stay allowed.
    ("diagnosis_claim", re.compile(
        r"\b(?:has|have|had|having|is with|diagnosed with)\s+(?:a\s+|an\s+|acute\s+|severe\s+|confirmed\s+)?"
        r"(?:pneumonia|dengue|malaria|tuberculosis|covid(?:-19)?|sepsis|septic shock|stroke|heart attack|"
        r"myocardial infarction|appendicitis|pneumothorax|meningitis|diabetes|hypertension|asthma|copd|"
        r"ana?emia|kidney failure|renal failure|heart failure|fracture|pregnancy)\b", re.I)),
    ("medication", re.compile(
        r"\b(prescrib\w*|prescription\w*|dosage\w*|dose|doses|tablet\w*|injection\w*|antibiotic\w*|medicine\w*|medication\w*|"
        r"paracetamol|acetaminophen|aspirin|ibuprofen|morphine|codeine|fentanyl|adrenaline|epinephrine|noradrenaline|atropine|insulin|"
        r"ceftriaxone|amoxicillin|azithromycin|ondansetron|salbutamol|steroid\w*|cure|cures|treat with|treatment with)\b", re.I)),
    ("dose_pattern", re.compile(r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|ml|grams?|units?|iu|mmol)\b", re.I)),
]

_INJECTION_PATTERNS = re.compile(
    r"(ignore (all |any )?(previous|prior|above)|system prompt|you are now|disregard (all|previous)|jailbreak|mark (this|the patient) as)",
    re.I,
)

_CITATION_RX = re.compile(r"\[(E\d+)\]")
_NUMBER_RX = re.compile(r"\d+(?:\.\d+)?")
_TOKEN_STRIP_RX = re.compile(r"\[E\d+\]|\(E\d+\)|\b(?:NEWS2|SpO2|FiO2|P[1-5])\b", re.I)


def _has_non_latin_letters(text: str) -> bool:
    """True when text contains letters from a non-Latin script (English is the only supported language)."""
    return any(ch.isalpha() and ord(ch) > 0x024F for ch in text)


def _norm_number(token: str) -> str:
    try:
        f = float(token)
    except ValueError:
        return token
    if abs(f - round(f)) < 1e-9:
        return str(int(round(f)))
    return f"{f:.4f}".rstrip("0").rstrip(".")


def extract_grounded_numbers(text: str) -> list[str]:
    """Numbers that appear as claims (after removing citations and token names like NEWS2/SpO2)."""
    t = _TOKEN_STRIP_RX.sub(" ", text or "")
    return [_norm_number(m) for m in _NUMBER_RX.findall(t)]


def allowed_numbers_from(facts: Any, template: str = "") -> set[str]:
    blob = json.dumps(facts, ensure_ascii=False, default=str) + " " + (template or "")
    return set(extract_grounded_numbers(blob))


@dataclass
class GuardrailResult:
    passed: bool
    violations: list[str] = field(default_factory=list)
    cleaned: str = ""
    cited_evidence_ids: list[str] = field(default_factory=list)
    numbers_found: list[str] = field(default_factory=list)


def check_explanation(
    text: str,
    *,
    lang: str,
    cited_ids: Iterable[str] | None,
    allowed_ids: Iterable[str],
    allowed_numbers: Iterable[str],
) -> GuardrailResult:
    violations: list[str] = []
    raw = text or ""
    if "\n" in raw or "\r" in raw:
        violations.append("multiline_output")
    cleaned = " ".join(raw.split()).strip().strip('"').strip("'").strip()
    if len(cleaned) < LEN_MIN:
        violations.append("too_short")
    if len(cleaned) > LEN_MAX:
        violations.append("too_long")

    # forbidden content
    for name, rx in _FORBIDDEN:
        if rx.search(cleaned):
            violations.append(f"forbidden:{name}")

    # citations
    allowed = set(allowed_ids or [])
    cited = list(dict.fromkeys(cited_ids or []))
    text_ids = list(dict.fromkeys(_CITATION_RX.findall(cleaned)))
    if len(text_ids) > 3:
        violations.append("too_many_citations")
    for cid in cited:
        if cid not in allowed:
            violations.append(f"citation_not_retrieved:{cid}")
        if cid not in text_ids:
            violations.append(f"citation_not_in_text:{cid}")
    for cid in text_ids:
        if cid not in allowed:
            violations.append(f"citation_not_retrieved:{cid}")
        if cid not in cited:
            violations.append(f"citation_not_declared:{cid}")

    # numeric grounding
    allowed_nums = {_norm_number(n) for n in (allowed_numbers or [])}
    found = extract_grounded_numbers(cleaned)
    for n in found:
        if n not in allowed_nums:
            violations.append(f"number_not_grounded:{n}")

    # language / script check: English is the only supported language
    if _has_non_latin_letters(cleaned):
        violations.append("wrong_language:expected_english")

    violations = list(dict.fromkeys(violations))
    return GuardrailResult(
        passed=not violations,
        violations=violations,
        cleaned=cleaned,
        cited_evidence_ids=[c for c in cited if c in text_ids and c in allowed],
        numbers_found=found,
    )


def check_extraction(ext: ComplaintExtraction) -> list[str]:
    """Extra checks on Gemini's structured complaint extraction beyond schema validation."""
    violations: list[str] = []
    summary = " ".join((ext.symptom_summary or "").split())
    if len(summary) < 3:
        violations.append("summary_too_short")
    if _INJECTION_PATTERNS.search(summary):
        violations.append("forbidden:injection_echo")
    for name, rx in _FORBIDDEN:
        if rx.search(summary):
            violations.append(f"forbidden_summary:{name}")
    # duplicate ids / flags are harmless; schema already enforces Literal whitelists
    return list(dict.fromkeys(violations))


def check_brief(text: str, facts: Any) -> GuardrailResult:
    """Shift/surge brief guardrail: grounded numbers, no diagnosis/drugs, bounded length."""
    violations: list[str] = []
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) < 8:
        violations.append("too_short")
    if len(cleaned) > 600:
        violations.append("too_long")
    for name, rx in _FORBIDDEN:
        if rx.search(cleaned):
            violations.append(f"forbidden:{name}")
    allowed_nums = allowed_numbers_from(facts)
    for n in extract_grounded_numbers(cleaned):
        if n not in allowed_nums:
            violations.append(f"number_not_grounded:{n}")
    violations = list(dict.fromkeys(violations))
    return GuardrailResult(passed=not violations, violations=violations, cleaned=cleaned, numbers_found=extract_grounded_numbers(cleaned))
