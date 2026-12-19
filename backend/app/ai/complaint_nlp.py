"""Local complaint classifier (char n-gram TF-IDF + logistic regression) and
deterministic red-flag keyword extraction.

Runs as a parallel cross-check to Gemini extraction and as the offline fallback
when Gemini is unavailable. It never diagnoses; it only maps free text to the
controlled complaint taxonomy and red-flag vocabulary.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..clinical import thresholds as T
from .lexicon import (
    CATEGORY_PHRASES,
    NEGATION_PREFIXES,
    NEGATION_SUFFIXES,
    RED_FLAG_KEYWORDS,
    normalize_text,
)

LOCAL_NLP_VERSION = "complaint-nlp-1.0.0"
LOCAL_CONFIDENCE_THRESHOLD = 0.45

_ARTIFACT: Optional[dict[str, Any]] = None
_ARTIFACT_PATH: Optional[Path] = None
_LOAD_LOCK = threading.Lock()


@dataclass
class LocalComplaintResult:
    category: str
    confidence: float
    confident: bool
    red_flags: list[str] = field(default_factory=list)
    red_flag_matches: dict[str, str] = field(default_factory=dict)
    source: str = "local_nlp"
    classifier: str = "char_ngram_logreg"

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "confidence": round(float(self.confidence), 3),
            "confident": self.confident,
            "red_flags": list(self.red_flags),
            "red_flag_matches": dict(self.red_flag_matches),
            "source": self.source,
            "classifier": self.classifier,
        }


def default_artifact_path() -> Path:
    return Path(__file__).resolve().parent.parent / "ml" / "artifacts" / "complaint_nlp.joblib"


def load_artifact(path: Path | str | None = None) -> Optional[dict[str, Any]]:
    """Load (once) the trained complaint classifier artifact. Returns None if missing."""
    global _ARTIFACT, _ARTIFACT_PATH
    p = Path(path) if path else default_artifact_path()
    with _LOAD_LOCK:
        if _ARTIFACT is not None and _ARTIFACT_PATH == p:
            return _ARTIFACT
        if not p.exists():
            return None
        import joblib

        art = joblib.load(p)
        _ARTIFACT = art
        _ARTIFACT_PATH = p
        return art


def reset_artifact_cache() -> None:
    global _ARTIFACT, _ARTIFACT_PATH
    with _LOAD_LOCK:
        _ARTIFACT = None
        _ARTIFACT_PATH = None


def _is_negated(text: str, start: int, end: int) -> bool:
    pre = text[max(0, start - 22):start]
    for neg in NEGATION_PREFIXES:
        if pre.rstrip().endswith(neg.strip()) or pre.endswith(neg):
            return True
    post = text[end:end + 20]
    for neg in NEGATION_SUFFIXES:
        idx = post.find(neg)
        if 0 <= idx <= 14:
            return True
    return False


def extract_red_flags(text: str) -> dict[str, str]:
    """Return {red_flag_code: matched_phrase} for non-negated keyword hits."""
    norm = normalize_text(text)
    found: dict[str, str] = {}
    for code in T.RED_FLAGS:
        keywords = RED_FLAG_KEYWORDS.get(code, [])
        for kw in keywords:
            hay = norm if kw.isascii() else text.lower()
            needle = kw if kw.isascii() else kw
            pos = hay.find(needle)
            hit = False
            while pos != -1:
                end = pos + len(needle)
                # word-boundary friendliness for short ASCII keywords
                if kw.isascii() and len(kw) <= 6:
                    before_ok = pos == 0 or not hay[pos - 1].isalnum()
                    after_ok = end >= len(hay) or not hay[end].isalnum()
                    if not (before_ok and after_ok):
                        pos = hay.find(needle, pos + 1)
                        continue
                if not _is_negated(hay, pos, end):
                    hit = True
                    break
                pos = hay.find(needle, pos + 1)
            if hit:
                found[code] = kw
                break
    # deterministic order matching RED_FLAGS
    return {code: found[code] for code in T.RED_FLAGS if code in found}


def detect_language(text: str, hint: str = "auto") -> str:
    """Explanations are English-only; the helper stays so callers remain explicit."""
    return "en"


def _heuristic_classify(text: str) -> tuple[str, float]:
    """Last-resort classifier if the trained artifact is absent (lexicon keyword vote)."""
    norm = normalize_text(text)
    best, best_hits = "other", 0
    for category, groups in CATEGORY_PHRASES.items():
        hits = 0
        for phrases in groups.values():
            for ph in phrases:
                if ph.lower() in norm:
                    hits += 1
        if hits > best_hits:
            best, best_hits = category, hits
    return best, (0.55 if best_hits else 0.2)


def classify(text: str, artifact_path: Path | str | None = None) -> LocalComplaintResult:
    """Classify complaint text locally and extract red flags. Never raises on odd text."""
    clean = (text or "").strip()
    red = extract_red_flags(clean)
    if not clean:
        return LocalComplaintResult(
            category="other", confidence=0.0, confident=False, red_flags=list(red.keys()),
            red_flag_matches=red, classifier="empty_input",
        )
    art = load_artifact(artifact_path)
    if art is None:
        category, conf = _heuristic_classify(clean)
        return LocalComplaintResult(
            category=category, confidence=conf, confident=conf >= LOCAL_CONFIDENCE_THRESHOLD,
            red_flags=list(red.keys()), red_flag_matches=red, classifier="lexicon_heuristic",
        )
    try:
        vec = art["vectorizer"]
        clf = art["classifier"]
        labels = list(art["labels"])
        X = vec.transform([clean])
        proba = clf.predict_proba(X)[0]
        idx = int(proba.argmax())
        category = str(labels[idx])
        conf = float(proba[idx])
        if category not in T.COMPLAINT_CATEGORIES:
            category, conf = "other", 0.2
    except Exception:
        category, conf = _heuristic_classify(clean)
        return LocalComplaintResult(
            category=category, confidence=conf, confident=conf >= LOCAL_CONFIDENCE_THRESHOLD,
            red_flags=list(red.keys()), red_flag_matches=red, classifier="lexicon_heuristic",
        )
    return LocalComplaintResult(
        category=category,
        confidence=round(conf, 4),
        confident=conf >= LOCAL_CONFIDENCE_THRESHOLD,
        red_flags=list(red.keys()),
        red_flag_matches=red,
    )
