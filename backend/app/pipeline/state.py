"""LangGraph pipeline state + shared helpers."""
from __future__ import annotations

from typing import Any, TypedDict


class PipelineState(TypedDict, total=False):
    # inputs
    trace_id: str
    llm_mode: str              # "live" | "template_only"
    is_new_reading: bool
    patient: dict
    reading: dict
    prev_reading: dict | None
    prev_score: dict | None
    # flags accumulated through the graph
    degraded_reasons: list[str]
    quality_flags: list[str]
    # node outputs
    halt: bool
    validation: dict
    extraction: dict
    features: dict
    prediction: dict
    clinical: dict
    trend: dict | None
    floors: dict
    evidence: list
    retrieval: dict
    explanation: dict
    alert: dict | None
    payload: dict
    published: dict


def merge_flags(state: dict, *, degraded: Any = (), quality: Any = ()) -> dict:
    """Return merged, de-duplicated flag lists (nodes overwrite the state lists)."""
    d = list(state.get("degraded_reasons") or [])
    q = list(state.get("quality_flags") or [])
    for x in degraded:
        if x and x not in d:
            d.append(x)
    for x in quality:
        if x and x not in q:
            q.append(x)
    return {"degraded_reasons": d, "quality_flags": q}


INITIAL_OPTIONAL_KEYS = (
    "validation", "extraction", "features", "prediction", "clinical", "trend", "floors",
    "retrieval", "explanation", "alert", "payload", "published",
)


def build_initial_state(
    *,
    trace_id: str,
    llm_mode: str,
    is_new_reading: bool,
    patient: dict,
    reading: dict,
    prev_reading: dict | None = None,
    prev_score: dict | None = None,
) -> PipelineState:
    """Complete state for every invocation.

    Every key is supplied each time so that the per-patient LangGraph checkpointer
    thread can never leak stale values from an earlier reading into a new score.
    """
    st: dict[str, Any] = {
        "trace_id": trace_id,
        "llm_mode": llm_mode,
        "is_new_reading": bool(is_new_reading),
        "patient": patient,
        "reading": reading,
        "prev_reading": prev_reading,
        "prev_score": prev_score,
        "degraded_reasons": [],
        "quality_flags": [],
        "halt": False,
        "evidence": [],
    }
    for k in INITIAL_OPTIONAL_KEYS:
        st[k] = None
    return st  # type: ignore[return-value]
