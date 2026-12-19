"""Node 5 — hybrid evidence retrieval (BM25 + TF-IDF/dense via RRF + KG boost)."""
from __future__ import annotations

from ..context import AppContext
from ..state import PipelineState, merge_flags


async def retrieve_evidence(state: PipelineState, rt: AppContext) -> dict:
    ext = state["extraction"]
    clinical = state["clinical"]
    trend = state.get("trend") or {}
    if rt.retriever is None:
        return {
            "evidence": [],
            "retrieval": {"error": "retriever_unavailable", "backend": "none", "degraded": False},
            **merge_flags(state, quality=["retriever_unavailable"]),
        }
    news2 = clinical.get("news2") or {}
    qsofa = clinical.get("qsofa") or {}
    try:
        res = rt.retriever.retrieve(
            top_k=3,
            complaint_category=ext["category"],
            red_flags=ext.get("red_flags") or [],
            history=ext.get("history_used") or [],
            missing_core=clinical.get("missing_core") or [],
            news2_total=news2.get("total"),
            news2_band=news2.get("band") if news2.get("total") is not None else None,
            qsofa_score=qsofa.get("score"),
            deteriorating=bool(trend.get("deteriorating")),
            trend_summary=trend.get("change_summary"),
        )
        degraded = ["dense_embeddings_fallback"] if (res.get("retrieval") or {}).get("degraded") else []
        return {"evidence": res["evidence"], "retrieval": res["retrieval"], **merge_flags(state, degraded=degraded)}
    except Exception as exc:  # retrieval is best-effort; template explanation still works
        return {
            "evidence": [],
            "retrieval": {"error": f"{type(exc).__name__}: {str(exc)[:160]}", "backend": "error", "degraded": False},
            **merge_flags(state, quality=["retrieval_failed"]),
        }
