"""Node 4 — ML scoring + clinical rules: NEWS2, qSOFA, critical vitals, trend,
and deterministic safety floors. Model suggestion is preserved separately from
the machine urgency (after floors) so the audit trail shows any raises."""
from __future__ import annotations

from ...clinical import rules as R
from ...clinical.urgency import urgency_label
from ..context import AppContext
from ..state import PipelineState, merge_flags


def _rule_proxy_level(clinical: dict, red_flags: list[str]) -> int:
    """Last-resort ML substitute if the model artifact cannot be loaded/run.
    Uses the NEWS2-only baseline logic (floors still applied afterwards)."""
    total = (clinical.get("news2") or {}).get("total")
    q = (clinical.get("qsofa") or {}).get("score")
    if total is None:
        level = 4
    elif total >= 9:
        level = 1
    elif total >= 7:
        level = 2
    elif total >= 5:
        level = 3
    elif total >= 2:
        level = 4
    else:
        level = 5
    if len(red_flags) >= 2:
        level = 1
    elif len(red_flags) == 1 or (q is not None and q >= 2):
        level = min(level, 2)
    return int(level)


async def score_risk(state: PipelineState, rt: AppContext) -> dict:
    vitals = state["validation"]["clean_vitals"]
    ext = state["extraction"]
    clinical = R.build_clinical_context(vitals)
    prev_reading = state.get("prev_reading")
    prev_score = state.get("prev_score")
    trend = None
    prev_machine = None
    if prev_reading is not None and prev_score is not None:
        prev_payload = prev_score.get("payload") or {}
        prev_news2 = (((prev_payload.get("clinical") or {}).get("news2")) or {}).get("total")
        prev_machine = prev_score.get("machine_urgency")
        if prev_machine is not None:
            prev_machine = int(prev_machine)
        trend = R.compute_trend(
            dict(prev_reading.get("vitals") or {}), vitals, prev_news2,
            clinical["news2"]["total"], prev_machine,
        )

    degraded: list[str] = []
    quality: list[str] = []
    prediction = None
    try:
        if rt.predictor is None:
            raise RuntimeError("urgency model not loaded")
        prediction = rt.predictor.predict(state["features"])
    except Exception as exc:  # fail-safe: deterministic proxy + floors + visible degraded flag
        level = _rule_proxy_level(clinical, list(ext.get("red_flags") or []))
        prediction = {
            "probs": {}, "raw_level": level, "ml_level": level,
            "expected_level": float(level), "probability_next_more_urgent": 0.0,
            "uncertainty": 1.0, "top_factors": [], "model_version": "fallback-rules",
            "policy": {}, "ml_level_label": urgency_label(level),
            "fallback_error": f"{type(exc).__name__}: {str(exc)[:140]}",
        }
        quality.append("ml_unavailable_fallback_to_rules")
        degraded.append("ml_unavailable")

    floors = R.apply_safety_floors(
        int(prediction["ml_level"]),
        red_flags=list(ext.get("red_flags") or []),
        clinical=clinical,
        trend=trend,
        previous_machine_urgency=prev_machine,
    )
    if trend and trend.get("deteriorating"):
        quality.append("deterioration_trend_detected")
    return {
        "clinical": clinical, "prediction": prediction, "trend": trend, "floors": floors,
        **merge_flags(state, degraded=degraded, quality=quality),
    }
