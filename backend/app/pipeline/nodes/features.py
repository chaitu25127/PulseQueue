"""Node 3 — numeric feature vector for the calibrated urgency model."""
from __future__ import annotations

from ...ml.features import build_feature_dict
from ..context import AppContext
from ..state import PipelineState


async def build_features(state: PipelineState, rt: AppContext) -> dict:
    patient = state["patient"]
    vitals = state["validation"]["clean_vitals"]
    ext = state["extraction"]
    feats = build_feature_dict(
        age=int(patient["age"]),
        sex=str(patient["sex"]),
        vitals=vitals,
        history=list(ext.get("history_used") or []),
        complaint_category=str(ext["category"]),
        red_flags=list(ext.get("red_flags") or []),
    )
    return {"features": feats}
