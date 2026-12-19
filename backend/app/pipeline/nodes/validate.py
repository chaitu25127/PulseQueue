"""Node 1 — deterministic intake/reading validation (no LLM, no imputation)."""
from __future__ import annotations

from ...clinical import rules as R
from ..context import AppContext
from ..state import PipelineState


async def validate_intake(state: PipelineState, rt: AppContext) -> dict:
    patient = state["patient"]
    vitals = dict((state.get("reading") or {}).get("vitals") or {})
    data = {
        "age": patient.get("age"),
        "sex": patient.get("sex"),
        "complaint_text": patient.get("complaint_text"),
        "history": list(patient.get("history") or []),
        "vitals": vitals,
    }
    res = R.validate_intake(data, require_vitals=bool(state.get("is_new_reading")))
    if not res.get("ok"):
        return {"validation": {"ok": False, "errors": res.get("errors") or []}, "halt": True}
    return {
        "validation": {
            "ok": True, "errors": [],
            "missing_core": res["missing_core"], "missing_any": res["missing_any"],
            "completeness": res["completeness"], "clean_vitals": res["clean_vitals"],
        },
        "halt": False,
    }
