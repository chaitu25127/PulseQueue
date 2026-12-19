"""Staff override endpoints. No LLM is involved; reasons are mandatory and the
override is appended to the immutable override + audit logs."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Request

from ..schemas import OverrideClearIn, OverrideIn

router = APIRouter(prefix="/api", tags=["overrides"])


@router.post("/patients/{patient_id}/override")
async def override_patient(request: Request, patient_id: str, payload: OverrideIn) -> dict:
    service = request.app.state.service
    return await service.record_override(patient_id, payload)


@router.post("/patients/{patient_id}/override/clear")
async def clear_override(request: Request, patient_id: str, payload: Optional[OverrideClearIn] = None) -> dict:
    service = request.app.state.service
    return await service.clear_override(patient_id, payload)
