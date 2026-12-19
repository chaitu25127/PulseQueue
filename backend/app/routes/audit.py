"""Audit log + hash-chain verification endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query, Request

router = APIRouter(prefix="/api", tags=["audit"])


@router.get("/audit")
async def get_audit(
    request: Request,
    limit: int = Query(200, ge=1, le=1000),
    patient_id: Optional[str] = None,
    event_type: Optional[str] = None,
    after_id: Optional[int] = Query(None, ge=1),
    verify: bool = True,
) -> dict:
    service = request.app.state.service
    return service.get_audit(limit=limit, patient_id=patient_id, event_type=event_type, after_id=after_id, verify=verify)


@router.get("/audit/verify")
async def verify_audit(request: Request) -> dict:
    service = request.app.state.service
    return service.verify_audit()
