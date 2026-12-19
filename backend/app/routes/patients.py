"""Patient intake, re-score readings and detail endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas import IntakeIn, ReadingIn

router = APIRouter(prefix="/api", tags=["patients"])


@router.post("/patients", status_code=201)
async def create_patient(request: Request, payload: IntakeIn) -> dict:
    """Register a (possibly partial) intake and return its first score.

    Plausibility is checked deterministically first: impossible values are rejected
    with 422 and NOTHING is stored. Missing values are accepted and surfaced as
    missing-data flags + safety floors.
    """
    service = request.app.state.service
    return await service.create_intake(payload)


@router.post("/patients/{patient_id}/readings")
async def add_reading(request: Request, patient_id: str, payload: ReadingIn) -> dict:
    """Record a new reading for an existing patient, re-score, and return the
    explicit 'what changed' alert (if any)."""
    service = request.app.state.service
    return await service.add_reading_input(patient_id, payload)


@router.get("/patients/{patient_id}")
async def get_patient(request: Request, patient_id: str) -> dict:
    service = request.app.state.service
    return service.get_patient_detail(patient_id)
