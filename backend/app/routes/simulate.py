"""Surge simulator, deterioration injector, demo reset and shift brief."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from ..db import now_iso

router = APIRouter(prefix="/api", tags=["simulate"])


class SurgeIn(BaseModel):
    real_seconds: Optional[float] = Field(None, ge=0.5, le=300, description="Compressed wall-clock duration for 60 simulated minutes")
    featured_gemini: Optional[int] = Field(None, ge=0, le=40, description="How many featured arrivals call live Gemini")


class DeteriorateIn(BaseModel):
    patient_id: Optional[str] = None


@router.post("/simulate/surge")
async def start_surge(request: Request, payload: Optional[SurgeIn] = None) -> dict:
    """Start the deterministic 40-patient / 60-simulated-minute surge on the same pipeline."""
    service = request.app.state.service
    payload = payload or SurgeIn()
    state = await service.simulator.start_surge(real_seconds=payload.real_seconds, featured_gemini=payload.featured_gemini)
    return {"surge": state, "queue_version": service.db.queue_version(), "server_time": now_iso()}


@router.post("/simulate/deteriorate")
async def inject_deterioration(request: Request, payload: Optional[DeteriorateIn] = None) -> dict:
    """Add a synthetic worsening reading to a patient (chosen automatically if omitted)."""
    service = request.app.state.service
    payload = payload or DeteriorateIn()
    return await service.inject_deterioration(payload.patient_id)


@router.post("/simulate/reset")
async def reset_demo(request: Request) -> dict:
    """Wipe synthetic demo data and reseed. Only available when DEMO_MODE=true."""
    service = request.app.state.service
    return await service.reset_demo()


@router.get("/simulate/surge")
async def surge_state(request: Request) -> dict:
    service = request.app.state.service
    return {"surge": service.simulator.state()}


@router.post("/brief")
async def shift_brief(request: Request) -> dict:
    """Grounded shift/surge brief from structured counts (Gemini draft guardrail-checked)."""
    service = request.app.state.service
    return await service.build_brief()
