"""Health, model card, mode toggle and trace-tail endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel

from ..config import APP_NAME, APP_VERSION
from ..db import now_iso
from ..service import PIPELINE_NODES

router = APIRouter(tags=["system"])


class GeminiOutageIn(BaseModel):
    down: bool


@router.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@router.get("/api/health")
async def health(request: Request) -> dict:
    service = request.app.state.service
    counts = service.db.counts()
    return {
        "status": "ok",
        "app": APP_NAME,
        "version": APP_VERSION,
        "time": now_iso(),
        "database": {"ok": counts["patients"] >= 0, "file": service.db.path.name, "counts": counts},
        "model": {
            "loaded": service.predictor is not None,
            "version": service.predictor.model_version if service.predictor else None,
            "error": service.predictor_error,
        },
        "retriever": service.retriever.stats() if service.retriever else {"error": service.retriever_error},
        "mode": service.tracker.mode(),
        "llm_force_down": bool(service.rt.llm_force_down),
        "surge": service.simulator.state(),
        "seeding": service.seeding(),
        "demo_mode": bool(service.settings.demo_mode),
        "pipeline": {"engine": "LangGraph StateGraph", "nodes": PIPELINE_NODES},
    }


@router.get("/api/model-card")
async def model_card(request: Request) -> dict:
    service = request.app.state.service
    return service.get_model_card()


@router.post("/api/system/gemini-outage")
async def gemini_outage(request: Request, payload: GeminiOutageIn) -> dict:
    """Demo toggle: force Gemini down (or restore) to show the fail-safe degraded mode."""
    service = request.app.state.service
    return await service.set_gemini_outage(payload.down)


@router.get("/api/traces")
async def traces(request: Request, limit: int = Query(50, ge=1, le=500)) -> dict:
    service = request.app.state.service
    return {"entries": service.tracer.tail(limit), "file": str(service.settings.trace_file)}
