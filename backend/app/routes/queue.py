"""Ordered queue snapshot endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api", tags=["queue"])


@router.get("/queue")
async def get_queue(request: Request) -> dict:
    service = request.app.state.service
    return service.get_queue()
