"""PulseQueue — AI Triage Co-Pilot (research prototype).

FastAPI application: REST API + WebSocket live board + static frontend.
Run locally:
    uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import APP_NAME, APP_VERSION, DISCLAIMER, Settings
from .db import now_iso
from .errors import ServiceError
from .routes import audit as audit_routes
from .routes import overrides as override_routes
from .routes import patients as patient_routes
from .routes import queue as queue_routes
from .routes import simulate as simulate_routes
from .routes import system as system_routes
from .service import PulseQueueService

log = logging.getLogger("pulsequeue.main")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    level = getattr(logging, str(settings.log_level).upper(), logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = PulseQueueService(settings)
        app.state.service = service
        app.state.settings = settings
        log.info("%s %s starting (demo_mode=%s, model=%s, gemini_available=%s)",
                 APP_NAME, APP_VERSION, settings.demo_mode,
                 service.predictor.model_version if service.predictor else "FALLBACK",
                 service.gemini.available)
        try:
            await service.startup()
            yield
        finally:
            await service.shutdown()

    app = FastAPI(
        title=f"{APP_NAME} — AI Triage Co-Pilot (research prototype)",
        version=APP_VERSION,
        description=DISCLAIMER,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )

    # ------------------------------------------------------------------ errors
    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.to_detail()})

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors: list[dict[str, str]] = []
        for e in exc.errors():
            loc = [str(x) for x in e.get("loc", []) if x not in ("body", "query", "path")]
            field = ".".join(loc) if loc else "request"
            errors.append({"field": field, "message": str(e.get("msg", "Invalid value"))})
        return JSONResponse(
            status_code=422,
            content={"detail": {
                "code": "validation_failed",
                "message": "Request validation failed. Nothing was stored.",
                "errors": errors,
            }},
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": {"code": "internal_error",
                                "message": "Unexpected server error. The action was not completed; nothing was silently applied."}},
        )

    # ------------------------------------------------------------------ REST
    app.include_router(patient_routes.router)
    app.include_router(queue_routes.router)
    app.include_router(override_routes.router)
    app.include_router(audit_routes.router)
    app.include_router(simulate_routes.router)
    app.include_router(system_routes.router)

    # ------------------------------------------------------------------ WebSocket
    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        service: PulseQueueService = app.state.service
        await service.manager.connect(websocket)
        try:
            # reconnect-safe: always start with a complete, versioned snapshot
            await websocket.send_json(service.build_snapshot())
            while True:
                text = await websocket.receive_text()
                if text == "ping":
                    await websocket.send_json({"type": "pong", "server_time": now_iso()})
                elif text == "refresh":
                    await websocket.send_json(service.build_snapshot())
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            service.manager.disconnect(websocket)

    # ------------------------------------------------------------------ static frontend
    if settings.frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(settings.frontend_dir), html=True), name="frontend")
    else:  # pragma: no cover - frontend is shipped with the repo
        @app.get("/")
        async def root() -> dict[str, Any]:
            return {"app": APP_NAME, "version": APP_VERSION, "message": "Frontend assets not found.", "disclaimer": DISCLAIMER}

    return app


app = create_app()
