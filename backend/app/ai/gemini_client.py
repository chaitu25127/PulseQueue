"""Thin google-genai wrapper: structured JSON output, bounded timeout, single retry
for fast transient errors, usage/latency tracking, and safe error sanitisation.

The LLM is never asked to rank patients. If Gemini fails in any way, callers
fall back to deterministic/local paths and mark degraded mode explicitly.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Type

from pydantic import BaseModel, ValidationError

from ..config import Settings
from ..observability import HealthTracker, Tracer


class GeminiError(Exception):
    def __init__(self, message: str, error_type: str = "error"):
        super().__init__(message)
        self.message = message
        self.error_type = error_type


@dataclass
class GeminiCall:
    parsed: BaseModel
    latency_ms: float
    model: str
    prompt_version: str
    usage: dict[str, Any] = field(default_factory=dict)


def _extract_usage(resp: Any) -> dict[str, Any]:
    um = getattr(resp, "usage_metadata", None)
    if um is None:
        return {}
    out = {}
    for attr, key in (
        ("prompt_token_count", "input_tokens"),
        ("candidates_token_count", "output_tokens"),
        ("total_token_count", "total_tokens"),
    ):
        val = getattr(um, attr, None)
        if isinstance(val, (int, float)):
            out[key] = int(val)
    return out


def _classify_error(exc: Exception) -> dict[str, Any]:
    status: Optional[int] = None
    for attr in ("code", "status_code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            status = val
            break
    msg = str(exc)
    if status is None:
        m = re.search(r"\b(4\d\d|5\d\d)\b", msg)
        if m:
            status = int(m.group(1))
    first_line = " ".join(msg.split())[:180]
    upper = msg.upper()
    retryable = (
        status in (429, 500, 502, 503, 504)
        or "DEADLINE_EXCEEDED" in upper
        or "DEADLINE EXCEEDED" in upper
        or ("UNAVAILABLE" in upper and "503" in upper)
    )
    return {"status": status, "type": type(exc).__name__, "message": first_line, "retryable": bool(retryable)}


class GeminiClient:
    def __init__(self, settings: Settings, tracker: HealthTracker | None = None):
        self.model = settings.gemini_model
        self.timeout_ms = int(settings.gemini_timeout_ms)
        self.tracker = tracker
        self.enabled = bool(settings.gemini_api_key) and not settings.gemini_disabled
        self._types = None
        self._client = None
        if self.enabled:
            try:
                from google import genai
                from google.genai import types

                self._types = types
                self._client = genai.Client(
                    api_key=settings.gemini_api_key,
                    http_options=types.HttpOptions(timeout=self.timeout_ms),
                )
            except Exception as exc:  # pragma: no cover - import/config issue
                self.enabled = False
                if self.tracker:
                    self.tracker.gemini_failure("init_error", str(exc))

    @property
    def available(self) -> bool:
        return bool(self.enabled and self._client is not None)

    async def generate_structured(
        self,
        *,
        system: str,
        user: str,
        schema_cls: Type[BaseModel],
        prompt_version: str,
        temperature: float = 0.0,
        max_output_tokens: int = 500,
        trace_kind: str = "gemini",
        trace_id: str | None = None,
        patient_id: str | None = None,
        tracer: Tracer | None = None,
        track_failure: bool = True,
    ) -> GeminiCall:
        """Return validated structured output or raise GeminiError. Never returns raw unsafe text."""
        if not self.available:
            raise GeminiError("Gemini API key not configured", "not_configured")

        attempts = 2  # one retry only for fast transient errors (429/5xx)
        last_info: dict[str, Any] = {"type": "error", "message": "unknown error", "retryable": False}
        last_latency = 0.0
        for attempt in range(attempts):
            t0 = time.perf_counter()
            try:
                resp = await self._client.aio.models.generate_content(
                    model=self.model,
                    contents=user,
                    config=self._types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                    ),
                )
                latency = (time.perf_counter() - t0) * 1000.0
                last_latency = latency
                text = getattr(resp, "text", None)
                if not text:
                    raise GeminiError("Empty response from Gemini", "empty_response")
                try:
                    data = json.loads(text)
                    parsed = schema_cls.model_validate(data)
                except (json.JSONDecodeError, ValidationError) as exc:
                    raise GeminiError(f"Schema validation failed: {type(exc).__name__}", "invalid_schema") from exc

                usage = _extract_usage(resp)
                if self.tracker:
                    self.tracker.gemini_success(latency)
                if tracer:
                    tracer.record(
                        kind=trace_kind, trace_id=trace_id or "", patient_id=patient_id, status="ok",
                        latency_ms=latency,
                        data={"prompt_version": prompt_version, "model": self.model, "usage": usage, "attempt": attempt + 1},
                    )
                return GeminiCall(parsed=parsed, latency_ms=latency, model=self.model, prompt_version=prompt_version, usage=usage)
            except GeminiError as exc:
                latency = (time.perf_counter() - t0) * 1000.0
                last_latency = latency
                last_info = {"type": exc.error_type, "message": exc.message[:180], "retryable": False}
                break
            except Exception as exc:
                latency = (time.perf_counter() - t0) * 1000.0
                last_latency = latency
                last_info = _classify_error(exc)
                if last_info["retryable"] and attempt < attempts - 1:
                    await asyncio.sleep(0.25)
                    continue
                break

        if self.tracker and track_failure:
            self.tracker.gemini_failure(last_info["type"], last_info["message"])
        if tracer:
            tracer.record(
                kind=trace_kind, trace_id=trace_id or "", patient_id=patient_id, status="error",
                latency_ms=last_latency,
                data={"prompt_version": prompt_version, "model": self.model, "error_type": last_info["type"], "error": last_info["message"]},
            )
        raise GeminiError(last_info["message"], last_info["type"])
