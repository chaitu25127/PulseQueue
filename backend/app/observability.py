"""Observability: HealthTracker (degraded-mode state) and Tracer (local JSONL mirror).

Local JSONL tracing always works; Langfuse Cloud is optional and reported honestly
as not_configured when keys are absent. Tracing is best-effort and never breaks a
clinical workflow step. No raw secrets or real PII are written.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HealthTracker:
    """Tracks live dependency state to drive the explicit DEGRADED MODE banner."""

    def __init__(
        self,
        *,
        gemini_enabled: bool,
        gemini_model: str,
        embedding_backend: str,
        langfuse_configured: bool = False,
    ):
        self._lock = threading.Lock()
        self.gemini_model = gemini_model
        self.gemini_enabled = gemini_enabled
        self.embedding_backend = embedding_backend
        self.langfuse_configured = langfuse_configured
        self.gemini_state = "unknown" if gemini_enabled else "unavailable"
        self.last_gemini_error: Optional[str] = "Gemini API key not configured" if not gemini_enabled else None
        self.last_gemini_success_at: Optional[str] = None
        self.last_gemini_latency_ms: Optional[float] = None
        self.gemini_success_count = 0
        self.gemini_failure_count = 0

    def gemini_success(self, latency_ms: float) -> None:
        with self._lock:
            self.gemini_state = "ok"
            self.last_gemini_error = None
            self.last_gemini_latency_ms = round(float(latency_ms), 1)
            self.last_gemini_success_at = _now_iso()
            self.gemini_success_count += 1

    def gemini_restore(self) -> None:
        """Clear the demo force-outage state; the next live call decides availability."""
        with self._lock:
            if self.gemini_enabled:
                self.gemini_state = "ok"
                self.last_gemini_error = None
            else:
                self.gemini_state = "unavailable"

    def gemini_failure(self, error_type: str, message: str) -> None:
        with self._lock:
            self.gemini_state = "unavailable"
            self.last_gemini_error = f"{error_type}: {str(message)[:180]}"
            self.gemini_failure_count += 1

    def mode(self) -> dict[str, Any]:
        with self._lock:
            reasons: list[str] = []
            if self.gemini_state == "unavailable":
                reasons.append("gemini_unavailable")
            if self.embedding_backend == "tfidf_fallback":
                reasons.append("dense_embeddings_fallback")
            degraded = bool(reasons)
            parts: list[str] = []
            if "gemini_unavailable" in reasons:
                parts.append(
                    "Gemini is unavailable. Ranking uses the local ML model and clinical rules; "
                    "reasons use deterministic templates. Nothing is silently failed."
                )
            if "dense_embeddings_fallback" in reasons:
                parts.append(
                    "Dense embeddings unavailable; retrieval falls back to BM25 + TF-IDF vectors. "
                    "Ranking is unaffected."
                )
            banner = ("DEGRADED MODE — " + " ".join(parts)) if parts else None
            return {
                "degraded": degraded,
                "banner": banner,
                "reasons": reasons,
                "gemini": {
                    "enabled": self.gemini_enabled,
                    "state": self.gemini_state,
                    "model": self.gemini_model,
                    "last_error": self.last_gemini_error,
                    "last_success_at": self.last_gemini_success_at,
                    "last_latency_ms": self.last_gemini_latency_ms,
                    "success_count": self.gemini_success_count,
                    "failure_count": self.gemini_failure_count,
                },
                "embedding_backend": self.embedding_backend,
                "langfuse": "configured" if self.langfuse_configured else "not_configured",
            }


class Tracer:
    """Append-only local JSONL trace mirror (LLM calls, retrieval, guardrails, fallbacks)."""

    def __init__(self, log_path: Path | str):
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(
        self,
        *,
        kind: str,
        trace_id: str,
        patient_id: str | None = None,
        status: str = "ok",
        latency_ms: float | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        entry = {
            "ts": _now_iso(),
            "kind": kind,
            "trace_id": trace_id,
            "patient_id": patient_id,
            "status": status,
            "latency_ms": round(float(latency_ms), 1) if latency_ms is not None else None,
            "data": data or {},
        }
        try:
            line = json.dumps(entry, ensure_ascii=False, default=str)
            with self._lock:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except Exception:
            # tracing must never break clinical workflow
            pass

    def tail(self, limit: int = 50) -> list[dict]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()[-limit:]
            return [json.loads(line) for line in lines if line.strip()]
        except Exception:
            return []
