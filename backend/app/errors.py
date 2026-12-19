"""Service-layer error with an HTTP status and a stable machine-readable code."""
from __future__ import annotations

from typing import Any


class ServiceError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)
        self.details = details

    def to_detail(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if isinstance(self.details, dict):
            out.update(self.details)
        elif self.details is not None:
            out["details"] = self.details
        return out
