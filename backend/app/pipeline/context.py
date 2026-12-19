"""Shared runtime context handed to pipeline nodes and services."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..ai.gemini_client import GeminiClient
from ..config import Settings
from ..db import Database
from ..ml.predictor import UrgencyPredictor
from ..observability import HealthTracker, Tracer
from ..rag.retriever import HybridRetriever


@dataclass
class AppContext:
    settings: Settings
    db: Database
    predictor: Optional[UrgencyPredictor]
    retriever: Optional[HybridRetriever]
    gemini: GeminiClient
    tracker: HealthTracker
    tracer: Tracer
    extras: dict = field(default_factory=dict)

    def llm_allowed(self, llm_mode: str) -> bool:
        """True only when a live score is requested and Gemini is usable.
        Template-only (simulation bulk) never calls the LLM."""
        if llm_mode != "live":
            return False
        return bool(self.gemini is not None and self.gemini.available)
