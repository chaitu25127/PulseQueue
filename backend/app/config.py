"""Application configuration. Only BASE_DIR-relative defaults; secrets come from env / .env."""
from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]

APP_NAME = "PulseQueue"
APP_VERSION = "1.0.0"
DISCLAIMER = (
    "Research prototype for synthetic data only. Not a medical device and not clinically "
    "validated. Decision support only — staff make the final decision; nothing here diagnoses."
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_timeout_ms: int = 15000  # google-genai requires >= 10 s when a deadline is set

    database_path: str = "data/pulsequeue.db"
    trace_file: str = "logs/traces.jsonl"
    demo_mode: bool = True
    log_level: str = "INFO"
    port: int = 8000

    # Optional Langfuse cloud tracing (local JSONL trace mirror always works without these)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    # "tfidf" (default): hybrid BM25 + TF-IDF vectors fused with RRF + KG boost (no torch needed).
    # "auto" / "sentence_transformers": try local dense all-MiniLM-L6-v2; on any failure fall back to
    # TF-IDF and report DEGRADED MODE explicitly.
    embedding_backend: str = "tfidf"
    sentence_model: str = "all-MiniLM-L6-v2"
    seed_on_start: bool = True
    simulator_default_real_seconds: float = 40.0
    simulator_default_featured_gemini: int = 2
    simulator_max_real_seconds: float = 300.0

    # Test / tooling helpers
    gemini_disabled: bool = Field(default=False)

    def db_file(self) -> Path:
        p = Path(self.database_path)
        return p if p.is_absolute() else BASE_DIR / p

    def data_file(self, *parts: str) -> Path:
        return BASE_DIR.joinpath("data", *parts)

    def traces_file(self) -> Path:
        p = Path(self.trace_file)
        return p if p.is_absolute() else BASE_DIR / p

    @property
    def artifacts_dir(self) -> Path:
        return Path(__file__).resolve().parent / "ml" / "artifacts"

    @property
    def frontend_dir(self) -> Path:
        return BASE_DIR / "frontend"
