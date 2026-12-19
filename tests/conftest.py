"""Shared pytest fixtures for PulseQueue.

Every test app is started with Gemini disabled and TF-IDF retrieval so the whole
suite is deterministic, offline and free of network calls. Gemini success/failure
paths are exercised with an in-process fake client instead.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.app.config import Settings  # noqa: E402
from backend.app.main import create_app  # noqa: E402


def make_settings(tmp_path: Path, **overrides) -> Settings:
    """Offline, isolated settings. Explicit kwargs win over anything in .env."""
    values = dict(
        gemini_api_key="",
        gemini_disabled=True,
        embedding_backend="tfidf",
        seed_on_start=False,
        demo_mode=True,
        database_path=str(tmp_path / "test.db"),
        trace_file=str(tmp_path / "traces.jsonl"),
        simulator_default_real_seconds=2.0,
        simulator_default_featured_gemini=0,
    )
    values.update(overrides)
    return Settings(**values)


@pytest.fixture(scope="session")
def api_app(tmp_path_factory):
    """One session-scoped app for the API/WS integration flow (sequential state)."""
    tmp = tmp_path_factory.mktemp("pq_api")
    settings = make_settings(tmp)
    app = create_app(settings)
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client, app=app, service=app.state.service, settings=settings, tmp=tmp
        )


@pytest.fixture(scope="session")
def fake_app(tmp_path_factory):
    """Separate app used by pipeline tests that swap in a fake Gemini client."""
    tmp = tmp_path_factory.mktemp("pq_fake")
    settings = make_settings(tmp)
    app = create_app(settings)
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client, app=app, service=app.state.service, settings=settings, tmp=tmp
        )
