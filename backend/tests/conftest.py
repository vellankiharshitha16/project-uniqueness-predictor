"""Pytest fixtures providing isolated temporary SQLite databases and model directories."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.main import create_app


@pytest.fixture(autouse=True)
def _isolate_gemini_api_key(monkeypatch):
    """Keep tests offline: ignore any real GEMINI_API_KEY from the developer's .env file."""
    monkeypatch.setenv("GEMINI_API_KEY", "")


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        APP_ENV="test",
        DATABASE_PATH=str(tmp_path / "test_uniqueness.db"),
        MODEL_DIR=str(tmp_path / "models"),
        AUTO_SEED_STARTER_DATA=False,
        MIN_TRAINING_SAMPLES=8,
        MIN_SAMPLES_PER_CLASS=4,
        SEMANTIC_ENABLED=False,
        EXTERNAL_RESEARCH_ENABLED=False,
    )


@pytest.fixture()
def client(test_settings: Settings) -> TestClient:
    app = create_app(custom_settings=test_settings)
    with TestClient(app) as test_client:
        yield test_client
