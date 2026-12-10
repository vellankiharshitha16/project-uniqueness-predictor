"""Tests for Google Gemini integration, error handling, 13-section validation, and end-to-end persistence."""

import asyncio
import json
import logging
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.research.providers import ProviderFetchResult, RawPublicationRecord
from app.schemas.analysis import GeminiEvaluationSchema
from app.services.gemini_service import GeminiService, _classify_gemini_error


def _valid_gemini_payload() -> dict:
    return {
        "executive_summary": "The proposed system shows moderate lexical overlap with local agricultural telemetry records and relevant external IoT irrigation studies.",
        "project_idea_understanding": "It integrates low-power soil moisture sensing with predictive scheduling for precision agriculture.",
        "overall_originality_assessment": "Measured similarity indicates partial domain overlap; novelty hinges on hardware energy efficiency and field validation.",
        "local_dataset_similarity_findings": "Compared against local reference projects, highest TF-IDF overlap appears around sensor telemetry terminology.",
        "semantic_similarity_findings": "Semantic embeddings detected conceptual alignment with agricultural monitoring projects even where terminology varied.",
        "related_research_publications": "OpenAlex returned related precision irrigation works (e.g., DOI 10.1000/agri1) supporting literature positioning.",
        "research_gap_analysis": "Retrieved studies focus on greenhouse deployments while outdoor arid-soil calibration remains underexplored in the local corpus.",
        "potentially_novel_aspects": "Combining ultra-low-power wake scheduling with localized evapotranspiration modeling.",
        "strengths_of_proposed_project": [
            "Clear hardware-software integration scope",
            "Addresses measurable water-conservation constraints",
        ],
        "weaknesses_and_limitations": [
            "Local corpus coverage is limited to stored reference entries",
            "Field calibration variance across soil types is not yet detailed",
        ],
        "recommendations_for_improving_uniqueness": [
            "Benchmark against OpenAlex irrigation scheduling baselines",
            "Specify multi-soil calibration metrics in the evaluation plan",
        ],
        "suggested_future_enhancements": [
            "Add multi-season field validation trials",
            "Publish anonymized sensor benchmark logs",
        ],
        "final_conclusion": "The proposal is technically grounded and can differentiate cleanly by formalizing outdoor sensor calibration benchmarks.",
    }


@pytest.mark.anyio
async def test_gemini_missing_api_key_handled_honestly(tmp_path: Path):
    settings = Settings(
        DATABASE_PATH=str(tmp_path / "g1.db"),
        MODEL_DIR=str(tmp_path / "m1"),
        GEMINI_API_KEY=None,
        GEMINI_MODEL="gemini-3.8-flash",
    )
    service = GeminiService(settings)

    conn = await service.verify_connection(force_refresh=True)
    assert conn["configured"] is False
    assert conn["connected"] is False
    assert conn["status"] == "not_configured"

    res = await service.generate_report("Test Title", "Test abstract text.", {"measured_scores": {}})
    assert res.available is False
    assert res.status == "not_configured"
    assert res.report is None


@pytest.mark.anyio
async def test_gemini_invalid_key_timeout_and_invalid_json_responses(tmp_path: Path):
    settings = Settings(
        DATABASE_PATH=str(tmp_path / "g2.db"),
        MODEL_DIR=str(tmp_path / "m2"),
        GEMINI_API_KEY="fake-invalid-key-for-test",
        GEMINI_MODEL="gemini-3.8-flash",
        GEMINI_TIMEOUT_SEC=0.2,
    )
    service = GeminiService(settings)

    # 1. Invalid API key
    service._call_generate_sync = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        RuntimeError("401 API_KEY_INVALID: API key not valid")
    )
    bad_key_res = await service.generate_report("Title", "Abstract text here.", {})
    assert bad_key_res.available is False
    assert bad_key_res.status == "invalid_api_key"
    assert "fake-invalid-key-for-test" not in bad_key_res.message

    # 2. Timeout
    def _slow_call(*_args, **_kwargs):
        time.sleep(0.5)
        return "{}"

    service._call_generate_sync = _slow_call
    timeout_res = await service.generate_report("Title", "Abstract text here.", {})
    assert timeout_res.available is False
    assert timeout_res.status == "timeout"

    # 3. Malformed / incomplete JSON response
    service._call_generate_sync = lambda *_args, **_kwargs: '{"executive_summary": "short"}'
    invalid_res = await service.generate_report("Title", "Abstract text here.", {})
    assert invalid_res.available is False
    assert invalid_res.status == "invalid_response"

    # 4. Valid 13-section JSON response
    service._call_generate_sync = lambda *_args, **_kwargs: json.dumps(_valid_gemini_payload())
    ok_res = await service.generate_report("Title", "Abstract text here.", {})
    assert ok_res.available is True
    assert ok_res.status == "success"
    assert ok_res.report is not None
    assert len(ok_res.report.strengths_of_proposed_project) == 2
    assert ok_res.report.final_conclusion.startswith("The proposal")


def test_end_to_end_12_step_analysis_persistence_and_frontend_contract(tmp_path: Path):
    settings = Settings(
        APP_ENV="test",
        DATABASE_PATH=str(tmp_path / "e2e.db"),
        MODEL_DIR=str(tmp_path / "m_e2e"),
        AUTO_SEED_STARTER_DATA=False,
        SEMANTIC_ENABLED=False,
        EXTERNAL_RESEARCH_ENABLED=True,
        GEMINI_API_KEY="mocked-test-key",
        GEMINI_MODEL="gemini-3.8-flash",
    )
    app = create_app(custom_settings=settings)
    container = app.state.container

    # Mock Gemini generation and external research providers (no live network / quota usage)
    container.gemini_service._call_generate_sync = lambda *_args, **_kwargs: json.dumps(_valid_gemini_payload())

    async def _mock_research(query: str = "", **_kwargs):
        return [
            ProviderFetchResult(
                provider="OpenAlex",
                status="success",
                message="Retrieved 1 work.",
                records=[
                    RawPublicationRecord(
                        provider_id="W555",
                        source_provider="OpenAlex",
                        title="Precision Soil Moisture Irrigation Networks",
                        abstract="Wireless capacitive sensors optimize irrigation scheduling.",
                        authors=["E. Agri"],
                        publication_year=2024,
                        doi="10.1000/agri1",
                        url="https://example.org/w555",
                        provider_rank=1,
                    )
                ],
            ),
            ProviderFetchResult(provider="Crossref", status="empty", message="No Crossref items."),
            ProviderFetchResult(provider="arXiv", status="timeout", message="arXiv timed out."),
        ]

    container.research_service.search_all = _mock_research

    with TestClient(app) as client:
        # Add unlabeled local reference record (no supervised training required!)
        client.post(
            "/api/dataset/records",
            json={
                "project_id": "AG-10",
                "project_title": "Smart Agricultural Soil Sensor Node",
                "project_abstract": "Low-power soil moisture telemetry controls drip irrigation valves on small farms.",
            },
        )

        analyze_res = client.post(
            "/api/analyze",
            json={
                "project_title": "Solar Drip Irrigation Telemetry Using Soil Sensors",
                "project_abstract": "Autonomous solar soil moisture sensors optimize agricultural drip irrigation scheduling across arid farms.",
                "include_semantic": False,
                "include_external_research": True,
                "include_gemini": True,
            },
        )
        assert analyze_res.status_code == 200
        body = analyze_res.json()
        assert body["analysis_mode"] == "hybrid_gemini"
        assert body["classification"] is None
        assert body["gemini_evaluation"]["available"] is True
        assert body["gemini_evaluation"]["report"]["executive_summary"].startswith("The proposed system")
        assert len(body["external_publications"]) == 1
        statuses = {s["component"]: s["status"] for s in body["methodology_statuses"]}
        assert statuses["Google Gemini"] == "used"
        assert statuses["OpenAlex"] == "success"
        assert statuses["arXiv"] == "timeout"

        # Verify report persisted in SQLite and retrievable from history
        hist_detail = client.get(f"/api/history/{body['analysis_id']}")
        assert hist_detail.status_code == 200
        assert hist_detail.json()["gemini_evaluation"]["available"] is True

        # Verify frontend HTML contains required Gemini report, dashboard, and dataset controls
        html = client.get("/").text
        assert "res-gemini-report-body" in html
        assert "dashboard-status-grid" in html
        assert "btn-export-dataset" in html
        assert "edit-record-modal" in html


# ---------------------------------------------------------------------------
# Resilience: retries, model fallback, cooldown, time budget, honest status
# ---------------------------------------------------------------------------

PRIMARY = "gemini-3.8-flash"
FALLBACK_1 = "gemini-3.5-flash"
FALLBACK_2 = "gemini-3.5-flash-lite"
FAKE_KEY = "fake-resilience-key-123456"


class _FakeAPIError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(f"{code} {message}")
        self.code = code


def _overloaded() -> _FakeAPIError:
    return _FakeAPIError(503, "UNAVAILABLE. This model is currently experiencing high demand.")


def _resilience_settings(tmp_path: Path, **overrides) -> Settings:
    values = dict(
        DATABASE_PATH=str(tmp_path / "gr.db"),
        MODEL_DIR=str(tmp_path / "mr"),
        GEMINI_API_KEY=FAKE_KEY,
        GEMINI_MODEL=PRIMARY,
        GEMINI_FALLBACK_MODELS=f"{FALLBACK_1},{FALLBACK_2}",
        GEMINI_TIMEOUT_SEC=2.0,
        GEMINI_TOTAL_TIMEOUT_SEC=10.0,
        GEMINI_MAX_RETRIES_PER_MODEL=1,
        GEMINI_RETRY_BASE_DELAY_SEC=0.0,
        GEMINI_RETRY_MAX_DELAY_SEC=0.0,
        GEMINI_MODEL_COOLDOWN_SEC=300.0,
    )
    values.update(overrides)
    return Settings(**values)


class _ScriptedGemini:
    """Replacement for GeminiService._call_generate_sync with per-model scripted behaviour."""

    def __init__(self, behaviours: dict):
        self.behaviours = {k: (list(v) if isinstance(v, list) else [v]) for k, v in behaviours.items()}
        self.calls: list = []

    def __call__(self, prompt, response_schema=None, max_output_tokens=None, model=None, timeout_sec=None):
        self.calls.append(model)
        queue = self.behaviours.get(model, ["ok"])
        action = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(action, Exception):
            raise action
        if action == "ok":
            return json.dumps(_valid_gemini_payload())
        return action


@pytest.mark.anyio
async def test_gemini_retries_overloaded_model_then_succeeds(tmp_path: Path):
    service = GeminiService(_resilience_settings(tmp_path))
    service._call_generate_sync = _ScriptedGemini({PRIMARY: [_overloaded(), "ok"]})

    res = await service.generate_report("Title", "Abstract text here.", {})

    assert res.available is True
    assert res.status == "success"
    assert res.model == PRIMARY
    assert res.attempts == 2
    assert res.fallback_used is False
    assert service._call_generate_sync.calls == [PRIMARY, PRIMARY]


@pytest.mark.anyio
async def test_gemini_falls_back_when_primary_overloaded_and_cools_it_down(tmp_path: Path, caplog):
    service = GeminiService(_resilience_settings(tmp_path))
    scripted = _ScriptedGemini({PRIMARY: _overloaded()})
    service._call_generate_sync = scripted

    with caplog.at_level(logging.DEBUG):
        res = await service.generate_report("Title", "Abstract text here.", {})

    assert res.available is True
    assert res.model == FALLBACK_1
    assert res.fallback_used is True
    assert res.attempted_models == [PRIMARY, FALLBACK_1]
    assert scripted.calls == [PRIMARY, PRIMARY, FALLBACK_1]
    assert "overloaded" in res.message
    assert len(res.report.strengths_of_proposed_project) == 2
    assert FAKE_KEY not in res.model_dump_json()
    assert FAKE_KEY not in caplog.text

    # Overloaded primary is tried last while cooling down, so the next report goes straight to the fallback.
    scripted.calls.clear()
    second = await service.generate_report("Title", "Abstract text here.", {})
    assert second.available is True
    assert second.model == FALLBACK_1
    assert scripted.calls == [FALLBACK_1]


@pytest.mark.anyio
async def test_gemini_all_models_overloaded_returns_clear_status(tmp_path: Path):
    service = GeminiService(_resilience_settings(tmp_path))
    service._call_generate_sync = _ScriptedGemini(
        {PRIMARY: _overloaded(), FALLBACK_1: _overloaded(), FALLBACK_2: _overloaded()}
    )

    res = await service.generate_report("Title", "Abstract text here.", {})

    assert res.available is False
    assert res.status == "overloaded"
    assert res.report is None
    assert res.attempted_models == [PRIMARY, FALLBACK_1, FALLBACK_2]
    assert res.attempts == 6
    assert "All configured Gemini models failed" in res.message


@pytest.mark.anyio
async def test_gemini_model_not_found_skips_to_fallback_without_retry(tmp_path: Path):
    service = GeminiService(_resilience_settings(tmp_path))
    scripted = _ScriptedGemini({PRIMARY: _FakeAPIError(404, "NOT_FOUND model is not found")})
    service._call_generate_sync = scripted

    res = await service.generate_report("Title", "Abstract text here.", {})

    assert res.available is True
    assert res.model == FALLBACK_1
    assert scripted.calls.count(PRIMARY) == 1


@pytest.mark.anyio
async def test_gemini_invalid_key_stops_without_trying_fallbacks(tmp_path: Path):
    service = GeminiService(_resilience_settings(tmp_path))
    scripted = _ScriptedGemini({PRIMARY: _FakeAPIError(401, "API_KEY_INVALID")})
    service._call_generate_sync = scripted

    res = await service.generate_report("Title", "Abstract text here.", {})

    assert res.available is False
    assert res.status == "invalid_api_key"
    assert scripted.calls == [PRIMARY]


@pytest.mark.anyio
async def test_gemini_total_time_budget_is_enforced(tmp_path: Path):
    service = GeminiService(_resilience_settings(tmp_path, GEMINI_TIMEOUT_SEC=0.3, GEMINI_TOTAL_TIMEOUT_SEC=0.5))

    def _hanging_call(*_args, **_kwargs):
        time.sleep(1.0)
        return json.dumps(_valid_gemini_payload())

    service._call_generate_sync = _hanging_call
    t0 = time.perf_counter()
    res = await service.generate_report("Title", "Abstract text here.", {})
    elapsed = time.perf_counter() - t0

    assert res.available is False
    assert res.status == "timeout"
    assert elapsed < 0.9
    assert len(res.attempted_models) <= 2


def test_gemini_error_classification_covers_overload_and_server_errors():
    assert _classify_gemini_error(_overloaded())[0] == "overloaded"
    assert _classify_gemini_error(RuntimeError("503 UNAVAILABLE"))[0] == "overloaded"
    assert _classify_gemini_error(_FakeAPIError(429, "RESOURCE_EXHAUSTED"))[0] == "quota_exceeded"
    assert _classify_gemini_error(_FakeAPIError(404, "NOT_FOUND"))[0] == "model_not_found"
    assert _classify_gemini_error(_FakeAPIError(500, "INTERNAL"))[0] == "server_error"
    assert _classify_gemini_error(_FakeAPIError(401, "UNAUTHENTICATED"))[0] == "invalid_api_key"
    assert _classify_gemini_error(asyncio.TimeoutError())[0] == "timeout"


@pytest.mark.anyio
async def test_gemini_status_reflects_real_generation_outcomes(tmp_path: Path):
    service = GeminiService(_resilience_settings(tmp_path))

    initial = await service.verify_connection()
    assert initial["connected"] is False
    assert initial["status"] == "not_verified"
    assert initial["fallback_models"] == [FALLBACK_1, FALLBACK_2]

    service._call_generate_sync = _ScriptedGemini(
        {PRIMARY: _overloaded(), FALLBACK_1: _overloaded(), FALLBACK_2: _overloaded()}
    )
    await service.generate_report("Title", "Abstract text here.", {})
    after_failure = await service.verify_connection()
    assert after_failure["connected"] is False
    assert after_failure["status"] == "overloaded"
    assert after_failure["check_type"] == "report generation"

    service._model_cooldowns.clear()
    service._call_generate_sync = _ScriptedGemini({PRIMARY: "OK"})
    live = await service.verify_connection(force_refresh=True)
    assert live["connected"] is True
    assert live["status"] == "connected"
    assert live["check_type"] == "live generation check"
    assert live["active_model"] == PRIMARY


def test_gemini_status_endpoint_makes_no_api_call_by_default(tmp_path: Path):
    settings = _resilience_settings(tmp_path, APP_ENV="test", AUTO_SEED_STARTER_DATA=False, SEMANTIC_ENABLED=False)
    app = create_app(custom_settings=settings)
    container = app.state.container

    def _must_not_call(*_args, **_kwargs):
        raise AssertionError("Gemini API must not be called without verify=true")

    container.gemini_service._call_generate_sync = _must_not_call

    with TestClient(app) as client:
        res = client.get("/api/gemini/status")
        assert res.status_code == 200
        assert res.json()["status"] == "not_verified"
        assert res.json()["connected"] is False
        assert FAKE_KEY not in res.text

        container.gemini_service._call_generate_sync = _ScriptedGemini({PRIMARY: "OK"})
        verified = client.get("/api/gemini/status?verify=true")
        assert verified.json()["connected"] is True
        assert FAKE_KEY not in verified.text


def test_legacy_stored_gemini_evaluation_still_loads():
    legacy = GeminiEvaluationSchema(
        available=False, status="error", model="gemini-3.8-flash", message="Gemini API error (ServerError)."
    )
    assert legacy.attempted_models == []
    assert legacy.fallback_used is False
