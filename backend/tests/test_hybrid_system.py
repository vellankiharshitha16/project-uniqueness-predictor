"""Tests for semantic similarity, external scholarly providers, deduplication, hybrid ranking, and graceful degradation."""

from pathlib import Path
from typing import List
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.exceptions import ValidationAppError
from app.database.connection import DatabaseManager
from app.database.repository import ProjectRepository
from app.main import create_app
from app.ml.hybrid_ranking import HybridRankingEngine
from app.ml.semantic import SemanticSimilarityEngine
from app.ml.similarity import ReferenceRecordInput, SimilarityEngine
from app.research.normalizer import deduplicate_publications
from app.research.providers import (
    ArxivProvider,
    CrossrefProvider,
    ExternalResearchService,
    OpenAlexProvider,
    RawPublicationRecord,
    build_research_query,
    reconstruct_openalex_abstract,
)


class _DeterministicMockEncoder:
    """Lightweight deterministic encoder mapping domain concepts to orthogonal basis vectors."""

    def __init__(self) -> None:
        self.encode_calls = 0

    def encode(self, texts: List[str], **_kwargs) -> np.ndarray:
        self.encode_calls += 1
        vectors = []
        for text in texts:
            low = text.lower()
            vec = np.array([
                1.0 if any(k in low for k in ("water", "river", "aquatic", "hydrology", "potability")) else 0.05,
                1.0 if any(k in low for k in ("crop", "agriculture", "soil", "irrigation", "blight", "farm")) else 0.05,
                1.0 if any(k in low for k in ("radiograph", "clinical", "hospital", "medical", "oncology", "patient")) else 0.05,
                1.0 if any(k in low for k in ("blockchain", "solidity", "smart contract", "ledger")) else 0.05,
            ], dtype=np.float32)
            vec = vec / np.linalg.norm(vec)
            vectors.append(vec)
        return np.vstack(vectors)


def test_semantic_engine_embeddings_caching_and_invalid_input(tmp_path: Path):
    db = DatabaseManager(tmp_path / "sem.db")
    repo = ProjectRepository(db)
    engine = SemanticSimilarityEngine(
        model_name="mock-minilm",
        enabled=True,
        lazy_load=True,
    )
    mock_encoder = _DeterministicMockEncoder()
    engine._load_model_backend = lambda: mock_encoder

    assert engine.get_status(repo).state == "not_loaded"
    with pytest.raises(ValidationAppError):
        engine.encode_texts(["   "])

    refs = [
        ReferenceRecordInput(
            project_id="AG-1",
            project_title="Smart Soil Moisture Telemetry",
            project_abstract="Precision agriculture sensor network monitors soil irrigation schedules on farms.",
        ),
        ReferenceRecordInput(
            project_id="MED-1",
            project_title="Hospital Oncology Triage Assistant",
            project_abstract="Clinical language retrieval matches patient histories with oncology guidelines.",
        ),
    ]

    matches, score_map, available = engine.rank_local_references(
        query_title="Automated Farm Crop Blight Monitoring",
        query_abstract="Agricultural imaging tracks leaf blight and irrigation stress across rural crop fields.",
        references=refs,
        repository=repo,
        top_k=5,
    )

    assert available is True
    assert engine.get_status(repo).state == "ready"
    assert matches[0].project_id == "AG-1"
    assert score_map["AG-1"] > score_map["MED-1"]
    assert repo.count_cached_embeddings("mock-minilm") == 2

    # Second run should reuse SQLite cached reference embeddings without re-encoding references
    calls_after_first = mock_encoder.encode_calls
    engine.rank_local_references(
        query_title="Another Crop Soil Study",
        query_abstract="Evaluating farm soil moisture and crop yield.",
        references=refs,
        repository=repo,
        top_k=5,
    )
    # Only 1 encode call for the new query, 0 for cached references
    assert mock_encoder.encode_calls == calls_after_first + 1


def test_semantic_engine_unavailable_degrades_gracefully(tmp_path: Path):
    db = DatabaseManager(tmp_path / "sem_fail.db")
    repo = ProjectRepository(db)
    engine = SemanticSimilarityEngine(model_name="broken-model", enabled=True, lazy_load=True)

    def _boom():
        raise OSError("Model download blocked offline")

    engine._load_model_backend = _boom
    matches, scores, available = engine.rank_local_references(
        "Any Title",
        "Any abstract with enough words to process cleanly.",
        [ReferenceRecordInput("P1", "Sample Title", "Sample abstract text.")],
        repository=repo,
    )
    assert available is False
    assert matches == []
    assert scores == {}
    assert engine.get_status(repo).state == "unavailable"


def test_openalex_abstract_reconstruction_and_query_generation():
    inv = {"Solar": [0], "microgrid": [1], "battery": [2], "forecasting": [3]}
    assert reconstruct_openalex_abstract(inv) == "Solar microgrid battery forecasting"
    assert reconstruct_openalex_abstract(None) is None

    query = build_research_query(
        "Soil Moisture Telemetry for Precision Agriculture",
        "Distributed capacitive soil sensors optimize irrigation scheduling in arid agriculture.",
    )
    assert "soil" in query
    assert "agriculture" in query


@pytest.mark.anyio
async def test_external_providers_success_empty_timeout_ratelimit_and_invalid_responses():
    settings = Settings(EXTERNAL_RESEARCH_ENABLED=True, EXTERNAL_RESEARCH_TIMEOUT_SEC=2.0)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.openalex.org" in url:
            if "timeout" in url:
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W12345",
                            "doi": "https://doi.org/10.1000/xyz",
                            "title": "IoT Soil Irrigation Control",
                            "publication_year": 2024,
                            "publication_date": "2024-05-01",
                            "abstract_inverted_index": {"IoT": [0], "soil": [1], "irrigation": [2]},
                            "authorships": [{"author": {"display_name": "A. Researcher"}}],
                            "primary_location": {"landing_page_url": "https://example.org/oa"},
                        }
                    ]
                },
            )
        if "api.crossref.org" in url:
            if "ratelimit" in url:
                return httpx.Response(429, json={})
            return httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "DOI": "10.1000/XYZ",
                                "title": ["IoT Soil Irrigation Control"],
                                "abstract": "<jats:p>Sensor-driven irrigation scheduling.</jats:p>",
                                "author": [{"given": "Ada", "family": "Lovelace"}],
                                "published-print": {"date-parts": [[2024, 6]]},
                                "URL": "https://doi.org/10.1000/xyz",
                            }
                        ]
                    }
                },
            )
        if "export.arxiv.org" in url:
            if "badxml" in url:
                return httpx.Response(200, text="<feed><broken")
            if "emptyquery" in url:
                return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"></feed>')
            return httpx.Response(
                200,
                text="""<?xml version="1.0" encoding="UTF-8"?>
                <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
                  <entry>
                    <id>http://arxiv.org/abs/2401.00001v1</id>
                    <published>2024-01-01T00:00:00Z</published>
                    <title>Hydrological Forecasting with Graph Networks</title>
                    <summary>Predicting watershed runoff across environmental sensor networks.</summary>
                    <author><name>Jane Doe</name></author>
                    <arxiv:primary_category term="physics.geo-ph"/>
                  </entry>
                </feed>""",
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        oa_ok = await OpenAlexProvider(settings).search(client, "soil irrigation", 5)
        assert oa_ok.status == "success"
        assert oa_ok.records[0].abstract == "IoT soil irrigation"

        oa_timeout = await OpenAlexProvider(settings).search(client, "timeout", 5)
        assert oa_timeout.status == "timeout"

        cr_ok = await CrossrefProvider(settings).search(client, "soil irrigation", 5)
        assert cr_ok.status == "success"
        assert cr_ok.records[0].abstract == "Sensor-driven irrigation scheduling."

        cr_rate = await CrossrefProvider(settings).search(client, "ratelimit", 5)
        assert cr_rate.status == "rate_limited"

        ax_ok = await ArxivProvider(settings).search(client, "hydrological forecasting", 5)
        assert ax_ok.status == "success"
        assert ax_ok.records[0].metadata["primary_category"] == "physics.geo-ph"

        ax_empty = await ArxivProvider(settings).search(client, "emptyquery", 5)
        assert ax_empty.status == "empty"

        ax_bad = await ArxivProvider(settings).search(client, "badxml", 5)
        assert ax_bad.status == "error"


def test_deduplication_and_hybrid_ranking_score_normalization(tmp_path: Path):
    raw_pubs = [
        RawPublicationRecord(
            provider_id="W1",
            source_provider="OpenAlex",
            title="Smart Irrigation Scheduling in Arid Agriculture",
            abstract="Capacitive soil sensors optimize water irrigation.",
            doi="10.1000/agri1",
            url="https://openalex.org/W1",
            provider_rank=1,
        ),
        RawPublicationRecord(
            provider_id="10.1000/agri1",
            source_provider="Crossref",
            title="Smart Irrigation Scheduling in Arid Agriculture",
            abstract=None,
            authors=["A. Author"],
            publication_year=2024,
            doi="https://doi.org/10.1000/AGRI1",
            url="https://doi.org/10.1000/agri1",
            provider_rank=2,
        ),
        RawPublicationRecord(
            provider_id="2402.00001",
            source_provider="arXiv",
            title="Smart Irrigation Scheduling in Arid Agriculture",
            abstract="Capacitive soil sensors optimize water irrigation.",
            doi=None,
            url="http://arxiv.org/abs/2402.00001",
            provider_rank=3,
        ),
    ]

    deduped = deduplicate_publications(raw_pubs)
    # All 3 refer to the exact same publication (2 via DOI, 3rd via normalized title)
    assert len(deduped) == 1
    assert deduped[0]["authors"] == ["A. Author"]
    assert set(deduped[0]["also_indexed_in"]) == {"Crossref", "arXiv"}

    settings = Settings(DATABASE_PATH=str(tmp_path / "rank.db"), MODEL_DIR=str(tmp_path / "m"))
    ranker = HybridRankingEngine(settings)
    tfidf_out = SimilarityEngine().analyze(
        query_title="Precision Agriculture Soil Irrigation",
        query_abstract="Capacitive soil sensors monitor irrigation water usage on farms.",
        references=[
            ReferenceRecordInput(
                "LOC-1",
                "Farm Soil Irrigation Telemetry",
                "Capacitive sensors monitor soil moisture and irrigation schedules.",
            )
        ],
    )

    # Without semantic available and with external publications present, weights re-normalize cleanly
    ranked_no_sem = ranker.rank(
        query_title="Precision Agriculture Soil Irrigation",
        query_abstract="Capacitive soil sensors monitor irrigation water usage on farms.",
        local_tfidf=tfidf_out,
        local_semantic_matches=[],
        local_semantic_scores={},
        semantic_available=False,
        deduped_publications=deduped,
    )
    assert ranked_no_sem.semantic_similarity is None
    assert ranked_no_sem.external_research_relevance is not None
    assert round(sum(ranked_no_sem.weights_used.values()), 2) == 1.0
    assert len(ranked_no_sem.local_matches) == 1
    assert len(ranked_no_sem.external_publications) == 1


def test_hybrid_api_endpoints_and_graceful_degradation(tmp_path: Path):
    settings = Settings(
        APP_ENV="test",
        DATABASE_PATH=str(tmp_path / "hybrid_api.db"),
        MODEL_DIR=str(tmp_path / "models"),
        AUTO_SEED_STARTER_DATA=False,
        SEMANTIC_ENABLED=True,
        SEMANTIC_LAZY_LOAD=True,
        EXTERNAL_RESEARCH_ENABLED=True,
    )
    app = create_app(custom_settings=settings)
    container = app.state.container

    # Simulate broken semantic model AND failing external network: local TF-IDF must still succeed!
    container.semantic_engine._load_model_backend = lambda: (_ for _ in ()).throw(RuntimeError("offline"))

    async def _failing_external(query: str = "", **_kwargs):
        from app.research.providers import ProviderFetchResult

        return [
            ProviderFetchResult(provider="OpenAlex", status="timeout", message="Timed out"),
            ProviderFetchResult(provider="Crossref", status="error", message="Unreachable"),
            ProviderFetchResult(provider="arXiv", status="rate_limited", message="Rate limited"),
        ]

    container.research_service.search_all = _failing_external

    with TestClient(app) as client:
        client.post(
            "/api/dataset/records",
            json={
                "project_id": "ENV-1",
                "project_title": "River Water Turbidity Sensor Array",
                "project_abstract": "Solar electrochemical buoys track dissolved oxygen and turbidity across rural rivers.",
            },
        )

        res = client.post(
            "/api/analyze",
            json={
                "project_title": "River Turbidity and Oxygen Telemetry",
                "project_abstract": "Autonomous river buoys measure dissolved oxygen and water turbidity continuously.",
                "include_semantic": True,
                "include_external_research": True,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["top_matches"][0]["project_id"] == "ENV-1"
        assert body["hybrid_metrics"]["keyword_similarity"] > 0
        assert body["hybrid_metrics"]["semantic_similarity"] is None

        statuses = {s["component"]: s["status"] for s in body["methodology_statuses"]}
        assert statuses["TF-IDF"] == "used"
        assert statuses["Semantic Embeddings"] == "unavailable"
        assert statuses["OpenAlex"] == "timeout"
        assert statuses["Crossref"] == "error"
        assert statuses["arXiv"] == "rate_limited"

        # Now attach mock semantic encoder & mock external provider response and verify /api/hybrid/status + /api/research/search
        container.semantic_engine.reset_availability()
        container.semantic_engine._load_model_backend = lambda: _DeterministicMockEncoder()

        async def _ok_external(query: str = "", **_kwargs):
            from app.research.providers import ProviderFetchResult

            return [
                ProviderFetchResult(
                    provider="OpenAlex",
                    status="success",
                    message="Retrieved 1 work.",
                    records=[
                        RawPublicationRecord(
                            provider_id="W99",
                            source_provider="OpenAlex",
                            title="Acoustic River Hydrology Telemetry",
                            abstract="Water quality sensors monitor aquatic river basins.",
                            authors=["R. Hydro"],
                            publication_year=2025,
                            doi="10.1000/water99",
                            url="https://example.org/w99",
                            provider_rank=1,
                        )
                    ],
                )
            ]

        container.research_service.search_all = _ok_external

        search_res = client.post(
            "/api/research/search",
            json={"project_title": "River Water Quality Monitoring", "project_abstract": "Aquatic sensor buoy."},
        )
        assert search_res.status_code == 200
        assert search_res.json()["total_publications"] == 1
        assert search_res.json()["publications"][0]["doi"] == "10.1000/water99"

        hybrid_status = client.get("/api/hybrid/status")
        assert hybrid_status.status_code == 200
        assert hybrid_status.json()["semantic"]["available"] is True
        assert hybrid_status.json()["external_research"]["stored_publications_count"] == 1
