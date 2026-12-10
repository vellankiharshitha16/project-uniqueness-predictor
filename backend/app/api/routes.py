"""FastAPI route definitions for analysis, history, dataset management, and model training."""

import csv
import io
from typing import Optional

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status
from fastapi.responses import StreamingResponse

from app.core.exceptions import NotFoundError, ValidationAppError
from app.schemas.analysis import (
    AnalysisReport,
    AnalyzeRequest,
    HistoryListResponse,
)
from app.schemas.dataset import (
    DatasetRecordsResponse,
    DatasetStatsResponse,
    DatasetUploadResponse,
    ReferenceProjectCreate,
    ReferenceProjectRecord,
    ReferenceProjectUpdate,
)
from app.schemas.health import HealthResponse
from app.schemas.model import ModelStatusResponse, ModelTrainRequest
from app.schemas.research import (
    GeminiStatusResponse,
    HybridStatusResponse,
    LatestAnalysisSummary,
    ProviderExecutionStatus,
    ResearchSearchRequest,
    ResearchSearchResponse,
    ResearchStatusResponse,
    SemanticStatusResponse,
)
from app.research.normalizer import deduplicate_publications
from app.research.providers import RawPublicationRecord, build_research_query

router = APIRouter(prefix="/api", tags=["Project Uniqueness Predictor API"])


def get_container(request: Request):
    return request.app.state.container


@router.get("/health", response_model=HealthResponse, summary="Application health check")
async def health_check(container=Depends(get_container)):
    db_ok = container.db.check_health()
    ref_count = container.repository.count_reference_projects() if db_ok else 0
    return HealthResponse(
        status="healthy" if db_ok else "degraded",
        app_name=container.settings.APP_NAME,
        environment=container.settings.APP_ENV,
        database_connected=db_ok,
        reference_projects_count=ref_count,
        gemini_configured=container.gemini_service.is_configured,
        gemini_model=container.settings.GEMINI_MODEL,
        classifier_trained=container.classifier_manager.is_trained,
    )


@router.post("/analyze", response_model=AnalysisReport, summary="Analyze a project title and abstract")
async def analyze_project(payload: AnalyzeRequest, container=Depends(get_container)):
    return await container.analysis_service.analyze_project(
        project_title=payload.project_title,
        project_abstract=payload.project_abstract,
        include_semantic=payload.include_semantic,
        include_external_research=payload.include_external_research,
        include_gemini=payload.include_gemini,
    )


@router.get("/history", response_model=HistoryListResponse, summary="List past analyses")
async def list_history(
    search: Optional[str] = Query(default=None, max_length=200),
    uniqueness_band: Optional[str] = Query(default=None, pattern="^(high|moderate|low)$"),
    limit: int = Query(default=100, ge=1, le=500),
    container=Depends(get_container),
):
    total, items = container.repository.list_history(
        search=search,
        uniqueness_band=uniqueness_band,
        limit=limit,
    )
    return HistoryListResponse(total=total, items=items)


@router.get("/history/{analysis_id}", response_model=AnalysisReport, summary="Retrieve an individual analysis report")
async def get_history_item(analysis_id: str, container=Depends(get_container)):
    report = container.repository.get_history_report(analysis_id)
    if report is None:
        raise NotFoundError(f"Analysis '{analysis_id}' was not found.")
    return report


@router.delete("/history/{analysis_id}", summary="Delete an individual analysis record")
async def delete_history_item(analysis_id: str, container=Depends(get_container)):
    deleted = container.repository.delete_history_item(analysis_id)
    if not deleted:
        raise NotFoundError(f"Analysis '{analysis_id}' was not found.")
    return {"deleted": True, "analysis_id": analysis_id}


@router.post(
    "/dataset/upload",
    response_model=DatasetUploadResponse,
    summary="Upload and validate a reference CSV dataset",
)
async def upload_dataset(
    file: UploadFile = File(...),
    dry_run: bool = Query(default=False, description="Validate and preview without importing into SQLite"),
    container=Depends(get_container),
):
    content = await file.read()
    return container.dataset_service.ingest_csv_bytes(
        filename=file.filename or "dataset.csv",
        content=content,
        source="upload",
        dry_run=dry_run,
    )


@router.get("/dataset/stats", response_model=DatasetStatsResponse, summary="Get reference dataset statistics")
async def get_dataset_stats(container=Depends(get_container)):
    return container.repository.get_dataset_stats(
        min_samples=container.settings.MIN_TRAINING_SAMPLES,
        min_per_class=container.settings.MIN_SAMPLES_PER_CLASS,
    )


@router.get("/dataset/records", response_model=DatasetRecordsResponse, summary="List stored reference records")
async def list_dataset_records(
    search: Optional[str] = Query(default=None, max_length=200),
    limit: int = Query(default=100, ge=1, le=500),
    container=Depends(get_container),
):
    total, records = container.repository.list_reference_records(search=search, limit=limit)
    return DatasetRecordsResponse(total=total, records=records)


@router.post(
    "/dataset/records",
    response_model=ReferenceProjectRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Add or update a single reference record",
)
async def add_dataset_record(payload: ReferenceProjectCreate, container=Depends(get_container)):
    from app.ml.preprocessing import preprocess_text

    preprocess_text(payload.project_title, field_name="project title", min_tokens=1)
    preprocess_text(payload.project_abstract, field_name="project abstract", min_tokens=3)

    container.repository.upsert_reference_records(
        [
            {
                "project_id": payload.project_id,
                "project_title": payload.project_title,
                "project_abstract": payload.project_abstract,
                "overlap_label": payload.overlap_label,
            }
        ],
        source="manual",
    )
    _, records = container.repository.list_reference_records(search=payload.project_id, limit=20)
    for rec in records:
        if rec["project_id"] == payload.project_id:
            return rec
    raise ValidationAppError("Failed to retrieve newly created reference record.")


@router.put(
    "/dataset/records/{project_id}",
    response_model=ReferenceProjectRecord,
    summary="Update an existing reference record",
)
async def update_dataset_record(
    project_id: str,
    payload: ReferenceProjectUpdate,
    container=Depends(get_container),
):
    from app.ml.preprocessing import preprocess_text

    preprocess_text(payload.project_title, field_name="project title", min_tokens=1)
    preprocess_text(payload.project_abstract, field_name="project abstract", min_tokens=3)

    updated = container.repository.update_reference_record(
        project_id=project_id,
        project_title=payload.project_title,
        project_abstract=payload.project_abstract,
        overlap_label=payload.overlap_label,
    )
    if updated is None:
        raise NotFoundError(f"Reference project '{project_id}' was not found.")
    return updated


@router.get("/dataset/export", summary="Export reference dataset as CSV")
async def export_dataset_csv(container=Depends(get_container)):
    records = container.repository.export_reference_records()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["project_id", "project_title", "project_abstract", "overlap_label"])
    for rec in records:
        writer.writerow([
            rec["project_id"],
            rec["project_title"],
            rec["project_abstract"],
            rec.get("overlap_label") or "",
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="reference_dataset.csv"'},
    )


@router.delete("/dataset/records/{project_id}", summary="Remove a reference record by project_id")
async def delete_dataset_record(project_id: str, container=Depends(get_container)):
    deleted = container.repository.delete_reference_record(project_id)
    if not deleted:
        raise NotFoundError(f"Reference project '{project_id}' was not found.")
    return {"deleted": True, "project_id": project_id}


@router.post("/model/train", response_model=ModelStatusResponse, summary="Train supervised classifier")
async def train_model(
    payload: ModelTrainRequest = ModelTrainRequest(),
    container=Depends(get_container),
):
    references = container.repository.get_all_reference_inputs()
    return container.classifier_manager.train(references, algorithm=payload.algorithm)


@router.get("/model/status", response_model=ModelStatusResponse, summary="Get supervised classifier status")
async def get_model_status(container=Depends(get_container)):
    return container.classifier_manager.get_status()


@router.post(
    "/research/search",
    response_model=ResearchSearchResponse,
    summary="Search external scholarly research providers (OpenAlex, Crossref, arXiv)",
)
async def search_external_research(payload: ResearchSearchRequest, container=Depends(get_container)):
    query = build_research_query(payload.project_title, payload.project_abstract)
    provider_results = await container.research_service.search_all(
        query=query,
        selected_providers=payload.providers,
        max_results_per_provider=payload.max_results_per_provider,
    )

    raw_records: list[RawPublicationRecord] = []
    provider_statuses: list[ProviderExecutionStatus] = []
    for res in provider_results:
        raw_records.extend(res.records)
        provider_statuses.append(
            ProviderExecutionStatus(
                provider=res.provider,
                status=res.status,
                message=res.message,
                result_count=len(res.records),
                latency_ms=res.latency_ms,
                from_cache=res.from_cache,
            )
        )

    deduped = deduplicate_publications(raw_records)
    if deduped:
        container.repository.upsert_external_publications(deduped)

    # Score against query using semantic embeddings if already loaded/available, plus TF-IDF keyword relevance
    sem_available = container.semantic_engine.ensure_loaded() if container.settings.SEMANTIC_ENABLED else False
    ranked = container.hybrid_ranker.rank(
        query_title=payload.project_title,
        query_abstract=payload.project_abstract,
        local_tfidf=container.similarity_engine.analyze(payload.project_title, payload.project_abstract, []),
        local_semantic_matches=[],
        local_semantic_scores={},
        semantic_available=sem_available,
        deduped_publications=deduped,
        semantic_engine=container.semantic_engine if sem_available else None,
    )

    return ResearchSearchResponse(
        query_used=query,
        total_publications=len(ranked.external_publications),
        providers=provider_statuses,
        publications=[p.to_dict() for p in ranked.external_publications],
        disclaimer=(
            "Results come from OpenAlex, Crossref, and arXiv APIs and represent sampled scholarly literature, "
            "not exhaustive coverage of all publications or student projects."
        ),
    )


@router.get("/research/status", response_model=ResearchStatusResponse, summary="Get external research providers status")
async def get_research_status(container=Depends(get_container)):
    return container.research_service.get_provider_status_summary()


@router.get("/semantic/status", response_model=SemanticStatusResponse, summary="Get semantic embedding model status")
async def get_semantic_status(container=Depends(get_container)):
    st = container.semantic_engine.get_status(container.repository)
    return SemanticStatusResponse(
        enabled=st.enabled,
        available=st.available,
        state=st.state,
        model_name=st.model_name,
        message=st.message,
        cached_embeddings_count=st.cached_embeddings_count,
        error_detail=st.error_detail,
    )


@router.get("/gemini/status", response_model=GeminiStatusResponse, summary="Verify Google Gemini API connectivity")
async def get_gemini_status(
    verify: bool = Query(default=True, description="Execute real API verification check when configured"),
    container=Depends(get_container),
):
    if not verify and not container.gemini_service.is_configured:
        return GeminiStatusResponse(
            configured=False,
            connected=False,
            status="not_configured",
            model=container.settings.GEMINI_MODEL,
            message="GEMINI_API_KEY is not configured.",
        )
    status_data = await container.gemini_service.verify_connection(force_refresh=verify)
    return GeminiStatusResponse(**status_data)


@router.get("/hybrid/status", response_model=HybridStatusResponse, summary="Get unified hybrid engine component statuses")
async def get_hybrid_status(
    verify_gemini: bool = Query(default=False, description="Perform live Gemini verification ping"),
    container=Depends(get_container),
):
    sem = container.semantic_engine.get_status(container.repository)
    res_status = container.research_service.get_provider_status_summary()
    ds_stats = container.repository.get_dataset_stats()
    gemini_data = await container.gemini_service.verify_connection(force_refresh=verify_gemini)
    latest = container.repository.get_latest_history_summary()

    return HybridStatusResponse(
        tfidf_available=True,
        local_dataset_records=ds_stats["total_records"],
        dataset_version=ds_stats["dataset_version"],
        semantic=SemanticStatusResponse(
            enabled=sem.enabled,
            available=sem.available,
            state=sem.state,
            model_name=sem.model_name,
            message=sem.message,
            cached_embeddings_count=sem.cached_embeddings_count,
            error_detail=sem.error_detail,
        ),
        external_research=ResearchStatusResponse(**res_status),
        gemini=GeminiStatusResponse(**gemini_data),
        latest_analysis=LatestAnalysisSummary(**latest) if latest else None,
        classifier_trained=container.classifier_manager.is_trained,
        ranking_weights={
            "local_tfidf": container.settings.HYBRID_WEIGHT_LOCAL_TFIDF,
            "local_semantic": container.settings.HYBRID_WEIGHT_LOCAL_SEMANTIC,
            "external_semantic": container.settings.HYBRID_WEIGHT_EXT_SEMANTIC,
            "external_relevance": container.settings.HYBRID_WEIGHT_EXT_RELEVANCE,
        },
    )
