"""Pydantic schemas for hybrid semantic status, external research search, and component health."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class ResearchSearchRequest(BaseModel):
    """Input payload for direct external scholarly search."""

    project_title: str = Field(..., min_length=3, max_length=300)
    project_abstract: str = Field(default="", max_length=10000)
    providers: Optional[List[str]] = Field(
        default=None,
        description="Optional list of providers: OpenAlex, Crossref, arXiv",
    )
    max_results_per_provider: int = Field(default=5, ge=1, le=15)

    @field_validator("project_title")
    @classmethod
    def require_non_empty_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Project title cannot be empty.")
        return cleaned


class ProviderExecutionStatus(BaseModel):
    provider: str
    status: str  # success | empty | timeout | rate_limited | error | disabled | cached
    message: str
    result_count: int = 0
    latency_ms: float = 0.0
    from_cache: bool = False


class PublicationRecordSchema(BaseModel):
    record_id: str
    title: str
    abstract: Optional[str] = None
    source_type: str = "publication"
    source_name: str
    url: Optional[str] = None
    doi: Optional[str] = None
    publication_date: Optional[str] = None
    publication_year: Optional[int] = None
    authors: List[str] = Field(default_factory=list)
    tfidf_similarity: Optional[float] = None
    semantic_similarity: Optional[float] = None
    external_relevance: Optional[float] = None
    combined_ranking_score: Optional[float] = None
    explanation: str = ""
    also_indexed_in: List[str] = Field(default_factory=list)


class ResearchSearchResponse(BaseModel):
    query_used: str
    total_publications: int
    providers: List[ProviderExecutionStatus]
    publications: List[PublicationRecordSchema]
    disclaimer: str


class SemanticStatusResponse(BaseModel):
    enabled: bool
    available: bool
    state: str
    model_name: str
    message: str
    cached_embeddings_count: int = 0
    error_detail: Optional[str] = None


class ResearchStatusResponse(BaseModel):
    enabled: bool
    timeout_seconds: float
    max_results_per_provider: int
    cache_ttl_seconds: int
    cached_queries_count: int
    stored_publications_count: int
    providers: List[Dict[str, Any]]


class GeminiStatusResponse(BaseModel):
    configured: bool
    connected: bool
    status: str
    model: str
    message: str
    check_type: str = "none"  # none | live generation check | report generation
    active_model: Optional[str] = None
    fallback_models: List[str] = Field(default_factory=list)
    checked_at: Optional[str] = None


class LatestAnalysisSummary(BaseModel):
    analysis_id: str
    project_title: str
    created_at: str
    uniqueness_indicator: float
    analysis_mode: str


class HybridStatusResponse(BaseModel):
    tfidf_available: bool
    local_dataset_records: int
    dataset_version: str = "empty"
    semantic: SemanticStatusResponse
    external_research: ResearchStatusResponse
    gemini: GeminiStatusResponse
    latest_analysis: Optional[LatestAnalysisSummary] = None
    classifier_trained: bool = False
    ranking_weights: Dict[str, float]
