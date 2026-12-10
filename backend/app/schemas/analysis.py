"""Pydantic schemas for project analysis requests, responses, and history."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class AnalyzeRequest(BaseModel):
    """Input payload for analyzing a project title and abstract."""

    project_title: str = Field(..., min_length=1, max_length=300, description="Project title")
    project_abstract: str = Field(..., min_length=1, max_length=10000, description="Project abstract")
    include_semantic: bool = Field(default=True, description="Run SentenceTransformer semantic similarity")
    include_external_research: bool = Field(default=True, description="Query OpenAlex, Crossref, and arXiv")
    include_gemini: bool = Field(default=True, description="Generate evidence-based evaluation via Google Gemini")

    @field_validator("project_title", "project_abstract")
    @classmethod
    def strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned


class SimilarProjectMatch(BaseModel):
    """A matching reference project with decomposed similarity metrics."""

    project_id: str
    project_title: str
    project_abstract_snippet: str
    similarity_percentage: float
    title_similarity_percentage: float
    abstract_similarity_percentage: float
    shared_terms: List[str]
    overlap_explanation: str
    overlap_label: Optional[str] = None


class UniquenessSummary(BaseModel):
    """Heuristic uniqueness indicator and transparent calculation."""

    uniqueness_indicator: float
    highest_similarity_percentage: float
    calculation_formula: str
    explanation: str
    disclaimer: str


class ClassificationResult(BaseModel):
    """Supervised classification output or honest unavailable status."""

    available: bool
    status: str
    predicted_label: Optional[str] = None
    confidence_percentage: Optional[float] = None
    confidence_supported: bool = False
    model_type: Optional[str] = None
    explanation: str
    class_probabilities: Optional[dict[str, float]] = None


class AnalysisStatistics(BaseModel):
    """Quantitative metrics from the similarity run."""

    reference_projects_analyzed: int
    potentially_related_projects: int
    related_threshold_percentage: float
    highest_similarity_percentage: float
    average_similarity_percentage: float
    processing_time_ms: float
    title_token_count: int
    abstract_token_count: int


class SimilarityDistributionBucket(BaseModel):
    """Histogram bucket across the reference dataset similarity scores."""

    range_label: str
    count: int


class RecommendationItem(BaseModel):
    """Grounded differentiation recommendation based on observed vector overlap."""

    category: str
    title: str
    detail: str


class UnifiedMatchSchema(BaseModel):
    """Unified match record across local projects, semantic matches, and external publications."""

    record_id: str
    title: str
    abstract: Optional[str] = None
    source_type: str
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
    shared_terms: List[str] = Field(default_factory=list)
    explanation: str = ""
    overlap_label: Optional[str] = None
    also_indexed_in: List[str] = Field(default_factory=list)


class HybridMetricsSummary(BaseModel):
    """Separate component metrics and unified ranking explanation."""

    keyword_similarity: float
    semantic_similarity: Optional[float] = None
    external_research_relevance: Optional[float] = None
    overall_heuristic_ranking: float
    ranking_explanation: str
    weights_used: Dict[str, float] = Field(default_factory=dict)


class MethodologyComponentStatus(BaseModel):
    """Honest execution status for each analytical component in this run."""

    component: str
    status: str  # used | ready | unavailable | disabled | not_trained | timeout | rate_limited | error | empty
    detail: str


class GeminiReportSections(BaseModel):
    """Structured 13-section qualitative evaluation returned by Google Gemini."""

    executive_summary: str
    project_idea_understanding: str
    overall_originality_assessment: str
    local_dataset_similarity_findings: str
    semantic_similarity_findings: str
    related_research_publications: str
    research_gap_analysis: str
    potentially_novel_aspects: str
    strengths_of_proposed_project: List[str]
    weaknesses_and_limitations: List[str]
    recommendations_for_improving_uniqueness: List[str]
    suggested_future_enhancements: List[str]
    final_conclusion: str


class GeminiEvaluationSchema(BaseModel):
    """Gemini execution status and structured evaluation report."""

    available: bool
    status: str
    model: str
    message: str
    latency_ms: float = 0.0
    report: Optional[GeminiReportSections] = None
    attempted_models: List[str] = Field(default_factory=list)
    fallback_used: bool = False
    attempts: int = 0


class AnalysisReport(BaseModel):
    """Complete analytical report returned by POST /api/analyze and GET /api/history/{id}."""

    analysis_id: str
    created_at: str
    analysis_mode: str = "hybrid"
    project_title: str
    project_abstract: str
    uniqueness: UniquenessSummary
    top_matches: List[SimilarProjectMatch]
    classification: Optional[ClassificationResult] = None
    statistics: AnalysisStatistics
    similarity_distribution: List[SimilarityDistributionBucket]
    recommendations: List[RecommendationItem]
    query_distinctive_terms: List[str]
    # Hybrid & Gemini extensions (optional defaults preserve backwards compatibility with stored reports)
    hybrid_metrics: Optional[HybridMetricsSummary] = None
    local_matches: List[UnifiedMatchSchema] = Field(default_factory=list)
    semantic_matches: List[UnifiedMatchSchema] = Field(default_factory=list)
    external_publications: List[UnifiedMatchSchema] = Field(default_factory=list)
    methodology_statuses: List[MethodologyComponentStatus] = Field(default_factory=list)
    research_query_used: Optional[str] = None
    gemini_evaluation: Optional[GeminiEvaluationSchema] = None


class HistorySummaryItem(BaseModel):
    """Compact row for listing saved analyses."""

    analysis_id: str
    project_title: str
    created_at: str
    uniqueness_indicator: float
    highest_similarity_percentage: float
    reference_count: int
    related_count: int
    classifier_status: Optional[str] = "not_required"
    predicted_label: Optional[str] = None
    analysis_mode: Optional[str] = "hybrid"


class HistoryListResponse(BaseModel):
    """Paginated/filtered analysis history response."""

    total: int
    items: List[HistorySummaryItem]
