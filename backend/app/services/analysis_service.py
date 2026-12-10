"""Service orchestrating the 12-step hybrid evaluation pipeline with Google Gemini."""

import asyncio
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.core.config import Settings
from app.core.exceptions import ValidationAppError
from app.database.repository import ProjectRepository
from app.ml.hybrid_ranking import HybridRankingEngine, HybridRankingResult
from app.ml.preprocessing import preprocess_text
from app.ml.semantic import SemanticSimilarityEngine
from app.ml.similarity import SimilarityAnalysisOutput, SimilarityEngine
from app.research.normalizer import deduplicate_publications
from app.research.providers import (
    ExternalResearchService,
    ProviderFetchResult,
    RawPublicationRecord,
    build_research_query,
)
from app.services.gemini_service import GeminiEvaluationResult, GeminiService


def _build_recommendations(
    similarity_output: SimilarityAnalysisOutput,
    hybrid_result: HybridRankingResult,
    query_title: str,
) -> List[dict]:
    """Generate grounded differentiation recommendations derived strictly from observed local & external data."""
    recommendations: List[dict] = []

    if similarity_output.reference_count == 0 and not hybrid_result.external_publications:
        return [
            {
                "category": "Corpus & Discovery Coverage",
                "title": "Upload Reference Corpus or Enable External Discovery",
                "detail": (
                    "No local reference projects or external scholarly matches were available for comparison. "
                    "Upload a reference CSV dataset in Dataset Management or verify external provider connectivity."
                ),
            }
        ]

    highest_local = similarity_output.highest_similarity_percentage
    top_match = similarity_output.top_matches[0] if similarity_output.top_matches else None

    if highest_local >= 50.0 and top_match:
        shared = ", ".join(top_match.shared_terms[:5]) if top_match.shared_terms else "core domain terminology"
        recommendations.append({
            "category": "High Local Thematic Overlap",
            "title": "Differentiate Methodology or Target Scope",
            "detail": (
                f"Your submission shares {highest_local:.1f}% combined TF-IDF similarity with local record "
                f"'{top_match.project_title}' (ID: {top_match.project_id}) around terms such as {shared}. "
                "Specify a distinct dataset, evaluation metric, deployment constraint, or algorithmic formulation."
            ),
        })
    elif highest_local >= 25.0 and top_match:
        shared = ", ".join(top_match.shared_terms[:5]) if top_match.shared_terms else "domain keywords"
        recommendations.append({
            "category": "Moderate Local Overlap",
            "title": "Clarify Novel Contributions Relative to Stored Projects",
            "detail": (
                f"Moderate vocabulary alignment ({highest_local:.1f}%) was detected with local project "
                f"'{top_match.project_title}' involving {shared}. State explicitly how your design extends prior work."
            ),
        })
    elif similarity_output.reference_count > 0:
        recommendations.append({
            "category": "Low Local Corpus Overlap",
            "title": "Cross-Check External Literature & Domain Benchmarks",
            "detail": (
                f"Highest TF-IDF overlap within the {similarity_output.reference_count}-project local corpus is "
                f"{highest_local:.1f}%. Review retrieved external publications and domain repositories before finalizing."
            ),
        })

    if hybrid_result.semantic_similarity is not None and hybrid_result.semantic_similarity >= 60.0 and hybrid_result.semantic_matches:
        top_sem = hybrid_result.semantic_matches[0]
        recommendations.append({
            "category": "Conceptual / Semantic Alignment",
            "title": "Address Conceptual Overlap Beyond Exact Keywords",
            "detail": (
                f"Embedding similarity reached {hybrid_result.semantic_similarity:.1f}% with '{top_sem.title}' "
                f"({top_sem.source_name}). Even when wording differs, clarify the distinct technical contribution."
            ),
        })

    if hybrid_result.external_publications:
        top_pub = hybrid_result.external_publications[0]
        pub_year = f" ({top_pub.publication_year})" if top_pub.publication_year else ""
        recommendations.append({
            "category": "External Scholarly Context",
            "title": "Benchmark Against Discovered Publications",
            "detail": (
                f"External discovery surfaced {len(hybrid_result.external_publications)} unique publication(s), "
                f"including '{top_pub.title}'{pub_year} via {top_pub.source_name}. Compare your problem framing "
                "against these published baselines."
            ),
        })

    if top_match and top_match.title_similarity_percentage > top_match.abstract_similarity_percentage + 15.0:
        recommendations.append({
            "category": "Title Positioning",
            "title": "Refine Project Title Specificity",
            "detail": (
                f"Title similarity ({top_match.title_similarity_percentage:.1f}%) with '{top_match.project_title}' "
                f"exceeds abstract similarity ({top_match.abstract_similarity_percentage:.1f}%). Including the specific "
                f"technique, modality, or application context in '{query_title}' makes the scope clearer."
            ),
        })

    if similarity_output.query_distinctive_terms:
        distinctive = ", ".join(similarity_output.query_distinctive_terms[:6])
        recommendations.append({
            "category": "Distinctive Vocabulary",
            "title": "Emphasize Differentiating Technical Terms",
            "detail": (
                f"Highest-weighted terms extracted from your submission include: {distinctive}. "
                "Foregrounding measurable hypotheses around these specifics helps distinguish your proposal."
            ),
        })

    return recommendations


class AnalysisService:
    """Coordinates the 12-step hybrid evaluation workflow and SQLite persistence."""

    def __init__(
        self,
        settings: Settings,
        repository: ProjectRepository,
        similarity_engine: SimilarityEngine,
        classifier_manager: Any = None,
        semantic_engine: Optional[SemanticSimilarityEngine] = None,
        research_service: Optional[ExternalResearchService] = None,
        hybrid_ranker: Optional[HybridRankingEngine] = None,
        gemini_service: Optional[GeminiService] = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.similarity_engine = similarity_engine
        self.classifier_manager = classifier_manager
        self.semantic_engine = semantic_engine
        self.research_service = research_service
        self.hybrid_ranker = hybrid_ranker or HybridRankingEngine(settings)
        self.gemini_service = gemini_service

    async def analyze_project(
        self,
        project_title: str,
        project_abstract: str,
        include_semantic: bool = True,
        include_external_research: bool = True,
        include_gemini: bool = True,
    ) -> dict:
        start_time = time.perf_counter()

        # STEPS 1-3: Validate input and run NLP preprocessing
        cleaned_title = project_title.strip()
        cleaned_abstract = project_abstract.strip()

        if len(cleaned_title) < self.settings.MIN_TITLE_LENGTH:
            raise ValidationAppError(
                f"Project title must be at least {self.settings.MIN_TITLE_LENGTH} characters."
            )
        if len(cleaned_title) > self.settings.MAX_TITLE_LENGTH:
            raise ValidationAppError(
                f"Project title cannot exceed {self.settings.MAX_TITLE_LENGTH} characters."
            )
        if len(cleaned_abstract) < self.settings.MIN_ABSTRACT_LENGTH:
            raise ValidationAppError(
                f"Project abstract must be at least {self.settings.MIN_ABSTRACT_LENGTH} characters."
            )
        if len(cleaned_abstract) > self.settings.MAX_ABSTRACT_LENGTH:
            raise ValidationAppError(
                f"Project abstract cannot exceed {self.settings.MAX_ABSTRACT_LENGTH} characters."
            )

        title_prep = preprocess_text(cleaned_title, field_name="project title", min_tokens=1)
        abstract_prep = preprocess_text(cleaned_abstract, field_name="project abstract", min_tokens=5)

        references = self.repository.get_all_reference_inputs()

        # STEP 4: Local TF-IDF Similarity
        sim_result = self.similarity_engine.analyze(
            query_title=cleaned_title,
            query_abstract=cleaned_abstract,
            references=references,
            top_k=self.settings.TOP_MATCHES_LIMIT,
            related_threshold=self.settings.RELATED_SIMILARITY_THRESHOLD,
        )

        # STEP 5 & 6: Concurrent Sentence Transformer Semantic Similarity + External Research (OpenAlex, Crossref, arXiv)
        research_query = build_research_query(cleaned_title, cleaned_abstract)
        semantic_note: Optional[str] = None

        async def _run_semantic():
            nonlocal semantic_note
            if not include_semantic or self.semantic_engine is None or not self.settings.SEMANTIC_ENABLED:
                return [], {}, False
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(
                        self.semantic_engine.rank_local_references,
                        cleaned_title,
                        cleaned_abstract,
                        references,
                        self.repository,
                        self.settings.TOP_MATCHES_LIMIT,
                    ),
                    timeout=self.settings.SEMANTIC_LOAD_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                semantic_note = (
                    f"Semantic embedding model exceeded {self.settings.SEMANTIC_LOAD_TIMEOUT_SEC:.0f}s load timeout; "
                    "TF-IDF keyword analysis remained active."
                )
                return [], {}, False
            except Exception:
                return [], {}, False

        async def _run_external() -> List[ProviderFetchResult]:
            if (
                not include_external_research
                or self.research_service is None
                or not self.settings.EXTERNAL_RESEARCH_ENABLED
            ):
                return []
            return await self.research_service.search_all(research_query)

        (sem_matches, sem_scores_by_id, semantic_available), provider_results = await asyncio.gather(
            _run_semantic(),
            _run_external(),
        )

        # STEP 7: Collect, deduplicate, and rank strongest evidence across sources
        raw_pubs: List[RawPublicationRecord] = []
        for p_res in provider_results:
            raw_pubs.extend(p_res.records)
        deduped_pubs = deduplicate_publications(raw_pubs)
        if deduped_pubs:
            self.repository.upsert_external_publications(deduped_pubs)

        hybrid_result = self.hybrid_ranker.rank(
            query_title=cleaned_title,
            query_abstract=cleaned_abstract,
            local_tfidf=sim_result,
            local_semantic_matches=sem_matches,
            local_semantic_scores=sem_scores_by_id,
            semantic_available=semantic_available,
            deduped_publications=deduped_pubs,
            semantic_engine=self.semantic_engine if semantic_available else None,
            top_k=self.settings.TOP_MATCHES_LIMIT,
        )

        # STEPS 8-10: Send retrieved evidence to Google Gemini and validate structured 13-section report
        evidence_bundle = self._build_gemini_evidence_bundle(
            sim_result=sim_result,
            hybrid_result=hybrid_result,
            provider_results=provider_results,
            semantic_available=semantic_available,
        )

        if not include_gemini or self.gemini_service is None:
            gemini_result = GeminiEvaluationResult(
                available=False,
                status="disabled",
                model=self.settings.GEMINI_MODEL,
                message="Gemini qualitative evaluation was skipped for this request.",
            )
        else:
            gemini_result = await self.gemini_service.generate_report(
                project_title=cleaned_title,
                project_abstract=cleaned_abstract,
                evidence_bundle=evidence_bundle,
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        methodology_statuses = self._build_methodology_statuses(
            sim_result=sim_result,
            include_semantic=include_semantic,
            semantic_available=semantic_available,
            semantic_note=semantic_note,
            include_external=include_external_research,
            provider_results=provider_results,
            gemini_result=gemini_result,
        )

        is_hybrid_active = semantic_available or bool(deduped_pubs) or gemini_result.available
        analysis_mode = "hybrid_gemini" if gemini_result.available else ("hybrid" if is_hybrid_active else "local_tfidf")

        overall_sim = hybrid_result.overall_heuristic_ranking
        uniqueness_val = hybrid_result.uniqueness_indicator
        formula = f"100.00 - {overall_sim:.2f}% = {uniqueness_val:.2f}%"

        if sim_result.reference_count == 0 and not deduped_pubs:
            uniqueness_explanation = (
                "No local reference records or external scholarly matches were available for comparison. "
                "The indicator defaults to 100.00% because zero reference comparisons returned overlap."
            )
        else:
            sources_used = []
            if sim_result.reference_count > 0:
                sources_used.append(f"{sim_result.reference_count} local project(s)")
            if deduped_pubs:
                sources_used.append(f"{len(deduped_pubs)} external scholarly publication(s)")
            uniqueness_explanation = (
                f"Computed by subtracting the normalized heuristic similarity ({overall_sim:.2f}%) across "
                f"{' and '.join(sources_used)} from 100.00%. {hybrid_result.ranking_explanation}"
            )

        report = {
            "analysis_id": str(uuid.uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "analysis_mode": analysis_mode,
            "project_title": cleaned_title,
            "project_abstract": cleaned_abstract,
            "uniqueness": {
                "uniqueness_indicator": uniqueness_val,
                "highest_similarity_percentage": overall_sim,
                "calculation_formula": formula,
                "explanation": uniqueness_explanation,
                "disclaimer": (
                    "Important: Measured similarity scores and Gemini qualitative insights are heuristic screening "
                    "aids based on the local reference corpus and sampled external APIs (OpenAlex, Crossref, arXiv). "
                    "They do not cover all projects globally and are not proof of originality or plagiarism."
                ),
            },
            "top_matches": [
                {
                    "project_id": m.project_id,
                    "project_title": m.project_title,
                    "project_abstract_snippet": m.project_abstract_snippet,
                    "similarity_percentage": m.similarity_percentage,
                    "title_similarity_percentage": m.title_similarity_percentage,
                    "abstract_similarity_percentage": m.abstract_similarity_percentage,
                    "shared_terms": m.shared_terms,
                    "overlap_explanation": m.overlap_explanation,
                    "overlap_label": m.overlap_label,
                }
                for m in sim_result.top_matches
            ],
            "classification": None,
            "statistics": {
                "reference_projects_analyzed": sim_result.reference_count,
                "potentially_related_projects": sim_result.related_count,
                "related_threshold_percentage": round(self.settings.RELATED_SIMILARITY_THRESHOLD * 100.0, 1),
                "highest_similarity_percentage": overall_sim,
                "average_similarity_percentage": sim_result.average_similarity_percentage,
                "processing_time_ms": elapsed_ms,
                "title_token_count": title_prep.token_count,
                "abstract_token_count": abstract_prep.token_count,
            },
            "similarity_distribution": [
                {"range_label": label, "count": count}
                for label, count in sim_result.distribution_buckets
            ],
            "recommendations": _build_recommendations(sim_result, hybrid_result, cleaned_title),
            "query_distinctive_terms": sim_result.query_distinctive_terms,
            "hybrid_metrics": {
                "keyword_similarity": hybrid_result.keyword_similarity,
                "semantic_similarity": hybrid_result.semantic_similarity,
                "external_research_relevance": hybrid_result.external_research_relevance,
                "overall_heuristic_ranking": hybrid_result.overall_heuristic_ranking,
                "ranking_explanation": hybrid_result.ranking_explanation,
                "weights_used": hybrid_result.weights_used,
            },
            "local_matches": [item.to_dict() for item in hybrid_result.local_matches],
            "semantic_matches": [item.to_dict() for item in hybrid_result.semantic_matches],
            "external_publications": [item.to_dict() for item in hybrid_result.external_publications],
            "methodology_statuses": methodology_statuses,
            "research_query_used": research_query if include_external_research else None,
            "gemini_evaluation": gemini_result.model_dump(),
        }

        # STEP 11 & 12: Save complete report in SQLite and return to frontend
        self.repository.save_analysis(report)
        return report

    def _build_gemini_evidence_bundle(
        self,
        sim_result: SimilarityAnalysisOutput,
        hybrid_result: HybridRankingResult,
        provider_results: List[ProviderFetchResult],
        semantic_available: bool,
    ) -> Dict[str, Any]:
        return {
            "measured_scores": {
                "local_reference_projects_count": sim_result.reference_count,
                "keyword_tfidf_highest_pct": hybrid_result.keyword_similarity,
                "semantic_similarity_highest_pct": hybrid_result.semantic_similarity,
                "external_research_relevance_highest_pct": hybrid_result.external_research_relevance,
                "overall_heuristic_similarity_pct": hybrid_result.overall_heuristic_ranking,
                "heuristic_uniqueness_indicator_pct": hybrid_result.uniqueness_indicator,
                "semantic_model_active": semantic_available,
                "semantic_model_name": self.settings.SEMANTIC_MODEL_NAME,
            },
            "local_dataset_matches": [
                {
                    "project_id": m.record_id,
                    "title": m.title,
                    "tfidf_similarity_pct": m.tfidf_similarity,
                    "semantic_similarity_pct": m.semantic_similarity,
                    "shared_terms": m.shared_terms,
                    "abstract_snippet": m.abstract,
                }
                for m in hybrid_result.local_matches[:5]
            ],
            "semantic_matches": [
                {
                    "id": s.record_id,
                    "title": s.title,
                    "source": s.source_name,
                    "source_type": s.source_type,
                    "semantic_similarity_pct": s.semantic_similarity,
                }
                for s in hybrid_result.semantic_matches[:5]
            ],
            "external_scholarly_publications": [
                {
                    "title": p.title,
                    "source": p.source_name,
                    "authors": p.authors[:5],
                    "publication_year": p.publication_year,
                    "doi": p.doi,
                    "url": p.url,
                    "keyword_similarity_pct": p.tfidf_similarity,
                    "semantic_similarity_pct": p.semantic_similarity,
                    "abstract_snippet": (p.abstract[:400] + "...") if p.abstract and len(p.abstract) > 400 else p.abstract,
                }
                for p in hybrid_result.external_publications[:8]
            ],
            "external_provider_statuses": [
                {"provider": pr.provider, "status": pr.status, "count": len(pr.records), "message": pr.message}
                for pr in provider_results
            ],
        }

    def _build_methodology_statuses(
        self,
        sim_result: SimilarityAnalysisOutput,
        include_semantic: bool,
        semantic_available: bool,
        semantic_note: Optional[str],
        include_external: bool,
        provider_results: List[ProviderFetchResult],
        gemini_result: GeminiEvaluationResult,
    ) -> List[dict]:
        statuses: List[dict] = [
            {
                "component": "TF-IDF",
                "status": "used" if sim_result.reference_count > 0 else "empty",
                "detail": (
                    f"Analyzed title and abstract n-grams across {sim_result.reference_count} reference project(s)."
                    if sim_result.reference_count > 0
                    else "TF-IDF engine ready, but local reference corpus has 0 records."
                ),
            },
            {
                "component": "Local Dataset",
                "status": "used" if sim_result.reference_count > 0 else "empty",
                "detail": f"{sim_result.reference_count} stored local project record(s) indexed in SQLite.",
            },
        ]

        if not include_semantic or not self.settings.SEMANTIC_ENABLED:
            statuses.append({
                "component": "Semantic Embeddings",
                "status": "disabled",
                "detail": "Semantic embedding comparison was skipped for this run.",
            })
        elif semantic_available and self.semantic_engine is not None:
            statuses.append({
                "component": "Semantic Embeddings",
                "status": "used",
                "detail": f"Generated cosine similarity embeddings via {self.settings.SEMANTIC_MODEL_NAME}.",
            })
        else:
            sem_st = self.semantic_engine.get_status(self.repository) if self.semantic_engine else None
            statuses.append({
                "component": "Semantic Embeddings",
                "status": "unavailable",
                "detail": semantic_note or (sem_st.message if sem_st else "Semantic embedding model unavailable; TF-IDF remained active."),
            })

        if not include_external or not self.settings.EXTERNAL_RESEARCH_ENABLED:
            for pname in ("OpenAlex", "Crossref", "arXiv"):
                statuses.append({
                    "component": pname,
                    "status": "disabled",
                    "detail": "External scholarly discovery disabled for this request.",
                })
        else:
            by_name = {res.provider: res for res in provider_results}
            for pname in ("OpenAlex", "Crossref", "arXiv"):
                res = by_name.get(pname)
                if res is None:
                    statuses.append({
                        "component": pname,
                        "status": "disabled",
                        "detail": "Provider not queried.",
                    })
                else:
                    statuses.append({
                        "component": pname,
                        "status": "cached" if res.from_cache and res.status == "success" else res.status,
                        "detail": res.message,
                    })

        statuses.append({
            "component": "Google Gemini",
            "status": "used" if gemini_result.available else gemini_result.status,
            "detail": gemini_result.message,
        })
        return statuses
