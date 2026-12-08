"""Unified hybrid ranking engine combining local TF-IDF, semantic embeddings, and external research."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.core.config import Settings
from app.ml.preprocessing import ENGLISH_STOPWORDS, normalize_text
from app.ml.semantic import SemanticMatch, SemanticSimilarityEngine
from app.ml.similarity import SimilarityAnalysisOutput
from app.research.normalizer import UnifiedMatchRecord


@dataclass
class HybridRankingResult:
    keyword_similarity: float
    semantic_similarity: Optional[float]
    external_research_relevance: Optional[float]
    overall_heuristic_ranking: float
    uniqueness_indicator: float
    ranking_explanation: str
    weights_used: Dict[str, float]
    local_matches: List[UnifiedMatchRecord]
    semantic_matches: List[UnifiedMatchRecord]
    external_publications: List[UnifiedMatchRecord]


def _compute_external_keyword_scores(
    query_title: str,
    query_abstract: str,
    publications: Sequence[dict],
) -> List[float]:
    """Compute TF-IDF cosine similarity (0..100) between query and retrieved external publications."""
    if not publications:
        return []

    norm_query = normalize_text(f"{query_title} {query_abstract}")
    pub_texts = [
        normalize_text(f"{pub.get('title', '')} {pub.get('abstract') or ''}")
        for pub in publications
    ]
    if not norm_query or not any(pub_texts):
        return [0.0] * len(publications)

    vectorizer = TfidfVectorizer(
        lowercase=False,
        stop_words=list(ENGLISH_STOPWORDS),
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=8000,
        token_pattern=r"(?u)\b[a-z0-9]+(?:-[a-z0-9]+)*\b",
    )
    try:
        matrix = vectorizer.fit_transform([norm_query] + pub_texts)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
        return [round(float(np.clip(s, 0.0, 1.0)) * 100.0, 2) for s in sims]
    except ValueError:
        return [0.0] * len(publications)


class HybridRankingEngine:
    """Combines normalized similarity signals across local and external sources."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def rank(
        self,
        query_title: str,
        query_abstract: str,
        local_tfidf: SimilarityAnalysisOutput,
        local_semantic_matches: Sequence[SemanticMatch],
        local_semantic_scores: Dict[str, float],
        semantic_available: bool,
        deduped_publications: Sequence[dict],
        semantic_engine: Optional[SemanticSimilarityEngine] = None,
        top_k: int = 5,
    ) -> HybridRankingResult:
        # 1. Build Unified Local Dataset Matches (preserving local TF-IDF + local semantic scores)
        w_lt = max(0.0, self.settings.HYBRID_WEIGHT_LOCAL_TFIDF)
        w_ls = max(0.0, self.settings.HYBRID_WEIGHT_LOCAL_SEMANTIC)

        local_unified: List[UnifiedMatchRecord] = []
        for m in local_tfidf.top_matches:
            sem_score = local_semantic_scores.get(m.project_id) if semantic_available else None
            if sem_score is not None and (w_lt + w_ls) > 0:
                combined_local = round((w_lt * m.similarity_percentage + w_ls * sem_score) / (w_lt + w_ls), 2)
                method_desc = (
                    f"TF-IDF ({m.similarity_percentage:.1f}%) + Semantic ({sem_score:.1f}%). {m.overlap_explanation}"
                )
            else:
                combined_local = m.similarity_percentage
                method_desc = f"TF-IDF ({m.similarity_percentage:.1f}%). {m.overlap_explanation}"

            local_unified.append(
                UnifiedMatchRecord(
                    record_id=m.project_id,
                    title=m.project_title,
                    abstract=m.project_abstract_snippet,
                    source_type="local_project",
                    source_name="Local Dataset",
                    tfidf_similarity=m.similarity_percentage,
                    semantic_similarity=sem_score,
                    combined_ranking_score=combined_local,
                    shared_terms=list(m.shared_terms),
                    explanation=method_desc,
                    overlap_label=m.overlap_label,
                )
            )

        local_unified.sort(key=lambda r: r.combined_ranking_score or 0.0, reverse=True)

        # 2. Build Unified Semantic Matches (from local dataset + external publications when semantic ready)
        tfidf_by_local_id = {m.project_id: m.similarity_percentage for m in local_tfidf.top_matches}
        semantic_unified: List[UnifiedMatchRecord] = []
        if semantic_available:
            for sm in local_semantic_matches:
                tfidf_val = tfidf_by_local_id.get(sm.project_id)
                theme_note = (
                    f"Meaning-based embedding similarity of {sm.semantic_similarity_percentage:.1f}% "
                    f"detected across title and abstract using {self.settings.SEMANTIC_MODEL_NAME}."
                )
                if tfidf_val is not None and sm.semantic_similarity_percentage - tfidf_val >= 12.0:
                    theme_note += f" Captures conceptual overlap beyond exact keyword matching (TF-IDF: {tfidf_val:.1f}%)."
                semantic_unified.append(
                    UnifiedMatchRecord(
                        record_id=sm.project_id,
                        title=sm.project_title,
                        abstract=sm.project_abstract[:240] + ("..." if len(sm.project_abstract) > 240 else ""),
                        source_type="local_project",
                        source_name="Local Dataset",
                        tfidf_similarity=tfidf_val,
                        semantic_similarity=sm.semantic_similarity_percentage,
                        combined_ranking_score=sm.semantic_similarity_percentage,
                        explanation=theme_note,
                        overlap_label=sm.overlap_label,
                    )
                )

        # 3. Score & Rank External Publications
        ext_keyword_scores = _compute_external_keyword_scores(query_title, query_abstract, deduped_publications)
        ext_semantic_scores: List[Optional[float]] = [None] * len(deduped_publications)
        if semantic_available and semantic_engine is not None and deduped_publications:
            query_vec = semantic_engine.encode_query_cached(query_title, query_abstract)
            if query_vec is not None:
                pairs = [(p.get("title", ""), p.get("abstract")) for p in deduped_publications]
                scored = semantic_engine.score_documents(query_vec, pairs)
                ext_semantic_scores = [float(v) for v in scored]

        w_es = max(0.0, self.settings.HYBRID_WEIGHT_EXT_SEMANTIC)
        w_er = max(0.0, self.settings.HYBRID_WEIGHT_EXT_RELEVANCE)

        external_unified: List[UnifiedMatchRecord] = []
        for idx, pub in enumerate(deduped_publications):
            kw_pct = ext_keyword_scores[idx] if idx < len(ext_keyword_scores) else 0.0
            rank_pos = max(1, int(pub.get("provider_rank", 1)))
            # Smooth bounded rank relevance signal (rank 1 -> 100, rank 5 -> 50)
            rank_signal = max(20.0, 100.0 - (rank_pos - 1) * 12.5)
            ext_rel = round(0.75 * kw_pct + 0.25 * rank_signal, 2)
            ext_sem = ext_semantic_scores[idx]

            if ext_sem is not None and (w_es + w_er) > 0:
                combined_ext = round((w_es * ext_sem + w_er * ext_rel) / (w_es + w_er), 2)
                expl = (
                    f"Indexed by {pub['source_provider']}. Semantic similarity: {ext_sem:.1f}%, "
                    f"keyword/query relevance: {ext_rel:.1f}%."
                )
            else:
                combined_ext = ext_rel
                expl = f"Indexed by {pub['source_provider']}. Keyword/query relevance: {ext_rel:.1f}%."

            if pub.get("also_indexed_in"):
                expl += f" Also matched via: {', '.join(pub['also_indexed_in'])}."

            pub_record = UnifiedMatchRecord(
                record_id=f"{pub['source_provider']}:{pub['provider_id']}",
                title=pub["title"],
                abstract=pub.get("abstract"),
                source_type="publication",
                source_name=pub["source_provider"],
                url=pub.get("url"),
                doi=pub.get("doi"),
                publication_date=pub.get("publication_date"),
                publication_year=pub.get("publication_year"),
                authors=list(pub.get("authors", [])),
                tfidf_similarity=kw_pct,
                semantic_similarity=ext_sem,
                external_relevance=ext_rel,
                combined_ranking_score=combined_ext,
                explanation=expl,
                also_indexed_in=list(pub.get("also_indexed_in", [])),
            )
            external_unified.append(pub_record)

            if ext_sem is not None and ext_sem >= self.settings.SEMANTIC_SIMILARITY_THRESHOLD * 100.0:
                semantic_unified.append(
                    UnifiedMatchRecord(
                        record_id=pub_record.record_id,
                        title=pub_record.title,
                        abstract=(
                            (pub_record.abstract[:240] + "...")
                            if pub_record.abstract and len(pub_record.abstract) > 240
                            else pub_record.abstract
                        ),
                        source_type="publication",
                        source_name=pub_record.source_name,
                        url=pub_record.url,
                        doi=pub_record.doi,
                        publication_date=pub_record.publication_date,
                        publication_year=pub_record.publication_year,
                        authors=pub_record.authors,
                        tfidf_similarity=kw_pct,
                        semantic_similarity=ext_sem,
                        external_relevance=ext_rel,
                        combined_ranking_score=ext_sem,
                        explanation=(
                            f"External scholarly match ({pub_record.source_name}) with {ext_sem:.1f}% "
                            f"semantic embedding similarity."
                        ),
                    )
                )

        external_unified.sort(key=lambda r: r.combined_ranking_score or 0.0, reverse=True)
        semantic_unified.sort(key=lambda r: r.semantic_similarity or 0.0, reverse=True)
        semantic_unified = semantic_unified[: max(top_k, 6)]

        # 4. Aggregate Component Metrics & Normalized Overall Heuristic Ranking
        keyword_similarity = local_tfidf.highest_similarity_percentage

        max_local_sem = max(local_semantic_scores.values()) if (semantic_available and local_semantic_scores) else None
        ext_sem_vals = [v for v in ext_semantic_scores if v is not None]
        max_ext_sem = max(ext_sem_vals) if ext_sem_vals else None

        sem_candidates = [v for v in (max_local_sem, max_ext_sem) if v is not None]
        semantic_similarity = round(max(sem_candidates), 2) if sem_candidates else None

        ext_rel_vals = [r.external_relevance for r in external_unified if r.external_relevance is not None]
        external_research_relevance = round(max(ext_rel_vals), 2) if ext_rel_vals else None

        active_components: List[Tuple[str, float, float]] = []
        if local_tfidf.reference_count > 0:
            active_components.append(("local_tfidf", w_lt, keyword_similarity))
        if max_local_sem is not None and local_tfidf.reference_count > 0:
            active_components.append(("local_semantic", w_ls, max_local_sem))
        if max_ext_sem is not None and external_unified:
            active_components.append(("external_semantic", w_es, max_ext_sem))
        if external_research_relevance is not None and external_unified:
            active_components.append(("external_relevance", w_er, external_research_relevance))

        total_active_weight = sum(w for _, w, _ in active_components)
        weights_used: Dict[str, float] = {}
        if total_active_weight > 0:
            weighted_sum = 0.0
            for name, raw_w, val in active_components:
                norm_w = round(raw_w / total_active_weight, 4)
                weights_used[name] = norm_w
                weighted_sum += norm_w * val
            overall_ranking = round(float(np.clip(weighted_sum, 0.0, 100.0)), 2)
        else:
            overall_ranking = 0.0

        uniqueness = round(float(max(0.0, min(100.0, 100.0 - overall_ranking))), 2)

        if weights_used:
            parts_desc = ", ".join(f"{k.replace('_', ' ')} ({v * 100:.0f}%)" for k, v in weights_used.items())
            ranking_explanation = (
                f"Weighted heuristic score normalized across active sources: {parts_desc}. "
                "Individual keyword, semantic, and external relevance scores remain separated for transparency."
            )
        else:
            ranking_explanation = (
                "No local reference records or external scholarly results were available for comparison."
            )

        return HybridRankingResult(
            keyword_similarity=round(keyword_similarity, 2),
            semantic_similarity=semantic_similarity,
            external_research_relevance=external_research_relevance,
            overall_heuristic_ranking=overall_ranking,
            uniqueness_indicator=uniqueness,
            ranking_explanation=ranking_explanation,
            weights_used=weights_used,
            local_matches=local_unified,
            semantic_matches=semantic_unified,
            external_publications=external_unified,
        )
