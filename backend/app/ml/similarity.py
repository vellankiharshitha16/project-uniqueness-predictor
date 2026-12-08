"""TF-IDF feature extraction and cosine similarity analysis engine."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.ml.preprocessing import ENGLISH_STOPWORDS, normalize_text, tokenize_text


@dataclass(frozen=True)
class ReferenceRecordInput:
    project_id: str
    project_title: str
    project_abstract: str
    overlap_label: Optional[str] = None


@dataclass
class SimilarityMatchResult:
    project_id: str
    project_title: str
    project_abstract_snippet: str
    similarity_percentage: float
    title_similarity_percentage: float
    abstract_similarity_percentage: float
    shared_terms: List[str]
    overlap_explanation: str
    overlap_label: Optional[str]


@dataclass
class SimilarityAnalysisOutput:
    reference_count: int
    related_count: int
    highest_similarity_percentage: float
    average_similarity_percentage: float
    uniqueness_indicator: float
    top_matches: List[SimilarityMatchResult]
    distribution_buckets: List[Tuple[str, int]]
    query_distinctive_terms: List[str]


def _make_snippet(text: str, max_chars: int = 240) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _build_vectorizer(max_features: int = 8000) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=False,  # Text is already normalized via preprocessing.normalize_text
        stop_words=list(ENGLISH_STOPWORDS),
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=max_features,
        token_pattern=r"(?u)\b[a-z0-9]+(?:-[a-z0-9]+)*\b",
    )


def _extract_shared_tfidf_terms(
    vectorizer: TfidfVectorizer,
    query_vec,
    doc_vec,
    top_k: int = 6,
) -> List[str]:
    """Identify the highest-contributing overlapping TF-IDF terms between query and document."""
    feature_names = vectorizer.get_feature_names_out()
    # Element-wise product of L2-normalized TF-IDF weights gives exact cosine contribution per term.
    contributions = query_vec.multiply(doc_vec).toarray().ravel()
    nonzero_indices = np.where(contributions > 0)[0]
    if len(nonzero_indices) == 0:
        return []

    sorted_indices = nonzero_indices[np.argsort(contributions[nonzero_indices])[::-1]]
    selected: List[str] = []
    for idx in sorted_indices:
        term = str(feature_names[idx])
        # Avoid redundant sub-tokens if a parent bigram or identical unigram is already listed.
        if term not in selected:
            selected.append(term)
        if len(selected) >= top_k:
            break
    return selected


def _extract_query_distinctive_terms(
    vectorizer: TfidfVectorizer,
    query_vec,
    top_k: int = 8,
) -> List[str]:
    """Extract highest-weight TF-IDF terms from the submitted project."""
    feature_names = vectorizer.get_feature_names_out()
    weights = query_vec.toarray().ravel()
    nonzero_indices = np.where(weights > 0)[0]
    if len(nonzero_indices) == 0:
        return []
    sorted_indices = nonzero_indices[np.argsort(weights[nonzero_indices])[::-1]]
    return [str(feature_names[idx]) for idx in sorted_indices[:top_k]]


def _build_overlap_explanation(
    overall_pct: float,
    title_pct: float,
    abstract_pct: float,
    shared_terms: List[str],
) -> str:
    if shared_terms:
        terms_text = ", ".join(shared_terms[:5])
        if title_pct >= 25.0 and abstract_pct >= 20.0:
            return f"Overlap in both title ({title_pct:.1f}%) and abstract ({abstract_pct:.1f}%) around: {terms_text}."
        if title_pct >= 25.0:
            return f"Strong title terminology alignment ({title_pct:.1f}%) around: {terms_text}."
        return f"Shared technical vocabulary ({overall_pct:.1f}% combined similarity) involving: {terms_text}."
    if overall_pct > 0:
        return "Minor lexical overlap detected in secondary terminology."
    return "No meaningful TF-IDF term overlap detected."


def _compute_distribution(similarities_pct: np.ndarray) -> List[Tuple[str, int]]:
    """Bucket similarity percentages into fixed monochromatic histogram ranges."""
    ranges = [
        ("0-10%", 0.0, 10.0),
        ("10-20%", 10.0, 20.0),
        ("20-35%", 20.0, 35.0),
        ("35-50%", 35.0, 50.0),
        ("50-75%", 50.0, 75.0),
        ("75-100%", 75.0, 100.01),
    ]
    buckets: List[Tuple[str, int]] = []
    for label, low, high in ranges:
        count = int(np.sum((similarities_pct >= low) & (similarities_pct < high)))
        buckets.append((label, count))
    return buckets


class SimilarityEngine:
    """Computes title, abstract, and combined TF-IDF cosine similarity against reference records."""

    TITLE_WEIGHT = 0.30
    ABSTRACT_WEIGHT = 0.70

    def analyze(
        self,
        query_title: str,
        query_abstract: str,
        references: Sequence[ReferenceRecordInput],
        top_k: int = 5,
        related_threshold: float = 0.15,
    ) -> SimilarityAnalysisOutput:
        norm_q_title = normalize_text(query_title)
        norm_q_abstract = normalize_text(query_abstract)

        if not references:
            distinctive = tokenize_text(f"{norm_q_title} {norm_q_abstract}", remove_stopwords=True)[:8]
            return SimilarityAnalysisOutput(
                reference_count=0,
                related_count=0,
                highest_similarity_percentage=0.0,
                average_similarity_percentage=0.0,
                uniqueness_indicator=100.0,
                top_matches=[],
                distribution_buckets=_compute_distribution(np.array([], dtype=float)),
                query_distinctive_terms=distinctive,
            )

        ref_norm_titles = [normalize_text(r.project_title) for r in references]
        ref_norm_abstracts = [normalize_text(r.project_abstract) for r in references]
        ref_norm_combined = [
            f"{t} {a}".strip() for t, a in zip(ref_norm_titles, ref_norm_abstracts)
        ]
        query_combined = f"{norm_q_title} {norm_q_abstract}".strip()

        # Fit separate TF-IDF vectorizers on title and abstract so title vs abstract
        # contributions remain cleanly distinguishable, plus a combined vectorizer for shared-term attribution.
        title_vectorizer = _build_vectorizer(max_features=3000)
        abstract_vectorizer = _build_vectorizer(max_features=8000)
        combined_vectorizer = _build_vectorizer(max_features=10000)

        # Fallback if a corpus has only stopwords after filtering.
        try:
            ref_title_matrix = title_vectorizer.fit_transform(ref_norm_titles)
            q_title_vec = title_vectorizer.transform([norm_q_title])
            title_sims = cosine_similarity(q_title_vec, ref_title_matrix).ravel()
        except ValueError:
            title_sims = np.zeros(len(references), dtype=float)

        try:
            ref_abstract_matrix = abstract_vectorizer.fit_transform(ref_norm_abstracts)
            q_abstract_vec = abstract_vectorizer.transform([norm_q_abstract])
            abstract_sims = cosine_similarity(q_abstract_vec, ref_abstract_matrix).ravel()
        except ValueError:
            abstract_sims = np.zeros(len(references), dtype=float)

        try:
            ref_combined_matrix = combined_vectorizer.fit_transform(ref_norm_combined)
            q_combined_vec = combined_vectorizer.transform([query_combined])
            combined_sims = cosine_similarity(q_combined_vec, ref_combined_matrix).ravel()
            has_combined_vocab = True
        except ValueError:
            combined_sims = np.zeros(len(references), dtype=float)
            has_combined_vocab = False

        # Weighted blend preserves separate title & abstract signals while accounting for cross-field matches.
        weighted_sims = np.clip(
            0.25 * title_sims + 0.55 * abstract_sims + 0.20 * combined_sims,
            0.0,
            1.0,
        )

        # If combined similarity is 1.0 (exact match in title & abstract), ensure score reflects 1.0.
        exact_mask = (title_sims > 0.999) & (abstract_sims > 0.999)
        weighted_sims[exact_mask] = 1.0

        sims_pct = np.round(weighted_sims * 100.0, 2)
        title_pcts = np.round(np.clip(title_sims, 0.0, 1.0) * 100.0, 2)
        abstract_pcts = np.round(np.clip(abstract_sims, 0.0, 1.0) * 100.0, 2)

        highest_pct = float(np.max(sims_pct)) if len(sims_pct) > 0 else 0.0
        average_pct = float(np.round(np.mean(sims_pct), 2)) if len(sims_pct) > 0 else 0.0
        uniqueness = float(round(max(0.0, min(100.0, 100.0 - highest_pct)), 2))
        related_count = int(np.sum(weighted_sims >= related_threshold))

        ranked_indices = np.argsort(weighted_sims)[::-1][:top_k]
        top_matches: List[SimilarityMatchResult] = []
        for idx in ranked_indices:
            ref = references[int(idx)]
            sim_val = float(sims_pct[idx])
            if sim_val <= 0.0 and len(top_matches) > 0:
                continue
            shared_terms: List[str] = []
            if has_combined_vocab:
                shared_terms = _extract_shared_tfidf_terms(
                    combined_vectorizer,
                    q_combined_vec,
                    ref_combined_matrix[int(idx)],
                    top_k=6,
                )
            explanation = _build_overlap_explanation(
                overall_pct=sim_val,
                title_pct=float(title_pcts[idx]),
                abstract_pct=float(abstract_pcts[idx]),
                shared_terms=shared_terms,
            )
            top_matches.append(
                SimilarityMatchResult(
                    project_id=ref.project_id,
                    project_title=ref.project_title,
                    project_abstract_snippet=_make_snippet(ref.project_abstract),
                    similarity_percentage=sim_val,
                    title_similarity_percentage=float(title_pcts[idx]),
                    abstract_similarity_percentage=float(abstract_pcts[idx]),
                    shared_terms=shared_terms,
                    overlap_explanation=explanation,
                    overlap_label=ref.overlap_label,
                )
            )

        distinctive_terms = (
            _extract_query_distinctive_terms(combined_vectorizer, q_combined_vec, top_k=8)
            if has_combined_vocab
            else tokenize_text(query_combined, remove_stopwords=True)[:8]
        )

        return SimilarityAnalysisOutput(
            reference_count=len(references),
            related_count=related_count,
            highest_similarity_percentage=round(highest_pct, 2),
            average_similarity_percentage=average_pct,
            uniqueness_indicator=uniqueness,
            top_matches=top_matches,
            distribution_buckets=_compute_distribution(sims_pct),
            query_distinctive_terms=distinctive_terms,
        )
