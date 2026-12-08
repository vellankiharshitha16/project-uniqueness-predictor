"""Normalization and cross-provider deduplication for local and external matches."""

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from app.ml.preprocessing import normalize_text
from app.research.providers import RawPublicationRecord, normalize_doi


@dataclass
class UnifiedMatchRecord:
    """Common internal representation for both local projects and external publications."""

    record_id: str
    title: str
    abstract: Optional[str]
    source_type: str  # local_project | publication
    source_name: str  # Local Dataset | OpenAlex | Crossref | arXiv
    url: Optional[str] = None
    doi: Optional[str] = None
    publication_date: Optional[str] = None
    publication_year: Optional[int] = None
    authors: List[str] = field(default_factory=list)
    tfidf_similarity: Optional[float] = None
    semantic_similarity: Optional[float] = None
    external_relevance: Optional[float] = None
    combined_ranking_score: Optional[float] = None
    shared_terms: List[str] = field(default_factory=list)
    explanation: str = ""
    overlap_label: Optional[str] = None
    also_indexed_in: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to JSON-friendly dict omitting None optional fields where unavailable."""
        data: Dict[str, Any] = {
            "record_id": self.record_id,
            "title": self.title,
            "source_type": self.source_type,
            "source_name": self.source_name,
            "explanation": self.explanation,
        }
        if self.abstract:
            data["abstract"] = self.abstract
        if self.url:
            data["url"] = self.url
        if self.doi:
            data["doi"] = self.doi
        if self.publication_date:
            data["publication_date"] = self.publication_date
        if self.publication_year is not None:
            data["publication_year"] = self.publication_year
        if self.authors:
            data["authors"] = self.authors
        if self.tfidf_similarity is not None:
            data["tfidf_similarity"] = self.tfidf_similarity
        if self.semantic_similarity is not None:
            data["semantic_similarity"] = self.semantic_similarity
        if self.external_relevance is not None:
            data["external_relevance"] = self.external_relevance
        if self.combined_ranking_score is not None:
            data["combined_ranking_score"] = self.combined_ranking_score
        if self.shared_terms:
            data["shared_terms"] = self.shared_terms
        if self.overlap_label:
            data["overlap_label"] = self.overlap_label
        if self.also_indexed_in:
            data["also_indexed_in"] = self.also_indexed_in
        return data


def _canonical_publication_key(record: RawPublicationRecord) -> str:
    doi = normalize_doi(record.doi)
    if doi:
        return f"doi:{doi}"
    norm_title = normalize_text(record.title)
    if norm_title:
        digest = hashlib.sha256(norm_title.encode("utf-8")).hexdigest()[:20]
        return f"title:{digest}"
    return f"prov:{record.source_provider.lower()}:{record.provider_id}"


def deduplicate_publications(raw_records: Sequence[RawPublicationRecord]) -> List[dict]:
    """
    Deduplicate publications across OpenAlex, Crossref, and arXiv using:
    1. Normalized DOI
    2. Provider ID
    3. Normalized title matching
    Merges complementary metadata (e.g., abstract from OpenAlex/arXiv + DOI from Crossref).
    """
    deduped: List[dict] = []
    doi_index: Dict[str, int] = {}
    provider_id_index: Dict[str, int] = {}
    title_index: Dict[str, int] = {}

    for rec in raw_records:
        doi = normalize_doi(rec.doi)
        prov_key = f"{rec.source_provider.lower()}:{rec.provider_id}"
        norm_title = normalize_text(rec.title)

        existing_idx: Optional[int] = None
        if doi and doi in doi_index:
            existing_idx = doi_index[doi]
        elif prov_key in provider_id_index:
            existing_idx = provider_id_index[prov_key]
        elif norm_title and norm_title in title_index:
            existing_idx = title_index[norm_title]

        if existing_idx is not None:
            target = deduped[existing_idx]
            if not target["doi"] and doi:
                target["doi"] = doi
                doi_index[doi] = existing_idx
            if not target["abstract"] and rec.abstract:
                target["abstract"] = rec.abstract
            if not target["authors"] and rec.authors:
                target["authors"] = list(rec.authors)
            if target["publication_year"] is None and rec.publication_year is not None:
                target["publication_year"] = rec.publication_year
            if not target["publication_date"] and rec.publication_date:
                target["publication_date"] = rec.publication_date
            if not target["url"] and rec.url:
                target["url"] = rec.url
            if rec.source_provider not in target["also_indexed_in"] and rec.source_provider != target["source_provider"]:
                target["also_indexed_in"].append(rec.source_provider)
            # Keep best (lowest) provider rank
            target["provider_rank"] = min(target["provider_rank"], rec.provider_rank)
            continue

        item = {
            "canonical_key": _canonical_publication_key(rec),
            "provider_id": rec.provider_id,
            "source_provider": rec.source_provider,
            "title": rec.title,
            "abstract": rec.abstract,
            "authors": list(rec.authors),
            "publication_year": rec.publication_year,
            "publication_date": rec.publication_date,
            "doi": doi,
            "url": rec.url,
            "provider_rank": rec.provider_rank,
            "also_indexed_in": [],
            "metadata": dict(rec.metadata),
        }
        idx = len(deduped)
        deduped.append(item)
        if doi:
            doi_index[doi] = idx
        provider_id_index[prov_key] = idx
        if norm_title:
            title_index[norm_title] = idx

    return deduped
