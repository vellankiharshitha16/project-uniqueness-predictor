"""Semantic embedding generation and cosine similarity using Sentence Transformers."""

import hashlib
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.exceptions import ValidationAppError
from app.database.repository import ProjectRepository
from app.ml.similarity import ReferenceRecordInput

logger = logging.getLogger(__name__)


def _content_hash(title: str, abstract: str) -> str:
    payload = f"{title.strip()}\n{abstract.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _compose_document_text(title: str, abstract: Optional[str]) -> str:
    clean_title = (title or "").strip()
    clean_abs = (abstract or "").strip()
    if clean_title and clean_abs:
        return f"{clean_title}. {clean_abs}"
    return clean_title or clean_abs


@dataclass
class SemanticMatch:
    project_id: str
    project_title: str
    project_abstract: str
    semantic_similarity_percentage: float
    overlap_label: Optional[str] = None


@dataclass
class SemanticStatus:
    enabled: bool
    available: bool
    state: str  # disabled | not_loaded | loading | ready | unavailable
    model_name: str
    message: str
    cached_embeddings_count: int = 0
    error_detail: Optional[str] = None


class SemanticSimilarityEngine:
    """
    Domain-neutral semantic similarity engine backed by sentence-transformers/all-MiniLM-L6-v2.

    Supports lazy loading, SQLite embedding persistence for reference records,
    in-memory LRU caching for queries, and graceful degradation if unavailable.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        enabled: bool = True,
        lazy_load: bool = True,
        query_cache_size: int = 128,
    ) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self.lazy_load = lazy_load
        self._lock = threading.Lock()
        self._model = None
        self._state: str = "disabled" if not enabled else "not_loaded"
        self._error_detail: Optional[str] = None
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._query_cache_size = query_cache_size

        if self.enabled and not self.lazy_load:
            self.ensure_loaded()

    def _load_model_backend(self):
        """Separated for clean unit testing and dependency injection."""
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name)

    def ensure_loaded(self) -> bool:
        """Lazily initialize the SentenceTransformer model once in a thread-safe manner."""
        if not self.enabled:
            self._state = "disabled"
            return False

        if self._model is not None and self._state == "ready":
            return True

        with self._lock:
            if self._model is not None and self._state == "ready":
                return True
            if self._state == "unavailable":
                return False

            self._state = "loading"
            self._error_detail = None
            try:
                logger.info("Loading semantic embedding model '%s'...", self.model_name)
                self._model = self._load_model_backend()
                self._state = "ready"
                logger.info("Semantic embedding model '%s' loaded successfully.", self.model_name)
                return True
            except Exception as exc:
                self._model = None
                self._state = "unavailable"
                self._error_detail = f"{type(exc).__name__}: model could not be initialized."
                logger.warning("Semantic embedding model unavailable: %s", exc)
                return False

    def reset_availability(self) -> None:
        """Allow retrying model load after a transient failure."""
        with self._lock:
            self._model = None
            self._error_detail = None
            self._state = "disabled" if not self.enabled else "not_loaded"

    def get_status(self, repository: Optional[ProjectRepository] = None) -> SemanticStatus:
        cached_count = repository.count_cached_embeddings(self.model_name) if repository else 0
        if not self.enabled:
            return SemanticStatus(
                enabled=False,
                available=False,
                state="disabled",
                model_name=self.model_name,
                message="Semantic similarity is disabled in configuration.",
                cached_embeddings_count=cached_count,
            )

        if self._state == "ready" and self._model is not None:
            return SemanticStatus(
                enabled=True,
                available=True,
                state="ready",
                model_name=self.model_name,
                message=f"Semantic embedding model '{self.model_name}' is loaded and ready.",
                cached_embeddings_count=cached_count,
            )

        if self._state == "not_loaded":
            return SemanticStatus(
                enabled=True,
                available=False,
                state="not_loaded",
                model_name=self.model_name,
                message=(
                    f"Semantic model '{self.model_name}' uses lazy initialization and will load on first semantic analysis."
                ),
                cached_embeddings_count=cached_count,
            )

        if self._state == "loading":
            return SemanticStatus(
                enabled=True,
                available=False,
                state="loading",
                model_name=self.model_name,
                message=f"Semantic model '{self.model_name}' is currently initializing.",
                cached_embeddings_count=cached_count,
            )

        return SemanticStatus(
            enabled=True,
            available=False,
            state="unavailable",
            model_name=self.model_name,
            message="Semantic embedding model is unavailable; TF-IDF keyword analysis remains operational.",
            cached_embeddings_count=cached_count,
            error_detail=self._error_detail,
        )

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a list of texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        cleaned = [t.strip() for t in texts]
        if any(not t for t in cleaned):
            raise ValidationAppError("Cannot generate semantic embeddings for empty text.")

        if not self.ensure_loaded() or self._model is None:
            raise RuntimeError("Semantic embedding model is unavailable.")

        embeddings = self._model.encode(
            cleaned,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        # Ensure L2 normalization even for mocked encoders.
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (arr / norms).astype(np.float32)

    def encode_query_cached(self, title: str, abstract: str) -> Optional[np.ndarray]:
        """Encode query text using an in-memory LRU cache; returns None if model unavailable."""
        text = _compose_document_text(title, abstract)
        if not text:
            raise ValidationAppError("Cannot generate semantic embedding for empty query.")

        key = hashlib.sha256(f"{self.model_name}:{text}".encode("utf-8")).hexdigest()
        if key in self._query_cache:
            self._query_cache.move_to_end(key)
            return self._query_cache[key]

        if not self.ensure_loaded():
            return None

        vec = self.encode_texts([text])[0]
        self._query_cache[key] = vec
        if len(self._query_cache) > self._query_cache_size:
            self._query_cache.popitem(last=False)
        return vec

    def get_or_compute_reference_embeddings(
        self,
        references: Sequence[ReferenceRecordInput],
        repository: Optional[ProjectRepository] = None,
    ) -> Tuple[Optional[np.ndarray], bool]:
        """
        Return stacked float32 embeddings for references, reading/writing SQLite cache.
        Returns (matrix_or_None, model_ready_bool).
        """
        if not references:
            return np.empty((0, 0), dtype=np.float32), self.ensure_loaded()

        if not self.ensure_loaded():
            return None, False

        cached_map: Dict[str, Tuple[str, int, bytes]] = (
            repository.get_cached_embeddings(self.model_name) if repository else {}
        )

        ordered_vectors: List[Optional[np.ndarray]] = [None] * len(references)
        missing_indices: List[int] = []
        missing_texts: List[str] = []
        missing_hashes: List[str] = []

        for idx, ref in enumerate(references):
            doc_hash = _content_hash(ref.project_title, ref.project_abstract)
            cached = cached_map.get(ref.project_id)
            if cached and cached[0] == doc_hash and len(cached[2]) > 0:
                vec = np.frombuffer(cached[2], dtype=np.float32).copy()
                if vec.size == cached[1]:
                    ordered_vectors[idx] = vec
                    continue

            missing_indices.append(idx)
            missing_texts.append(_compose_document_text(ref.project_title, ref.project_abstract))
            missing_hashes.append(doc_hash)

        if missing_indices:
            computed = self.encode_texts(missing_texts)
            to_persist: List[Tuple[str, str, str, int, bytes]] = []
            for local_pos, ref_idx in enumerate(missing_indices):
                vec = computed[local_pos]
                ordered_vectors[ref_idx] = vec
                ref = references[ref_idx]
                to_persist.append((
                    ref.project_id,
                    self.model_name,
                    missing_hashes[local_pos],
                    int(vec.shape[0]),
                    vec.tobytes(),
                ))
            if repository and to_persist:
                repository.upsert_embeddings(to_persist)

        matrix = np.vstack([vec for vec in ordered_vectors if vec is not None]).astype(np.float32)
        return matrix, True

    def score_documents(
        self,
        query_vec: np.ndarray,
        titles_and_abstracts: Sequence[Tuple[str, Optional[str]]],
    ) -> np.ndarray:
        """Compute cosine similarity percentages (0..100) against arbitrary external texts."""
        if not titles_and_abstracts:
            return np.empty(0, dtype=float)
        texts = [_compose_document_text(t, a) or "untitled" for t, a in titles_and_abstracts]
        doc_matrix = self.encode_texts(texts)
        sims = np.clip(doc_matrix @ query_vec, 0.0, 1.0)
        return np.round(sims * 100.0, 2)

    def rank_local_references(
        self,
        query_title: str,
        query_abstract: str,
        references: Sequence[ReferenceRecordInput],
        repository: Optional[ProjectRepository] = None,
        top_k: int = 5,
    ) -> Tuple[List[SemanticMatch], Dict[str, float], bool]:
        """
        Compute semantic similarities against all stored reference records.
        Returns (top_matches, {project_id: similarity_pct}, model_available).
        """
        if not self.enabled or not self.ensure_loaded():
            return [], {}, False

        if not references:
            return [], {}, True

        query_vec = self.encode_query_cached(query_title, query_abstract)
        if query_vec is None:
            return [], {}, False

        ref_matrix, ok = self.get_or_compute_reference_embeddings(references, repository=repository)
        if not ok or ref_matrix is None or ref_matrix.size == 0:
            return [], {}, False

        sims = np.clip(ref_matrix @ query_vec, 0.0, 1.0)
        sims_pct = np.round(sims * 100.0, 2)

        score_by_id = {
            references[i].project_id: float(sims_pct[i])
            for i in range(len(references))
        }

        ranked_indices = np.argsort(sims_pct)[::-1][:top_k]
        top_matches: List[SemanticMatch] = []
        for idx in ranked_indices:
            pct = float(sims_pct[int(idx)])
            if pct <= 0.0:
                continue
            ref = references[int(idx)]
            top_matches.append(
                SemanticMatch(
                    project_id=ref.project_id,
                    project_title=ref.project_title,
                    project_abstract=ref.project_abstract,
                    semantic_similarity_percentage=pct,
                    overlap_label=ref.overlap_label,
                )
            )

        return top_matches, score_by_id, True
