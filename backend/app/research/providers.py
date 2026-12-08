"""Official external scholarly research API providers (OpenAlex, Crossref, arXiv)."""

import asyncio
import hashlib
import html
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import quote_plus

import httpx

from app.core.config import Settings
from app.database.repository import ProjectRepository
from app.ml.preprocessing import ENGLISH_STOPWORDS, normalize_text, tokenize_text

logger = logging.getLogger(__name__)

TAG_STRIP_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")

ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


def clean_markup_text(raw: Optional[str]) -> Optional[str]:
    """Strip JATS/HTML/XML tags and collapse whitespace cleanly."""
    if not raw or not isinstance(raw, str):
        return None
    unescaped = html.unescape(raw)
    stripped = TAG_STRIP_RE.sub(" ", unescaped)
    cleaned = WHITESPACE_RE.sub(" ", stripped).strip()
    return cleaned if cleaned else None


def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> Optional[str]:
    """Reconstruct plaintext abstract from OpenAlex abstract_inverted_index JSON."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return None
    pairs: List[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pairs.append((pos, str(word)))
    if not pairs:
        return None
    pairs.sort(key=lambda item: item[0])
    text = " ".join(word for _, word in pairs)
    return WHITESPACE_RE.sub(" ", text).strip() or None


def normalize_doi(raw_doi: Optional[str]) -> Optional[str]:
    if not raw_doi or not isinstance(raw_doi, str):
        return None
    cleaned = raw_doi.strip()
    cleaned = re.sub(r"^https?://(dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().lower()
    return cleaned if cleaned else None


def build_research_query(title: str, abstract: str = "", max_terms: int = 10) -> str:
    """
    Generate a clean, domain-neutral search query from a project title and abstract.
    Preserves title keywords and supplements with top non-stopword abstract terms.
    """
    norm_title = normalize_text(title)
    title_tokens = [tok for tok in tokenize_text(norm_title, remove_stopwords=True)]

    seen: set[str] = set()
    ordered_terms: List[str] = []
    for tok in title_tokens:
        if tok not in seen:
            seen.add(tok)
            ordered_terms.append(tok)

    if abstract:
        norm_abs = normalize_text(abstract)
        abs_tokens = tokenize_text(norm_abs, remove_stopwords=True)
        freq: Dict[str, int] = {}
        for tok in abs_tokens:
            if tok not in ENGLISH_STOPWORDS and len(tok) > 2:
                freq[tok] = freq.get(tok, 0) + 1
        ranked_abs = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
        for tok, _ in ranked_abs:
            if tok not in seen:
                seen.add(tok)
                ordered_terms.append(tok)
            if len(ordered_terms) >= max_terms:
                break

    if not ordered_terms:
        fallback = WHITESPACE_RE.sub(" ", title.strip())
        return fallback[:140]
    return " ".join(ordered_terms[:max_terms])


@dataclass
class RawPublicationRecord:
    """Intermediate normalized-by-provider publication record before cross-provider deduplication."""

    provider_id: str
    source_provider: str  # OpenAlex | Crossref | arXiv
    title: str
    abstract: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    publication_year: Optional[int] = None
    publication_date: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    provider_rank: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProviderFetchResult:
    """Result and live status from querying one external scholarly provider."""

    provider: str
    status: str  # success | empty | timeout | rate_limited | error | disabled | cached
    records: List[RawPublicationRecord] = field(default_factory=list)
    message: str = ""
    latency_ms: float = 0.0
    from_cache: bool = False


class BaseResearchProvider:
    name: str = "Base"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _headers(self) -> Dict[str, str]:
        contact = self.settings.RESEARCH_CONTACT_EMAIL
        ua = (
            f"ProjectUniquenessPredictor/2.0 (mailto:{contact})"
            if contact
            else "ProjectUniquenessPredictor/2.0 (academic-research-screening)"
        )
        return {"User-Agent": ua, "Accept": "application/json, application/atom+xml;q=0.9"}

    async def search(self, client: httpx.AsyncClient, query: str, max_results: int) -> ProviderFetchResult:
        raise NotImplementedError


class OpenAlexProvider(BaseResearchProvider):
    name = "OpenAlex"
    BASE_URL = "https://api.openalex.org/works"

    async def search(self, client: httpx.AsyncClient, query: str, max_results: int) -> ProviderFetchResult:
        t0 = time.perf_counter()
        params: Dict[str, Any] = {
            "search": query,
            "per-page": max_results,
            "select": "id,doi,title,display_name,publication_year,publication_date,abstract_inverted_index,authorships,primary_location,type",
        }
        if self.settings.OPENALEX_API_KEY:
            params["api_key"] = self.settings.OPENALEX_API_KEY
        elif self.settings.RESEARCH_CONTACT_EMAIL:
            params["mailto"] = self.settings.RESEARCH_CONTACT_EMAIL

        try:
            resp = await client.get(self.BASE_URL, params=params, headers=self._headers())
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 429:
                return ProviderFetchResult(
                    provider=self.name,
                    status="rate_limited",
                    message="OpenAlex rate limit reached; try again shortly.",
                    latency_ms=latency,
                )
            if resp.status_code >= 400:
                return ProviderFetchResult(
                    provider=self.name,
                    status="error",
                    message=f"OpenAlex returned HTTP {resp.status_code}.",
                    latency_ms=latency,
                )

            payload = resp.json()
            results = payload.get("results") or []
            records: List[RawPublicationRecord] = []
            for rank_idx, item in enumerate(results, start=1):
                title = clean_markup_text(item.get("title") or item.get("display_name"))
                if not title:
                    continue
                doi = normalize_doi(item.get("doi"))
                raw_id = str(item.get("id") or f"openalex-{rank_idx}")
                provider_id = raw_id.replace("https://openalex.org/", "")
                abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))

                authors: List[str] = []
                for auth in (item.get("authorships") or [])[:8]:
                    author_obj = auth.get("author") or {}
                    name = author_obj.get("display_name")
                    if name:
                        authors.append(str(name))

                primary_loc = item.get("primary_location") or {}
                landing_url = primary_loc.get("landing_page_url") or (
                    f"https://doi.org/{doi}" if doi else raw_id
                )

                records.append(
                    RawPublicationRecord(
                        provider_id=provider_id,
                        source_provider=self.name,
                        title=title,
                        abstract=abstract,
                        authors=authors,
                        publication_year=item.get("publication_year"),
                        publication_date=item.get("publication_date"),
                        doi=doi,
                        url=landing_url,
                        provider_rank=rank_idx,
                        metadata={"work_type": item.get("type")},
                    )
                )

            status = "success" if records else "empty"
            msg = f"Retrieved {len(records)} publication(s) from OpenAlex." if records else "No matching OpenAlex works found."
            return ProviderFetchResult(
                provider=self.name,
                status=status,
                records=records,
                message=msg,
                latency_ms=latency,
            )
        except httpx.TimeoutException:
            return ProviderFetchResult(
                provider=self.name,
                status="timeout",
                message="OpenAlex request timed out.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            logger.warning("OpenAlex query error: %s", type(exc).__name__)
            return ProviderFetchResult(
                provider=self.name,
                status="error",
                message="OpenAlex returned an invalid or unreachable response.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )


class CrossrefProvider(BaseResearchProvider):
    name = "Crossref"
    BASE_URL = "https://api.crossref.org/works"

    async def search(self, client: httpx.AsyncClient, query: str, max_results: int) -> ProviderFetchResult:
        t0 = time.perf_counter()
        params: Dict[str, Any] = {
            "query.bibliographic": query,
            "rows": max_results,
            "select": "DOI,title,author,abstract,published-print,published-online,created,URL,type",
        }
        if self.settings.RESEARCH_CONTACT_EMAIL:
            params["mailto"] = self.settings.RESEARCH_CONTACT_EMAIL

        try:
            resp = await client.get(self.BASE_URL, params=params, headers=self._headers())
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 429:
                return ProviderFetchResult(
                    provider=self.name,
                    status="rate_limited",
                    message="Crossref rate limit reached.",
                    latency_ms=latency,
                )
            if resp.status_code >= 400:
                return ProviderFetchResult(
                    provider=self.name,
                    status="error",
                    message=f"Crossref returned HTTP {resp.status_code}.",
                    latency_ms=latency,
                )

            payload = resp.json()
            items = (payload.get("message") or {}).get("items") or []
            records: List[RawPublicationRecord] = []

            for rank_idx, item in enumerate(items, start=1):
                titles = item.get("title") or []
                raw_title = titles[0] if isinstance(titles, list) and titles else None
                title = clean_markup_text(raw_title)
                if not title:
                    continue

                doi = normalize_doi(item.get("DOI"))
                provider_id = doi or f"crossref-{rank_idx}"
                abstract = clean_markup_text(item.get("abstract"))

                authors: List[str] = []
                for auth in (item.get("author") or [])[:8]:
                    given = str(auth.get("given") or "").strip()
                    family = str(auth.get("family") or "").strip()
                    full = f"{given} {family}".strip() or str(auth.get("name") or "").strip()
                    if full:
                        authors.append(full)

                pub_year: Optional[int] = None
                pub_date: Optional[str] = None
                for date_key in ("published-print", "published-online", "created"):
                    date_obj = item.get(date_key) or {}
                    parts = date_obj.get("date-parts")
                    if isinstance(parts, list) and parts and isinstance(parts[0], list) and parts[0]:
                        year_val = parts[0][0]
                        if isinstance(year_val, int):
                            pub_year = year_val
                            pub_date = "-".join(str(p).zfill(2) for p in parts[0][:3])
                            break

                url = item.get("URL") or (f"https://doi.org/{doi}" if doi else None)
                records.append(
                    RawPublicationRecord(
                        provider_id=provider_id,
                        source_provider=self.name,
                        title=title,
                        abstract=abstract,
                        authors=authors,
                        publication_year=pub_year,
                        publication_date=pub_date,
                        doi=doi,
                        url=url,
                        provider_rank=rank_idx,
                        metadata={"work_type": item.get("type")},
                    )
                )

            status = "success" if records else "empty"
            msg = f"Retrieved {len(records)} publication(s) from Crossref." if records else "No matching Crossref records found."
            return ProviderFetchResult(
                provider=self.name,
                status=status,
                records=records,
                message=msg,
                latency_ms=latency,
            )
        except httpx.TimeoutException:
            return ProviderFetchResult(
                provider=self.name,
                status="timeout",
                message="Crossref request timed out.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            logger.warning("Crossref query error: %s", type(exc).__name__)
            return ProviderFetchResult(
                provider=self.name,
                status="error",
                message="Crossref returned an invalid or unreachable response.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )


class ArxivProvider(BaseResearchProvider):
    name = "arXiv"
    BASE_URL = "https://export.arxiv.org/api/query"

    def _build_arxiv_search_query(self, query: str) -> str:
        # Use all: field across all arXiv subject domains (no CS/AI restriction),
        # joining top domain terms with OR under relevance sorting so synonyms don't zero-out recall.
        tokens = [tok for tok in re.findall(r"[a-zA-Z0-9-]+", query) if len(tok) > 2][:6]
        if not tokens:
            return f"all:{quote_plus(query)}"
        if len(tokens) == 1:
            return f"all:{tokens[0]}"
        return " OR ".join(f"all:{tok}" for tok in tokens)

    async def search(self, client: httpx.AsyncClient, query: str, max_results: int) -> ProviderFetchResult:
        t0 = time.perf_counter()
        params = {
            "search_query": self._build_arxiv_search_query(query),
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        try:
            resp = await client.get(self.BASE_URL, params=params, headers=self._headers())
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 429:
                return ProviderFetchResult(
                    provider=self.name,
                    status="rate_limited",
                    message="arXiv rate limit reached.",
                    latency_ms=latency,
                )
            if resp.status_code >= 400:
                return ProviderFetchResult(
                    provider=self.name,
                    status="error",
                    message=f"arXiv returned HTTP {resp.status_code}.",
                    latency_ms=latency,
                )

            root = ET.fromstring(resp.text)
            entries = root.findall("atom:entry", ATOM_NS)
            records: List[RawPublicationRecord] = []

            for rank_idx, entry in enumerate(entries, start=1):
                id_el = entry.find("atom:id", ATOM_NS)
                title_el = entry.find("atom:title", ATOM_NS)
                summary_el = entry.find("atom:summary", ATOM_NS)
                published_el = entry.find("atom:published", ATOM_NS)
                doi_el = entry.find("arxiv:doi", ATOM_NS)
                prim_cat_el = entry.find("arxiv:primary_category", ATOM_NS)

                raw_url = id_el.text.strip() if id_el is not None and id_el.text else None
                title = clean_markup_text(title_el.text if title_el is not None else None)
                if not title or not raw_url:
                    continue
                # arXiv returns an error entry if query syntax fails
                if title.lower() == "error":
                    continue

                provider_id = raw_url.split("/abs/")[-1]
                abstract = clean_markup_text(summary_el.text if summary_el is not None else None)
                doi = normalize_doi(doi_el.text if doi_el is not None else None)

                authors: List[str] = []
                for author_el in entry.findall("atom:author", ATOM_NS)[:8]:
                    name_el = author_el.find("atom:name", ATOM_NS)
                    if name_el is not None and name_el.text:
                        authors.append(name_el.text.strip())

                pub_date: Optional[str] = None
                pub_year: Optional[int] = None
                if published_el is not None and published_el.text:
                    pub_date = published_el.text.strip()[:10]
                    if len(pub_date) >= 4 and pub_date[:4].isdigit():
                        pub_year = int(pub_date[:4])

                primary_cat = prim_cat_el.attrib.get("term") if prim_cat_el is not None else None
                records.append(
                    RawPublicationRecord(
                        provider_id=provider_id,
                        source_provider=self.name,
                        title=title,
                        abstract=abstract,
                        authors=authors,
                        publication_year=pub_year,
                        publication_date=pub_date,
                        doi=doi,
                        url=raw_url,
                        provider_rank=rank_idx,
                        metadata={"primary_category": primary_cat} if primary_cat else {},
                    )
                )

            status = "success" if records else "empty"
            msg = f"Retrieved {len(records)} preprint(s) from arXiv." if records else "No matching arXiv preprints found."
            return ProviderFetchResult(
                provider=self.name,
                status=status,
                records=records,
                message=msg,
                latency_ms=latency,
            )
        except httpx.TimeoutException:
            return ProviderFetchResult(
                provider=self.name,
                status="timeout",
                message="arXiv request timed out.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except ET.ParseError:
            return ProviderFetchResult(
                provider=self.name,
                status="error",
                message="arXiv returned malformed XML.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            logger.warning("arXiv query error: %s", type(exc).__name__)
            return ProviderFetchResult(
                provider=self.name,
                status="error",
                message="arXiv returned an invalid or unreachable response.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )


class ExternalResearchService:
    """Coordinates concurrent external provider queries, caching, and persistence."""

    def __init__(
        self,
        settings: Settings,
        repository: ProjectRepository,
        providers: Optional[Sequence[BaseResearchProvider]] = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.providers: List[BaseResearchProvider] = (
            list(providers)
            if providers is not None
            else [
                OpenAlexProvider(settings),
                CrossrefProvider(settings),
                ArxivProvider(settings),
            ]
        )
        self._inflight_locks: Dict[str, asyncio.Lock] = {}

    def _cache_key(self, query: str, provider_names: Sequence[str], max_results: int) -> str:
        raw = f"{normalize_text(query)}|{','.join(sorted(provider_names))}|{max_results}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _serialize_results(self, results: Sequence[ProviderFetchResult]) -> dict:
        return {
            "providers": [
                {
                    "provider": res.provider,
                    "status": res.status,
                    "message": res.message,
                    "latency_ms": res.latency_ms,
                    "records": [
                        {
                            "provider_id": r.provider_id,
                            "source_provider": r.source_provider,
                            "title": r.title,
                            "abstract": r.abstract,
                            "authors": r.authors,
                            "publication_year": r.publication_year,
                            "publication_date": r.publication_date,
                            "doi": r.doi,
                            "url": r.url,
                            "provider_rank": r.provider_rank,
                            "metadata": r.metadata,
                        }
                        for r in res.records
                    ],
                }
                for res in results
            ]
        }

    def _deserialize_results(self, payload: dict) -> List[ProviderFetchResult]:
        out: List[ProviderFetchResult] = []
        for p in payload.get("providers", []):
            recs = [
                RawPublicationRecord(
                    provider_id=r["provider_id"],
                    source_provider=r["source_provider"],
                    title=r["title"],
                    abstract=r.get("abstract"),
                    authors=r.get("authors", []),
                    publication_year=r.get("publication_year"),
                    publication_date=r.get("publication_date"),
                    doi=r.get("doi"),
                    url=r.get("url"),
                    provider_rank=r.get("provider_rank", 1),
                    metadata=r.get("metadata", {}),
                )
                for r in p.get("records", [])
            ]
            out.append(
                ProviderFetchResult(
                    provider=p["provider"],
                    status=p["status"],
                    records=recs,
                    message=f"{p.get('message', '')} (cached)".strip(),
                    latency_ms=0.0,
                    from_cache=True,
                )
            )
        return out

    async def search_all(
        self,
        query: str,
        selected_providers: Optional[Sequence[str]] = None,
        max_results_per_provider: Optional[int] = None,
        use_cache: bool = True,
    ) -> List[ProviderFetchResult]:
        if not self.settings.EXTERNAL_RESEARCH_ENABLED:
            return [
                ProviderFetchResult(
                    provider=p.name,
                    status="disabled",
                    message="External research discovery is disabled in configuration.",
                )
                for p in self.providers
            ]

        active_providers = [
            p
            for p in self.providers
            if selected_providers is None or p.name.lower() in {s.lower() for s in selected_providers}
        ]
        if not active_providers:
            return []

        limit = max_results_per_provider or self.settings.EXTERNAL_RESEARCH_MAX_RESULTS_PER_PROVIDER
        provider_names = [p.name for p in active_providers]
        cache_key = self._cache_key(query, provider_names, limit)

        lock = self._inflight_locks.setdefault(cache_key, asyncio.Lock())
        async with lock:
            if use_cache:
                cached = self.repository.get_cached_research_query(cache_key)
                if cached is not None:
                    return self._deserialize_results(cached)

            timeout = httpx.Timeout(self.settings.EXTERNAL_RESEARCH_TIMEOUT_SEC)
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                tasks = [provider.search(client, query, limit) for provider in active_providers]
                results = list(await asyncio.gather(*tasks))

            # Cache only when at least one provider completed cleanly without transient failure.
            if use_cache and any(r.status in {"success", "empty"} for r in results):
                self.repository.save_cached_research_query(
                    cache_key=cache_key,
                    query_text=query,
                    providers_key=",".join(sorted(provider_names)),
                    response_payload=self._serialize_results(results),
                    ttl_seconds=self.settings.EXTERNAL_RESEARCH_CACHE_TTL_SEC,
                )

            return results

    def get_provider_status_summary(self) -> dict:
        return {
            "enabled": self.settings.EXTERNAL_RESEARCH_ENABLED,
            "timeout_seconds": self.settings.EXTERNAL_RESEARCH_TIMEOUT_SEC,
            "max_results_per_provider": self.settings.EXTERNAL_RESEARCH_MAX_RESULTS_PER_PROVIDER,
            "cache_ttl_seconds": self.settings.EXTERNAL_RESEARCH_CACHE_TTL_SEC,
            "cached_queries_count": self.repository.count_research_cache_entries(),
            "stored_publications_count": self.repository.count_external_publications(),
            "providers": [
                {
                    "name": "OpenAlex",
                    "configured": True,
                    "endpoint": OpenAlexProvider.BASE_URL,
                    "api_key_configured": bool(self.settings.OPENALEX_API_KEY),
                    "coverage_note": "Scholarly works index with inverted-index abstracts across disciplines.",
                },
                {
                    "name": "Crossref",
                    "configured": True,
                    "endpoint": CrossrefProvider.BASE_URL,
                    "polite_pool_email_configured": bool(self.settings.RESEARCH_CONTACT_EMAIL),
                    "coverage_note": "DOI registration metadata for journals, conference proceedings, and books.",
                },
                {
                    "name": "arXiv",
                    "configured": True,
                    "endpoint": ArxivProvider.BASE_URL,
                    "coverage_note": "Open-access preprints across physics, mathematics, CS, biology, finance, and engineering.",
                },
            ],
        }
