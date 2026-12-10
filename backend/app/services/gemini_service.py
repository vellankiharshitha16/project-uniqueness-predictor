"""Google Gemini API evaluation and structured 13-section report generation service."""

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings

logger = logging.getLogger(__name__)


class GeminiStructuredReport(BaseModel):
    """Validated 13-section qualitative research evaluation produced by Google Gemini."""

    executive_summary: str = Field(..., min_length=10)
    project_idea_understanding: str = Field(..., min_length=10)
    overall_originality_assessment: str = Field(..., min_length=10)
    local_dataset_similarity_findings: str = Field(..., min_length=10)
    semantic_similarity_findings: str = Field(..., min_length=10)
    related_research_publications: str = Field(..., min_length=10)
    research_gap_analysis: str = Field(..., min_length=10)
    potentially_novel_aspects: str = Field(..., min_length=10)
    strengths_of_proposed_project: List[str] = Field(..., min_length=1)
    weaknesses_and_limitations: List[str] = Field(..., min_length=1)
    recommendations_for_improving_uniqueness: List[str] = Field(..., min_length=1)
    suggested_future_enhancements: List[str] = Field(..., min_length=1)
    final_conclusion: str = Field(..., min_length=10)


class GeminiEvaluationResult(BaseModel):
    """Wrapper holding Gemini execution status and validated 13-section report if available."""

    available: bool
    status: str  # success | not_configured | invalid_api_key | quota_exceeded | timeout | invalid_response | error
    model: str
    message: str
    latency_ms: float = 0.0
    report: Optional[GeminiStructuredReport] = None


def _classify_gemini_error(exc: Exception) -> tuple[str, str]:
    """Map SDK/HTTP exceptions to safe, user-facing status codes without exposing secrets or paths."""
    msg = str(exc).lower()
    if any(k in msg for k in ("api_key_invalid", "api key not valid", "invalid api key", "permission_denied", "401", "403", "unauthorized")):
        return "invalid_api_key", "Gemini API key was rejected or lacks permission. Verify GEMINI_API_KEY."
    if any(k in msg for k in ("resource_exhausted", "quota", "rate limit", "429", "too many requests")):
        return "quota_exceeded", "Gemini API quota or rate limit exceeded. Please retry later."
    if any(k in msg for k in ("not found", "404", "is not supported", "model")):
        if "not found" in msg or "404" in msg or "not supported" in msg:
            return "error", "Configured Gemini model was not found or is unsupported. Check GEMINI_MODEL."
    if isinstance(exc, asyncio.TimeoutError) or "timeout" in msg or "timed out" in msg or "deadline" in msg:
        return "timeout", "Gemini API request timed out before completing."
    if any(k in msg for k in ("connect", "network", "dns", "getaddrinfo", "unreachable")):
        return "error", "Unable to reach Google Gemini API due to a network error."
    return "error", f"Gemini API error ({type(exc).__name__})."


class GeminiService:
    """Encapsulates Google GenAI SDK calls, prompt construction, connection verification, and validation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._last_verified_status: Optional[Dict[str, Any]] = None
        self._last_verified_at: float = 0.0
        self._verify_ttl_sec: float = 120.0

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.GEMINI_API_KEY and self.settings.GEMINI_API_KEY.strip())

    def _create_client(self):
        from google import genai

        return genai.Client(api_key=self.settings.GEMINI_API_KEY.strip())

    def _call_generate_sync(self, prompt: str, response_schema: Any = None, max_output_tokens: int = 4096) -> str:
        from google.genai import types

        client = self._create_client()
        config_kwargs: Dict[str, Any] = {
            "temperature": 0.25,
            "max_output_tokens": max_output_tokens,
        }
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        response = client.models.generate_content(
            model=self.settings.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return (getattr(response, "text", None) or "").strip()

    async def verify_connection(self, force_refresh: bool = False) -> dict:
        """
        Verify Gemini API connectivity using a lightweight real API call.
        Never reports connected unless a live check actually succeeded.
        """
        if not self.is_configured:
            return {
                "configured": False,
                "connected": False,
                "status": "not_configured",
                "model": self.settings.GEMINI_MODEL,
                "message": "GEMINI_API_KEY is not configured. Quantitative similarity remains active.",
            }

        now = time.monotonic()
        if (
            not force_refresh
            and self._last_verified_status is not None
            and (now - self._last_verified_at) < self._verify_ttl_sec
        ):
            return self._last_verified_status

        t0 = time.perf_counter()
        try:
            def _ping_sync() -> bool:
                client = self._create_client()
                model_info = client.models.get(model=self.settings.GEMINI_MODEL)
                return model_info is not None

            ok = await asyncio.wait_for(
                asyncio.to_thread(_ping_sync),
                timeout=min(10.0, self.settings.GEMINI_TIMEOUT_SEC),
            )
            latency = round((time.perf_counter() - t0) * 1000.0, 2)
            result = {
                "configured": True,
                "connected": bool(ok),
                "status": "connected" if ok else "error",
                "model": self.settings.GEMINI_MODEL,
                "message": (
                    f"Connected to Google Gemini ({self.settings.GEMINI_MODEL}) in {latency:.0f} ms."
                    if ok
                    else "Could not verify Gemini model metadata."
                ),
            }
        except asyncio.TimeoutError:
            result = {
                "configured": True,
                "connected": False,
                "status": "timeout",
                "model": self.settings.GEMINI_MODEL,
                "message": "Gemini connection check timed out.",
            }
        except Exception as exc:
            status_code, msg = _classify_gemini_error(exc)
            logger.warning("Gemini connection verification failed (%s): %s", status_code, type(exc).__name__)
            result = {
                "configured": True,
                "connected": False,
                "status": status_code,
                "model": self.settings.GEMINI_MODEL,
                "message": msg,
            }

        self._last_verified_status = result
        self._last_verified_at = now
        return result

    def _build_evaluation_prompt(
        self,
        project_title: str,
        project_abstract: str,
        evidence_bundle: Dict[str, Any],
    ) -> str:
        evidence_json = json.dumps(evidence_bundle, indent=2, ensure_ascii=False)
        return f"""You are a senior academic research reviewer and technical evaluator.
Analyze the submitted project proposal strictly using the measured similarity scores and retrieved evidence provided below.

STRICT GROUNDING RULES:
1. Do NOT invent or fabricate research papers, authors, DOIs, URLs, datasets, or similarity scores.
2. Clearly distinguish measured similarity scores (TF-IDF, Sentence Transformer cosine similarity, external relevance) from your qualitative reasoning.
3. Never claim a project is "100% original", "guaranteed novel", or "plagiarized". Emphasize that similarity only reflects comparison against the local corpus and sampled external APIs (OpenAlex, Crossref, arXiv).
4. If local matches, semantic matches, or external scholarly publications are empty or unavailable, explicitly state that retrieved evidence is limited or insufficient in the corresponding sections.
5. Reference actual titles, IDs, DOIs, or shared terms from the evidence JSON wherever relevant.

SUBMITTED PROJECT:
Title: {project_title}
Abstract: {project_abstract}

RETRIEVED EVIDENCE & MEASURED SCORES:
{evidence_json}

Generate a comprehensive, rigorous 13-section JSON evaluation matching the required schema."""

    async def generate_report(
        self,
        project_title: str,
        project_abstract: str,
        evidence_bundle: Dict[str, Any],
    ) -> GeminiEvaluationResult:
        """Send retrieved evidence to Gemini and validate the 13-section structured response."""
        if not self.is_configured:
            return GeminiEvaluationResult(
                available=False,
                status="not_configured",
                model=self.settings.GEMINI_MODEL,
                message=(
                    "Gemini evaluation skipped because GEMINI_API_KEY is not configured. "
                    "Quantitative TF-IDF, semantic similarity, and external research discovery completed."
                ),
            )

        prompt = self._build_evaluation_prompt(project_title, project_abstract, evidence_bundle)
        t0 = time.perf_counter()

        try:
            raw_text = await asyncio.wait_for(
                asyncio.to_thread(
                    self._call_generate_sync,
                    prompt,
                    GeminiStructuredReport,
                ),
                timeout=self.settings.GEMINI_TIMEOUT_SEC,
            )
            latency = round((time.perf_counter() - t0) * 1000.0, 2)

            if not raw_text:
                return GeminiEvaluationResult(
                    available=False,
                    status="invalid_response",
                    model=self.settings.GEMINI_MODEL,
                    message="Gemini returned an empty response.",
                    latency_ms=latency,
                )

            parsed = json.loads(raw_text)
            validated = GeminiStructuredReport(**parsed)
            # Update verified cache positively on a real successful generation
            self._last_verified_status = {
                "configured": True,
                "connected": True,
                "status": "connected",
                "model": self.settings.GEMINI_MODEL,
                "message": f"Connected to Google Gemini ({self.settings.GEMINI_MODEL}).",
            }
            self._last_verified_at = time.monotonic()

            return GeminiEvaluationResult(
                available=True,
                status="success",
                model=self.settings.GEMINI_MODEL,
                message=f"Gemini ({self.settings.GEMINI_MODEL}) generated evidence-based evaluation.",
                latency_ms=latency,
                report=validated,
            )
        except asyncio.TimeoutError:
            return GeminiEvaluationResult(
                available=False,
                status="timeout",
                model=self.settings.GEMINI_MODEL,
                message=f"Gemini evaluation timed out after {self.settings.GEMINI_TIMEOUT_SEC:.0f}s.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            logger.warning("Gemini response validation failed: %s", type(exc).__name__)
            return GeminiEvaluationResult(
                available=False,
                status="invalid_response",
                model=self.settings.GEMINI_MODEL,
                message="Gemini returned an improperly structured response.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            status_code, msg = _classify_gemini_error(exc)
            logger.warning("Gemini generation error (%s): %s", status_code, type(exc).__name__)
            return GeminiEvaluationResult(
                available=False,
                status=status_code,
                model=self.settings.GEMINI_MODEL,
                message=msg,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
