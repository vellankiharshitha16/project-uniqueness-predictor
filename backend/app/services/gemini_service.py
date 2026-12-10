"""Google Gemini API evaluation and structured 13-section report generation service."""

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from app.core.config import Settings

logger = logging.getLogger(__name__)

RETRYABLE_STATUSES = {"overloaded", "quota_exceeded", "server_error"}
COOLDOWN_STATUSES = {"overloaded", "quota_exceeded"}
STOP_CHAIN_STATUSES = {"invalid_api_key"}

STATUS_MESSAGES = {
    "invalid_api_key": "Gemini API key was rejected or lacks permission. Verify GEMINI_API_KEY.",
    "quota_exceeded": "Gemini API quota or rate limit exceeded. Please retry later.",
    "overloaded": "Gemini model is temporarily overloaded (high demand). Please retry in a few minutes.",
    "model_not_found": "Gemini model was not found or is unsupported. Check GEMINI_MODEL / GEMINI_FALLBACK_MODELS.",
    "server_error": "Gemini API returned a temporary server error.",
    "timeout": "Gemini API request timed out before completing.",
    "network_error": "Unable to reach Google Gemini API due to a network error.",
    "invalid_response": "Gemini returned an improperly structured response.",
}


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
    # success | not_configured | disabled | invalid_api_key | quota_exceeded | overloaded |
    # model_not_found | server_error | timeout | network_error | invalid_response | error
    status: str
    model: str
    message: str
    latency_ms: float = 0.0
    report: Optional[GeminiStructuredReport] = None
    attempted_models: List[str] = Field(default_factory=list)
    fallback_used: bool = False
    attempts: int = 0


class InvalidGeminiResponse(ValueError):
    """Raised when Gemini returns an empty or unparseable payload."""


def _classify_gemini_error(exc: BaseException) -> Tuple[str, str]:
    """Map SDK/HTTP exceptions to safe, user-facing status codes without exposing secrets or paths."""
    code = getattr(exc, "code", None)
    code = code if isinstance(code, int) else None
    msg = str(exc).lower()

    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        status = "timeout"
    elif code in (401, 403) or any(
        k in msg for k in ("api_key_invalid", "api key not valid", "invalid api key", "permission_denied", "401", "403", "unauthorized")
    ):
        status = "invalid_api_key"
    elif code == 429 or any(k in msg for k in ("resource_exhausted", "quota", "rate limit", "429", "too many requests")):
        status = "quota_exceeded"
    elif code == 503 or any(k in msg for k in ("503", "unavailable", "overloaded", "high demand")):
        status = "overloaded"
    elif code == 404 or any(k in msg for k in ("not found", "404", "not supported")):
        status = "model_not_found"
    elif code == 504 or any(k in msg for k in ("timeout", "timed out", "deadline")):
        status = "timeout"
    elif (code is not None and 500 <= code < 600) or any(k in msg for k in ("500", "internal")):
        status = "server_error"
    elif any(k in msg for k in ("connect", "network", "dns", "getaddrinfo", "unreachable")):
        status = "network_error"
    else:
        return "error", f"Gemini API error ({type(exc).__name__})."
    return status, STATUS_MESSAGES[status]


@dataclass
class _ChainOutcome:
    ok: bool
    value: Any = None
    model: Optional[str] = None
    status: str = "error"
    message: str = ""
    attempted_models: List[str] = field(default_factory=list)
    failures: List[Tuple[str, str]] = field(default_factory=list)
    attempts: int = 0


def _describe_failures(failures: List[Tuple[str, str]]) -> str:
    return ", ".join(f"{model} ({status.replace('_', ' ')})" for model, status in failures)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class GeminiService:
    """Google GenAI SDK calls with model fallback, bounded retries, and honest availability status."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._last_status: Optional[Dict[str, Any]] = None
        self._last_live_check_at: float = 0.0
        self._min_live_check_interval_sec: float = 10.0
        self._model_cooldowns: Dict[str, float] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.GEMINI_API_KEY and self.settings.GEMINI_API_KEY.strip())

    @property
    def model_chain(self) -> List[str]:
        return self.settings.gemini_model_chain

    def _create_client(self, timeout_sec: Optional[float] = None):
        from google import genai
        from google.genai import types

        timeout = timeout_sec if timeout_sec is not None else self.settings.GEMINI_TIMEOUT_SEC
        http_options = types.HttpOptions(
            timeout=int(max(1.0, timeout) * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        return genai.Client(api_key=self.settings.GEMINI_API_KEY.strip(), http_options=http_options)

    def _call_generate_sync(
        self,
        prompt: str,
        response_schema: Any = None,
        max_output_tokens: Optional[int] = None,
        model: Optional[str] = None,
        timeout_sec: Optional[float] = None,
    ) -> str:
        from google.genai import types

        client = self._create_client(timeout_sec)
        config_kwargs: Dict[str, Any] = {
            "temperature": 0.25,
            "max_output_tokens": max_output_tokens or self.settings.GEMINI_MAX_OUTPUT_TOKENS,
        }
        if response_schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = response_schema

        response = client.models.generate_content(
            model=model or self.settings.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return (getattr(response, "text", None) or "").strip()

    def _ordered_candidates(self) -> List[str]:
        """Models in configured order; models cooling down after overload are tried last."""
        now = time.monotonic()
        chain = self.model_chain
        ready = [m for m in chain if self._model_cooldowns.get(m, 0.0) <= now]
        cooling = [m for m in chain if m not in ready]
        return ready + cooling

    def _backoff_delay(self, attempt_index: int, remaining: float) -> float:
        base = max(0.0, self.settings.GEMINI_RETRY_BASE_DELAY_SEC)
        cap = max(base, self.settings.GEMINI_RETRY_MAX_DELAY_SEC)
        delay = min(cap, base * (2 ** attempt_index)) * random.uniform(0.5, 1.0)
        return max(0.0, min(delay, remaining - 1.0))

    async def _generate_with_fallback(
        self,
        prompt: str,
        response_schema: Any,
        max_output_tokens: int,
        parse: Callable[[str], Any],
        total_timeout_sec: float,
    ) -> _ChainOutcome:
        deadline = time.monotonic() + max(0.1, total_timeout_sec)
        max_retries = max(0, self.settings.GEMINI_MAX_RETRIES_PER_MODEL)
        outcome = _ChainOutcome(ok=False)

        for model in self._ordered_candidates():
            status, message = "error", "Gemini evaluation could not be completed."
            for attempt in range(max_retries + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0.05:
                    outcome.status = "timeout"
                    outcome.message = (
                        f"Gemini did not respond within the {total_timeout_sec:.0f}s total time budget."
                    )
                    if outcome.failures:
                        outcome.message += f" Attempted: {_describe_failures(outcome.failures)}."
                    return outcome

                if attempt == 0:
                    outcome.attempted_models.append(model)
                per_try = min(self.settings.GEMINI_TIMEOUT_SEC, remaining)
                outcome.attempts += 1
                try:
                    raw = await asyncio.wait_for(
                        asyncio.to_thread(
                            self._call_generate_sync,
                            prompt,
                            response_schema,
                            max_output_tokens,
                            model=model,
                            timeout_sec=per_try,
                        ),
                        timeout=per_try,
                    )
                    outcome.value = parse(raw)
                    self._model_cooldowns.pop(model, None)
                    outcome.ok = True
                    outcome.model = model
                    outcome.status = "success"
                    return outcome
                except asyncio.TimeoutError:
                    status, message = "timeout", f"Gemini model {model} timed out after {per_try:.0f}s."
                except (json.JSONDecodeError, ValidationError, TypeError, InvalidGeminiResponse) as exc:
                    status, message = "invalid_response", STATUS_MESSAGES["invalid_response"]
                    logger.warning("Gemini response validation failed on %s: %s", model, type(exc).__name__)
                except Exception as exc:
                    status, message = _classify_gemini_error(exc)
                    logger.warning("Gemini call failed on %s (%s): %s", model, status, type(exc).__name__)

                if status in STOP_CHAIN_STATUSES:
                    outcome.failures.append((model, status))
                    outcome.model, outcome.status, outcome.message = model, status, message
                    return outcome
                if status in RETRYABLE_STATUSES and attempt < max_retries:
                    delay = self._backoff_delay(attempt, deadline - time.monotonic())
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                break

            outcome.failures.append((model, status))
            outcome.model, outcome.status, outcome.message = model, status, message
            if status in COOLDOWN_STATUSES:
                self._model_cooldowns[model] = time.monotonic() + max(0.0, self.settings.GEMINI_MODEL_COOLDOWN_SEC)

        if len(outcome.failures) > 1:
            outcome.message = f"{outcome.message} All configured Gemini models failed: {_describe_failures(outcome.failures)}."
        return outcome

    def _status_payload(
        self,
        *,
        connected: bool,
        status: str,
        message: str,
        check_type: str,
        active_model: Optional[str] = None,
        checked_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "configured": self.is_configured,
            "connected": connected,
            "status": status,
            "model": self.settings.GEMINI_MODEL,
            "message": message,
            "check_type": check_type,
            "active_model": active_model,
            "fallback_models": self.model_chain[1:],
            "checked_at": checked_at,
        }

    def _record_outcome(self, outcome: _ChainOutcome, check_type: str, latency_ms: float) -> None:
        if outcome.ok:
            note = f" (fallback after {_describe_failures(outcome.failures)})" if outcome.failures else ""
            message = f"Last {check_type} succeeded with {outcome.model} in {latency_ms:.0f} ms{note}."
        else:
            message = outcome.message
        self._last_status = self._status_payload(
            connected=outcome.ok,
            status="connected" if outcome.ok else outcome.status,
            message=message,
            check_type=check_type,
            active_model=outcome.model if outcome.ok else None,
            checked_at=_utc_now_iso(),
        )

    async def verify_connection(self, force_refresh: bool = False) -> dict:
        """
        Report Gemini availability honestly.

        Without force_refresh, returns the outcome of the most recent real generation (report or live
        check) and makes no API call. With force_refresh, runs a tiny real generation through the
        model fallback chain; model metadata lookups alone are never reported as "connected".
        """
        if not self.is_configured:
            return self._status_payload(
                connected=False,
                status="not_configured",
                message="GEMINI_API_KEY is not configured. Quantitative similarity remains active.",
                check_type="none",
            )

        now = time.monotonic()
        recently_checked = (now - self._last_live_check_at) < self._min_live_check_interval_sec
        if not force_refresh or (recently_checked and self._last_status is not None):
            if self._last_status is not None:
                return self._last_status
            return self._status_payload(
                connected=False,
                status="not_verified",
                message="Gemini is configured; no generation has been attempted yet. Use Verify Connections for a live check.",
                check_type="none",
            )

        self._last_live_check_at = now
        t0 = time.perf_counter()
        outcome = await self._generate_with_fallback(
            prompt="Reply with the single word OK.",
            response_schema=None,
            max_output_tokens=64,
            parse=lambda raw: raw,
            total_timeout_sec=min(self.settings.GEMINI_TOTAL_TIMEOUT_SEC, 30.0),
        )
        self._record_outcome(outcome, "live generation check", round((time.perf_counter() - t0) * 1000.0, 2))
        return self._last_status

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
        """Send retrieved evidence to Gemini (with fallback and retries) and validate the 13-section response."""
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

        def _parse(raw_text: str) -> GeminiStructuredReport:
            if not raw_text:
                raise InvalidGeminiResponse("Gemini returned an empty response.")
            return GeminiStructuredReport(**json.loads(raw_text))

        prompt = self._build_evaluation_prompt(project_title, project_abstract, evidence_bundle)
        t0 = time.perf_counter()
        outcome = await self._generate_with_fallback(
            prompt=prompt,
            response_schema=GeminiStructuredReport,
            max_output_tokens=self.settings.GEMINI_MAX_OUTPUT_TOKENS,
            parse=_parse,
            total_timeout_sec=self.settings.GEMINI_TOTAL_TIMEOUT_SEC,
        )
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        self._record_outcome(outcome, "report generation", latency)

        common = {
            "latency_ms": latency,
            "attempted_models": list(outcome.attempted_models),
            "fallback_used": outcome.ok and len(outcome.attempted_models) > 1,
            "attempts": outcome.attempts,
        }
        if outcome.ok:
            message = f"Gemini ({outcome.model}) generated evidence-based evaluation."
            if outcome.failures:
                message += f" Fallback model used after: {_describe_failures(outcome.failures)}."
            return GeminiEvaluationResult(
                available=True,
                status="success",
                model=outcome.model,
                message=message,
                report=outcome.value,
                **common,
            )

        return GeminiEvaluationResult(
            available=False,
            status=outcome.status,
            model=outcome.model or self.settings.GEMINI_MODEL,
            message=outcome.message,
            **common,
        )
