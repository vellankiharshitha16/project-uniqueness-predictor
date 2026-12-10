"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Centralized application settings."""

    APP_NAME: str = "Project Uniqueness Predictor"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    HOST: str = "127.0.0.1"
    PORT: int = 8000
    CORS_ORIGINS: str = (
        "http://127.0.0.1:8000,http://localhost:8000,"
        "http://127.0.0.1:5500,http://localhost:5500,"
        "https://project-uniqueness-predictor.onrender.com"
    )

    DATABASE_PATH: str = str(PROJECT_ROOT / "backend" / "storage" / "uniqueness_predictor.db")
    MODEL_DIR: str = str(PROJECT_ROOT / "models")
    STARTER_DATA_PATH: str = str(PROJECT_ROOT / "data" / "starter_reference_projects.csv")
    AUTO_SEED_STARTER_DATA: bool = True

    MAX_UPLOAD_SIZE_MB: int = 10
    MAX_TITLE_LENGTH: int = 300
    MAX_ABSTRACT_LENGTH: int = 10000
    MIN_TITLE_LENGTH: int = 5
    MIN_ABSTRACT_LENGTH: int = 20
    RELATED_SIMILARITY_THRESHOLD: float = 0.15
    TOP_MATCHES_LIMIT: int = 5

    # Optional legacy classifier thresholds kept for backward compatibility
    MIN_TRAINING_SAMPLES: int = 12
    MIN_SAMPLES_PER_CLASS: int = 4
    TEST_SPLIT_RATIO: float = 0.25
    RANDOM_STATE: int = 42

    # Google Gemini API
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-3.8-flash"
    GEMINI_FALLBACK_MODELS: str = "gemini-3.5-flash,gemini-3.5-flash-lite"
    GEMINI_TIMEOUT_SEC: float = 30.0
    GEMINI_TOTAL_TIMEOUT_SEC: float = 60.0
    GEMINI_MAX_RETRIES_PER_MODEL: int = 1
    GEMINI_RETRY_BASE_DELAY_SEC: float = 1.0
    GEMINI_RETRY_MAX_DELAY_SEC: float = 4.0
    GEMINI_MODEL_COOLDOWN_SEC: float = 300.0
    GEMINI_MAX_OUTPUT_TOKENS: int = 8192

    # Semantic Similarity (Sentence Transformers)
    SEMANTIC_ENABLED: bool = True
    SEMANTIC_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    SEMANTIC_LAZY_LOAD: bool = True
    SEMANTIC_LOAD_TIMEOUT_SEC: float = 15.0
    SEMANTIC_SIMILARITY_THRESHOLD: float = 0.35

    # External Scholarly Research Providers
    EXTERNAL_RESEARCH_ENABLED: bool = True
    EXTERNAL_RESEARCH_TIMEOUT_SEC: float = 8.0
    EXTERNAL_RESEARCH_MAX_RESULTS_PER_PROVIDER: int = 5
    EXTERNAL_RESEARCH_CACHE_TTL_SEC: int = 3600
    OPENALEX_API_KEY: Optional[str] = None
    RESEARCH_CONTACT_EMAIL: Optional[str] = None

    # Hybrid Ranking Weights
    HYBRID_WEIGHT_LOCAL_TFIDF: float = 0.35
    HYBRID_WEIGHT_LOCAL_SEMANTIC: float = 0.35
    HYBRID_WEIGHT_EXT_SEMANTIC: float = 0.20
    HYBRID_WEIGHT_EXT_RELEVANCE: float = 0.10

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def gemini_model_chain(self) -> List[str]:
        chain: List[str] = []
        for name in [self.GEMINI_MODEL, *self.GEMINI_FALLBACK_MODELS.split(",")]:
            name = name.strip()
            if name and name not in chain:
                chain.append(name)
        return chain

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@lru_cache()
def get_settings() -> Settings:
    return Settings()
