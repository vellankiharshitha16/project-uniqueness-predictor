"""FastAPI application entrypoint and dependency container."""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging_config import setup_logging
from app.database.connection import DatabaseManager
from app.database.repository import ProjectRepository
from app.ml.classifier import SupervisedClassifierManager
from app.ml.hybrid_ranking import HybridRankingEngine
from app.ml.semantic import SemanticSimilarityEngine
from app.ml.similarity import SimilarityEngine
from app.research.providers import ExternalResearchService
from app.services.analysis_service import AnalysisService
from app.services.dataset_service import DatasetService
from app.services.gemini_service import GeminiService

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    """Holds initialized singletons for the application lifecycle."""

    settings: Settings
    db: DatabaseManager
    repository: ProjectRepository
    similarity_engine: SimilarityEngine
    semantic_engine: SemanticSimilarityEngine
    research_service: ExternalResearchService
    hybrid_ranker: HybridRankingEngine
    gemini_service: GeminiService
    classifier_manager: SupervisedClassifierManager
    analysis_service: AnalysisService
    dataset_service: DatasetService


def build_container(settings: Settings) -> AppContainer:
    db = DatabaseManager(settings.resolve_path(settings.DATABASE_PATH))
    repository = ProjectRepository(db)
    similarity_engine = SimilarityEngine()
    semantic_engine = SemanticSimilarityEngine(
        model_name=settings.SEMANTIC_MODEL_NAME,
        enabled=settings.SEMANTIC_ENABLED,
        lazy_load=settings.SEMANTIC_LAZY_LOAD,
    )
    research_service = ExternalResearchService(settings=settings, repository=repository)
    hybrid_ranker = HybridRankingEngine(settings=settings)
    gemini_service = GeminiService(settings=settings)
    classifier_manager = SupervisedClassifierManager(
        model_dir=settings.resolve_path(settings.MODEL_DIR),
        min_samples=settings.MIN_TRAINING_SAMPLES,
        min_samples_per_class=settings.MIN_SAMPLES_PER_CLASS,
        test_ratio=settings.TEST_SPLIT_RATIO,
        random_state=settings.RANDOM_STATE,
    )
    dataset_service = DatasetService(settings=settings, repository=repository)
    dataset_service.seed_starter_data_if_empty()

    analysis_service = AnalysisService(
        settings=settings,
        repository=repository,
        similarity_engine=similarity_engine,
        classifier_manager=classifier_manager,
        semantic_engine=semantic_engine,
        research_service=research_service,
        hybrid_ranker=hybrid_ranker,
        gemini_service=gemini_service,
    )
    return AppContainer(
        settings=settings,
        db=db,
        repository=repository,
        similarity_engine=similarity_engine,
        semantic_engine=semantic_engine,
        research_service=research_service,
        hybrid_ranker=hybrid_ranker,
        gemini_service=gemini_service,
        classifier_manager=classifier_manager,
        analysis_service=analysis_service,
        dataset_service=dataset_service,
    )


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    settings = custom_settings or get_settings()
    setup_logging(settings.LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        logger.info("Starting %s (%s)", settings.APP_NAME, settings.APP_ENV)
        if getattr(application.state, "container", None) is None:
            application.state.container = build_container(settings)
        yield
        logger.info("Shutting down %s", settings.APP_NAME)

    app = FastAPI(
        title=settings.APP_NAME,
        description=(
            "Evaluates thematic originality of academic and technical project ideas using "
            "NLP preprocessing, TF-IDF cosine similarity, and optional supervised classification."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Eagerly initialize state for test harnesses that don't always trigger lifespan unless using context manager.
    app.state.container = build_container(settings)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    register_exception_handlers(app)
    app.include_router(api_router)

    frontend_dir: Path = PROJECT_ROOT / "frontend"
    if frontend_dir.exists():
        if (frontend_dir / "css").exists():
            app.mount("/css", StaticFiles(directory=str(frontend_dir / "css")), name="css")
        if (frontend_dir / "js").exists():
            app.mount("/js", StaticFiles(directory=str(frontend_dir / "js")), name="js")
        if (frontend_dir / "assets").exists():
            app.mount("/assets", StaticFiles(directory=str(frontend_dir / "assets")), name="assets")

        @app.get("/", include_in_schema=False)
        async def serve_frontend():
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()
