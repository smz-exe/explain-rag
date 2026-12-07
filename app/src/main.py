import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.adapters.inbound.http import (
    auth,
    coordinates,
    evaluation,
    health,
    ingest,
    papers,
    query,
    stats,
)
from src.adapters.inbound.http.middleware import (
    BodySizeLimitMiddleware,
    SecurityHeadersMiddleware,
    UnhandledErrorMiddleware,
)
from src.adapters.inbound.http.rate_limit import create_rate_limiter
from src.adapters.outbound.anthropic_evaluator import AnthropicEvaluator
from src.adapters.outbound.anthropic_faithfulness import AnthropicFaithfulness
from src.adapters.outbound.anthropic_rag import AnthropicRAG
from src.adapters.outbound.arxiv_client import ArxivPaperSource
from src.adapters.outbound.env_user_storage import EnvUserStorage
from src.adapters.outbound.fastembed_embedding import FastEmbedEmbedding
from src.adapters.outbound.fastembed_reranker import FastEmbedReranker
from src.adapters.outbound.hdbscan_clusterer import HDBSCANClusterer
from src.adapters.outbound.postgres_query_storage import PostgresQueryStorage
from src.adapters.outbound.postgres_vector_store import PostgresVectorStore
from src.adapters.outbound.sqlite_coordinates_storage import SQLiteCoordinatesStorage
from src.adapters.outbound.umap_reducer import UMAPReducer
from src.application.coordinates_service import CoordinatesService
from src.application.evaluation_service import EvaluationService
from src.application.ingestion_service import IngestionService
from src.application.paper_service import PaperService
from src.application.query_service import QueryService
from src.application.stats_service import StatsService
from src.config import Settings
from src.domain.ports.clustering import ClusteringPort
from src.domain.ports.coordinates_storage import CoordinatesStoragePort
from src.domain.ports.dimensionality_reduction import DimensionalityReductionPort
from src.domain.ports.embedding import EmbeddingPort
from src.domain.ports.evaluation import EvaluationPort
from src.domain.ports.faithfulness import FaithfulnessPort
from src.domain.ports.llm import LLMPort
from src.domain.ports.paper_source import PaperSourcePort
from src.domain.ports.query_storage import QueryStoragePort
from src.domain.ports.reranker import RerankerPort
from src.domain.ports.vector_store import VectorStorePort

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def build_clusterer(settings: Settings, random_state: int = 42) -> HDBSCANClusterer:
    """Build the Research Atlas clusterer from settings.

    It gets a UMAP reducer of its own: the display reducer must stay fitted to
    the 3D space, since queries are projected through it.
    """
    return HDBSCANClusterer(
        min_cluster_size=settings.hdbscan_min_cluster_size,
        min_samples=settings.hdbscan_min_samples,
        min_cluster_fraction=settings.hdbscan_min_cluster_fraction,
        max_cluster_fraction=settings.hdbscan_max_cluster_fraction,
        reducer=UMAPReducer(
            n_neighbors=settings.umap_n_neighbors,
            min_dist=settings.cluster_umap_min_dist,
            random_state=random_state,
        ),
        reduced_dimensions=settings.cluster_umap_n_components,
    )


def create_app(
    *,
    embedding: EmbeddingPort | None = None,
    vector_store: VectorStorePort | None = None,
    paper_source: PaperSourcePort | None = None,
    llm: LLMPort | None = None,
    faithfulness: FaithfulnessPort | None = None,
    reranker: RerankerPort | None = None,
    query_storage: QueryStoragePort | None = None,
    coordinates_storage: CoordinatesStoragePort | None = None,
    evaluator: EvaluationPort | None = None,
    dim_reducer: DimensionalityReductionPort | None = None,
    clusterer: ClusteringPort | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    All adapter parameters are optional. If not provided, real production
    adapters will be created. Pass mock adapters for testing.

    Args:
        embedding: Embedding adapter (default: FastEmbedEmbedding)
        vector_store: Vector store adapter (default: PostgresVectorStore)
        paper_source: Paper source adapter (default: ArxivPaperSource)
        llm: LLM adapter (default: AnthropicRAG)
        faithfulness: Faithfulness adapter (default: AnthropicFaithfulness)
        reranker: Reranker adapter (default: FastEmbedReranker)
        query_storage: Query storage adapter (default: PostgresQueryStorage)
        coordinates_storage: Coordinates storage adapter (default: SQLiteCoordinatesStorage)
        evaluator: Evaluation adapter (default: AnthropicEvaluator)
        dim_reducer: Dimensionality reduction adapter (default: UMAPReducer)
        clusterer: Clustering adapter (default: HDBSCANClusterer)

    Returns:
        Configured FastAPI application
    """
    settings = Settings()

    # Set HF_TOKEN for HuggingFace libraries (they read from os.environ)
    hf_token = settings.hf_token.get_secret_value()
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    # HuggingFace reads offline mode from the environment; without this the setting was inert.
    if settings.hf_offline_mode:
        os.environ["HF_HUB_OFFLINE"] = "1"

    # Initialize outbound adapters (use provided or create real ones)
    if embedding is None:
        logger.info(f"Initializing embedding adapter: {settings.embedding_model}")
        embedding = FastEmbedEmbedding(
            model_name=settings.embedding_model,
            cache_dir=settings.model_cache_dir,
        )

    if vector_store is None:
        logger.info("Initializing PostgreSQL vector store")
        vector_store = PostgresVectorStore(
            database_url=settings.database_url,
            pool_min_size=settings.database_pool_min,
            pool_max_size=settings.database_pool_max,
            command_timeout=settings.database_command_timeout,
            acquire_timeout=settings.database_acquire_timeout,
            ping_timeout=settings.database_ping_timeout,
        )

    if paper_source is None:
        logger.info("Initializing arXiv paper source")
        paper_source = ArxivPaperSource()

    # Initialize LLM adapters
    api_key = settings.anthropic_api_key.get_secret_value()

    if llm is None:
        logger.info(f"Initializing LLM adapter: {settings.claude_model}")
        llm = AnthropicRAG(
            model=settings.claude_model,
            api_key=api_key,
            max_tokens=settings.claude_max_tokens,
            timeout=settings.claude_timeout,
            max_retries=settings.claude_max_retries,
        )

    if faithfulness is None:
        logger.info("Initializing faithfulness adapter")
        faithfulness = AnthropicFaithfulness(
            model=settings.claude_model,
            api_key=api_key,
            max_tokens=settings.claude_max_tokens,
            timeout=settings.claude_timeout,
            max_retries=settings.claude_max_retries,
        )

    if reranker is None:
        logger.info(f"Initializing reranker: {settings.reranker_model}")
        reranker = FastEmbedReranker(
            model_name=settings.reranker_model,
            cache_dir=settings.model_cache_dir,
        )

    if query_storage is None:
        logger.info("Initializing PostgreSQL query storage")
        query_storage = PostgresQueryStorage(
            database_url=settings.database_url,
            pool_min_size=settings.database_pool_min,
            pool_max_size=settings.database_pool_max,
            command_timeout=settings.database_command_timeout,
            acquire_timeout=settings.database_acquire_timeout,
            ping_timeout=settings.database_ping_timeout,
        )

    if coordinates_storage is None:
        logger.info(f"Initializing coordinates storage: {settings.sqlite_db_path}")
        coordinates_storage = SQLiteCoordinatesStorage(db_path=settings.sqlite_db_path)

    logger.info("Initializing user storage for auth")
    user_storage = EnvUserStorage(
        admin_username=settings.admin_username,
        admin_password_hash=settings.admin_password_hash.get_secret_value(),
    )

    if evaluator is None:
        logger.info("Initializing LLM-judge evaluator")
        evaluator = AnthropicEvaluator(
            model=settings.claude_model,
            api_key=api_key,
            max_tokens=settings.claude_max_tokens,
            timeout=settings.claude_timeout,
            max_retries=settings.claude_max_retries,
        )

    if dim_reducer is None:
        logger.info("Initializing dimensionality reduction adapter (UMAP)")
        dim_reducer = UMAPReducer(
            n_neighbors=settings.umap_n_neighbors,
            min_dist=settings.umap_min_dist,
            random_state=42,
        )

    if clusterer is None:
        logger.info("Initializing clustering adapter (HDBSCAN)")
        clusterer = build_clusterer(settings)

    # Preload models at startup to avoid cold start on first query
    # Only preload if using real adapters (they have preload method)
    if settings.preload_models:
        if hasattr(embedding, "preload"):
            logger.info("Preloading embedding model...")
            embedding.preload()
        if hasattr(reranker, "preload"):
            logger.info("Preloading reranker model...")
            reranker.preload()
        logger.info("Models preloaded successfully")

    # Initialize application services
    ingestion_service = IngestionService(
        paper_source=paper_source,
        embedding=embedding,
        vector_store=vector_store,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    query_service = QueryService(
        embedding=embedding,
        vector_store=vector_store,
        llm=llm,
        faithfulness=faithfulness,
        reranker=reranker,
        query_storage=query_storage,
        default_top_k=settings.default_top_k,
    )

    coordinates_service = CoordinatesService(
        vector_store=vector_store,
        dim_reducer=dim_reducer,
        clusterer=clusterer,
        storage=coordinates_storage,
        staleness_check_interval=settings.atlas_staleness_check_interval_seconds,
    )

    paper_service = PaperService(
        vector_store=vector_store,
        paper_source=paper_source,
    )

    evaluation_service = EvaluationService(
        evaluation=evaluator,
        query_storage=query_storage,
    )

    stats_service = StatsService(
        vector_store=vector_store,
        query_storage=query_storage,
    )

    # Define lifespan context manager for startup/shutdown events
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """Lifespan context manager for startup and shutdown events."""
        # Startup
        logger.info("Running startup tasks...")
        # Any verification still "pending" was owned by a process that is gone,
        # so nothing will ever finish it; close those records out rather than
        # leaving them pending forever. Never fail startup over it.
        try:
            await query_service.reconcile_abandoned_verifications()
        except Exception:
            logger.exception("Startup verification reconciliation failed")
        await coordinates_service.initialize()
        # The stored Atlas may predate this code, so recompute it now, in the
        # background: it took 16 s on the production machine, and only Atlas
        # reads need the result (they wait for it). refresh_if_stale() logs its
        # own failures, so the task only ever ends in a result or cancellation.
        atlas_refresh = (
            asyncio.create_task(coordinates_service.refresh_if_stale())
            if settings.recompute_coordinates_on_startup
            else None
        )
        logger.info("Startup tasks completed")
        yield
        # Shutdown - stop a refresh still running, then close connection pools
        logger.info("Running shutdown tasks...")
        if atlas_refresh is not None:
            atlas_refresh.cancel()
            # wait() neither raises the task's CancelledError nor swallows a
            # cancellation of shutdown itself, as suppress(CancelledError) would
            await asyncio.wait([atlas_refresh])
        if hasattr(vector_store, "close"):
            await vector_store.close()
        if hasattr(query_storage, "close"):
            await query_storage.close()
        logger.info("Shutdown tasks completed")

    # Create FastAPI app
    app = FastAPI(
        title="ExplainRAG",
        description="Explainable Retrieval-Augmented Generation for academic papers",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Configure rate limiting exception handler
    # Rate limiting is applied per-endpoint via create_rate_limit_dependency
    app.state.settings = settings  # Store settings for rate limit configuration access
    # Limiter state lives on the app, not in a module global, so separate
    # application instances (notably in tests) do not share counters
    app.state.rate_limiter = create_rate_limiter()

    # Middleware added later wraps the earlier ones. The error layer goes in
    # first so its 500s pass back out through the security headers and CORS;
    # CORS goes in last so every response, including errors, carries it.
    app.add_middleware(
        UnhandledErrorMiddleware, expose_details=settings.environment != "production"
    )
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_body_bytes)
    app.add_middleware(SecurityHeadersMiddleware, enable_hsts=settings.environment == "production")

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount routers
    app.include_router(auth.create_router(user_storage, settings))
    app.include_router(ingest.create_router(ingestion_service))
    app.include_router(papers.create_router(paper_service))
    app.include_router(coordinates.create_router(coordinates_service))
    app.include_router(coordinates.create_admin_router(coordinates_service))
    app.include_router(health.create_router(vector_store))
    app.include_router(query.create_router(query_service, settings))
    app.include_router(stats.create_router(stats_service))
    app.include_router(evaluation.create_router(evaluation_service))

    @app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "name": "ExplainRAG",
            "version": "0.1.0",
            "docs": "/docs",
        }

    logger.info("ExplainRAG application initialized")
    return app


app = create_app()
