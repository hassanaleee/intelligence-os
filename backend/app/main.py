import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.api import api_router
from app.api.v1.endpoints import health
from app.core.config import settings
from app.core.database import engine, init_db
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware
from app.core.redis import close_redis, init_redis
from app.core.telemetry import init_telemetry
from app.workers.queue import close_arq_pool

configure_logging()
logger = logging.getLogger("intelligence_os")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifecycle management:
    - Verifies PostgreSQL + pgvector connectivity
    - Initializes shared Redis pool
    - Initializes OpenTelemetry tracing (if OTEL_ENABLED=true)
    - Recovers orphaned evaluation runs
    - Gracefully shuts down pools on termination
    """
    logger.info(
        f"Starting {settings.PROJECT_NAME} v{settings.VERSION} in {settings.ENVIRONMENT} mode..."
    )
    await init_db()
    await init_redis()
    init_telemetry(settings.OTEL_SERVICE_NAME)

    try:
        from app.services.evaluation_service import evaluation_service

        orphaned_count = await evaluation_service.recover_orphaned_runs()
        if orphaned_count > 0:
            logger.info(
                f"Recovered {orphaned_count} orphaned evaluation run(s) from prior server process."
            )
    except Exception as e:
        logger.warning(f"Could not check for orphaned evaluation runs on startup: {e}")

    yield

    logger.info(f"Shutting down {settings.PROJECT_NAME}...")
    try:
        from app.services.evaluation_service import evaluation_service

        await evaluation_service.mark_in_flight_runs_as_interrupted()
    except Exception as e:
        logger.debug(f"Could not cleanly mark in-flight evaluation runs on shutdown: {e}")

    await close_arq_pool()
    await close_redis()
    await engine.dispose()


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Enterprise-grade private RAG platform with multi-tenant isolation and hybrid search capabilities.",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

register_exception_handlers(app)
app.add_middleware(RequestContextMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API v1 router
app.include_router(api_router, prefix=settings.API_V1_STR)

# Mount top-level /health, /health/live, /health/ready, and /metrics endpoints
app.include_router(health.router)


@app.get("/", tags=["System"])
async def root():
    """Root endpoint providing platform metadata and navigation links."""
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "environment": settings.ENVIRONMENT,
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
        "api_v1": settings.API_V1_STR,
    }
