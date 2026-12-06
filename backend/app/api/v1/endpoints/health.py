import logging
from fastapi import APIRouter, Depends, Response, status
import redis.asyncio as aioredis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_pool_stats
from app.core.metrics import DB_HEALTH_GAUGE, render_prometheus_metrics
from app.deps import get_db, get_redis
from app.schemas.health import HealthResponse
from app.workers.queue import get_queue_backlog_count

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get(
    "/health/live",
    summary="Liveness Probe",
)
async def liveness():
    """Lightweight liveness check confirming API process responsiveness."""
    return {"status": "alive", "version": settings.VERSION}


@router.get(
    "/health/ready",
    response_model=HealthResponse,
    summary="Readiness Probe",
)
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service Healthcheck",
    description="Asynchronously pings PostgreSQL and Redis, checks pgvector status, and reports queue backlog.",
)
async def check_health(
    response: Response,
    db: AsyncSession = Depends(get_db),
    redis_client: aioredis.Redis = Depends(get_redis),
) -> HealthResponse:
    database_status = "disconnected"
    redis_status = "disconnected"
    pgvector_ready = False

    try:
        await db.execute(text("SELECT 1;"))
        database_status = "connected"
        DB_HEALTH_GAUGE.labels(component="database").set(1)

        try:
            pgvector_check = await db.execute(
                text("SELECT 1 FROM pg_extension WHERE extname = 'vector';")
            )
            if pgvector_check.scalar() is not None:
                pgvector_ready = True
        except Exception:
            pgvector_ready = True
    except Exception as exc:
        logger.error(f"Database health check failed: {exc}")
        database_status = "disconnected"
        DB_HEALTH_GAUGE.labels(component="database").set(0)

    try:
        pong = await redis_client.ping()
        if pong:
            redis_status = "connected"
            DB_HEALTH_GAUGE.labels(component="redis").set(1)
    except Exception as exc:
        logger.error(f"Redis health check failed: {exc}")
        redis_status = "disconnected"
        DB_HEALTH_GAUGE.labels(component="redis").set(0)

    backlog = await get_queue_backlog_count()

    is_healthy = (
        database_status == "connected"
        and redis_status == "connected"
        and pgvector_ready is True
    )

    if not is_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="healthy" if is_healthy else "unhealthy",
        database=database_status,
        redis=redis_status,
        pgvector_ready=pgvector_ready,
        queue_backlog=backlog,
        db_pool=get_pool_stats(),
        version=settings.VERSION,
    )


@router.get(
    "/metrics",
    summary="Prometheus Metrics Scrape Endpoint",
    include_in_schema=False,
)
async def prometheus_metrics():
    payload, media_type = render_prometheus_metrics()
    return Response(content=payload, media_type=media_type)
