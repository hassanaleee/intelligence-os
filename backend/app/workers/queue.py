"""ARQ + Redis background job queue dispatcher with inline fallback for offline tests."""
import logging
from typing import Optional
import uuid
from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from fastapi import BackgroundTasks

from app.core.config import settings
from app.core.metrics import QUEUE_BACKLOG_GAUGE
from app.core.redis import get_redis_client, is_redis_connected

logger = logging.getLogger(__name__)

_arq_pool: Optional[ArqRedis] = None


def build_redis_settings() -> RedisSettings:
    return RedisSettings.from_dsn(settings.REDIS_URL)


async def get_arq_pool() -> Optional[ArqRedis]:
    """Returns a shared ARQ Redis pool if Redis is reachable, else None."""
    global _arq_pool
    if settings.TASK_QUEUE_MODE.lower() == "inline":
        return None

    if _arq_pool is not None:
        try:
            await _arq_pool.ping()
            return _arq_pool
        except Exception:
            _arq_pool = None

    if not await is_redis_connected():
        if settings.TASK_QUEUE_MODE.lower() == "arq":
            raise RuntimeError("TASK_QUEUE_MODE='arq' requires a live Redis instance.")
        return None

    try:
        _arq_pool = await create_pool(build_redis_settings())
        return _arq_pool
    except Exception as exc:
        if settings.TASK_QUEUE_MODE.lower() == "arq":
            raise RuntimeError(f"Failed to connect ARQ pool to Redis: {exc}") from exc
        logger.warning(f"ARQ pool unavailable ({exc}); falling back to inline background execution.")
        return None


async def close_arq_pool() -> None:
    global _arq_pool
    if _arq_pool is not None:
        try:
            await _arq_pool.close()
        except Exception:
            pass
        _arq_pool = None


async def enqueue_document_job(
    document_id: uuid.UUID,
    org_id: uuid.UUID,
    background_tasks: Optional[BackgroundTasks] = None,
) -> str:
    """
    Dispatches document ingestion to the ARQ Redis worker queue with deterministic
    job_id deduplication. Falls back to FastAPI BackgroundTasks when Redis is offline.
    """
    job_id = f"doc:{org_id}:{document_id}"
    pool = await get_arq_pool()
    if pool is not None:
        job = await pool.enqueue_job(
            "process_document_task",
            str(document_id),
            str(org_id),
            _job_id=job_id,
        )
        return job.job_id if job is not None else job_id

    if background_tasks is not None:
        from app.services.document_service import process_document_pipeline

        background_tasks.add_task(
            process_document_pipeline,
            document_id=document_id,
            org_id=org_id,
        )
    return f"inline:{job_id}"


async def enqueue_eval_job(
    run_id: uuid.UUID,
    org_id: uuid.UUID,
    dataset_name: str,
    judge_type: str,
    limit: Optional[int],
    offline: bool,
    dataset_id: Optional[uuid.UUID] = None,
    background_tasks: Optional[BackgroundTasks] = None,
) -> str:
    """Dispatches evaluation benchmark execution to ARQ or BackgroundTasks fallback."""
    job_id = f"eval:{org_id}:{run_id}"
    pool = await get_arq_pool()
    if pool is not None:
        job = await pool.enqueue_job(
            "process_evaluation_task",
            str(run_id),
            str(org_id),
            dataset_name,
            judge_type,
            limit,
            offline,
            str(dataset_id) if dataset_id else None,
            _job_id=job_id,
        )
        return job.job_id if job is not None else job_id

    if background_tasks is not None:
        from app.services.evaluation_service import process_evaluation_run_background

        background_tasks.add_task(
            process_evaluation_run_background,
            run_id=run_id,
            org_id=org_id,
            dataset_name=dataset_name,
            judge_type=judge_type,
            limit=limit,
            offline=offline,
            dataset_id=dataset_id,
        )
    return f"inline:{job_id}"


async def get_queue_backlog_count() -> int:
    """Queries ARQ default queue depth in Redis and updates Prometheus gauge."""
    try:
        client = await get_redis_client(allow_mock=False)
        if client is None:
            QUEUE_BACKLOG_GAUGE.labels(queue_name="arq:queue").set(0)
            return 0
        count = int(await client.zcard("arq:queue"))
        QUEUE_BACKLOG_GAUGE.labels(queue_name="arq:queue").set(count)
        return count
    except Exception:
        return 0
