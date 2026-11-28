"""ARQ worker entrypoint: run via `arq app.workers.arq_worker.WorkerSettings`."""
import logging

from app.core.config import settings
from app.core.database import engine, init_db
from app.core.logging import configure_logging
from app.core.redis import close_redis, init_redis
from app.workers.queue import build_redis_settings
from app.workers.tasks import process_document_task, process_evaluation_task

configure_logging()
logger = logging.getLogger("intelligence_os.worker")


async def on_startup(ctx: dict) -> None:
    logger.info("Starting Intelligence OS ARQ worker...")
    await init_db()
    await init_redis()


async def on_shutdown(ctx: dict) -> None:
    logger.info("Shutting down Intelligence OS ARQ worker...")
    await close_redis()
    await engine.dispose()


class WorkerSettings:
    functions = [process_document_task, process_evaluation_task]
    on_startup = on_startup
    on_shutdown = on_shutdown
    redis_settings = build_redis_settings()
    max_jobs = settings.ARQ_MAX_JOBS
    job_timeout = settings.ARQ_JOB_TIMEOUT_SECONDS
    max_tries = settings.ARQ_MAX_TRIES
    keep_result = 3600
