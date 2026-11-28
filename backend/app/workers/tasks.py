"""ARQ background worker task definitions with distributed locking, retries, and DLQ."""
from datetime import datetime, timezone
import json
import logging
from typing import Any, Dict, Optional
import uuid
from arq import Retry

from app.core.config import settings
from app.core.metrics import BACKGROUND_JOB_FAILURES_TOTAL
from app.core.redis import get_redis_client
from app.services.cache_service import cache_service
from app.services.document_service import process_document_pipeline
from app.services.evaluation_service import process_evaluation_run_background
from app.services.pdf_parser import PDFParsingError

logger = logging.getLogger(__name__)

DLQ_DOCUMENTS_KEY = "ios:v1:dlq:documents"


async def _record_dead_letter(payload: Dict[str, Any]) -> None:
    """Stores failed job diagnostics in a bounded Redis dead-letter list."""
    try:
        client = await get_redis_client(allow_mock=True)
        await client.lpush(DLQ_DOCUMENTS_KEY, json.dumps(payload, default=str))
        await client.ltrim(DLQ_DOCUMENTS_KEY, 0, 499)
    except Exception as exc:
        logger.debug(f"Could not write dead-letter record: {exc}")


async def process_document_task(
    ctx: Dict[str, Any],
    document_id_str: str,
    org_id_str: str,
) -> Dict[str, Any]:
    """
    ARQ task executing document parsing, chunking, and embedding with:
    - Distributed lock deduplication across worker replicas
    - Exponential backoff retries on transient failures
    - Dead-letter recording on permanent failure
    """
    doc_id = uuid.UUID(document_id_str)
    org_id = uuid.UUID(org_id_str)
    job_try = int(ctx.get("job_try", 1))
    max_tries = settings.ARQ_MAX_TRIES
    lock_name = f"doc:{org_id}:{doc_id}"

    acquired = await cache_service.acquire_lock(
        lock_name, ttl_seconds=settings.ARQ_JOB_TIMEOUT_SECONDS
    )
    if not acquired:
        logger.info(f"Skipping duplicate concurrent processing for document {doc_id} (lock active).")
        return {"status": "skipped_locked", "document_id": document_id_str}

    try:
        await process_document_pipeline(
            document_id=doc_id,
            org_id=org_id,
            raise_on_error=True,
        )
        return {"status": "completed", "document_id": document_id_str, "attempt": job_try}

    except PDFParsingError as non_retryable_exc:
        # Malformed/encrypted/empty PDFs should fail immediately without wasting retries
        BACKGROUND_JOB_FAILURES_TOTAL.labels(job_type="document_ingestion").inc()
        await _record_dead_letter(
            {
                "document_id": document_id_str,
                "org_id": org_id_str,
                "attempt": job_try,
                "error": str(non_retryable_exc),
                "retryable": False,
                "failed_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        return {"status": "failed", "document_id": document_id_str, "error": str(non_retryable_exc)}

    except Exception as exc:
        if job_try < max_tries:
            defer_seconds = settings.ARQ_RETRY_DELAY_SECONDS * (2 ** (job_try - 1))
            logger.warning(
                f"Document {doc_id} attempt {job_try}/{max_tries} failed ({exc}); retrying in {defer_seconds}s."
            )
            raise Retry(defer=defer_seconds)

        BACKGROUND_JOB_FAILURES_TOTAL.labels(job_type="document_ingestion").inc()
        await _record_dead_letter(
            {
                "document_id": document_id_str,
                "org_id": org_id_str,
                "attempt": job_try,
                "error": str(exc),
                "retryable": True,
                "failed_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        logger.error(f"Document {doc_id} permanently failed after {job_try} attempts: {exc}")
        return {"status": "failed", "document_id": document_id_str, "error": str(exc)}

    finally:
        await cache_service.release_lock(lock_name)


async def process_evaluation_task(
    ctx: Dict[str, Any],
    run_id_str: str,
    org_id_str: str,
    dataset_name: str,
    judge_type: str,
    limit: Optional[int],
    offline: bool,
    dataset_id_str: Optional[str] = None,
) -> Dict[str, Any]:
    """ARQ task executing RAG evaluation benchmarks asynchronously in worker processes."""
    run_id = uuid.UUID(run_id_str)
    org_id = uuid.UUID(org_id_str)
    dataset_id = uuid.UUID(dataset_id_str) if dataset_id_str else None
    try:
        await process_evaluation_run_background(
            run_id=run_id,
            org_id=org_id,
            dataset_name=dataset_name,
            judge_type=judge_type,
            limit=limit,
            offline=offline,
            dataset_id=dataset_id,
        )
        return {"status": "completed", "run_id": run_id_str}
    except Exception as exc:
        BACKGROUND_JOB_FAILURES_TOTAL.labels(job_type="evaluation_run").inc()
        logger.error(f"Evaluation task {run_id} failed: {exc}", exc_info=True)
        return {"status": "failed", "run_id": run_id_str, "error": str(exc)}
