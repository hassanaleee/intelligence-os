from datetime import datetime, timezone
import hashlib
import logging
import os
import time
from typing import List, Optional, Tuple
import uuid
from fastapi import BackgroundTasks, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_session_factory, set_tenant_context
from app.core.metrics import DOCUMENT_JOBS_TOTAL, DOCUMENT_PROCESSING_DURATION_SECONDS
from app.core.telemetry import trace_span
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.repositories.document_repo import DocumentRepository
from app.services.cache_service import cache_service
from app.services.chunker import TextChunker
from app.services.embedding_service import embedding_service
from app.services.pdf_parser import PDFParsingError, parse_pdf

logger = logging.getLogger(__name__)


async def validate_pdf_upload(file: UploadFile) -> bytes:
    """
    Validates uploaded file:
    - Extension must be .pdf
    - Content must not be empty and must not exceed MAX_UPLOAD_SIZE_BYTES
    - Magic bytes header must match PDF signature (%PDF-)
    """
    filename = file.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file extension '{ext}'. Only {settings.ALLOWED_EXTENSIONS} files are accepted.",
        )

    content = await file.read()
    file_size = len(content)

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if file_size > settings.MAX_UPLOAD_SIZE_BYTES:
        max_mb = settings.MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {max_mb}MB.",
        )

    if not content.startswith(b"%PDF"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Corrupted or invalid PDF file format (missing %PDF signature).",
        )

    return content


def compute_content_hash(content: bytes) -> str:
    """Computes deterministic SHA-256 hash of document bytes for deduplication."""
    return hashlib.sha256(content).hexdigest()


async def ingest_document(
    file: UploadFile,
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    db: AsyncSession,
    allow_duplicate: bool = False,
) -> Document:
    """
    Validates, deduplicates/versions by SHA-256 content hash & title, stores file under
    uploads/{org_id}/{document_id}.pdf, and creates the initial Document record.
    """
    doc, _ = await ingest_document_with_dedup(
        file=file,
        org_id=org_id,
        user_id=user_id,
        db=db,
        allow_duplicate=allow_duplicate,
    )
    return doc


async def ingest_document_with_dedup(
    file: UploadFile,
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    db: AsyncSession,
    allow_duplicate: bool = False,
) -> Tuple[Document, bool]:
    """Returns (Document, is_deduplicated)."""
    content = await validate_pdf_upload(file)
    content_hash = compute_content_hash(content)
    repo = DocumentRepository(db)

    if settings.DEDUPLICATE_BY_CONTENT_HASH and not allow_duplicate:
        existing = await repo.find_by_content_hash(org_id=org_id, content_hash=content_hash)
        if existing is not None:
            logger.info(
                f"Deduplicated upload for org {org_id}: matching hash {content_hash[:12]} -> doc {existing.id}"
            )
            return existing, True

    document_id = uuid.uuid4()
    title = file.filename or f"Document_{document_id.hex[:8]}.pdf"

    # Check if an earlier version with the same title exists
    prior_doc = await repo.find_latest_by_title(org_id=org_id, title=title)
    version = (prior_doc.version + 1) if prior_doc else 1
    parent_id = prior_doc.id if prior_doc else None

    org_storage_dir = settings.upload_path / str(org_id)
    org_storage_dir.mkdir(parents=True, exist_ok=True)
    file_path = org_storage_dir / f"{document_id}.pdf"

    with open(file_path, "wb") as f:
        f.write(content)

    document = Document(
        id=document_id,
        org_id=org_id,
        uploaded_by=user_id,
        title=title,
        file_path=str(file_path),
        file_size_bytes=len(content),
        content_hash=content_hash,
        version=version,
        parent_document_id=parent_id,
        is_latest=True,
        status=DocumentStatus.QUEUED,
        attempt_count=0,
    )
    db.add(document)
    await db.commit()
    await db.refresh(document)

    return document, False


async def ingest_batch_documents(
    files: List[UploadFile],
    org_id: uuid.UUID,
    user_id: uuid.UUID,
    db: AsyncSession,
    background_tasks: Optional[BackgroundTasks] = None,
    allow_duplicate: bool = False,
) -> List[Tuple[Document, bool]]:
    """Validates, stores, and enqueues multiple PDFs in a single request."""
    from app.workers.queue import enqueue_document_job

    results: List[Tuple[Document, bool]] = []
    for upload in files:
        doc, deduplicated = await ingest_document_with_dedup(
            file=upload,
            org_id=org_id,
            user_id=user_id,
            db=db,
            allow_duplicate=allow_duplicate,
        )
        if not deduplicated:
            job_id = await enqueue_document_job(
                document_id=doc.id,
                org_id=org_id,
                background_tasks=background_tasks,
            )
            doc.job_id = job_id
            await db.commit()
            await db.refresh(doc)
        results.append((doc, deduplicated))
    return results


async def process_document_pipeline(
    document_id: uuid.UUID,
    org_id: uuid.UUID,
    session_factory=None,
    raise_on_error: bool = False,
) -> None:
    """
    Background worker pipeline:
    1. Sets tenant RLS context & status = PROCESSING
    2. Parses PDF pages and extracts heading metadata
    3. Chunks text into semantic chunks with token constraints
    4. Generates embeddings and batch-inserts DocumentChunk records
    5. Marks COMPLETED (or FAILED) and invalidates tenant retrieval cache epoch
    """
    session_maker = session_factory or get_session_factory()
    t0 = time.perf_counter()

    with trace_span("document.process_pipeline", {"org_id": str(org_id), "document_id": str(document_id)}):
        async with session_maker() as db:
            await set_tenant_context(db, org_id)
            repo = DocumentRepository(db)
            document = await repo.get_by_id(document_id=document_id, org_id=org_id)

            if not document:
                logger.error(
                    f"Document {document_id} under org {org_id} not found for background processing."
                )
                return

            if document.status == DocumentStatus.COMPLETED:
                logger.info(f"Document {document_id} already COMPLETED; skipping duplicate run.")
                return

            document.status = DocumentStatus.PROCESSING
            document.attempt_count = (document.attempt_count or 0) + 1
            document.started_at = datetime.now(timezone.utc)
            document.error_message = None
            await db.commit()

            try:
                pages = parse_pdf(document.file_path)

                chunker = TextChunker(
                    chunk_size=settings.CHUNK_SIZE,
                    chunk_overlap=settings.CHUNK_OVERLAP,
                )
                chunks = chunker.chunk_pages(pages)

                if not chunks:
                    raise PDFParsingError("No valid text chunks could be extracted from PDF.")

                chunk_texts = [c.content for c in chunks]
                embeddings = await embedding_service.generate_embeddings_batch(chunk_texts)

                # Clear any partial chunks from a prior failed attempt before inserting
                await repo.delete_chunks(document_id=document_id, org_id=org_id)

                db_chunks = [
                    DocumentChunk(
                        id=uuid.uuid4(),
                        org_id=org_id,
                        document_id=document_id,
                        chunk_index=c.chunk_index,
                        content=c.content,
                        page_number=c.page_number,
                        section_heading=c.section_heading,
                        embedding=emb,
                    )
                    for c, emb in zip(chunks, embeddings)
                ]
                await repo.bulk_insert_chunks(
                    db_chunks, batch_size=max(1, settings.EMBEDDING_BATCH_SIZE)
                )

                elapsed_sec = time.perf_counter() - t0
                document.status = DocumentStatus.COMPLETED
                document.error_message = None
                document.completed_at = datetime.now(timezone.utc)
                document.processing_duration_ms = round(elapsed_sec * 1000.0, 2)

                # Supersede previous versions of the same document title
                if document.parent_document_id is not None:
                    await repo.mark_previous_versions_not_latest(
                        org_id=org_id,
                        title=document.title,
                        current_document_id=document.id,
                    )

                await db.commit()

                await cache_service.bump_org_doc_epoch(org_id)
                DOCUMENT_PROCESSING_DURATION_SECONDS.labels(status="completed").observe(elapsed_sec)
                DOCUMENT_JOBS_TOTAL.labels(status="completed").inc()
                logger.info(
                    f"Successfully processed document {document_id}: {len(chunks)} chunks in {elapsed_sec:.2f}s."
                )

            except Exception as exc:
                elapsed_sec = time.perf_counter() - t0
                logger.error(
                    f"Processing failed for document {document_id} (Org {org_id}): {exc}",
                    exc_info=True,
                )
                await db.rollback()
                await set_tenant_context(db, org_id)

                doc_reload = await repo.get_by_id(document_id=document_id, org_id=org_id)
                if doc_reload is not None:
                    doc_reload.status = DocumentStatus.FAILED
                    doc_reload.error_message = str(exc)
                    doc_reload.completed_at = datetime.now(timezone.utc)
                    doc_reload.processing_duration_ms = round(elapsed_sec * 1000.0, 2)
                    await db.commit()

                DOCUMENT_PROCESSING_DURATION_SECONDS.labels(status="failed").observe(elapsed_sec)
                DOCUMENT_JOBS_TOTAL.labels(status="failed").inc()
                if raise_on_error:
                    raise
