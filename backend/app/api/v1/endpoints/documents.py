import logging
import os
from typing import List
import uuid
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_active_member, get_current_user, get_db
from app.models.document import DocumentStatus
from app.models.user import User
from app.repositories.document_repo import DocumentRepository
from app.schemas.document import (
    BatchDocumentUploadResponse,
    DocumentDetailResponse,
    DocumentResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from app.services.cache_service import cache_service
from app.services.document_service import (
    ingest_batch_documents,
    ingest_document_with_dedup,
)
from app.workers.queue import enqueue_document_job

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload PDF document for ingestion",
    description="Validates PDF format, deduplicates/versions by content hash, stores under tenant directory, and queues background processing.",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    allow_duplicate: bool = Query(False, description="Force creating a new document even if content hash matches"),
    current_user: User = Depends(get_current_active_member),
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    """Ingests an enterprise document scoped to the authenticated user's organization."""
    document, deduplicated = await ingest_document_with_dedup(
        file=file,
        org_id=current_user.org_id,
        user_id=current_user.id,
        db=db,
        allow_duplicate=allow_duplicate,
    )

    if not deduplicated:
        job_id = await enqueue_document_job(
            document_id=document.id,
            org_id=current_user.org_id,
            background_tasks=background_tasks,
        )
        document.job_id = job_id
        await db.commit()
        await db.refresh(document)

    resp = DocumentUploadResponse.model_validate(document)
    resp.deduplicated = deduplicated
    return resp


@router.post(
    "/upload/batch",
    response_model=BatchDocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Batch upload multiple PDF documents for background ingestion",
)
async def upload_documents_batch(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    allow_duplicate: bool = Query(False),
    current_user: User = Depends(get_current_active_member),
    db: AsyncSession = Depends(get_db),
) -> BatchDocumentUploadResponse:
    """Validates and queues multiple PDF documents concurrently."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one PDF file must be provided.",
        )

    pairs = await ingest_batch_documents(
        files=files,
        org_id=current_user.org_id,
        user_id=current_user.id,
        db=db,
        background_tasks=background_tasks,
        allow_duplicate=allow_duplicate,
    )
    items: List[DocumentUploadResponse] = []
    dedup_count = 0
    for doc, deduplicated in pairs:
        item = DocumentUploadResponse.model_validate(doc)
        item.deduplicated = deduplicated
        if deduplicated:
            dedup_count += 1
        items.append(item)

    return BatchDocumentUploadResponse(
        documents=items,
        total_submitted=len(items),
        deduplicated_count=dedup_count,
    )


@router.get(
    "",
    response_model=List[DocumentResponse],
    summary="List tenant documents",
    description="Returns all documents belonging to the caller's organization.",
)
async def list_documents(
    latest_only: bool = Query(False, description="Only return the latest version of each document"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> List[DocumentResponse]:
    """Retrieve all documents strictly filtered by the authenticated user's tenant organization."""
    repo = DocumentRepository(db)
    documents = await repo.list_by_org(org_id=current_user.org_id, latest_only=latest_only)
    return [DocumentResponse.model_validate(doc) for doc in documents]


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get document details & chunk count",
)
async def get_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentDetailResponse:
    """Fetch details for a tenant-scoped document."""
    repo = DocumentRepository(db)
    document = await repo.get_by_id(document_id=document_id, org_id=current_user.org_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    total_chunks = await repo.count_chunks(document_id=document_id, org_id=current_user.org_id)
    return DocumentDetailResponse(
        id=document.id,
        org_id=document.org_id,
        uploaded_by=document.uploaded_by,
        title=document.title,
        file_size_bytes=document.file_size_bytes,
        content_hash=document.content_hash,
        version=document.version,
        parent_document_id=document.parent_document_id,
        is_latest=document.is_latest,
        status=document.status,
        job_id=document.job_id,
        attempt_count=document.attempt_count,
        processing_duration_ms=document.processing_duration_ms,
        error_message=document.error_message,
        created_at=document.created_at,
        updated_at=document.updated_at,
        total_chunks=total_chunks,
    )


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Get lightweight background processing status for a document",
)
async def get_document_status(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentStatusResponse:
    repo = DocumentRepository(db)
    document = await repo.get_by_id(document_id=document_id, org_id=current_user.org_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    return DocumentStatusResponse.model_validate(document)


@router.post(
    "/{document_id}/retry",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Retry processing of a failed document",
)
async def retry_document_processing(
    document_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_active_member),
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    """Re-queues a FAILED document for background processing."""
    repo = DocumentRepository(db)
    document = await repo.get_by_id(document_id=document_id, org_id=current_user.org_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    if document.status in (DocumentStatus.QUEUED, DocumentStatus.PROCESSING):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document is already in '{document.status.value}' status.",
        )

    document.status = DocumentStatus.QUEUED
    document.error_message = None
    job_id = await enqueue_document_job(
        document_id=document.id,
        org_id=current_user.org_id,
        background_tasks=background_tasks,
    )
    document.job_id = job_id
    await db.commit()
    await db.refresh(document)
    return DocumentUploadResponse.model_validate(document)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete tenant document",
)
async def delete_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_active_member),
    db: AsyncSession = Depends(get_db),
):
    """Tenant-safe document deletion cascading to chunks and invalidating retrieval cache."""
    repo = DocumentRepository(db)
    document = await repo.get_by_id(document_id=document_id, org_id=current_user.org_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    if document.file_path and os.path.exists(document.file_path):
        try:
            os.remove(document.file_path)
        except OSError as exc:
            logger.warning(f"Failed to delete physical file {document.file_path}: {exc}")

    await repo.delete_document(document=document, org_id=current_user.org_id)
    await db.commit()
    await cache_service.bump_org_doc_epoch(current_user.org_id)

    return {
        "status": "success",
        "message": "Document and associated chunks deleted successfully",
        "document_id": str(document_id),
    }
