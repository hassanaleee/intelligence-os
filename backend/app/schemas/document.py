from datetime import datetime
from typing import List, Optional
import uuid
from pydantic import BaseModel, ConfigDict

from app.models.document import DocumentStatus


class DocumentBase(BaseModel):
    title: str


class DocumentUploadResponse(BaseModel):
    id: uuid.UUID
    title: str
    status: DocumentStatus
    created_at: datetime
    version: int = 1
    content_hash: Optional[str] = None
    job_id: Optional[str] = None
    deduplicated: bool = False

    model_config = ConfigDict(from_attributes=True)


class BatchDocumentUploadResponse(BaseModel):
    documents: List[DocumentUploadResponse]
    total_submitted: int
    deduplicated_count: int = 0


class DocumentResponse(DocumentBase):
    id: uuid.UUID
    org_id: uuid.UUID
    uploaded_by: Optional[uuid.UUID] = None
    file_size_bytes: int
    content_hash: Optional[str] = None
    version: int = 1
    parent_document_id: Optional[uuid.UUID] = None
    is_latest: bool = True
    status: DocumentStatus
    job_id: Optional[str] = None
    attempt_count: int = 0
    processing_duration_ms: Optional[float] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentDetailResponse(DocumentResponse):
    total_chunks: int = 0

    model_config = ConfigDict(from_attributes=True)


class DocumentStatusResponse(BaseModel):
    id: uuid.UUID
    org_id: uuid.UUID
    status: DocumentStatus
    attempt_count: int = 0
    job_id: Optional[str] = None
    version: int = 1
    content_hash: Optional[str] = None
    processing_duration_ms: Optional[float] = None
    error_message: Optional[str] = None
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class DocumentChunkResponse(BaseModel):
    id: uuid.UUID
    org_id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    content: str
    page_number: Optional[int] = None
    section_heading: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)
