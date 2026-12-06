"""Repository for tenant-scoped Document and DocumentChunk persistence."""
from datetime import datetime, timezone
from typing import List, Optional
import uuid
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document, DocumentChunk, DocumentStatus


class DocumentRepository:
    """Data access layer enforcing strict org_id tenant isolation on documents and chunks."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_by_id(self, document_id: uuid.UUID, org_id: uuid.UUID) -> Optional[Document]:
        stmt = select(Document).where(Document.id == document_id, Document.org_id == org_id)
        res = await self.db.execute(stmt)
        return res.scalar_one_or_none()

    async def list_by_org(
        self, org_id: uuid.UUID, latest_only: bool = False
    ) -> List[Document]:
        stmt = select(Document).where(Document.org_id == org_id)
        if latest_only:
            stmt = stmt.where(Document.is_latest.is_(True))
        stmt = stmt.order_by(Document.created_at.desc())
        res = await self.db.execute(stmt)
        return list(res.scalars().all())

    async def find_by_content_hash(
        self, org_id: uuid.UUID, content_hash: str
    ) -> Optional[Document]:
        stmt = (
            select(Document)
            .where(
                Document.org_id == org_id,
                Document.content_hash == content_hash,
                Document.status.in_([DocumentStatus.COMPLETED, DocumentStatus.PROCESSING, DocumentStatus.QUEUED]),
            )
            .order_by(Document.created_at.desc())
            .limit(1)
        )
        res = await self.db.execute(stmt)
        return res.scalar_one_or_none()

    async def find_latest_by_title(
        self, org_id: uuid.UUID, title: str
    ) -> Optional[Document]:
        stmt = (
            select(Document)
            .where(
                Document.org_id == org_id,
                Document.title == title,
                Document.is_latest.is_(True),
            )
            .order_by(Document.version.desc(), Document.created_at.desc())
            .limit(1)
        )
        res = await self.db.execute(stmt)
        return res.scalar_one_or_none()

    async def mark_previous_versions_not_latest(
        self, org_id: uuid.UUID, title: str, current_document_id: uuid.UUID
    ) -> None:
        await self.db.execute(
            update(Document)
            .where(
                Document.org_id == org_id,
                Document.title == title,
                Document.id != current_document_id,
                Document.is_latest.is_(True),
            )
            .values(is_latest=False, updated_at=datetime.now(timezone.utc))
        )

    async def count_chunks(self, document_id: uuid.UUID, org_id: uuid.UUID) -> int:
        stmt = select(func.count(DocumentChunk.id)).where(
            DocumentChunk.document_id == document_id,
            DocumentChunk.org_id == org_id,
        )
        res = await self.db.execute(stmt)
        return int(res.scalar() or 0)

    async def delete_chunks(self, document_id: uuid.UUID, org_id: uuid.UUID) -> None:
        await self.db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.document_id == document_id,
                DocumentChunk.org_id == org_id,
            )
        )

    async def bulk_insert_chunks(
        self, chunks: List[DocumentChunk], batch_size: int = 64
    ) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.db.add_all(batch)
            await self.db.flush()

    async def delete_document(self, document: Document, org_id: uuid.UUID) -> None:
        await self.delete_chunks(document.id, org_id)
        await self.db.delete(document)
