"""Repository for tenant- and user-scoped Conversation and Message persistence."""
from datetime import datetime, timezone
from typing import List, Optional
import uuid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.conversation import Conversation, Message


class ConversationRepository:
    """Data access layer enforcing org_id + user_id ownership on conversations."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(
        self,
        org_id: uuid.UUID,
        user_id: uuid.UUID,
        title: Optional[str] = None,
    ) -> Conversation:
        conv = Conversation(
            org_id=org_id,
            user_id=user_id,
            title=title or "New Conversation",
        )
        self.db.add(conv)
        await self.db.flush()
        return conv

    async def list_for_user(
        self, org_id: uuid.UUID, user_id: uuid.UUID
    ) -> List[Conversation]:
        stmt = (
            select(Conversation)
            .where(
                Conversation.org_id == org_id,
                Conversation.user_id == user_id,
            )
            .order_by(Conversation.updated_at.desc())
        )
        res = await self.db.execute(stmt)
        return list(res.scalars().all())

    async def get_with_messages(
        self,
        conv_id: uuid.UUID,
        org_id: uuid.UUID,
        user_id: Optional[uuid.UUID] = None,
    ) -> Optional[Conversation]:
        stmt = (
            select(Conversation)
            .options(selectinload(Conversation.messages))
            .where(
                Conversation.id == conv_id,
                Conversation.org_id == org_id,
            )
        )
        if user_id is not None:
            stmt = stmt.where(Conversation.user_id == user_id)
        res = await self.db.execute(stmt)
        return res.scalar_one_or_none()

    async def get_for_delete(
        self,
        conv_id: uuid.UUID,
        org_id: uuid.UUID,
        user_id: Optional[uuid.UUID] = None,
    ) -> Optional[Conversation]:
        stmt = select(Conversation).where(
            Conversation.id == conv_id,
            Conversation.org_id == org_id,
        )
        if user_id is not None:
            stmt = stmt.where(Conversation.user_id == user_id)
        res = await self.db.execute(stmt)
        return res.scalar_one_or_none()

    async def add_message(
        self,
        conversation_id: uuid.UUID,
        role: str,
        content: str,
        citations: Optional[list] = None,
        trace_data: Optional[dict] = None,
    ) -> Message:
        msg = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            citations=citations or [],
            trace_data=trace_data or {},
        )
        self.db.add(msg)
        await self.db.flush()
        return msg

    async def touch(self, conv: Conversation) -> None:
        conv.updated_at = datetime.now(timezone.utc)
        await self.db.flush()
