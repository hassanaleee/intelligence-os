"""Chat & conversational RAG orchestration service."""
import json
import logging
import time
from typing import AsyncIterator, List, Optional
import uuid
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.models.conversation import Conversation
from app.models.user import User
from app.repositories.conversation_repo import ConversationRepository
from app.schemas.chat import (
    ChatMessageRequest,
    ChatMessageResponse,
    CitationItem,
    ConversationCreate,
    ConversationDetailResponse,
    ConversationResponse,
)
from app.services.query_rewriter import query_rewriter
from app.services.rag_service import rag_service
from app.services.reranker_service import reranker_service
from app.services.retrieval_service import retrieval_service

logger = logging.getLogger(__name__)


class ChatService:
    """Orchestrates tenant- and user-scoped conversations and RAG execution."""

    @staticmethod
    async def create_conversation(
        db: AsyncSession,
        current_user: User,
        payload: ConversationCreate,
    ) -> Conversation:
        repo = ConversationRepository(db)
        conv = await repo.create(
            org_id=current_user.org_id,
            user_id=current_user.id,
            title=payload.title or "New Conversation",
        )
        await db.commit()
        await db.refresh(conv)
        return conv

    @staticmethod
    async def list_conversations(
        db: AsyncSession,
        current_user: User,
    ) -> List[Conversation]:
        repo = ConversationRepository(db)
        return await repo.list_for_user(org_id=current_user.org_id, user_id=current_user.id)

    @staticmethod
    async def get_conversation(
        db: AsyncSession,
        conv_id: uuid.UUID,
        current_user: User,
    ) -> ConversationDetailResponse:
        repo = ConversationRepository(db)
        conv = await repo.get_with_messages(
            conv_id=conv_id,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
        if not conv:
            raise NotFoundError("Conversation not found")

        sorted_messages = sorted(conv.messages, key=lambda m: m.created_at)
        return ConversationDetailResponse(
            id=conv.id,
            org_id=conv.org_id,
            user_id=conv.user_id,
            title=conv.title,
            created_at=conv.created_at,
            updated_at=conv.updated_at,
            messages=sorted_messages,
        )

    @staticmethod
    async def delete_conversation(
        db: AsyncSession,
        conv_id: uuid.UUID,
        current_user: User,
    ) -> None:
        repo = ConversationRepository(db)
        conv = await repo.get_for_delete(
            conv_id=conv_id,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
        if not conv:
            raise NotFoundError("Conversation not found")

        await db.delete(conv)
        await db.commit()

    @staticmethod
    async def _prepare_rag_context(
        db: AsyncSession,
        conv: Conversation,
        current_user: User,
        user_query: str,
    ):
        repo = ConversationRepository(db)
        history = sorted(conv.messages, key=lambda m: m.created_at)

        user_msg = await repo.add_message(
            conversation_id=conv.id,
            role="user",
            content=user_query,
            citations=[],
            trace_data={},
        )

        rewritten_query = await query_rewriter.rewrite_query(
            query=user_query,
            conversation_history=history,
        )

        t_retrieval_start = time.perf_counter()
        candidates = await retrieval_service.hybrid_search(
            db=db,
            org_id=current_user.org_id,
            query=rewritten_query,
            top_k=10,
        )
        retrieval_latency_ms = (time.perf_counter() - t_retrieval_start) * 1000.0

        t_rerank_start = time.perf_counter()
        reranked_candidates = await reranker_service.rerank(
            query=rewritten_query,
            candidates=candidates,
            top_k=5,
        )
        rerank_latency_ms = (time.perf_counter() - t_rerank_start) * 1000.0

        return user_msg, rewritten_query, candidates, reranked_candidates, retrieval_latency_ms, rerank_latency_ms

    @staticmethod
    async def send_message(
        db: AsyncSession,
        conv_id: uuid.UUID,
        current_user: User,
        request: ChatMessageRequest,
    ) -> ChatMessageResponse:
        repo = ConversationRepository(db)
        conv = await repo.get_with_messages(
            conv_id=conv_id,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
        if not conv:
            raise NotFoundError("Conversation not found")

        user_query = (request.question or request.content or "").strip()
        (
            user_msg,
            rewritten_query,
            candidates,
            reranked_candidates,
            retrieval_latency_ms,
            rerank_latency_ms,
        ) = await ChatService._prepare_rag_context(db, conv, current_user, user_query)

        rag_result = await rag_service.generate_rag_response(
            original_query=user_query,
            rewritten_query=rewritten_query,
            candidates=reranked_candidates,
            retrieval_candidate_count=len(candidates),
            retrieval_latency_ms=retrieval_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
        )

        assistant_msg = await repo.add_message(
            conversation_id=conv.id,
            role="assistant",
            content=rag_result["answer"],
            citations=rag_result["citations"],
            trace_data=rag_result["trace_data"],
        )

        if not conv.title or conv.title == "New Conversation":
            conv.title = user_query[:40] + ("..." if len(user_query) > 40 else "")
        await repo.touch(conv)
        await db.commit()
        await db.refresh(assistant_msg)

        citation_items = [CitationItem(**c) for c in rag_result["citations"]]
        return ChatMessageResponse(
            conversation_id=conv.id,
            user_message_id=user_msg.id,
            assistant_message_id=assistant_msg.id,
            answer=rag_result["answer"],
            citations=citation_items,
            trace_data=rag_result["trace_data"],
        )

    @staticmethod
    async def stream_message(
        db: AsyncSession,
        conv_id: uuid.UUID,
        current_user: User,
        request: ChatMessageRequest,
    ) -> AsyncIterator[str]:
        """Yields Server-Sent Events (SSE) frames for streaming chat responses."""
        repo = ConversationRepository(db)
        conv = await repo.get_with_messages(
            conv_id=conv_id,
            org_id=current_user.org_id,
            user_id=current_user.id,
        )
        if not conv:
            raise NotFoundError("Conversation not found")

        user_query = (request.question or request.content or "").strip()
        (
            user_msg,
            rewritten_query,
            candidates,
            reranked_candidates,
            retrieval_latency_ms,
            rerank_latency_ms,
        ) = await ChatService._prepare_rag_context(db, conv, current_user, user_query)

        final_payload: Optional[dict] = None
        async for event in rag_service.stream_rag_response(
            original_query=user_query,
            rewritten_query=rewritten_query,
            candidates=reranked_candidates,
            retrieval_candidate_count=len(candidates),
            retrieval_latency_ms=retrieval_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
        ):
            if event["type"] == "token":
                yield f"data: {json.dumps(event)}\n\n"
            elif event["type"] == "final":
                final_payload = event

        if final_payload is not None:
            assistant_msg = await repo.add_message(
                conversation_id=conv.id,
                role="assistant",
                content=final_payload["answer"],
                citations=final_payload["citations"],
                trace_data=final_payload["trace_data"],
            )
            if not conv.title or conv.title == "New Conversation":
                conv.title = user_query[:40] + ("..." if len(user_query) > 40 else "")
            await repo.touch(conv)
            await db.commit()
            await db.refresh(assistant_msg)

            done_event = {
                "type": "done",
                "conversation_id": str(conv.id),
                "user_message_id": str(user_msg.id),
                "assistant_message_id": str(assistant_msg.id),
                "answer": final_payload["answer"],
                "citations": final_payload["citations"],
                "trace_data": final_payload["trace_data"],
            }
            yield f"data: {json.dumps(done_event)}\n\n"


chat_service = ChatService()
