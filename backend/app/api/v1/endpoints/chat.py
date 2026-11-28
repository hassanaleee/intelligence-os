from typing import List
import uuid

from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_active_member, get_current_user, get_db
from app.models.user import User
from app.schemas.chat import (
    ChatMessageRequest,
    ChatMessageResponse,
    ConversationCreate,
    ConversationDetailResponse,
    ConversationResponse,
)
from app.services.chat_service import chat_service

router = APIRouter()


@router.post(
    "/conversations",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create Conversation Thread",
)
async def create_conversation(
    payload: ConversationCreate = ConversationCreate(),
    current_user: User = Depends(get_current_active_member),
    db: AsyncSession = Depends(get_db),
) -> ConversationResponse:
    """Create a new conversation thread scoped to user & org."""
    return await chat_service.create_conversation(
        db=db, current_user=current_user, payload=payload
    )


@router.get(
    "/conversations",
    response_model=List[ConversationResponse],
    status_code=status.HTTP_200_OK,
    summary="List Conversations",
)
async def list_conversations(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> List[ConversationResponse]:
    """List user's conversations within tenant org_id."""
    return await chat_service.list_conversations(db=db, current_user=current_user)


@router.get(
    "/conversations/{conv_id}",
    response_model=ConversationDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Conversation Message History",
)
async def get_conversation(
    conv_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ConversationDetailResponse:
    """Retrieve message history for a conversation thread."""
    return await chat_service.get_conversation(
        db=db, conv_id=conv_id, current_user=current_user
    )


@router.delete(
    "/conversations/{conv_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete Conversation Thread",
)
async def delete_conversation(
    conv_id: uuid.UUID,
    current_user: User = Depends(get_current_active_member),
    db: AsyncSession = Depends(get_db),
):
    """Delete a conversation thread."""
    await chat_service.delete_conversation(
        db=db, conv_id=conv_id, current_user=current_user
    )
    return None


@router.post(
    "/conversations/{conv_id}/messages",
    response_model=ChatMessageResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute Full RAG Chat Query",
)
async def send_chat_message(
    conv_id: uuid.UUID,
    request: ChatMessageRequest,
    current_user: User = Depends(get_current_active_member),
    db: AsyncSession = Depends(get_db),
) -> ChatMessageResponse:
    """Executes the end-to-end grounded RAG pipeline for a conversation turn."""
    return await chat_service.send_message(
        db=db, conv_id=conv_id, current_user=current_user, request=request
    )


@router.post(
    "/conversations/{conv_id}/messages/stream",
    summary="Execute Streaming RAG Chat Query (SSE)",
)
async def stream_chat_message(
    conv_id: uuid.UUID,
    request: ChatMessageRequest,
    current_user: User = Depends(get_current_active_member),
    db: AsyncSession = Depends(get_db),
):
    """Streams incremental tokens and final citations/trace via Server-Sent Events."""
    return StreamingResponse(
        chat_service.stream_message(
            db=db, conv_id=conv_id, current_user=current_user, request=request
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
