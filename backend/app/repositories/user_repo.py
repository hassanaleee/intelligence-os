"""Repository for tenant-scoped User persistence."""
from datetime import datetime, timezone
from typing import List, Optional
import uuid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.user import User, UserRole


class UserRepository:
    """Data access layer for User entities."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_by_id(self, user_id: uuid.UUID) -> Optional[User]:
        res = await self.db.execute(select(User).where(User.id == user_id))
        return res.scalar_one_or_none()

    async def get_by_id_in_org(self, user_id: uuid.UUID, org_id: uuid.UUID) -> Optional[User]:
        res = await self.db.execute(
            select(User).where(User.id == user_id, User.org_id == org_id)
        )
        return res.scalar_one_or_none()

    async def get_by_email(self, email: str) -> Optional[User]:
        res = await self.db.execute(select(User).where(User.email == email.strip().lower()))
        return res.scalar_one_or_none()

    async def list_by_org(self, org_id: uuid.UUID) -> List[User]:
        stmt = (
            select(User)
            .where(User.org_id == org_id)
            .order_by(User.created_at.asc())
        )
        res = await self.db.execute(stmt)
        return list(res.scalars().all())

    async def create(
        self,
        org_id: uuid.UUID,
        email: str,
        hashed_password: str,
        role: UserRole = UserRole.MEMBER,
        is_active: bool = True,
        user_id: Optional[uuid.UUID] = None,
    ) -> User:
        user = User(
            id=user_id or uuid.uuid4(),
            org_id=org_id,
            email=email.strip().lower(),
            hashed_password=hashed_password,
            role=role,
            is_active=is_active,
        )
        self.db.add(user)
        await self.db.flush()
        return user

    async def update_user(
        self,
        user: User,
        role: Optional[UserRole] = None,
        is_active: Optional[bool] = None,
    ) -> User:
        if role is not None:
            user.role = role
        if is_active is not None:
            user.is_active = is_active
        user.updated_at = datetime.now(timezone.utc)
        await self.db.flush()
        return user
