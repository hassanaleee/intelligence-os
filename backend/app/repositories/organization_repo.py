"""Repository for Organization and OrganizationMembership persistence."""
from datetime import datetime, timezone
from typing import List, Optional, Tuple
import uuid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.organization import Organization, OrganizationMembership
from app.models.user import UserRole


class OrganizationRepository:
    """Data access layer for organizations and memberships."""

    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_by_id(self, org_id: uuid.UUID) -> Optional[Organization]:
        res = await self.db.execute(select(Organization).where(Organization.id == org_id))
        return res.scalar_one_or_none()

    async def get_by_slug(self, slug: str) -> Optional[Organization]:
        res = await self.db.execute(select(Organization).where(Organization.slug == slug))
        return res.scalar_one_or_none()

    async def create(self, name: str, slug: str, org_id: Optional[uuid.UUID] = None) -> Organization:
        org = Organization(
            id=org_id or uuid.uuid4(),
            name=name,
            slug=slug,
        )
        self.db.add(org)
        await self.db.flush()
        return org

    async def update_name(self, org: Organization, name: str) -> Organization:
        org.name = name
        org.updated_at = datetime.now(timezone.utc)
        await self.db.flush()
        return org

    async def get_membership(
        self, org_id: uuid.UUID, user_id: uuid.UUID
    ) -> Optional[OrganizationMembership]:
        res = await self.db.execute(
            select(OrganizationMembership).where(
                OrganizationMembership.org_id == org_id,
                OrganizationMembership.user_id == user_id,
            )
        )
        return res.scalar_one_or_none()

    async def create_membership(
        self,
        org_id: uuid.UUID,
        user_id: uuid.UUID,
        role: UserRole = UserRole.MEMBER,
        is_active: bool = True,
    ) -> OrganizationMembership:
        membership = OrganizationMembership(
            id=uuid.uuid4(),
            org_id=org_id,
            user_id=user_id,
            role=role,
            is_active=is_active,
        )
        self.db.add(membership)
        await self.db.flush()
        return membership

    async def list_user_memberships(
        self, user_id: uuid.UUID
    ) -> List[Tuple[OrganizationMembership, Organization]]:
        stmt = (
            select(OrganizationMembership, Organization)
            .join(Organization, OrganizationMembership.org_id == Organization.id)
            .where(
                OrganizationMembership.user_id == user_id,
                OrganizationMembership.is_active.is_(True),
            )
            .order_by(Organization.created_at.asc())
        )
        res = await self.db.execute(stmt)
        return list(res.all())
