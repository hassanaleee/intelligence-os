"""Organization, membership, and tenant user management service."""
from typing import List
import uuid
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import set_rls_bypass, set_tenant_context
from app.core.exceptions import ConflictError, ForbiddenError, NotFoundError, ValidationError
from app.core.security import get_password_hash_async
from app.models.user import User, UserRole
from app.repositories.organization_repo import OrganizationRepository
from app.repositories.user_repo import UserRepository
from app.schemas.org import OrgCreate, OrgMemberInviteRequest, OrgMembershipResponse, OrgResponse, OrgUpdate
from app.schemas.user import UserCreate, UserResponse, UserUpdate
from app.services.auth_service import slugify
from app.services.cache_service import cache_service


class OrgService:
    """Handles organization metadata, user management, and multi-org memberships."""

    @staticmethod
    async def get_organization(db: AsyncSession, org_id: uuid.UUID) -> OrgResponse:
        cached = await cache_service.get_org_metadata(org_id)
        if cached is not None:
            return OrgResponse.model_validate(cached)

        repo = OrganizationRepository(db)
        org = await repo.get_by_id(org_id)
        if org is None:
            raise NotFoundError("Organization not found")
        resp = OrgResponse.model_validate(org)
        await cache_service.set_org_metadata(org_id, resp.model_dump(mode="json"))
        return resp

    @staticmethod
    async def create_organization_for_user(
        db: AsyncSession,
        current_user: User,
        payload: OrgCreate,
    ) -> OrgResponse:
        await set_rls_bypass(db, enabled=True)
        org_repo = OrganizationRepository(db)
        slug = payload.slug.strip().lower() if payload.slug else slugify(payload.name)
        if await org_repo.get_by_slug(slug) is not None:
            raise ConflictError(f"Organization slug '{slug}' already exists.")

        org = await org_repo.create(name=payload.name.strip(), slug=slug)
        await org_repo.create_membership(
            org_id=org.id,
            user_id=current_user.id,
            role=UserRole.ADMIN,
            is_active=True,
        )
        await db.commit()
        await db.refresh(org)
        return OrgResponse.model_validate(org)

    @staticmethod
    async def update_organization(
        db: AsyncSession,
        org_id: uuid.UUID,
        payload: OrgUpdate,
    ) -> OrgResponse:
        repo = OrganizationRepository(db)
        org = await repo.get_by_id(org_id)
        if org is None:
            raise NotFoundError("Organization not found")
        await repo.update_name(org, payload.name.strip())
        await db.commit()
        await db.refresh(org)
        await cache_service.invalidate_org_metadata(org_id)
        return OrgResponse.model_validate(org)

    @staticmethod
    async def create_org_user(
        db: AsyncSession,
        admin_user: User,
        data: UserCreate,
    ) -> UserResponse:
        user_repo = UserRepository(db)
        org_repo = OrganizationRepository(db)

        if await user_repo.get_by_email(data.email) is not None:
            raise ValidationError(f"User with email '{data.email}' already exists.")

        role = data.role or UserRole.MEMBER
        hashed = await get_password_hash_async(data.password)
        new_user = await user_repo.create(
            org_id=admin_user.org_id,
            email=data.email,
            hashed_password=hashed,
            role=role,
            is_active=True,
        )
        await org_repo.create_membership(
            org_id=admin_user.org_id,
            user_id=new_user.id,
            role=role,
            is_active=True,
        )
        await db.commit()
        await db.refresh(new_user)
        return UserResponse.model_validate(new_user)

    @staticmethod
    async def invite_or_assign_member(
        db: AsyncSession,
        admin_user: User,
        payload: OrgMemberInviteRequest,
    ) -> OrgMembershipResponse:
        await set_rls_bypass(db, enabled=True)
        user_repo = UserRepository(db)
        org_repo = OrganizationRepository(db)
        existing_user = await user_repo.get_by_email(payload.email)

        if existing_user is None:
            if not payload.password:
                raise ValidationError("Password is required when inviting a brand new user.")
            hashed = await get_password_hash_async(payload.password)
            existing_user = await user_repo.create(
                org_id=admin_user.org_id,
                email=payload.email,
                hashed_password=hashed,
                role=payload.role,
                is_active=True,
            )

        existing_membership = await org_repo.get_membership(admin_user.org_id, existing_user.id)
        if existing_membership is not None:
            existing_membership.role = payload.role
            existing_membership.is_active = True
            membership = existing_membership
        else:
            membership = await org_repo.create_membership(
                org_id=admin_user.org_id,
                user_id=existing_user.id,
                role=payload.role,
                is_active=True,
            )

        org = await org_repo.get_by_id(admin_user.org_id)
        await db.commit()
        await db.refresh(membership)
        await set_tenant_context(db, admin_user.org_id)
        return OrgMembershipResponse(
            id=membership.id,
            org_id=membership.org_id,
            user_id=membership.user_id,
            role=membership.role,
            is_active=membership.is_active,
            organization=OrgResponse.model_validate(org) if org else None,
            created_at=membership.created_at,
        )

    @staticmethod
    async def list_org_users(db: AsyncSession, org_id: uuid.UUID) -> List[UserResponse]:
        user_repo = UserRepository(db)
        users = await user_repo.list_by_org(org_id)
        return [UserResponse.model_validate(u) for u in users]

    @staticmethod
    async def update_org_user(
        db: AsyncSession,
        admin_user: User,
        target_user_id: uuid.UUID,
        payload: UserUpdate,
    ) -> UserResponse:
        user_repo = UserRepository(db)
        org_repo = OrganizationRepository(db)
        user = await user_repo.get_by_id_in_org(target_user_id, admin_user.org_id)
        if user is None:
            raise NotFoundError("User not found in organization")

        if user.id == admin_user.id and payload.is_active is False:
            raise ValidationError("Administrators cannot deactivate their own account.")

        await user_repo.update_user(user, role=payload.role, is_active=payload.is_active)
        membership = await org_repo.get_membership(admin_user.org_id, user.id)
        if membership is not None:
            if payload.role is not None:
                membership.role = payload.role
            if payload.is_active is not None:
                membership.is_active = payload.is_active

        await db.commit()
        await db.refresh(user)
        await cache_service.invalidate_user_profile(user.id, admin_user.org_id)
        return UserResponse.model_validate(user)

    @staticmethod
    async def remove_org_user(
        db: AsyncSession,
        admin_user: User,
        target_user_id: uuid.UUID,
    ) -> None:
        if target_user_id == admin_user.id:
            raise ValidationError("Administrators cannot remove themselves.")

        user_repo = UserRepository(db)
        org_repo = OrganizationRepository(db)
        user = await user_repo.get_by_id_in_org(target_user_id, admin_user.org_id)
        if user is None:
            raise NotFoundError("User not found in organization")

        membership = await org_repo.get_membership(admin_user.org_id, user.id)
        if membership is not None:
            membership.is_active = False
        user.is_active = False
        await db.commit()
        await cache_service.invalidate_user_profile(user.id, admin_user.org_id)


org_service = OrgService()
