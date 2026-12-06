"""Authentication and tenant onboarding business logic service."""
import re
from typing import List, Optional
import uuid
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import set_rls_bypass, set_tenant_context
from app.core.exceptions import ConflictError, ForbiddenError, NotFoundError, UnauthorizedError, ValidationError
from app.core.security import create_access_token, get_password_hash_async, verify_password_async
from app.models.user import User, UserRole
from app.repositories.organization_repo import OrganizationRepository
from app.repositories.user_repo import UserRepository
from app.schemas.auth import AuthResponse, OrgRegisterRequest, Token
from app.schemas.org import OrgMembershipResponse, OrgResponse
from app.schemas.user import UserProfileResponse, UserResponse
from app.services.cache_service import cache_service


def slugify(text: str) -> str:
    """Generate a clean URL-friendly slug from an organization name."""
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    return text.strip("-") or "org"


class AuthService:
    """Handles tenant registration, credential verification, and org-scoped JWT issuance."""

    @staticmethod
    async def register_organization(
        db: AsyncSession,
        data: OrgRegisterRequest,
    ) -> AuthResponse:
        await set_rls_bypass(db, enabled=True)
        org_repo = OrganizationRepository(db)
        user_repo = UserRepository(db)

        slug = data.org_slug.strip().lower() if data.org_slug else slugify(data.org_name)
        if await org_repo.get_by_slug(slug) is not None:
            raise ValidationError(
                f"Organization with slug '{slug}' already exists. Please choose a different name or slug."
            )

        if await user_repo.get_by_email(data.admin_email) is not None:
            raise ValidationError(f"Email '{data.admin_email}' is already registered.")

        org = await org_repo.create(name=data.org_name.strip(), slug=slug)
        hashed = await get_password_hash_async(data.admin_password)
        admin_user = await user_repo.create(
            org_id=org.id,
            email=data.admin_email,
            hashed_password=hashed,
            role=UserRole.ADMIN,
            is_active=True,
        )
        await org_repo.create_membership(
            org_id=org.id,
            user_id=admin_user.id,
            role=UserRole.ADMIN,
            is_active=True,
        )

        await db.commit()
        await db.refresh(org)
        await db.refresh(admin_user)

        role_str = admin_user.role.value if hasattr(admin_user.role, "value") else str(admin_user.role)
        access_token = create_access_token(
            subject=admin_user.id,
            org_id=org.id,
            role=role_str,
        )

        return AuthResponse(
            access_token=access_token,
            token_type="bearer",
            user=UserResponse.model_validate(admin_user),
            organization=OrgResponse.model_validate(org),
        )

    @staticmethod
    async def authenticate_user(
        db: AsyncSession,
        email: str,
        password: str,
    ) -> Token:
        await set_rls_bypass(db, enabled=True)
        user_repo = UserRepository(db)
        user = await user_repo.get_by_email(email)

        if not user or not await verify_password_async(password, user.hashed_password):
            raise UnauthorizedError("Incorrect email or password")

        if not user.is_active:
            raise ForbiddenError("User account is inactive")

        role_str = user.role.value if hasattr(user.role, "value") else str(user.role)
        access_token = create_access_token(
            subject=user.id,
            org_id=user.org_id,
            role=role_str,
        )
        return Token(access_token=access_token, token_type="bearer")

    @staticmethod
    async def get_profile(
        db: AsyncSession,
        current_user: User,
    ) -> UserProfileResponse:
        cached = await cache_service.get_user_profile(current_user.id, current_user.org_id)
        if cached is not None:
            return UserProfileResponse.model_validate(cached)

        org_repo = OrganizationRepository(db)
        org = await org_repo.get_by_id(current_user.org_id)
        profile = UserProfileResponse(
            id=current_user.id,
            org_id=current_user.org_id,
            email=current_user.email,
            role=current_user.role,
            is_active=current_user.is_active,
            created_at=current_user.created_at,
            updated_at=current_user.updated_at,
            organization=OrgResponse.model_validate(org) if org else None,
        )
        await cache_service.set_user_profile(
            current_user.id, current_user.org_id, profile.model_dump(mode="json")
        )
        return profile

    @staticmethod
    async def list_user_organizations(
        db: AsyncSession,
        current_user: User,
    ) -> List[OrgMembershipResponse]:
        org_repo = OrganizationRepository(db)
        rows = await org_repo.list_user_memberships(current_user.id)
        if not rows:
            # Backward compatibility for pre-existing users without a membership row
            org = await org_repo.get_by_id(current_user.org_id)
            if org is None:
                return []
            membership = await org_repo.create_membership(
                org_id=org.id,
                user_id=current_user.id,
                role=current_user.role,
                is_active=current_user.is_active,
            )
            await db.commit()
            rows = [(membership, org)]

        return [
            OrgMembershipResponse(
                id=m.id,
                org_id=m.org_id,
                user_id=m.user_id,
                role=m.role,
                is_active=m.is_active,
                organization=OrgResponse.model_validate(org),
                created_at=m.created_at,
            )
            for m, org in rows
        ]

    @staticmethod
    async def switch_organization(
        db: AsyncSession,
        current_user: User,
        target_org_id: uuid.UUID,
    ) -> AuthResponse:
        org_repo = OrganizationRepository(db)
        membership = await org_repo.get_membership(target_org_id, current_user.id)
        if membership is None or not membership.is_active:
            if current_user.org_id != target_org_id:
                raise ForbiddenError("User does not have active membership in the target organization.")
            role = current_user.role
        else:
            role = membership.role

        org = await org_repo.get_by_id(target_org_id)
        if org is None:
            raise NotFoundError("Target organization not found")

        await set_tenant_context(db, target_org_id)
        role_str = role.value if hasattr(role, "value") else str(role)
        token = create_access_token(
            subject=current_user.id,
            org_id=target_org_id,
            role=role_str,
        )
        user_resp = UserResponse(
            id=current_user.id,
            org_id=target_org_id,
            email=current_user.email,
            role=role,
            is_active=current_user.is_active,
            created_at=current_user.created_at,
            updated_at=current_user.updated_at,
        )
        return AuthResponse(
            access_token=token,
            token_type="bearer",
            user=user_resp,
            organization=OrgResponse.model_validate(org),
        )


auth_service = AuthService()
