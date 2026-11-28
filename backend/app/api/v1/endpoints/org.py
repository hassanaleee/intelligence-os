from typing import List
import uuid
from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    get_current_active_admin,
    get_current_tenant,
    get_current_user,
    get_db,
)
from app.models.user import User
from app.schemas.org import (
    OrgCreate,
    OrgMemberInviteRequest,
    OrgMembershipResponse,
    OrgResponse,
    OrgUpdate,
)
from app.schemas.user import UserCreate, UserResponse, UserUpdate
from app.services.org_service import org_service

router = APIRouter()


@router.get(
    "",
    response_model=OrgResponse,
    summary="Get current tenant organization details",
)
async def get_current_organization(
    org_id: uuid.UUID = Depends(get_current_tenant),
    db: AsyncSession = Depends(get_db),
) -> OrgResponse:
    """Returns organization metadata for the authenticated tenant."""
    return await org_service.get_organization(db=db, org_id=org_id)


@router.post(
    "",
    response_model=OrgResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new organization for current user",
)
async def create_organization(
    payload: OrgCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OrgResponse:
    """Creates a new organization and assigns the caller as ADMIN member."""
    return await org_service.create_organization_for_user(
        db=db, current_user=current_user, payload=payload
    )


@router.patch(
    "",
    response_model=OrgResponse,
    summary="Update current organization metadata (Admin only)",
)
async def update_current_organization(
    payload: OrgUpdate,
    admin_user: User = Depends(get_current_active_admin),
    db: AsyncSession = Depends(get_db),
) -> OrgResponse:
    """Updates current organization name (requires ADMIN role)."""
    return await org_service.update_organization(
        db=db, org_id=admin_user.org_id, payload=payload
    )


@router.post(
    "/users",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create/invite user to organization (Admin only)",
)
async def create_org_user(
    data: UserCreate,
    admin_user: User = Depends(get_current_active_admin),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """Creates a new user strictly scoped to the admin's organization."""
    return await org_service.create_org_user(db=db, admin_user=admin_user, data=data)


@router.get(
    "/users",
    response_model=List[UserResponse],
    summary="List all users in the authenticated organization",
)
async def list_org_users(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> List[UserResponse]:
    """Lists all users belonging to the caller's organization."""
    return await org_service.list_org_users(db=db, org_id=current_user.org_id)


@router.patch(
    "/users/{user_id}",
    response_model=UserResponse,
    summary="Update user role or active status in organization (Admin only)",
)
async def update_org_user(
    user_id: uuid.UUID,
    payload: UserUpdate,
    admin_user: User = Depends(get_current_active_admin),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    """Updates a user's role or active flag within the admin's organization."""
    return await org_service.update_org_user(
        db=db, admin_user=admin_user, target_user_id=user_id, payload=payload
    )


@router.delete(
    "/users/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Deactivate/remove user from organization (Admin only)",
)
async def remove_org_user(
    user_id: uuid.UUID,
    admin_user: User = Depends(get_current_active_admin),
    db: AsyncSession = Depends(get_db),
):
    """Deactivates a user and their membership within the admin's organization."""
    await org_service.remove_org_user(
        db=db, admin_user=admin_user, target_user_id=user_id
    )
    return None


@router.post(
    "/members",
    response_model=OrgMembershipResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Assign existing or new user to organization membership (Admin only)",
)
async def assign_org_member(
    payload: OrgMemberInviteRequest,
    admin_user: User = Depends(get_current_active_admin),
    db: AsyncSession = Depends(get_db),
) -> OrgMembershipResponse:
    """Grants an existing or newly created user membership in the admin's organization."""
    return await org_service.invite_or_assign_member(
        db=db, admin_user=admin_user, payload=payload
    )
