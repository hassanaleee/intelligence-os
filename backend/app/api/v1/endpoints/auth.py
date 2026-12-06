from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user, get_db
from app.models.user import User
from app.schemas.auth import AuthResponse, OrgRegisterRequest, SwitchOrgRequest, Token
from app.schemas.org import OrgMembershipResponse
from app.schemas.user import UserProfileResponse
from app.services.auth_service import auth_service

router = APIRouter()


@router.post(
    "/register-org",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register new organization & initial Admin user",
)
async def register_organization(
    data: OrgRegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> AuthResponse:
    """Creates a new multi-tenant Organization, Admin user, and membership."""
    return await auth_service.register_organization(db=db, data=data)


@router.post(
    "/token",
    response_model=Token,
    summary="Login / Token exchange via JSON or OAuth2 Form Data",
)
@router.post(
    "/login",
    response_model=Token,
    summary="Login via JSON or OAuth2 Form Data",
)
async def login(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> Token:
    """Authenticates a user via JSON body or OAuth2 form data."""
    content_type = request.headers.get("content-type", "")
    email: Optional[str] = None
    password: Optional[str] = None

    if "application/json" in content_type:
        try:
            body = await request.json()
            email = body.get("email") or body.get("username")
            password = body.get("password")
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid JSON payload",
            )
    else:
        try:
            form = await request.form()
            email = form.get("username") or form.get("email")
            password = form.get("password")
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid form data",
            )

    if not email or not password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Both email/username and password are required",
        )

    return await auth_service.authenticate_user(db=db, email=email, password=password)


@router.get(
    "/me",
    response_model=UserProfileResponse,
    summary="Get current authenticated user profile & organization",
)
async def get_me(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserProfileResponse:
    """Returns profile information for the authenticated user and their tenant organization."""
    return await auth_service.get_profile(db=db, current_user=current_user)


@router.get(
    "/organizations",
    response_model=List[OrgMembershipResponse],
    summary="List organizations the authenticated user belongs to",
)
async def list_my_organizations(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> List[OrgMembershipResponse]:
    """Lists all active organization memberships for the authenticated user."""
    return await auth_service.list_user_organizations(db=db, current_user=current_user)


@router.post(
    "/switch-org",
    response_model=AuthResponse,
    summary="Switch active organization context and issue scoped JWT",
)
async def switch_organization(
    payload: SwitchOrgRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> AuthResponse:
    """Re-issues a JWT scoped to another organization where the user holds an active membership."""
    return await auth_service.switch_organization(
        db=db,
        current_user=current_user,
        target_org_id=payload.org_id,
    )
