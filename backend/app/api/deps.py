from typing import AsyncGenerator, Callable, Optional
import uuid
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_session_factory, set_rls_bypass, set_tenant_context
from app.core.logging import org_id_ctx, user_id_ctx
from app.core.redis import get_redis_client
from app.core.security import decode_access_token
from app.models.organization import OrganizationMembership
from app.models.user import User, UserRole

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.API_V1_STR}/auth/login"
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding an asynchronous SQLAlchemy database session."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
        finally:
            await session.close()


async def get_redis() -> AsyncGenerator[aioredis.Redis, None]:
    """FastAPI dependency yielding the shared async Redis client (or MockRedis fallback)."""
    client = await get_redis_client(allow_mock=True)
    yield client


async def get_current_user(
    db: AsyncSession = Depends(get_db),
    token: str = Depends(oauth2_scheme),
    x_organization_id: Optional[str] = Header(default=None, alias="X-Organization-ID"),
) -> User:
    """
    Validates JWT bearer token, enforces active membership for the target org_id
    (from JWT or validated X-Organization-ID header), and sets PostgreSQL RLS tenant context.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate authentication credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    payload = decode_access_token(token)
    if payload is None:
        raise credentials_exception

    user_id_str = payload.get("sub")
    if not user_id_str:
        raise credentials_exception

    try:
        user_uuid = uuid.UUID(user_id_str)
    except ValueError:
        raise credentials_exception

    # Allow user lookup across orgs before pinning tenant RLS context
    await set_rls_bypass(db, enabled=True)
    stmt = select(User).where(User.id == user_uuid)
    result = await db.execute(stmt)
    user = result.scalar_one_or_none()

    if user is None:
        raise credentials_exception
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Inactive user account",
        )

    # Resolve target org_id: explicit X-Organization-ID header (verified via membership) or JWT org_id
    token_org_id_str = payload.get("org_id")
    target_org_id = user.org_id
    if token_org_id_str:
        try:
            target_org_id = uuid.UUID(str(token_org_id_str))
        except ValueError:
            raise credentials_exception

    if x_organization_id:
        try:
            target_org_id = uuid.UUID(x_organization_id.strip())
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid X-Organization-ID header format",
            )

    if target_org_id != user.org_id:
        membership_res = await db.execute(
            select(OrganizationMembership).where(
                OrganizationMembership.org_id == target_org_id,
                OrganizationMembership.user_id == user.id,
                OrganizationMembership.is_active.is_(True),
            )
        )
        membership = membership_res.scalar_one_or_none()
        if membership is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Forbidden: User is not an active member of the requested organization",
            )
        # Reflect active org & role on the transient in-memory User instance (without dirtying DB)
        db.expunge(user)
        user.org_id = target_org_id
        user.role = membership.role
    else:
        token_role = payload.get("role")
        if token_role and hasattr(UserRole, str(token_role)):
            pass

    # Pin PostgreSQL RLS context strictly to the verified tenant org_id
    await set_tenant_context(db, user.org_id, bypass_rls=False)
    org_id_ctx.set(str(user.org_id))
    user_id_ctx.set(str(user.id))
    return user


def require_roles(*allowed_roles: UserRole) -> Callable:
    """Dependency factory enforcing RBAC role membership."""

    async def _role_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Forbidden: Requires one of roles {[r.value for r in allowed_roles]}",
            )
        return current_user

    return _role_checker


async def get_current_active_admin(
    current_user: User = Depends(get_current_user),
) -> User:
    """Ensures the authenticated user has ADMIN role."""
    if current_user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Administrative privileges required",
        )
    return current_user


async def get_current_active_member(
    current_user: User = Depends(get_current_user),
) -> User:
    """Ensures the authenticated user has write privileges (ADMIN or MEMBER, not VIEWER)."""
    if current_user.role not in (UserRole.ADMIN, UserRole.MEMBER):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Write access requires ADMIN or MEMBER role",
        )
    return current_user


async def get_current_tenant(
    current_user: User = Depends(get_current_user),
) -> uuid.UUID:
    """Extracts the verified organization ID from authenticated user context."""
    return current_user.org_id
