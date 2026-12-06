from datetime import datetime
from typing import Optional
import uuid
from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.models.user import UserRole


class OrgBase(BaseModel):
    name: str
    slug: str


class OrgCreate(BaseModel):
    name: str
    slug: Optional[str] = None


class OrgUpdate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)


class OrgResponse(OrgBase):
    id: uuid.UUID
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class OrgMembershipResponse(BaseModel):
    id: uuid.UUID
    org_id: uuid.UUID
    user_id: uuid.UUID
    role: UserRole
    is_active: bool
    organization: Optional[OrgResponse] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class OrgMemberInviteRequest(BaseModel):
    email: EmailStr
    role: UserRole = UserRole.MEMBER
    password: Optional[str] = None
