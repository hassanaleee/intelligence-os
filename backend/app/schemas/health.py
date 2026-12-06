from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Schema representing system health status across core services."""

    status: str = Field(
        ...,
        description="Overall health status ('healthy', 'degraded', or 'unhealthy')",
        examples=["healthy"],
    )
    database: str = Field(
        ...,
        description="PostgreSQL connection status ('connected' or error message)",
        examples=["connected"],
    )
    redis: str = Field(
        ...,
        description="Redis connection status ('connected' or error message)",
        examples=["connected"],
    )
    pgvector_ready: bool = Field(
        ...,
        description="Indicates if the PostgreSQL vector extension is active",
        examples=[True],
    )
    queue_backlog: int = Field(default=0, description="Queued ARQ background jobs")
    db_pool: Optional[Dict[str, Any]] = Field(default=None, description="DB connection pool metrics")
    version: Optional[str] = Field(default=None, description="Application version")
