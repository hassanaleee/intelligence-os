import logging
from typing import Any, AsyncGenerator, Dict, Optional
import uuid
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import settings
from app.core.redaction import describe_database_url, redact_credentials

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""
    pass


def _attach_sqlite_pragmas(sync_engine) -> None:
    """Ensure SQLite enforces foreign key constraints (CASCADE / SET NULL)."""

    @event.listens_for(sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()


def _build_engine(url: str):
    if url.startswith("sqlite"):
        eng = create_async_engine(
            url,
            echo=settings.DEBUG,
            future=True,
            connect_args={"check_same_thread": False},
        )
        _attach_sqlite_pragmas(eng.sync_engine)
        return eng
    return create_async_engine(
        url,
        echo=settings.DEBUG,
        future=True,
        pool_size=settings.DB_POOL_SIZE,
        max_overflow=settings.DB_MAX_OVERFLOW,
        pool_timeout=settings.DB_POOL_TIMEOUT,
        pool_recycle=settings.DB_POOL_RECYCLE,
        pool_pre_ping=True,
    )


engine = _build_engine(settings.DATABASE_URL)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)

_session_factory = AsyncSessionLocal


def get_session_factory():
    """Retrieve the active async session factory."""
    return _session_factory


def set_session_factory(factory):
    """Set or override the active async session factory (e.g. for testing)."""
    global _session_factory
    _session_factory = factory


async def set_tenant_context(
    db: AsyncSession,
    org_id: Optional[uuid.UUID],
    bypass_rls: bool = False,
) -> None:
    """
    Sets PostgreSQL transaction/session-local RLS settings:
    - app.current_org_id
    - app.rls_bypass
    No-op on SQLite dialects so unit tests and offline mode remain seamless.
    """
    if not settings.ENABLE_POSTGRES_RLS:
        return
    try:
        conn = await db.connection()
        if conn.dialect.name != "postgresql":
            return
        if org_id is not None:
            await db.execute(
                text("SELECT set_config('app.current_org_id', :org_id, false);"),
                {"org_id": str(org_id)},
            )
        else:
            await db.execute(text("SELECT set_config('app.current_org_id', '', false);"))
        await db.execute(
            text("SELECT set_config('app.rls_bypass', :bypass, false);"),
            {"bypass": "on" if bypass_rls else "off"},
        )
    except Exception as exc:
        logger.debug(f"Could not apply PostgreSQL tenant RLS context: {exc}")


async def set_rls_bypass(db: AsyncSession, enabled: bool = True) -> None:
    """Enables or disables PostgreSQL RLS bypass for auth/system maintenance queries."""
    await set_tenant_context(db, org_id=None, bypass_rls=enabled)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Dependency helper to yield an asynchronous database session."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
        finally:
            await session.close()


def get_pool_stats() -> Dict[str, Any]:
    """Returns database connection pool metrics for observability."""
    try:
        pool = engine.pool
        return {
            "dialect": engine.dialect.name,
            "size": pool.size() if hasattr(pool, "size") else None,
            "checked_in": pool.checkedin() if hasattr(pool, "checkedin") else None,
            "checked_out": pool.checkedout() if hasattr(pool, "checkedout") else None,
            "overflow": pool.overflow() if hasattr(pool, "overflow") else None,
        }
    except Exception:
        return {"dialect": getattr(engine.dialect, "name", "unknown")}


async def init_db() -> None:
    """
    Verify database connectivity and ensure required PostgreSQL extensions exist:
    - uuid-ossp
    - vector (pgvector)

    Falls back to persistent local SQLite ('intelligence_os_dev.db') if PostgreSQL
    is unreachable during offline development.
    """
    global engine, AsyncSessionLocal, _session_factory
    import app.models  # ensure models are registered on Base.metadata

    logger.info("Verifying database connectivity and ensuring PostgreSQL extensions exist...")
    try:
        async with engine.begin() as conn:
            if conn.dialect.name == "postgresql":
                await conn.execute(text('CREATE EXTENSION IF NOT EXISTS "uuid-ossp";'))
                await conn.execute(text('CREATE EXTENSION IF NOT EXISTS "vector";'))
                logger.info("PostgreSQL extensions ('uuid-ossp', 'vector') verified successfully.")
            else:
                await conn.run_sync(Base.metadata.create_all)
                logger.info("Database schema verified successfully.")
    except Exception as exc:
        logger.warning(
            f"PostgreSQL connection to {describe_database_url(settings.DATABASE_URL)} failed "
            f"({type(exc).__name__}: {redact_credentials(str(exc))}). "
            "Switching to local persistent SQLite database ('intelligence_os_dev.db') for offline development..."
        )
        from pathlib import Path
        db_path = (Path(__file__).resolve().parent.parent.parent / "intelligence_os_dev.db").as_posix()
        sqlite_url = f"sqlite+aiosqlite:///{db_path}"
        engine = _build_engine(sqlite_url)
        AsyncSessionLocal = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autocommit=False,
            autoflush=False,
        )
        set_session_factory(AsyncSessionLocal)

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Local SQLite database initialized with full schema.")
