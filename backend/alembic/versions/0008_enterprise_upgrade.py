"""Enterprise upgrade: org memberships, document versioning/job tracking, indexes, and PostgreSQL RLS.

Revision ID: 0008_enterprise_upgrade
Revises: 0007_update_embedding_dim_384
Create Date: 2026-11-27 17:40:00.000000
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "0008_enterprise_upgrade"
down_revision: Union[str, None] = "0007_update_embedding_dim_384"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TENANT_ORG_TABLES = [
    "organization_memberships",
    "documents",
    "document_chunks",
    "conversations",
    "eval_runs",
    "eval_run_results",
    "eval_datasets",
    "eval_test_cases",
]


def upgrade() -> None:
    # 1. Create organization_memberships table
    op.create_table(
        "organization_memberships",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "org_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("organizations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "role",
            sa.Enum("ADMIN", "MEMBER", "VIEWER", name="membership_role", native_enum=False),
            nullable=False,
            server_default="MEMBER",
        ),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.UniqueConstraint("org_id", "user_id", name="uq_org_memberships_org_user"),
    )
    op.create_index("ix_organization_memberships_id", "organization_memberships", ["id"])
    op.create_index("ix_organization_memberships_org_id", "organization_memberships", ["org_id"])
    op.create_index("ix_organization_memberships_user_id", "organization_memberships", ["user_id"])

    # Backfill memberships for existing users
    op.execute(
        """
        INSERT INTO organization_memberships (id, org_id, user_id, role, is_active, created_at, updated_at)
        SELECT id, org_id, id, role, is_active, created_at, updated_at
        FROM users
        ON CONFLICT (org_id, user_id) DO NOTHING;
        """
    )

    # 2. Add document versioning, deduplication, and job tracking columns
    op.add_column("documents", sa.Column("content_hash", sa.String(length=64), nullable=True))
    op.add_column("documents", sa.Column("version", sa.Integer(), nullable=False, server_default="1"))
    op.add_column(
        "documents",
        sa.Column(
            "parent_document_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column("documents", sa.Column("is_latest", sa.Boolean(), nullable=False, server_default=sa.true()))
    op.add_column("documents", sa.Column("job_id", sa.String(length=128), nullable=True))
    op.add_column("documents", sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("documents", sa.Column("started_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("documents", sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("documents", sa.Column("processing_duration_ms", sa.Float(), nullable=True))

    op.create_index("ix_documents_content_hash", "documents", ["content_hash"])
    op.create_index("ix_documents_org_id_status", "documents", ["org_id", "status"])
    op.create_index("ix_documents_org_id_content_hash", "documents", ["org_id", "content_hash"])
    op.create_index("ix_documents_org_id_is_latest", "documents", ["org_id", "is_latest"])
    op.create_index(
        "ix_conversations_org_id_user_id_updated",
        "conversations",
        ["org_id", "user_id", "updated_at"],
    )

    # 3. Tune HNSW index parameters for balanced recall & query speed
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_embedding_hnsw;")
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw
        ON document_chunks USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);
        """
    )

    # 4. Enable PostgreSQL Row-Level Security (RLS) on all tenant-scoped tables
    for tbl in ["users"] + _TENANT_ORG_TABLES:
        op.execute(f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY;")
        op.execute(f"ALTER TABLE {tbl} FORCE ROW LEVEL SECURITY;")
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{tbl} ON {tbl};")
        op.execute(
            f"""
            CREATE POLICY tenant_isolation_{tbl} ON {tbl}
            USING (
                current_setting('app.rls_bypass', true) = 'on'
                OR org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid
            )
            WITH CHECK (
                current_setting('app.rls_bypass', true) = 'on'
                OR org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid
            );
            """
        )

    # Messages inherit tenant scope from parent conversation
    op.execute("ALTER TABLE messages ENABLE ROW LEVEL SECURITY;")
    op.execute("ALTER TABLE messages FORCE ROW LEVEL SECURITY;")
    op.execute("DROP POLICY IF EXISTS tenant_isolation_messages ON messages;")
    op.execute(
        """
        CREATE POLICY tenant_isolation_messages ON messages
        USING (
            current_setting('app.rls_bypass', true) = 'on'
            OR EXISTS (
                SELECT 1 FROM conversations c
                WHERE c.id = messages.conversation_id
                AND c.org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid
            )
        )
        WITH CHECK (
            current_setting('app.rls_bypass', true) = 'on'
            OR EXISTS (
                SELECT 1 FROM conversations c
                WHERE c.id = messages.conversation_id
                AND c.org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid
            )
        );
        """
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS tenant_isolation_messages ON messages;")
    op.execute("ALTER TABLE messages DISABLE ROW LEVEL SECURITY;")

    for tbl in ["users"] + _TENANT_ORG_TABLES:
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation_{tbl} ON {tbl};")
        op.execute(f"ALTER TABLE {tbl} DISABLE ROW LEVEL SECURITY;")

    op.drop_index("ix_conversations_org_id_user_id_updated", table_name="conversations")
    op.drop_index("ix_documents_org_id_is_latest", table_name="documents")
    op.drop_index("ix_documents_org_id_content_hash", table_name="documents")
    op.drop_index("ix_documents_org_id_status", table_name="documents")
    op.drop_index("ix_documents_content_hash", table_name="documents")

    op.drop_column("documents", "processing_duration_ms")
    op.drop_column("documents", "completed_at")
    op.drop_column("documents", "started_at")
    op.drop_column("documents", "attempt_count")
    op.drop_column("documents", "job_id")
    op.drop_column("documents", "is_latest")
    op.drop_column("documents", "parent_document_id")
    op.drop_column("documents", "version")
    op.drop_column("documents", "content_hash")

    op.drop_table("organization_memberships")
