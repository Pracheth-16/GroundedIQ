"""API-registered sources, index revisions, indexing jobs and deferred storage cleanup.

Additive only: every new column on ``sources`` is nullable or has a server default, so
existing rows keep working unchanged ('config' origin, 'valid' validation state).

Downgrade drops the new tables/columns. If API-registered sources or jobs exist, that
would destroy data, so it refuses unless GKB_ALLOW_DESTRUCTIVE_DOWNGRADE=1 is set.

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-14
"""

import os
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "sources",
        sa.Column("origin", sa.String(16), nullable=False, server_default="config"),
    )
    op.add_column("sources", sa.Column("repo_identity", sa.Text()))
    op.add_column("sources", sa.Column("repo_url", sa.Text()))
    op.add_column("sources", sa.Column("access_policy", sa.String(16)))
    op.add_column(
        "sources",
        sa.Column("validation_state", sa.String(16), nullable=False, server_default="valid"),
    )
    op.add_column("sources", sa.Column("validation_error_code", sa.String(64)))
    op.add_column("sources", sa.Column("published_revision_id", postgresql.UUID(as_uuid=True)))
    op.drop_constraint("ck_sources_type", "sources", type_="check")
    op.create_check_constraint(
        "ck_sources_type", "sources", "source_type IN ('local', 'git', 'github')"
    )
    op.create_check_constraint("ck_sources_origin", "sources", "origin IN ('config', 'api')")
    op.create_check_constraint(
        "ck_sources_validation_state",
        "sources",
        "validation_state IN ('pending', 'valid', 'denied', 'invalid')",
    )
    # Idempotency key for API-registered repositories.
    op.execute(
        "CREATE UNIQUE INDEX uq_sources_api_identity ON sources "
        "(repo_identity, coalesce(subdirectory, ''), coalesce(git_ref, '')) "
        "WHERE origin = 'api'"
    )

    op.create_table(
        "index_revisions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "source_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("sources.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("commit_sha", sa.String(64)),
        sa.Column("config_hash", sa.String(64), nullable=False),
        sa.Column("job_id", postgresql.UUID(as_uuid=True)),
        sa.Column("stats", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("published_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "status IN ('staging', 'published', 'superseded', 'failed')",
            name="ck_index_revisions_status",
        ),
    )
    op.create_index(
        "uq_index_revisions_one_published",
        "index_revisions",
        ["source_id"],
        unique=True,
        postgresql_where=sa.text("status = 'published'"),
    )
    op.create_index("ix_index_revisions_source_status", "index_revisions", ["source_id", "status"])
    op.create_foreign_key(
        "fk_sources_published",
        "sources",
        "index_revisions",
        ["published_revision_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.create_table(
        "index_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "source_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("sources.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("status", sa.String(16), nullable=False, server_default="queued"),
        sa.Column("phase", sa.String(32)),
        sa.Column("progress", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("attempt", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("not_before", sa.DateTime(timezone=True)),
        sa.Column("worker_id", sa.String(128)),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("requested_ref", sa.String(255)),
        sa.Column("resolved_commit_sha", sa.String(64)),
        sa.Column("revision_id", postgresql.UUID(as_uuid=True)),
        sa.Column("error_category", sa.String(32)),
        sa.Column("error_code", sa.String(64)),
        sa.Column("error_message", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name="ck_index_jobs_status",
        ),
    )
    # At most one queued/running job per source: the database enforces the concurrency
    # guarantee even if two API workers race.
    op.create_index(
        "uq_index_jobs_one_active_per_source",
        "index_jobs",
        ["source_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )
    op.create_index("ix_index_jobs_status_created", "index_jobs", ["status", "created_at"])
    op.create_index("ix_index_jobs_source_created", "index_jobs", ["source_id", "created_at"])

    op.create_table(
        "storage_cleanup",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("path_key", sa.String(128), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("bytes_freed", sa.BigInteger()),
        sa.Column("last_error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("kind IN ('git_cache', 'tmp_dir')", name="ck_storage_cleanup_kind"),
        sa.CheckConstraint(
            "status IN ('pending', 'done', 'failed')", name="ck_storage_cleanup_status"
        ),
    )
    op.create_index(
        "uq_storage_cleanup_pending",
        "storage_cleanup",
        ["kind", "path_key"],
        unique=True,
        postgresql_where=sa.text("status = 'pending'"),
    )


def downgrade() -> None:
    bind = op.get_bind()
    api_sources = bind.execute(sa.text("SELECT count(*) FROM sources WHERE origin = 'api'"))
    jobs = bind.execute(sa.text("SELECT count(*) FROM index_jobs"))
    if (api_sources.scalar_one() or jobs.scalar_one()) and os.environ.get(
        "GKB_ALLOW_DESTRUCTIVE_DOWNGRADE"
    ) != "1":
        raise RuntimeError(
            "Downgrading 0002 would delete API-registered sources and job history. "
            "Back up the database and set GKB_ALLOW_DESTRUCTIVE_DOWNGRADE=1 to proceed."
        )
    op.execute("DELETE FROM sources WHERE origin = 'api'")
    op.drop_table("storage_cleanup")
    op.drop_table("index_jobs")
    op.drop_constraint("fk_sources_published", "sources", type_="foreignkey")
    op.drop_table("index_revisions")
    op.execute("DROP INDEX IF EXISTS uq_sources_api_identity")
    op.drop_constraint("ck_sources_validation_state", "sources", type_="check")
    op.drop_constraint("ck_sources_origin", "sources", type_="check")
    op.drop_constraint("ck_sources_type", "sources", type_="check")
    op.execute("DELETE FROM sources WHERE source_type = 'github'")
    op.create_check_constraint("ck_sources_type", "sources", "source_type IN ('local', 'git')")
    for column in (
        "published_revision_id",
        "validation_error_code",
        "validation_state",
        "access_policy",
        "repo_url",
        "repo_identity",
        "origin",
    ):
        op.drop_column("sources", column)
