"""Versioned index: documents become immutable versions linked to index revisions.

Upgrade (non-destructive):
* documents gain ``logical_id`` (backfilled to the existing ``id``, which already equals
  uuid5(source, path)) and ``git_blob_sha``.
* The unique key moves from (source_id, relative_path) to
  (source_id, relative_path, content_hash, index_config_hash).
* ``revision_documents`` links versions to revisions.
* Every source that has been indexed (or has documents) gets one 'published' revision
  containing all of its current documents, and ``sources.published_revision_id`` points at
  it. Existing document IDs and chunk IDs are unchanged, so existing citations and
  evaluation IDs stay valid.

Downgrade keeps only the documents of each source's published revision (other versions
would violate the old unique key). If that would delete anything it refuses unless
GKB_ALLOW_DESTRUCTIVE_DOWNGRADE=1 is set.

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-14
"""

import os
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("logical_id", postgresql.UUID(as_uuid=True)))
    op.add_column("documents", sa.Column("git_blob_sha", sa.String(64)))
    op.execute("UPDATE documents SET logical_id = id")
    op.alter_column("documents", "logical_id", nullable=False)
    op.create_index("ix_documents_logical_id", "documents", ["logical_id"])
    op.drop_constraint("uq_documents_source_path", "documents", type_="unique")
    op.create_unique_constraint(
        "uq_documents_version",
        "documents",
        ["source_id", "relative_path", "content_hash", "index_config_hash"],
    )

    op.create_table(
        "revision_documents",
        sa.Column(
            "revision_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("index_revisions.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("relative_path", sa.Text(), nullable=False),
        sa.UniqueConstraint("revision_id", "relative_path", name="uq_revision_documents_path"),
    )
    op.create_index("ix_revision_documents_document", "revision_documents", ["document_id"])

    # Backfill: one published revision per indexed source. gen_random_uuid() is built in
    # since PostgreSQL 13.
    op.execute(
        """
        INSERT INTO index_revisions
            (id, source_id, status, commit_sha, config_hash, stats, created_at, published_at)
        SELECT gen_random_uuid(), s.id, 'published', s.last_indexed_revision,
               coalesce((SELECT d.index_config_hash FROM documents d
                         WHERE d.source_id = s.id LIMIT 1), 'legacy'),
               jsonb_build_object('backfilled', true),
               now(), coalesce(s.last_indexed_at, now())
        FROM sources s
        WHERE s.last_indexed_at IS NOT NULL
           OR EXISTS (SELECT 1 FROM documents d WHERE d.source_id = s.id)
        """
    )
    op.execute(
        """
        UPDATE sources s SET published_revision_id = r.id
        FROM index_revisions r
        WHERE r.source_id = s.id AND r.status = 'published'
        """
    )
    op.execute(
        """
        INSERT INTO revision_documents (revision_id, document_id, relative_path)
        SELECT s.published_revision_id, d.id, d.relative_path
        FROM documents d JOIN sources s ON s.id = d.source_id
        WHERE s.published_revision_id IS NOT NULL
        """
    )


def downgrade() -> None:
    bind = op.get_bind()
    doomed = bind.execute(
        sa.text(
            """
            SELECT count(*) FROM documents d
            WHERE NOT EXISTS (
                SELECT 1 FROM revision_documents rd
                JOIN sources s ON s.published_revision_id = rd.revision_id
                WHERE rd.document_id = d.id)
            """
        )
    ).scalar_one()
    if doomed and os.environ.get("GKB_ALLOW_DESTRUCTIVE_DOWNGRADE") != "1":
        raise RuntimeError(
            f"Downgrading 0003 would delete {doomed} unpublished document versions. "
            "Back up the database and set GKB_ALLOW_DESTRUCTIVE_DOWNGRADE=1 to proceed."
        )
    op.execute(
        """
        DELETE FROM documents d
        WHERE NOT EXISTS (
            SELECT 1 FROM revision_documents rd
            JOIN sources s ON s.published_revision_id = rd.revision_id
            WHERE rd.document_id = d.id)
        """
    )
    op.drop_table("revision_documents")
    op.drop_constraint("uq_documents_version", "documents", type_="unique")
    op.create_unique_constraint(
        "uq_documents_source_path", "documents", ["source_id", "relative_path"]
    )
    op.drop_index("ix_documents_logical_id", table_name="documents")
    op.drop_column("documents", "git_blob_sha")
    op.drop_column("documents", "logical_id")
    op.execute("UPDATE sources SET published_revision_id = NULL")
    op.execute("DELETE FROM index_revisions")
