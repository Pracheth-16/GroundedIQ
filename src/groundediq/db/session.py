"""Engine and session management."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from groundediq.config import Settings
from groundediq.errors import DatabaseUnavailableError


def create_db_engine(settings: Settings) -> Engine:
    if not settings.database_url.startswith("postgresql"):
        raise ValueError("DATABASE_URL must be a PostgreSQL URL (pgvector is required).")
    return create_engine(
        settings.database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_pool_size,
        pool_pre_ping=True,
        pool_timeout=10,
        connect_args={
            "connect_timeout": 5,
            # Server-side guard so no single statement can hang a request forever.
            "options": f"-c statement_timeout={settings.db_statement_timeout_ms}",
            "application_name": "groundediq",
        },
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Transactional scope: commit on success, roll back on any exception."""
    session = factory()
    try:
        yield session
        session.commit()
    except OperationalError as exc:
        session.rollback()
        raise DatabaseUnavailableError(str(exc)) from exc
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


def vector_column_dimensions(session: Session) -> int | None:
    """Return the declared dimension of chunks.embedding, or None if not present."""
    row = session.execute(
        text(
            "SELECT a.atttypmod FROM pg_attribute a "
            "JOIN pg_class c ON a.attrelid = c.oid "
            "WHERE c.relname = 'chunks' AND a.attname = 'embedding' AND NOT a.attisdropped"
        )
    ).first()
    if row is None:
        return None
    typmod = int(row[0])
    return typmod if typmod > 0 else None
