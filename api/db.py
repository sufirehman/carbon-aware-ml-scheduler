"""Database settings and sessions.

DATABASE_URL comes from the environment, or from .env at the repo root when running
locally (the Neon dev branch). In production it is the Neon main branch, set as a
secret on the host and in GitHub Actions.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is optional outside local dev
        return
    load_dotenv(REPO_ROOT / ".env", override=False)


def database_url() -> Optional[str]:
    """DATABASE_URL rewritten for SQLAlchemy + psycopg 3, or None if not configured."""
    _load_dotenv()
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        return None
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


class DatabaseNotConfigured(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    url = database_url()
    if url is None:
        raise DatabaseNotConfigured("DATABASE_URL is not set")
    if url.startswith("sqlite"):  # tests and local experiments
        return create_engine(url)
    # Neon closes idle connections; pre-ping avoids errors after the pooler drops one.
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5,
                         connect_args={"connect_timeout": 10})


@lru_cache(maxsize=1)
def _sessionmaker() -> sessionmaker:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request."""
    session = _sessionmaker()()
    try:
        yield session
    finally:
        session.close()


class Base(DeclarativeBase):
    pass
