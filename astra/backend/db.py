"""SQLAlchemy engine — PostgreSQL when DATABASE_URL is set, else SQLite."""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


def database_url() -> str:
    url = os.environ.get("DATABASE_URL") or os.environ.get("ASTRA_DATABASE_URL")
    if url:
        return url
    path = Path(os.environ.get("ASTRA_DB_PATH", "data/astra.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path}"


ENGINE = create_engine(
    database_url(),
    connect_args={"check_same_thread": False} if database_url().startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=ENGINE, autoflush=False, autocommit=False)


def init_db() -> None:
    from astra.backend import models  # noqa: F401

    Base.metadata.create_all(bind=ENGINE)
