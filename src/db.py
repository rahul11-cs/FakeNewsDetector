"""PostgreSQL database models and helpers using SQLAlchemy + psycopg2."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, desc, func
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

Base = declarative_base()


class ModelMetric(Base):
    """Stores evaluation metrics for trained models."""

    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model = Column(String(100), nullable=False)
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1 = Column(Float, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class Prediction(Base):
    """Logs individual fake-news predictions from the Streamlit app."""

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=False)
    label = Column(String(20), nullable=False)
    confidence = Column(Float, nullable=False)
    model = Column(String(100), nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


BASE_USER_LIMIT = 197
EXTENDED_USER_START = 198


class AppUser(Base):
    """Tracks app user sessions with base pool < 198 and overflow starting at 198."""

    __tablename__ = "app_users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_key = Column(String(128), unique=True, nullable=False)
    user_number = Column(Integer, unique=True, nullable=False)
    tier = Column(String(32), nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


def get_database_url() -> str:
    """Read and normalize DATABASE_URL from environment / .env."""
    load_dotenv()
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Add it to your .env file (see .env.example)."
        )
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create a cached SQLAlchemy engine."""
    return create_engine(get_database_url(), pool_pre_ping=True)


def init_db() -> None:
    """Create database tables automatically if they do not exist."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)


def get_session():
    """Create a new SQLAlchemy session after ensuring tables exist."""
    init_db()
    SessionLocal = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False)
    return SessionLocal()


def save_model_metrics(metrics_rows: list[dict[str, Any]]) -> None:
    """Insert evaluation metrics for each trained model into model_metrics."""
    session = get_session()
    try:
        now = datetime.now(timezone.utc)
        for row in metrics_rows:
            session.add(
                ModelMetric(
                    model=row["model"],
                    accuracy=float(row["accuracy"]),
                    precision=float(row["precision"]),
                    recall=float(row["recall"]),
                    f1=float(row["f1"]),
                    created_at=now,
                )
            )
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_latest_model_metrics() -> list[dict[str, Any]]:
    """Fetch the most recent metric row for each model."""
    session = get_session()
    try:
        rows = (
            session.query(ModelMetric)
            .order_by(desc(ModelMetric.created_at), desc(ModelMetric.id))
            .all()
        )
        seen: set[str] = set()
        latest: list[dict[str, Any]] = []
        for r in rows:
            if r.model not in seen:
                seen.add(r.model)
                latest.append(
                    {
                        "model": r.model,
                        "accuracy": r.accuracy,
                        "precision": r.precision,
                        "recall": r.recall,
                        "f1": r.f1,
                        "created_at": r.created_at,
                    }
                )
        return latest
    finally:
        session.close()


def log_prediction(text: str, label: str, confidence: float, model: str) -> None:
    """Persist a user prediction into the predictions table."""
    session = get_session()
    try:
        session.add(
            Prediction(
                text=text,
                label=label,
                confidence=float(confidence),
                model=model,
                created_at=datetime.now(timezone.utc),
            )
        )
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_recent_predictions(limit: int = 50) -> list[dict[str, Any]]:
    """Retrieve the most recent logged predictions."""
    session = get_session()
    try:
        rows = (
            session.query(Prediction)
            .order_by(desc(Prediction.created_at), desc(Prediction.id))
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "text": r.text,
                "label": r.label,
                "confidence": r.confidence,
                "model": r.model,
                "created_at": r.created_at,
            }
            for r in rows
        ]
    finally:
        session.close()


def register_or_get_user(session_key: str) -> dict[str, Any]:
    """Assign user_number < 198 for initial users and >= 198 when others join."""
    session = get_session()
    try:
        existing = (
            session.query(AppUser)
            .filter(AppUser.session_key == session_key)
            .first()
        )
        if existing:
            return {
                "user_number": existing.user_number,
                "tier": existing.tier,
            }

        total_users = session.query(func.count(AppUser.id)).scalar() or 0
        max_number = session.query(func.max(AppUser.user_number)).scalar() or 0

        if total_users < BASE_USER_LIMIT and max_number < BASE_USER_LIMIT:
            user_number = max_number + 1
            tier = "standard"
        else:
            user_number = max(EXTENDED_USER_START, max_number + 1)
            tier = "extended"

        user = AppUser(
            session_key=session_key,
            user_number=user_number,
            tier=tier,
            created_at=datetime.now(timezone.utc),
        )
        session.add(user)
        session.commit()
        return {"user_number": user_number, "tier": tier}
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_user_stats() -> dict[str, int]:
    """Return counts of total, standard (< 198), and extended (>= 198) users."""
    session = get_session()
    try:
        total = session.query(func.count(AppUser.id)).scalar() or 0
        standard = (
            session.query(func.count(AppUser.id))
            .filter(AppUser.user_number < EXTENDED_USER_START)
            .scalar()
            or 0
        )
        extended = (
            session.query(func.count(AppUser.id))
            .filter(AppUser.user_number >= EXTENDED_USER_START)
            .scalar()
            or 0
        )
        return {
            "total_users": int(total),
            "standard_users": int(standard),
            "extended_users": int(extended),
        }
    finally:
        session.close()
