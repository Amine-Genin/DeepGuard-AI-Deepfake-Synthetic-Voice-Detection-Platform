"""
Database ORM Models for DeepGuard AI.
Stores analysis history, file metadata (without storing raw sensitive uploads),
prediction results, model identifiers, timestamps, and runtime settings.
"""

from datetime import datetime, timezone
import uuid
from sqlalchemy import JSON, DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AnalysisRecord(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    media_type: Mapped[str] = mapped_column(String(20), nullable=False, index=True)  # image | video | audio
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    file_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    prediction_label: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    suspicion_score: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    uncertainty_threshold_low: Mapped[float] = mapped_column(Float, nullable=False, default=38.0)
    uncertainty_threshold_high: Mapped[float] = mapped_column(Float, nullable=False, default=62.0)

    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    inference_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="trained_checkpoint")
    processing_duration_ms: Mapped[float] = mapped_column(Float, nullable=False)

    details_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


class SystemSettingRecord(Base):
    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

