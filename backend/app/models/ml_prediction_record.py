
import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class MLPredictionRecord(Base):
    __tablename__ = "ml_prediction_records"

    __table_args__ = (
        CheckConstraint(
            "status IN ('succeeded', 'failed')",
            name="ck_ml_prediction_record_status",
        ),
        CheckConstraint(
            "prediction_count >= 0",
            name="ck_ml_prediction_record_count_nonnegative",
        ),
        CheckConstraint(
            "latency_ms >= 0",
            name="ck_ml_prediction_record_latency_nonnegative",
        ),
        Index(
            "ix_ml_prediction_records_org_created",
            "organization_id",
            "created_at",
        ),
        Index(
            "ix_ml_prediction_records_org_model_version_created",
            "organization_id",
            "model_name",
            "model_version",
            "created_at",
        ),
        Index(
            "ix_ml_prediction_records_training_job_created",
            "training_job_id",
            "created_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    request_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        unique=True,
        nullable=False,
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Keep the audit record if the training job is deleted.
    training_job_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ml_training_jobs.id", ondelete="SET NULL"),
        nullable=True,
    )

    model_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    model_version: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    prediction_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    latency_ms: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    error_code: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
