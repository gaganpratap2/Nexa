
import uuid

from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class MLTrainingJob(Base):
    __tablename__ = "ml_training_jobs"

    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed')",
            name="ck_ml_training_job_status",
        ),
        CheckConstraint(
            "attempts >= 0",
            name="ck_ml_training_job_attempts_nonnegative",
        ),
        ForeignKeyConstraint(
            ["dataset_document_id", "organization_id"],
            ["documents.id", "documents.organization_id"],
            ondelete="CASCADE",
            name="fk_ml_training_job_dataset_organization",
        ),
        Index(
            "ix_ml_training_jobs_org_created",
            "organization_id",
            "created_at",
        ),
        Index(
            "ix_ml_training_jobs_org_status_created",
            "organization_id",
            "status",
            "created_at",
        ),
        Index(
            "ix_ml_training_jobs_lease",
            "status",
            "lease_expires_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )

    created_by: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    dataset_document_id: Mapped[uuid.UUID] = mapped_column(
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="queued",
        server_default="queued",
    )

    # Only validated, server-approved training parameters belong here.
    config_json: Mapped[dict] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )

    celery_task_id: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )

    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    dataset_version: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    mlflow_run_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    registered_model_name: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    registered_model_version: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    metrics_json: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True,
    )

    quality_gate_json: Mapped[dict | None] = mapped_column(
        JSON,
        nullable=True,
    )

    promoted: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default="false",
    )

    error_code: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
