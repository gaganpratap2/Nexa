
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
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class MLRetrainingPolicy(Base):
    __tablename__ = "ml_retraining_policies"

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            name="uq_ml_retraining_policy_organization",
        ),
        ForeignKeyConstraint(
            ["dataset_document_id", "organization_id"],
            ["documents.id", "documents.organization_id"],
            ondelete="CASCADE",
            name="fk_ml_retraining_policy_dataset_organization",
        ),
        CheckConstraint(
            "max_model_age_days IS NULL OR max_model_age_days > 0",
            name="ck_ml_retraining_policy_model_age",
        ),
        CheckConstraint(
            "min_prediction_count IS NULL OR min_prediction_count > 0",
            name="ck_ml_retraining_policy_prediction_count",
        ),
        CheckConstraint(
            """
            max_failure_rate_percent IS NULL
            OR (
                max_failure_rate_percent >= 0
                AND max_failure_rate_percent <= 100
            )
            """,
            name="ck_ml_retraining_policy_failure_rate",
        ),
        CheckConstraint(
            "cooldown_hours >= 0",
            name="ck_ml_retraining_policy_cooldown",
        ),
        CheckConstraint(
            """
            max_model_age_days IS NOT NULL
            OR min_prediction_count IS NOT NULL
            OR max_failure_rate_percent IS NOT NULL
            """,
            name="ck_ml_retraining_policy_has_trigger",
        ),
        Index(
            "ix_ml_retraining_policies_enabled",
            "enabled",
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

    dataset_document_id: Mapped[uuid.UUID] = mapped_column(
        nullable=False,
    )

    created_by: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
    )

    enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default="true",
    )

    config_json: Mapped[dict] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )

    max_model_age_days: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    min_prediction_count: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    max_failure_rate_percent: Mapped[float | None] = mapped_column(
        Numeric(5, 2),
        nullable=True,
    )

    cooldown_hours: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=24,
        server_default="24",
    )

    last_evaluated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    last_triggered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    last_trigger_reason: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    last_error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
