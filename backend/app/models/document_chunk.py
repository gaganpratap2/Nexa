
import uuid

from datetime import datetime
from sqlalchemy import DateTime, func

from sqlalchemy import ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector
from sqlalchemy import ForeignKeyConstraint, UniqueConstraint

from app.core.database import Base

# from app.models.document import Document

class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
    ForeignKeyConstraint(
        ["document_id", "organization_id"],
        ["documents.id", "documents.organization_id"],
        ondelete="CASCADE",
        name="fk_chunk_document_organization",
    ),
    UniqueConstraint(
        "document_id",
        "chunk_index",
        name="uq_document_chunk_index",
    ),
)

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        nullable=False,
        index=True,
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        nullable=False,
        index=True,
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(384),
        nullable=True,
    )

    page_number: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    document: Mapped["Document"] = relationship(
        back_populates="chunks",
    )
