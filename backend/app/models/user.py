import uuid
from datetime import datetime

from sqlalchemy import Boolean , DateTime , String , func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base

# from app.models.membership import OrganizationMember
# from app.models.document import Document


class User(Base):
    __tablename__ = "users"

    id:Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )

    email: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )

    password_hash: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    full_name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),  #It tells the database to automatically insert the current timestamp when a new record is created.
        onupdate=func.now(),
        nullable=False,
    )

    memberships: Mapped[list["OrganizationMember"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )

    uploaded_documents: Mapped[list["Document"]] = relationship(
        back_populates="uploader",
    )