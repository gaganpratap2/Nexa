
from app.core.database import Base
import app.models  # noqa: F401


def test_all_expected_tables_are_registered():
    expected_tables = {
        "users",
        "organizations",
        "organization_members",
        "documents",
        "document_chunks",
    }

    assert expected_tables.issubset(
        set(Base.metadata.tables.keys())
    )


def test_user_email_is_unique():
    table = Base.metadata.tables["users"]

    assert any(
        constraint.name == "uq_users_email"
        or (
            getattr(constraint, "columns", None)
            and "email" in constraint.columns
        )
        for constraint in table.constraints
    ) or any(
        index.unique and "email" in index.columns
        for index in table.indexes
    )


def test_membership_has_unique_user_organization_pair():
    table = Base.metadata.tables["organization_members"]

    assert any(
        constraint.name == "uq_user_organization"
        for constraint in table.constraints
    )


def test_document_chunk_uses_vector_embedding():
    table = Base.metadata.tables["document_chunks"]

    embedding_column = table.columns["embedding"]

    assert embedding_column.type.dim == 384


def test_chunk_has_composite_document_tenant_constraint():
    table = Base.metadata.tables["document_chunks"]

    assert any(
        constraint.name == "fk_chunk_document_organization"
        for constraint in table.foreign_key_constraints
    )
