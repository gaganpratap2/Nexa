
"""Add PostgreSQL full-text search index to document chunks."""

from alembic import op
import sqlalchemy as sa


revision = "a7c91e2d4f60"
down_revision = "54fa58e36f83"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_document_chunks_content_fts",
        "document_chunks",
        [sa.text("to_tsvector('english', content)")],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index(
        "ix_document_chunks_content_fts",
        table_name="document_chunks",
    )
