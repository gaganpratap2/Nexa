
"""Add concurrent HNSW cosine index to document chunks."""

from alembic import op
import sqlalchemy as sa


revision = "b31f6a9c2d70"
down_revision = "a7c91e2d4f60"
branch_labels = None
depends_on = None

INDEX_NAME = "ix_document_chunks_embedding_hnsw"


def upgrade() -> None:
    with op.get_context().autocommit_block():
        connection = op.get_bind()

        existing = connection.execute(
            sa.text("""
                SELECT i.indisvalid, i.indisready
                FROM pg_index AS i
                JOIN pg_class AS x
                    ON x.oid = i.indexrelid
                JOIN pg_namespace AS n
                    ON n.oid = x.relnamespace
                WHERE n.nspname = 'public'
                  AND x.relname = :index_name
            """),
            {"index_name": INDEX_NAME},
        ).first()

        if existing is not None:
            if existing.indisvalid and existing.indisready:
                # The previous migration attempt created the index
                # before Alembic failed to update its revision.
                return

            op.drop_index(
                INDEX_NAME,
                table_name="document_chunks",
                postgresql_concurrently=True,
            )

        op.create_index(
            INDEX_NAME,
            "document_chunks",
            ["embedding"],
            unique=False,
            postgresql_using="hnsw",
            postgresql_ops={
                "embedding": "vector_cosine_ops",
            },
            postgresql_with={
                "m": 16,
                "ef_construction": 64,
            },
            postgresql_where=sa.text("embedding IS NOT NULL"),
            postgresql_concurrently=True,
        )


def downgrade() -> None:
    with op.get_context().autocommit_block():
        op.drop_index(
            INDEX_NAME,
            table_name="document_chunks",
            postgresql_concurrently=True,
        )
