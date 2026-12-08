
import os
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.models import Organization, User, Document, DocumentChunk
from app.services.retrieval_service import semantic_search


class FakeEmbeddingService:
    """Return a deterministic 384-dimensional query vector."""

    def embed_text(self, text):
        assert text == "authentication"
        return [1.0] + [0.0] * 383


@pytest.fixture
def test_db():
    database_url = os.getenv("NEXA_TEST_DATABASE_URL")

    if not database_url:
        pytest.fail(
            "NEXA_TEST_DATABASE_URL is not configured. "
            "Set it to the dedicated nexa_test_db connection."
        )

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    try:
        with engine.connect() as connection:
            database_name = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

        if database_name != "nexa_test_db":
            pytest.fail(
                "Safety check failed: integration tests must "
                "run only against nexa_test_db. "
                f"Connected database: {database_name}"
            )

        TestSession = sessionmaker(
            bind=engine,
            autoflush=False,
            expire_on_commit=False,
        )

        db = TestSession()

        try:
            yield db
        finally:
            db.close()

    finally:
        engine.dispose()


def make_vector(x, y):
    """Create a 384-dimensional vector."""
    return [x, y] + [0.0] * 382


def test_semantic_search_with_real_postgresql(test_db):
    db = test_db

    organization_a = Organization(
        name="Integration Organization A",
        slug=f"integration-a-{uuid4().hex}",
    )

    organization_b = Organization(
        name="Integration Organization B",
        slug=f"integration-b-{uuid4().hex}",
    )

    user_a = User(
        email=f"search-a-{uuid4().hex}@example.com",
        password_hash="integration-test-hash",
        full_name="Search Test User A",
    )

    user_b = User(
        email=f"search-b-{uuid4().hex}@example.com",
        password_hash="integration-test-hash",
        full_name="Search Test User B",
    )

    db.add_all([
        organization_a,
        organization_b,
        user_a,
        user_b,
    ])

    db.flush()

    organization_a_id = organization_a.id
    organization_b_id = organization_b.id
    user_a_id = user_a.id
    user_b_id = user_b.id

    documents = [
        Document(
            organization_id=organization_a_id,
            uploaded_by=user_a_id,
            filename="authentication.pdf",
            storage_key=f"test/{uuid4().hex}.pdf",
            content_type="application/pdf",
            file_size=100,
            status="completed",
            metadata_json={},
        ),
        Document(
            organization_id=organization_b_id,
            uploaded_by=user_b_id,
            filename="private-authentication.pdf",
            storage_key=f"test/{uuid4().hex}.pdf",
            content_type="application/pdf",
            file_size=100,
            status="completed",
            metadata_json={},
        ),
        Document(
            organization_id=organization_a_id,
            uploaded_by=user_a_id,
            filename="pending.pdf",
            storage_key=f"test/{uuid4().hex}.pdf",
            content_type="application/pdf",
            file_size=100,
            status="pending",
            metadata_json={},
        ),
        Document(
            organization_id=organization_a_id,
            uploaded_by=user_a_id,
            filename="no-embedding.pdf",
            storage_key=f"test/{uuid4().hex}.pdf",
            content_type="application/pdf",
            file_size=100,
            status="completed",
            metadata_json={},
        ),
    ]

    db.add_all(documents)
    db.flush()

    organization_a_document = documents[0]
    organization_b_document = documents[1]
    pending_document = documents[2]
    null_embedding_document = documents[3]

    chunks = [
        DocumentChunk(
            document_id=organization_a_document.id,
            organization_id=organization_a_id,
            chunk_index=0,
            content="Authentication uses access tokens.",
            page_number=1,
            embedding=make_vector(1.0, 0.0),
        ),
        DocumentChunk(
            document_id=organization_a_document.id,
            organization_id=organization_a_id,
            chunk_index=1,
            content="Authentication uses refresh tokens.",
            page_number=2,
            embedding=make_vector(0.8, 0.6),
        ),
        DocumentChunk(
            document_id=organization_a_document.id,
            organization_id=organization_a_id,
            chunk_index=2,
            content="Authentication uses secure sessions.",
            page_number=3,
            embedding=make_vector(0.6, 0.8),
        ),
        DocumentChunk(
            document_id=organization_b_document.id,
            organization_id=organization_b_id,
            chunk_index=0,
            content="PRIVATE ORGANIZATION B CONTENT",
            page_number=1,
            embedding=make_vector(1.0, 0.0),
        ),
        DocumentChunk(
            document_id=pending_document.id,
            organization_id=organization_a_id,
            chunk_index=0,
            content="This document is still pending.",
            page_number=1,
            embedding=make_vector(1.0, 0.0),
        ),
        DocumentChunk(
            document_id=null_embedding_document.id,
            organization_id=organization_a_id,
            chunk_index=0,
            content="This chunk has no embedding.",
            page_number=1,
            embedding=None,
        ),
    ]

    db.add_all(chunks)
    db.commit()

    try:
        # Test 1: Correct ranking and top_k limit.
        results = semantic_search(
            db=db,
            organization_id=organization_a_id,
            query="authentication",
            top_k=2,
            embedding_service=FakeEmbeddingService(),
        )

        assert len(results) == 2

        assert results[0].content == (
            "Authentication uses access tokens."
        )

        assert results[1].content == (
            "Authentication uses refresh tokens."
        )

        assert results[0].similarity == pytest.approx(1.0)
        assert results[1].similarity == pytest.approx(0.8)

        # Test 2: No cross-organization data leakage.
        assert all(
            result.filename != "private-authentication.pdf"
            for result in results
        )

        assert all(
            "PRIVATE ORGANIZATION B" not in result.content
            for result in results
        )

        assert all(
            result.document_id == organization_a_document.id
            for result in results
        )

        # Test 3: Pending documents are excluded.
        assert all(
            result.filename != "pending.pdf"
            for result in results
        )

        # Test 4: Chunks without embeddings are excluded.
        assert all(
            "no embedding" not in result.content
            for result in results
        )

        # Test 5: Larger top_k returns the third valid chunk.
        expanded_results = semantic_search(
            db=db,
            organization_id=organization_a_id,
            query="authentication",
            top_k=5,
            embedding_service=FakeEmbeddingService(),
        )

        assert len(expanded_results) == 3

        assert expanded_results[2].content == (
            "Authentication uses secure sessions."
        )

        assert expanded_results[2].similarity == pytest.approx(0.6)

        # Test 6: Organization B can retrieve its own document.
        organization_b_results = semantic_search(
            db=db,
            organization_id=organization_b_id,
            query="authentication",
            top_k=5,
            embedding_service=FakeEmbeddingService(),
        )

        assert len(organization_b_results) == 1

        assert (
            organization_b_results[0].filename
            == "private-authentication.pdf"
        )


        # Test 7: Minimum similarity filters weak matches.
        threshold_results = semantic_search(
            db=db,
            organization_id=organization_a_id,
            query="authentication",
            top_k=5,
            embedding_service=FakeEmbeddingService(),
            min_similarity=0.75,
        )

        assert len(threshold_results) == 2

        assert all(
            result.similarity >= 0.75
            for result in threshold_results
        )

        # Test 8: A strict threshold excludes all weak matches.
        strict_results = semantic_search(
            db=db,
            organization_id=organization_a_id,
            query="authentication",
            top_k=5,
            embedding_service=FakeEmbeddingService(),
            min_similarity=0.95,
        )

        assert len(strict_results) == 1

        assert strict_results[0].similarity == pytest.approx(1.0)


    finally:
        # Remove only records created by this test.
        try:
            db.rollback()

            db.query(Organization).filter(
                Organization.id.in_([
                    organization_a_id,
                    organization_b_id,
                ])
            ).delete(synchronize_session=False)

            db.query(User).filter(
                User.id.in_([
                    user_a_id,
                    user_b_id,
                ])
            ).delete(synchronize_session=False)

            db.commit()

        except Exception:
            db.rollback()
            raise
