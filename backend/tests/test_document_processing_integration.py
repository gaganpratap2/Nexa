
from uuid import uuid4

import pytest
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.database import engine
from app.models import User, Organization, Document, DocumentChunk
from app.services.document_processing import process_document
from app.services.embedding_service import EmbeddingService

from datetime import datetime, timedelta, timezone
from app.services.document_recovery import recover_stale_documents



@pytest.fixture
def db_session():
    """
    Each test runs inside an outer transaction.

    Application commits create savepoints rather than committing
    the outer transaction. Rolling back the outer transaction
    cleans up all test records.
    """

    connection = engine.connect()
    outer_transaction = connection.begin()

    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
    )

    try:
        yield session
    finally:
        session.close()
        outer_transaction.rollback()
        connection.close()


@pytest.fixture
def document_records(db_session, tmp_path):
    user = User(
        email=f"processing-{uuid4().hex}@example.com",
        password_hash="integration-test-hash",
        full_name="Processing Test User",
    )

    organization = Organization(
        name="Processing Test Organization",
        slug=f"processing-{uuid4().hex}",
    )

    db_session.add_all([user, organization])
    db_session.flush()

    document = Document(
        organization_id=organization.id,
        uploaded_by=user.id,
        filename="sample.csv",
        storage_key="sample.csv",
        content_type="text/csv",
        file_size=100,
        status="pending",
    )

    db_session.add(document)
    db_session.flush()

    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "topic,description\n"
        "AI,Artificial intelligence helps computers learn.\n"
        "ML,Machine learning uses data to identify patterns.\n",
        encoding="utf-8",
    )

    return {
        "user": user,
        "organization": organization,
        "document": document,
        "storage_dir": tmp_path,
        "csv_file": csv_file,
    }


def test_real_document_processing_persists_embeddings(
    db_session,
    document_records,
):
    records = document_records

    embedding_service = EmbeddingService()

    chunk_count = process_document(
        db=db_session,
        document_id=records["document"].id,
        organization_id=records["organization"].id,
        storage_dir=records["storage_dir"],
        embedding_service=embedding_service,
    )

    assert chunk_count > 0

    db_session.expire_all()

    saved_document = (
        db_session.query(Document)
        .filter(
            Document.id == records["document"].id,
            Document.organization_id == records["organization"].id,
        )
        .one()
    )

    saved_chunks = (
        db_session.query(DocumentChunk)
        .filter(
            DocumentChunk.document_id == records["document"].id,
            DocumentChunk.organization_id == records["organization"].id,
        )
        .order_by(DocumentChunk.chunk_index)
        .all()
    )

    assert saved_document.status == "completed"
    assert len(saved_chunks) == chunk_count

    for chunk in saved_chunks:
        assert chunk.content.strip()
        assert chunk.embedding is not None
        assert len(chunk.embedding) == 384
        assert chunk.organization_id == records["organization"].id





def test_chunk_cannot_reference_another_organization(
    db_session,
    document_records,
):
    records = document_records

    other_organization = Organization(
        name="Different Organization",
        slug=f"different-{uuid4().hex}",
    )

    db_session.add(other_organization)
    db_session.flush()

    # Verify the original document exists.
    document_id = records["document"].id
    organization_id = records["organization"].id

    assert (
        db_session.query(Document)
        .filter(
            Document.id == document_id,
            Document.organization_id == organization_id,
        )
        .one_or_none()
        is not None
    )

    # Create a separate connection for the invalid operation.
    connection = db_session.connection()

    invalid_session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
    )

    try:
        invalid_chunk = DocumentChunk(
            document_id=document_id,
            organization_id=other_organization.id,
            chunk_index=0,
            content="This should be rejected.",
            embedding=None,
        )

        invalid_session.add(invalid_chunk)

        with pytest.raises(IntegrityError):
            invalid_session.flush()

    finally:
        invalid_session.close()

    # Original session should remain usable.
    existing_document = (
        db_session.query(Document)
        .filter(
            Document.id == document_id,
            Document.organization_id == organization_id,
        )
        .one_or_none()
    )

    assert existing_document is not None




def test_stale_document_is_marked_failed(
    db_session,
    document_records,
):
    document = document_records["document"]

    document.status = "processing"
    document.processing_started_at = (
        datetime.now(timezone.utc) - timedelta(minutes=20)
    )
    document.metadata_json = {"source": "integration-test"}
    db_session.commit()

    recovered = recover_stale_documents(
        db_session,
        timeout_seconds=900,
    )

    db_session.expire_all()

    saved_document = (
        db_session.query(Document)
        .filter(Document.id == document.id)
        .one()
    )

    assert recovered == 1
    assert saved_document.status == "failed"
    assert saved_document.processing_started_at is None
    assert saved_document.metadata_json["source"] == "integration-test"
    assert "processing_error" in saved_document.metadata_json


def test_recent_processing_document_is_not_recovered(
    db_session,
    document_records,
):
    document = document_records["document"]

    document.status = "processing"
    document.processing_started_at = datetime.now(timezone.utc)
    db_session.commit()

    recovered = recover_stale_documents(
        db_session,
        timeout_seconds=900,
    )

    db_session.refresh(document)

    assert recovered == 0
    assert document.status == "processing"
    assert document.processing_started_at is not None


def test_pending_document_is_not_recovered(
    db_session,
    document_records,
):
    document = document_records["document"]

    document.status = "pending"
    document.processing_started_at = None
    db_session.commit()

    recovered = recover_stale_documents(db_session)

    db_session.refresh(document)

    assert recovered == 0
    assert document.status == "pending"


def test_processing_document_without_timestamp_is_not_recovered(
    db_session,
    document_records,
):
    document = document_records["document"]

    document.status = "processing"
    document.processing_started_at = None
    db_session.commit()

    recovered = recover_stale_documents(db_session)

    db_session.refresh(document)

    assert recovered == 0
    assert document.status == "processing"


def test_recovery_respects_batch_size(
    db_session,
    document_records,
):
    records = document_records
    organization = records["organization"]
    user = records["user"]

    stale_documents = [records["document"]]

    for index in range(2):
        document = Document(
            organization_id=organization.id,
            uploaded_by=user.id,
            filename=f"stale-{index}.csv",
            storage_key=f"stale-{index}.csv",
            content_type="text/csv",
            file_size=100,
            status="processing",
            processing_started_at=(
                datetime.now(timezone.utc) - timedelta(minutes=20)
            ),
        )
        db_session.add(document)
        stale_documents.append(document)

    records["document"].status = "processing"
    records["document"].processing_started_at = (
        datetime.now(timezone.utc) - timedelta(minutes=20)
    )

    db_session.commit()

    recovered = recover_stale_documents(
        db_session,
        timeout_seconds=900,
        batch_size=2,
    )

    assert recovered == 2


@pytest.mark.parametrize(
    ("timeout_seconds", "batch_size"),
    [
        (0, 100),
        (-1, 100),
        (900, 0),
        (900, -1),
    ],
)
def test_recovery_rejects_invalid_parameters(
    db_session,
    timeout_seconds,
    batch_size,
):
    with pytest.raises(ValueError):
        recover_stale_documents(
            db_session,
            timeout_seconds=timeout_seconds,
            batch_size=batch_size,
        )





def test_failed_chunk_replacement_preserves_existing_chunks(
    db_session,
    document_records,
    monkeypatch,
):
    records = document_records
    document = records["document"]

    # Create an existing valid chunk.
    existing_chunk = DocumentChunk(
        document_id=document.id,
        organization_id=records["organization"].id,
        chunk_index=0,
        content="Previously processed valid content.",
        embedding=[0.1] * 384,
    )

    db_session.add(existing_chunk)
    document.status = "completed"
    db_session.commit()

    existing_chunk_id = existing_chunk.id

    class FailingEmbeddingService:
        def embed_texts(self, texts):
            raise RuntimeError("Simulated embedding failure")

    with pytest.raises(RuntimeError, match="Simulated embedding failure"):
        process_document(
            db=db_session,
            document_id=document.id,
            organization_id=records["organization"].id,
            storage_dir=records["storage_dir"],
            embedding_service=FailingEmbeddingService(),
        )

    db_session.expire_all()

    saved_document = (
        db_session.query(Document)
        .filter(Document.id == document.id)
        .one()
    )

    saved_chunks = (
        db_session.query(DocumentChunk)
        .filter(
            DocumentChunk.document_id == document.id,
            DocumentChunk.organization_id == records["organization"].id,
        )
        .all()
    )

    assert saved_document.status == "failed"
    assert saved_document.processing_started_at is None

    # The previous chunk must not have been deleted.
    assert len(saved_chunks) == 1
    assert saved_chunks[0].id == existing_chunk_id
    assert saved_chunks[0].content == "Previously processed valid content."
    assert saved_chunks[0].embedding is not None
