
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import MagicMock, call

import pytest

import app.services.document_processing as processing

from app.services.document_chunking import TextChunk
from app.services.document_extraction import ExtractedPage




@pytest.fixture
def processing_setup(tmp_path, monkeypatch):
    organization_id = uuid4()
    document_id = uuid4()

    document = SimpleNamespace(
        id=document_id,
        organization_id=organization_id,
        storage_key="test-document.pdf",
        status="pending",
    )

    stored_file = tmp_path / "test-document.pdf"
    stored_file.write_bytes(b"test document")

    db = MagicMock()

    db.query.return_value.filter.return_value.delete.return_value = 0

    embedding_service = MagicMock()
    embedding_service.embed_texts.return_value = [
        [0.1] * 384,
        [0.2] * 384,
    ]

    extracted_pages = [
        ExtractedPage(
            page_number=1,
            content="First page content.",
        ),
        ExtractedPage(
            page_number=2,
            content="Second page content.",
        ),
    ]

    chunks = [
        TextChunk(
            chunk_index=0,
            content="First page content.",
            page_number=1,
        ),
        TextChunk(
            chunk_index=1,
            content="Second page content.",
            page_number=2,
        ),
    ]

    monkeypatch.setattr(
        processing,
        "_get_document",
        MagicMock(return_value=document),
    )

    monkeypatch.setattr(
        processing,
        "_resolve_storage_path",
        MagicMock(return_value=stored_file),
    )

    monkeypatch.setattr(
        processing,
        "extract_document_text",
        MagicMock(return_value=extracted_pages),
    )

    monkeypatch.setattr(
        processing,
        "chunk_extracted_pages",
        MagicMock(return_value=chunks),
    )

    return {
        "db": db,
        "document": document,
        "document_id": document_id,
        "organization_id": organization_id,
        "storage_dir": tmp_path,
        "embedding_service": embedding_service,
        "chunks": chunks,
        "extracted_pages": extracted_pages,
    }


def test_document_processing_succeeds(processing_setup):
    setup = processing_setup

    result = processing.process_document(
        db=setup["db"],
        document_id=setup["document_id"],
        organization_id=setup["organization_id"],
        storage_dir=setup["storage_dir"],
        embedding_service=setup["embedding_service"],
    )

    assert result == 2
    assert setup["document"].status == "completed"

    setup["db"].commit.assert_has_calls(
        [call(), call()]
    )

    setup["db"].add_all.assert_called_once()

    saved_chunks = setup["db"].add_all.call_args.args[0]

    assert len(saved_chunks) == 2

    assert saved_chunks[0].chunk_index == 0
    assert saved_chunks[0].page_number == 1
    assert len(saved_chunks[0].embedding) == 384

    assert saved_chunks[1].chunk_index == 1
    assert saved_chunks[1].page_number == 2

    assert all(
        chunk.organization_id == setup["organization_id"]
        for chunk in saved_chunks
    )


def test_document_not_found(processing_setup, monkeypatch):
    setup = processing_setup

    monkeypatch.setattr(
        processing,
        "_get_document",
        MagicMock(return_value=None),
    )

    with pytest.raises(processing.DocumentNotFoundError):
        processing.process_document(
            db=setup["db"],
            document_id=setup["document_id"],
            organization_id=setup["organization_id"],
            storage_dir=setup["storage_dir"],
            embedding_service=setup["embedding_service"],
        )

    setup["db"].commit.assert_not_called()


def test_already_processing_document_is_rejected(processing_setup):
    setup = processing_setup
    setup["document"].status = "processing"

    with pytest.raises(
        processing.DocumentAlreadyProcessingError
    ):
        processing.process_document(
            db=setup["db"],
            document_id=setup["document_id"],
            organization_id=setup["organization_id"],
            storage_dir=setup["storage_dir"],
            embedding_service=setup["embedding_service"],
        )

    setup["db"].commit.assert_not_called()


def test_empty_document_is_marked_failed(
    processing_setup,
    monkeypatch,
):
    setup = processing_setup

    monkeypatch.setattr(
        processing,
        "extract_document_text",
        MagicMock(return_value=[]),
    )

    with pytest.raises(processing.DocumentProcessingError):
        processing.process_document(
            db=setup["db"],
            document_id=setup["document_id"],
            organization_id=setup["organization_id"],
            storage_dir=setup["storage_dir"],
            embedding_service=setup["embedding_service"],
        )

    assert setup["document"].status == "failed"
    setup["db"].rollback.assert_called_once()


def test_embedding_failure_marks_document_failed(
    processing_setup,
):
    setup = processing_setup

    setup["embedding_service"].embed_texts.side_effect = RuntimeError(
        "Embedding model unavailable"
    )

    with pytest.raises(RuntimeError, match="Embedding model unavailable"):
        processing.process_document(
            db=setup["db"],
            document_id=setup["document_id"],
            organization_id=setup["organization_id"],
            storage_dir=setup["storage_dir"],
            embedding_service=setup["embedding_service"],
        )

    assert setup["document"].status == "failed"
    setup["db"].rollback.assert_called_once()


def test_existing_chunks_are_deleted_before_replacement(
    processing_setup,
):
    setup = processing_setup

    processing.process_document(
        db=setup["db"],
        document_id=setup["document_id"],
        organization_id=setup["organization_id"],
        storage_dir=setup["storage_dir"],
        embedding_service=setup["embedding_service"],
    )

    delete_call = setup["db"].query.return_value.filter.return_value.delete

    delete_call.assert_called_once_with(
        synchronize_session=False
    )


def test_failed_final_commit_triggers_rollback_and_failure_status(
    processing_setup,
    monkeypatch,
):
    setup = processing_setup

    setup["db"].commit.side_effect = [
        None,
        RuntimeError("Database commit failed"),
        None,
    ]

    with pytest.raises(RuntimeError, match="Database commit failed"):
        processing.process_document(
            db=setup["db"],
            document_id=setup["document_id"],
            organization_id=setup["organization_id"],
            storage_dir=setup["storage_dir"],
            embedding_service=setup["embedding_service"],
        )

    setup["db"].rollback.assert_called_once()
    assert setup["document"].status == "failed"


def test_organization_id_is_used_for_document_lookup(
    processing_setup,
    monkeypatch,
):
    setup = processing_setup

    monkeypatch.undo()

    query = setup["db"].query.return_value
    filtered_query = query.filter.return_value

    processing._get_document(
        setup["db"],
        setup["document_id"],
        setup["organization_id"],
    )

    setup["db"].query.assert_called_once()

    filters = query.filter.call_args.args

    assert len(filters) == 2

    assert filters[0].left.name == "id"
    assert filters[0].right.value == setup["document_id"]

    assert filters[1].left.name == "organization_id"
    assert filters[1].right.value == setup["organization_id"]
    filtered_query.with_for_update.assert_called_once()





def test_completed_document_processing_is_idempotent(
    processing_setup,
    monkeypatch,
):
    setup = processing_setup

    # Simulate a document that has already been processed.
    setup["document"].status = "completed"

    existing_chunk_count = 2

    # Mock the existing chunk count returned by the database.
    query = setup["db"].query.return_value
    filtered_query = query.filter.return_value
    filtered_query.count.return_value = existing_chunk_count

    # Track extraction service calls.
    extract_mock = MagicMock()

    monkeypatch.setattr(
        processing,
        "extract_document_text",
        extract_mock,
    )

    # Track chunking calls.
    chunk_mock = MagicMock()

    monkeypatch.setattr(
        processing,
        "chunk_extracted_pages",
        chunk_mock,
    )

    # Execute processing again.
    result = processing.process_document(
        db=setup["db"],
        document_id=setup["document_id"],
        organization_id=setup["organization_id"],
        storage_dir=setup["storage_dir"],
        embedding_service=setup["embedding_service"],
    )

    # Return the existing chunk count.
    assert result == existing_chunk_count

    # Document must remain completed.
    assert setup["document"].status == "completed"

    # Extraction must not run again.
    extract_mock.assert_not_called()

    # Chunking must not run again.
    chunk_mock.assert_not_called()

    # Embedding service must not run again.
    setup["embedding_service"].embed_texts.assert_not_called()

    # No new chunks should be inserted.
    setup["db"].add_all.assert_not_called()

    # Existing chunks must not be deleted.
    setup["db"].query.return_value.filter.return_value.delete.assert_not_called()
