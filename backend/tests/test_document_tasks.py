
from uuid import uuid4
from unittest.mock import MagicMock

import pytest
from sqlalchemy.exc import OperationalError

import app.tasks.document_tasks as tasks_module
from app.services.document_processing import DocumentProcessingError


class RetryRequested(Exception):
    """Test sentinel raised when Celery retry is requested."""


@pytest.fixture
def fake_db(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(tasks_module, "SessionLocal", lambda: db)
    return db


def test_task_returns_success_result_and_closes_session(
    monkeypatch, fake_db
):
    document_id = str(uuid4())
    organization_id = str(uuid4())

    monkeypatch.setattr(
        tasks_module,
        "process_document_service",
        lambda **kwargs: 5,
    )

    result = tasks_module.process_document_task.run(
        document_id,
        organization_id,
    )

    assert result == {
        "document_id": document_id,
        "organization_id": organization_id,
        "status": "completed",
        "chunks_created": 5,
    }
    fake_db.close.assert_called_once()


def test_task_retries_after_database_operational_error(
    monkeypatch, fake_db
):
    document_id = str(uuid4())
    organization_id = str(uuid4())
    database_error = OperationalError(
        "SELECT 1",
        {},
        Exception("Database connection lost"),
    )

    def fail_processing(**kwargs):
        raise database_error

    retry_mock = MagicMock(side_effect=RetryRequested())

    monkeypatch.setattr(
        tasks_module,
        "process_document_service",
        fail_processing,
    )
    monkeypatch.setattr(
        tasks_module.process_document_task,
        "retry",
        retry_mock,
    )

    task = tasks_module.process_document_task
    task.push_request(retries=0)

    try:
        with pytest.raises(RetryRequested):
            task.run(document_id, organization_id)
    finally:
        task.pop_request()

    retry_mock.assert_called_once()
    assert retry_mock.call_args.kwargs["exc"] is database_error
    assert retry_mock.call_args.kwargs["countdown"] == 1
    fake_db.close.assert_called_once()


def test_task_does_not_retry_permanent_processing_error(
    monkeypatch, fake_db
):
    document_id = str(uuid4())
    organization_id = str(uuid4())

    def fail_processing(**kwargs):
        raise DocumentProcessingError("Document has no extractable text.")

    retry_mock = MagicMock()

    monkeypatch.setattr(
        tasks_module,
        "process_document_service",
        fail_processing,
    )
    monkeypatch.setattr(
        tasks_module.process_document_task,
        "retry",
        retry_mock,
    )

    with pytest.raises(
        DocumentProcessingError,
        match="no extractable text",
    ):
        tasks_module.process_document_task.run(
            document_id,
            organization_id,
        )

    retry_mock.assert_not_called()
    fake_db.close.assert_called_once()


def test_invalid_uuid_fails_before_opening_database_session(
    monkeypatch,
):
    session_factory = MagicMock()
    monkeypatch.setattr(
        tasks_module,
        "SessionLocal",
        session_factory,
    )

    with pytest.raises(ValueError):
        tasks_module.process_document_task.run(
            "not-a-valid-document-id",
            str(uuid4()),
        )

    session_factory.assert_not_called()
