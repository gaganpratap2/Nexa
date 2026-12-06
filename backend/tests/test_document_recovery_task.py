
from unittest.mock import MagicMock

import pytest

import app.tasks.document_tasks as tasks_module


def test_recovery_task_returns_recovered_count(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(tasks_module, "SessionLocal", lambda: db)
    monkeypatch.setattr(
        tasks_module,
        "recover_stale_documents_service",
        lambda db: 3,
    )

    result = tasks_module.recover_stale_documents_task.run()

    assert result == {
        "status": "completed",
        "recovered_documents": 3,
    }
    db.close.assert_called_once()


def test_recovery_task_closes_session_on_failure(monkeypatch):
    db = MagicMock()
    monkeypatch.setattr(tasks_module, "SessionLocal", lambda: db)

    def fail_recovery(db):
        raise RuntimeError("Database recovery failed")

    monkeypatch.setattr(
        tasks_module,
        "recover_stale_documents_service",
        fail_recovery,
    )

    with pytest.raises(RuntimeError, match="Database recovery failed"):
        tasks_module.recover_stale_documents_task.run()

    db.close.assert_called_once()
