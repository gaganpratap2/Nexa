from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.ai.orchestration.exceptions import (
    AIOrchestrationConfigurationError,
)
from app.ai.orchestration.orchestrator import AIOrchestrator
from app.ai.orchestration.state import AIWorkflowRequest


def test_rag_only_workflow():
    rag_runner = Mock(
        return_value=SimpleNamespace(answer="RAG answer")
    )

    orchestrator = AIOrchestrator(rag_runner=rag_runner)

    request = AIWorkflowRequest(
        query="Explain the document.",
    )

    generator = Mock(return_value="Generated answer")

    result = orchestrator.execute(
        db=None,
        organization_id=uuid4(),
        request=request,
        answer_generator=generator,
    )

    assert result.rag_result.answer == "RAG answer"
    assert result.prediction_result is None

    rag_runner.assert_called_once()


def test_ml_only_workflow():
    inference_service = Mock()

    inference_service.predict.return_value = SimpleNamespace(
        prediction_count=2
    )

    rag_runner = Mock()

    orchestrator = AIOrchestrator(
        inference_service=inference_service,
        rag_runner=rag_runner,
    )

    request = AIWorkflowRequest(
        include_rag=False,
        model_name="nexa-test-classifier",
        records=[
            {"age": 25},
            {"age": 30},
        ],
    )

    result = orchestrator.execute(
        db=None,
        organization_id=uuid4(),
        request=request,
    )

    assert result.rag_result is None
    assert result.prediction_result.prediction_count == 2

    inference_service.predict.assert_called_once()
    rag_runner.assert_not_called()


def test_combined_workflow():
    rag_runner = Mock(
        return_value=SimpleNamespace(answer="Evidence-based answer")
    )

    inference_service = Mock()

    inference_service.predict.return_value = SimpleNamespace(
        prediction_count=1
    )

    orchestrator = AIOrchestrator(
        inference_service=inference_service,
        rag_runner=rag_runner,
    )

    request = AIWorkflowRequest(
        query="Analyze the report.",
        model_name="nexa-test-classifier",
        records=[{"age": 25}],
    )

    result = orchestrator.execute(
        db=None,
        organization_id=uuid4(),
        request=request,
        answer_generator=Mock(return_value="Generated answer"),
    )

    assert result.rag_result.answer == "Evidence-based answer"
    assert result.prediction_result.prediction_count == 1

    rag_runner.assert_called_once()
    inference_service.predict.assert_called_once()


def test_rag_requires_answer_generator():
    orchestrator = AIOrchestrator(
        rag_runner=Mock(),
    )

    request = AIWorkflowRequest(
        query="Explain this document."
    )

    with pytest.raises(AIOrchestrationConfigurationError):
        orchestrator.execute(
            db=None,
            organization_id=uuid4(),
            request=request,
        )


def test_ml_requires_inference_service():
    orchestrator = AIOrchestrator()

    request = AIWorkflowRequest(
        include_rag=False,
        model_name="nexa-test-classifier",
        records=[{"age": 25}],
    )

    with pytest.raises(AIOrchestrationConfigurationError):
        orchestrator.execute(
            db=None,
            organization_id=uuid4(),
            request=request,
        )


def test_request_rejects_incomplete_ml_configuration():
    with pytest.raises(ValueError):
        AIWorkflowRequest(
            include_rag=False,
            model_name="nexa-test-classifier",
        )


def test_request_requires_at_least_one_capability():
    with pytest.raises(ValueError):
        AIWorkflowRequest(
            include_rag=False,
        )