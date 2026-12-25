
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.ai.orchestration.exceptions import (
    AIOrchestrationConfigurationError,
)
from app.ai.orchestration.langgraph_workflow import (
    build_ai_workflow_graph,
    execute_langgraph_workflow,
)
from app.ai.orchestration.state import AIWorkflowRequest


def test_langgraph_rag_only_workflow():
    rag_runner = Mock(
        return_value=SimpleNamespace(answer="RAG answer")
    )

    graph = build_ai_workflow_graph(rag_runner=rag_runner)

    request = AIWorkflowRequest(
        query="Explain the uploaded document."
    )

    result = execute_langgraph_workflow(
        graph=graph,
        db=None,
        organization_id=uuid4(),
        request=request,
        answer_generator=Mock(),
    )

    assert result.rag_result.answer == "RAG answer"
    assert result.prediction_result is None
    rag_runner.assert_called_once()


def test_langgraph_ml_only_workflow():
    inference_service = Mock()
    inference_service.predict.return_value = SimpleNamespace(
        prediction_count=2
    )

    rag_runner = Mock()
    graph = build_ai_workflow_graph(
        inference_service=inference_service,
        rag_runner=rag_runner,
    )

    request = AIWorkflowRequest(
        include_rag=False,
        model_name="nexa-test-classifier",
        records=[{"age": 25}, {"age": 30}],
    )

    result = execute_langgraph_workflow(
        graph=graph,
        db=None,
        organization_id=uuid4(),
        request=request,
    )

    assert result.rag_result is None
    assert result.prediction_result.prediction_count == 2

    inference_service.predict.assert_called_once()
    rag_runner.assert_not_called()


def test_langgraph_combined_workflow():
    rag_runner = Mock(
        return_value=SimpleNamespace(
            answer="Evidence-based answer"
        )
    )

    inference_service = Mock()
    inference_service.predict.return_value = SimpleNamespace(
        prediction_count=1
    )

    graph = build_ai_workflow_graph(
        inference_service=inference_service,
        rag_runner=rag_runner,
    )

    request = AIWorkflowRequest(
        query="Analyze the report.",
        model_name="nexa-test-classifier",
        records=[{"age": 25}],
    )

    result = execute_langgraph_workflow(
        graph=graph,
        db=None,
        organization_id=uuid4(),
        request=request,
        answer_generator=Mock(),
    )

    assert result.rag_result.answer == "Evidence-based answer"
    assert result.prediction_result.prediction_count == 1

    rag_runner.assert_called_once()
    inference_service.predict.assert_called_once()


def test_langgraph_rag_requires_answer_generator():
    graph = build_ai_workflow_graph(rag_runner=Mock())

    request = AIWorkflowRequest(
        query="Explain the document."
    )

    with pytest.raises(AIOrchestrationConfigurationError):
        execute_langgraph_workflow(
            graph=graph,
            db=None,
            organization_id=uuid4(),
            request=request,
        )


def test_langgraph_ml_requires_inference_service():
    graph = build_ai_workflow_graph()

    request = AIWorkflowRequest(
        include_rag=False,
        model_name="nexa-test-classifier",
        records=[{"age": 25}],
    )

    with pytest.raises(AIOrchestrationConfigurationError):
        execute_langgraph_workflow(
            graph=graph,
            db=None,
            organization_id=uuid4(),
            request=request,
        )




def test_combined_workflow_missing_ml_service_fails_before_rag():
    rag_runner = Mock()

    graph = build_ai_workflow_graph(
        inference_service=None,
        rag_runner=rag_runner,
    )

    request = AIWorkflowRequest(
        query="Analyze this document.",
        model_name="nexa-test-classifier",
        records=[{"age": 25}],
    )

    with pytest.raises(AIOrchestrationConfigurationError):
        execute_langgraph_workflow(
            graph=graph,
            db=None,
            organization_id=uuid4(),
            request=request,
            answer_generator=Mock(),
        )

    # RAG must not execute if the combined workflow
    # cannot execute its requested ML capability.
    rag_runner.assert_not_called()


def test_rag_node_failure_propagates():
    rag_runner = Mock(side_effect=RuntimeError("RAG failed"))

    graph = build_ai_workflow_graph(rag_runner=rag_runner)

    request = AIWorkflowRequest(
        query="Explain the document.",
    )

    with pytest.raises(RuntimeError, match="RAG failed"):
        execute_langgraph_workflow(
            graph=graph,
            db=None,
            organization_id=uuid4(),
            request=request,
            answer_generator=Mock(),
        )


def test_ml_node_failure_propagates():
    inference_service = Mock()
    inference_service.predict.side_effect = RuntimeError(
        "Inference failed"
    )

    graph = build_ai_workflow_graph(
        inference_service=inference_service,
    )

    request = AIWorkflowRequest(
        include_rag=False,
        model_name="nexa-test-classifier",
        records=[{"age": 25}],
    )

    with pytest.raises(RuntimeError, match="Inference failed"):
        execute_langgraph_workflow(
            graph=graph,
            db=None,
            organization_id=uuid4(),
            request=request,
        )


def test_invalid_organization_id_is_rejected():
    graph = build_ai_workflow_graph()

    request = AIWorkflowRequest(
        query="Explain the document.",
    )

    with pytest.raises(ValueError, match="organization_id"):
        execute_langgraph_workflow(
            graph=graph,
            db=None,
            organization_id="not-a-uuid",
            request=request,
            answer_generator=Mock(),
        )


def test_non_callable_answer_generator_is_rejected():
    graph = build_ai_workflow_graph()

    request = AIWorkflowRequest(
        query="Explain the document.",
    )

    with pytest.raises(AIOrchestrationConfigurationError):
        execute_langgraph_workflow(
            graph=graph,
            db=None,
            organization_id=uuid4(),
            request=request,
            answer_generator="invalid",
        )
