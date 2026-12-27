
from unittest.mock import Mock
from uuid import uuid4

from app.ai.orchestration.orchestrator import AIOrchestrator
from app.ai.orchestration.state import AIWorkflowRequest


def test_orchestrator_uses_exact_model_version():
    inference_service = Mock()

    expected_result = Mock()
    expected_result.prediction_count = 1

    inference_service.predict_version.return_value = expected_result

    orchestrator = AIOrchestrator(
        inference_service=inference_service,
    )

    request = AIWorkflowRequest(
        include_rag=False,
        model_name="nexa_test_classifier",
        model_version="3",
        records=[{"feature_1": 10}],
    )

    result = orchestrator.execute(
        db=Mock(),
        organization_id=uuid4(),
        request=request,
    )

    inference_service.predict_version.assert_called_once_with(
        model_name="nexa_test_classifier",
        version="3",
        records=[{"feature_1": 10}],
    )

    inference_service.predict.assert_not_called()

    assert result.prediction_result is expected_result


def test_orchestrator_preserves_alias_based_inference():
    inference_service = Mock()

    expected_result = Mock()
    expected_result.prediction_count = 1

    inference_service.predict.return_value = expected_result

    orchestrator = AIOrchestrator(
        inference_service=inference_service,
    )

    request = AIWorkflowRequest(
        include_rag=False,
        model_name="nexa_test_classifier",
        records=[{"feature_1": 10}],
        model_alias="champion",
    )

    result = orchestrator.execute(
        db=Mock(),
        organization_id=uuid4(),
        request=request,
    )

    inference_service.predict.assert_called_once_with(
        model_name="nexa_test_classifier",
        records=[{"feature_1": 10}],
        alias="champion",
    )

    inference_service.predict_version.assert_not_called()

    assert result.prediction_result is expected_result


def test_model_version_requires_model_name():
    import pytest

    with pytest.raises(ValueError):
        AIWorkflowRequest(
            include_rag=False,
            model_version="3",
            records=[{"feature_1": 10}],
        )


def test_empty_model_version_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        AIWorkflowRequest(
            include_rag=False,
            model_name="nexa_test_classifier",
            model_version=" ",
            records=[{"feature_1": 10}],
        )
    