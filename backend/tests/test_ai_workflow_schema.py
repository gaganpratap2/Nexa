from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.ai_workflow import AIWorkflowAPIRequest


def test_valid_rag_only_request():
    request = AIWorkflowAPIRequest(
        query="Explain the uploaded document",
        include_rag=True,
    )

    assert request.include_rag is True
    assert request.query == "Explain the uploaded document"
    assert request.training_job_id is None


def test_valid_ml_only_request():
    request = AIWorkflowAPIRequest(
        include_rag=False,
        training_job_id=uuid4(),
        records=[{"feature_1": 10}],
    )

    assert request.include_rag is False
    assert request.training_job_id is not None


def test_valid_combined_request():
    request = AIWorkflowAPIRequest(
        query="Analyze this organization",
        include_rag=True,
        training_job_id=uuid4(),
        records=[{"feature_1": 10}],
    )

    assert request.include_rag is True
    assert request.training_job_id is not None


def test_rag_requires_query():
    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(include_rag=True)


def test_ml_requires_training_job_and_records():
    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(
            include_rag=False,
            records=[{"feature_1": 10}],
        )


def test_training_job_requires_records():
    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(
            include_rag=False,
            training_job_id=uuid4(),
        )


def test_at_least_one_capability_is_required():
    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(include_rag=False)


def test_empty_records_are_rejected():
    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(
            include_rag=False,
            training_job_id=uuid4(),
            records=[],
        )


def test_unknown_request_fields_are_rejected():
    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(
            query="Explain this document",
            unknown_field="not allowed",
        )


def test_whitespace_query_is_rejected():
    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(
            query="   ",
            include_rag=True,
        )



import pytest
from pydantic import ValidationError

from app.schemas.ai_workflow import AIWorkflowAPIRequest


def valid_rag_payload():
    return {
        "query": "Explain authentication.",
        "include_rag": True,
    }


def test_default_limits_are_valid():
    request = AIWorkflowAPIRequest(**valid_rag_payload())

    assert request.top_k == 5
    assert request.max_context_chars == 12_000


@pytest.mark.parametrize("top_k", [0, 51, 100])
def test_top_k_out_of_range_is_rejected(top_k):
    payload = valid_rag_payload()
    payload["top_k"] = top_k

    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(**payload)


def test_top_k_maximum_is_valid():
    payload = valid_rag_payload()
    payload["top_k"] = 50

    request = AIWorkflowAPIRequest(**payload)

    assert request.top_k == 50


@pytest.mark.parametrize(
    "max_context_chars",
    [0, 50_001, 100_000],
)
def test_context_limit_out_of_range_is_rejected(max_context_chars):
    payload = valid_rag_payload()
    payload["max_context_chars"] = max_context_chars

    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(**payload)


def test_context_limit_maximum_is_valid():
    payload = valid_rag_payload()
    payload["max_context_chars"] = 50_000

    request = AIWorkflowAPIRequest(**payload)

    assert request.max_context_chars == 50_000


def test_query_length_maximum_is_valid():
    payload = valid_rag_payload()
    payload["query"] = "a" * 2_000

    request = AIWorkflowAPIRequest(**payload)

    assert len(request.query) == 2_000


def test_query_exceeding_maximum_is_rejected():
    payload = valid_rag_payload()
    payload["query"] = "a" * 2_001

    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(**payload)


def test_unknown_request_fields_are_rejected():
    payload = valid_rag_payload()
    payload["unexpected"] = "value"

    with pytest.raises(ValidationError):
        AIWorkflowAPIRequest(**payload)
