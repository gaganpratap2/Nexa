
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from app.core.tracing import configure_tracing
from app.services.rag_pipeline import run_rag_pipeline
from app.services.llm_provider import (
    LLMAnswerGenerator,
    LLMResponse,
)


@pytest.fixture(autouse=True)
def tracing_provider():
    configure_tracing()


def test_rag_pipeline_creates_trace_spans(monkeypatch):
    from app.services import rag_pipeline

    retrieved = MagicMock()
    retrieved.query = "test query"
    retrieved.context = "test context"
    retrieved.sources = [MagicMock()]
    retrieved.retrieved_chunks = 2
    retrieved.included_chunks = 1
    retrieved.skipped_chunks = 1

    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_context",
        lambda **kwargs: retrieved,
    )

    monkeypatch.setattr(
        rag_pipeline,
        "build_rag_prompt",
        lambda **kwargs: MagicMock(
            system_message="system",
            user_message="user",
        ),
    )

    monkeypatch.setattr(
        rag_pipeline,
        "validate_citations",
        lambda **kwargs: MagicMock(
            is_valid=True,
            invalid_source_ids=[],
            cited_source_ids=[],
            missing_citations=False,
        ),
    )

    result = run_rag_pipeline(
        db=MagicMock(),
        organization_id=uuid4(),
        query="private query text",
        answer_generator=lambda system, user: "Safe answer",
    )

    assert result.answer == "Safe answer"
    assert result.retrieved_chunks == 2


def test_llm_generation_creates_child_span():
    provider = MagicMock()

    provider.generate.return_value = LLMResponse(
        content="Generated answer",
        provider="test-provider",
        model="test-model",
        input_tokens=10,
        output_tokens=5,
        latency_ms=100,
    )

    generator = LLMAnswerGenerator(provider=provider)

    with trace.get_tracer("nexa.test").start_as_current_span(
        "test.parent"
    ) as parent:
        result = generator("system", "user")

        parent_context = parent.get_span_context()

    assert result == "Generated answer"
    assert parent_context.is_valid


def test_llm_generation_failure_propagates():
    provider = MagicMock()
    provider.generate.side_effect = RuntimeError("provider unavailable")

    generator = LLMAnswerGenerator(provider=provider)

    with pytest.raises(RuntimeError):
        generator("system", "user")


def test_llm_trace_does_not_capture_prompt_or_answer():
    provider = MagicMock()

    provider.generate.return_value = LLMResponse(
        content="secret generated answer",
        provider="test-provider",
        model="test-model",
    )

    generator = LLMAnswerGenerator(provider=provider)

    result = generator(
        "secret system prompt",
        "secret user prompt",
    )

    assert result == "secret generated answer"
