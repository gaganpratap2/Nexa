from uuid import uuid4

from app.core.metrics import (
    LLM_FAILURES,
    LLM_INPUT_TOKENS,
    LLM_OUTPUT_TOKENS,
    LLM_REQUESTS,
    LLM_REQUEST_DURATION,
    record_llm_metrics,
)
from app.services.llm_provider import LLMUsageEvent
from dataclasses import replace

def make_event(
    status="succeeded",
    input_tokens=100,
    output_tokens=50,
    latency_ms=500,
    error_type=None,
):
    return LLMUsageEvent(
        request_id=uuid4().hex,
        provider="test-provider",
        model="test-model",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        status=status,
        error_type=error_type,
    )


def test_successful_llm_metrics_are_recorded():
    labels = {
        "provider": "test-provider",
        "model": "test-model",
    }

    before_requests = LLM_REQUESTS.labels(
        **labels,
        status="succeeded",
    )._value.get()

    before_input = LLM_INPUT_TOKENS.labels(
        **labels,
    )._value.get()

    before_output = LLM_OUTPUT_TOKENS.labels(
        **labels,
    )._value.get()

    record_llm_metrics(make_event())

    assert (
        LLM_REQUESTS.labels(
            **labels,
            status="succeeded",
        )._value.get()
        == before_requests + 1
    )

    assert (
        LLM_INPUT_TOKENS.labels(**labels)._value.get()
        == before_input + 100
    )

    assert (
        LLM_OUTPUT_TOKENS.labels(**labels)._value.get()
        == before_output + 50
    )


def test_failed_llm_metrics_are_recorded():
    labels = {
        "provider": "test-provider",
        "model": "test-model",
    }

    before_requests = LLM_REQUESTS.labels(
        **labels,
        status="failed",
    )._value.get()

    before_failures = LLM_FAILURES.labels(
        **labels,
        error_type="LLMProviderError",
    )._value.get()

    record_llm_metrics(
        make_event(
            status="failed",
            input_tokens=0,
            output_tokens=0,
            error_type="LLMProviderError",
        )
    )

    assert (
        LLM_REQUESTS.labels(
            **labels,
            status="failed",
        )._value.get()
        == before_requests + 1
    )

    assert (
        LLM_FAILURES.labels(
            **labels,
            error_type="LLMProviderError",
        )._value.get()
        == before_failures + 1
    )


def test_llm_latency_is_recorded():
    labels = {
        "provider": "test-provider",
        "model": "test-model",
    }

    before_count = get_histogram_count(
        LLM_REQUEST_DURATION,
        labels,
    )

    event = make_event()

    record_llm_metrics(event)

    after_count = get_histogram_count(
        LLM_REQUEST_DURATION,
        labels,
    )

    assert after_count == before_count + 1


def test_invalid_status_is_ignored():
    labels = {
        "provider": "test-provider",
        "model": "test-model",
    }

    before = LLM_REQUESTS.labels(
        **labels,
        status="succeeded",
    )._value.get()

    event = replace(
        make_event(),
        status="unexpected",
    )

    record_llm_metrics(event)

    after = LLM_REQUESTS.labels(
        **labels,
        status="succeeded",
    )._value.get()

    assert after == before



def get_histogram_count(metric, labels):
    for sample in metric.collect()[0].samples:
        if (
            sample.name.endswith("_count")
            and all(
                sample.labels.get(key) == value
                for key, value in labels.items()
            )
        ):
            return sample.value

    return 0