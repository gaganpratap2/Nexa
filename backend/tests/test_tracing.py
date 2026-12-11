
from opentelemetry import trace

from app.core.tracing import configure_tracing, get_tracer


def test_configure_tracing_returns_provider():
    provider = configure_tracing()

    assert provider is not None
    assert isinstance(provider, trace.TracerProvider)


def test_get_tracer_returns_tracer():
    tracer = get_tracer()

    assert tracer is not None


def test_tracer_creates_valid_span():
    tracer = get_tracer()

    with tracer.start_as_current_span("nexa.test.span") as span:
        assert span.is_recording()
        span.set_attribute("test.status", "passed")

        context = span.get_span_context()

        assert context.is_valid
        assert context.trace_id != 0
        assert context.span_id != 0


def test_tracing_configuration_is_idempotent():
    first = configure_tracing()
    second = configure_tracing()

    assert first is second
