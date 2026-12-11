from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
)

_provider: TracerProvider | None = None


def configure_tracing(
    service_name: str = "nexa-api",
    service_version: str = "1.0.0",
    environment: str = "development",
) -> TracerProvider:
    """
    Configure OpenTelemetry tracing once for this process.
    Development uses the console exporter. No request bodies, prompts, answers, or credentials are captured.
    """

    global _provider

    if _provider is not None:
        return _provider

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": service_version,
            "deployment.environment.name": environment,
        }
    )   

    provider = TracerProvider(resource=resource)

    provider.add_span_processor(
        BatchSpanProcessor(ConsoleSpanExporter())
    )

    trace.set_tracer_provider(provider)

    _provider = provider
    return provider


def get_tracer():
    """Return the NEXA application tracer."""
    return trace.get_tracer("nexa")