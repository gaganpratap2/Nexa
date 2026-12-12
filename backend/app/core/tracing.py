
import logging

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
)
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
    OTLPSpanExporter,
)

from app.core.config import get_settings


logger = logging.getLogger(__name__)

_provider: TracerProvider | None = None


def configure_tracing(
    service_name: str = "nexa-api",
    service_version: str = "1.0.0",
    environment: str = "development",
) -> TracerProvider:
    """
    Configure OpenTelemetry tracing once per process.

    Supported exporters:
    - console: Development console exporter.
    - otlp: OpenTelemetry Collector using gRPC.
    - none: No span exporter.
    """

    global _provider

    if _provider is not None:
        return _provider

    settings = get_settings()
    exporter_mode = settings.OTEL_TRACES_EXPORTER.strip().lower()

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": service_version,
            "deployment.environment.name": environment,
        }
    )

    provider = TracerProvider(resource=resource)

    if exporter_mode == "console":
        provider.add_span_processor(
            BatchSpanProcessor(ConsoleSpanExporter())
        )

    elif exporter_mode == "otlp":
        exporter = OTLPSpanExporter(
            endpoint=settings.OTEL_EXPORTER_OTLP_ENDPOINT,
            insecure=settings.OTEL_EXPORTER_OTLP_INSECURE,
        )

        provider.add_span_processor(
            BatchSpanProcessor(exporter)
        )

    elif exporter_mode == "none":
        logger.info("OpenTelemetry span exporting is disabled.")

    else:
        raise ValueError(
            f"Unsupported OTEL_TRACES_EXPORTER mode: {exporter_mode}"
        )

    trace.set_tracer_provider(provider)

    _provider = provider

    logger.info(
        "OpenTelemetry tracing initialized.",
        extra={
            "event": "tracing_initialized",
            "service_name": service_name,
            "exporter": exporter_mode,
        },
    )

    return provider


def get_tracer():
    """Return the NEXA application tracer."""
    return trace.get_tracer("nexa")
