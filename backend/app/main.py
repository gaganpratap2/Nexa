
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.api.v1.router import router
from app.core.config import get_settings
from app.core.database import check_database_connection , engine
from app.core.logging_config import configure_logging
from app.core.request_middleware import RequestCorrelationMiddleware
from prometheus_client import make_asgi_app
from app.core.metrics_middleware import PrometheusMetricsMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from app.core.tracing import configure_tracing
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.celery import CeleryInstrumentor
from app.core.celery_app import celery_app
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from app.core.request_size_middleware import RequestBodySizeLimitMiddleware

configure_logging()

settings = get_settings()

MAX_REQUEST_BODY_SIZE_BYTES = (
    settings.MAX_REQUEST_BODY_SIZE_MB * 1024 * 1024
)

tracer_provider = configure_tracing(
    service_name="nexa-api",
    service_version=settings.APP_VERSION,
    environment=settings.ENVIRONMENT,
)

SQLAlchemyInstrumentor().instrument(
    engine=engine,
    tracer_provider=tracer_provider,
    enable_commenter=False,
)

CeleryInstrumentor().instrument(
    tracer_provider=tracer_provider,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    tracer_provider.force_flush()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Autonomous Unified Reasoning and Analytics Platform",
    lifespan=lifespan,
)
app.add_middleware(RequestCorrelationMiddleware)
app.add_middleware(PrometheusMetricsMiddleware)
app.add_middleware(
    RequestBodySizeLimitMiddleware,
    max_body_size_bytes=MAX_REQUEST_BODY_SIZE_BYTES,
    body_timeout_seconds=settings.REQUEST_BODY_TIMEOUT_SECONDS,
)
Instrumentator().instrument(app).expose(app)

app.include_router(
    router,
    prefix=settings.API_V1_PREFIX,
)

app.mount("/metrics", make_asgi_app())

@app.get("/")
def root():
    return {
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "message": "Nexa API is running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
    }


@app.get("/health/database")
def database_health():
    try:
        check_database_connection()

        return {
            "status": "healthy",
            "database": "connected",
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unhealthy",
                "database": "unavailable",
            },
        )


FastAPIInstrumentor.instrument_app(
    app,
    tracer_provider=tracer_provider,
    excluded_urls=r"/metrics.*",
)