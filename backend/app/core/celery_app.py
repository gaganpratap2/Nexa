
from celery import Celery
from celery.signals import worker_init

from app.core.config import get_settings
from app.core.tracing import configure_tracing
from opentelemetry.instrumentation.celery import CeleryInstrumentor
from celery.signals import worker_init, worker_shutdown
from app.core.database import engine
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor


settings = get_settings()

celery_app = Celery(
    "nexa",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
)

celery_app.conf.update(
    imports=(
        "app.tasks.document_tasks",
        "app.tasks.outbox_tasks",
        "app.tasks.ml_tasks",
    ),

    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,

    worker_prefetch_multiplier=1,
    task_track_started=True,
    task_time_limit=600,
    task_soft_time_limit=540,
    result_expires=3600,

    
    beat_schedule={
        "recover-stale-documents-every-five-minutes": {
            "task": "nexa.recover_stale_documents",
            "schedule": 300.0,
        },
        "dispatch-outbox-events-every-10-seconds": {
           "task": "nexa.dispatch_outbox_events",
            "schedule": 10.0,
        },
        "recover-stale-ml-training-jobs": {
            "task": "nexa.recover_stale_ml_training_jobs",
            "schedule": 60.0,
        },
        "evaluate-ml-retraining-policies-every-five-minutes": {
            "task": "nexa.evaluate_ml_retraining_policies",
            "schedule": 300.0,
        },
    },

)


import logging

worker_tracer_provider = None


@worker_init.connect(weak=False)
def initialize_celery_tracing(**kwargs):
    global worker_tracer_provider

    worker_tracer_provider = configure_tracing(
        service_name="nexa-worker",
        service_version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
    )

    CeleryInstrumentor().instrument(
        tracer_provider=worker_tracer_provider,
    )

    SQLAlchemyInstrumentor().instrument(
        engine=engine,
        tracer_provider=worker_tracer_provider,
        enable_commenter=False,
    )


@worker_shutdown.connect(weak=False)
def shutdown_celery_tracing(sender=None, exitcode=None, **kwargs):
    if worker_tracer_provider is None:
        return

    try:
        worker_tracer_provider.force_flush(timeout_millis=5000)
        worker_tracer_provider.shutdown()
    except Exception:
        logging.getLogger(__name__).exception(
            "Failed to shut down Celery tracing cleanly."
        )
