
from celery import Celery
from app.core.config import get_settings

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
    },
)
