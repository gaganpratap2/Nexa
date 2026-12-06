from celery import Celery
from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "nexa",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
    include=["app.tasks.document_tasks"],
)



celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,

    # Worker behavior
    worker_prefetch_multiplier=1,

    # Task execution
    task_track_started=True,
    task_time_limit=600,
    task_soft_time_limit=540,

    # Result expiration
    result_expires=3600,


    beat_schedule={
        "recover-stale-documents-every-five-minutes": {
        "task": "nexa.recover_stale_documents",
        "schedule": 300.0,
        },
    }   ,
)




# broker: Redis stores tasks waiting for workers.
# backend: Redis stores task execution results.
# worker_prefetch_multiplier=1: A worker reserves one task at a time.
# task_time_limit=600: Prevents a task from running indefinitely.
# JSON serialization: Keeps task messages predictable and avoids unsafe Python-object serialization.