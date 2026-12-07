# # from app.core.celery_app import celery_app
# from app.services.outbox_dispatcher import dispatch_outbox_events


# @celery_app.task(
#     name="nexa.dispatch_outbox_events",
# )
# def dispatch_outbox_events_task() -> dict:
#     return dispatch_outbox_events(
#         batch_size=100,
#         lease_seconds=300,
#     )
