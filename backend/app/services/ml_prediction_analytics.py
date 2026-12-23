from datetime import date , datetime , time , timedelta , timezone
from uuid import UUID

from sqlalchemy import case , func  , select
from sqlalchemy.orm import Session

from app.models.ml_prediction_record import MLPredictionRecord

def get_prediction_monitoring_summary(
    *,
    db: Session,
    organization_id: UUID,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict:
    """
    Return aggregated prediction monitoring metrics for one organization.
    Date filtering uses UTC calendar days:
    - start_date is inclusive.
    - end_date is inclusive.
    """ 

    conditions = [
        MLPredictionRecord.organization_id == organization_id,
    ]

    if start_date is not None:
        start_datetime = datetime.combine(
            start_date,
            time.min,
            tzinfo=timezone.utc,
        )
        conditions.append(
            MLPredictionRecord.created_at >= start_datetime
        )


    if end_date is not None:
        end_exclusive = datetime.combine(
            end_date + timedelta(days=1),
            time.min,
            tzinfo=timezone.utc,
        )
        conditions.append(
            MLPredictionRecord.created_at < end_exclusive
        )

    total_requests = func.count(MLPredictionRecord.id)

    successful_requests = func.coalesce(
        func.sum(
            case(
                (MLPredictionRecord.status == "succeeded", 1),
                else_=0,
            )
        ),
        0,
    )

    failed_requests = func.coalesce(
        func.sum(
            case(
                (MLPredictionRecord.status == "failed", 1),
                else_=0,
            )
        ),
        0,
    )

    average_latency = func.avg(MLPredictionRecord.latency_ms)

    p95_latency = func.percentile_cont(0.95).within_group(
        MLPredictionRecord.latency_ms
    )

    statement = (
        select(
            total_requests.label("total_requests"),
            successful_requests.label("successful_requests"),
            failed_requests.label("failed_requests"),
            average_latency.label("average_latency_ms"),
            p95_latency.label("p95_latency_ms"),
        )
        .where(*conditions)
    )


    result = db.execute(statement).one()

    total = int(result.total_requests or 0)
    succeeded = int(result.successful_requests or 0)
    failed = int(result.failed_requests or 0)

    success_rate = (
        (succeeded / total) * 100 if total else 0.0
    )

    failure_rate = (
        (failed / total) * 100 if total else 0.0
    )

    average = (
        round(float(result.average_latency_ms), 2)
        if result.average_latency_ms is not None
        else None
    )

    p95 = (
        round(float(result.p95_latency_ms), 2)
        if result.p95_latency_ms is not None
        else None
    )

    return {
        "organization_id": organization_id,
        "start_date": start_date,
        "end_date": end_date,
        "total_predictions": total,
        "successful_predictions": succeeded,
        "failed_predictions": failed,
        "success_rate": round(success_rate, 2),
        "failure_rate": round(failure_rate, 2),
        "average_latency_ms": average,
        "p95_latency_ms": p95,
    }
