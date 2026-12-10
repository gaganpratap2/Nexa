
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from uuid import UUID

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.models.llm_usage_record import LLMUsageRecord
from sqlalchemy import Date, cast


def get_usage_summary(
    db: Session,
    organization_id: UUID,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict:
    """
    Aggregate LLM usage for one organization.

    Date filters are inclusive and interpreted in UTC.
    All aggregation happens in PostgreSQL.
    """

    if start_date and end_date and start_date > end_date:
        raise ValueError("start_date must not be after end_date.")

    query = db.query(
        func.count(LLMUsageRecord.id).label("total_requests"),

        func.count(
            case(
                (LLMUsageRecord.status == "succeeded", 1),
                else_=None,
            )
        ).label("successful_requests"),

        func.count(
            case(
                (LLMUsageRecord.status == "failed", 1),
                else_=None,
            )
        ).label("failed_requests"),

        func.coalesce(
            func.sum(LLMUsageRecord.input_tokens), 0
        ).label("total_input_tokens"),

        func.coalesce(
            func.sum(LLMUsageRecord.output_tokens), 0
        ).label("total_output_tokens"),

        # Count successful requests with a known cost.
        func.count(
            case(
                (
                    (LLMUsageRecord.status == "succeeded")
                    & LLMUsageRecord.estimated_cost_usd.is_not(None),
                    1,
                ),
                else_=None,
            )
        ).label("priced_requests"),

        # Count successful requests without a known cost.
        func.count(
            case(
                (
                    (LLMUsageRecord.status == "succeeded")
                    & LLMUsageRecord.estimated_cost_usd.is_(None),
                    1,
                ),
                else_=None,
            )
        ).label("unpriced_requests"),

        func.sum(
            LLMUsageRecord.estimated_cost_usd
        ).label("estimated_cost_usd"),
    ).filter(
        LLMUsageRecord.organization_id == organization_id
    )

    if start_date is not None:
        start_datetime = datetime.combine(
            start_date,
            time.min,
            tzinfo=timezone.utc,
        )

        query = query.filter(
            LLMUsageRecord.created_at >= start_datetime
        )

    if end_date is not None:
        # Exclusive upper bound includes the entire end date.
        end_datetime = datetime.combine(
            end_date + timedelta(days=1),
            time.min,
            tzinfo=timezone.utc,
        )

        query = query.filter(
            LLMUsageRecord.created_at < end_datetime
        )

    row = query.one()

    estimated_cost = row.estimated_cost_usd

    # Do not report zero when no request has a known price.
    if row.priced_requests == 0:
        estimated_cost = None
    elif estimated_cost is not None:
        estimated_cost = Decimal(estimated_cost)

    return {
        "organization_id": str(organization_id),
        "start_date": start_date,
        "end_date": end_date,
        "total_requests": row.total_requests,
        "successful_requests": row.successful_requests,
        "failed_requests": row.failed_requests,
        "total_input_tokens": row.total_input_tokens,
        "total_output_tokens": row.total_output_tokens,
        "priced_requests": row.priced_requests,
        "unpriced_requests": row.unpriced_requests,
        "estimated_cost_usd": estimated_cost,
        "currency": "USD",
    }




def get_daily_usage(
    db: Session,
    organization_id: UUID,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict:
    """
    Return daily LLM usage aggregated by UTC calendar date.

    Days without usage records are omitted.
    """

    if start_date and end_date and start_date > end_date:
        raise ValueError("start_date cannot be after end_date")

    # Convert timestamptz to UTC before extracting its calendar date.
    usage_date = cast(
        func.timezone("UTC", LLMUsageRecord.created_at),
        Date,
    ).label("usage_date")

    query = db.query(
        usage_date,
        func.count(LLMUsageRecord.id).label("total_requests"),
        func.count(
            case(
                (LLMUsageRecord.status == "succeeded", 1),
                else_=None,
            )
        ).label("successful_requests"),
        func.count(
            case(
                (LLMUsageRecord.status == "failed", 1),
                else_=None,
            )
        ).label("failed_requests"),
        func.coalesce(
            func.sum(LLMUsageRecord.input_tokens), 0
        ).label("total_input_tokens"),
        func.coalesce(
            func.sum(LLMUsageRecord.output_tokens), 0
        ).label("total_output_tokens"),
        func.count(
            case(
                (
                    (LLMUsageRecord.status == "succeeded")
                    & LLMUsageRecord.estimated_cost_usd.is_not(None),
                    1,
                ),
                else_=None,
            )
        ).label("priced_requests"),
        func.count(
            case(
                (
                    (LLMUsageRecord.status == "succeeded")
                    & LLMUsageRecord.estimated_cost_usd.is_(None),
                    1,
                ),
                else_=None,
            )
        ).label("unpriced_requests"),
        func.sum(
            LLMUsageRecord.estimated_cost_usd
        ).label("estimated_cost_usd"),
    ).filter(
        LLMUsageRecord.organization_id == organization_id
    )

    if start_date:
        start_datetime = datetime.combine(
            start_date,
            time.min,
            tzinfo=timezone.utc,
        )
        query = query.filter(
            LLMUsageRecord.created_at >= start_datetime
        )

    if end_date:
        end_datetime = datetime.combine(
            end_date + timedelta(days=1),
            time.min,
            tzinfo=timezone.utc,
        )
        query = query.filter(
            LLMUsageRecord.created_at < end_datetime
        )

    rows = (
        query
        .group_by(usage_date)
        .order_by(usage_date.asc())
        .all()
    )

    days = []

    for row in rows:
        estimated_cost = (
            Decimal(row.estimated_cost_usd)
            if row.priced_requests > 0
            else None
        )

        days.append(
            {
                "usage_date": row.usage_date,
                "total_requests": row.total_requests,
                "successful_requests": row.successful_requests,
                "failed_requests": row.failed_requests,
                "total_input_tokens": row.total_input_tokens,
                "total_output_tokens": row.total_output_tokens,
                "priced_requests": row.priced_requests,
                "unpriced_requests": row.unpriced_requests,
                "estimated_cost_usd": estimated_cost,
                "currency": "USD",
            }
        )

    return {
        "organization_id": str(organization_id),
        "start_date": start_date,
        "end_date": end_date,
        "days": days,
    }





def get_usage_breakdown(
    db: Session,
    organization_id: UUID,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict:
    """
    Aggregate usage by provider and model for one organization.
    Date filters are inclusive and interpreted in UTC.
    """

    if start_date and end_date and start_date > end_date:
        raise ValueError("start_date cannot be after end_date")

    query = db.query(
        LLMUsageRecord.provider.label("provider"),
        LLMUsageRecord.model.label("model"),
        func.count(LLMUsageRecord.id).label("total_requests"),
        func.count(
            case(
                (LLMUsageRecord.status == "succeeded", 1),
                else_=None,
            )
        ).label("successful_requests"),
        func.count(
            case(
                (LLMUsageRecord.status == "failed", 1),
                else_=None,
            )
        ).label("failed_requests"),
        func.coalesce(
            func.sum(LLMUsageRecord.input_tokens), 0
        ).label("total_input_tokens"),
        func.coalesce(
            func.sum(LLMUsageRecord.output_tokens), 0
        ).label("total_output_tokens"),
        func.count(
            case(
                (
                    (LLMUsageRecord.status == "succeeded")
                    & LLMUsageRecord.estimated_cost_usd.is_not(None),
                    1,
                ),
                else_=None,
            )
        ).label("priced_requests"),
        func.count(
            case(
                (
                    (LLMUsageRecord.status == "succeeded")
                    & LLMUsageRecord.estimated_cost_usd.is_(None),
                    1,
                ),
                else_=None,
            )
        ).label("unpriced_requests"),
        func.sum(
            LLMUsageRecord.estimated_cost_usd
        ).label("estimated_cost_usd"),
    ).filter(
        LLMUsageRecord.organization_id == organization_id
    )

    if start_date is not None:
        start_datetime = datetime.combine(
            start_date,
            time.min,
            tzinfo=timezone.utc,
        )
        query = query.filter(
            LLMUsageRecord.created_at >= start_datetime
        )

    if end_date is not None:
        end_datetime = datetime.combine(
            end_date + timedelta(days=1),
            time.min,
            tzinfo=timezone.utc,
        )
        query = query.filter(
            LLMUsageRecord.created_at < end_datetime
        )

    rows = (
        query
        .group_by(
            LLMUsageRecord.provider,
            LLMUsageRecord.model,
        )
        .order_by(
            LLMUsageRecord.provider.asc(),
            LLMUsageRecord.model.asc(),
        )
        .all()
    )

    groups = []

    for row in rows:
        estimated_cost = (
            Decimal(row.estimated_cost_usd)
            if row.priced_requests > 0
            else None
        )

        groups.append(
            {
                "provider": row.provider,
                "model": row.model,
                "total_requests": row.total_requests,
                "successful_requests": row.successful_requests,
                "failed_requests": row.failed_requests,
                "total_input_tokens": row.total_input_tokens,
                "total_output_tokens": row.total_output_tokens,
                "priced_requests": row.priced_requests,
                "unpriced_requests": row.unpriced_requests,
                "estimated_cost_usd": estimated_cost,
                "currency": "USD",
            }
        )

    return {
        "organization_id": str(organization_id),
        "start_date": start_date,
        "end_date": end_date,
        "groups": groups,
    }
