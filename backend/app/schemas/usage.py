
from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class LLMUsageSummaryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    organization_id: str
    start_date: date | None
    end_date: date | None

    total_requests: int
    successful_requests: int
    failed_requests: int

    total_input_tokens: int
    total_output_tokens: int

    priced_requests: int
    unpriced_requests: int

    # None means no successful request had a configured price.
    estimated_cost_usd: Decimal | None
    currency: str = "USD"




class DailyLLMUsageItem(BaseModel):
    usage_date: date
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_input_tokens: int
    total_output_tokens: int
    priced_requests: int
    unpriced_requests: int
    estimated_cost_usd: Decimal | None
    currency: str = "USD"


class DailyLLMUsageResponse(BaseModel):
    organization_id: str
    start_date: date | None
    end_date: date | None
    days: list[DailyLLMUsageItem]





class LLMUsageBreakdownItem(BaseModel):
    provider: str
    model: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_input_tokens: int
    total_output_tokens: int
    priced_requests: int
    unpriced_requests: int
    estimated_cost_usd: Decimal | None
    currency: str = "USD"


class LLMUsageBreakdownResponse(BaseModel):
    organization_id: str
    start_date: date | None
    end_date: date | None
    groups: list[LLMUsageBreakdownItem]
