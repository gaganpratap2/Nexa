
import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Mapping

from app.core.config import Settings, get_settings


COST_QUANTUM = Decimal("0.0000000001")
ONE_MILLION = Decimal("1000000")


class PricingConfigurationError(ValueError):
    """Raised when the configured LLM pricing is invalid."""


@dataclass(frozen=True)
class ModelPricing:
    input_cost_per_million: Decimal
    output_cost_per_million: Decimal


@dataclass(frozen=True)
class CostEstimate:
    input_cost_per_million: Decimal
    output_cost_per_million: Decimal
    estimated_cost_usd: Decimal
    pricing_version: str


def _parse_rate(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise PricingConfigurationError(
            f"{field_name} must be a decimal number."
        )

    try:
        rate = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise PricingConfigurationError(
            f"{field_name} must be a valid decimal number."
        ) from exc

    if not rate.is_finite() or rate < 0:
        raise PricingConfigurationError(
            f"{field_name} must be finite and non-negative."
        )

    return rate


def _validate_token_count(value: int | None, field_name: str) -> int:
    if value is None:
        return 0

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"{field_name} must be a non-negative integer or None."
        )

    return value


class LLMPricingCalculator:
    """
    Calculates estimated LLM costs using configured USD rates
    per million tokens.

    Missing model pricing returns None rather than inventing a cost.
    """

    def __init__(
        self,
        pricing: Mapping[str, Mapping[str, Mapping[str, Any]]],
        pricing_version: str,
    ) -> None:
        if not isinstance(pricing_version, str) or not pricing_version.strip():
            raise PricingConfigurationError(
                "Pricing version must be a non-empty string."
            )

        self.pricing_version = pricing_version.strip()
        self._pricing: dict[str, dict[str, ModelPricing]] = {}

        for provider, models in pricing.items():
            if not isinstance(provider, str) or not provider.strip():
                raise PricingConfigurationError(
                    "Provider names must be non-empty strings."
                )

            if not isinstance(models, Mapping):
                raise PricingConfigurationError(
                    f"Pricing for provider '{provider}' must be an object."
                )

            provider_key = provider.strip().lower()
            self._pricing[provider_key] = {}

            for model, rates in models.items():
                if not isinstance(model, str) or not model.strip():
                    raise PricingConfigurationError(
                        "Model names must be non-empty strings."
                    )

                if not isinstance(rates, Mapping):
                    raise PricingConfigurationError(
                        f"Pricing for model '{model}' must be an object."
                    )

                if (
                    "input_cost_per_million" not in rates
                    or "output_cost_per_million" not in rates
                ):
                    raise PricingConfigurationError(
                        f"Model '{model}' requires both input and output rates."
                    )

                self._pricing[provider_key][model.strip()] = ModelPricing(
                    input_cost_per_million=_parse_rate(
                        rates["input_cost_per_million"],
                        "input_cost_per_million",
                    ),
                    output_cost_per_million=_parse_rate(
                        rates["output_cost_per_million"],
                        "output_cost_per_million",
                    ),
                )

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
    ) -> "LLMPricingCalculator":
        settings = settings or get_settings()

        try:
            pricing = json.loads(settings.LLM_PRICING_JSON)
        except json.JSONDecodeError as exc:
            raise PricingConfigurationError(
                "LLM_PRICING_JSON must contain valid JSON."
            ) from exc

        if not isinstance(pricing, dict):
            raise PricingConfigurationError(
                "LLM_PRICING_JSON must contain a JSON object."
            )

        return cls(
            pricing=pricing,
            pricing_version=settings.LLM_PRICING_VERSION,
        )

    def calculate(
        self,
        provider: str,
        model: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> CostEstimate | None:
        if not provider or not provider.strip():
            raise ValueError("Provider must not be empty.")

        if not model or not model.strip():
            raise ValueError("Model must not be empty.")

        input_count = _validate_token_count(
            input_tokens,
            "input_tokens",
        )
        output_count = _validate_token_count(
            output_tokens,
            "output_tokens",
        )

        provider_pricing = self._pricing.get(provider.strip().lower())
        if provider_pricing is None:
            return None

        model_pricing = provider_pricing.get(model.strip())
        if model_pricing is None:
            return None

        input_cost = (
            Decimal(input_count)
            * model_pricing.input_cost_per_million
            / ONE_MILLION
        )

        output_cost = (
            Decimal(output_count)
            * model_pricing.output_cost_per_million
            / ONE_MILLION
        )

        total_cost = (input_cost + output_cost).quantize(
            COST_QUANTUM,
            rounding=ROUND_HALF_UP,
        )

        return CostEstimate(
            input_cost_per_million=model_pricing.input_cost_per_million,
            output_cost_per_million=model_pricing.output_cost_per_million,
            estimated_cost_usd=total_cost,
            pricing_version=self.pricing_version,
        )
