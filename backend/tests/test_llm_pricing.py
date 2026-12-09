
from decimal import Decimal

import pytest

from app.services.llm_pricing import (
    LLMPricingCalculator,
    PricingConfigurationError,
)


@pytest.fixture
def calculator():
    return LLMPricingCalculator(
        pricing={
            "openai": {
                "test-model": {
                    "input_cost_per_million": "1.25",
                    "output_cost_per_million": "5.00",
                }
            }
        },
        pricing_version="test-v1",
    )


def test_calculates_input_and_output_cost(calculator):
    result = calculator.calculate(
        provider="openai",
        model="test-model",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    )

    assert result is not None
    assert result.input_cost_per_million == Decimal("1.25")
    assert result.output_cost_per_million == Decimal("5.00")
    assert result.estimated_cost_usd == Decimal("6.2500000000")
    assert result.pricing_version == "test-v1"


def test_calculates_partial_token_usage(calculator):
    result = calculator.calculate(
        provider="openai",
        model="test-model",
        input_tokens=1000,
        output_tokens=500,
    )

    assert result is not None
    assert result.estimated_cost_usd == Decimal("0.0037500000")


def test_zero_tokens_produce_zero_cost(calculator):
    result = calculator.calculate(
        provider="openai",
        model="test-model",
        input_tokens=0,
        output_tokens=0,
    )

    assert result is not None
    assert result.estimated_cost_usd == Decimal("0E-10")


def test_none_token_counts_are_treated_as_zero(calculator):
    result = calculator.calculate(
        provider="openai",
        model="test-model",
        input_tokens=None,
        output_tokens=1000,
    )

    assert result is not None
    assert result.estimated_cost_usd == Decimal("0.0050000000")


def test_unknown_provider_returns_none(calculator):
    result = calculator.calculate(
        provider="unknown",
        model="test-model",
        input_tokens=1000,
        output_tokens=1000,
    )

    assert result is None


def test_unknown_model_returns_none(calculator):
    result = calculator.calculate(
        provider="openai",
        model="unknown-model",
        input_tokens=1000,
        output_tokens=1000,
    )

    assert result is None


def test_provider_name_is_case_insensitive(calculator):
    result = calculator.calculate(
        provider="OPENAI",
        model="test-model",
        input_tokens=1_000_000,
        output_tokens=0,
    )

    assert result is not None
    assert result.estimated_cost_usd == Decimal("1.2500000000")


@pytest.mark.parametrize(
    "input_tokens, output_tokens",
    [
        (-1, 100),
        (100, -1),
        (1.5, 100),
        (True, 100),
    ],
)
def test_rejects_invalid_token_counts(
    calculator,
    input_tokens,
    output_tokens,
):
    with pytest.raises(ValueError):
        calculator.calculate(
            provider="openai",
            model="test-model",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


@pytest.mark.parametrize(
    "input_rate, output_rate",
    [
        ("-1", "2"),
        ("1", "-2"),
        ("NaN", "2"),
        ("Infinity", "2"),
        ("invalid", "2"),
    ],
)
def test_rejects_invalid_pricing_rates(input_rate, output_rate):
    with pytest.raises(PricingConfigurationError):
        LLMPricingCalculator(
            pricing={
                "openai": {
                    "test-model": {
                        "input_cost_per_million": input_rate,
                        "output_cost_per_million": output_rate,
                    }
                }
            },
            pricing_version="test-v1",
        )


def test_requires_both_pricing_rates():
    with pytest.raises(PricingConfigurationError):
        LLMPricingCalculator(
            pricing={
                "openai": {
                    "test-model": {
                        "input_cost_per_million": "1.25",
                    }
                }
            },
            pricing_version="test-v1",
        )


def test_rejects_empty_pricing_version():
    with pytest.raises(PricingConfigurationError):
        LLMPricingCalculator(
            pricing={},
            pricing_version=" ",
        )
