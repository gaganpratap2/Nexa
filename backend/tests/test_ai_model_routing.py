
from decimal import Decimal

import pytest

from app.ai.routing.contracts import (
    ModelCandidate,
    RoutingContext,
)
from app.ai.routing.exceptions import NoEligibleModelError
from app.ai.routing.router import (
    DeterministicModelRouter,
    ModelRouter,
)
from app.services.llm_pricing import LLMPricingCalculator


@pytest.fixture
def candidates():
    return (
        ModelCandidate(
            provider="openai",
            model="model-expensive",
            supported_tasks=("generation",),
            priority=20,
            input_cost_per_million=Decimal("10"),
            output_cost_per_million=Decimal("20"),
            max_context_tokens=16000,
        ),
        ModelCandidate(
            provider="openai",
            model="model-efficient",
            supported_tasks=("generation", "summarization"),
            priority=10,
            input_cost_per_million=Decimal("1"),
            output_cost_per_million=Decimal("2"),
            max_context_tokens=8000,
        ),
    )


@pytest.fixture
def pricing_calculator():
    return LLMPricingCalculator(
        pricing={
            "openai": {
                "model-expensive": {
                    "input_cost_per_million": "10",
                    "output_cost_per_million": "20",
                },
                "model-efficient": {
                    "input_cost_per_million": "1",
                    "output_cost_per_million": "2",
                },
            }
        },
        pricing_version="test-v1",
    )


def test_selects_highest_priority_eligible_model(candidates):
    router = DeterministicModelRouter()

    decision = router.route(
        RoutingContext(task="generation"),
        candidates,
    )

    assert decision.candidate.model == "model-efficient"
    assert "highest routing priority" in decision.reason


def test_selects_model_for_supported_task(candidates):
    router = DeterministicModelRouter()

    decision = router.route(
        RoutingContext(task="summarization"),
        candidates,
    )

    assert decision.candidate.model == "model-efficient"


def test_rejects_disabled_model():
    router = DeterministicModelRouter()

    candidate = ModelCandidate(
        provider="openai",
        model="disabled-model",
        supported_tasks=("generation",),
        enabled=False,
    )

    with pytest.raises(NoEligibleModelError):
        router.route(
            RoutingContext(task="generation"),
            [candidate],
        )


def test_rejects_model_exceeding_context_limit():
    router = DeterministicModelRouter()

    candidate = ModelCandidate(
        provider="openai",
        model="small-context",
        supported_tasks=("generation",),
        max_context_tokens=1000,
    )

    with pytest.raises(NoEligibleModelError):
        router.route(
            RoutingContext(
                task="generation",
                estimated_input_tokens=900,
                requested_output_tokens=200,
            ),
            [candidate],
        )


def test_rejects_model_exceeding_output_limit():
    router = DeterministicModelRouter()

    candidate = ModelCandidate(
        provider="openai",
        model="limited-output",
        supported_tasks=("generation",),
        max_output_tokens=500,
    )

    with pytest.raises(NoEligibleModelError):
        router.route(
            RoutingContext(
                task="generation",
                requested_output_tokens=1000,
            ),
            [candidate],
        )


def test_enforces_cost_budget(candidates, pricing_calculator):
    router = DeterministicModelRouter(
        pricing_calculator=pricing_calculator,
    )

    decision = router.route(
        RoutingContext(
            task="generation",
            estimated_input_tokens=1000,
            requested_output_tokens=1000,
            max_cost_usd=Decimal("0.003"),
        ),
        candidates,
    )

    assert decision.candidate.model == "model-efficient"
    assert decision.estimated_cost_usd == Decimal("0.003")


def test_rejects_unknown_pricing_when_budget_is_required():
    calculator = LLMPricingCalculator(
        pricing={},
        pricing_version="test-v1",
    )

    router = DeterministicModelRouter(
        pricing_calculator=calculator,
    )

    candidate = ModelCandidate(
        provider="openai",
        model="unknown-price",
        supported_tasks=("generation",),
    )

    with pytest.raises(NoEligibleModelError):
        router.route(
            RoutingContext(
                task="generation",
                max_cost_usd=Decimal("1"),
            ),
            [candidate],
        )


def test_router_implements_protocol():
    assert isinstance(DeterministicModelRouter(), ModelRouter)


def test_rejects_empty_task():
    with pytest.raises(ValueError):
        RoutingContext(task=" ")


def test_rejects_invalid_candidate_priority():
    with pytest.raises(ValueError):
        ModelCandidate(
            provider="openai",
            model="test-model",
            supported_tasks=("generation",),
            priority=-1,
        )


def test_rejects_empty_candidates():
    with pytest.raises(NoEligibleModelError):
        DeterministicModelRouter().route(
            RoutingContext(task="generation"),
            [],
        )


def test_calculates_cost_using_centralized_pricing(pricing_calculator):
    router = DeterministicModelRouter(
        pricing_calculator=pricing_calculator,
    )

    candidate = ModelCandidate(
        provider="openai",
        model="model-efficient",
        supported_tasks=("generation",),
    )

    decision = router.route(
        RoutingContext(
            task="generation",
            estimated_input_tokens=1000,
            requested_output_tokens=1000,
        ),
        [candidate],
    )

    assert decision.estimated_cost_usd == Decimal("0.003")


def test_budget_accepts_exact_cost_boundary(pricing_calculator):
    router = DeterministicModelRouter(
        pricing_calculator=pricing_calculator,
    )

    candidate = ModelCandidate(
        provider="openai",
        model="model-efficient",
        supported_tasks=("generation",),
    )

    decision = router.route(
        RoutingContext(
            task="generation",
            estimated_input_tokens=1000,
            requested_output_tokens=1000,
            max_cost_usd=Decimal("0.003"),
        ),
        [candidate],
    )

    assert decision.candidate.model == "model-efficient"
    assert decision.estimated_cost_usd == Decimal("0.003")




def test_rejects_duplicate_provider_model_candidates():
    router = DeterministicModelRouter()

    first = ModelCandidate(
        provider="openai",
        model="gpt-test",
        supported_tasks=("generation",),
        priority=10,
    )

    duplicate = ModelCandidate(
        provider="openai",
        model="gpt-test",
        supported_tasks=("generation",),
        priority=20,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        router.route_all(
            RoutingContext(task="generation"),
            [first, duplicate],
        )


def test_rejects_duplicate_provider_case_insensitively():
    router = DeterministicModelRouter()

    first = ModelCandidate(
        provider="openai",
        model="gpt-test",
        supported_tasks=("generation",),
    )

    duplicate = ModelCandidate(
        provider=" OPENAI ",
        model="gpt-test",
        supported_tasks=("generation",),
    )

    with pytest.raises(ValueError, match="Duplicate"):
        router.route_all(
            RoutingContext(task="generation"),
            [first, duplicate],
        )


def test_rejects_duplicate_even_when_one_candidate_is_disabled():
    router = DeterministicModelRouter()

    first = ModelCandidate(
        provider="openai",
        model="gpt-test",
        supported_tasks=("generation",),
        enabled=True,
    )

    duplicate = ModelCandidate(
        provider="openai",
        model="gpt-test",
        supported_tasks=("generation",),
        enabled=False,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        router.route_all(
            RoutingContext(task="generation"),
            [first, duplicate],
        )




def test_normalizes_provider_identifier():
    candidate = ModelCandidate(
        provider=" OPENAI ",
        model=" gpt-test ",
        supported_tasks=("generation",),
    )

    assert candidate.provider == "openai"
    assert candidate.model == "gpt-test"


def test_normalizes_supported_task_identifiers():
    candidate = ModelCandidate(
        provider="openai",
        model="gpt-test",
        supported_tasks=(" Generation ", " SUMMARIZATION "),
    )

    assert candidate.supported_tasks == (
        "generation",
        "summarization",
    )


def test_normalizes_routing_context_task():
    context = RoutingContext(task=" GENERATION ")

    assert context.task == "generation"


def test_routing_works_with_normalized_task_identifiers():
    candidate = ModelCandidate(
        provider="openai",
        model="gpt-test",
        supported_tasks=(" Generation ",),
    )

    decision = DeterministicModelRouter().route(
        RoutingContext(task=" GENERATION "),
        [candidate],
    )

    assert decision.candidate.model == "gpt-test"


def test_rejects_duplicate_tasks_after_normalization():
    with pytest.raises(ValueError, match="duplicate"):
        ModelCandidate(
            provider="openai",
            model="gpt-test",
            supported_tasks=("generation", " GENERATION "),
        )


def test_model_name_remains_case_sensitive():
    candidate = ModelCandidate(
        provider="openai",
        model="GPT-Test",
        supported_tasks=("generation",),
    )

    assert candidate.model == "GPT-Test"
