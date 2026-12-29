
from decimal import Decimal

import pytest

from app.ai.routing.contracts import ModelCandidate, RoutingContext
from app.ai.routing.exceptions import NoEligibleModelError
from app.ai.routing.registry import ModelRegistry
from app.ai.routing.router import DeterministicModelRouter
from app.ai.routing.routing_service import (
    ModelRoutingService,
    RoutedModel,
)
from app.services.llm_pricing import LLMPricingCalculator
from app.services.llm_provider import LLMResponse


class FakeProvider:
    def __init__(self, model: str):
        self.model = model

    def generate(self, request):
        return LLMResponse(
            content="test",
            provider="openai",
            model=self.model,
        )


@pytest.fixture
def routing_setup():
    registry = ModelRegistry()

    generation_candidate = ModelCandidate(
        provider="openai",
        model="generation-model",
        supported_tasks=("generation",),
        priority=10,
        input_cost_per_million=Decimal("1"),
        output_cost_per_million=Decimal("2"),
    )

    summarization_candidate = ModelCandidate(
        provider="openai",
        model="summary-model",
        supported_tasks=("summarization",),
        priority=5,
    )

    registry.register(
        generation_candidate,
        FakeProvider("generation-model"),
    )

    registry.register(
        summarization_candidate,
        FakeProvider("summary-model"),
    )

    return registry, generation_candidate, summarization_candidate


def test_routes_generation_task(routing_setup):
    registry, generation, _ = routing_setup

    service = ModelRoutingService(registry)

    result = service.route(
        RoutingContext(task="generation")
    )

    assert isinstance(result, RoutedModel)
    assert result.candidate == generation
    assert result.provider_adapter.model == "generation-model"


def test_routes_summarization_task(routing_setup):
    registry, _, summarization = routing_setup

    service = ModelRoutingService(registry)

    result = service.route(
        RoutingContext(task="summarization")
    )

    assert result.candidate == summarization
    assert result.provider_adapter.model == "summary-model"


def test_does_not_select_model_for_unsupported_task(routing_setup):
    registry, _, _ = routing_setup

    service = ModelRoutingService(registry)

    with pytest.raises(NoEligibleModelError):
        service.route(
            RoutingContext(task="code_analysis")
        )


def test_selected_adapter_matches_candidate(routing_setup):
    registry, generation, _ = routing_setup

    result = ModelRoutingService(registry).route(
        RoutingContext(task="generation")
    )

    assert result.provider_adapter.model == generation.model
    assert result.candidate.provider == "openai"


def test_empty_registry_has_no_eligible_model():
    service = ModelRoutingService(ModelRegistry())

    with pytest.raises(NoEligibleModelError):
        service.route(
            RoutingContext(task="generation")
        )


def test_task_selection_respects_priority():
    registry = ModelRegistry()

    lower_priority = ModelCandidate(
        provider="openai",
        model="model-b",
        supported_tasks=("generation",),
        priority=20,
    )

    higher_priority = ModelCandidate(
        provider="openai",
        model="model-a",
        supported_tasks=("generation",),
        priority=5,
    )

    registry.register(lower_priority, FakeProvider("model-b"))
    registry.register(higher_priority, FakeProvider("model-a"))

    result = ModelRoutingService(registry).route(
        RoutingContext(task="generation")
    )

    assert result.candidate.model == "model-a"


def test_task_selection_respects_cost_limit():
    registry = ModelRegistry()

    expensive = ModelCandidate(
        provider="openai",
        model="expensive",
        supported_tasks=("generation",),
        priority=1,
        input_cost_per_million=Decimal("10"),
        output_cost_per_million=Decimal("10"),
    )

    affordable = ModelCandidate(
        provider="openai",
        model="affordable",
        supported_tasks=("generation",),
        priority=10,
        input_cost_per_million=Decimal("1"),
        output_cost_per_million=Decimal("1"),
    )

    registry.register(expensive, FakeProvider("expensive"))
    registry.register(affordable, FakeProvider("affordable"))

    calculator = LLMPricingCalculator(
        pricing={
            "openai": {
                "expensive": {
                    "input_cost_per_million": "10",
                    "output_cost_per_million": "10",
                },
                "affordable": {
                    "input_cost_per_million": "1",
                    "output_cost_per_million": "1",
                },
            }
        },
        pricing_version="test-v1",
    )

    router = DeterministicModelRouter(
        pricing_calculator=calculator,
    )

    service = ModelRoutingService(
        registry,
        router=router,
    )

    result = service.route(
        RoutingContext(
            task="generation",
            estimated_input_tokens=1000,
            requested_output_tokens=1000,
            max_cost_usd=Decimal("0.003"),
        )
    )

    assert result.candidate.model == "affordable"
    assert result.decision.estimated_cost_usd == Decimal("0.002")


def test_invalid_registry_is_rejected():
    with pytest.raises(TypeError):
        ModelRoutingService(object())


def test_invalid_routing_context_is_rejected():
    service = ModelRoutingService(ModelRegistry())

    with pytest.raises(TypeError):
        service.route("generation")




def test_route_candidates_returns_all_eligible_models_in_priority_order():
    registry = ModelRegistry()

    model_b = ModelCandidate(
        provider="openai",
        model="model-b",
        supported_tasks=("generation",),
        priority=20,
    )

    model_a = ModelCandidate(
        provider="openai",
        model="model-a",
        supported_tasks=("generation",),
        priority=5,
    )

    model_c = ModelCandidate(
        provider="openai",
        model="model-c",
        supported_tasks=("summarization",),
        priority=1,
    )

    registry.register(model_b, FakeProvider("model-b"))
    registry.register(model_a, FakeProvider("model-a"))
    registry.register(model_c, FakeProvider("model-c"))

    service = ModelRoutingService(registry)

    results = service.route_candidates(
        RoutingContext(task="generation")
    )

    assert len(results) == 2
    assert [item.candidate.model for item in results] == [
        "model-a",
        "model-b",
    ]


def test_route_still_returns_highest_priority_model(routing_setup):
    registry, generation, _ = routing_setup

    service = ModelRoutingService(registry)

    result = service.route(
        RoutingContext(task="generation")
    )

    assert result.candidate == generation


def test_route_candidates_preserves_cost_constraints():
    registry = ModelRegistry()

    registry.register(
        ModelCandidate(
            provider="openai",
            model="expensive",
            supported_tasks=("generation",),
            priority=1,
        ),
        FakeProvider("expensive"),
    )

    registry.register(
        ModelCandidate(
            provider="openai",
            model="affordable",
            supported_tasks=("generation",),
            priority=10,
        ),
        FakeProvider("affordable"),
    )

    calculator = LLMPricingCalculator(
        pricing={
            "openai": {
                "expensive": {
                    "input_cost_per_million": "10",
                    "output_cost_per_million": "10",
                },
                "affordable": {
                    "input_cost_per_million": "1",
                    "output_cost_per_million": "1",
                },
            }
        },
        pricing_version="test-v1",
    )

    service = ModelRoutingService(
        registry,
        router=DeterministicModelRouter(
            pricing_calculator=calculator,
        ),
    )

    results = service.route_candidates(
        RoutingContext(
            task="generation",
            estimated_input_tokens=1000,
            requested_output_tokens=1000,
            max_cost_usd=Decimal("0.003"),
        )
    )

    assert [item.candidate.model for item in results] == [
        "affordable",
    ]