
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ModelCandidate:
    """A model that can potentially handle an AI task."""

    provider: str
    model: str
    supported_tasks: tuple[str, ...]

    priority: int = 100
    enabled: bool = True

    input_cost_per_million: Decimal | None = None
    output_cost_per_million: Decimal | None = None

    max_context_tokens: int | None = None
    max_output_tokens: int | None = None

    def __post_init__(self) -> None:
        for field_name, value in (
            ("provider", self.provider),
            ("model", self.model),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{field_name} must be a non-empty string."
                )

        # Normalize identifiers once at the contract boundary.
        object.__setattr__(self, "provider", self.provider.strip().lower())
        object.__setattr__(self, "model", self.model.strip())

        if not isinstance(self.supported_tasks, tuple):
            raise ValueError("supported_tasks must be a tuple.")

        if not self.supported_tasks:
            raise ValueError("At least one supported task is required.")

        normalized_tasks = []

        for task in self.supported_tasks:
            if not isinstance(task, str) or not task.strip():
                raise ValueError(
                    "Supported task names must be non-empty strings."
                )

            normalized_tasks.append(task.strip().lower())

        if len(normalized_tasks) != len(set(normalized_tasks)):
            raise ValueError(
                "supported_tasks cannot contain duplicate task identifiers."
            )

        object.__setattr__(
            self,
            "supported_tasks",
            tuple(normalized_tasks),
        )

        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean.")

        if (
            isinstance(self.priority, bool)
            or not isinstance(self.priority, int)
            or self.priority < 0
        ):
            raise ValueError(
                "priority must be a non-negative integer."
            )

        for field_name, value in (
            ("input_cost_per_million", self.input_cost_per_million),
            ("output_cost_per_million", self.output_cost_per_million),
        ):
            if value is not None and (
                not isinstance(value, Decimal)
                or not value.is_finite()
                or value < 0
            ):
                raise ValueError(
                    f"{field_name} must be a finite "
                    "non-negative Decimal or None."
                )

        for field_name, value in (
            ("max_context_tokens", self.max_context_tokens),
            ("max_output_tokens", self.max_output_tokens),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(
                    f"{field_name} must be a positive integer or None."
                )


@dataclass(frozen=True)
class RoutingContext:
    """Requirements and estimates associated with a routing request."""

    task: str

    estimated_input_tokens: int = 0
    requested_output_tokens: int = 1024

    max_cost_usd: Decimal | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task, str) or not self.task.strip():
            raise ValueError("task must be a non-empty string.")

        object.__setattr__(
            self,
            "task",
            self.task.strip().lower(),
        )

        if (
            isinstance(self.estimated_input_tokens, bool)
            or not isinstance(self.estimated_input_tokens, int)
            or self.estimated_input_tokens < 0
        ):
            raise ValueError(
                "estimated_input_tokens must be a non-negative integer."
            )

        if (
            isinstance(self.requested_output_tokens, bool)
            or not isinstance(self.requested_output_tokens, int)
            or self.requested_output_tokens < 1
        ):
            raise ValueError(
                "requested_output_tokens must be a positive integer."
            )

        if self.max_cost_usd is not None and (
            not isinstance(self.max_cost_usd, Decimal)
            or not self.max_cost_usd.is_finite()
            or self.max_cost_usd < 0
        ):
            raise ValueError(
                "max_cost_usd must be a finite "
                "non-negative Decimal or None."
            )


@dataclass(frozen=True)
class RoutingDecision:
    """An explainable model-selection result."""

    candidate: ModelCandidate
    reason: str
    estimated_cost_usd: Decimal | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, ModelCandidate):
            raise TypeError("candidate must be a ModelCandidate.")

        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string.")

        if self.estimated_cost_usd is not None and (
            not isinstance(self.estimated_cost_usd, Decimal)
            or not self.estimated_cost_usd.is_finite()
            or self.estimated_cost_usd < 0
        ):
            raise ValueError(
                "estimated_cost_usd must be a finite "
                "non-negative Decimal or None."
            )
