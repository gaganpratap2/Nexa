from dataclasses import dataclass
from threading import RLock

from app.ai.routing.contracts import ModelCandidate
from app.ai.routing.exceptions import (
    ModelNotRegisteredError,
    ModelRegistrationError,
)
from app.services.llm_provider import LLMProvider


@dataclass(frozen=True)
class RegisteredModel:
    """A model candidate associated with an executable provider adapter."""

    candidate: ModelCandidate
    provider_adapter: LLMProvider


class ModelRegistry:
    """
    In-memory registry mapping provider/model identities
    to their executable LLM provider adapters.

    Register adapters during application initialization.
    """

    def __init__(self) -> None:
        self._models: dict[tuple[str, str], RegisteredModel] = {}
        self._lock = RLock()

    @staticmethod
    def _key(provider: str, model: str) -> tuple[str, str]:
        return provider.strip().lower(), model.strip()

    def register(
        self,
        candidate: ModelCandidate,
        provider_adapter: LLMProvider,
    ) -> None:
        if not isinstance(candidate, ModelCandidate):
            raise TypeError("candidate must be a ModelCandidate.")

        if not callable(getattr(provider_adapter, "generate", None)):
            raise ModelRegistrationError(
                "Provider adapter must implement generate(request)."
            )

        adapter_model = getattr(provider_adapter, "model", None)

        if adapter_model is not None and (
            not isinstance(adapter_model, str)
            or adapter_model.strip() != candidate.model
        ):
            raise ModelRegistrationError(
                "Provider adapter model does not match candidate model."
            )       

        key = self._key(candidate.provider, candidate.model)

        with self._lock:
            if key in self._models:
                raise ModelRegistrationError(
                    "Provider/model combination is already registered."
                )

            self._models[key] = RegisteredModel(
                candidate=candidate,
                provider_adapter=provider_adapter,
            )

    def resolve(self, provider: str, model: str) -> RegisteredModel:
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider must be a non-empty string.")

        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")

        key = self._key(provider, model)

        with self._lock:
            registration = self._models.get(key)

        if registration is None:
            raise ModelNotRegisteredError(
                "Requested provider/model is not registered."
            )

        return registration

    def get_candidates(self) -> tuple[ModelCandidate, ...]:
        with self._lock:
            return tuple(
                registration.candidate
                for registration in self._models.values()
            )

    def unregister(self, provider: str, model: str) -> None:
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider must be a non-empty string.")

        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")

        key = self._key(provider, model)

        with self._lock:
            if key not in self._models:
                raise ModelNotRegisteredError(
                    "Requested provider/model is not registered."
                )

            del self._models[key]

    def __len__(self) -> int:
        with self._lock:
            return len(self._models)