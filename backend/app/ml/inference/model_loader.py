import mlflow.sklearn
from collections import OrderedDict
from threading import RLock
from typing import Any, Callable

import mlflow
from mlflow import MlflowClient

from app.ml.registry.model_registry import (
    ModelRegistryError,
    _validate_alias,
    _validate_name,
    _validate_tracking_uri,
    _validate_version,
)


class ModelLoadError(Exception):
    """Raised when a registered ML model cannot be loaded."""


class ModelLoader:
    """
    Loads registered MLflow models and caches them by exact model version.

    Aliases are resolved on every alias-based request. Cached models are
    keyed by model name and immutable version, not by mutable alias.
    """

    def __init__(
        self,
        tracking_uri: str,
        max_cache_size: int = 4,
        model_loader: Callable[[str], Any] | None = None,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        _validate_tracking_uri(tracking_uri)

        if (
            isinstance(max_cache_size, bool)
            or not isinstance(max_cache_size, int)
            or max_cache_size < 1
        ):
            raise ModelLoadError(
                "max_cache_size must be a positive integer."
            )

        self.tracking_uri = tracking_uri
        self.max_cache_size = max_cache_size

        # MLflow's fluent model-loading API uses the process-level
        # tracking URI. NEXA uses one centralized tracking server.
        mlflow.set_tracking_uri(tracking_uri)

        # self._model_loader = model_loader or mlflow.pyfunc.load_model
        self._model_loader = (
            model_loader
            if model_loader is not None
            else mlflow.sklearn.load_model
        )
        self._client_factory = client_factory or MlflowClient

        self._client = self._client_factory(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
        )

        self._cache: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._lock = RLock()

    def _resolve_alias(self, model_name: str, alias: str) -> str:
        _validate_name(model_name)
        _validate_alias(alias)

        try:
            model_version = self._client.get_model_version_by_alias(
                name=model_name,
                alias=alias,
            )

            version = _validate_version(str(model_version.version))

            if model_version.status != "READY":
                raise ModelLoadError(
                    "The requested model version is not READY."
                )

            return version

        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(
                "Could not resolve the requested model alias."
            ) from exc

    def _load_version(self, model_name: str, version: str) -> Any:
        cache_key = (model_name, version)

        with self._lock:
            cached_model = self._cache.get(cache_key)

            if cached_model is not None:
                self._cache.move_to_end(cache_key)
                return cached_model

            try:
                model_version = self._client.get_model_version(
                    name=model_name,
                    version=version,
                )

                if model_version.status != "READY":
                    raise ModelLoadError(
                        "Only READY model versions can be loaded."
                    )

                model_uri = f"models:/{model_name}/{version}"
                model = self._model_loader(model_uri)

                if model is None:
                    raise ModelLoadError(
                        "MLflow returned an empty model."
                    )

                self._cache[cache_key] = model
                self._cache.move_to_end(cache_key)

                while len(self._cache) > self.max_cache_size:
                    self._cache.popitem(last=False)

                return model

            except ModelLoadError:
                raise
            except Exception as exc:
                raise ModelLoadError(
                    "Failed to load the registered model."
                ) from exc

    def load_by_alias(self, model_name: str, alias: str = "champion") -> Any:
        """Resolve an alias and return its cached or newly loaded model."""
        version = self._resolve_alias(model_name, alias)
        return self._load_version(model_name, version)

    def load_version(self, model_name: str, version: str | int) -> Any:
        """Load a specific registered version for reproducible inference."""
        _validate_name(model_name)

        try:
            normalized_version = _validate_version(version)
        except ModelRegistryError as exc:
            raise ModelLoadError(
                "Invalid model version."
            ) from exc

        return self._load_version(model_name, normalized_version)

    def invalidate_model(self, model_name: str) -> int:
        """Remove all cached versions of one registered model."""
        _validate_name(model_name)

        with self._lock:
            keys = [
                key for key in self._cache
                if key[0] == model_name
            ]

            for key in keys:
                del self._cache[key]

            return len(keys)

    def clear_cache(self) -> int:
        """Remove all cached models and return the number removed."""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count

    @property
    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache)
