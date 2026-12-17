
from types import SimpleNamespace

import mlflow
import pytest

from app.ml.inference.model_loader import (
    ModelLoadError,
    ModelLoader,
)

from app.ml.registry.model_registry import ModelRegistryError



class FakeMlflowClient:
    def __init__(self, **kwargs):
        self.aliases = {
            ("nexa-model", "champion"): "2",
            ("nexa-model", "candidate"): "3",
        }

        self.versions = {
            ("nexa-model", "1"): SimpleNamespace(status="READY"),
            ("nexa-model", "2"): SimpleNamespace(status="READY"),
            ("nexa-model", "3"): SimpleNamespace(status="READY"),
            ("nexa-model", "4"): SimpleNamespace(status="PENDING_REGISTRATION"),
        }

    def get_model_version_by_alias(self, name, alias):
        version = self.aliases.get((name, alias))

        if version is None:
            raise RuntimeError("Alias not found")

        return SimpleNamespace(
            version=version,
            status=self.versions[(name, version)].status,
        )

    def get_model_version(self, name, version):
        result = self.versions.get((name, version))

        if result is None:
            raise RuntimeError("Version not found")

        return result


@pytest.fixture
def loader(monkeypatch):
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)

    loaded_uris = []

    def fake_model_loader(model_uri):
        loaded_uris.append(model_uri)
        return {"model_uri": model_uri}

    instance = ModelLoader(
        tracking_uri="http://localhost:5000",
        max_cache_size=4,
        model_loader=fake_model_loader,
        client_factory=FakeMlflowClient,
    )

    return instance, loaded_uris


def test_load_by_champion_alias(loader):
    instance, loaded_uris = loader

    model = instance.load_by_alias("nexa-model")

    assert model["model_uri"] == "models:/nexa-model/2"
    assert loaded_uris == ["models:/nexa-model/2"]


def test_repeated_load_uses_cache(loader):
    instance, loaded_uris = loader

    first = instance.load_by_alias("nexa-model")
    second = instance.load_by_alias("nexa-model")

    assert first is second
    assert len(loaded_uris) == 1
    assert instance.cache_size == 1


def test_alias_change_loads_new_version(loader):
    instance, loaded_uris = loader

    first = instance.load_by_alias("nexa-model")

    instance._client.aliases[("nexa-model", "champion")] = "3"

    second = instance.load_by_alias("nexa-model")

    assert first["model_uri"] == "models:/nexa-model/2"
    assert second["model_uri"] == "models:/nexa-model/3"
    assert len(loaded_uris) == 2


def test_explicit_version_loading(loader):
    instance, loaded_uris = loader

    model = instance.load_version("nexa-model", "1")

    assert model["model_uri"] == "models:/nexa-model/1"
    assert loaded_uris == ["models:/nexa-model/1"]


def test_non_ready_version_is_rejected(loader):
    instance, _ = loader

    with pytest.raises(ModelLoadError):
        instance.load_version("nexa-model", "4")


# def test_missing_alias_is_rejected(loader):
#     instance, _ = loader

#     instance._client.aliases.pop(("nexa-model", "champion"))

#     with pytest.raises(ModelLoadError):
#         instance.load_by_alias("nexa-model", "candidate-unknown")



def test_invalid_alias_is_rejected(loader):
    instance, _ = loader

    with pytest.raises(ModelRegistryError):
        instance.load_by_alias(
            "nexa-model",
            "candidate-unknown"
        )
        


def test_invalid_version_is_rejected(loader):
    instance, _ = loader

    with pytest.raises(ModelLoadError):
        instance.load_version("nexa-model", True)


def test_cache_eviction_uses_lru_policy(monkeypatch):
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)

    loaded_uris = []

    def fake_model_loader(model_uri):
        loaded_uris.append(model_uri)
        return {"model_uri": model_uri}

    instance = ModelLoader(
        tracking_uri="http://localhost:5000",
        max_cache_size=2,
        model_loader=fake_model_loader,
        client_factory=FakeMlflowClient,
    )

    instance.load_version("nexa-model", "1")
    instance.load_version("nexa-model", "2")

    # Make version 1 most recently used.
    instance.load_version("nexa-model", "1")

    # Version 3 should evict version 2.
    instance.load_version("nexa-model", "3")

    assert instance.cache_size == 2

    # Version 2 was evicted and must be loaded again.
    instance.load_version("nexa-model", "2")

    assert loaded_uris.count("models:/nexa-model/2") == 2


def test_invalidate_model(loader):
    instance, _ = loader

    instance.load_version("nexa-model", "1")
    instance.load_version("nexa-model", "2")

    removed = instance.invalidate_model("nexa-model")

    assert removed == 2
    assert instance.cache_size == 0


def test_clear_cache(loader):
    instance, _ = loader

    instance.load_version("nexa-model", "1")
    instance.load_version("nexa-model", "2")

    removed = instance.clear_cache()

    assert removed == 2
    assert instance.cache_size == 0


def test_invalid_cache_size_is_rejected(monkeypatch):
    monkeypatch.setattr(mlflow, "set_tracking_uri", lambda uri: None)

    with pytest.raises(ModelLoadError):
        ModelLoader(
            tracking_uri="http://localhost:5000",
            max_cache_size=0,
            client_factory=FakeMlflowClient,
        )
