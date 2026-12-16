
import mlflow
import mlflow.sklearn
import pandas as pd
import pytest

from app.ml.training.experiment_tracking import log_training_run
from app.ml.training.trainer import train_classifier
from app.ml.registry.model_registry import (
    ModelRegistryError,
    get_model_version_by_alias,
    promote_model_version,
    register_model_version,
)


@pytest.fixture
def tracking_uri(tmp_path):
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


@pytest.fixture
def trained_run(tracking_uri):
    dataframe = pd.DataFrame(
        {
            "age": [
                20, 22, 24, 26, 28,
                30, 32, 34, 36, 38,
                40, 42, 44, 46, 48,
                50, 52, 54, 56, 58,
            ],
            "income": [
                20000, 22000, 24000, 26000, 28000,
                30000, 32000, 34000, 36000, 38000,
                40000, 42000, 44000, 46000, 48000,
                50000, 52000, 54000, 56000, 58000,
            ],
            "category": [
                "A", "A", "B", "B", "A",
                "B", "A", "B", "A", "B",
                "A", "B", "A", "B", "A",
                "B", "A", "B", "A", "B",
            ],
            "approved": [
                0, 0, 0, 0, 0,
                0, 0, 0, 0, 0,
                1, 1, 1, 1, 1,
                1, 1, 1, 1, 1,
            ],
        }
    )

    result = train_classifier(
        dataframe=dataframe,
        target_column="approved",
        test_size=0.2,
        random_state=42,
    )

    return log_training_run(
        result=result,
        experiment_name="registry-test-experiment",
        tracking_uri=tracking_uri,
    )


def test_register_model_creates_candidate(
    tracking_uri,
    trained_run,
):
    registered = register_model_version(
        model_uri=trained_run.model_uri,
        model_name="nexa-approval-model",
        tracking_uri=tracking_uri,
    )

    assert registered.name == "nexa-approval-model"
    assert registered.version == "1"
    assert registered.alias == "candidate"
    assert registered.status == "READY"

    candidate = get_model_version_by_alias(
        model_name="nexa-approval-model",
        alias="candidate",
        tracking_uri=tracking_uri,
    )

    assert candidate.version == "1"


def test_champion_promotion_requires_quality_gate(
    tracking_uri,
    trained_run,
):
    registered = register_model_version(
        model_uri=trained_run.model_uri,
        model_name="nexa-promotion-model",
        tracking_uri=tracking_uri,
    )

    with pytest.raises(ModelRegistryError):
        promote_model_version(
            model_name="nexa-promotion-model",
            version=registered.version,
            tracking_uri=tracking_uri,
            quality_gate_passed=False,
        )


def test_approved_model_can_become_champion(
    tracking_uri,
    trained_run,
):
    registered = register_model_version(
        model_uri=trained_run.model_uri,
        model_name="nexa-champion-model",
        tracking_uri=tracking_uri,
    )

    promote_model_version(
        model_name="nexa-champion-model",
        version=registered.version,
        tracking_uri=tracking_uri,
        quality_gate_passed=True,
    )

    champion = get_model_version_by_alias(
        model_name="nexa-champion-model",
        alias="champion",
        tracking_uri=tracking_uri,
    )

    assert champion.version == registered.version


def test_champion_alias_can_be_rolled_back(
    tracking_uri,
    trained_run,
):
    first = register_model_version(
        model_uri=trained_run.model_uri,
        model_name="nexa-rollback-model",
        tracking_uri=tracking_uri,
    )

    second = register_model_version(
        model_uri=trained_run.model_uri,
        model_name="nexa-rollback-model",
        tracking_uri=tracking_uri,
    )

    promote_model_version(
        model_name="nexa-rollback-model",
        version=second.version,
        tracking_uri=tracking_uri,
        quality_gate_passed=True,
    )

    promote_model_version(
        model_name="nexa-rollback-model",
        version=first.version,
        tracking_uri=tracking_uri,
        quality_gate_passed=True,
    )

    champion = get_model_version_by_alias(
        model_name="nexa-rollback-model",
        alias="champion",
        tracking_uri=tracking_uri,
    )

    assert champion.version == first.version


def test_invalid_model_name_is_rejected(tracking_uri):
    with pytest.raises(ModelRegistryError):
        register_model_version(
            model_uri="models:/some-model/1",
            model_name=" ",
            tracking_uri=tracking_uri,
        )


def test_missing_quality_gate_is_rejected(tracking_uri):
    with pytest.raises(ModelRegistryError):
        promote_model_version(
            model_name="nexa-model",
            version="1",
            tracking_uri=tracking_uri,
            quality_gate_passed=False,
        )




def test_invalid_alias_is_rejected(tracking_uri):
    with pytest.raises(ModelRegistryError):
        get_model_version_by_alias(
            model_name="nexa-model",
            alias="production",
            tracking_uri=tracking_uri,
        )


@pytest.mark.parametrize("version", [True, False, "0", "-1", "1.5", "abc"])
def test_invalid_model_version_is_rejected(
    tracking_uri,
    version,
):
    with pytest.raises(ModelRegistryError):
        promote_model_version(
            model_name="nexa-model",
            version=version,
            tracking_uri=tracking_uri,
            quality_gate_passed=True,
        )


def test_empty_tracking_uri_is_rejected():
    with pytest.raises(ModelRegistryError):
        get_model_version_by_alias(
            model_name="nexa-model",
            alias="champion",
            tracking_uri=" ",
        )


def test_empty_model_uri_is_rejected(tracking_uri):
    with pytest.raises(ModelRegistryError):
        register_model_version(
            model_uri=" ",
            model_name="nexa-model",
            tracking_uri=tracking_uri,
        )
