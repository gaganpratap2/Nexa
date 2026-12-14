
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


class ModelRegistryError(Exception):
    """Raised when a model registry operation fails."""


@dataclass(frozen=True)
class RegisteredModelVersion:
    name: str
    version: str
    run_id: str | None
    status: str
    alias: str


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ModelRegistryError(
            "Registered model name must be a non-empty string."
        )


def register_model_version(
    model_uri: str,
    model_name: str,
    tracking_uri: str,
) -> RegisteredModelVersion:
    """
    Register a previously logged MLflow model as a new version.

    Every registration creates a new version. The new version receives
    the candidate alias, but is not automatically promoted to champion.
    """
    _validate_name(model_name)

    if not isinstance(model_uri, str) or not model_uri.strip():
        raise ModelRegistryError("Model URI must be a non-empty string.")

    if not isinstance(tracking_uri, str) or not tracking_uri.strip():
        raise ModelRegistryError("Tracking URI must be a non-empty string.")

    try:
        client = MlflowClient(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
        )

        # Create the registered model if it does not exist.
        try:
            client.create_registered_model(model_name)
        except MlflowException:
            # An existing registered model is expected when adding
            # subsequent versions. Verify that it really exists.
            try:
                client.get_registered_model(model_name)
            except MlflowException as exc:
                raise ModelRegistryError(
                    "Could not create or retrieve the registered model."
                ) from exc

        registered_version = mlflow.register_model(
            model_uri=model_uri,
            name=model_name,
            await_registration_for=300,
        )

        client.set_registered_model_alias(
            name=model_name,
            alias="candidate",
            version=registered_version.version,
        )

        return RegisteredModelVersion(
            name=registered_version.name,
            version=str(registered_version.version),
            run_id=registered_version.run_id,
            status=registered_version.status,
            alias="candidate",
        )

    except ModelRegistryError:
        raise
    except Exception as exc:
        raise ModelRegistryError(
            "Failed to register the model version."
        ) from exc


def promote_model_version(
    model_name: str,
    version: str,
    tracking_uri: str,
    quality_gate_passed: bool,
) -> None:
    """
    Promote a model version to the champion alias.

    Promotion is deliberately blocked unless the caller confirms that
    the model has passed the evaluation quality gate.
    """
    _validate_name(model_name)

    if isinstance(version, int) and not isinstance(version, bool):
        version = str(version)

    if (
        not isinstance(version, str)
        or not version.isdigit()
        or int(version) <= 0
    ):
        raise ModelRegistryError(
        "Model version must be a positive numeric string."
    )

    if not isinstance(tracking_uri, str) or not tracking_uri.strip():
        raise ModelRegistryError("Tracking URI must be a non-empty string.")

    if quality_gate_passed is not True:
        raise ModelRegistryError(
            "Model cannot become champion before passing the quality gate."
        )

    try:
        client = MlflowClient(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
        )

        # Verify the requested version exists before changing the alias.
        client.get_model_version(model_name, version)

        client.set_registered_model_alias(
            name=model_name,
            alias="champion",
            version=version,
        )

    except ModelRegistryError:
        raise
    except Exception as exc:
        raise ModelRegistryError(
            "Failed to promote the model version."
        ) from exc


def get_model_version_by_alias(
    model_name: str,
    alias: str,
    tracking_uri: str,
) -> RegisteredModelVersion:
    """Resolve an alias such as candidate or champion to a model version."""
    _validate_name(model_name)

    if not isinstance(alias, str) or not alias.strip():
        raise ModelRegistryError("Alias must be a non-empty string.")

    try:
        client = MlflowClient(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
        )

        model_version = client.get_model_version_by_alias(
            model_name,
            alias,
        )

        return RegisteredModelVersion(
            name=model_version.name,
            version=str(model_version.version),
            run_id=model_version.run_id,
            status=model_version.status,
            alias=alias,
        )

    except Exception as exc:
        raise ModelRegistryError(
            "Could not resolve the requested model alias."
        ) from exc
