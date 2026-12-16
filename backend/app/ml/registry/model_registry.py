
import re
from dataclasses import dataclass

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


_ALLOWED_ALIASES = {"candidate", "champion"}
_ALIAS_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,63}$")


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ModelRegistryError(
            "Registered model name must be a non-empty string."
        )


def _validate_tracking_uri(tracking_uri: str) -> None:
    if not isinstance(tracking_uri, str) or not tracking_uri.strip():
        raise ModelRegistryError(
            "Tracking URI must be a non-empty string."
        )


def _validate_alias(alias: str) -> None:
    if (
        not isinstance(alias, str)
        or not _ALIAS_PATTERN.fullmatch(alias)
    ):
        raise ModelRegistryError("Invalid model alias.")

    if alias not in _ALLOWED_ALIASES:
        raise ModelRegistryError(
            "Only candidate and champion aliases are supported."
        )


def _validate_version(version: str | int) -> str:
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

    return version


def _get_client(tracking_uri: str) -> MlflowClient:
    _validate_tracking_uri(tracking_uri)

    return MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )


def _get_or_create_registered_model(
    client: MlflowClient,
    model_name: str,
) -> None:
    try:
        client.get_registered_model(model_name)
        return
    except MlflowException:
        pass

    try:
        client.create_registered_model(model_name)
    except MlflowException:
        # Another worker may have created the model concurrently.
        # Confirm that it now exists before treating this as success.
        try:
            client.get_registered_model(model_name)
        except MlflowException as exc:
            raise ModelRegistryError(
                "Could not create or retrieve the registered model."
            ) from exc


def register_model_version(
    model_uri: str,
    model_name: str,
    tracking_uri: str,
) -> RegisteredModelVersion:
    """
    Register a logged MLflow model as a new model version.

    The new version receives the candidate alias only after MLflow
    confirms that registration has completed successfully.
    It is never automatically promoted to champion.
    """
    _validate_name(model_name)
    _validate_tracking_uri(tracking_uri)

    if not isinstance(model_uri, str) or not model_uri.strip():
        raise ModelRegistryError(
            "Model URI must be a non-empty string."
        )

    try:
        client = _get_client(tracking_uri)

        _get_or_create_registered_model(client, model_name)

        # registered_version = client.create_model_version(
        #     name=model_name,
        #     source=model_uri,
        #     await_creation_for=300,
        # )

        if model_uri.startswith("models:/m-"):
            model_id = model_uri.split("models:/", 1)[1]

            registered_version = client.create_model_version(
            name=model_name,
            source=model_uri,
            model_id=model_id,
            await_creation_for=300,
        )
        else:
            registered_version = client.create_model_version(
            name=model_name,
            source=model_uri,
            await_creation_for=300,
        )

        if registered_version.status != "READY":
            raise ModelRegistryError(
                "Model registration did not reach READY status."
            )

        client.set_registered_model_alias(
            name=model_name,
            alias="candidate",
            version=str(registered_version.version),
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
    version: str | int,
    tracking_uri: str,
    quality_gate_passed: bool,
) -> None:
    """
    Promote a READY model version to the champion alias.

    Promotion is blocked unless the quality gate explicitly passes.
    The quality gate itself must be enforced by the training pipeline.
    """
    _validate_name(model_name)
    _validate_tracking_uri(tracking_uri)

    version = _validate_version(version)

    if quality_gate_passed is not True:
        raise ModelRegistryError(
            "Model cannot become champion before passing the quality gate."
        )

    try:
        client = _get_client(tracking_uri)

        model_version = client.get_model_version(
            name=model_name,
            version=version,
        )

        if model_version.status != "READY":
            raise ModelRegistryError(
                "Only READY model versions can become champion."
            )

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
    """Resolve candidate or champion to its registered model version."""
    _validate_name(model_name)
    _validate_alias(alias)
    _validate_tracking_uri(tracking_uri)

    try:
        client = _get_client(tracking_uri)

        model_version = client.get_model_version_by_alias(
            name=model_name,
            alias=alias,
        )

        return RegisteredModelVersion(
            name=model_version.name,
            version=str(model_version.version),
            run_id=model_version.run_id,
            status=model_version.status,
            alias=alias,
        )

    except ModelRegistryError:
        raise
    except Exception as exc:
        raise ModelRegistryError(
            "Could not resolve the requested model alias."
        ) from exc
