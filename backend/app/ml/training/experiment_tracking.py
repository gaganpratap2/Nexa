
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn

from app.ml.training.trainer import ModelTrainingResult


class ExperimentTrackingError(Exception):
    """Raised when an MLflow experiment cannot be recorded."""


@dataclass(frozen=True)
class ExperimentRun:
    experiment_name: str
    run_id: str
    model_uri: str


def _serialize_parameter(value: Any) -> str:
    """Convert a parameter into a stable MLflow-compatible string."""
    if isinstance(value, (str, int, float, bool)):
        return str(value)

    return json.dumps(value, sort_keys=True, default=str)


def _validate_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Keep only finite numeric metrics for MLflow metric logging."""
    numeric_metrics: dict[str, float] = {}

    for name, value in metrics.items():
        if isinstance(value, bool):
            continue

        if isinstance(value, (int, float)):
            numeric_value = float(value)

            if math.isfinite(numeric_value):
                numeric_metrics[name] = numeric_value

    return numeric_metrics



def log_training_run(
    result: ModelTrainingResult,
    experiment_name: str = "nexa-classification",
    parameters: dict[str, Any] | None = None,
    dataset_version: str | None = None,
    tracking_uri: str | None = None,
) -> ExperimentRun:
    """
    Record a completed training result in MLflow.
    Raw dataset rows and sensitive user information must never be passed as parameters or artifacts.
    """
    if not isinstance(result, ModelTrainingResult):
        raise ExperimentTrackingError(
            "result must be a ModelTrainingResult."
        )

    if not isinstance(experiment_name, str) or not experiment_name.strip():
        raise ExperimentTrackingError(
            "Experiment name must be a non-empty string."
        )

    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)

    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)

        if experiment is None:
            experiment_id = mlflow.create_experiment(experiment_name)
        else:
            experiment_id = experiment.experiment_id

        run_parameters: dict[str, Any] = {
            "model_type": result.model_type,
            "target_column": result.target_column,
            "training_samples": result.training_samples,
            "testing_samples": result.testing_samples,
        }

        if parameters:
            run_parameters.update(parameters)

        if dataset_version is not None:
            run_parameters["dataset_version"] = dataset_version

        serialized_parameters = {
            str(key): _serialize_parameter(value)
            for key, value in run_parameters.items()
        }

        numeric_metrics = _validate_metrics(result.metrics)

        with mlflow.start_run(experiment_id=experiment_id) as active_run:

            mlflow.log_params(serialized_parameters)

            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)

            with tempfile.TemporaryDirectory() as temporary_directory:
                metrics_path = (
                    Path(temporary_directory) / "evaluation_metrics.json"
                )

                metrics_path.write_text(
                    json.dumps(result.metrics, indent=2, default=str),
                    encoding="utf-8",
                )

                mlflow.log_artifact(
                    str(metrics_path),
                    artifact_path="evaluation",
                )

            # Explicitly use cloudpickle instead of skops.
            model_info = mlflow.sklearn.log_model(
                sk_model=result.pipeline,
                name="trained_model",
                serialization_format=(
                    mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE
                ),
            )

            return ExperimentRun(
                experiment_name=experiment_name,
                run_id=active_run.info.run_id,
                model_uri=model_info.model_uri,
            )

    except ExperimentTrackingError:
        raise

    except Exception as exc:
        raise ExperimentTrackingError(
            "Failed to record the training run in MLflow."
        ) from exc
