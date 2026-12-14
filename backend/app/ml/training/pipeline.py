from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.ml.datasets.ingestion import (
    DatasetIngestionError,
    load_dataset,
)
from app.ml.datasets.validation import (
    validate_dataset,
)
from app.ml.datasets.versioning import (
    DatasetVersioningError,
    version_dataset,
)
from app.ml.evaluation.pipeline_evaluation import (
    evaluate_training_result,
)
from app.ml.evaluation.quality_gates import (
    QualityGateResult,
    QualityThresholds,
    evaluate_quality_gate,
)
from app.ml.registry.model_registry import (
    RegisteredModelVersion,
    promote_model_version,
    register_model_version,
)
from app.ml.training.experiment_tracking import (
    ExperimentRun,
    log_training_run,
)
from app.ml.training.trainer import (
    ModelTrainingError,
    ModelTrainingResult,
    train_classifier,
)


class MLPipelineError(Exception):
    """Raised when the end-to-end ML pipeline cannot complete."""


@dataclass(frozen=True)
class MLPipelineResult:
    dataset_version: str
    training_result: ModelTrainingResult
    evaluation_report: Any
    quality_gate: QualityGateResult
    experiment_run: ExperimentRun
    registered_model: RegisteredModelVersion | None
    promoted: bool


def run_classification_pipeline(
    source_path: str | Path,
    storage_dir: str | Path,
    dataset_name: str,
    target_column: str,
    tracking_uri: str,
    registered_model_name: str,
    experiment_name: str = "nexa-classification",
    test_size: float = 0.2,
    random_state: int = 42,
    max_iter: int = 1000,
    thresholds: QualityThresholds | None = None,
    required_columns: list[str] | None = None,
    max_missing_fraction: float = 0.5,
    reject_duplicates: bool = False,
) -> MLPipelineResult:
    """
    Execute the local NEXA classification workflow.

    The caller is responsible for authorizing access to the source
    dataset and selecting an organization-scoped storage directory.
    This function is not a public API authorization boundary.
    """

    try:
        dataframe = load_dataset(source_path)

        validation = validate_dataset(
            dataframe=dataframe,
            target_column=target_column,
            required_columns=required_columns,
            max_missing_fraction=max_missing_fraction,
            reject_duplicates=reject_duplicates,
        )

        if not validation.is_valid:
            raise MLPipelineError(
                "Dataset validation failed: "
                + "; ".join(validation.errors)
            )

        dataset = version_dataset(
            source_path=source_path,
            storage_dir=storage_dir,
            dataset_name=dataset_name,
        )

        training_result = train_classifier(
            dataframe=dataframe,
            target_column=target_column,
            test_size=test_size,
            random_state=random_state,
            max_iter=max_iter,
        )

        evaluation_report = evaluate_training_result(
            training_result
        )

        quality_gate = evaluate_quality_gate(
            report=evaluation_report,
            thresholds=thresholds,
        )

        experiment_run = log_training_run(
            result=training_result,
            experiment_name=experiment_name,
            parameters={
                "algorithm": "LogisticRegression",
                "test_size": test_size,
                "random_state": random_state,
                "max_iter": max_iter,
                "dataset_name": dataset_name,
                "evaluation_accuracy": evaluation_report.metrics[
                    "accuracy"
                ],
                "evaluation_f1": evaluation_report.metrics["f1"],
                "quality_gate_passed": quality_gate.passed,
            },
            dataset_version=dataset.version_id,
            tracking_uri=tracking_uri,
        )

        # Register and promote only after passing every quality check.
        registered_model = None
        promoted = False

        if quality_gate.passed:
            registered_model = register_model_version(
                model_uri=experiment_run.model_uri,
                model_name=registered_model_name,
                tracking_uri=tracking_uri,
            )

            promote_model_version(
                model_name=registered_model_name,
                version=registered_model.version,
                tracking_uri=tracking_uri,
                quality_gate_passed=quality_gate.passed,
            )

            promoted = True

        return MLPipelineResult(
            dataset_version=dataset.version_id,
            training_result=training_result,
            evaluation_report=evaluation_report,
            quality_gate=quality_gate,
            experiment_run=experiment_run,
            registered_model=registered_model,
            promoted=promoted,
        )

    except MLPipelineError:
        raise
    except (
        DatasetIngestionError,
        DatasetVersioningError,
        ModelTrainingError,
    ) as exc:
        raise MLPipelineError(
            "The NEXA ML pipeline could not process the dataset."
        ) from exc
    except Exception as exc:
        raise MLPipelineError(
            "The NEXA ML pipeline failed during execution."
        ) from exc
