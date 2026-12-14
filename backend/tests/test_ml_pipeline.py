
import pandas as pd
import pytest

from app.ml.evaluation.quality_gates import QualityThresholds
from app.ml.training.pipeline import (
    MLPipelineError,
    run_classification_pipeline,
)


@pytest.fixture
def csv_dataset(tmp_path):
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

    path = tmp_path / "approvals.csv"
    dataframe.to_csv(path, index=False)

    return path


@pytest.fixture
def tracking_uri(tmp_path):
    database_path = (tmp_path / "mlflow.db").as_posix()
    return f"sqlite:///{database_path}"


def test_pipeline_trains_tracks_and_promotes(
    csv_dataset,
    tracking_uri,
    tmp_path,
):
    result = run_classification_pipeline(
        source_path=csv_dataset,
        storage_dir=tmp_path / "datasets",
        dataset_name="approval-data",
        target_column="approved",
        tracking_uri=tracking_uri,
        registered_model_name="nexa-approval-integration-test",
        experiment_name="nexa-pipeline-integration-test",
        thresholds=QualityThresholds(
            min_accuracy=0.50,
            min_f1=0.50,
            min_recall=0.50,
            min_balanced_accuracy=0.50,
        ),
    )

    assert result.dataset_version
    assert result.experiment_run.run_id
    assert result.quality_gate.passed is True
    assert result.registered_model is not None
    assert result.promoted is True



def test_pipeline_does_not_promote_failed_model(
    tracking_uri,
    tmp_path,
):
    path = tmp_path / "poor_dataset.csv"

    pd.DataFrame(
        {
            "feature": [1] * 20,
            "category": ["A"] * 20,
            "approved": [0] * 10 + [1] * 10,
        }
    ).to_csv(path, index=False)

    result = run_classification_pipeline(
        source_path=path,
        storage_dir=tmp_path / "datasets",
        dataset_name="rejected-approval-data",
        target_column="approved",
        tracking_uri=tracking_uri,
        registered_model_name="nexa-rejected-integration-test",
        experiment_name="nexa-rejected-pipeline-test",
        thresholds=QualityThresholds(
            min_accuracy=0.90,
            min_f1=0.90,
            min_recall=0.90,
            min_balanced_accuracy=0.90,
        ),
    )

    assert result.quality_gate.passed is False
    assert result.registered_model is None
    assert result.promoted is False
    assert result.experiment_run.run_id



def test_pipeline_rejects_invalid_dataset(
    tmp_path,
    tracking_uri,
):
    path = tmp_path / "invalid.csv"
    pd.DataFrame(
        {
            "feature": [1, 2, 3],
        }
    ).to_csv(path, index=False)

    with pytest.raises(MLPipelineError):
        run_classification_pipeline(
            source_path=path,
            storage_dir=tmp_path / "datasets",
            dataset_name="invalid-data",
            target_column="missing_target",
            tracking_uri=tracking_uri,
            registered_model_name="nexa-invalid-test",
        )
