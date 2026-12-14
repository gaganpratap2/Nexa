
import json

import mlflow
import mlflow.sklearn
import pandas as pd
import pytest

from mlflow.tracking import MlflowClient

from app.ml.training.experiment_tracking import (
    ExperimentTrackingError,
    log_training_run,
)
from app.ml.training.trainer import train_classifier


@pytest.fixture
def trained_result():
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

    return train_classifier(
        dataframe=dataframe,
        target_column="approved",
        test_size=0.2,
        random_state=42,
    )


def sqlite_tracking_uri(tmp_path):
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


def test_log_training_run_records_experiment(
    tmp_path,
    trained_result,
):
    tracking_uri = sqlite_tracking_uri(tmp_path)

    run = log_training_run(
        result=trained_result,
        experiment_name="nexa-test-experiment",
        parameters={
            "algorithm": "LogisticRegression",
            "random_state": 42,
            "test_size": 0.2,
        },
        dataset_version="dataset-v1",
        tracking_uri=tracking_uri,
    )

    assert run.experiment_name == "nexa-test-experiment"
    assert run.run_id
    assert run.model_uri

    client = MlflowClient(tracking_uri=tracking_uri)

    recorded_run = client.get_run(run.run_id)

    assert recorded_run.info.status == "FINISHED"

    assert recorded_run.data.params["algorithm"] == "LogisticRegression"
    assert recorded_run.data.params["dataset_version"] == "dataset-v1"
    assert recorded_run.data.params["target_column"] == "approved"

    assert "accuracy" in recorded_run.data.metrics
    assert "f1_weighted" in recorded_run.data.metrics


def test_model_artifact_can_be_loaded(
    tmp_path,
    trained_result,
):
    tracking_uri = sqlite_tracking_uri(tmp_path)

    run = log_training_run(
        result=trained_result,
        tracking_uri=tracking_uri,
        experiment_name="nexa-model-loading-test",
    )

    loaded_model = mlflow.sklearn.load_model(run.model_uri)

    assert hasattr(loaded_model, "predict")


def test_evaluation_metrics_artifact_is_saved(
    tmp_path,
    trained_result,
):
    tracking_uri = sqlite_tracking_uri(tmp_path)

    run = log_training_run(
        result=trained_result,
        tracking_uri=tracking_uri,
        experiment_name="nexa-metrics-artifact-test",
    )

    client = MlflowClient(tracking_uri=tracking_uri)

    artifact_directory = client.download_artifacts(
        run.run_id,
        "evaluation",
    )

    metrics_file = f"{artifact_directory}/evaluation_metrics.json"

    with open(metrics_file, encoding="utf-8") as file:
        saved_metrics = json.load(file)

    assert "accuracy" in saved_metrics
    assert "confusion_matrix" in saved_metrics


def test_invalid_training_result_is_rejected(tmp_path):
    with pytest.raises(ExperimentTrackingError):
        log_training_run(
            result=None,
            tracking_uri=sqlite_tracking_uri(tmp_path),
        )


def test_empty_experiment_name_is_rejected(
    tmp_path,
    trained_result,
):
    with pytest.raises(ExperimentTrackingError):
        log_training_run(
            result=trained_result,
            experiment_name=" ",
            tracking_uri=sqlite_tracking_uri(tmp_path),
        )































# import json

# import mlflow
# import mlflow.sklearn
# import pandas as pd
# import pytest
# from mlflow.tracking import MlflowClient

# from app.ml.training.experiment_tracking import (
#     ExperimentTrackingError,
#     log_training_run,
# )
# from app.ml.training.trainer import train_classifier


# @pytest.fixture
# def trained_result():
#     dataframe = pd.DataFrame(
#         {
#             "age": [
#                 20, 22, 24, 26, 28,
#                 30, 32, 34, 36, 38,
#                 40, 42, 44, 46, 48,
#                 50, 52, 54, 56, 58,
#             ],
#             "income": [
#                 20000, 22000, 24000, 26000, 28000,
#                 30000, 32000, 34000, 36000, 38000,
#                 40000, 42000, 44000, 46000, 48000,
#                 50000, 52000, 54000, 56000, 58000,
#             ],
#             "category": [
#                 "A", "A", "B", "B", "A",
#                 "B", "A", "B", "A", "B",
#                 "A", "B", "A", "B", "A",
#                 "B", "A", "B", "A", "B",
#             ],
#             "approved": [
#                 0, 0, 0, 0, 0,
#                 0, 0, 0, 0, 0,
#                 1, 1, 1, 1, 1,
#                 1, 1, 1, 1, 1,
#             ],
#         }
#     )

#     return train_classifier(
#         dataframe=dataframe,
#         target_column="approved",
#         test_size=0.2,
#         random_state=42,
#     )


# def test_log_training_run_records_experiment(
#     tmp_path,
#     trained_result,
# ):
#     # tracking_uri = (tmp_path / "mlruns").as_uri()
#     tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

#     run = log_training_run(
#         result=trained_result,
#         experiment_name="nexa-test-experiment",
#         parameters={
#             "algorithm": "LogisticRegression",
#             "random_state": 42,
#             "test_size": 0.2,
#         },
#         dataset_version="dataset-v1",
#         tracking_uri=tracking_uri,
#     )

#     assert run.experiment_name == "nexa-test-experiment"
#     assert run.run_id
#     assert run.model_uri

#     client = MlflowClient(tracking_uri=tracking_uri)
#     recorded_run = client.get_run(run.run_id)

#     assert recorded_run.info.status == "FINISHED"
#     assert recorded_run.data.params["algorithm"] == "LogisticRegression"
#     assert recorded_run.data.params["dataset_version"] == "dataset-v1"
#     assert recorded_run.data.params["target_column"] == "approved"

#     assert "accuracy" in recorded_run.data.metrics
#     # assert "f1" in recorded_run.data.metrics
#     assert "f1_weighted" in recorded_run.data.metrics


# def test_model_artifact_can_be_loaded(
#     tmp_path,
#     trained_result,
# ):
#     # tracking_uri = (tmp_path / "mlruns").as_uri()
#     tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

#     run = log_training_run(
#         result=trained_result,
#         tracking_uri=tracking_uri,
#         experiment_name="nexa-model-loading-test",
#     )

#     loaded_model = mlflow.sklearn.load_model(run.model_uri)

#     assert hasattr(loaded_model, "predict")


# def test_evaluation_metrics_artifact_is_saved(
#     tmp_path,
#     trained_result,
# ):
#     # tracking_uri = (tmp_path / "mlruns").as_uri()
#     tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

#     run = log_training_run(
#         result=trained_result,
#         tracking_uri=tracking_uri,
#         experiment_name="nexa-metrics-artifact-test",
#     )

#     client = MlflowClient(tracking_uri=tracking_uri)

#     artifact_directory = client.download_artifacts(
#         run.run_id,
#         "evaluation",
#     )

#     metrics_file = f"{artifact_directory}/evaluation_metrics.json"

#     with open(metrics_file, encoding="utf-8") as file:
#         saved_metrics = json.load(file)

#     assert "accuracy" in saved_metrics
#     assert "confusion_matrix" in saved_metrics


# def test_invalid_training_result_is_rejected(tmp_path):
#     with pytest.raises(ExperimentTrackingError):
#         log_training_run(
#             result=None,
#             tracking_uri=(tmp_path / "mlruns").as_uri(),
#         )


# def test_empty_experiment_name_is_rejected(tmp_path):
#     with pytest.raises(ExperimentTrackingError):
#         log_training_run(
#             result=None,
#             experiment_name=" ",
#             tracking_uri=(tmp_path / "mlruns").as_uri(),
#         )
