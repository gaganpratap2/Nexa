
import joblib
import pandas as pd
import pytest

from app.ml.training.trainer import (
    ModelTrainingError,
    save_model,
    train_classifier,
)


def sample_training_data():
    return pd.DataFrame({
        "age": [
            20, 22, 24, 26, 28, 30, 32, 34,
            36, 38, 40, 42, 44, 46, 48, 50,
            52, 54, 56, 58,
        ],
        "income": [
            20000, 22000, 24000, 26000, 28000,
            30000, 32000, 34000, 36000, 38000,
            40000, 42000, 44000, 46000, 48000,
            50000, 52000, 54000, 56000, 58000,
        ],
        "city": [
            "Delhi", "Mumbai", "Delhi", "Pune",
            "Mumbai", "Delhi", "Pune", "Mumbai",
            "Delhi", "Pune", "Mumbai", "Delhi",
            "Pune", "Mumbai", "Delhi", "Pune",
            "Mumbai", "Delhi", "Pune", "Mumbai",
        ],
        "churn": [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ],
    })


@pytest.fixture
def sample_dataframe():
    return sample_training_data()


def test_train_classifier_returns_result():
    result = train_classifier(
        sample_training_data(),
        target_column="churn",
    )

    assert result.model_type == "logistic_regression"
    assert result.target_column == "churn"
    assert result.training_samples + result.testing_samples == 20
    assert result.training_samples > 0
    assert result.testing_samples > 0


def test_training_returns_evaluation_metrics():
    result = train_classifier(
        sample_training_data(),
        target_column="churn",
    )

    assert 0 <= result.metrics["accuracy"] <= 1
    assert 0 <= result.metrics["precision_weighted"] <= 1
    assert 0 <= result.metrics["recall_weighted"] <= 1
    assert 0 <= result.metrics["f1_weighted"] <= 1


def test_training_returns_confusion_matrix():
    result = train_classifier(
        sample_training_data(),
        target_column="churn",
    )

    matrix = result.metrics["confusion_matrix"]

    assert len(matrix) == 2
    assert all(len(row) == 2 for row in matrix)
    assert sum(sum(row) for row in matrix) == result.testing_samples


def test_training_is_reproducible():
    dataframe = sample_training_data()

    first = train_classifier(
        dataframe,
        target_column="churn",
        random_state=42,
    )

    second = train_classifier(
        dataframe,
        target_column="churn",
        random_state=42,
    )

    assert first.metrics == second.metrics
    assert first.training_samples == second.training_samples
    assert first.testing_samples == second.testing_samples


def test_single_target_class_rejected():
    dataframe = sample_training_data()
    dataframe["churn"] = 0

    with pytest.raises(ModelTrainingError):
        train_classifier(dataframe, target_column="churn")


def test_target_class_with_one_sample_rejected():
    dataframe = sample_training_data()
    dataframe["churn"] = [0] * 19 + [1]

    with pytest.raises(ModelTrainingError):
        train_classifier(dataframe, target_column="churn")


def test_missing_target_rejected():
    with pytest.raises(ModelTrainingError):
        train_classifier(
            sample_training_data(),
            target_column="unknown",
        )


def test_invalid_test_size_rejected():
    with pytest.raises(ModelTrainingError):
        train_classifier(
            sample_training_data(),
            target_column="churn",
            test_size=1.5,
        )


def test_model_persistence(tmp_path):
    result = train_classifier(
        sample_training_data(),
        target_column="churn",
    )

    artifact = save_model(
        result.pipeline,
        tmp_path / "customer_model.joblib",
    )

    assert artifact.exists()

    loaded_pipeline = joblib.load(artifact)

    predictions = loaded_pipeline.predict(
        sample_training_data().drop(columns=["churn"])
    )

    assert len(predictions) == 20


def test_invalid_artifact_extension_rejected(tmp_path):
    result = train_classifier(
        sample_training_data(),
        target_column="churn",
    )

    with pytest.raises(ModelTrainingError):
        save_model(
            result.pipeline,
            tmp_path / "model.pkl",
        )





def test_training_result_contains_actual_test_labels(sample_dataframe):
    result = train_classifier(
        dataframe=sample_dataframe,
        target_column="churn",
        test_size=0.2,
        random_state=42,
    )

    assert len(result.y_true) == result.testing_samples
    assert len(result.y_pred) == result.testing_samples
    assert set(result.y_true).issubset(set(sample_dataframe["churn"]))


def test_binary_training_returns_probability_scores(sample_dataframe):
    result = train_classifier(
        dataframe=sample_dataframe,
        target_column="churn",
    )

    assert result.y_scores is not None
    assert len(result.y_scores) == result.testing_samples
    assert all(0.0 <= score <= 1.0 for score in result.y_scores)
    assert result.positive_label is not None


def test_training_predictions_match_pipeline(sample_dataframe):
    result = train_classifier(
        dataframe=sample_dataframe,
        target_column="churn",
    )

    assert result.metrics["accuracy"] == pytest.approx(
        sum(
            actual == predicted
            for actual, predicted in zip(
                result.y_true,
                result.y_pred,
            )
        ) / result.testing_samples
    )
