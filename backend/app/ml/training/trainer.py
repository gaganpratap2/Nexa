
import os
import tempfile

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.ml.features.engineering import (
    FeatureEngineeringError,
    prepare_features,
)


class ModelTrainingError(Exception):
    """Raised when model training cannot be completed."""


@dataclass
class ModelTrainingResult:
    pipeline: Pipeline
    metrics: dict[str, Any]
    training_samples: int
    testing_samples: int
    target_column: str
    model_type: str

    # Independent evaluation data from the held-out test partition.
    y_true: list[Any]
    y_pred: list[Any]
    y_scores: list[float] | None
    positive_label: Any | None


def _to_python_value(value: Any) -> Any:
    """Convert NumPy scalar values into native Python values."""
    if hasattr(value, "item"):
        return value.item()

    return value


def train_classifier(
    dataframe: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
    max_iter: int = 1000,
) -> ModelTrainingResult:
    """
    Train and evaluate a Logistic Regression classifier.

    Preprocessing is fitted only on the training partition.
    The test partition is reserved for final evaluation.
    """

    if not 0 < test_size < 1:
        raise ModelTrainingError(
            "test_size must be between 0 and 1."
        )

    if max_iter <= 0:
        raise ModelTrainingError("max_iter must be positive.")

    try:
        prepared = prepare_features(
            dataframe,
            target_column=target_column,
        )

        X = prepared.X
        y = prepared.y

        if y is None:
            raise ModelTrainingError(
                "A target column is required for supervised training."
            )

        class_counts = y.value_counts()

        if len(class_counts) < 2:
            raise ModelTrainingError(
                "Classification requires at least two target classes."
            )

        if (class_counts < 2).any():
            raise ModelTrainingError(
                "Each target class needs at least two samples "
                "for a stratified train/test split."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        model_pipeline = Pipeline(
            steps=[
                ("preprocessor", prepared.pipeline),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=max_iter,
                        random_state=random_state,
                    ),
                ),
            ]
        )

        # Fit preprocessing and model only on training data.
        model_pipeline.fit(X_train, y_train)

        predictions = model_pipeline.predict(X_test)

        classifier = model_pipeline.named_steps["classifier"]

        classes = [
            _to_python_value(value)
            for value in classifier.classes_
        ]

        # Binary ROC-AUC uses the probability of the positive class.
        positive_label = None
        probability_scores = None

        if len(classes) == 2:
            positive_label = classes[1]

            probabilities = model_pipeline.predict_proba(X_test)

            positive_class_index = list(classifier.classes_).index(
                positive_label
            )

            probability_scores = [
                float(value)
                for value in probabilities[:, positive_class_index]
            ]

        y_true_values = [
            _to_python_value(value)
            for value in y_test.tolist()
        ]

        y_pred_values = [
            _to_python_value(value)
            for value in predictions.tolist()
        ]

        metrics = {
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "precision_weighted": float(
                precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "recall_weighted": float(
                recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "f1_weighted": float(
                f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "confusion_matrix": confusion_matrix(
                y_test,
                predictions,
                labels=classifier.classes_,
            ).tolist(),
            "classes": classes,
        }

        return ModelTrainingResult(
            pipeline=model_pipeline,
            metrics=metrics,
            training_samples=len(X_train),
            testing_samples=len(X_test),
            target_column=target_column,
            model_type="logistic_regression",
            y_true=y_true_values,
            y_pred=y_pred_values,
            y_scores=probability_scores,
            positive_label=positive_label,
        )

    except ModelTrainingError:
        raise
    except (
        FeatureEngineeringError,
        ValueError,
        TypeError,
    ) as exc:
        raise ModelTrainingError(
            "Model training failed because the dataset or "
            "training configuration is invalid."
        ) from exc


def save_model(
    pipeline: Pipeline,
    artifact_path: str | Path,
) -> Path:
    """
    Persist the complete fitted preprocessing and model pipeline.

    Only load artifacts from trusted NEXA-controlled storage.
    Joblib uses Python serialization and must not load untrusted files.
    """

    destination = Path(artifact_path)

    if destination.suffix.lower() != ".joblib":
        raise ModelTrainingError(
            "Model artifacts must use the .joblib extension."
        )

    if not isinstance(pipeline, Pipeline):
        raise ModelTrainingError(
            "A fitted scikit-learn Pipeline is required."
        )

    temporary_path = None

    try:
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=".model-",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        joblib.dump(pipeline, temporary_path)
        os.replace(temporary_path, destination)

        return destination

    except (OSError, ValueError, TypeError) as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

        raise ModelTrainingError(
            "Unable to save the trained model."
        ) from exc
