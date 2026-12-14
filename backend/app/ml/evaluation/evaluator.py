
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


class ModelEvaluationError(Exception):
    """Raised when model evaluation cannot be completed."""


@dataclass(frozen=True)
class EvaluationReport:
    metrics: dict[str, float]
    per_class_metrics: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    class_labels: list[str]


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    y_scores: Any | None = None,
    positive_label: Any | None = None,
) -> EvaluationReport:
    """
    Evaluate predictions against held-out ground-truth labels.

    y_scores:
        Optional probability scores for the positive class.
        Required for binary ROC-AUC calculation.
    """
    try:
        actual = np.asarray(y_true)
        predicted = np.asarray(y_pred)

        if actual.ndim != 1 or predicted.ndim != 1:
            raise ModelEvaluationError(
                "y_true and y_pred must be one-dimensional."
            )

        if len(actual) == 0:
            raise ModelEvaluationError("Evaluation data cannot be empty.")

        if len(actual) != len(predicted):
            raise ModelEvaluationError(
                "y_true and y_pred must have the same length."
            )

        if pd_is_missing(actual).any() or pd_is_missing(predicted).any():
            raise ModelEvaluationError(
                "Evaluation labels cannot contain missing values."
            )

        labels = np.unique(np.concatenate([actual, predicted]))

        precision, recall, f1, _ = precision_recall_fscore_support(
            actual,
            predicted,
            labels=labels,
            average=None,
            zero_division=0,
        )

        per_class = {
            str(label): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index, label in enumerate(labels)
        }

        weighted_precision, weighted_recall, weighted_f1, _ = (
            precision_recall_fscore_support(
                actual,
                predicted,
                average="weighted",
                zero_division=0,
            )
        )

        metrics = {
            "accuracy": float(accuracy_score(actual, predicted)),
            "precision": float(weighted_precision),
            "recall": float(weighted_recall),
            "f1": float(weighted_f1),
            "balanced_accuracy": float(
                balanced_accuracy_score(actual, predicted)
            ),
        }

        # ROC-AUC is meaningful here only for binary classification.
        actual_classes = np.unique(actual)

        if y_scores is not None and len(actual_classes) == 2:
            if positive_label is None:
                positive_label = actual_classes[1]

            if positive_label not in actual_classes:
                raise ModelEvaluationError(
                    "positive_label must exist in y_true."
                )

            scores = np.asarray(y_scores, dtype=float)

            if scores.ndim != 1 or len(scores) != len(actual):
                raise ModelEvaluationError(
                    "Binary y_scores must be a one-dimensional array "
                    "with one score per observation."
                )

            if not np.isfinite(scores).all():
                raise ModelEvaluationError(
                    "y_scores must contain only finite values."
                )

            if ((scores < 0) | (scores > 1)).any():
                raise ModelEvaluationError(
                    "Probability scores must be between 0 and 1."
                )

            binary_actual = (actual == positive_label).astype(int)

            metrics["roc_auc"] = float(
                roc_auc_score(binary_actual, scores)
            )

        matrix = confusion_matrix(actual, predicted, labels=labels)

        return EvaluationReport(
            metrics=metrics,
            per_class_metrics=per_class,
            confusion_matrix=matrix.tolist(),
            class_labels=[str(label) for label in labels],
        )

    except ModelEvaluationError:
        raise
    except (TypeError, ValueError) as exc:
        raise ModelEvaluationError(
            "Could not evaluate the supplied predictions."
        ) from exc


def pd_is_missing(values: np.ndarray) -> np.ndarray:
    """Check missing labels without requiring pandas."""
    try:
        return np.asarray(
            [
                value is None
                or (
                    isinstance(value, (float, np.floating))
                    and np.isnan(value)
                )
                for value in values
            ],
            dtype=bool,
        )
    except (TypeError, ValueError) as exc:
        raise ModelEvaluationError(
            "Could not validate missing evaluation labels."
        ) from exc
