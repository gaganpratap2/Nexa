
import numpy as np
import pytest

from app.ml.evaluation.evaluator import (
    EvaluationReport,
    ModelEvaluationError,
    evaluate_predictions,
)
from app.ml.evaluation.quality_gates import (
    QualityGateError,
    QualityThresholds,
    evaluate_quality_gate,
)


def test_evaluate_predictions_returns_expected_metrics():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]

    report = evaluate_predictions(y_true, y_pred)

    assert report.metrics["accuracy"] == pytest.approx(0.75)
    assert report.metrics["precision"] == pytest.approx(0.8333333)
    assert report.metrics["recall"] == pytest.approx(0.75)
    assert report.metrics["f1"] == pytest.approx(0.7333333)
    assert report.metrics["balanced_accuracy"] == pytest.approx(0.75)

    assert report.confusion_matrix == [
        [1, 1],
        [0, 2],
    ]


def test_per_class_metrics_are_available():
    report = evaluate_predictions(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
    )

    assert "0" in report.per_class_metrics
    assert "1" in report.per_class_metrics
    assert report.per_class_metrics["1"]["recall"] == pytest.approx(1.0)


def test_binary_roc_auc_is_calculated():
    report = evaluate_predictions(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 0, 1, 1],
        y_scores=[0.1, 0.3, 0.7, 0.9],
        positive_label=1,
    )

    assert report.metrics["roc_auc"] == pytest.approx(1.0)


def test_roc_auc_uses_explicit_positive_label():
    report = evaluate_predictions(
        y_true=[1, 1, 0, 0],
        y_pred=[1, 1, 0, 0],
        y_scores=[0.9, 0.8, 0.2, 0.1],
        positive_label=1,
    )

    assert report.metrics["roc_auc"] == pytest.approx(1.0)


def test_multiclass_evaluation_does_not_calculate_roc_auc():
    report = evaluate_predictions(
        y_true=[0, 1, 2, 0, 1, 2],
        y_pred=[0, 1, 1, 0, 2, 2],
        y_scores=[0.9, 0.8, 0.7, 0.9, 0.6, 0.8],
    )

    assert "roc_auc" not in report.metrics
    assert len(report.per_class_metrics) == 3


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([], []),
        ([0, 1], [0]),
        ([[0], [1]], [[0], [1]]),
        ([0, None], [0, 1]),
        ([0, np.nan], [0, 1]),
    ],
)
def test_invalid_evaluation_inputs_are_rejected(y_true, y_pred):
    with pytest.raises(ModelEvaluationError):
        evaluate_predictions(y_true, y_pred)


def test_invalid_probability_scores_are_rejected():
    with pytest.raises(ModelEvaluationError):
        evaluate_predictions(
            y_true=[0, 0, 1, 1],
            y_pred=[0, 0, 1, 1],
            y_scores=[0.1, 0.2, 1.5, 0.9],
        )


def test_quality_gate_passes_when_all_thresholds_are_met():
    report = evaluate_predictions(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 0, 1, 1],
    )

    result = evaluate_quality_gate(
        report,
        QualityThresholds(
            min_accuracy=0.90,
            min_f1=0.90,
            min_recall=0.90,
            min_balanced_accuracy=0.90,
        ),
    )

    assert result.passed is True
    assert all(result.checks.values())
    assert result.failures == ()


def test_quality_gate_fails_when_threshold_is_not_met():
    report = evaluate_predictions(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
    )

    result = evaluate_quality_gate(
        report,
        QualityThresholds(
            min_accuracy=0.90,
            min_f1=0.90,
            min_recall=0.90,
            min_balanced_accuracy=0.90,
        ),
    )

    assert result.passed is False
    assert result.failures


def test_quality_gate_rejects_invalid_threshold():
    report = evaluate_predictions(
        y_true=[0, 1],
        y_pred=[0, 1],
    )

    with pytest.raises(QualityGateError):
        evaluate_quality_gate(
            report,
            QualityThresholds(min_accuracy=1.5),
        )


def test_quality_gate_rejects_missing_metrics():
    report = EvaluationReport(
        metrics={"accuracy": 0.99},
        per_class_metrics={},
        confusion_matrix=[[1]],
        class_labels=["0"],
    )

    result = evaluate_quality_gate(report)

    assert result.passed is False
    assert any("f1" in failure for failure in result.failures)
