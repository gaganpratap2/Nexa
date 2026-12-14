
import pandas as pd
import pytest

from app.ml.evaluation.pipeline_evaluation import (
    evaluate_training_result,
)
from app.ml.evaluation.quality_gates import (
    QualityThresholds,
    evaluate_quality_gate,
)
from app.ml.training.trainer import train_classifier


def test_training_evaluation_and_quality_gate():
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

    training_result = train_classifier(
        dataframe=dataframe,
        target_column="approved",
        random_state=42,
    )

    report = evaluate_training_result(training_result)

    assert report.metrics["accuracy"] == pytest.approx(
        training_result.metrics["accuracy"]
    )

    assert "balanced_accuracy" in report.metrics
    assert "roc_auc" in report.metrics

    gate = evaluate_quality_gate(
        report,
        QualityThresholds(
            min_accuracy=0.50,
            min_f1=0.50,
            min_recall=0.50,
            min_balanced_accuracy=0.50,
        ),
    )

    assert gate.passed is True
