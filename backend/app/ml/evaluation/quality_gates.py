
from dataclasses import dataclass

from app.ml.evaluation.evaluator import EvaluationReport


class QualityGateError(Exception):
    """Raised when quality-gate configuration is invalid."""


@dataclass(frozen=True)
class QualityThresholds:
    min_accuracy: float = 0.80
    min_f1: float = 0.75
    min_recall: float = 0.70
    min_balanced_accuracy: float = 0.70


@dataclass(frozen=True)
class QualityGateResult:
    passed: bool
    checks: dict[str, bool]
    failures: tuple[str, ...]


def evaluate_quality_gate(
    report: EvaluationReport,
    thresholds: QualityThresholds | None = None,
) -> QualityGateResult:
    """
    Evaluate whether a model meets all configured minimum thresholds.

    All configured metrics are mandatory. Missing metrics fail closed.
    """
    if not isinstance(report, EvaluationReport):
        raise QualityGateError(
            "report must be an EvaluationReport."
        )

    if thresholds is None:
        thresholds = QualityThresholds()

    if not isinstance(thresholds, QualityThresholds):
        raise QualityGateError(
            "thresholds must be a QualityThresholds instance."
        )

    threshold_values = {
        "accuracy": thresholds.min_accuracy,
        "f1": thresholds.min_f1,
        "recall": thresholds.min_recall,
        "balanced_accuracy": thresholds.min_balanced_accuracy,
    }

    for metric_name, threshold in threshold_values.items():
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not 0.0 <= threshold <= 1.0
        ):
            raise QualityGateError(
                f"Invalid threshold for {metric_name}."
            )

    checks: dict[str, bool] = {}
    failures: list[str] = []

    for metric_name, minimum in threshold_values.items():
        metric_value = report.metrics.get(metric_name)

        if (
            isinstance(metric_value, bool)
            or not isinstance(metric_value, (int, float))
            or not 0.0 <= metric_value <= 1.0
        ):
            checks[metric_name] = False
            failures.append(f"Missing or invalid metric: {metric_name}")
            continue

        passed = metric_value >= minimum
        checks[metric_name] = passed

        if not passed:
            failures.append(
                f"{metric_name}={metric_value:.4f} "
                f"is below minimum {minimum:.4f}"
            )

    return QualityGateResult(
        passed=not failures,
        checks=checks,
        failures=tuple(failures),
    )
