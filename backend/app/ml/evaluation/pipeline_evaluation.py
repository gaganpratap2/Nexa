
from app.ml.evaluation.evaluator import (
    EvaluationReport,
    ModelEvaluationError,
    evaluate_predictions,
)
from app.ml.training.trainer import (
    ModelTrainingResult,
)


def evaluate_training_result(
    result: ModelTrainingResult,
) -> EvaluationReport:
    """
    Independently evaluate the held-out predictions produced by training.
    """
    if not isinstance(result, ModelTrainingResult):
        raise ModelEvaluationError(
            "A valid ModelTrainingResult is required."
        )

    return evaluate_predictions(
        y_true=result.y_true,
        y_pred=result.y_pred,
        y_scores=result.y_scores,
        positive_label=result.positive_label,
    )
