
from unittest.mock import patch

from app.tasks.ml_tasks import evaluate_ml_retraining_policies_task


def test_evaluate_ml_retraining_policies_task():
    expected = {
        "evaluated": 5,
        "triggered": 2,
        "skipped": 3,
        "errors": 0,
    }

    with patch(
        "app.tasks.ml_tasks.evaluate_ml_retraining_policies",
        return_value=expected,
    ) as evaluator:
        result = evaluate_ml_retraining_policies_task()

    evaluator.assert_called_once_with(batch_size=100)
    assert result == expected


def test_retraining_evaluator_task_name():
    assert (
        evaluate_ml_retraining_policies_task.name
        == "nexa.evaluate_ml_retraining_policies"
    )
