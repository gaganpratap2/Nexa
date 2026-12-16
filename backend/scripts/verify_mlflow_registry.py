
from uuid import uuid4

import pandas as pd

from app.core.config import get_settings
from app.ml.training.trainer import train_classifier
from app.ml.training.experiment_tracking import log_training_run
from app.ml.registry.model_registry import (
    register_model_version,
    promote_model_version,
    get_model_version_by_alias,
)


def main() -> None:
    tracking_uri = get_settings().MLFLOW_TRACKING_URI

    model_name = f"nexa-approval-integration-{uuid4().hex[:8]}"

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

    print("Tracking server:", tracking_uri)
    print("Model name:", model_name)

    # 1. Train the model.
    result = train_classifier(
        dataframe=dataframe,
        target_column="approved",
        test_size=0.2,
        random_state=42,
    )

    print("Training completed.")

    # 2. Log the training run to centralized MLflow.
    run = log_training_run(
        result=result,
        experiment_name="nexa-centralized-registry-verification",
        tracking_uri=tracking_uri,
    )

    print("MLflow run ID:", run.run_id)
    print("Model URI:", run.model_uri)

    # 3. Register the model.
    registered = register_model_version(
        model_uri=run.model_uri,
        model_name=model_name,
        tracking_uri=tracking_uri,
    )

    print("Registered model:", registered.name)
    print("Registered version:", registered.version)
    print("Registration status:", registered.status)
    print("Assigned alias:", registered.alias)

    assert registered.status == "READY"
    assert registered.alias == "candidate"

    candidate = get_model_version_by_alias(
        model_name=model_name,
        alias="candidate",
        tracking_uri=tracking_uri,
    )

    assert candidate.version == registered.version

    print("Candidate alias verified.")

    promote_model_version(
        model_name=model_name,
        version=registered.version,
        tracking_uri=tracking_uri,
        quality_gate_passed=True,
    )

    # 6. Verify champion alias.
    champion = get_model_version_by_alias(
        model_name=model_name,
        alias="champion",
        tracking_uri=tracking_uri,
    )

    assert champion.version == registered.version

    print("Champion alias verified.")
    print("SUCCESS: Centralized MLflow registry workflow completed.")


if __name__ == "__main__":
    main()
