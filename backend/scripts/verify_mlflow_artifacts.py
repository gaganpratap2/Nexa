from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import mlflow
from mlflow import artifacts


TRACKING_URI = "http://localhost:5000"

def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)   

    experiment_name = f"naxa-artifact-verification-{uuid4().hex[:8]}"
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="artifact-storage-check") as run:
        run_id = run.info.run_id

        mlflow.log_param("project" , "NEXA")
        mlflow.log_param("verification" , "artifact-storage")

        mlflow.log_text(
            "NEXA MLflow artifact storage verification successful.",
            "verification.txt",
        )

        artifact_uri = run.info.artifact_uri

    print("Run ID:", run_id)
    print("Artifact URI:", artifact_uri)


    # Download the artifact through the MLflow tracking server.
    with TemporaryDirectory() as temp_dir:
        downloaded_path = artifacts.download_artifacts(
            run_id=run_id,
            artifact_path="verification.txt",
            dst_path=temp_dir,
        )

        content = Path(downloaded_path).read_text(encoding="utf-8")

        assert content == (
            "NEXA MLflow artifact storage verification successful."
        )

        print("Downloaded artifact:", downloaded_path)
        print("Artifact content:", content)

    print("SUCCESS: MLflow artifact upload and download verified.")

if __name__ == "__main__":
    main()

