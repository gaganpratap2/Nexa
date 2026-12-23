
import math
from dataclasses import dataclass
from typing import Any, Protocol

import pandas as pd

from app.ml.inference.model_loader import (
    ModelLoadError,
    ModelLoader,
)


class InferenceServiceError(Exception):
    """Raised when model inference cannot be completed."""


class InvalidPredictionInput(InferenceServiceError):
    """Raised when prediction input does not match the model contract."""


class ModelProtocol(Protocol):
    feature_names_in_: Any

    def predict(self, X: pd.DataFrame) -> Any:
        ...


@dataclass(frozen=True)
class PredictionResult:
    model_name: str
    model_alias: str
    predictions: list[Any]
    classes: list[Any] | None
    probabilities: list[list[float]] | None
    prediction_count: int


def _to_python_value(value: Any) -> Any:
    """Convert NumPy scalar values into native Python values."""
    if hasattr(value, "item"):
        return value.item()

    return value


def _validate_records(
    records: list[dict[str, Any]],
    max_batch_size: int,
) -> None:
    if not isinstance(records, list) or not records:
        raise InvalidPredictionInput(
            "At least one prediction record is required."
        )

    if len(records) > max_batch_size:
        raise InvalidPredictionInput(
            f"Batch size cannot exceed {max_batch_size}."
        )

    for index, record in enumerate(records):
        if not isinstance(record, dict) or not record:
            raise InvalidPredictionInput(
                f"Record {index} must be a non-empty object."
            )

        for feature_name, value in record.items():
            if not isinstance(feature_name, str) or not feature_name.strip():
                raise InvalidPredictionInput(
                    f"Record {index} contains an invalid feature name."
                )

            if value is None:
                continue

            if isinstance(value, bool):
                continue

            if isinstance(value, (int, float)):
                if not math.isfinite(float(value)):
                    raise InvalidPredictionInput(
                        f"Record {index} contains a non-finite value."
                    )
                continue

            if isinstance(value, str):
                continue

            raise InvalidPredictionInput(
                f"Record {index} contains an unsupported value type."
            )


class InferenceService:
    """Runs predictions using trusted, registered NEXA models."""

    def __init__(
        self,
        model_loader: ModelLoader,
        max_batch_size: int = 1000,
    ) -> None:
        if isinstance(max_batch_size, bool) or not isinstance(
            max_batch_size, int
        ) or max_batch_size < 1:
            raise ValueError(
                "max_batch_size must be a positive integer."
            )

        self.model_loader = model_loader
        self.max_batch_size = max_batch_size

    @staticmethod
    def _get_feature_names(model: Any) -> list[str]:
        feature_names = getattr(model, "feature_names_in_", None)

        if feature_names is None:
            raise InferenceServiceError(
                "The registered model does not expose its feature schema."
            )

        names = list(feature_names)

        if (
            not names
            or not all(isinstance(name, str) and name.strip() for name in names)
            or len(names) != len(set(names))
        ):
            raise InferenceServiceError(
                "The registered model has an invalid feature schema."
            )

        return names

    @staticmethod
    def _build_dataframe(
        records: list[dict[str, Any]],
        expected_features: list[str],
    ) -> pd.DataFrame:
        expected = set(expected_features)

        for index, record in enumerate(records):
            supplied = set(record.keys())

            missing = expected - supplied
            unexpected = supplied - expected

            if missing:
                raise InvalidPredictionInput(
                    f"Record {index} is missing required feature columns."
                )

            if unexpected:
                raise InvalidPredictionInput(
                    f"Record {index} contains unexpected feature columns."
                )

        # Explicit column order prevents input dictionary order
        # from changing the model's feature order.
        return pd.DataFrame(
            records,
            columns=expected_features,
        )

    @staticmethod
    def _get_classes(model: Any) -> list[Any] | None:
        classifier = getattr(model, "named_steps", {}).get("classifier")

        if classifier is None:
            classifier = model

        classes = getattr(classifier, "classes_", None)

        if classes is None:
            return None

        return [_to_python_value(value) for value in classes]

    @staticmethod
    def _get_probabilities(
        model: Any,
        dataframe: pd.DataFrame,
        classes: list[Any] | None,
    ) -> list[list[float]] | None:
        predict_proba = getattr(model, "predict_proba", None)

        if not callable(predict_proba):
            return None

        if not classes:
            raise InferenceServiceError(
                "The model exposes probabilities but has no class labels."
            )

        try:
            raw_probabilities = predict_proba(dataframe)
        except Exception as exc:
            raise InferenceServiceError(
                "Model probability prediction failed."
            ) from exc

        try:
            probabilities = [
                [float(value) for value in row]
                for row in raw_probabilities
            ]
        except (TypeError, ValueError) as exc:
            raise InferenceServiceError(
                "The model returned invalid probability values."
            ) from exc

        if len(probabilities) != len(dataframe):
            raise InferenceServiceError(
                "The model returned an unexpected probability count."
            )

        for row in probabilities:
            if len(row) != len(classes):
                raise InferenceServiceError(
                    "The model returned an unexpected number of classes."
                )

            if not all(math.isfinite(value) for value in row):
                raise InferenceServiceError(
                    "The model returned non-finite probabilities."
                )

            if any(value < 0 or value > 1 for value in row):
                raise InferenceServiceError(
                    "The model returned probabilities outside [0, 1]."
                )

            if not math.isclose(
                sum(row),
                1.0,
                rel_tol=1e-5,
                abs_tol=1e-5,
            ):
                raise InferenceServiceError(
                    "The model returned probabilities that do not sum to 1."
                )

        return probabilities

    # def predict(
    #     self,
    #     model_name: str,
    #     records: list[dict[str, Any]],
    #     alias: str = "champion",
    # ) -> PredictionResult:
    #     _validate_records(records, self.max_batch_size)

    #     try:
    #         model = self.model_loader.load_by_alias(
    #             model_name=model_name,
    #             alias=alias,
    #         )
    #     except ModelLoadError as exc:
    #         raise InferenceServiceError(
    #             "The requested registered model could not be loaded."
    #         ) from exc

    #     expected_features = self._get_feature_names(model)

    #     dataframe = self._build_dataframe(
    #         records,
    #         expected_features,
    #     )

    #     try:
    #         raw_predictions = model.predict(dataframe)
    #     except Exception as exc:
    #         raise InferenceServiceError(
    #             "Model prediction failed."
    #         ) from exc

    #     predictions = [
    #         _to_python_value(value)
    #         for value in raw_predictions
    #     ]

    #     if len(predictions) != len(records):
    #         raise InferenceServiceError(
    #             "The model returned an unexpected prediction count."
    #         )

    #     classes = self._get_classes(model)

    #     probabilities = self._get_probabilities(
    #         model,
    #         dataframe,
    #         classes,
    #     )

    #     return PredictionResult(
    #         model_name=model_name,
    #         model_alias=alias,
    #         predictions=predictions,
    #         classes=classes,
    #         probabilities=probabilities,
    #         prediction_count=len(predictions),
    #      )


    def predict(
         self,
         model_name: str,
         records: list[dict[str, Any]],
         alias: str = "champion",
    ) -> PredictionResult:
        _validate_records(records, self.max_batch_size)

        try:
            model = self.model_loader.load_by_alias(
                model_name=model_name,
                alias=alias,
            )
        except ModelLoadError as exc:
            raise InferenceServiceError(
                "The requested registered model could not be loaded."
            ) from exc

        return self._predict_loaded_model(
            model=model,
            model_name=model_name,
            model_alias=alias,
            records=records,
        )


    def predict_version(
        self,
        model_name: str,
        version: str,
        records: list[dict[str, Any]],
    ) -> PredictionResult:
        """Predict using an immutable registered model version."""
        _validate_records(records, self.max_batch_size)

        try:
            model = self.model_loader.load_version(
                model_name=model_name,
                version=version,
            )
        except ModelLoadError as exc:
            raise InferenceServiceError(
                "The requested registered model version could not be loaded."
            ) from exc

        return self._predict_loaded_model(
            model=model,
            model_name=model_name,
            model_alias=f"version:{version}",
            records=records,
        )

    def _predict_loaded_model(
        self,
        model: Any,
        model_name: str,
        model_alias: str,
        records: list[dict[str, Any]],
    ) -> PredictionResult:
        expected_features = self._get_feature_names(model)

        dataframe = self._build_dataframe(
            records,
            expected_features,
        )

        try:
            raw_predictions = model.predict(dataframe)
        except Exception as exc:
            raise InferenceServiceError(
                "Model prediction failed."
            ) from exc

        predictions = [
            _to_python_value(value)
            for value in raw_predictions
        ]

        if len(predictions) != len(records):
            raise InferenceServiceError(
                "The model returned an unexpected prediction count."
            )

        classes = self._get_classes(model)

        probabilities = self._get_probabilities(
            model,
            dataframe,
            classes,
        )

        return PredictionResult(
            model_name=model_name,
            model_alias=model_alias,
            predictions=predictions,
            classes=classes,
            probabilities=probabilities,
            prediction_count=len(predictions),
        )
