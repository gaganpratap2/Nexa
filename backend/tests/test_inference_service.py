
import numpy as np
import pytest

from app.ml.inference.inference_service import (
    InferenceService,
    InferenceServiceError,
    InvalidPredictionInput,
)


class FakeClassifier:
    classes_ = np.array(["approved", "rejected"])


class FakePipeline:
    feature_names_in_ = np.array(["age", "income", "country"])
    named_steps = {"classifier": FakeClassifier()}

    def predict(self, dataframe):
        assert list(dataframe.columns) == [
            "age",
            "income",
            "country",
        ]
        return np.array(["approved"] * len(dataframe))

    def predict_proba(self, dataframe):
        return np.array(
            [[0.8, 0.2] for _ in range(len(dataframe))]
        )



class FakeModelLoader:
    def __init__(self, model=None):
        self.model = model or FakePipeline()
        self.calls = []
        self.version_calls = []

    def load_by_alias(self, model_name, alias):
        self.calls.append((model_name, alias))
        return self.model

    def load_version(self, model_name, version):
        self.version_calls.append((model_name, version))
        return self.model



def make_service(model=None, max_batch_size=1000):
    loader = FakeModelLoader(model)
    return InferenceService(
        model_loader=loader,
        max_batch_size=max_batch_size,
    ), loader


def valid_record():
    return {
        "age": 30,
        "income": 50000.0,
        "country": "India",
    }


def test_predict_returns_predictions_and_probabilities():
    service, loader = make_service()

    result = service.predict(
        model_name="nexa-classifier",
        records=[valid_record()],
    )

    assert result.model_name == "nexa-classifier"
    assert result.model_alias == "champion"
    assert result.predictions == ["approved"]
    assert result.classes == ["approved", "rejected"]
    assert result.probabilities == [[0.8, 0.2]]
    assert result.prediction_count == 1
    assert loader.calls == [
        ("nexa-classifier", "champion")
    ]


def test_predict_supports_multiple_records():
    service, _ = make_service()

    result = service.predict(
        model_name="nexa-classifier",
        records=[valid_record(), valid_record()],
    )

    assert result.prediction_count == 2
    assert len(result.predictions) == 2
    assert len(result.probabilities) == 2


def test_predict_uses_requested_alias():
    service, loader = make_service()

    service.predict(
        model_name="nexa-classifier",
        records=[valid_record()],
        alias="candidate",
    )

    assert loader.calls == [
        ("nexa-classifier", "candidate")
    ]


def test_missing_feature_is_rejected():
    service, _ = make_service()

    record = valid_record()
    del record["income"]

    with pytest.raises(
        InvalidPredictionInput,
        match="missing required feature",
    ):
        service.predict("nexa-classifier", [record])


def test_unexpected_feature_is_rejected():
    service, _ = make_service()

    record = valid_record()
    record["unexpected"] = "value"

    with pytest.raises(
        InvalidPredictionInput,
        match="unexpected feature",
    ):
        service.predict("nexa-classifier", [record])


def test_empty_batch_is_rejected():
    service, _ = make_service()

    with pytest.raises(InvalidPredictionInput):
        service.predict("nexa-classifier", [])


def test_batch_limit_is_enforced():
    service, _ = make_service(max_batch_size=1)

    with pytest.raises(
        InvalidPredictionInput,
        match="Batch size",
    ):
        service.predict(
            "nexa-classifier",
            [valid_record(), valid_record()],
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        [],
        {},
    ],
)
def test_unsupported_or_non_finite_values_are_rejected(
    invalid_value,
):
    service, _ = make_service()

    record = valid_record()
    record["age"] = invalid_value

    with pytest.raises(InvalidPredictionInput):
        service.predict("nexa-classifier", [record])


def test_null_values_are_allowed_for_imputation():
    service, _ = make_service()

    record = valid_record()
    record["age"] = None

    result = service.predict(
        "nexa-classifier",
        [record],
    )

    assert result.prediction_count == 1


def test_model_without_probability_support_returns_none():
    class PredictionOnlyModel:
        feature_names_in_ = ["age", "income", "country"]

        def predict(self, dataframe):
            return np.array(["approved"] * len(dataframe))

    service, _ = make_service(PredictionOnlyModel())

    result = service.predict(
        "nexa-classifier",
        [valid_record()],
    )

    assert result.predictions == ["approved"]
    assert result.classes is None
    assert result.probabilities is None


def test_model_without_feature_schema_is_rejected():
    class ModelWithoutSchema:
        def predict(self, dataframe):
            return ["approved"]

    service, _ = make_service(ModelWithoutSchema())

    with pytest.raises(
        InferenceServiceError,
        match="feature schema",
    ):
        service.predict(
            "nexa-classifier",
            [valid_record()],
        )


def test_prediction_failure_is_wrapped():
    class BrokenModel:
        feature_names_in_ = ["age", "income", "country"]

        def predict(self, dataframe):
            raise RuntimeError("internal failure")

    service, _ = make_service(BrokenModel())

    with pytest.raises(
        InferenceServiceError,
        match="prediction failed",
    ):
        service.predict(
            "nexa-classifier",
            [valid_record()],
        )


def test_invalid_batch_size_configuration_is_rejected():
    with pytest.raises(ValueError):
        InferenceService(
            model_loader=FakeModelLoader(),
            max_batch_size=0,
        )

    with pytest.raises(ValueError):
        InferenceService(
            model_loader=FakeModelLoader(),
            max_batch_size=True,
        )



def test_predict_version_uses_exact_registered_version():
    service, loader = make_service()

    result = service.predict_version(
        model_name="nexa-classifier",
        version="3",
        records=[valid_record()],
    )

    assert result.predictions == ["approved"]
    assert result.model_alias == "version:3"
    assert loader.version_calls == [
        ("nexa-classifier", "3")
    ]


def test_predict_version_rejects_invalid_records():
    service, loader = make_service()

    with pytest.raises(InvalidPredictionInput):
        service.predict_version(
            model_name="nexa-classifier",
            version="3",
            records=[],
        )

    assert loader.version_calls == []