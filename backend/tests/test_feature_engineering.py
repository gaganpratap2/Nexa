
import numpy as np
import pandas as pd
import pytest

from app.ml.features.engineering import (
    FeatureEngineeringError,
    build_feature_pipeline,
    prepare_features,
)


def sample_dataframe():
    return pd.DataFrame({
        "age": [25, 30, 35, 40],
        "income": [40000, None, 80000, 90000],
        "city": ["Delhi", "Mumbai", "Delhi", "Pune"],
        "churn": [0, 1, 0, 1],
    })


def test_prepare_features_separates_target():
    result = prepare_features(
        sample_dataframe(),
        target_column="churn",
    )

    assert "churn" not in result.X.columns
    assert result.y is not None
    assert len(result.y) == 4


def test_prepare_features_detects_numerical_columns():
    result = prepare_features(
        sample_dataframe(),
        target_column="churn",
    )

    assert "age" in result.pipeline.transformers[0][2]
    assert "income" in result.pipeline.transformers[0][2]


def test_prepare_features_detects_categorical_columns():
    result = prepare_features(
        sample_dataframe(),
        target_column="churn",
    )

    assert "city" in result.pipeline.transformers[1][2]


def test_pipeline_handles_missing_values():
    result = prepare_features(
        sample_dataframe(),
        target_column="churn",
    )

    transformed = result.pipeline.fit_transform(result.X)

    assert not np.isnan(transformed).any()


def test_pipeline_returns_numerical_features():
    result = prepare_features(
        sample_dataframe(),
        target_column="churn",
    )

    transformed = result.pipeline.fit_transform(result.X)

    assert transformed.shape[0] == 4
    assert transformed.shape[1] > 0


def test_unseen_categories_are_supported():
    training = pd.DataFrame({
        "city": ["Delhi", "Mumbai", "Pune"],
        "age": [25, 30, 35],
    })

    result = prepare_features(training)

    result.pipeline.fit(result.X)

    new_data = pd.DataFrame({
        "city": ["Bangalore"],
        "age": [40],
    })

    transformed = result.pipeline.transform(new_data)

    assert transformed.shape[0] == 1


def test_missing_target_column_rejected():
    with pytest.raises(FeatureEngineeringError):
        prepare_features(
            sample_dataframe(),
            target_column="unknown",
        )


def test_missing_target_values_rejected():
    dataframe = sample_dataframe()
    dataframe.loc[0, "churn"] = None

    with pytest.raises(FeatureEngineeringError):
        prepare_features(dataframe, target_column="churn")


def test_empty_dataframe_rejected():
    with pytest.raises(FeatureEngineeringError):
        prepare_features(pd.DataFrame())


def test_no_features_rejected():
    dataframe = pd.DataFrame({"churn": [0, 1, 0]})

    with pytest.raises(FeatureEngineeringError):
        prepare_features(dataframe, target_column="churn")


def test_duplicate_feature_names_rejected():
    with pytest.raises(FeatureEngineeringError):
        build_feature_pipeline(
            numerical_features=["age"],
            categorical_features=["age"],
        )


def test_original_dataframe_not_modified():
    dataframe = sample_dataframe()
    original = dataframe.copy(deep=True)

    prepare_features(dataframe, target_column="churn")

    pd.testing.assert_frame_equal(dataframe, original)
