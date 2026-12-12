
import pandas as pd
import pytest

from app.ml.datasets.validation import validate_dataset


def test_valid_dataset():
    dataframe = pd.DataFrame({
        "age": [25, 30, 35],
        "income": [40000, 60000, 80000],
        "churn": [0, 1, 0],
    })

    result = validate_dataset(
        dataframe,
        target_column="churn",
        expected_types={
            "age": "numeric",
            "income": "numeric",
            "churn": "numeric",
        },
    )

    assert result.is_valid is True
    assert result.row_count == 3
    assert result.column_count == 3
    assert result.errors == []


def test_missing_required_column():
    dataframe = pd.DataFrame({"age": [25, 30]})

    result = validate_dataset(
        dataframe,
        required_columns=["income"],
    )

    assert result.is_valid is False
    assert any("income" in error for error in result.errors)


def test_missing_target_column():
    dataframe = pd.DataFrame({"age": [25, 30]})

    result = validate_dataset(
        dataframe,
        target_column="churn",
    )

    assert result.is_valid is False
    assert any("Target column" in error for error in result.errors)


def test_missing_target_values_are_rejected():
    dataframe = pd.DataFrame({
        "age": [25, 30, 35],
        "churn": [0, None, 1],
    })

    result = validate_dataset(
        dataframe,
        target_column="churn",
    )

    assert result.is_valid is False
    assert any("Target column" in error for error in result.errors)


def test_feature_missing_values_generate_warning():
    dataframe = pd.DataFrame({
        "age": [25, None, 35],
        "churn": [0, 1, 0],
    })

    result = validate_dataset(dataframe, target_column="churn")

    assert result.is_valid is True
    assert result.missing_values["age"] == 1
    assert result.warnings


def test_all_null_column_is_invalid():
    dataframe = pd.DataFrame({
        "age": [25, 30],
        "income": [None, None],
    })

    result = validate_dataset(dataframe)

    assert result.is_valid is False
    assert any("only missing values" in error for error in result.errors)


def test_duplicate_rows_generate_warning():
    dataframe = pd.DataFrame({
        "age": [25, 25, 30],
    })

    result = validate_dataset(dataframe)

    assert result.duplicate_rows == 1
    assert result.is_valid is True
    assert result.warnings


def test_duplicate_rows_can_be_rejected():
    dataframe = pd.DataFrame({
        "age": [25, 25, 30],
    })

    result = validate_dataset(
        dataframe,
        reject_duplicates=True,
    )

    assert result.is_valid is False


def test_expected_type_mismatch():
    dataframe = pd.DataFrame({
        "age": ["25", "30"],
    })

    result = validate_dataset(
        dataframe,
        expected_types={"age": "numeric"},
    )

    assert result.is_valid is False


def test_invalid_missing_fraction():
    dataframe = pd.DataFrame({"age": [25, 30]})

    with pytest.raises(ValueError):
        validate_dataset(dataframe, max_missing_fraction=1.5)


def test_original_dataframe_is_not_modified():
    dataframe = pd.DataFrame({
        "age": [25, None],
        "churn": [0, 1],
    })
    original = dataframe.copy(deep=True)

    validate_dataset(dataframe, target_column="churn")

    pd.testing.assert_frame_equal(dataframe, original)
