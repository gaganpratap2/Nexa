from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
from pandas.api import types as ptypes

ExpectedType = Literal[
    "numeric",
    "categorical",
    "datetime",
    "boolean",
]


@dataclass
class DatasetValidationResult:
    is_valid: bool
    row_count: int
    column_count: int
    missing_values: dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    column_types: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)



def _matches_expected_type(
    series: pd.Series,
    expected_type: ExpectedType,
) -> bool:
    if expected_type == "numeric":
        return ptypes.is_numeric_dtype(series.dtype)

    if expected_type == "categorical":
        return (
            ptypes.is_object_dtype(series.dtype)
            or isinstance(series.dtype, pd.CategoricalDtype)
            or ptypes.is_string_dtype(series.dtype)
        )

    if expected_type == "datetime":
        return ptypes.is_datetime64_any_dtype(series.dtype)

    if expected_type == "boolean":
        return ptypes.is_bool_dtype(series.dtype)


    return false




def validate_dataset(
    dataframe: pd.DataFrame,
    target_column: str | None = None,
    required_columns: list[str] | None = None,
    expected_types: dict[str, ExpectedType] | None = None,
    max_missing_fraction: float = 0.5,
    reject_duplicates: bool = False,
) -> DatasetValidationResult:
    """
    Validate a DataFrame before ML feature engineering or training.
    Does not modify the original DataFrame.
    """

    if not 0 <= max_missing_fraction <= 1:
        raise ValueError(
            "max_missing_fraction must be between 0 and 1."
        )

    required_columns = required_columns or []
    expected_types = expected_types or {}

    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    row_count, column_count = dataframe.shape

    if dataframe.empty:
        errors.append("Dataset is empty.")

    if column_count == 0:
        errors.append("Dataset contains no columns.")

    if dataframe.columns.duplicated().any():
        errors.append("Dataset contains duplicate column names.")

    if not all(isinstance(column, str) for column in dataframe.columns):
        errors.append("All column names must be strings.")


    # get all column names from a Pandas DataFrame and store them in a Python set.
    available_columns = set(dataframe.columns)

    for column in required_columns:
        if column not in available_columns:
            errors.append(f"Required column is missing: {column}")

    if target_column and target_column not in available_columns:
        errors.append(f"Target column is missing: {target_column}")


    # calculates the number of missing values (NaN or None) in each column of a Pandas DataFrame
    missing_values = {
        str(column): int(count)
        for column, count in dataframe.isna().sum().items()
    }
    
    column_types = {
        str(column): str(dtype)
        for column, dtype in dataframe.dtypes.items()
    }

    for column, count in missing_values.items():

        if row_count == 0 or count == 0:
            continue

        missing_fraction = count / row_count

        if column == target_column:
            continue

        if missing_fraction == 1:
            errors.append(
            f"Column contains only missing values: {column}"
        )

        elif missing_fraction > max_missing_fraction:
            warnings.append(
            f"Column has a high missing-value fraction: {column}"
        )

    else:
        warnings.append(
            f"Column contains missing values: {column}"
        )

    duplicate_rows = int(dataframe.duplicated().sum())

    if duplicate_rows:
        message = f"Dataset contains {duplicate_rows} duplicate rows."

        if reject_duplicates:
            errors.append(message)
        else:
            warnings.append(message)

    if target_column and target_column in available_columns:
        if dataframe[target_column].isna().any():
            errors.append("Target column contains missing values.")

    for column, expected_type in expected_types.items():
        if column not in available_columns:
            errors.append(
                f"Cannot validate type; column is missing: {column}"
            )
        elif not _matches_expected_type(
            dataframe[column],
            expected_type,
        ):
            errors.append(
                f"Column '{column}' does not match expected type "
                f"'{expected_type}'."
            )

    return DatasetValidationResult(
        is_valid=len(errors) == 0,
        row_count=row_count,
        column_count=column_count,
        missing_values=missing_values,
        duplicate_rows=duplicate_rows,
        column_types=column_types,
        errors=errors,
        warnings=warnings,
    )
