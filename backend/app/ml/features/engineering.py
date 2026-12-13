
from dataclasses import dataclass

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


class FeatureEngineeringError(Exception):
    """Raised when feature engineering configuration is invalid."""


@dataclass
class FeatureEngineeringResult:
    X: pd.DataFrame
    y: pd.Series | None
    pipeline: ColumnTransformer



def build_feature_pipeline(
    numerical_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """
    Build a preprocessing pipeline.

    Numerical features:
      - Median imputation
      - Standard scaling

    Categorical features:
      - Most-frequent imputation
      - One-hot encoding
    """

    if not numerical_features and not categorical_features:
        raise FeatureEngineeringError(
            "At least one feature must be provided."
        )

    all_features = numerical_features + categorical_features

    if len(all_features) != len(set(all_features)):
        raise FeatureEngineeringError(
            "Feature names must not be duplicated."
        )

    if not all(
        isinstance(name, str) and name.strip()
        for name in all_features
    ):
        raise FeatureEngineeringError(
            "Feature names must be non-empty strings."
        )

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    transformers = []

    if numerical_features:
        transformers.append(
            ("numerical", numerical_pipeline, numerical_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )



def prepare_features(
    dataframe: pd.DataFrame,
    target_column: str | None = None,
) -> FeatureEngineeringResult:
    """
    Separate feature columns from the target and build preprocessing.

    The returned pipeline is not fitted here. Fit it only on training
    data, then use the same fitted pipeline for validation/test data
    and inference.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise FeatureEngineeringError(
            "Input must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise FeatureEngineeringError("Dataset is empty.")

    if dataframe.columns.duplicated().any():
        raise FeatureEngineeringError(
            "Dataset contains duplicate columns."
        )

    if not all(isinstance(column, str) for column in dataframe.columns):
        raise FeatureEngineeringError(
            "All column names must be strings."
        )

    if target_column is not None:
        if target_column not in dataframe.columns:
            raise FeatureEngineeringError(
                "Target column does not exist."
            )

        if dataframe[target_column].isna().any():
            raise FeatureEngineeringError(
                "Target column contains missing values."
            )

        y = dataframe[target_column].copy()
        X = dataframe.drop(columns=[target_column]).copy()
    else:
        y = None
        X = dataframe.copy()

    if X.empty or X.shape[1] == 0:
        raise FeatureEngineeringError(
            "Dataset contains no feature columns."
        )

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    unsupported_features = [
        column
        for column in X.columns
        if column not in numerical_features + categorical_features
    ]

    if unsupported_features:
        raise FeatureEngineeringError(
            "Unsupported feature types found: "
            + ", ".join(unsupported_features)
        )

    if X[numerical_features].select_dtypes(include=["bool"]).shape[1]:
        raise FeatureEngineeringError(
            "Boolean columns must be treated as categorical."
        )

    pipeline = build_feature_pipeline(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
    )

    return FeatureEngineeringResult(
        X=X,
        y=y,
        pipeline=pipeline,
    )
