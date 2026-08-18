"""Feature engineering: encoding, scaling, and preprocessing pipelines.

All preprocessing here is designed to be fit exclusively on training data
via scikit-learn's ``Pipeline``/``ColumnTransformer`` machinery, so it can
be safely reused inside cross-validation without leaking information from
the test set (see project ML Rule 3).
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import TARGET_COLUMN


def split_features_target(
    df: pd.DataFrame, target_column: str = TARGET_COLUMN
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into features (X) and target (y).

    Args:
        df: Full dataset including the target column.
        target_column: Name of the target column.

    Returns:
        A tuple ``(X, y)``.

    Raises:
        KeyError: If ``target_column`` is not present in ``df``.
    """
    if target_column not in df.columns:
        raise KeyError(
            f"Target column '{target_column}' not found in dataset columns: "
            f"{list(df.columns)}"
        )
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def identify_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Identify numeric and categorical columns in a feature DataFrame.

    Args:
        X: Feature DataFrame.

    Returns:
        A tuple ``(numeric_columns, categorical_columns)``.
    """
    numeric_columns = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    return numeric_columns, categorical_columns


def build_preprocessing_pipeline(
    numeric_columns: list[str], categorical_columns: list[str]
) -> ColumnTransformer:
    """Build a leakage-safe preprocessing ``ColumnTransformer``.

    Numeric columns: median imputation + standard scaling.
    Categorical columns: most-frequent imputation + one-hot encoding.

    This transformer must always be fit only on training data (e.g. as a
    step inside a scikit-learn ``Pipeline`` used with cross-validation),
    never on the full dataset before splitting.

    Args:
        numeric_columns: Names of numeric feature columns.
        categorical_columns: Names of categorical feature columns.

    Returns:
        An unfitted ``ColumnTransformer``.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []
    if numeric_columns:
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    if not transformers:
        raise ValueError(
            "No numeric or categorical columns provided to build a "
            "preprocessing pipeline."
        )

    return ColumnTransformer(transformers=transformers)
