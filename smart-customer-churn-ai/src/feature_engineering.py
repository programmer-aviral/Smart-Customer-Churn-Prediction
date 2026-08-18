"""
feature_engineering.py — Feature creation, encoding, and scaling.
==================================================================
Responsibilities
----------------
* Create new features from existing columns.
* Encode categorical variables.
* Scale numeric features.
* Build a reusable scikit-learn ColumnTransformer for the pipeline.

Design rules
------------
* Transformers are NEVER fit on the full dataset.
  The Pipeline in train.py ensures they are fit only on training data.
* This module only defines and returns unfitted transformers / functions.
  Fitting happens inside the training pipeline.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Feature creation
# ---------------------------------------------------------------------------

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive new features from the existing columns.

    New features
    ------------
    bill_per_call : float
        Monthly bill divided by (support_calls + 1) to avoid division by zero.
        High values may indicate a customer who pays a lot but rarely needs help.
    tenure_group : int
        Binned tenure into 3 ordinal groups: 0 (short), 1 (medium), 2 (long).

    Parameters
    ----------
    df : pd.DataFrame
        Clean DataFrame produced by ``data_processing.clean_data``.

    Returns
    -------
    pd.DataFrame
        DataFrame with additional feature columns appended.

    Notes
    -----
    This function is applied BEFORE splitting.  No leakage risk because
    these features depend only on individual-row values (no aggregation
    that would require knowing the distribution of the full dataset).
    """
    df = df.copy()

    # Bill efficiency — a proxy for value perception
    df["bill_per_call"] = df["monthly_bill"] / (df["support_calls"] + 1)

    # Tenure group — captures non-linear loyalty effects
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 36, df["tenure"].max() + 1],
        labels=[0, 1, 2],
        right=False,
    ).astype(int)

    logger.info(
        f"Feature engineering complete. "
        f"Shape: {df.shape} (added bill_per_call, tenure_group)."
    )
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Return the list of feature columns present in ``df``, excluding the
    target and any ID columns.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    list[str]
    """
    exclude = {TARGET_COLUMN, "customer_id"}
    return [col for col in df.columns if col not in exclude]


# ---------------------------------------------------------------------------
# Preprocessing transformer
# ---------------------------------------------------------------------------

def build_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    """
    Build an unfitted scikit-learn ColumnTransformer.

    This transformer is embedded inside the training Pipeline so that it is
    fit only on training data, preventing data leakage.

    Current transformations
    -----------------------
    * Numeric features → StandardScaler (zero mean, unit variance).

    Extend this function in future phases to add:
    * OneHotEncoder for categorical features.
    * OrdinalEncoder for ordinal features.
    * Custom transformers for domain-specific features.

    Parameters
    ----------
    numeric_features : list[str]
        Names of numeric columns to scale.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer ready to be embedded in a Pipeline.
    """
    numeric_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
        ],
        remainder="drop",   # drop any columns not explicitly listed
    )

    logger.info(
        f"Preprocessor built for {len(numeric_features)} numeric feature(s): "
        f"{numeric_features}"
    )
    return preprocessor


# ---------------------------------------------------------------------------
# Convenience — split features / target
# ---------------------------------------------------------------------------

def split_features_target(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate feature columns from the target column.

    Parameters
    ----------
    df : pd.DataFrame
    target : str

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X, y) where X is the feature matrix and y is the target series.
    """
    exclude = {"customer_id", target}
    feature_cols = [col for col in df.columns if col not in exclude]
    X = df[feature_cols]
    y = df[target]
    logger.info(f"Features: {list(X.columns)}  →  target: '{target}'")
    return X, y
