"""Data loading, validation, and cleaning utilities.

This module is intentionally dataset-agnostic where possible. Column
names referenced in ``REQUIRED_COLUMNS`` should be updated once the real
churn dataset is selected and connected in ``data/raw/``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import RAW_DATASET_PATH, TARGET_COLUMN
from src.utils import get_logger

logger = get_logger(__name__)

# Update this list once the real dataset schema is confirmed.
REQUIRED_COLUMNS: list[str] = [
    TARGET_COLUMN,
]


def load_raw_data(path: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load the raw customer churn dataset from disk.

    Args:
        path: Path to the raw CSV file.

    Returns:
        The raw data as a pandas DataFrame.

    Raises:
        FileNotFoundError: If no dataset exists at ``path`` yet.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place the raw churn dataset "
            "there before running the pipeline. Dataset not available yet."
        )

    logger.info("Loading raw data from %s", path)
    return pd.read_csv(path)


def validate_columns(
    df: pd.DataFrame, required_columns: list[str] | None = None
) -> None:
    """Validate that a DataFrame contains all required columns.

    Args:
        df: DataFrame to validate.
        required_columns: Columns that must be present. Defaults to
            :data:`REQUIRED_COLUMNS`.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    required_columns = required_columns or REQUIRED_COLUMNS
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) in dataset: {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply basic, dataset-agnostic cleaning steps.

    Steps performed:
        1. Drop fully duplicated rows.
        2. Strip whitespace from string/object column values.
        3. Drop columns that are entirely empty (all NaN).

    Note:
        This function does NOT impute missing values or encode
        categorical variables — that belongs in
        :mod:`src.feature_engineering`, and must only be fit on the
        training split to avoid data leakage.

    Args:
        df: Raw DataFrame to clean.

    Returns:
        A cleaned copy of the DataFrame.
    """
    cleaned = df.copy()

    before_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    logger.info("Dropped %d duplicate row(s).", before_rows - len(cleaned))

    object_columns = cleaned.select_dtypes(include="object").columns
    for col in object_columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    empty_columns = cleaned.columns[cleaned.isna().all()]
    if len(empty_columns) > 0:
        logger.info("Dropping fully empty column(s): %s", list(empty_columns))
        cleaned = cleaned.drop(columns=empty_columns)

    return cleaned


def prepare_dataset(path: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load, validate, and clean the raw dataset in one step.

    Args:
        path: Path to the raw CSV file.

    Returns:
        A cleaned, validated DataFrame ready for feature engineering.
    """
    df = load_raw_data(path)
    validate_columns(df)
    return clean_data(df)
