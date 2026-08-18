"""
data_processing.py — Data loading, validation, and cleaning.
=============================================================
Responsibilities
----------------
* Load raw CSV data from disk.
* Validate that required columns are present.
* Detect and handle missing values.
* Remove duplicate rows.
* Enforce correct data types.
* Prepare a clean DataFrame ready for feature engineering.

Design rules
------------
* No feature scaling or encoding here — that belongs in feature_engineering.py.
* No train/test splitting here — that belongs in train.py.
* Every function raises a clear, descriptive error on failure.
"""

from pathlib import Path

import pandas as pd

from src.config import (
    EXPECTED_COLUMNS,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)
from src.utils import ensure_dir, get_logger, timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@timer
def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the raw dataset from a CSV file.

    Parameters
    ----------
    path : Path
        Path to the raw CSV file. Defaults to ``config.RAW_DATA_PATH``.

    Returns
    -------
    pd.DataFrame
        Raw, unmodified DataFrame.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw data file not found: {path}\n"
            "Place a CSV dataset in data/raw/ and update RAW_DATA_PATH in config.py."
        )

    logger.info(f"Loading raw data from: {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows × {df.shape[1]} columns.")
    return df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_columns(df: pd.DataFrame, expected: list[str] = EXPECTED_COLUMNS) -> None:
    """
    Verify that all expected columns are present in ``df``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    expected : list[str]
        List of column names that must be present.

    Raises
    ------
    ValueError
        If one or more expected columns are missing.
    """
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )
    logger.info("Column validation passed.")


def validate_target(df: pd.DataFrame, target: str = TARGET_COLUMN) -> None:
    """
    Check that the target column contains only binary values (0 / 1).

    Parameters
    ----------
    df : pd.DataFrame
    target : str

    Raises
    ------
    ValueError
        If non-binary values are detected.
    """
    unique_vals = set(df[target].dropna().unique())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(
            f"Target column '{target}' must contain only 0 and 1. "
            f"Found: {unique_vals}"
        )
    logger.info(
        f"Target '{target}' distribution: "
        f"{df[target].value_counts().to_dict()}"
    )


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove exact duplicate rows.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with duplicates removed.
    """
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed > 0:
        logger.warning(f"Removed {removed:,} duplicate row(s).")
    else:
        logger.info("No duplicate rows found.")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Report and handle missing values.

    Strategy
    --------
    * Numeric columns  → fill with column median (robust to outliers).
    * Object columns   → fill with column mode.
    * Log a warning for any column with > 5 % missing.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with missing values addressed.
    """
    missing_pct = (df.isnull().sum() / len(df)) * 100
    cols_with_missing = missing_pct[missing_pct > 0]

    if cols_with_missing.empty:
        logger.info("No missing values detected.")
        return df

    for col, pct in cols_with_missing.items():
        level = "WARNING" if pct > 5 else "INFO"
        getattr(logger, level.lower())(
            f"  Missing in '{col}': {pct:.1f}%"
        )

    for col in df.select_dtypes(include="number").columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    logger.info("Missing values handled.")
    return df


def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce expected data types for known columns.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    int_cols = ["age", "tenure", "support_calls", TARGET_COLUMN]
    float_cols = ["monthly_bill"]

    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(int)

    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(float)

    logger.info("Data types enforced.")
    return df


# ---------------------------------------------------------------------------
# Full cleaning pipeline
# ---------------------------------------------------------------------------

@timer
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the complete data cleaning pipeline.

    Steps
    -----
    1. Validate expected columns.
    2. Drop duplicate rows.
    3. Handle missing values.
    4. Enforce correct data types.
    5. Validate the target column.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame (output of ``load_raw_data``).

    Returns
    -------
    pd.DataFrame
        Clean, validated DataFrame.
    """
    logger.info("Starting data cleaning pipeline...")
    validate_columns(df)
    df = drop_duplicates(df)
    df = handle_missing_values(df)
    df = enforce_dtypes(df)
    validate_target(df)
    logger.info(f"Cleaning complete. Final shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_processed_data(
    df: pd.DataFrame,
    path: Path = PROCESSED_DATA_PATH,
) -> None:
    """
    Save the cleaned DataFrame to the processed data directory.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame.
    path : Path
        Destination path. Defaults to ``config.PROCESSED_DATA_PATH``.
    """
    ensure_dir(path.parent)
    df.to_csv(path, index=False)
    logger.info(f"Processed data saved to: {path}")


def load_processed_data(path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """
    Load the processed (cleaned) dataset.

    Parameters
    ----------
    path : Path

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If the processed file does not exist.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"Processed data not found: {path}\n"
            "Run the data processing pipeline first."
        )
    logger.info(f"Loading processed data from: {path}")
    return pd.read_csv(path)
