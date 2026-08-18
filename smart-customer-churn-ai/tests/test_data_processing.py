"""
test_data_processing.py — Unit tests for src/data_processing.py
================================================================
Tests operate on synthetic in-memory DataFrames.
They do NOT depend on any real dataset being present on disk.
"""

import numpy as np
import pandas as pd
import pytest

from src.data_processing import (
    clean_data,
    drop_duplicates,
    enforce_dtypes,
    handle_missing_values,
    validate_columns,
    validate_target,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def valid_df() -> pd.DataFrame:
    """A minimal valid DataFrame matching the project schema."""
    return pd.DataFrame({
        "customer_id":   [1, 2, 3, 4, 5],
        "age":           [25, 34, 45, 52, 28],
        "tenure":        [6, 24, 36, 12, 48],
        "monthly_bill":  [45.0, 70.0, 85.0, 55.0, 90.0],
        "support_calls": [1, 3, 0, 5, 2],
        "churn":         [0, 1, 0, 1, 0],
    })


# ---------------------------------------------------------------------------
# validate_columns
# ---------------------------------------------------------------------------

class TestValidateColumns:
    def test_passes_with_all_columns(self, valid_df: pd.DataFrame) -> None:
        """Should not raise when all expected columns are present."""
        validate_columns(valid_df)  # no exception

    def test_raises_on_missing_column(self, valid_df: pd.DataFrame) -> None:
        df = valid_df.drop(columns=["churn"])
        with pytest.raises(ValueError, match="Missing required columns"):
            validate_columns(df)

    def test_raises_on_multiple_missing(self, valid_df: pd.DataFrame) -> None:
        df = valid_df.drop(columns=["age", "tenure"])
        with pytest.raises(ValueError):
            validate_columns(df)


# ---------------------------------------------------------------------------
# validate_target
# ---------------------------------------------------------------------------

class TestValidateTarget:
    def test_passes_with_binary_target(self, valid_df: pd.DataFrame) -> None:
        validate_target(valid_df)  # no exception

    def test_raises_on_non_binary(self, valid_df: pd.DataFrame) -> None:
        df = valid_df.copy()
        df["churn"] = [0, 1, 2, 0, 1]  # 2 is invalid
        with pytest.raises(ValueError, match="must contain only 0 and 1"):
            validate_target(df)


# ---------------------------------------------------------------------------
# drop_duplicates
# ---------------------------------------------------------------------------

class TestDropDuplicates:
    def test_removes_duplicates(self, valid_df: pd.DataFrame) -> None:
        df_with_dup = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
        assert len(df_with_dup) == 6
        cleaned = drop_duplicates(df_with_dup)
        assert len(cleaned) == 5

    def test_no_change_when_no_duplicates(self, valid_df: pd.DataFrame) -> None:
        cleaned = drop_duplicates(valid_df)
        assert len(cleaned) == len(valid_df)


# ---------------------------------------------------------------------------
# handle_missing_values
# ---------------------------------------------------------------------------

class TestHandleMissingValues:
    def test_fills_numeric_with_median(self, valid_df: pd.DataFrame) -> None:
        df = valid_df.copy().astype({"monthly_bill": float})
        df.loc[0, "monthly_bill"] = np.nan
        result = handle_missing_values(df)
        assert result["monthly_bill"].isnull().sum() == 0

    def test_no_missing_unchanged(self, valid_df: pd.DataFrame) -> None:
        result = handle_missing_values(valid_df.copy())
        assert result.isnull().sum().sum() == 0


# ---------------------------------------------------------------------------
# enforce_dtypes
# ---------------------------------------------------------------------------

class TestEnforceDtypes:
    def test_age_is_int(self, valid_df: pd.DataFrame) -> None:
        df = valid_df.copy()
        df["age"] = df["age"].astype(float)
        result = enforce_dtypes(df)
        assert result["age"].dtype == int

    def test_monthly_bill_is_float(self, valid_df: pd.DataFrame) -> None:
        result = enforce_dtypes(valid_df.copy())
        assert result["monthly_bill"].dtype == float


# ---------------------------------------------------------------------------
# clean_data (integration)
# ---------------------------------------------------------------------------

class TestCleanData:
    def test_clean_data_returns_dataframe(self, valid_df: pd.DataFrame) -> None:
        result = clean_data(valid_df)
        assert isinstance(result, pd.DataFrame)

    def test_clean_data_shape_unchanged_on_clean_input(
        self, valid_df: pd.DataFrame
    ) -> None:
        result = clean_data(valid_df)
        assert result.shape == valid_df.shape

    def test_clean_data_raises_on_missing_columns(self) -> None:
        bad_df = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
        with pytest.raises(ValueError):
            clean_data(bad_df)
