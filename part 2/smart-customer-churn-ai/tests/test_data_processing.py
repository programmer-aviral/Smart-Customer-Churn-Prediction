"""Tests for src.data_processing.

These tests use small, synthetic, in-memory DataFrames only — they do
not depend on the real (not-yet-connected) churn dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_processing import clean_data, validate_columns


def make_sample_df() -> pd.DataFrame:
    """Build a tiny synthetic dataset resembling churn data."""
    return pd.DataFrame(
        {
            "age": [25, 40, 40, np.nan],
            "tenure": [1, 5, 5, 3],
            "monthly_bill": [29.99, 59.99, 59.99, 45.00],
            "support_calls": [0, 2, 2, 1],
            "churn": [0, 1, 1, 0],
        }
    )


def test_validate_columns_passes_when_required_present():
    df = make_sample_df()
    # Should not raise
    validate_columns(df, required_columns=["churn"])


def test_validate_columns_raises_when_missing():
    df = make_sample_df().drop(columns=["churn"])
    with pytest.raises(ValueError):
        validate_columns(df, required_columns=["churn"])


def test_clean_data_removes_exact_duplicates():
    df = make_sample_df()
    cleaned = clean_data(df)
    assert len(cleaned) == len(df.drop_duplicates())


def test_clean_data_does_not_drop_columns_with_some_data():
    df = make_sample_df()
    cleaned = clean_data(df)
    assert "age" in cleaned.columns
