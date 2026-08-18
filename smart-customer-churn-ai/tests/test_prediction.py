"""
test_prediction.py — Unit tests for src/predict.py
====================================================
Tests the inference pipeline using a mock/trained in-memory model.
They do NOT depend on any saved .pkl files on disk.
"""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from unittest.mock import patch

from src.predict import prepare_input, predict_churn, predict_batch
from src.train import build_pipeline
from src.feature_engineering import create_features, split_features_target


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_customer() -> dict:
    return {
        "age": 35,
        "tenure": 24,
        "monthly_bill": 75.0,
        "support_calls": 2,
    }


@pytest.fixture
def tiny_fitted_pipeline():
    """Train a tiny LogisticRegression pipeline on synthetic data for testing."""
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame({
        "customer_id":   range(n),
        "age":           rng.integers(18, 70, n),
        "tenure":        rng.integers(1, 60, n),
        "monthly_bill":  rng.uniform(20.0, 150.0, n).round(2),
        "support_calls": rng.integers(0, 10, n),
        "churn":         rng.integers(0, 2, n),
    })
    featured = create_features(df)
    X, y = split_features_target(featured)
    clf = LogisticRegression(max_iter=500, random_state=42)
    pipeline = build_pipeline(clf, list(X.columns))
    pipeline.fit(X, y)
    return pipeline


# ---------------------------------------------------------------------------
# prepare_input
# ---------------------------------------------------------------------------

class TestPrepareInput:
    def test_returns_dataframe(self, sample_customer: dict) -> None:
        result = prepare_input(sample_customer)
        assert isinstance(result, pd.DataFrame)

    def test_one_row(self, sample_customer: dict) -> None:
        result = prepare_input(sample_customer)
        assert len(result) == 1

    def test_has_engineered_features(self, sample_customer: dict) -> None:
        result = prepare_input(sample_customer)
        assert "bill_per_call" in result.columns
        assert "tenure_group" in result.columns

    def test_no_churn_column(self, sample_customer: dict) -> None:
        result = prepare_input(sample_customer)
        assert "churn" not in result.columns

    def test_raises_on_missing_field(self) -> None:
        incomplete = {"age": 30, "tenure": 12}  # missing monthly_bill, support_calls
        with pytest.raises(ValueError, match="Missing required fields"):
            prepare_input(incomplete)


# ---------------------------------------------------------------------------
# predict_churn (mocked model load)
# ---------------------------------------------------------------------------

class TestPredictChurn:
    def test_returns_expected_keys(
        self, sample_customer: dict, tiny_fitted_pipeline
    ) -> None:
        with (
            patch("src.predict.load_final_model", return_value=tiny_fitted_pipeline),
            patch(
                "src.predict.load_model_metadata",
                return_value={"best_model": "Logistic Regression", "threshold": 0.5},
            ),
        ):
            result = predict_churn(sample_customer)

        assert "prediction" in result
        assert "probability" in result
        assert "threshold" in result
        assert "model" in result

    def test_prediction_is_binary(
        self, sample_customer: dict, tiny_fitted_pipeline
    ) -> None:
        with (
            patch("src.predict.load_final_model", return_value=tiny_fitted_pipeline),
            patch(
                "src.predict.load_model_metadata",
                return_value={"best_model": "LR", "threshold": 0.5},
            ),
        ):
            result = predict_churn(sample_customer)

        assert result["prediction"] in (0, 1)

    def test_probability_in_range(
        self, sample_customer: dict, tiny_fitted_pipeline
    ) -> None:
        with (
            patch("src.predict.load_final_model", return_value=tiny_fitted_pipeline),
            patch(
                "src.predict.load_model_metadata",
                return_value={"best_model": "LR", "threshold": 0.5},
            ),
        ):
            result = predict_churn(sample_customer)

        assert 0.0 <= result["probability"] <= 1.0


# ---------------------------------------------------------------------------
# predict_batch
# ---------------------------------------------------------------------------

class TestPredictBatch:
    def test_batch_adds_columns(self, tiny_fitted_pipeline) -> None:
        rng = np.random.default_rng(1)
        n = 10
        batch = pd.DataFrame({
            "age":           rng.integers(18, 70, n),
            "tenure":        rng.integers(1, 60, n),
            "monthly_bill":  rng.uniform(20.0, 150.0, n).round(2),
            "support_calls": rng.integers(0, 10, n),
        })
        with (
            patch("src.predict.load_final_model", return_value=tiny_fitted_pipeline),
            patch(
                "src.predict.load_model_metadata",
                return_value={"best_model": "LR", "threshold": 0.5},
            ),
        ):
            result = predict_batch(batch)

        assert "churn_prediction" in result.columns
        assert "churn_probability" in result.columns
        assert len(result) == n
