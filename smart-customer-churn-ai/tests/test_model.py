"""
test_model.py — Unit tests for model training and evaluation utilities.
=======================================================================
Tests use synthetic in-memory data.
They do NOT depend on saved model files or real datasets.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluate import compute_metrics, predict_with_threshold
from src.feature_engineering import (
    build_preprocessor,
    create_features,
    split_features_target,
)
from src.train import build_pipeline, get_baseline_models, split_data


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Synthetic 100-row dataset matching the project schema."""
    rng = np.random.default_rng(42)
    n = 100
    return pd.DataFrame({
        "customer_id":   range(n),
        "age":           rng.integers(18, 70, n),
        "tenure":        rng.integers(1, 60, n),
        "monthly_bill":  rng.uniform(20.0, 150.0, n).round(2),
        "support_calls": rng.integers(0, 10, n),
        "churn":         rng.integers(0, 2, n),
    })


@pytest.fixture
def featured_df(sample_df: pd.DataFrame) -> pd.DataFrame:
    return create_features(sample_df)


@pytest.fixture
def X_y(featured_df: pd.DataFrame):
    return split_features_target(featured_df)


@pytest.fixture
def train_test_split_fixture(X_y):
    X, y = X_y
    return split_data(X, y)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

class TestFeatureEngineering:
    def test_create_features_adds_bill_per_call(self, sample_df: pd.DataFrame) -> None:
        result = create_features(sample_df)
        assert "bill_per_call" in result.columns

    def test_create_features_adds_tenure_group(self, sample_df: pd.DataFrame) -> None:
        result = create_features(sample_df)
        assert "tenure_group" in result.columns

    def test_bill_per_call_no_division_by_zero(self, sample_df: pd.DataFrame) -> None:
        df = sample_df.copy()
        df["support_calls"] = 0  # worst case
        result = create_features(df)
        assert result["bill_per_call"].isnull().sum() == 0

    def test_split_features_target_excludes_target(
        self, featured_df: pd.DataFrame
    ) -> None:
        X, y = split_features_target(featured_df)
        assert "churn" not in X.columns
        assert "customer_id" not in X.columns
        assert len(y) == len(featured_df)


# ---------------------------------------------------------------------------
# Pipeline building
# ---------------------------------------------------------------------------

class TestPipelineBuilding:
    def test_build_pipeline_returns_pipeline(self) -> None:
        clf = LogisticRegression(max_iter=200)
        pipeline = build_pipeline(clf, numeric_features=["age", "tenure"])
        assert isinstance(pipeline, Pipeline)

    def test_pipeline_has_preprocessor_and_classifier(self) -> None:
        clf = LogisticRegression(max_iter=200)
        pipeline = build_pipeline(clf, numeric_features=["age"])
        assert "preprocessor" in pipeline.named_steps
        assert "classifier" in pipeline.named_steps

    def test_get_baseline_models_returns_dict(self) -> None:
        models = get_baseline_models()
        assert isinstance(models, dict)
        assert len(models) >= 3


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

class TestTrainTestSplit:
    def test_split_sizes(self, X_y) -> None:
        X, y = X_y
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        total = len(X_train) + len(X_test)
        assert total == len(X)

    def test_stratification_preserves_class_ratio(self, X_y) -> None:
        X, y = X_y
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
        train_rate = y_train.mean()
        test_rate = y_test.mean()
        assert abs(train_rate - test_rate) < 0.15  # tolerant check


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_compute_metrics_returns_expected_keys(self) -> None:
        y_true = pd.Series([0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_proba = np.array([0.1, 0.9, 0.2, 0.4, 0.8])
        metrics = compute_metrics(y_true, y_pred, y_proba)
        for key in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
            assert key in metrics

    def test_perfect_predictions(self) -> None:
        y_true = pd.Series([0, 1, 0, 1])
        y_proba = np.array([0.0, 1.0, 0.0, 1.0])
        y_pred = np.array([0, 1, 0, 1])
        metrics = compute_metrics(y_true, y_pred, y_proba)
        assert metrics["Accuracy"] == pytest.approx(1.0)
        assert metrics["F1"] == pytest.approx(1.0)
        assert metrics["ROC-AUC"] == pytest.approx(1.0)

    def test_predict_with_threshold(self, X_y, train_test_split_fixture) -> None:
        X, y = X_y
        X_train, X_test, y_train, y_test = train_test_split_fixture
        clf = LogisticRegression(max_iter=500, random_state=42)
        pipeline = build_pipeline(clf, list(X_train.columns))
        pipeline.fit(X_train, y_train)
        y_pred, y_proba = predict_with_threshold(pipeline, X_test, threshold=0.5)
        assert len(y_pred) == len(X_test)
        assert set(y_pred).issubset({0, 1})
        assert y_proba.min() >= 0.0
        assert y_proba.max() <= 1.0
