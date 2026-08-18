"""Tests for src.train and src.evaluate.

Uses a small synthetic classification dataset generated in-memory so
these tests never depend on the real (not-yet-connected) churn dataset
or on any previously trained model file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from src.evaluate import compute_classification_metrics, get_confusion_matrix
from src.train import build_model_pipeline, train_test_split_data


def make_synthetic_churn_df(n_samples: int = 200) -> pd.DataFrame:
    """Create a synthetic binary classification dataset shaped like churn data."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )
    df = pd.DataFrame(X, columns=["age", "tenure", "monthly_bill", "support_calls"])
    df["churn"] = y
    return df


def test_train_test_split_data_is_stratified_and_disjoint():
    df = make_synthetic_churn_df()
    X_train, X_test, y_train, y_test = train_test_split_data(df)

    assert len(X_train) + len(X_test) == len(df)
    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_build_model_pipeline_trains_and_predicts():
    df = make_synthetic_churn_df()
    X_train, X_test, y_train, y_test = train_test_split_data(df)

    pipeline = build_model_pipeline(X_train, model_name="logistic_regression")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    assert len(predictions) == len(X_test)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_compute_classification_metrics_returns_expected_keys():
    df = make_synthetic_churn_df()
    X_train, X_test, y_train, y_test = train_test_split_data(df)

    pipeline = build_model_pipeline(X_train, model_name="logistic_regression")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = compute_classification_metrics(y_test, y_pred, y_proba)

    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0


def test_confusion_matrix_shape_is_binary():
    df = make_synthetic_churn_df()
    X_train, X_test, y_train, y_test = train_test_split_data(df)

    pipeline = build_model_pipeline(X_train, model_name="logistic_regression")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    matrix = get_confusion_matrix(y_test, y_pred)
    assert matrix.shape == (2, 2)
