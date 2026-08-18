"""Tests for src.predict.

These tests verify the error-handling contract of the prediction module
(no trained model exists yet) as well as prediction behavior using a
model trained on synthetic in-memory data — never the real dataset.
"""

from __future__ import annotations

import pytest
from sklearn.datasets import make_classification
import pandas as pd

from src.predict import load_trained_model, predict, predict_proba
from src.train import build_model_pipeline, train_test_split_data


def test_load_trained_model_raises_when_missing(tmp_path):
    missing_path = tmp_path / "does_not_exist.pkl"
    with pytest.raises(FileNotFoundError):
        load_trained_model(missing_path)


def test_predict_and_predict_proba_with_in_memory_model():
    X, y = make_classification(
        n_samples=100, n_features=4, n_informative=3, n_redundant=0, random_state=42
    )
    df = pd.DataFrame(X, columns=["age", "tenure", "monthly_bill", "support_calls"])
    df["churn"] = y

    X_train, X_test, y_train, y_test = train_test_split_data(df)
    pipeline = build_model_pipeline(X_train, model_name="logistic_regression")
    pipeline.fit(X_train, y_train)

    predictions = predict(pipeline, X_test)
    probabilities = predict_proba(pipeline, X_test)

    assert len(predictions) == len(X_test)
    assert len(probabilities) == len(X_test)
    assert all(0.0 <= p <= 1.0 for p in probabilities)
