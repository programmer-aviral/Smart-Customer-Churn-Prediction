"""Baseline model training pipeline.

This module wires together preprocessing (from
:mod:`src.feature_engineering`) and a classifier into a single
scikit-learn ``Pipeline`` so that preprocessing is always fit only on
training data — never on the full dataset (project ML Rule 3).
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE, TEST_SIZE
from src.feature_engineering import (
    build_preprocessing_pipeline,
    identify_column_types,
    split_features_target,
)
from src.utils import get_logger

logger = get_logger(__name__)

# Baseline candidate models. Kept intentionally simple and interpretable;
# Phase 4 (src/optimize.py) is responsible for tuning and comparison.
BASELINE_MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE
    ),
    "random_forest": RandomForestClassifier(random_state=RANDOM_STATE),
}


def train_test_split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split a cleaned dataset into stratified train/test sets.

    The test set returned here must remain untouched until final
    evaluation (project ML Rule 1).

    Args:
        df: Cleaned dataset including the target column.

    Returns:
        ``(X_train, X_test, y_train, y_test)``.
    """
    X, y = split_features_target(df)
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_model_pipeline(X: pd.DataFrame, model_name: str = "logistic_regression") -> Pipeline:
    """Build a full preprocessing + model pipeline.

    Args:
        X: Training feature DataFrame (used only to detect column types).
        model_name: Key into :data:`BASELINE_MODELS`.

    Returns:
        An unfitted scikit-learn ``Pipeline`` combining preprocessing and
        the chosen classifier.

    Raises:
        ValueError: If ``model_name`` is not a known baseline model.
    """
    if model_name not in BASELINE_MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(BASELINE_MODELS)}"
        )

    numeric_columns, categorical_columns = identify_column_types(X)
    preprocessor = build_preprocessing_pipeline(numeric_columns, categorical_columns)
    classifier = BASELINE_MODELS[model_name]

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def train_baseline_model(
    X_train: pd.DataFrame, y_train: pd.Series, model_name: str = "logistic_regression"
) -> Pipeline:
    """Fit a baseline model pipeline on the training data only.

    Args:
        X_train: Training features.
        y_train: Training target.
        model_name: Key into :data:`BASELINE_MODELS`.

    Returns:
        The fitted pipeline.
    """
    pipeline = build_model_pipeline(X_train, model_name)
    logger.info("Training baseline model: %s", model_name)
    pipeline.fit(X_train, y_train)
    return pipeline
