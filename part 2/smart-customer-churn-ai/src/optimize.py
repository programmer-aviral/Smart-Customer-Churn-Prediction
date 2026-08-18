"""Model optimization: cross-validation, hyperparameter tuning,
class-imbalance handling, and threshold optimization.

This module implements the core of Phase 4. It strictly follows the
project's ML rules:

- Cross-validation is performed only on training data (Rule 2).
- SMOTE, when used, lives inside the same pipeline that is
  cross-validated, so it is never applied to validation folds or the
  held-out test set (Rule 4).
- Hyperparameter search objects (GridSearchCV/RandomizedSearchCV) wrap
  the full preprocessing + model pipeline, so preprocessing is refit on
  every training fold rather than leaking information across folds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.utils import get_logger

logger = get_logger(__name__)

# Scoring metrics tracked during cross-validation. Accuracy alone is
# never used for model selection (project ML Rule 5).
CV_SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def get_stratified_kfold(n_splits: int = 5) -> StratifiedKFold:
    """Build a reproducible stratified K-fold splitter for training data.

    Args:
        n_splits: Number of folds.

    Returns:
        A configured ``StratifiedKFold`` instance.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def run_cross_validation(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Run stratified cross-validation on the training set only.

    Args:
        pipeline: A scikit-learn (or imblearn) ``Pipeline`` containing all
            preprocessing and the classifier. This ensures preprocessing
            (and SMOTE, if present) is refit within each fold.
        X_train: Training features (never the test set).
        y_train: Training target.
        n_splits: Number of cross-validation folds.

    Returns:
        A DataFrame summarizing per-fold and mean/std scores across all
        metrics in :data:`CV_SCORING`.
    """
    cv = get_stratified_kfold(n_splits)
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=CV_SCORING,
        return_train_score=False,
    )

    summary = {}
    for metric in CV_SCORING:
        key = f"test_{metric}"
        summary[metric] = {
            "mean": np.mean(scores[key]),
            "std": np.std(scores[key]),
        }

    return pd.DataFrame(summary).T


def run_grid_search(
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    scoring: str = "f1",
) -> GridSearchCV:
    """Run an exhaustive GridSearchCV over the training data.

    Args:
        pipeline: Full preprocessing + model pipeline.
        param_grid: Hyperparameter grid, using ``step_name__param`` keys
            matching the pipeline's step names.
        X_train: Training features.
        y_train: Training target.
        n_splits: Number of cross-validation folds.
        scoring: Metric used to select the best combination.

    Returns:
        The fitted ``GridSearchCV`` object (``best_estimator_`` holds the
        winning pipeline).
    """
    cv = get_stratified_kfold(n_splits)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    logger.info("Starting GridSearchCV with %d parameter combinations.", len(param_grid))
    search.fit(X_train, y_train)
    return search


def run_randomized_search(
    pipeline: Pipeline,
    param_distributions: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    n_iter: int = 20,
    scoring: str = "f1",
) -> RandomizedSearchCV:
    """Run a randomized hyperparameter search over the training data.

    Args:
        pipeline: Full preprocessing + model pipeline.
        param_distributions: Hyperparameter search space.
        X_train: Training features.
        y_train: Training target.
        n_splits: Number of cross-validation folds.
        n_iter: Number of parameter settings sampled.
        scoring: Metric used to select the best combination.

    Returns:
        The fitted ``RandomizedSearchCV`` object.
    """
    cv = get_stratified_kfold(n_splits)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
    )
    logger.info("Starting RandomizedSearchCV with n_iter=%d.", n_iter)
    search.fit(X_train, y_train)
    return search


def find_optimal_threshold(
    y_true: pd.Series | np.ndarray, y_proba: np.ndarray
) -> dict[str, float]:
    """Find the probability threshold that maximizes F1 score.

    By default, classifiers use a 0.5 threshold, which is not always
    optimal — especially with class imbalance. This searches a grid of
    thresholds computed on validation/held-out predictions supplied by
    the caller.

    Args:
        y_true: Ground-truth labels.
        y_proba: Predicted probabilities for the positive class.

    Returns:
        Dictionary with the best threshold and the F1 score achieved at
        that threshold.
    """
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in thresholds:
        preds = (y_proba >= threshold).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    return {"threshold": float(best_threshold), "f1_score": float(best_f1)}


def get_scorer(metric: str = "f1"):
    """Return a scikit-learn scorer callable for a given metric name.

    Args:
        metric: One of the keys understood by ``make_scorer``/sklearn's
            built-in scoring strings (e.g. ``"f1"``, ``"roc_auc"``).

    Returns:
        A scorer usable by ``GridSearchCV``/``cross_validate``.
    """
    if metric == "f1":
        return make_scorer(f1_score, zero_division=0)
    return metric
