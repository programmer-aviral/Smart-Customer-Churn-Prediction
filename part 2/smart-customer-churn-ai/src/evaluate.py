"""Model evaluation: metrics, confusion matrix, ROC-AUC, and reports.

Every function here operates on data and predictions passed in by the
caller — this module never loads or splits data itself, so it cannot
accidentally be used against the wrong split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils import get_logger

logger = get_logger(__name__)


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard binary classification metrics.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted class labels.
        y_proba: Predicted probabilities for the positive class, needed
            for ROC-AUC. If ``None``, ROC-AUC is omitted.

    Returns:
        Dictionary with accuracy, precision, recall, f1, and (optionally)
        roc_auc. All values are real, computed metrics — never hardcoded.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except ValueError as exc:
            logger.warning("Could not compute ROC-AUC: %s", exc)

    return metrics


def get_confusion_matrix(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray
) -> np.ndarray:
    """Return the confusion matrix as a NumPy array.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted class labels.

    Returns:
        A 2x2 confusion matrix (for binary classification).
    """
    return confusion_matrix(y_true, y_pred)


def get_classification_report(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray
) -> str:
    """Return the sklearn text classification report.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted class labels.

    Returns:
        Formatted classification report string.
    """
    return classification_report(y_true, y_pred, zero_division=0)


def save_confusion_matrix_plot(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    labels: list[Any] | None = None,
) -> None:
    """Render and save a confusion matrix plot to disk.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted class labels.
        output_path: Where to save the PNG figure.
        labels: Optional display labels for the classes.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    display = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=labels
    )
    display.figure_.savefig(output_path, bbox_inches="tight")
    logger.info("Saved confusion matrix plot to %s", output_path)


def save_roc_curve_plot(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    output_path: Path,
) -> None:
    """Render and save an ROC curve plot to disk.

    Args:
        y_true: Ground-truth labels.
        y_proba: Predicted probabilities for the positive class.
        output_path: Where to save the PNG figure.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    display = RocCurveDisplay.from_predictions(y_true, y_proba)
    display.figure_.savefig(output_path, bbox_inches="tight")
    logger.info("Saved ROC curve plot to %s", output_path)


def build_metrics_report(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Combine metrics from multiple models into a single comparison table.

    Args:
        results: Mapping of model name -> metrics dict (as returned by
            :func:`compute_classification_metrics`).

    Returns:
        A DataFrame with one row per model, sorted by F1 score descending.
    """
    report = pd.DataFrame.from_dict(results, orient="index")
    if "f1_score" in report.columns:
        report = report.sort_values("f1_score", ascending=False)
    return report
