"""
evaluate.py — Model evaluation on the held-out test set.
=========================================================
Responsibilities
----------------
* Compute classification metrics: accuracy, precision, recall, F1, ROC-AUC.
* Plot confusion matrix.
* Plot ROC curve.
* Generate and save evaluation reports.

Design rules
------------
* The test set is used ONLY here — never in training or cross-validation.
* All plots are saved to reports/figures/, never displayed interactively.
* Metrics are computed from the actual model predictions, never fabricated.
"""

from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
from sklearn.pipeline import Pipeline

from src.config import FIGURES_DIR, MODELS_DIR
from src.utils import ensure_dir, format_metrics, get_logger, timer

# Use non-interactive backend so plots save without a display
matplotlib.use("Agg")

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Compute a full set of binary classification metrics.

    Parameters
    ----------
    y_true : pd.Series
        Ground-truth labels from the test set.
    y_pred : np.ndarray
        Hard class predictions (0 / 1) at ``threshold``.
    y_proba : np.ndarray
        Predicted probabilities for the positive class.
    threshold : float
        Decision threshold applied to produce ``y_pred``.

    Returns
    -------
    dict[str, float]
        Metric name → value.
    """
    return {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "F1":        f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_true, y_proba),
        "Threshold": threshold,
    }


def predict_with_threshold(
    pipeline: Pipeline,
    X: pd.DataFrame,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate class predictions and probabilities at a given threshold.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted sklearn Pipeline.
    X : pd.DataFrame
        Feature matrix.
    threshold : float
        Probability cutoff for the positive class.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (y_pred, y_proba) — hard predictions and positive-class probabilities.
    """
    y_proba: np.ndarray = pipeline.predict_proba(X)[:, 1]
    y_pred: np.ndarray = (y_proba >= threshold).astype(int)
    return y_pred, y_proba


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    save_dir: Path = FIGURES_DIR,
) -> Path:
    """
    Plot and save a confusion matrix heatmap.

    Parameters
    ----------
    y_true : pd.Series
    y_pred : np.ndarray
    model_name : str
        Used in the plot title and filename.
    save_dir : Path

    Returns
    -------
    Path
        Path to the saved figure.
    """
    ensure_dir(save_dir)
    safe = model_name.lower().replace(" ", "_")
    save_path = save_dir / f"confusion_matrix_{safe}.png"

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, pad=12)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"Confusion matrix saved: {save_path}")
    return save_path


def plot_roc_curve(
    y_true: pd.Series,
    y_proba: np.ndarray,
    model_name: str,
    save_dir: Path = FIGURES_DIR,
) -> Path:
    """
    Plot and save the ROC curve.

    Parameters
    ----------
    y_true : pd.Series
    y_proba : np.ndarray
        Positive-class probabilities.
    model_name : str
    save_dir : Path

    Returns
    -------
    Path
        Path to the saved figure.
    """
    ensure_dir(save_dir)
    safe = model_name.lower().replace(" ", "_")
    save_path = save_dir / f"roc_curve_{safe}.png"

    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax, name=model_name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier")
    ax.set_title(f"ROC Curve — {model_name}", fontsize=13, pad=12)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"ROC curve saved: {save_path}")
    return save_path


def plot_feature_importance(
    pipeline: Pipeline,
    feature_names: list[str],
    model_name: str,
    top_n: int = 15,
    save_dir: Path = FIGURES_DIR,
) -> Path | None:
    """
    Plot feature importances for tree-based models.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline with a classifier that exposes ``feature_importances_``.
    feature_names : list[str]
        Names of features in the same order as the model sees them.
    model_name : str
    top_n : int
        Maximum number of features to display.
    save_dir : Path

    Returns
    -------
    Path or None
        Path to the saved figure, or None if the model does not support it.
    """
    classifier = pipeline.named_steps["classifier"]

    if not hasattr(classifier, "feature_importances_"):
        logger.info(
            f"{model_name} does not expose feature_importances_ — skipping plot."
        )
        return None

    ensure_dir(save_dir)
    safe = model_name.lower().replace(" ", "_")
    save_path = save_dir / f"feature_importance_{safe}.png"

    importances = classifier.feature_importances_
    n = min(top_n, len(feature_names))
    indices = np.argsort(importances)[-n:][::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(8, max(4, n * 0.4)))
    ax.barh(range(n), sorted_importances[::-1], align="center")
    ax.set_yticks(range(n))
    ax.set_yticklabels(sorted_features[::-1])
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Feature Importance — {model_name}", fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"Feature importance plot saved: {save_path}")
    return save_path


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

@timer
def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Evaluate a single fitted model on the test set.

    Generates: metrics dict, confusion matrix plot, ROC curve plot,
    feature importance plot (if applicable), and a printed report.

    Parameters
    ----------
    pipeline : Pipeline
    X_test : pd.DataFrame
    y_test : pd.Series
    model_name : str
    threshold : float

    Returns
    -------
    dict[str, float]
        Evaluation metrics.
    """
    logger.info(f"Evaluating: {model_name} (threshold={threshold})")

    y_pred, y_proba = predict_with_threshold(pipeline, X_test, threshold)
    metrics = compute_metrics(y_test, y_pred, y_proba, threshold)

    logger.info(format_metrics(metrics))

    # Detailed sklearn report
    report = classification_report(
        y_test, y_pred,
        target_names=["No Churn", "Churn"],
    )
    logger.info(f"\n{report}")

    # Plots
    plot_confusion_matrix(y_test, y_pred, model_name)
    plot_roc_curve(y_test, y_proba, model_name)

    feature_names = list(X_test.columns)
    plot_feature_importance(pipeline, feature_names, model_name)

    return metrics


@timer
def evaluate_all_models(
    fitted_models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Evaluate all trained models on the test set and return a comparison table.

    Parameters
    ----------
    fitted_models : dict[str, Pipeline]
        Model name → fitted pipeline.
    X_test : pd.DataFrame
    y_test : pd.Series

    Returns
    -------
    pd.DataFrame
        One row per model, columns = metrics.
    """
    rows = []
    for name, pipeline in fitted_models.items():
        metrics = evaluate_model(pipeline, X_test, y_test, name)
        rows.append({"Model": name, **metrics})

    comparison = pd.DataFrame(rows).set_index("Model")
    logger.info(f"\nModel comparison:\n{comparison.to_string()}")

    # Save comparison table
    ensure_dir(FIGURES_DIR.parent)
    comparison.to_csv(FIGURES_DIR.parent / "model_comparison.csv")
    logger.info("Model comparison saved to reports/model_comparison.csv")

    return comparison


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

@timer
def run_evaluation_pipeline() -> pd.DataFrame:
    """
    Load saved models and the locked test set, evaluate all models.

    Returns
    -------
    pd.DataFrame
        Model comparison table.
    """
    logger.info("=" * 60)
    logger.info("Starting evaluation pipeline")
    logger.info("=" * 60)

    # Load the locked test set
    test_path = MODELS_DIR / "test_set.pkl"
    if not test_path.is_file():
        raise FileNotFoundError(
            "test_set.pkl not found. Run src.train first."
        )
    X_test, y_test = joblib.load(test_path)

    # Load all saved model files
    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Random Forest": "random_forest.pkl",
        "Gradient Boosting": "gradient_boosting.pkl",
        "XGBoost": "xgboost.pkl",
    }
    fitted_models: dict[str, Pipeline] = {}
    for name, fname in model_files.items():
        fpath = MODELS_DIR / fname
        if fpath.is_file():
            fitted_models[name] = joblib.load(fpath)
            logger.info(f"Loaded: {name}")
        else:
            logger.warning(f"Model file not found, skipping: {fname}")

    if not fitted_models:
        raise RuntimeError("No models found. Run src.train first.")

    return evaluate_all_models(fitted_models, X_test, y_test)


if __name__ == "__main__":
    run_evaluation_pipeline()
