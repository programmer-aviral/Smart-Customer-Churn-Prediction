"""
optimize.py — Cross-validation, hyperparameter tuning, class imbalance,
              threshold optimization, and final model selection.
=========================================================================
Responsibilities
----------------
* Cross-validate baseline models on training data only.
* Run GridSearchCV and RandomizedSearchCV to tune hyperparameters.
* Handle class imbalance with SMOTE (inside CV folds — never on raw data).
* Optimize the decision threshold using the validation portion of training data.
* Compare models and select the best one.

Design rules
------------
* SMOTE is applied ONLY inside the imblearn Pipeline — never on the full dataset.
* GridSearchCV / RandomizedSearchCV fit is performed on X_train, y_train only.
* Test set (X_test, y_test) is never used or seen here.
* All random states come from config.RANDOM_STATE.
"""

from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
)
from src.feature_engineering import build_preprocessor
from src.utils import ensure_dir, format_metrics, get_logger, timer

matplotlib.use("Agg")
logger = get_logger(__name__)

# Scoring metrics used throughout cross-validation
CV_SCORING = {
    "accuracy":  "accuracy",
    "precision": "precision",
    "recall":    "recall",
    "f1":        "f1",
    "roc_auc":   "roc_auc",
}


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

@timer
def cross_validate_models(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
) -> pd.DataFrame:
    """
    Cross-validate multiple fitted pipelines on the training data.

    Parameters
    ----------
    models : dict[str, Pipeline]
        Model name → fitted (or unfitted) pipeline.
        If fitted, cv will re-fit inside each fold automatically.
    X_train : pd.DataFrame
    y_train : pd.Series
    cv_folds : int

    Returns
    -------
    pd.DataFrame
        Mean CV scores per model, across all folds.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for name, pipeline in models.items():
        logger.info(f"Cross-validating: {name} ({cv_folds} folds)...")
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=CV_SCORING,
            return_train_score=False,
            n_jobs=-1,
        )
        row = {"Model": name}
        for metric, key in CV_SCORING.items():
            fold_scores = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = fold_scores.mean()
            row[f"{metric}_std"] = fold_scores.std()
            logger.info(
                f"  {metric:<10} mean={fold_scores.mean():.4f}  "
                f"std={fold_scores.std():.4f}"
            )
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")
    logger.info(f"\nCV Summary:\n{df.to_string()}")
    return df


# ---------------------------------------------------------------------------
# SMOTE pipeline (class imbalance)
# ---------------------------------------------------------------------------

def build_smote_pipeline(
    classifier,
    numeric_features: list[str],
    random_state: int = RANDOM_STATE,
) -> ImbPipeline:
    """
    Build an imbalanced-learn Pipeline that applies SMOTE inside each CV fold.

    SMOTE oversample is performed AFTER the train split within each fold,
    ensuring the validation fold is never contaminated with synthetic samples.

    Parameters
    ----------
    classifier : sklearn estimator
    numeric_features : list[str]
    random_state : int

    Returns
    -------
    imblearn.pipeline.Pipeline
    """
    preprocessor = build_preprocessor(numeric_features)
    return ImbPipeline(steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=random_state)),
        ("classifier", classifier),
    ])


# ---------------------------------------------------------------------------
# Hyperparameter search grids
# ---------------------------------------------------------------------------

def get_param_grids() -> dict[str, dict]:
    """
    Return parameter grids for GridSearchCV and RandomizedSearchCV.

    Keys match the pipeline step name (``classifier__<param>``).

    Returns
    -------
    dict[str, dict]
        Model name → parameter grid.
    """
    return {
        "Logistic Regression": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "classifier__penalty": ["l2"],
            "classifier__solver": ["lbfgs", "liblinear"],
        },
        "Random Forest": {
            "classifier__n_estimators": [50, 100, 200],
            "classifier__max_depth": [None, 5, 10, 20],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
        "Gradient Boosting": {
            "classifier__n_estimators": [50, 100, 200],
            "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "classifier__max_depth": [3, 5, 7],
            "classifier__subsample": [0.8, 1.0],
        },
        "XGBoost": {
            "classifier__n_estimators": [50, 100, 200],
            "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "classifier__max_depth": [3, 5, 7],
            "classifier__subsample": [0.7, 0.9, 1.0],
            "classifier__colsample_bytree": [0.7, 0.9, 1.0],
        },
    }


# ---------------------------------------------------------------------------
# GridSearchCV
# ---------------------------------------------------------------------------

@timer
def run_grid_search(
    pipeline: Pipeline,
    param_grid: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
    scoring: str = "f1",
) -> GridSearchCV:
    """
    Run an exhaustive GridSearchCV on the training data.

    Parameters
    ----------
    pipeline : Pipeline
        Unfitted sklearn Pipeline.
    param_grid : dict
        Parameters to search.
    X_train : pd.DataFrame
    y_train : pd.Series
    cv_folds : int
    scoring : str
        Primary metric for selecting the best parameters.

    Returns
    -------
    GridSearchCV
        Fitted GridSearchCV object.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    logger.info(
        f"GridSearchCV: scoring='{scoring}', folds={cv_folds}, "
        f"combinations={_count_combinations(param_grid)}"
    )
    search.fit(X_train, y_train)
    logger.info(f"Best params:  {search.best_params_}")
    logger.info(f"Best CV {scoring}: {search.best_score_:.4f}")
    return search


# ---------------------------------------------------------------------------
# RandomizedSearchCV
# ---------------------------------------------------------------------------

@timer
def run_random_search(
    pipeline: Pipeline,
    param_distributions: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 30,
    cv_folds: int = CV_FOLDS,
    scoring: str = "f1",
) -> RandomizedSearchCV:
    """
    Run a RandomizedSearchCV on the training data.

    Preferred over GridSearchCV when the search space is large.

    Parameters
    ----------
    pipeline : Pipeline
        Unfitted sklearn Pipeline.
    param_distributions : dict
        Parameter distributions to sample from.
    X_train : pd.DataFrame
    y_train : pd.Series
    n_iter : int
        Number of random parameter combinations to try.
    cv_folds : int
    scoring : str

    Returns
    -------
    RandomizedSearchCV
        Fitted RandomizedSearchCV object.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
        random_state=RANDOM_STATE,
    )
    logger.info(
        f"RandomizedSearchCV: scoring='{scoring}', folds={cv_folds}, "
        f"n_iter={n_iter}"
    )
    search.fit(X_train, y_train)
    logger.info(f"Best params:  {search.best_params_}")
    logger.info(f"Best CV {scoring}: {search.best_score_:.4f}")
    return search


# ---------------------------------------------------------------------------
# Threshold optimization
# ---------------------------------------------------------------------------

@timer
def optimize_threshold(
    pipeline: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    metric: str = "f1",
    thresholds: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    """
    Find the decision threshold that maximises a given metric on validation data.

    The threshold is searched on validation data (a held-out portion of the
    training set), NOT on the test set.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline.
    X_val : pd.DataFrame
        Validation features (subset of training data).
    y_val : pd.Series
        Validation labels.
    metric : str
        Metric to maximise: ``'f1'``, ``'precision'``, or ``'recall'``.
    thresholds : np.ndarray or None
        Thresholds to evaluate. Defaults to 0.05 → 0.95 in steps of 0.01.

    Returns
    -------
    tuple[float, dict[str, float]]
        (best_threshold, metrics_at_best_threshold)
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.01)

    y_proba: np.ndarray = pipeline.predict_proba(X_val)[:, 1]

    metric_fn = {
        "f1":        lambda yt, yp: f1_score(yt, yp, zero_division=0),
        "precision": lambda yt, yp: precision_score(yt, yp, zero_division=0),
        "recall":    lambda yt, yp: recall_score(yt, yp, zero_division=0),
    }

    if metric not in metric_fn:
        raise ValueError(f"Unsupported metric '{metric}'. Choose: {list(metric_fn)}")

    from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: F811

    best_score = -1.0
    best_threshold = 0.5
    records = []

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        score = metric_fn[metric](y_val, y_pred)
        records.append({"threshold": t, metric: score})
        if score > best_score:
            best_score = score
            best_threshold = float(t)

    logger.info(f"Best threshold ({metric}={best_score:.4f}): {best_threshold:.2f}")

    # Plot threshold vs metric
    _plot_threshold_curve(records, metric, best_threshold)

    best_y_pred = (y_proba >= best_threshold).astype(int)
    from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: F811
    result_metrics = {
        "threshold": best_threshold,
        "accuracy":  accuracy_score(y_val, best_y_pred),
        metric:      best_score,
        "roc_auc":   roc_auc_score(y_val, y_proba),
    }
    return best_threshold, result_metrics


def _plot_threshold_curve(
    records: list[dict],
    metric: str,
    best_threshold: float,
    save_dir: Path = FIGURES_DIR,
) -> None:
    """Save a threshold vs. metric curve plot."""
    ensure_dir(save_dir)
    save_path = save_dir / f"threshold_optimization_{metric}.png"

    df = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["threshold"], df[metric], lw=2)
    ax.axvline(best_threshold, color="red", linestyle="--", label=f"Best={best_threshold:.2f}")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"Threshold Optimisation — {metric.upper()}", fontsize=13)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info(f"Threshold curve saved: {save_path}")


# ---------------------------------------------------------------------------
# Model comparison and selection
# ---------------------------------------------------------------------------

def select_best_model(
    cv_results: pd.DataFrame,
    primary_metric: str = "f1_mean",
    min_auc: float = 0.70,
) -> str:
    """
    Select the best model name from cross-validation results.

    Selection criteria (in priority order)
    ---------------------------------------
    1. Filter: ROC-AUC mean ≥ ``min_auc``.
    2. Sort: by ``primary_metric`` descending.
    3. Tie-break: lowest standard deviation (stability).

    Parameters
    ----------
    cv_results : pd.DataFrame
        Output of ``cross_validate_models``.
    primary_metric : str
        Column used as the primary ranking metric.
    min_auc : float
        Minimum acceptable ROC-AUC mean to be considered.

    Returns
    -------
    str
        Name of the selected best model.

    Raises
    ------
    ValueError
        If no model passes the minimum AUC filter.
    """
    filtered = cv_results[cv_results["roc_auc_mean"] >= min_auc]
    if filtered.empty:
        raise ValueError(
            f"No model achieved ROC-AUC ≥ {min_auc}. "
            "Consider relaxing the threshold or improving the data."
        )

    std_col = primary_metric.replace("_mean", "_std")
    sorted_df = filtered.sort_values(
        by=[primary_metric, std_col],
        ascending=[False, True],
    )
    best_name: str = sorted_df.index[0]
    logger.info(
        f"Best model selected: '{best_name}' "
        f"({primary_metric}={sorted_df.loc[best_name, primary_metric]:.4f})"
    )
    return best_name


# ---------------------------------------------------------------------------
# Full optimization pipeline (entry point)
# ---------------------------------------------------------------------------

@timer
def run_optimization_pipeline() -> None:
    """
    Full Phase 4 optimization pipeline.

    Steps
    -----
    1. Load training data and saved baseline models.
    2. Cross-validate all baselines.
    3. Select best candidate for tuning.
    4. Run GridSearchCV / RandomizedSearchCV on best candidate.
    5. Optimize decision threshold.
    6. Save the final tuned model.

    Notes
    -----
    The test set is never loaded or used here.
    """
    logger.info("=" * 60)
    logger.info("Starting optimization pipeline")
    logger.info("=" * 60)

    # Load train data (processed, already split in train.py)
    # We reload the feature matrix by re-running the feature step
    # so this module does not depend on in-memory state from train.py.
    from src.data_processing import load_processed_data
    from src.feature_engineering import split_features_target
    from src.train import split_data, build_pipeline, get_baseline_models

    df = load_processed_data()
    X, y = split_features_target(df)
    X_train, _X_test, y_train, _y_test = split_data(X, y)
    numeric_features = list(X_train.columns)

    # Load baseline pipelines from disk
    model_files = {
        "Logistic Regression":  "logistic_regression.pkl",
        "Random Forest":        "random_forest.pkl",
        "Gradient Boosting":    "gradient_boosting.pkl",
        "XGBoost":              "xgboost.pkl",
    }
    baseline_pipelines: dict[str, Pipeline] = {}
    for name, fname in model_files.items():
        fpath = MODELS_DIR / fname
        if fpath.is_file():
            baseline_pipelines[name] = joblib.load(fpath)
            logger.info(f"Loaded baseline: {name}")
        else:
            logger.warning(f"Baseline model not found, rebuilding: {fname}")
            classifiers = get_baseline_models()
            baseline_pipelines[name] = build_pipeline(classifiers[name], numeric_features)

    # Cross-validate baselines
    cv_results = cross_validate_models(baseline_pipelines, X_train, y_train)
    cv_results.to_csv(FIGURES_DIR.parent / "cv_results.csv")
    logger.info("CV results saved to reports/cv_results.csv")

    # Select best model for tuning
    best_name = select_best_model(cv_results)

    # Hyperparameter search on the best model
    grids = get_param_grids()
    if best_name in grids:
        param_grid = grids[best_name]
        best_pipeline = baseline_pipelines[best_name]
        n_combinations = _count_combinations(param_grid)

        if n_combinations <= 50:
            logger.info(f"Using GridSearchCV ({n_combinations} combinations).")
            search = run_grid_search(best_pipeline, param_grid, X_train, y_train)
        else:
            logger.info(f"Using RandomizedSearchCV (grid too large: {n_combinations}).")
            search = run_random_search(best_pipeline, param_grid, X_train, y_train)

        tuned_pipeline = search.best_estimator_
    else:
        logger.warning(f"No param grid for '{best_name}'. Using baseline.")
        tuned_pipeline = baseline_pipelines[best_name]

    # Threshold optimization on a validation slice of the training set
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
    tuned_pipeline.fit(X_tr, y_tr)  # refit on sub-train
    best_threshold, threshold_metrics = optimize_threshold(tuned_pipeline, X_val, y_val)
    logger.info(f"Threshold metrics on validation set: {threshold_metrics}")

    # Save tuned model + metadata
    ensure_dir(MODELS_DIR)
    joblib.dump(tuned_pipeline, MODELS_DIR / "churn_model.pkl")
    joblib.dump(
        {"best_model": best_name, "threshold": best_threshold},
        MODELS_DIR / "model_metadata.pkl",
    )
    logger.info(
        f"Final model saved to models/churn_model.pkl  "
        f"(threshold={best_threshold:.2f})"
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _count_combinations(param_grid: dict) -> int:
    """Return the total number of combinations in a parameter grid."""
    count = 1
    for values in param_grid.values():
        count *= len(values)
    return count


if __name__ == "__main__":
    run_optimization_pipeline()
