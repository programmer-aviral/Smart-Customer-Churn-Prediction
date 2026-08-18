"""
train.py — Model training pipeline.
=====================================
Responsibilities
----------------
* Split data into train / test sets (test set is locked away until evaluate.py).
* Build scikit-learn Pipelines (preprocessor + classifier).
* Train baseline and tuned models.
* Persist trained models to disk.

Design rules
------------
* Preprocessing is ALWAYS inside the Pipeline — fitted on training data only.
* The test split is returned but NOT used for any model decisions here.
* Random states are controlled via config.RANDOM_STATE for reproducibility.
* SMOTE (if used) must be applied only inside CV folds — see optimize.py.
"""

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_processing import clean_data, load_raw_data, save_processed_data
from src.feature_engineering import (
    build_preprocessor,
    create_features,
    split_features_target,
)
from src.utils import ensure_dir, get_logger, timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split features and target into training and test sets.

    The test set is returned to the caller and must NOT be used until
    final evaluation in evaluate.py.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    test_size : float
        Fraction of data reserved for testing.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,  # preserve class proportions
    )
    logger.info(
        f"Train set: {len(X_train):,} rows | "
        f"Test set: {len(X_test):,} rows | "
        f"Churn rate (train): {y_train.mean():.2%} | "
        f"Churn rate (test):  {y_test.mean():.2%}"
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Pipeline builders
# ---------------------------------------------------------------------------

def build_pipeline(classifier, numeric_features: list[str]) -> Pipeline:
    """
    Wrap a classifier inside a preprocessing + classification Pipeline.

    Using a Pipeline guarantees that the preprocessor is fit only on
    training data, even inside cross-validation folds.

    Parameters
    ----------
    classifier : sklearn estimator
        An unfitted classifier compatible with the sklearn API.
    numeric_features : list[str]
        Numeric feature names to be scaled.

    Returns
    -------
    sklearn.pipeline.Pipeline
    """
    preprocessor = build_preprocessor(numeric_features)
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def get_baseline_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """
    Return a dictionary of unfitted baseline classifiers.

    These are used for initial comparison before hyperparameter tuning.

    Parameters
    ----------
    random_state : int

    Returns
    -------
    dict[str, sklearn estimator]
        Model name → unfitted classifier.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=random_state,
            verbosity=0,
        ),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@timer
def train_model(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """
    Fit a Pipeline on the training data.

    Parameters
    ----------
    pipeline : Pipeline
        Unfitted sklearn Pipeline (preprocessor + classifier).
    X_train : pd.DataFrame
        Training feature matrix.
    y_train : pd.Series
        Training target vector.

    Returns
    -------
    Pipeline
        Fitted pipeline.
    """
    logger.info(
        f"Training: {pipeline.named_steps['classifier'].__class__.__name__} "
        f"on {len(X_train):,} samples..."
    )
    pipeline.fit(X_train, y_train)
    return pipeline


@timer
def train_all_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list[str],
    random_state: int = RANDOM_STATE,
) -> dict[str, Pipeline]:
    """
    Train all baseline models and return fitted pipelines.

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series
    numeric_features : list[str]
        Feature columns to pass to the preprocessor.
    random_state : int

    Returns
    -------
    dict[str, Pipeline]
        Model name → fitted pipeline.
    """
    models = get_baseline_models(random_state)
    fitted: dict[str, Pipeline] = {}

    for name, classifier in models.items():
        logger.info(f"--- Training baseline: {name} ---")
        pipeline = build_pipeline(classifier, numeric_features)
        fitted[name] = train_model(pipeline, X_train, y_train)

    logger.info(f"All {len(fitted)} baseline models trained.")
    return fitted


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_model(pipeline: Pipeline, filename: str) -> None:
    """
    Persist a fitted pipeline to the models directory using joblib.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted sklearn Pipeline to save.
    filename : str
        File name (e.g. ``'churn_model.pkl'``).
    """
    ensure_dir(MODELS_DIR)
    path = MODELS_DIR / filename
    joblib.dump(pipeline, path)
    logger.info(f"Model saved to: {path}")


def load_model(filename: str) -> Pipeline:
    """
    Load a fitted pipeline from the models directory.

    Parameters
    ----------
    filename : str
        File name (e.g. ``'churn_model.pkl'``).

    Returns
    -------
    Pipeline
        Fitted sklearn Pipeline.

    Raises
    ------
    FileNotFoundError
    """
    path = MODELS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            "Train and save a model first."
        )
    logger.info(f"Loading model from: {path}")
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Full training run (entry point)
# ---------------------------------------------------------------------------

@timer
def run_training_pipeline() -> dict[str, Pipeline]:
    """
    End-to-end training pipeline.

    Steps
    -----
    1. Load and clean raw data.
    2. Create features.
    3. Save processed data.
    4. Split into train / test.
    5. Train all baseline models.
    6. Save each fitted pipeline.

    Returns
    -------
    dict[str, Pipeline]
        All fitted model pipelines, keyed by model name.

    Notes
    -----
    This function returns (X_test, y_test) implicitly via the saved models;
    to evaluate, run ``evaluate.py`` which loads both models and the test set.
    The test set is NOT evaluated here to prevent information leakage into
    the model selection process.
    """
    logger.info("=" * 60)
    logger.info("Starting Smart Customer Churn AI training pipeline")
    logger.info("=" * 60)

    # 1. Load & clean
    raw_df = load_raw_data()
    clean_df = clean_data(raw_df)

    # 2. Feature engineering
    featured_df = create_features(clean_df)
    save_processed_data(featured_df)

    # 3. Split features / target
    X, y = split_features_target(featured_df)
    numeric_features = list(X.columns)

    # 4. Train / test split — test set is NOT touched after this point
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 5. Save test set for final evaluation (no model sees this until evaluate.py)
    ensure_dir(MODELS_DIR)
    joblib.dump((X_test, y_test), MODELS_DIR / "test_set.pkl")
    logger.info("Test set saved to models/test_set.pkl (locked until final eval).")

    # 6. Train all baselines
    fitted_models = train_all_baselines(X_train, y_train, numeric_features)

    # 7. Save all models
    for name, pipeline in fitted_models.items():
        safe_name = name.lower().replace(" ", "_")
        save_model(pipeline, f"{safe_name}.pkl")

    logger.info("Training pipeline complete.")
    return fitted_models


if __name__ == "__main__":
    run_training_pipeline()
