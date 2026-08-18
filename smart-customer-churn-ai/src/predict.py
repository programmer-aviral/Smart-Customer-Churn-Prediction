"""
predict.py — Load a saved model and generate predictions on new input.
=======================================================================
Responsibilities
----------------
* Load the final trained model from disk.
* Accept new customer data as a dict or DataFrame.
* Apply the same feature engineering steps used during training.
* Return a churn prediction and probability.

Design rules
------------
* This module is the production inference path.
* It must not access training data or labels.
* Feature engineering must mirror exactly what was done during training.
"""

import joblib
import pandas as pd

from src.config import MODELS_DIR
from src.feature_engineering import create_features
from src.utils import check_file_exists, get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_final_model():
    """
    Load the saved final model pipeline from disk.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Fitted model pipeline.

    Raises
    ------
    FileNotFoundError
        If the model has not been trained and saved yet.
    """
    model_path = MODELS_DIR / "churn_model.pkl"
    check_file_exists(model_path, label="Final churn model")
    logger.info(f"Loading model from: {model_path}")
    return joblib.load(model_path)


def load_model_metadata() -> dict:
    """
    Load model metadata (best model name, optimal threshold).

    Returns
    -------
    dict
        Keys: ``best_model``, ``threshold``.
    """
    meta_path = MODELS_DIR / "model_metadata.pkl"
    if not meta_path.is_file():
        logger.warning(
            "model_metadata.pkl not found. Using default threshold 0.5."
        )
        return {"best_model": "Unknown", "threshold": 0.5}
    return joblib.load(meta_path)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def prepare_input(customer_data: dict) -> pd.DataFrame:
    """
    Convert a raw customer data dict into a feature-engineered DataFrame
    ready for model inference.

    Parameters
    ----------
    customer_data : dict
        Keys: ``age``, ``tenure``, ``monthly_bill``, ``support_calls``.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with all engineered features.

    Raises
    ------
    ValueError
        If required fields are missing from ``customer_data``.
    """
    required_fields = ["age", "tenure", "monthly_bill", "support_calls"]
    missing = [f for f in required_fields if f not in customer_data]
    if missing:
        raise ValueError(
            f"Missing required fields: {missing}. "
            f"Provide: {required_fields}"
        )

    # Build a minimal DataFrame that mirrors the training schema
    row = {
        "age":            customer_data["age"],
        "tenure":         customer_data["tenure"],
        "monthly_bill":   customer_data["monthly_bill"],
        "support_calls":  customer_data["support_calls"],
        "churn":          0,  # placeholder — not used in prediction
    }
    df = pd.DataFrame([row])

    # Apply the same feature engineering as training
    df = create_features(df)

    # Drop the dummy target column
    df = df.drop(columns=["churn"], errors="ignore")

    # Drop customer_id if somehow present
    df = df.drop(columns=["customer_id"], errors="ignore")

    return df


def predict_churn(customer_data: dict) -> dict:
    """
    Predict churn for a single customer.

    Parameters
    ----------
    customer_data : dict
        Customer features. See ``prepare_input`` for required keys.

    Returns
    -------
    dict
        ``prediction``: 0 (no churn) or 1 (churn).
        ``probability``: float — probability of churn.
        ``threshold``:   float — threshold used.
        ``model``:       str   — name of the model used.
    """
    pipeline = load_final_model()
    metadata = load_model_metadata()
    threshold: float = metadata.get("threshold", 0.5)
    model_name: str = metadata.get("best_model", "Unknown")

    X = prepare_input(customer_data)
    proba: float = float(pipeline.predict_proba(X)[0, 1])
    prediction: int = int(proba >= threshold)

    result = {
        "prediction":  prediction,
        "probability": round(proba, 4),
        "threshold":   threshold,
        "model":       model_name,
    }
    logger.info(
        f"Prediction: churn={prediction}  prob={proba:.4f}  "
        f"threshold={threshold}  model={model_name}"
    )
    return result


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Predict churn for a batch of customers.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: ``age``, ``tenure``, ``monthly_bill``,
        ``support_calls``. May also contain ``customer_id``.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with two new columns:
        ``churn_probability`` and ``churn_prediction``.
    """
    pipeline = load_final_model()
    metadata = load_model_metadata()
    threshold: float = metadata.get("threshold", 0.5)

    # Feature engineering
    result_df = df.copy()
    if "churn" not in result_df.columns:
        result_df["churn"] = 0  # placeholder

    featured = create_features(result_df)
    drop_cols = ["churn", "customer_id"]
    X = featured.drop(columns=[c for c in drop_cols if c in featured.columns])

    probas = pipeline.predict_proba(X)[:, 1]
    result_df = df.copy()
    result_df["churn_probability"] = probas.round(4)
    result_df["churn_prediction"] = (probas >= threshold).astype(int)

    logger.info(
        f"Batch prediction complete: {len(result_df):,} records.  "
        f"Predicted churn rate: {result_df['churn_prediction'].mean():.2%}"
    )
    return result_df
