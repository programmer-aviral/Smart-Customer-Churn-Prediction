"""Business logic layer connecting the API to the ML model.

This module wraps src.predict so the FastAPI route handlers in
api/main.py stay thin. It does not fabricate predictions: if no trained
model is available yet, callers receive a clear error instead of a fake
result.
"""

from __future__ import annotations

import pandas as pd

from api.schemas import ChurnPredictionRequest
from src.predict import load_trained_model, predict, predict_proba

_model_cache = None


def get_model():
    """Load and cache the trained model pipeline.

    Returns:
        The cached, fitted model pipeline.

    Raises:
        FileNotFoundError: If no trained model has been saved yet.
    """
    global _model_cache
    if _model_cache is None:
        _model_cache = load_trained_model()
    return _model_cache


def predict_churn(request: ChurnPredictionRequest) -> dict:
    """Run a churn prediction for a single customer.

    Args:
        request: Validated input payload.

    Returns:
        Dictionary with ``churn_prediction`` and ``churn_probability``.

    Raises:
        FileNotFoundError: If no trained model is available yet.
    """
    model = get_model()

    input_df = pd.DataFrame(
        [
            {
                "age": request.age,
                "tenure": request.tenure,
                "monthly_bill": request.monthly_bill,
                "support_calls": request.support_calls,
            }
        ]
    )

    prediction = int(predict(model, input_df)[0])
    probability = float(predict_proba(model, input_df)[0])

    return {"churn_prediction": prediction, "churn_probability": probability}


def is_model_available() -> bool:
    """Check whether a trained model can currently be loaded.

    Returns:
        ``True`` if a model file exists and loads successfully, else
        ``False``.
    """
    try:
        get_model()
        return True
    except FileNotFoundError:
        return False
