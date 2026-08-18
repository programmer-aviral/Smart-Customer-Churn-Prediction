"""Load a trained model and generate predictions on new input data.

This module does not train anything — it only consumes an already
trained pipeline saved via :func:`src.utils.save_object`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import MODEL_PATH
from src.utils import get_logger, load_object

logger = get_logger(__name__)


def load_trained_model(model_path: Path = MODEL_PATH):
    """Load a previously trained and saved model pipeline.

    Args:
        model_path: Path to the serialized model file.

    Returns:
        The fitted scikit-learn pipeline/model.

    Raises:
        FileNotFoundError: If no trained model exists yet at
            ``model_path``. This is expected until Phase 4 training has
            been run against a real dataset.
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"No trained model found at '{model_path}'. Train a model "
            "first (see notebooks/05_model_evaluation_optimization.ipynb "
            "or src/train.py)."
        )
    return load_object(model_path)


def predict(model, X_new: pd.DataFrame) -> np.ndarray:
    """Generate class predictions for new input rows.

    Args:
        model: A fitted pipeline/model with a ``predict`` method.
        X_new: New feature rows, with the same columns used at training
            time.

    Returns:
        Array of predicted class labels.
    """
    return model.predict(X_new)


def predict_proba(model, X_new: pd.DataFrame) -> np.ndarray:
    """Generate churn probabilities for new input rows.

    Args:
        model: A fitted pipeline/model with a ``predict_proba`` method.
        X_new: New feature rows, with the same columns used at training
            time.

    Returns:
        Array of probabilities for the positive (churn) class.

    Raises:
        AttributeError: If the model does not support ``predict_proba``.
    """
    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            f"Model of type {type(model).__name__} does not support "
            "predict_proba()."
        )
    return model.predict_proba(X_new)[:, 1]
