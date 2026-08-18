"""Project-wide configuration: paths, constants, and settings.

Centralizing configuration here avoids hardcoded paths scattered across
the codebase and makes the project portable across machines.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project metadata
# ---------------------------------------------------------------------------
PROJECT_NAME = "Smart Customer Churn AI"

# ---------------------------------------------------------------------------
# Paths (all relative to the project root, resolved via pathlib)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR = PROJECT_ROOT / "logs"

# Default file names — adjust once the real dataset is chosen.
RAW_DATASET_FILENAME = "customer_churn_raw.csv"
PROCESSED_DATASET_FILENAME = "customer_churn_processed.csv"
MODEL_FILENAME = "churn_model.pkl"

RAW_DATASET_PATH = RAW_DATA_DIR / RAW_DATASET_FILENAME
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / PROCESSED_DATASET_FILENAME
MODEL_PATH = MODELS_DIR / MODEL_FILENAME

# ---------------------------------------------------------------------------
# ML constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Name of the binary target column in the churn dataset.
# Update this once the real dataset schema is known.
TARGET_COLUMN = "churn"

# ---------------------------------------------------------------------------
# Environment variables (loaded from .env if python-dotenv is used)
# ---------------------------------------------------------------------------
APP_ENV = os.getenv("APP_ENV", "development")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def ensure_directories() -> None:
    """Create all project directories if they do not already exist.

    This is safe to call multiple times and never deletes anything.
    """
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
