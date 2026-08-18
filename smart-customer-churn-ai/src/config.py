"""
config.py — Project-wide configuration, paths, and constants.
=============================================================
All paths are derived from the project root so the project remains
portable — no hardcoded absolute paths anywhere.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project root — the directory that contains main.py
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Directory paths
# ---------------------------------------------------------------------------
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# ---------------------------------------------------------------------------
# Key file paths
# ---------------------------------------------------------------------------
RAW_DATA_PATH: Path = RAW_DATA_DIR / "churn_raw.csv"
PROCESSED_DATA_PATH: Path = PROCESSED_DATA_DIR / "churn_processed.csv"
MODEL_PATH: Path = MODELS_DIR / "churn_model.pkl"
LOG_PATH: Path = LOGS_DIR / "pipeline.log"

# ---------------------------------------------------------------------------
# Data schema — expected columns in the raw dataset
# ---------------------------------------------------------------------------
EXPECTED_COLUMNS: list[str] = [
    "customer_id",
    "age",
    "tenure",
    "monthly_bill",
    "support_calls",
    "churn",
]

TARGET_COLUMN: str = "churn"

FEATURE_COLUMNS: list[str] = [
    col for col in EXPECTED_COLUMNS if col not in ("customer_id", TARGET_COLUMN)
]

# ---------------------------------------------------------------------------
# ML configuration
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.2
VALIDATION_SIZE: float = 0.1   # fraction of train set used for val (future)
RANDOM_STATE: int = 42
CV_FOLDS: int = 5

# Threshold used during final inference (optimised during Phase 4)
DEFAULT_THRESHOLD: float = 0.5

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
