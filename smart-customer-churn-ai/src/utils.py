"""
utils.py — Shared helper utilities.
====================================
Reusable functions that are not specific to any single pipeline stage.
Import from here to avoid duplicating logic across modules.
"""

import logging
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from src.config import LOG_FORMAT, LOG_DATE_FORMAT, LOG_PATH


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, log_to_file: bool = False) -> logging.Logger:
    """
    Create and return a named logger.

    Parameters
    ----------
    name : str
        Logger name, typically ``__name__`` of the calling module.
    log_to_file : bool
        If True, also write logs to ``LOG_PATH`` in addition to stdout.

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger  # already configured — avoid adding duplicate handlers

    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Optional file handler
    if log_to_file:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------------------
# Timing decorator
# ---------------------------------------------------------------------------

def timer(func: Callable) -> Callable:
    """
    Decorator that logs how long a function takes to execute.

    Usage
    -----
    @timer
    def my_function():
        ...
    """
    logger = get_logger(func.__module__)

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"{func.__name__} completed in {elapsed:.2f}s")
        return result

    return wrapper


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path) -> Path:
    """
    Create a directory (and any parents) if it does not already exist.

    Parameters
    ----------
    path : Path
        Directory path to ensure exists.

    Returns
    -------
    Path
        The same path, for convenience.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_file_exists(path: Path, label: str = "File") -> None:
    """
    Raise a FileNotFoundError with a clear message if ``path`` does not exist.

    Parameters
    ----------
    path : Path
        File path to check.
    label : str
        Human-readable label used in the error message.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"{label} not found: {path}\n"
            "Verify the path in src/config.py or ensure the file has been created."
        )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def format_metrics(metrics: dict[str, float]) -> str:
    """
    Format a metrics dictionary as a readable string table.

    Parameters
    ----------
    metrics : dict[str, float]
        Metric name → value mapping.

    Returns
    -------
    str
        Formatted string suitable for printing or logging.
    """
    lines = ["\n  ┌─────────────────────────┬──────────┐"]
    for name, value in metrics.items():
        lines.append(f"  │  {name:<23}│  {value:.4f}  │")
    lines.append("  └─────────────────────────┴──────────┘")
    return "\n".join(lines)
