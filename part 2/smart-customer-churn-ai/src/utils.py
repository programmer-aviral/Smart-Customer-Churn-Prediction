"""Reusable helper functions shared across the project."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib

from src.config import LOG_LEVEL, LOGS_DIR


def get_logger(name: str) -> logging.Logger:
    """Create (or fetch) a configured logger.

    Logs are written both to the console and to ``logs/<name>.log``.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Logger already configured; avoid duplicate handlers.
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOGS_DIR / f"{name.split('.')[-1]}.log")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # If the filesystem is read-only or logs dir is unavailable,
        # fall back to console-only logging instead of crashing.
        logger.warning("Could not create file handler for logger '%s'.", name)

    return logger


def save_object(obj: Any, path: Path) -> None:
    """Serialize any Python object to disk using joblib.

    Args:
        obj: The object to persist (e.g. a fitted model or pipeline).
        path: Destination file path. Parent directories are created
            automatically.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_object(path: Path) -> Any:
    """Load a Python object previously saved with :func:`save_object`.

    Args:
        path: Path to the serialized object.

    Returns:
        The deserialized object.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No object found at '{path}'. Train and save a model first."
        )
    return joblib.load(path)
