"""Project entry point for Smart Customer Churn AI.

This script is intentionally minimal. It does not run the full ML
pipeline — it simply confirms that the project is installed and
importable correctly. Use the modules in ``src/`` and the notebooks
in ``notebooks/`` to actually run data processing, training, and
evaluation.
"""

from __future__ import annotations

from src.config import PROJECT_NAME, PROJECT_ROOT


def main() -> None:
    """Print a short project banner and basic environment info."""
    print(f"{PROJECT_NAME}")
    print("Project initialized successfully.")
    print(f"Project root: {PROJECT_ROOT}")


if __name__ == "__main__":
    main()
