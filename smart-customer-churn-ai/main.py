"""
Smart Customer Churn AI — Project Entry Point
==============================================
This is the top-level entry point for the project.
It verifies the project is set up correctly and displays status information.

Run:
    python main.py
"""

import sys
from pathlib import Path


def check_project_structure() -> list[str]:
    """
    Verify that the expected project directories and key files exist.

    Returns
    -------
    list[str]
        List of warning messages for missing items, empty if all is well.
    """
    root = Path(__file__).parent
    warnings: list[str] = []

    required_dirs = [
        "data/raw",
        "data/processed",
        "notebooks",
        "src",
        "models",
        "reports/figures",
        "tests",
        "api",
        "frontend",
        "config",
        "logs",
    ]

    required_files = [
        "requirements.txt",
        ".env.example",
        "src/config.py",
        "src/data_processing.py",
        "src/feature_engineering.py",
        "src/train.py",
        "src/evaluate.py",
        "src/optimize.py",
        "src/predict.py",
        "src/utils.py",
    ]

    for d in required_dirs:
        if not (root / d).is_dir():
            warnings.append(f"  [MISSING DIR]  {d}/")

    for f in required_files:
        if not (root / f).is_file():
            warnings.append(f"  [MISSING FILE] {f}")

    return warnings


def print_banner() -> None:
    """Print the project banner."""
    banner = """
+--------------------------------------------------------------+
|                                                              |
|           SMART  CUSTOMER  CHURN  AI                         |
|                                                              |
|    Predict customer churn before it happens.                 |
|                                                              |
+--------------------------------------------------------------+
"""
    print(banner)


def print_phase_status() -> None:
    """Print the current project phase status."""
    phases = [
        ("1", "Python + NumPy + Pandas Foundations", "[DONE]      "),
        ("2", "Data Collection + Cleaning + EDA",    "[DONE]      "),
        ("3", "Machine Learning Models (Baseline)",  "[DONE]      "),
        ("4", "Model Evaluation & Optimization",     "[IN PROGRESS]"),
        ("5", "Deep Learning",                       "[PLANNED]   "),
        ("6", "FastAPI + Frontend",                  "[PLANNED]   "),
        ("7", "Docker + Deployment",                 "[PLANNED]   "),
    ]

    print("  Project Roadmap")
    print("  " + "-" * 62)
    for number, description, status in phases:
        print(f"  Phase {number}  |  {description:<38}  |  {status}")
    print("  " + "-" * 62)


def main() -> None:
    """Main entry point."""
    print_banner()

    print("  Project initialized successfully.\n")
    print_phase_status()

    print("\n  Structure check:")
    warnings = check_project_structure()
    if warnings:
        for w in warnings:
            print(w)
        print(f"\n  [WARNING]  {len(warnings)} issue(s) found — see above.")
        sys.exit(1)
    else:
        print("  [OK]  All required directories and files are present.\n")

    print("  Next step: connect a dataset and run the Phase 4 pipeline.")
    print("             py -m src.train\n")


if __name__ == "__main__":
    main()
