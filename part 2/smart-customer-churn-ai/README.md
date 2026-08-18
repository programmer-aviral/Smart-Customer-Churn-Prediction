# Smart Customer Churn AI

An end-to-end, professionally structured Machine Learning project that predicts
whether a customer is likely to **churn** (leave a company), built progressively
across seven phases — from raw data to a deployed, containerized API + frontend.

---

## 1. Why This Project Exists

Customer churn is one of the most common and costly problems in subscription
and service-based businesses. This project builds a complete, realistic ML
system (not a single notebook) that:

- Loads and cleans real customer data
- Explores and understands churn drivers (EDA)
- Trains and compares multiple ML models
- **Rigorously evaluates and optimizes** those models (current phase)
- Eventually extends into deep learning, a FastAPI backend, a simple
  frontend, and a Dockerized deployment

The goal is to demonstrate a clean, scalable, production-minded ML workflow —
not a toy script.

---

## 2. Project Roadmap

```text
PHASE 1  Python + NumPy + Pandas
PHASE 2  Data Collection + Cleaning + EDA
PHASE 3  Machine Learning Models
PHASE 4  Model Evaluation + Optimization   <-- CURRENT FOCUS
PHASE 5  Deep Learning
PHASE 6  FastAPI + Frontend
PHASE 7  Docker + Deployment + Professionalization
```

### Current Status

```text
Phase 1–3: Foundation scaffolding in place (src/ modules, notebooks placeholders).
Phase 4:   Model Evaluation & Optimization — actively being implemented.
Phase 5–7: Structure created, implementation not started.
```

**No real dataset has been connected yet.** No ML metrics in this repository
are fabricated — evaluation results will only be generated once a real churn
dataset is placed in `data/raw/` and run through the pipeline.

---

## 3. Technology Stack

| Layer            | Technology                                   |
|-------------------|-----------------------------------------------|
| Language          | Python 3.11+                                   |
| Data              | pandas, NumPy                                  |
| ML                | scikit-learn, imbalanced-learn (SMOTE)         |
| Visualization     | matplotlib, seaborn                            |
| Experimentation   | Jupyter notebooks                              |
| Testing           | pytest                                         |
| API (Phase 6)     | FastAPI, uvicorn                               |
| Frontend (Phase 6)| HTML, CSS, vanilla JavaScript                  |
| Deployment (Phase 7) | Docker                                      |

---

## 4. Project Structure

```text
smart-customer-churn-ai/
│
├── data/
│   ├── raw/                # Original, untouched datasets
│   └── processed/          # Cleaned / feature-engineered datasets
│
├── notebooks/               # Learning-progression notebooks (one per phase)
│   ├── 01_python_data_foundations.ipynb
│   ├── 02_data_collection_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_machine_learning_models.ipynb
│   ├── 05_model_evaluation_optimization.ipynb   <- current focus
│   └── 06_deep_learning.ipynb
│
├── src/                      # Reusable, testable ML source code
│   ├── config.py             # Paths, constants, configuration
│   ├── data_processing.py    # Load / validate / clean data
│   ├── feature_engineering.py# Encoding, scaling, preprocessing pipelines
│   ├── train.py               # Baseline models + training pipeline
│   ├── evaluate.py            # Metrics, confusion matrix, ROC-AUC, reports
│   ├── optimize.py            # CV, GridSearch/RandomizedSearch, SMOTE, thresholds
│   ├── predict.py             # Load model + generate predictions
│   └── utils.py               # Shared helpers (logging, save/load objects)
│
├── models/                   # Trained model artifacts (not yet created)
├── reports/
│   └── figures/               # Confusion matrices, ROC curves, plots
├── tests/                     # pytest unit tests (synthetic data only)
├── api/                       # FastAPI application (Phase 6 starter)
├── frontend/                  # Simple HTML/CSS/JS UI (Phase 6 starter)
├── config/                    # Environment / configuration notes
├── logs/                       # Runtime logs (git-ignored)
│
├── .gitignore
├── README.md
├── requirements.txt
├── .env.example
├── Dockerfile
└── main.py
```

---

## 5. Installation

```bash
# 1. Clone/enter the project
cd smart-customer-churn-ai

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment example
cp .env.example .env
```

---

## 6. How to Run

### Run the entry point
```bash
python main.py
```

### Run the test suite
```bash
pytest
```
Tests use synthetic, in-memory data — they do not require the real dataset
or a trained model to be present.

### Work on Phase 4 (current phase)
Open `notebooks/05_model_evaluation_optimization.ipynb` and follow the
sections in order. A real dataset must first be placed in `data/raw/` for
any metric to be computed — see that notebook for details.

### Run the API (once a model has been trained — Phase 6)
```bash
uvicorn api.main:app --reload
```

### Open the frontend (Phase 6 starter)
Open `frontend/index.html` in a browser. It expects the API to be running
locally and will show a clear error if the model has not been trained yet.

---

## 7. Machine Learning Rules Followed in This Project

1. **Test set stays untouched** until final evaluation.
2. **Cross-validation** is performed only on training data.
3. **Preprocessing is fit only on training data**, using scikit-learn
   `Pipeline`/`ColumnTransformer`.
4. **SMOTE (if used) is applied only inside the training/CV pipeline**,
   via `imbalanced-learn`'s `Pipeline` — never on the full dataset before
   splitting.
5. **Model selection considers precision, recall, F1, ROC-AUC, cross-validation
   stability, complexity, and interpretability** — never accuracy alone.
6. **Reproducibility**: a fixed `RANDOM_STATE` (see `src/config.py`) is used
   throughout.
7. **No fabricated metrics.** If there is no dataset connected yet, this
   project says so explicitly instead of inventing numbers.

---

## 8. Future Plans

- Connect a real customer churn dataset (`data/raw/`) and run Phase 2–4 fully.
- Complete Phase 4: cross-validation, GridSearchCV/RandomizedSearchCV,
  class-imbalance handling, threshold optimization, feature importance,
  and final model selection.
- Phase 5: add a deep learning baseline (e.g. a simple feed-forward network)
  for comparison against classical ML models.
- Phase 6: finish the FastAPI backend and connect the frontend form
  (Age, Tenure, Monthly Bill, Support Calls) to real predictions.
- Phase 7: finalize the Dockerfile, add CI, and document a deployment
  process.

---

## 9. Disclaimer

This is an educational/portfolio project. No real customer data, secrets,
or API keys are included. Metrics reported anywhere in this repository
(notebooks, reports/) are only valid once produced by actually running the
pipeline against a real dataset.
