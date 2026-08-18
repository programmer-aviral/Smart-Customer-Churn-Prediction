# Smart Customer Churn AI

> **Predict whether a customer will leave — before they do.**

---

## What Is This Project?

**Smart Customer Churn AI** is a professional, end-to-end machine learning project that predicts customer churn — the likelihood that a customer will discontinue their relationship with a company.

Customer churn is one of the most impactful business problems across industries such as telecommunications, banking, SaaS, and retail. Retaining an existing customer is significantly cheaper than acquiring a new one. By identifying at-risk customers early, businesses can act proactively — offering incentives, improving service, or triggering targeted campaigns.

This project builds a full ML pipeline: from raw data ingestion and exploratory analysis through model training, evaluation, optimization, and eventually a production-ready REST API with a frontend interface.

---

## Why This Project Exists

- To demonstrate a complete, professional ML lifecycle — not just model fitting.
- To apply rigorous ML engineering practices: no data leakage, no fake metrics, reproducible results.
- To build progressively — each phase is a clean foundation for the next.
- To serve as a reference implementation for scalable ML projects.

---

## Project Roadmap

```
PHASE 1  →  Python + NumPy + Pandas Foundations
PHASE 2  →  Data Collection + Cleaning + EDA
PHASE 3  →  Machine Learning Models (Baseline)
PHASE 4  →  Model Evaluation + Optimization          ← CURRENT PHASE
PHASE 5  →  Deep Learning
PHASE 6  →  FastAPI + Frontend
PHASE 7  →  Docker + Deployment + Professionalization
```

---

## Current Status

| Phase | Description                        | Status         |
|-------|------------------------------------|----------------|
| 1     | Python + NumPy + Pandas            | ✅ Foundation   |
| 2     | Data Collection + Cleaning + EDA   | ✅ Foundation   |
| 3     | Machine Learning Models            | ✅ Foundation   |
| 4     | Model Evaluation & Optimization    | 🔄 In Progress  |
| 5     | Deep Learning                      | 🔜 Planned      |
| 6     | FastAPI + Frontend                 | 🔜 Planned      |
| 7     | Docker + Deployment                | 🔜 Planned      |

---

## Technology Stack

| Layer              | Technology                                      |
|--------------------|-------------------------------------------------|
| Language           | Python 3.10+                                    |
| Data Processing    | pandas, NumPy                                   |
| Machine Learning   | scikit-learn, XGBoost, imbalanced-learn         |
| Visualization      | matplotlib, seaborn                             |
| Notebooks          | Jupyter                                         |
| Model Persistence  | joblib                                          |
| API (planned)      | FastAPI, Uvicorn                                |
| Frontend (planned) | HTML, CSS, JavaScript                           |
| Containerization   | Docker (planned)                                |
| Testing            | pytest                                          |

---

## Project Structure

```
smart-customer-churn-ai/
│
├── data/
│   ├── raw/               # Original, unmodified source datasets
│   └── processed/         # Cleaned and feature-engineered datasets
│
├── notebooks/             # Jupyter notebooks — one per project phase
│   ├── 01_python_data_foundations.ipynb
│   ├── 02_data_collection_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_machine_learning_models.ipynb
│   ├── 05_model_evaluation_optimization.ipynb   ← ACTIVE
│   └── 06_deep_learning.ipynb
│
├── src/                   # Core Python source modules
│   ├── config.py          # Paths, constants, configuration
│   ├── data_processing.py # Loading, validation, cleaning
│   ├── feature_engineering.py  # Encoding, scaling, feature creation
│   ├── train.py           # Model training pipeline
│   ├── evaluate.py        # Metrics, confusion matrix, ROC-AUC
│   ├── optimize.py        # Cross-validation, GridSearch, SMOTE
│   ├── predict.py         # Load model + predict on new input
│   └── utils.py           # Shared helper utilities
│
├── models/                # Saved trained models (not committed to Git)
│
├── reports/
│   └── figures/           # Generated plots and charts
│
├── tests/                 # pytest test suite
│
├── api/                   # FastAPI application (Phase 6)
│
├── frontend/              # Web UI (Phase 6)
│
├── config/                # Environment-specific configuration files
│
├── logs/                  # Runtime logs (not committed to Git)
│
├── .env.example           # Template for environment variables
├── .gitignore
├── Dockerfile             # Container definition (Phase 7)
├── requirements.txt
├── main.py                # Project entry point
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/smart-customer-churn-ai.git
cd smart-customer-churn-ai
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
cp .env.example .env
# Edit .env with your settings
```

---

## How to Run

### Verify the project is set up correctly

```bash
python main.py
```

### Launch Jupyter for notebook exploration

```bash
jupyter notebook notebooks/
```

### Run the test suite

```bash
pytest tests/ -v
```

### (Phase 4) Run model evaluation pipeline

```bash
python -m src.train
python -m src.evaluate
python -m src.optimize
```

### (Phase 6) Start the API server

```bash
uvicorn api.main:app --reload
```

---

## ML Engineering Principles

This project strictly follows these rules:

- **No data leakage** — the test set is held out until final evaluation.
- **No fake metrics** — all results come from real model training.
- **Reproducibility** — fixed random seeds throughout.
- **Pipeline discipline** — preprocessing is fit only on training data.
- **SMOTE discipline** — class oversampling only inside CV folds, never on the full dataset.
- **Model selection** — based on F1, ROC-AUC, and cross-validation stability, not just accuracy.

---

## Future Plans

- [ ] Phase 5: Deep learning with TensorFlow/Keras
- [ ] Phase 6: REST API with FastAPI + interactive web UI
- [ ] Phase 7: Dockerized deployment with CI/CD pipeline
- [ ] Model registry and versioning
- [ ] Experiment tracking (MLflow or Weights & Biases)

---

## License

MIT License. See `LICENSE` for details.

---

*Built with care. No fake results. No shortcuts.*
