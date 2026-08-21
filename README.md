# Smart Customer Churn AI

> Predict whether a customer is likely to leave (**churn**), before they do.

This is an educational, end-to-end Machine Learning project built as a structured
**learn → implement → test → debug → improve → deploy** journey. It is documented
here exactly as it currently exists in the repository — no results, phases, or
features are claimed beyond what the code actually contains.

**Target variable:**
- `0` → Customer stays
- `1` → Customer churns

---

## ⚠️ Real Project Status (read this first)

This README reflects the **actual, inspected state** of the codebase, not an
aspirational roadmap. Nothing below is marked "Done" unless it is implemented
*and* verifiable from the code itself.

| Phase | Area | Status | Notes |
|---|---|---|---|
| 1 | Python / NumPy / Pandas Foundations | 🔜 **PLANNED** | Notebook exists as a placeholder only (title + "content will be added" note). No executed code. |
| 2 | Data Collection & EDA | 🔜 **PLANNED** | Notebook exists as a placeholder only. No dataset, no analysis run. |
| 3 | Machine Learning (baseline models) | 🟡 **CODE IMPLEMENTED, NOT RUN** | `src/train.py` fully implements baseline training (Logistic Regression, Random Forest, Gradient Boosting, XGBoost), but no dataset exists, so no model has ever actually been trained. |
| 4 | Model Evaluation & Optimization | 🟡 **CODE IMPLEMENTED, NOT RUN** | `src/evaluate.py` and `src/optimize.py` are fully written (metrics, CV, GridSearch/RandomizedSearch, SMOTE, threshold tuning), but nothing has been executed — no metrics exist yet. |
| 5 | Deep Learning | ⬜ **NOT STARTED** | Notebook is a placeholder only. No framework, no code. |
| 6 | FastAPI + Frontend | 🟡 **PARTIAL** | Frontend UI is built and functional in the browser (form + validation), but the FastAPI backend (`api/`) is entirely commented-out scaffolding, and the frontend explicitly simulates the API response — no real prediction is served yet. |
| 7 | Docker + Deployment | 🟡 **PARTIAL** | A `Dockerfile` exists and is a valid Python 3.11 image definition, but it has not been built/tested here, and the container's default command (`python main.py`) only runs a structure-check script, not the API. |

**In plain terms:** the project has a genuinely solid, well-structured ML
*codebase* (data cleaning, feature engineering, training, evaluation,
optimization, and inference logic are all written and unit-tested against
synthetic data), but **no real dataset has been added yet**, so **no model has
actually been trained**, and there are **no real accuracy/precision/recall/F1/
ROC-AUC numbers to report**. The API and Docker deployment are scaffolded but
not wired up to a working prediction endpoint.

---

## 📚 Practice vs. Main Project

This repository, as uploaded, contains **only the main project** —
`smart-customer-churn-ai/`. There are no separate practice/exercise folders in
this archive (e.g. standalone NumPy/Pandas drills outside the notebooks).

If/when practice folders are added, the intended separation is:

- **Main project** (`smart-customer-churn-ai/`) — the real, production-style
  Smart Customer Churn AI implementation: reusable `src/` modules, tests, API,
  frontend, and Docker setup.
- **Practice folders** (to be added) — throwaway exercises, small scripts, and
  learning experiments used while studying a concept, kept separate so they
  never get imported by or confused with production code.

This separation matters because practice code is intentionally messy and
exploratory, while the main project follows stricter engineering rules (no
data leakage, reproducible splits, tested functions, no hardcoded paths). Mixing
the two would make it unclear which code is safe to build on.

> **Note:** the uploaded archive also contains a second, near-duplicate copy of
> the project under `part 2/smart-customer-churn-ai/`. Its `src/` files are
> shorter/earlier versions of the same modules (e.g. its `train.py` is a stub
> compared to the fuller one described below). This README documents the more
> complete top-level `smart-customer-churn-ai/` folder; the `part 2/` copy
> appears to be an earlier snapshot and should be reconciled or removed to
> avoid confusion.

---

## 🗂️ Actual Project Structure

```
smart-customer-churn-ai/
│
├── main.py                # Entry point — checks that required folders/files exist
├── requirements.txt       # Python dependencies
├── Dockerfile             # Phase 7 placeholder container definition
├── README.md              # Existing project-level README (pre-dates this one)
│
├── config/
│   └── README.md          # Documents intended config files (none implemented yet)
│
├── notebooks/
│   ├── 01_python_data_foundations.ipynb        # Placeholder only
│   ├── 02_data_collection_cleaning.ipynb        # Placeholder only
│   ├── 03_exploratory_data_analysis.ipynb       # Placeholder only
│   ├── 04_machine_learning_models.ipynb         # Placeholder only
│   ├── 05_model_evaluation_optimization.ipynb   # Has real markdown + 9 code cells, but none executed
│   └── 06_deep_learning.ipynb                   # Placeholder only
│
├── src/
│   ├── config.py               # Central paths, schema, and ML constants
│   ├── data_processing.py      # Load raw CSV, validate columns/target, clean, save/load processed data
│   ├── feature_engineering.py  # Feature creation (bill_per_call, tenure_group) + preprocessing pipeline
│   ├── train.py                 # Train/test split, baseline model builders, training pipeline
│   ├── evaluate.py              # Metrics, confusion matrix / ROC / feature-importance plots, model comparison
│   ├── optimize.py              # Cross-validation, GridSearchCV/RandomizedSearchCV, SMOTE, threshold tuning
│   ├── predict.py               # Loads saved model, runs single/batch inference
│   └── utils.py                 # Logging, timing decorator, path helpers
│
├── api/
│   ├── main.py         # FastAPI app — fully commented out (Phase 6 placeholder)
│   ├── schemas.py       # Pydantic request/response models — fully commented out
│   └── services.py      # Bridge between API and src.predict — fully commented out
│
├── frontend/
│   ├── index.html      # Working prediction form UI (functional in-browser)
│   ├── script.js        # Client-side validation + simulated prediction response
│   └── style.css        # Styling for the UI
│
└── tests/
    ├── test_data_processing.py   # Unit tests for cleaning/validation (synthetic data)
    ├── test_model.py             # Unit tests for feature engineering, pipeline building, metrics
    └── test_prediction.py        # Unit tests for the inference path (mocked model)
```

Directories referenced by `src/config.py` and `main.py` — **`data/`, `models/`,
`reports/`, `logs/`, `.env.example`** — do **not exist yet** in this archive.
Running `python main.py` will report them as missing.

### Key file responsibilities (verified from actual code)

- `src/train.py` → Splits data, builds a `Pipeline(preprocessor, classifier)`,
  trains Logistic Regression / Random Forest / Gradient Boosting / XGBoost
  baselines, saves each fitted pipeline and a locked-away test set via `joblib`.
- `src/evaluate.py` → Computes Accuracy, Precision, Recall, F1, ROC-AUC on the
  test set only; saves confusion matrix, ROC curve, and feature-importance
  plots; builds a model comparison table.
- `src/optimize.py` → Cross-validates baselines with `StratifiedKFold`, runs
  `GridSearchCV`/`RandomizedSearchCV`, applies **SMOTE inside the imblearn
  pipeline only** (never on raw data), and searches for the best decision
  threshold on a validation slice.
- `src/predict.py` → Loads the saved final model + metadata, rebuilds the same
  engineered features used in training, and returns a prediction + probability
  for single or batch input.

---

## 🧪 Testing — Actual Results

The test suite uses **synthetic, in-memory data** — it does not depend on a
real dataset or trained model files being present.

Running `pytest -v` in this environment produced:

```
28 passed, 7 failed in 3.21s
```

- `tests/test_data_processing.py` and `tests/test_model.py` — **passing.**
  These cover column/target validation, duplicate removal, missing-value
  handling, dtype enforcement, feature engineering, pipeline construction, and
  metric computation.
- `tests/test_prediction.py` — **7 failures.** All failures trace to the same
  root cause: `pd.cut()` inside `create_features()` raises
  `ValueError: bins must increase monotonically` when engineering
  `tenure_group` on a single-row input (the bin edges `[0, 12, 36, tenure.max()+1]`
  can collapse/reorder when there's only one row). This affects
  `prepare_input`, `predict_churn`, and any test that calls them. This is a
  real, reproducible bug in the current code, not a fabricated result.

**Status: IN PROGRESS** — core data/feature/model logic is tested and passing;
the single-row inference path has a known bug that needs fixing before the API
can reliably serve live predictions.

---

## 🧠 Machine Learning Pipeline (as implemented)

```
Raw CSV (data/raw/churn_raw.csv — not present yet)
   ↓
load_raw_data()            [src/data_processing.py]
   ↓
clean_data()                — duplicates, missing values, dtypes, target check
   ↓
create_features()           — adds bill_per_call, tenure_group
   ↓
split_features_target()     — X / y
   ↓
split_data()                — stratified train/test split (test set locked away)
   ↓
build_pipeline()             — ColumnTransformer(StandardScaler) + classifier
   ↓
train_all_baselines()        — Logistic Regression, Random Forest,
                                Gradient Boosting, XGBoost
   ↓
save_model() → models/*.pkl  (models/ directory not present yet — nothing saved so far)
   ↓
evaluate_model() / optimize_threshold()  — only runs once real data + saved models exist
```

**X (features):** `age`, `tenure`, `monthly_bill`, `support_calls`, plus the
engineered `bill_per_call` and `tenure_group`.
**y (target):** `churn` (0 = stays, 1 = churns).

### Data leakage prevention (implemented)

The project follows the correct pattern:

```
GOOD (implemented):
Dataset → Train/Test Split → Training Data → Fit preprocessing inside Pipeline
                            → Test Data     → Transform only (never fit)
```

`StandardScaler` lives inside a scikit-learn `Pipeline`/`ColumnTransformer`, and
SMOTE (in `optimize.py`) is applied only inside cross-validation folds via an
`imblearn.pipeline.Pipeline` — never on the raw dataset — so validation folds
are never contaminated with synthetic samples.

---

## 📊 Model Evaluation — No Results Yet

No dataset has been added and no model has been trained in this repository, so
**there are no real accuracy, precision, recall, F1, or ROC-AUC numbers to
report.** The table below is a placeholder structure only, matching what
`evaluate.py` will populate once training has actually run:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | TBD | TBD | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD | TBD | TBD |
| Gradient Boosting | TBD | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD | TBD |

**Why not accuracy alone?** Churn datasets are typically imbalanced (far more
customers stay than leave). A model can score high accuracy just by predicting
"no churn" for everyone, while missing every customer who actually churns.
That's why `evaluate.py` also computes:

- **Precision** — of everyone the model flagged as churn, how many actually churned?
- **Recall** — of everyone who actually churned, how many did the model catch?
- **F1** — the balance between precision and recall.
- **ROC-AUC** — how well the model separates churners from non-churners across
  all thresholds.

The final model selection (`optimize.select_best_model`) is designed to weigh
F1, stability across folds, and a minimum ROC-AUC bar — **not** to
automatically pick the most complex model (e.g. XGBoost isn't assumed to win).

### Class imbalance handling

**Status: Implemented in code, unverified (no data to run it on yet).**
`optimize.py` applies `SMOTE` from `imbalanced-learn`, strictly inside
cross-validation folds via an imblearn `Pipeline`, so oversampling never leaks
into validation data. `train.py`'s split uses `stratify=y` to preserve class
proportions between train and test.

---

## 🔌 API — Current State

**Framework:** FastAPI (declared in `requirements.txt`), **but not active.**

`api/main.py`, `api/schemas.py`, and `api/services.py` all exist, but every
line of actual implementation is commented out. There is currently no live
`/health` or `/predict` endpoint — only inline comments describing what Phase 6
will add:

```python
# @app.get("/health")
# def health_check(): ...
#
# @app.post("/predict", response_model=PredictionResponse)
# def predict(request: PredictionRequest): ...
```

**Status: PLANNED.** The inference logic it would call (`src/predict.py`) is
already implemented and unit-tested, so wiring the API up mainly requires
uncommenting/connecting this scaffolding — plus fixing the `tenure_group`
bug noted above.

---

## 🖥️ Frontend — Current State

The frontend is a **working, styled HTML/CSS/JS single page** at
`frontend/index.html`, `frontend/script.js`, `frontend/style.css`. It includes:

- A form for `age`, `tenure`, `monthly_bill`, `support_calls`, with real
  client-side validation (ranges, required fields).
- A results panel that displays feedback after submission.
- A visible "Project Roadmap" section mirroring phase status.

**It does not call a real API.** `script.js` explicitly simulates the request
with a delay and returns a hardcoded "🔜 API Coming in Phase 6" message instead
of a real churn prediction — this is documented in the code's own comments,
not an assumption made here.

---

## 🧾 Model Saving

**Status: Implemented in code, not yet exercised (no trained models exist).**
`src/train.py` and `src/optimize.py` use `joblib.dump()` to persist fitted
pipelines and metadata to `models/`:

```
Trained Pipeline → joblib.dump() → models/*.pkl → src/predict.py loads it → API (once connected)
```

Since `models/` does not exist in this archive, no `.pkl` files have been
generated yet.

---

## 🐳 Docker

**Status: PARTIAL / placeholder.** `Dockerfile` builds a `python:3.11-slim`
image, installs `requirements.txt`, copies the project, and exposes port 8000
— but its `CMD ["python", "main.py"]` only runs the structure-check script
described below, not a live API server. The Dockerfile has not been
built/tested in this environment. Its own header comment calls it a
"Phase 7 placeholder."

---

## ▶️ Running What Exists Today

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Check project structure / see phase status
python main.py

# 3. Run the test suite (uses synthetic data — no dataset required)
pytest -v

# 4. Once a real dataset is added to data/raw/churn_raw.csv:
python -m src.train        # trains baseline models, saves them to models/
python -m src.optimize      # cross-validates, tunes, saves the final model
python -m src.evaluate       # evaluates saved models on the locked test set
```

`main.py` will report missing directories (`data/`, `models/`, `reports/`,
`logs/`) and the missing `.env.example` file until those are added — this is
expected at the current stage of the project.

---

## 🛣️ Honest Next Steps

1. Add a real dataset to `data/raw/churn_raw.csv` matching the schema in
   `src/config.py` (`customer_id`, `age`, `tenure`, `monthly_bill`,
   `support_calls`, `churn`).
2. Run `src/train.py` to produce the first real baseline models.
3. Fix the `pd.cut()` single-row bug in `feature_engineering.create_features()`
   that currently breaks `tests/test_prediction.py`.
4. Run `src/evaluate.py` and `src/optimize.py` to get real metrics and fill in
   the model comparison table above with actual numbers.
5. Uncomment and connect `api/main.py`, `api/schemas.py`, `api/services.py` to
   `src/predict.py`, then point `frontend/script.js` at the real `/predict`
   endpoint.
6. Update `Dockerfile`'s `CMD` to launch the FastAPI server (e.g. via
   `uvicorn`) once the API is live, and build/test the image.
7. Reconcile the duplicate `part 2/smart-customer-churn-ai/` folder with the
   main one to avoid two diverging copies of the same code.
