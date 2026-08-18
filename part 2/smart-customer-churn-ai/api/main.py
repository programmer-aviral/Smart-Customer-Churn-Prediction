"""FastAPI application for Smart Customer Churn AI (Phase 6 starter).

Run locally with:
    uvicorn api.main:app --reload

This is intentionally minimal — it exposes a health check and a single
prediction endpoint. It will return a clear 503 error if no trained
model has been produced yet by the Phase 4 pipeline; it never fabricates
a prediction.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import ChurnPredictionRequest, ChurnPredictionResponse, HealthResponse
from api.services import is_model_available, predict_churn

app = FastAPI(
    title="Smart Customer Churn AI API",
    description="Predicts whether a customer is likely to churn.",
    version="0.1.0",
)

# Permissive CORS for local development with the static frontend.
# Tighten this before any real deployment (Phase 7).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return API status and whether a trained model is loaded."""
    return HealthResponse(status="ok", model_loaded=is_model_available())


@app.post("/predict", response_model=ChurnPredictionResponse)
def predict_endpoint(request: ChurnPredictionRequest) -> ChurnPredictionResponse:
    """Predict churn for a single customer.

    Raises:
        HTTPException(503): If no trained model is available yet.
    """
    try:
        result = predict_churn(request)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model not available yet. Train a model via the Phase 4 "
                f"pipeline first. ({exc})"
            ),
        ) from exc
    return ChurnPredictionResponse(**result)
