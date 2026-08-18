"""
api/main.py — FastAPI application entry point (Phase 6 placeholder).
=====================================================================
This file will contain the full FastAPI application when Phase 6 begins.
Currently it registers only a health-check endpoint so the server starts
cleanly without requiring a trained model.
"""

# Phase 6 — uncomment and implement when ready:
# from fastapi import FastAPI
# from api.schemas import PredictionRequest, PredictionResponse
# from api.services import run_prediction

# app = FastAPI(
#     title="Smart Customer Churn AI",
#     description="Predict customer churn probability via REST API.",
#     version="0.1.0",
# )

# @app.get("/health")
# def health_check():
#     return {"status": "ok"}

# @app.post("/predict", response_model=PredictionResponse)
# def predict(request: PredictionRequest):
#     return run_prediction(request)
