"""
api/schemas.py — Pydantic request / response schemas (Phase 6 placeholder).
============================================================================
Define the data shapes for the FastAPI /predict endpoint.
"""

# Phase 6 — uncomment and implement when ready:
# from pydantic import BaseModel, Field

# class PredictionRequest(BaseModel):
#     age: int = Field(..., ge=0, le=120, description="Customer age in years")
#     tenure: int = Field(..., ge=0, description="Months as a customer")
#     monthly_bill: float = Field(..., ge=0.0, description="Monthly bill amount ($)")
#     support_calls: int = Field(..., ge=0, description="Number of support calls made")

# class PredictionResponse(BaseModel):
#     prediction: int           # 0 = No Churn, 1 = Churn
#     probability: float        # Churn probability 0.0–1.0
#     threshold: float          # Decision threshold used
#     model: str                # Model name
