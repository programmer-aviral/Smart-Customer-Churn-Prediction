"""Pydantic request/response schemas for the churn prediction API.

NOTE: This is a Phase 6 starter. Field names here match the frontend
form (Age, Tenure, Monthly Bill, Support Calls) but will need to be
aligned with the real dataset's schema once it is connected.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChurnPredictionRequest(BaseModel):
    """Input payload for a single churn prediction request."""

    age: float = Field(..., ge=0, description="Customer age in years.")
    tenure: float = Field(..., ge=0, description="Months as a customer.")
    monthly_bill: float = Field(..., ge=0, description="Monthly billing amount.")
    support_calls: int = Field(
        ..., ge=0, description="Number of support calls made by the customer."
    )


class ChurnPredictionResponse(BaseModel):
    """Output payload for a churn prediction."""

    churn_prediction: int = Field(
        ..., description="Predicted class: 1 = likely to churn, 0 = not likely."
    )
    churn_probability: float = Field(
        ..., ge=0, le=1, description="Predicted probability of churn."
    )


class HealthResponse(BaseModel):
    """Basic health-check response."""

    status: str
    model_loaded: bool
