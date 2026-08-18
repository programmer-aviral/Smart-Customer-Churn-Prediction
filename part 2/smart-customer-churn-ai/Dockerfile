# ============================================================
# Smart Customer Churn AI — Dockerfile
#
# NOTE (Phase 7 placeholder):
# This Dockerfile currently packages the Python environment and the
# FastAPI app skeleton so the project structure is deployment-ready.
# It will be finalized in Phase 7 once the API and trained model are
# complete. It intentionally does not COPY a trained model — that
# artifact does not exist yet.
# ============================================================

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies required by common ML libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .

EXPOSE 8000

# Default command runs the FastAPI app (Phase 6/7).
# Requires a trained model at MODEL_PATH to serve real predictions.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
