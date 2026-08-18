# =============================================================================
# Smart Customer Churn AI — Dockerfile
# Phase 7 placeholder — container definition will be implemented here.
# =============================================================================

FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .

# Expose the API port (Phase 6+)
EXPOSE 8000

# Default command — update when API is ready
CMD ["python", "main.py"]
