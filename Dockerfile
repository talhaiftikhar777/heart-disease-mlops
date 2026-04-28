# ============================================================
# Dockerfile — Heart Disease MLOps Pipeline
# ============================================================

FROM python:3.10-slim

WORKDIR /app

# Copy and install requirements first (Docker cache optimization)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY . .

# Expose port 8000
EXPOSE 8000

# Start FastAPI server
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]