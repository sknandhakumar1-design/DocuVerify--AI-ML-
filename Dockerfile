# ============================================================
# DocuGuard AI - Dockerfile
# ============================================================
# Build:  docker build -t docuguard-ai .
# Run:    docker run -p 8000:8000 docuguard-ai
# ============================================================

# Stage 1: Base image with system dependencies
FROM python:3.10-slim as base

# Install system dependencies required by OpenCV, Tesseract, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    tesseract-ocr \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Stage 2: Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage 3: Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p models logs data/raw data/processed

# Expose the API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the FastAPI server
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
