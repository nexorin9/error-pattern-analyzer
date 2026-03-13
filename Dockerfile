# Error Pattern Analyzer - Docker Image
# Based on PyTorch with CUDA support (CPU version available via alternative tag)

FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Create non-root user for security
RUN useradd -m -u 1000 appuser
USER appuser

# Create directories for data and models
RUN mkdir -p /app/data/trained_models /app/logs

# Copy application code
COPY src/ ./src/
COPY run-automation.ps1 .
COPY run-automation.sh .

# Expose Flask port
EXPOSE 5000

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV FLASK_ENV=production
ENV APP_HOST=0.0.0.0
ENV APP_PORT=5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    curl -f http://localhost:5000/health || exit 1

# Run the application
CMD ["python", "-m", "src.explorer.app"]
