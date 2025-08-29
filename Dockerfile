# Dockerfile for Make Data Count - Finding Data References
# Used for containerized builds in Jenkins CI/CD pipeline

FROM python:3.13-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    wget \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir \
        pytest \
        pytest-cov \
        coverage \
        black \
        flake8 \
        mypy \
        jupyter \
        nbconvert \
        psutil

# Copy source code
COPY . .

# Create necessary directories
RUN mkdir -p models submissions logs artifacts

# Set permissions
RUN chmod +x src/*.py

# Set Python path
ENV PYTHONPATH=/app/src

# Default command
CMD ["python", "src/train.py"]
