# =========================================================
# Stage 1: Build dependencies in virtual environment
# =========================================================
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install PyTorch CPU first (avoids fetching the multi-GB CUDA version)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy project specification files
COPY pyproject.toml .

# Install remaining dependencies from pyproject.toml using standard pip
# Extracting packages manually simplifies the build without poetry setup
RUN pip install --no-cache-dir fastapi uvicorn pydantic sympy numpy httpx

# =========================================================
# Stage 2: Minimal runtime production image
# =========================================================
FROM python:3.11-slim AS runner

# Create a non-root system user and group for security compliance
RUN groupadd -g 10001 physigroup && \
    useradd -u 10001 -g physigroup -m -s /sbin/nologin physiuser

WORKDIR /app

# Copy virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# Copy source code and packages
COPY main.py .
COPY sciml_compiler/ ./sciml_compiler/

# Set file ownership for security compliance
RUN chown -R physiuser:physigroup /app

# Switch to the non-root user
USER physiuser

# Expose microservice port
EXPOSE 8000

# Define container health check using python-native urllib (no curl/wget required)
HEALTHCHECK --interval=10s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Launch Uvicorn with 1 worker process to fit within low-memory environments (e.g. 512MB limit)
ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
