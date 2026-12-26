# Multi-stage Dockerfile for Patent Gap Finder MCP Server
# Stage 1: Build dependencies with uv
# Stage 2: Minimal runtime image

# ── Stage 1: Builder ──────────────────────────────────────────────────
FROM python:3.11-slim AS builder
WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*
# Install uv for fast dependency resolution
RUN pip install --no-cache-dir uv

# Copy dependency files first for layer caching
COPY pyproject.toml uv.lock ./

# Install production dependencies only, exactly as locked.
# The app itself runs from src/ via PYTHONPATH, so it is not installed here.
RUN uv sync --frozen --no-dev --no-install-project

# ── Stage 2: Runtime ─────────────────────────────────────────────────
FROM python:3.11-slim AS runtime
WORKDIR /app

# curl is used by the health check. The Python wheels bundle their own libraries.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for security
RUN adduser --disabled-password --gecos "" appuser

# Copy virtual environment from builder
# (set ownership while copying: a later "chown -R" would store it all twice)
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

# Copy application source
COPY --chown=appuser:appuser src/ src/
COPY --chown=appuser:appuser --chmod=755 scripts/ scripts/
COPY --chown=appuser:appuser alembic.ini .

# Let the app write to /app itself (SQLite fallback file)
RUN chown appuser:appuser /app
USER appuser

# Environment
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src"
ENV PYTHONUNBUFFERED=1
ENV MCP_TRANSPORT=streamable-http

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -sf http://localhost:${PORT:-8000}/health || exit 1

CMD ["python", "-m", "server"]
