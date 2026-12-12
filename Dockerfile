# ── Stage A: Build React + Vite Dashboard ────────────────────────────────────
FROM node:20-slim AS frontend-builder

WORKDIR /app/dashboard

COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci

COPY dashboard/ ./
RUN npm run build

# ── Stage B: Python Runtime (API + WebSocket + Built SPA) ────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./

# Install CPU-only PyTorch first so requirements.txt does not pull CUDA wheels
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0" \
    && pip install --no-cache-dir -r requirements.txt

COPY labsentinel/ ./labsentinel/
COPY artifacts/models/ ./artifacts/models/
COPY data/tracesafe_lab/ ./data/tracesafe_lab/
COPY --from=frontend-builder /app/dashboard/dist ./dashboard/dist

RUN mkdir -p /app/data /app/artifacts

EXPOSE 10000

CMD ["sh", "-c", "exec uvicorn labsentinel.api.server:app --host 0.0.0.0 --port ${PORT:-10000}"]
