# Multi-stage build — the serving image is deliberately torch-free:
# TabNet is a training-time-only dependency (see pyproject [project.optional-dependencies]).

# ── Stage 1: dependency builder ─────────────────────────────────────────
FROM python:3.11-slim AS builder

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src/ src/
COPY api/ api/

RUN pip install --upgrade pip \
    && pip install .

# ── Stage 2: API runtime ────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY src/ src/
COPY api/ api/
COPY results/ results/

# Model artefacts (models/, data/) are mounted via docker-compose.yml —
# the API fails fast at startup with a clear message when they are absent.

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ── Stage 3: Streamlit demo (same deps, different entrypoint) ───────────
FROM runtime AS demo

COPY app.py .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]

# ── Stage 4: MLflow tracking UI (opt-in via compose profile "tools") ───
FROM python:3.11-slim AS mlflow

RUN pip install --no-cache-dir "mlflow>=2.12,<3"

EXPOSE 5000
VOLUME /mlruns

CMD ["mlflow", "server", "--backend-store-uri", "file:///mlruns", "--host", "0.0.0.0", "--port", "5000"]
