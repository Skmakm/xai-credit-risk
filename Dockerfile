# syntax=docker/dockerfile:1.7
#
# Multi-stage build. Targets:
#   runtime  (default, LAST stage) - FastAPI scoring service   -> Render / any container host
#   demo                           - Streamlit demo            -> Hugging Face Spaces / compose
#   mlflow                         - MLflow tracking UI        -> compose profile "tools"
#
# The calibrated model bundle (artifacts/) is baked in, so the image is
# self-contained: `docker run -p 8000:8000 <image>` is a working API.
# Serving deps are pinned in requirements/serve.lock.txt (torch-free).

ARG PYTHON_VERSION=3.11

# ── base: OS libs + unprivileged user ────────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# libgomp1: OpenMP runtime required by LightGBM wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

# ── deps: pinned serving dependencies in a venv ──────────────────────
FROM base AS deps
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements/serve.lock.txt /tmp/serve.lock.txt
RUN pip install --upgrade pip && pip install -r /tmp/serve.lock.txt

FROM deps AS demo-deps
RUN pip install -c /tmp/serve.lock.txt "streamlit>=1.30" "matplotlib>=3.8" "plotly>=5.17"

# ── mlflow: tracking UI (opt-in) ─────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS mlflow
RUN pip install --no-cache-dir "mlflow>=2.12,<3"
EXPOSE 5000
VOLUME /mlruns
CMD ["mlflow", "server", "--backend-store-uri", "file:///mlruns", "--host", "0.0.0.0", "--port", "5000"]

# ── demo: Streamlit UI ───────────────────────────────────────────────
FROM base AS demo
COPY --from=demo-deps /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=8501
WORKDIR /app
COPY src/ src/
COPY artifacts/ artifacts/
COPY results/ results/
COPY app.py .
USER app
EXPOSE 8501
CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]

# ── runtime: FastAPI scoring service (default target) ────────────────
FROM base AS runtime
COPY --from=deps /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    NUMBA_CACHE_DIR=/tmp/numba \
    PORT=8000 \
    WEB_CONCURRENCY=1 \
    ENVIRONMENT=production
WORKDIR /app
COPY src/ src/
COPY api/ api/
COPY artifacts/ artifacts/
COPY results/ results/
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os,sys,urllib.request; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=3).status == 200 else 1)"
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY} --proxy-headers --forwarded-allow-ips='*'"]
