# Hugging Face Spaces (Docker SDK) image for the Streamlit demo.
# Assembled by .github/workflows/deploy-hf-space.yml; the build context is
# a copy of src/, artifacts/, results/, app.py and requirements/.
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 user

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/app \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/matplotlib
WORKDIR /home/user/app

COPY --chown=user requirements/serve.lock.txt /tmp/serve.lock.txt
RUN pip install --no-cache-dir --user -r /tmp/serve.lock.txt \
    && pip install --no-cache-dir --user -c /tmp/serve.lock.txt \
        "streamlit>=1.30" "matplotlib>=3.8" "plotly>=5.17"

COPY --chown=user src/ src/
COPY --chown=user artifacts/ artifacts/
COPY --chown=user results/ results/
COPY --chown=user app.py .

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
