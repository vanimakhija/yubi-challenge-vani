# Two targets:
#   pipeline (default, last stage): generate -> train -> evaluate -> benchmark -> report
#   dashboard: same plus Streamlit (docker build --target dashboard ...)

FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg
WORKDIR /app
COPY requirements.txt .
# --no-compile skips byte-compiling ~10k files the pipeline never imports (tests,
# docs, unused submodules). The warm-up import then compiles only what is used,
# so the pipeline and its spawned benchmark workers start fast.
RUN pip install --no-cache-dir --no-compile -r requirements.txt \
 && PYTHONDONTWRITEBYTECODE= python -c "import numpy, scipy.sparse, sklearn.linear_model, sklearn.feature_extraction.text, sklearn.pipeline, sklearn.calibration, sklearn.metrics, joblib, matplotlib.pyplot, hypothesis, pytest, yaml, jsonschema; from faker import Faker; Faker('en_IN').name()"
RUN useradd --create-home appuser


FROM base AS dashboard
COPY requirements-dashboard.txt .
RUN pip install --no-cache-dir --no-compile -r requirements-dashboard.txt
COPY policies/ policies/
COPY src/ src/
COPY tests/ tests/
COPY examples/ examples/
RUN mkdir -p data artifacts reports && chown -R appuser /app
USER appuser
EXPOSE 8501
CMD ["sh", "-c", "python -m src.main --no-benchmark && streamlit run src/app/dashboard.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true"]


FROM base AS pipeline
COPY policies/ policies/
COPY src/ src/
COPY tests/ tests/
COPY examples/ examples/
RUN mkdir -p data artifacts reports && chown -R appuser /app
USER appuser
# Tests: docker run --rm <image> python -m pytest -q -p no:cacheprovider
CMD ["python", "-m", "src.main"]
