FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY tests/ tests/

RUN useradd --create-home appuser && mkdir -p data && chown appuser data
USER appuser

# Default: regenerate the dataset into /app/data (mount a volume to keep it).
CMD ["python", "-m", "src.generator", "generate"]
