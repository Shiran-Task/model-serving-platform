FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    ARTIFACT_DIR=/data/artifacts

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY alembic.ini .
COPY alembic ./alembic
COPY app ./app
COPY sample_models ./sample_models

# Sample models are generated at build time (fixed seeds), so they always match
# the scikit-learn version installed in the image.
RUN python sample_models/train_classifier.py \
    && python sample_models/generate_all.py

RUN useradd --system --uid 10001 app \
    && mkdir -p /data/artifacts \
    && chown -R app /data

USER app

EXPOSE 8000

# One worker on purpose: the loaded-model cache is per process.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1"]
