# PulseQueue — AI Triage Co-Pilot (research prototype, synthetic data only)
# Core runtime only: BM25 + TF-IDF retrieval, no torch, boots in seconds.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EMBEDDING_BACKEND=tfidf \
    SEED_ON_START=true \
    DEMO_MODE=true \
    PORT=7860

WORKDIR /app

# Dependencies first for layer caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Application: backend (incl. trained artifacts), static frontend, synthetic data
COPY backend/ backend/
COPY frontend/ frontend/
COPY data/ data/
COPY scripts/ scripts/

# Writable runtime state. Platforms such as Hugging Face Spaces may run the
# container as a non-root UID, so the SQLite database and trace log directories
# must be writable by any user.
RUN mkdir -p /app/data /app/logs && chmod 777 /app/data /app/logs

# HF Spaces injects PORT; fall back to 7860 locally
EXPOSE 7860
CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
