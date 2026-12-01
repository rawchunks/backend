FROM python:3.13-slim

WORKDIR /app

RUN DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir librosa==1.0.1 soundfile scikit-learn uvicorn==0.34.0

COPY analyze.py /app/analyze.py

RUN useradd --uid 1000 --create-home appuser
USER appuser

EXPOSE 8002

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=/tmp/numba-cache \
    XDG_CACHE_HOME=/tmp/cache

CMD ["sh", "-c", "exec uvicorn analyze:app --host 0.0.0.0 --port \"${PORT:-8002}\" --workers 4"]
