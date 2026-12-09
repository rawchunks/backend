FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy==2.5.5 \
    scipy==1.18.1 \
    scikit-learn==1.9.1 \
    numba==0.68.1 \
    joblib==1.6.0 \
    decorator==5.3.2 \
    pooch==1.9.0 \
    typing_extensions==4.16.0 \
    lazy_loader==0.6 \
    msgpack==1.2.4 \
    uvicorn==0.34.0 \
    onnxruntime==1.32.0 \
    && pip install --no-cache-dir --no-deps librosa==1.0.1 \
    && python -c 'import pathlib, librosa; p = pathlib.Path(librosa.__file__).parent / "core" / "audio.py"; s = p.read_text(); assert "import soundfile as sf\nimport soxr\n" in s; p.write_text(s.replace("import soundfile as sf\nimport soxr\n", "sf = lazy.load(\"soundfile\")\nsoxr = lazy.load(\"soxr\")\n", 1))' \
    && python -c 'import numpy as np, librosa, onnxruntime; librosa.stft(np.zeros(4096, dtype=np.float32))'

RUN mkdir -p /app/models
COPY analyze.py /app/analyze.py
COPY analyze.py models* /tmp/models-stage/
RUN rm -f /tmp/models-stage/analyze.py \
    && cp -a /tmp/models-stage/. /app/models/ \
    && rm -rf /tmp/models-stage \
    && useradd --uid 1000 --create-home appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8002

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ORT_NUM_THREADS=1 \
    ANALYZE_MODELS_DIR=/app/models \
    NUMBA_CACHE_DIR=/tmp/numba-cache \
    XDG_CACHE_HOME=/tmp/cache

CMD ["sh", "-c", "exec uvicorn analyze:app --host 0.0.0.0 --port \"${PORT:-8002}\" --workers 2"]
