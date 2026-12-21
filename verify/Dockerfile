FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS exporter

WORKDIR /build

RUN DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.9.1+cpu \
        torchaudio==2.9.1+cpu \
    && pip install --no-cache-dir \
        numpy==2.5.5 \
        scipy==1.18.1 \
        onnx==1.23.2 \
        onnxruntime==1.32.0 \
        silero-vad==6.3 \
        audioseal==0.2.1 \
        omegaconf==2.4.0 \
        einops==0.8.2

COPY export.py /build/export.py
COPY clean-models /build/clean-models
RUN python /build/export.py /app/models --clean-speaker-dir /build/clean-models

FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS runtime

WORKDIR /app

COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.9.1+cpu \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /app/requirements.txt

COPY --from=exporter /app/models /app/models
COPY app.py export.py gender.json /app/

RUN python -c 'import hmac, pathlib, miniaudio, app, export; \
    models_dir = pathlib.Path("/app/models"); \
    manifest = export.verify_models_manifest(models_dir); \
    assert manifest.get("variant") == "clean" and manifest.get("commercial_clean") is True; \
    expected = {"vad", "encoder", "spoof", "watermark", "nap"}; \
    assert set(manifest["models"]) == expected; \
    assert all(hmac.compare_digest(export.sha256_file(models_dir / v["file"]), v["sha256"]) and hmac.compare_digest(v["sha256"], export.PINNED_MODEL_SHA256[k]) for k, v in manifest["models"].items()); \
    assert app.load_gender_centroids() is not None; \
    print("verify runtime self-check OK:", {k: v["sha256"][:12] for k, v in manifest["models"].items()}, "variant=", manifest.get("variant"), "commercial_clean=", manifest.get("commercial_clean"))'

RUN useradd --uid 1000 --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8003

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    ORT_NUM_THREADS=2 \
    TORCH_NUM_THREADS=2 \
    VERIFY_MODELS_DIR=/app/models \
    TMPDIR=/tmp \
    XDG_CACHE_HOME=/tmp/cache

CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port \"${PORT:-8003}\" --workers 1"]
