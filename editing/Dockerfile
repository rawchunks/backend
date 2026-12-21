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
    && mkdir -p /app/.numba-cache \
    && NUMBA_CACHE_DIR=/app/.numba-cache python -c 'import numpy as np, librosa, onnxruntime; y = np.sin(np.linspace(0, 440, 22050, dtype=np.float32)); S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)).astype(np.float32); Sp = S ** 2; M = librosa.power_to_db(librosa.feature.melspectrogram(S=Sp, sr=22050), ref=np.max); oe = librosa.onset.onset_strength(S=M, sr=22050, hop_length=512); librosa.onset.onset_detect(onset_envelope=oe, sr=22050, hop_length=512, backtrack=True); librosa.feature.rms(S=S); librosa.feature.spectral_flatness(S=S); chroma = librosa.feature.chroma_stft(S=Sp, sr=22050); librosa.feature.spectral_centroid(S=S, sr=22050); librosa.feature.spectral_bandwidth(S=S, sr=22050); librosa.feature.spectral_contrast(S=S, sr=22050); mfcc = librosa.feature.mfcc(S=M, n_mfcc=13); synced = librosa.util.sync(np.vstack([mfcc, chroma]), librosa.util.fix_frames(np.array([4, 12, 20, 28, 36]), x_min=0, x_max=S.shape[1]), aggregate=np.mean); librosa.segment.agglomerative(synced, k=2); librosa.segment.recurrence_matrix(synced, mode="affinity", sym=True, width=1, self=False)'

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
    ORT_NUM_THREADS=2 \
    ANALYZE_PARALLEL_WORKERS=2 \
    ANALYZE_MODELS_DIR=/app/models \
    NUMBA_CACHE_DIR=/app/.numba-cache \
    XDG_CACHE_HOME=/tmp/cache

CMD ["sh", "-c", "exec uvicorn analyze:app --host 0.0.0.0 --port \"${PORT:-8002}\" --workers 1"]
