# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04@sha256:44e43f0e0bcca1fc6fdc775e6002c67834bf78d39eb1fd76825240fc79ba4a49

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    ACESTEP_ATTENTION_BACKEND="flash_attn_2" \
    ACESTEP_GCS_TRANSPORT="https" \
    GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS="true" \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    GCS_MOUNT_DIR="/mnt/gcs" \
    PRETRAIN_MAX_WALL_SEC="41400"

# Zero GPL/LGPL audio packages: no ffmpeg, no libsndfile1; minimal C/C++ toolchain for Triton/torch.compile
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-dev python3-venv python3-pip gcc g++ libc6-dev ca-certificates curl unzip bzip2 zstd tar \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

RUN python3 -m pip install --break-system-packages --no-cache-dir uv==0.13.13

# PyTorch 2.10.0+cu128 (Blackwell RTX PRO 6000 sm_120 native) + pinned zero-LGPL clean-room retraining stack
RUN uv pip install --break-system-packages \
      --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.10.0+cu128 torchaudio==2.10.0+cu128 && \
    uv pip install --break-system-packages \
      numpy==2.5.5 scipy==1.18.1 miniaudio==1.73 \
      safetensors==0.8.0 onnx==1.23.2 onnxruntime==1.32.0 \
      einops==0.8.2 pyyaml==6.0.4 \
      mido==1.3.3 mir_eval==0.8.2 webdataset==1.0.2 httpx==0.29.0 pyarrow==26.0.1 \
      "google-cloud-storage[grpc]==3.18.0" grpcio==1.86.0 \
      tqdm==4.70.1

# Install private MIT Rust PyO3 cp310-abi3 `dsp` wheel from Artifact Registry via BuildKit secret (zero tokens in layers).
ARG DSP_VERSION
RUN --mount=type=secret,id=ar_token \
    test -n "${DSP_VERSION}" && \
    AR_TOKEN="$(cat /run/secrets/ar_token)" && \
    uv pip install --break-system-packages --no-deps \
      --index-url "https://oauth2accesstoken:${AR_TOKEN}@us-central1-python.pkg.dev/gen-lang-client-0035632562/dsp/simple/" \
      "dsp==${DSP_VERSION}"

WORKDIR /app
COPY common.py corpora.py msst.py beat.py speaker.py skey.py muscriptor.py /app/
COPY stage.py livesynth.py /app/

RUN uv pip uninstall --break-system-packages soundfile soxr av || true && \
    DSP_VERSION="${DSP_VERSION}" python3 -c "import importlib.metadata as m, importlib.util, os, shutil, numpy, scipy, torch, torchaudio, safetensors, onnx, onnxruntime, mido, mir_eval, webdataset, httpx, pyarrow, dsp, common, corpora, stage, msst, beat, speaker, skey, muscriptor, livesynth; from google.cloud import storage; assert torch.__version__.startswith('2.10.0+cu128'), torch.__version__; assert m.version('dsp') == os.environ['DSP_VERSION'] and dsp.__version__ == os.environ['DSP_VERSION'], f'Wrong dsp: {m.version(\"dsp\")} / {dsp.__version__}'; assert all(callable(getattr(dsp, fn, None)) for fn in ('encode_wav', 'encode_flac', 'measure_loudness', 'normalize_loudness')); assert all(importlib.util.find_spec(p) is None for p in ('soundfile', 'soxr', 'av', 'librosa')); assert shutil.which('ffmpeg') is None and shutil.which('ffprobe') is None; assert shutil.which('gcc') is not None; print('Verified zero-LGPL Gate 4 clean-retrain image:', torch.__version__, 'dsp=', dsp.__version__)"

ENTRYPOINT ["python3"]
CMD ["/app/msst.py"]
