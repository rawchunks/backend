# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04@sha256:44e43f0e0bcca1fc6fdc775e6002c67834bf78d39eb1fd76825240fc79ba4a49

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    ACESTEP_ATTENTION_BACKEND="flash_attn_2" \
    HSVC_CACHE_DIR=/tmp/hsvc-cache

# Zero GPL/LGPL audio packages: no ffmpeg, no libsndfile1
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv python3-pip ca-certificates curl unzip bzip2 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

RUN python3 -m pip install --break-system-packages --no-cache-dir uv==0.13.13

# Install PyTorch 2.10.0+cu128 (Blackwell RTX PRO 6000 sm_120 native) + pinned zero-LGPL HSVC stack
RUN uv pip install --break-system-packages \
      --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.10.0+cu128 torchaudio==2.10.0+cu128 && \
    uv pip install --break-system-packages \
      numpy==2.5.5 scipy==1.18.1 miniaudio==1.73 faiss-cpu==1.16.1 onnxruntime==1.32.0 \
      transformers==5.27.0 safetensors==0.8.0 pyyaml==6.0.4 einops==0.8.2 \
      rotary-embedding-torch==0.6.5 httpx==0.29.0 \
      "google-cloud-storage[grpc]==3.18.0" grpcio==1.86.0 \
      tqdm==4.70.1 tensorboard==2.22.0 && \
    uv pip install --break-system-packages --no-deps \
      swift-f0==0.3.0 inworld-voice-isolation==1.0.0 \
      "hsvc @ https://github.com/IAHispano/HSVC/archive/495d0411ab865a81716c903e889093e2564a46d2.tar.gz"

# Separate lightweight layer for HuggingFace parquet shard streaming (preserves cached cu128 torch layer)
RUN uv pip install --break-system-packages pyarrow==26.0.1

# Install private MIT Rust PyO3 cp310-abi3 `dsp` wheel from Artifact Registry via BuildKit secret (zero tokens in layers).
ARG DSP_VERSION
RUN --mount=type=secret,id=ar_token \
    test -n "${DSP_VERSION}" && \
    AR_TOKEN="$(cat /run/secrets/ar_token)" && \
    uv pip install --break-system-packages --no-deps \
      --index-url "https://oauth2accesstoken:${AR_TOKEN}@us-central1-python.pkg.dev/gen-lang-client-0035632562/dsp/simple/" \
      "dsp==${DSP_VERSION}"

WORKDIR /app
COPY audio.py train.py corpus.py pretrain.py refenc.py /app/

# D1 License Hygiene: retarget MIT hsvc site-packages to MIT `dsp` + PSF `wave` + BSD-3 `scipy` and verify zero LGPL/GPL.
COPY cleanroom.py /tmp/cleanroom.py
RUN uv pip uninstall --break-system-packages soundfile soxr || true && \
    python3 /tmp/cleanroom.py && \
    rm -f /tmp/cleanroom.py

RUN DSP_VERSION="${DSP_VERSION}" python3 -c "import importlib.metadata as m, importlib.util, os, shutil, tempfile, numpy as np, torch, torchaudio, hsvc, faiss, scipy, miniaudio, onnxruntime, httpx, pyarrow.parquet, dsp, audio, train; from pathlib import Path; from inworld import voice_isolation; from google.cloud import storage; assert torch.__version__.startswith('2.10.0+cu128'), torch.__version__; assert m.version('dsp') == os.environ['DSP_VERSION'] and dsp.__version__ == os.environ['DSP_VERSION'], f'Wrong dsp: {m.version(\"dsp\")} / {dsp.__version__}'; assert all(callable(getattr(dsp, fn, None)) for fn in ('encode_wav', 'encode_flac', 'normalize_loudness')); assert callable(train.analyze_wave_activity) and callable(train.format_user_error); assert importlib.util.find_spec('soundfile') is None and importlib.util.find_spec('soxr') is None and shutil.which('ffmpeg') is None; rs = audio.resample_audio((0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(44100, dtype=np.float32) / 44100.0)).astype(np.float32), 44100, 48000); assert abs(float(np.max(np.abs(rs))) - 0.3) < 0.02, float(np.max(np.abs(rs))); t = np.arange(96000, dtype=np.float32) / 48000.0; sig = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32); td = Path(tempfile.mkdtemp()); fp = td / 'rt.flac'; audio.write_flac(fp, sig, 48000, 16); info = audio.read_audio_info(fp); assert info.format == 'FLAC' and info.samplerate == 48000 and info.frames == 96000, info; dec, sr = audio.read_audio(fp); mono = dec.mean(axis=1) if dec.ndim > 1 else dec; assert sr == 48000 and float(np.max(np.abs(mono - sig))) < 1e-3; sl, sr2 = audio.read_audio(fp, start=10000, frames=4800); sl_m = sl.mean(axis=1) if sl.ndim > 1 else sl; assert sr2 == 48000 and len(sl_m) == 4800 and float(np.max(np.abs(sl_m - sig[10000:14800]))) < 1e-3; shutil.rmtree(td); print('Verified lean zero-LGPL voice-train image + unity resample + 48kHz FLAC roundtrip/seek:', torch.__version__, 'dsp=', dsp.__version__)"

ENTRYPOINT ["python3", "/app/train.py"]
