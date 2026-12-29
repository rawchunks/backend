# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:13.0.1-devel-ubuntu24.04@sha256:7d2f6a8c2071d911524f95061a0db363e24d27aa51ec831fcccf9e76eb72bc92

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MODELS_DIR=/tmp/ltx-2.5 \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    python3-pip \
    git \
    curl \
    bzip2 \
    gcc \
    g++ \
    libc6-dev \
    ninja-build \
    libgl1 \
    libglib2.0-0 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.12 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.12 /usr/bin/python

# Official unmodified Cisco OpenH264 2.7.0 dynamic binary (BSD-2-Clause + Cisco MPEG-LA patent coverage per BINARY_LICENSE.txt)
RUN curl -fsSL "https://ciscobinary.openh264.org/libopenh264-2.7.0-linux64.8.so.bz2" -o /tmp/libopenh264.so.bz2 && \
    echo "44ad0dd2c5af2bac84d26f89f2eb4e268708b8739323d15d33837f7221ce4980  /tmp/libopenh264.so.bz2" | sha256sum -c - && \
    bzip2 -d -c /tmp/libopenh264.so.bz2 > /usr/local/lib/libopenh264.so.8 && \
    echo "1522f873a482923c5ec018a4415e1866898197528828c50f90fd300c94620df3  /usr/local/lib/libopenh264.so.8" | sha256sum -c - && \
    rm -f /tmp/libopenh264.so.bz2 && \
    ln -sf /usr/local/lib/libopenh264.so.8 /usr/local/lib/libopenh264.so && \
    ldconfig

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /opt

# Clone official Lightricks/LTX-2 runtime (Apache-2.0, pinned v1.6.3 commit SHA)
ARG LTX2_COMMIT=c3a7efb18256cba2d76cc32f5b47811d7c9ad642
RUN git init /opt/ltx && \
    git -C /opt/ltx remote add origin https://github.com/Lightricks/LTX-2.git && \
    git -C /opt/ltx fetch --depth 1 origin "${LTX2_COMMIT}" && \
    git -C /opt/ltx checkout --detach FETCH_HEAD

# Step 1: Install pinned pure-Python / HuggingFace / GCS DirectPath gRPC / FastAPI / zero-GPL audio dependencies
RUN uv pip install --system --break-system-packages \
    transformers==5.14.1 \
    accelerate==1.16.0 \
    einops==0.8.2 \
    numpy==2.5.5 \
    colour-science==0.4.7 \
    safetensors==0.8.0 \
    scipy==1.18.1 \
    miniaudio==1.73 \
    tqdm==4.70.1 \
    pillow==13.0.0 \
    openimageio==3.2.3.0 \
    cloudpickle==3.1.3 \
    typing-extensions==4.16.0 \
    fastapi==0.166.0 \
    "uvicorn[standard]==0.56.0" \
    httpx==0.29.0 \
    pydantic==2.14.4 \
    "google-cloud-storage[grpc]==3.18.0" \
    grpc-google-iam-v1==0.14.6 \
    google-crc32c==1.9.1 \
    grpcio==1.86.0 \
    setuptools==84.2.1 \
    wheel==0.48.0

# Step 2: Install exact CUDA 13.0 PyTorch + NATTEN + LTX-2.5 packages matching Blackwell driver 580.xx
RUN uv pip uninstall --system --break-system-packages torch torchvision torchaudio || true && \
    uv pip install --system --break-system-packages \
    --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.13.0+cu130 \
    torchvision==0.28.0+cu130 && \
    uv pip install --system --break-system-packages --no-deps \
    --index-url https://download.pytorch.org/whl/test/cu130 \
    torchaudio==2.11.0+cu130 && \
    uv pip install --system --break-system-packages --no-deps \
    nvidia-cudnn-cu13==9.24.0.43 && \
    curl -fsSL "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.7/natten-0.21.7%2Btorch2130cu130-cp312-cp312-linux_x86_64.whl" \
    -o /tmp/natten-0.21.7+torch2130cu130-cp312-cp312-linux_x86_64.whl && \
    echo "ac9b3bfab85b064d1868db3b32b9aa251a23a6346e329908f4020d9074040e5e  /tmp/natten-0.21.7+torch2130cu130-cp312-cp312-linux_x86_64.whl" | sha256sum -c - && \
    uv pip install --system --break-system-packages --no-deps \
    /tmp/natten-0.21.7+torch2130cu130-cp312-cp312-linux_x86_64.whl && \
    rm -f /tmp/natten-0.21.7+torch2130cu130-cp312-cp312-linux_x86_64.whl && \
    uv pip install --system --break-system-packages --no-deps \
    /opt/ltx/packages/ltx-core \
    /opt/ltx/packages/ltx-pipelines

# Step 3: Build official ltx-kernels for Blackwell RTX PRO 6000 (sm_120a NVFP4 + LinearGELU inductor pass)
RUN CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="12.0" \
    MAX_JOBS=6 \
    uv pip install --system --break-system-packages --no-build-isolation --no-deps \
    /opt/ltx/packages/ltx-kernels

WORKDIR /app
# Pre-bake deterministic 4x pixel-space neural super-resolution weights (9.4 MB total, zero diffusion hallucination)
RUN mkdir -p /app/weights && \
    curl -fsSL -o /app/weights/realesr-general-x4v3.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth && \
    curl -fsSL -o /app/weights/realesr-general-wdn-x4v3.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth && \
    printf '%s\n%s\n' \
    '8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292  /app/weights/realesr-general-x4v3.pth' \
    '1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca  /app/weights/realesr-general-wdn-x4v3.pth' \
    | sha256sum -c -

ENV TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
    TORCHINDUCTOR_AUTOGRAD_CACHE=1 \
    TORCHINDUCTOR_CACHE_DIR=/tmp/ltx-2.5-cache/inductor

# Clone & install FLUX Kommunity License v1.0 black-forest-labs/flux-3-image-klein core (pinned commit SHA, --no-deps)
ARG FLUX3_COMMIT=bfc8889a4497f846416f253a3972a1941ac698b9
RUN git init /opt/flux3 && \
    git -C /opt/flux3 remote add origin https://github.com/black-forest-labs/flux-3-image-klein.git && \
    git -C /opt/flux3 fetch --depth 1 origin "${FLUX3_COMMIT}" && \
    git -C /opt/flux3 checkout --detach FETCH_HEAD && \
    uv pip install --system --break-system-packages --no-build-isolation --no-deps /opt/flux3

# Install private MIT Rust PyO3 cp310-abi3 `dsp` wheel from Artifact Registry via BuildKit secret (zero tokens in layers).
ARG DSP_VERSION
RUN --mount=type=secret,id=ar_token \
    test -n "${DSP_VERSION}" && \
    AR_TOKEN="$(cat /run/secrets/ar_token)" && \
    uv pip install --system --break-system-packages --no-deps \
    --index-url "https://oauth2accesstoken:${AR_TOKEN}@us-central1-python.pkg.dev/gen-lang-client-0035632562/dsp/simple/" \
    "dsp==${DSP_VERSION}"

COPY config.py /app/config.py
COPY schemas.py /app/schemas.py
COPY storage.py /app/storage.py
COPY mp4.py /app/mp4.py
COPY media.py /app/media.py
COPY msr.py /app/msr.py
COPY upscale.py /app/upscale.py
COPY flux.py /app/flux.py
COPY runner.py /app/runner.py
COPY fleet.py /app/fleet.py
COPY engine.py /app/engine.py
COPY stream.py /app/stream.py
COPY render.py /app/render.py
COPY images.py /app/images.py
COPY server.py /app/server.py
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh && python3 -c "import mp4; print('Sanitized ltx_pipelines:', mp4.sanitize_ltx_package())" && \
    mkdir -p /tmp/ltx-2.5 /tmp/ltx-2.5-cache && chown -R 1000:1000 /app /tmp/ltx-2.5 /tmp/ltx-2.5-cache

USER 1000:1000

# Build-time smoke check across PyTorch, cuDNN, NATTEN, transformers, ltx-kernels NVFP4, flux3 core, GCS DirectPath gRPC, Cisco OpenH264 2.7.0, MIT dsp, and all 15 zero-GPL video modules
RUN DSP_VERSION="${DSP_VERSION}" python3 -c "import importlib.metadata as m, importlib.util, os, shutil, google_crc32c, dsp, miniaudio, torch, torchvision, torchaudio, natten, accelerate, transformers, ltx_core, ltx_pipelines, ltx_kernels, flux3; from ltx_kernels import nvfp4; from flux3 import dit, text_encoder, autoencoder, pipeline, sampling, bbox, checkpoint; from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient; from google.cloud.storage.asyncio.async_multi_range_downloader import AsyncMultiRangeDownloader; from google.cloud.storage.asyncio.async_appendable_object_writer import AsyncAppendableObjectWriter; import config, schemas, storage, mp4, media, msr, upscale, flux, runner, fleet, engine, stream, render, images, server; assert shutil.which('gcc'), 'Missing gcc'; assert importlib.util.find_spec('av') is None, 'PyAV must not be installed'; assert shutil.which('ff' + 'mpeg') is None and shutil.which('ff' + 'probe') is None, 'GPL multimedia binaries must not be installed'; assert mp4.openh264_version()[:3] == (2, 7, 0), f'Wrong OpenH264: {mp4.openh264_version()}'; assert m.version('dsp') == os.environ['DSP_VERSION'] and dsp.__version__ == os.environ['DSP_VERSION'], f'Wrong dsp: {m.version(\"dsp\")} / {dsp.__version__}'; assert callable(getattr(dsp, 'encode_mp3', None)), 'Missing dsp.encode_mp3'; assert torch.__version__ == '2.13.0+cu130', f'Wrong torch: {torch.__version__}'; cudnn_v = m.version('nvidia-cudnn-cu13'); assert cudnn_v == '9.24.0.43', f'Wrong cudnn: {cudnn_v}'; natten_v = m.version('natten'); assert natten_v == '0.21.7+torch2130cu130', f'Wrong natten: {natten_v}'; tv = tuple(int(p) for p in transformers.__version__.split('.')[:2]); assert (5, 8) <= tv < (5, 15), f'Wrong transformers: {transformers.__version__}'; print('BUILD SMOKE OK:', torch.__version__, cudnn_v, natten_v, transformers.__version__, 'dsp=', dsp.__version__, 'openh264=', mp4.openh264_version(), flux3.__file__)"

EXPOSE 8080
ENTRYPOINT ["/app/entrypoint.sh"]
