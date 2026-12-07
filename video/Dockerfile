FROM nvidia/cuda:13.0.1-devel-ubuntu24.04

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
    ffmpeg \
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

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /opt

# Clone official Lightricks/LTX-2 runtime (Apache-2.0, v1.6.2+)
RUN git clone --depth 1 https://github.com/Lightricks/LTX-2.git /opt/ltx

# Step 1: Install pure-Python / HuggingFace / GCS DirectPath gRPC / FastAPI dependencies
RUN uv pip install --system --break-system-packages \
    "transformers>=5.8.0,<5.15" \
    "accelerate>=1.5.0" \
    einops \
    numpy \
    colour-science \
    safetensors \
    "scipy>=1.14" \
    av \
    tqdm \
    pillow \
    openimageio \
    "cloudpickle>=3.1" \
    typing-extensions \
    fastapi \
    "uvicorn[standard]" \
    httpx \
    pydantic \
    "google-cloud-storage[grpc]>=3.0.0" \
    grpc-google-iam-v1 \
    google-crc32c \
    grpcio \
    setuptools \
    wheel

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
    uv pip install --system --break-system-packages --no-deps \
    --find-links https://whl.natten.org \
    natten==0.21.7+torch2130cu130 && \
    uv pip install --system --break-system-packages --no-deps \
    /opt/ltx/packages/ltx-core \
    /opt/ltx/packages/ltx-pipelines

# Step 3: Build official ltx-kernels for Blackwell RTX PRO 6000 (sm_120a NVFP4 + LinearGELU inductor pass)
RUN CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="12.0" \
    MAX_JOBS=16 \
    uv pip install --system --break-system-packages --no-build-isolation --no-deps \
    /opt/ltx/packages/ltx-kernels

WORKDIR /app
# Pre-bake deterministic 4x pixel-space neural super-resolution weights (9.4 MB total, zero diffusion hallucination)
RUN mkdir -p /app/weights && \
    curl -fsSL -o /app/weights/realesr-general-x4v3.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth && \
    curl -fsSL -o /app/weights/realesr-general-wdn-x4v3.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth

ENV TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
    TORCHINDUCTOR_AUTOGRAD_CACHE=1 \
    TORCHINDUCTOR_CACHE_DIR=/tmp/ltx-2.5-cache/inductor

# Clone & install official Apache-2.0 black-forest-labs/flux-3-image-klein core (pinned commit SHA, --no-deps)
ARG FLUX3_COMMIT=bfc8889a4497f846416f253a3972a1941ac698b9
RUN git init /opt/flux3 && \
    git -C /opt/flux3 remote add origin https://github.com/black-forest-labs/flux-3-image-klein.git && \
    git -C /opt/flux3 fetch --depth 1 origin "${FLUX3_COMMIT}" && \
    git -C /opt/flux3 checkout --detach FETCH_HEAD && \
    uv pip install --system --break-system-packages --no-build-isolation --no-deps /opt/flux3

COPY config.py /app/config.py
COPY schemas.py /app/schemas.py
COPY storage.py /app/storage.py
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
RUN chmod +x /app/entrypoint.sh

# Build-time smoke check across PyTorch, cuDNN, NATTEN, transformers, ltx-kernels NVFP4, flux3 core, GCS DirectPath gRPC, and all 14 video modules
RUN python3 -c "import importlib.metadata as m, shutil, google_crc32c, torch, torchvision, torchaudio, natten, accelerate, transformers, ltx_core, ltx_pipelines, ltx_kernels, flux3; from ltx_kernels import nvfp4; from flux3 import dit, text_encoder, autoencoder, pipeline, sampling, bbox, checkpoint; from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient; from google.cloud.storage.asyncio.async_multi_range_downloader import AsyncMultiRangeDownloader; from google.cloud.storage.asyncio.async_appendable_object_writer import AsyncAppendableObjectWriter; import config, schemas, storage, media, msr, upscale, flux, runner, fleet, engine, stream, render, images, server; assert shutil.which('gcc'), 'Missing gcc'; assert torch.__version__ == '2.13.0+cu130', f'Wrong torch: {torch.__version__}'; cudnn_v = m.version('nvidia-cudnn-cu13'); assert cudnn_v == '9.24.0.43', f'Wrong cudnn: {cudnn_v}'; natten_v = m.version('natten'); assert natten_v == '0.21.7+torch2130cu130', f'Wrong natten: {natten_v}'; tv = tuple(int(p) for p in transformers.__version__.split('.')[:2]); assert (5, 8) <= tv < (5, 15), f'Wrong transformers: {transformers.__version__}'; print('BUILD SMOKE OK:', torch.__version__, cudnn_v, natten_v, transformers.__version__, flux3.__file__)"

EXPOSE 8080
ENTRYPOINT ["/app/entrypoint.sh"]
