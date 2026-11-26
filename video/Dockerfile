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

COPY runner.py /app/runner.py
COPY server.py /app/server.py
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

# Build-time smoke check across PyTorch, NATTEN, ltx-kernels NVFP4, GCS DirectPath gRPC, runner.py, and server.py
RUN python3 -c "import shutil, torch, torchvision, torchaudio, natten, accelerate, transformers, ltx_core, ltx_pipelines, ltx_kernels; from ltx_kernels import nvfp4; from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient; from google.cloud.storage.asyncio.async_multi_range_downloader import AsyncMultiRangeDownloader; import runner, server; assert shutil.which('gcc'), 'Missing gcc'; assert torch.__version__ == '2.13.0+cu130', f'Wrong torch: {torch.__version__}'; print('BUILD SMOKE OK:', torch.__version__, natten.__version__, transformers.__version__, shutil.which('gcc'))"

EXPOSE 8080
ENTRYPOINT ["/app/entrypoint.sh"]
