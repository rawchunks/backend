#!/usr/bin/env bash
set -euo pipefail

# Enable PyTorch expandable_segments ONLY on full datacenter GPUs (>=60 GB VRAM).
# Fractional NVIDIA GRID vGPUs (<60 GB) do not support CUDA Virtual Memory Management (VMM).
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
  if [[ -n "${VRAM_MIB}" && "${VRAM_MIB}" =~ ^[0-9]+$ && "${VRAM_MIB}" -ge 60000 ]]; then
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  else
    unset PYTORCH_CUDA_ALLOC_CONF || true
  fi
fi

export GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS="${GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS:-true}"
export GCS_TRANSPORT="${GCS_TRANSPORT:-grpc}"
export KLEIN_ENABLED="${KLEIN_ENABLED:-false}"
export KLEIN_GCS_PREFIX="${KLEIN_GCS_PREFIX:-flux-3-image-klein}"
export KLEIN_MODELS_DIR="${KLEIN_MODELS_DIR:-${MODELS_DIR:-/tmp/ltx-2.5}/flux-3-image-klein}"

if [[ "${KLEIN_ENABLED}" == "true" || "${KLEIN_ENABLED}" == "1" ]]; then
  mkdir -p "${KLEIN_MODELS_DIR}"
fi

exec uvicorn server:app \
  --host 0.0.0.0 \
  --port "${PORT:-8080}" \
  --workers 1 \
  --timeout-keep-alive 300
