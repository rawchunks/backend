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

exec uvicorn server:app \
  --host 0.0.0.0 \
  --port "${PORT:-8080}" \
  --workers 1 \
  --timeout-keep-alive 300
