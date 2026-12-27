# syntax=docker/dockerfile:1.7
FROM us-east1-docker.pkg.dev/gen-lang-client-0035632562/compose/acestep-xl-15@sha256:1b1b512f896279c6b04e01e4d4529b95ecad5749f69b8c3b1cd6c206734302ab

COPY overlay /tmp/rawchunks-overlay
COPY source.json /tmp/rawchunks-source.json
COPY patch.py /tmp/rawchunks-patch.py
RUN python3 /tmp/rawchunks-patch.py && rm -r /tmp/rawchunks-overlay /tmp/rawchunks-source.json /tmp/rawchunks-patch.py
COPY weights.json /app/ACE-Step-1.5/weights.json

ENV AUDIOSEAL_CACHE_DIR=/app/ACE-Step-1.5/.cache \
    TORCH_CUDA_ARCH_LIST="12.0" \
    ACESTEP_ATTENTION_BACKEND="flash_attn_2" \
    ACESTEP_GCS_TRANSPORT="https"

# Install pinned runtime dependencies (zero unpinned pip specs, zero soxr, clean-room MSST only).
# Keep torch==2.10.0+cu128, torchaudio, triton==3.6.0, and cuda-bindings==12.9.4 from the base image intact
# by installing pure-Python/cu12-safe deps first and packages declaring torch/cu13 extras with --no-deps.
RUN uv pip install --no-upgrade --python /app/ACE-Step-1.5/.venv/bin/python \
      redis==6.4.0 onnxruntime==1.32.0 \
      "google-cloud-storage[grpc]==3.18.0" grpcio==1.86.0 \
      faiss-cpu==1.16.1 pyyaml==6.0.4 miniaudio==1.73 \
      apache-tvm-ffi==0.1.16 ninja==1.13.2 nvidia-ml-py==13.620.70 \
      portalocker==4.5.0 tabulate==0.10.0 && \
    uv pip install --no-deps --python /app/ACE-Step-1.5/.venv/bin/python \
      flashinfer-python==0.7.8 \
      "flashinfer-jit-cache @ https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.8/flashinfer_jit_cache-0.7.8%2Bcu129-cp39-abi3-manylinux_2_28_x86_64.whl" \
      "flashinfer-jit-cache-sm120f @ https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.8/flashinfer_jit_cache_sm120f-0.7.8%2Bcu129-cp39-abi3-manylinux_2_28_x86_64.whl" \
      rotary-embedding-torch==0.6.5 \
      "audioseal @ https://github.com/facebookresearch/audioseal/archive/1681661c2cad0c1bc2fa1ea7b96aff2b4465a6f4.tar.gz" \
      omegaconf==2.4.0 einops==0.8.2 \
      swift-f0==0.3.0 inworld-voice-isolation==1.0.0 \
      "hsvc @ https://github.com/IAHispano/HSVC/archive/495d0411ab865a81716c903e889093e2564a46d2.tar.gz"

# Install private MIT Rust PyO3 cp310-abi3 `dsp` wheel from Artifact Registry via BuildKit secret (zero tokens in layers).
ARG DSP_VERSION
RUN --mount=type=secret,id=ar_token \
    test -n "${DSP_VERSION}" && \
    AR_TOKEN="$(cat /run/secrets/ar_token)" && \
    uv pip install --no-deps --python /app/ACE-Step-1.5/.venv/bin/python \
      --index-url "https://oauth2accesstoken:${AR_TOKEN}@us-central1-python.pkg.dev/gen-lang-client-0035632562/dsp/simple/" \
      "dsp==${DSP_VERSION}"

# D1 License Hygiene: purge LGPL/GPL audio binaries & libraries (libsndfile1, soundfile, soxr, ffmpeg)
# and retarget hsvc site-packages to MIT `dsp` + PSF `wave` + BSD-3 `scipy`.
COPY cleanroom.py /tmp/rawchunks-cleanroom.py
RUN uv pip uninstall --python /app/ACE-Step-1.5/.venv/bin/python soundfile soxr || true && \
    apt-get purge -y --auto-remove ffmpeg libsndfile1 libsndfile1-dev || true && \
    rm -rf /var/lib/apt/lists/* && \
    /app/ACE-Step-1.5/.venv/bin/python /tmp/rawchunks-cleanroom.py && \
    rm -f /tmp/rawchunks-cleanroom.py

RUN DSP_VERSION="${DSP_VERSION}" /app/ACE-Step-1.5/.venv/bin/python -c "import hashlib, importlib.metadata as m, importlib.util, os, shutil, sys, tempfile, numpy as np, torch, torchaudio, tvm_ffi, ninja, pynvml, flashinfer, flashinfer_jit_cache, audioseal, hsvc, faiss, scipy, miniaudio, dsp, swift_f0; from transformers.modeling_layers import GradientCheckpointingLayer; from transformers.audio_utils import AudioInput, load_audio; from inworld import voice_isolation; from pathlib import Path; from audioseal import AudioSeal; from audioseal.libs.moshi.utils.compile import jit_script; from flashinfer import BatchDecodeWithPagedKVCacheWrapper, BatchPrefillWithPagedKVCacheWrapper; from flashinfer.jit import env as fi_env; from flashinfer.jit._cuda_architecture import cuda_binary_target_compatibility_score; from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient; from google.cloud.storage.asyncio.async_multi_range_downloader import AsyncMultiRangeDownloader; sys.path.insert(0, '/app/ACE-Step-1.5'); from acestep.handler import AceStepHandler; from acestep.audio_utils import read_audio_array, read_audio_info, resample_audio, write_audio_array; from acestep.api.http import clean, swap, separate, synth; wm = separate.load_weights_manifest(); assert Path('/app/ACE-Step-1.5/weights.json').is_file() and len(wm) >= 21 and 'msst-6stem-clean' in wm and 'acestep-5Hz-lm-4B' in wm and 'livesynth-clean' in wm, len(wm); assert all(wm[mid].get('commercial_clean') is True and separate._is_hex64(str(wm[mid].get('sha256') or '')) for mid in ('msst-6stem-clean', 'msst-drumkit-5piece-clean', 'msst-dereverb-clean', 'msst-debleed-clean', 'livesynth-clean')), [wm.get(m) for m in ('msst-6stem-clean', 'msst-drumkit-5piece-clean', 'msst-dereverb-clean', 'msst-debleed-clean', 'livesynth-clean')]; assert torch.__version__.startswith('2.10.0+cu128') and torch.version.cuda == '12.8', (torch.__version__, torch.version.cuda); assert m.version('flashinfer-python') == '0.7.8', m.version('flashinfer-python'); fi_provs = fi_env._get_aot_providers(); fi_mod = 'batch_prefill_with_kv_cache_dtype_q_bf16_dtype_kv_e4m3_dtype_o_bf16_dtype_idx_i32_head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_False_use_logits_cap_False_f16qk_False_token_head_sf_kv_stride_equal'; assert len(fi_provs) == 1 and fi_provs[0].provider_id == 'sm120f' and cuda_binary_target_compatibility_score('sm120f', 'sm120a') is not None, fi_provs; assert fi_mod in fi_provs[0].modules and (fi_provs[0].jit_cache_dir / fi_mod / f'{fi_mod}.so').is_file(), fi_mod; assert importlib.util.find_spec('audio_separator') is None; assert m.version('dsp') == os.environ['DSP_VERSION'] and dsp.__version__ == os.environ['DSP_VERSION'], f'Wrong dsp: {m.version(\"dsp\")} / {dsp.__version__}'; assert all(callable(getattr(dsp, fn, None)) for fn in ('encode_wav', 'encode_flac', 'measure_loudness', 'normalize_loudness', 'remix_vocal_swap')); assert importlib.util.find_spec('soundfile') is None and importlib.util.find_spec('soxr') is None and shutil.which('ffmpeg') is None; rs = resample_audio((0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(44100, dtype=np.float32) / 44100.0)).astype(np.float32), 44100, 48000); assert abs(float(np.max(np.abs(rs))) - 0.3) < 0.02, float(np.max(np.abs(rs))); td = Path(tempfile.mkdtemp()); t = np.arange(48000, dtype=np.float32) / 48000.0; sig = np.stack([0.35 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=1); fp = write_audio_array(td / 'rt.flac', sig, 48000, 'flac'); info = read_audio_info(fp); assert info.samplerate == 48000 and info.frames == 48000, info; dec, sr = read_audio_array(fp, always_2d=True); assert sr == 48000 and dec.shape == (48000, 2) and float(np.max(np.abs(dec - sig))) < 1e-3; sl, sr2 = read_audio_array(fp, always_2d=True, start=4800, frames=2400); assert sr2 == 48000 and sl.shape == (2400, 2) and float(np.max(np.abs(sl - sig[4800:7200]))) < 1e-3; shutil.rmtree(td); AudioSeal.load_generator('audioseal_wm_16bits'); cache_dir = Path('/app/ACE-Step-1.5/.cache/audioseal'); hashed = cache_dir / hashlib.sha1(b'/facebook/audioseal/resolve/main/generator_base.pth').hexdigest()[:24]; target = cache_dir / 'generator_base.pth'; (not target.is_file() and hashed.is_file() and os.link(hashed, target)); assert os.path.isfile('/app/ACE-Step-1.5/.cache/audioseal/generator_base.pth'), list(cache_dir.iterdir()); print('Verified torch:', torch.__version__, 'flashinfer:', m.version('flashinfer-python'), 'aot_sm120f_modules:', len(fi_provs[0].modules), 'dsp:', dsp.__version__, 'acestep + transformers + swift_f0 + inworld + hsvc + msst + miniaudio FLAC zero-LGPL OK')" && \
    HF_HUB_OFFLINE=1 HF_HOME=/tmp/checkpoints ACESTEP_CHECKPOINTS_DIR=/tmp/checkpoints CHECKPOINTS_DIR=/tmp/checkpoints /app/ACE-Step-1.5/.venv/bin/python -c "import os, sys; sys.path.insert(0, '/app/ACE-Step-1.5'); from acestep.api.http.watermark import _resolve_checkpoint, get_generator, GENERATOR_CHECKPOINT, GENERATOR_CARD; assert os.path.isfile('/app/ACE-Step-1.5/.cache/audioseal/generator_base.pth'); resolved = _resolve_checkpoint(GENERATOR_CHECKPOINT, GENERATOR_CARD); assert resolved == '/app/ACE-Step-1.5/.cache/audioseal/generator_base.pth', resolved; gen = get_generator(device='cpu'); assert gen is not None; print('Verified 100% offline AudioSeal generator:', resolved)"

WORKDIR /app/ACE-Step-1.5
EXPOSE 8001
CMD ["sh", "-c", "exec uv run --no-sync python -m acestep.api_server --host 0.0.0.0 --port \"${PORT:-8001}\""]
