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
    ACESTEP_GCS_TRANSPORT="https" \
    ACESTEP_ROFORMER_BATCH_SIZE="16"

# Install pinned runtime dependencies (zero unpinned pip specs, zero soxr) while
# asserting pinned torch/torchaudio CUDA 12.8 wheels remain intact.
RUN uv pip install --python /app/ACE-Step-1.5/.venv/bin/python \
      redis==6.4.0 audio-separator==0.49.1 onnxruntime==1.32.0 \
      "google-cloud-storage[grpc]==3.18.0" grpcio==1.86.0 \
      faiss-cpu==1.16.1 pyyaml==6.0.4 rotary-embedding-torch==0.6.5 miniaudio==1.73 && \
    uv pip install --no-deps --python /app/ACE-Step-1.5/.venv/bin/python \
      audioseal==0.2.1 omegaconf==2.4.0 einops==0.8.2 && \
    uv pip install --no-deps --python /app/ACE-Step-1.5/.venv/bin/python \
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
# and retarget MIT audio_separator + hsvc site-packages to MIT `dsp` + PSF `wave` + BSD-3 `scipy`.
COPY cleanroom.py /tmp/rawchunks-cleanroom.py
RUN uv pip uninstall --python /app/ACE-Step-1.5/.venv/bin/python soundfile soxr || true && \
    apt-get purge -y --auto-remove ffmpeg libsndfile1 libsndfile1-dev || true && \
    rm -rf /var/lib/apt/lists/* && \
    /app/ACE-Step-1.5/.venv/bin/python /tmp/rawchunks-cleanroom.py && \
    rm -f /tmp/rawchunks-cleanroom.py

RUN DSP_VERSION="${DSP_VERSION}" /app/ACE-Step-1.5/.venv/bin/python -c "import hashlib, importlib.metadata as m, importlib.util, inspect, os, shutil, sys, tempfile, numpy as np, torch, torchaudio, audio_separator, audioseal, hsvc, faiss, scipy, miniaudio, dsp, librosa, swift_f0; from transformers.modeling_layers import GradientCheckpointingLayer; from transformers.audio_utils import AudioInput, load_audio; from inworld import voice_isolation; from pathlib import Path; from audioseal import AudioSeal; from audio_separator.separator import Separator; from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient; from google.cloud.storage.asyncio.async_multi_range_downloader import AsyncMultiRangeDownloader; sys.path.insert(0, '/app/ACE-Step-1.5'); from acestep.handler import AceStepHandler; from acestep.audio_utils import read_audio_array, read_audio_info, resample_audio, write_audio_array; from acestep.api.http import duality, clean, swap, separate; wm = separate.load_weights_manifest(); assert Path('/app/ACE-Step-1.5/weights.json').is_file() and len(wm) >= 21 and 'msst-6stem-clean' in wm and 'acestep-5Hz-lm-4B' in wm, len(wm); assert all(wm[mid].get('commercial_clean') is True and separate._is_hex64(str(wm[mid].get('sha256') or '')) for mid in ('msst-6stem-clean', 'msst-drumkit-5piece-clean', 'msst-dereverb-clean', 'msst-debleed-clean')), [wm.get(m) for m in ('msst-6stem-clean', 'msst-drumkit-5piece-clean', 'msst-dereverb-clean', 'msst-debleed-clean')]; assert torch.__version__.startswith('2.10.0+cu128'), torch.__version__; assert 'use_native_fp16' in inspect.signature(Separator.__init__).parameters; assert m.version('dsp') == os.environ['DSP_VERSION'] and dsp.__version__ == os.environ['DSP_VERSION'], f'Wrong dsp: {m.version(\"dsp\")} / {dsp.__version__}'; assert all(callable(getattr(dsp, fn, None)) for fn in ('encode_wav', 'encode_flac', 'measure_loudness', 'normalize_loudness', 'remix_vocal_swap')); assert importlib.util.find_spec('soundfile') is None and importlib.util.find_spec('soxr') is None and shutil.which('ffmpeg') is None; rs = resample_audio((0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(44100, dtype=np.float32) / 44100.0)).astype(np.float32), 44100, 48000); assert abs(float(np.max(np.abs(rs))) - 0.3) < 0.02, float(np.max(np.abs(rs))); td = Path(tempfile.mkdtemp()); t = np.arange(48000, dtype=np.float32) / 48000.0; sig = np.stack([0.35 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=1); fp = write_audio_array(td / 'rt.flac', sig, 48000, 'flac'); info = read_audio_info(fp); assert info.samplerate == 48000 and info.frames == 48000, info; dec, sr = read_audio_array(fp, always_2d=True); assert sr == 48000 and dec.shape == (48000, 2) and float(np.max(np.abs(dec - sig))) < 1e-3; sl, sr2 = read_audio_array(fp, always_2d=True, start=4800, frames=2400); assert sr2 == 48000 and sl.shape == (2400, 2) and float(np.max(np.abs(sl - sig[4800:7200]))) < 1e-3; shutil.rmtree(td); AudioSeal.load_generator('audioseal_wm_16bits'); cache_dir = Path('/app/ACE-Step-1.5/.cache/audioseal'); hashed = cache_dir / hashlib.sha1(b'/facebook/audioseal/resolve/main/generator_base.pth').hexdigest()[:24]; target = cache_dir / 'generator_base.pth'; (not target.is_file() and hashed.is_file() and os.link(hashed, target)); assert os.path.isfile('/app/ACE-Step-1.5/.cache/audioseal/generator_base.pth'), list(cache_dir.iterdir()); print('Verified torch:', torch.__version__, 'dsp:', dsp.__version__, 'acestep + transformers + librosa + swift_f0 + duality + inworld + hsvc + dsp + miniaudio FLAC + unity resample zero-LGPL OK')" && \
    HF_HUB_OFFLINE=1 HF_HOME=/tmp/checkpoints ACESTEP_CHECKPOINTS_DIR=/tmp/checkpoints CHECKPOINTS_DIR=/tmp/checkpoints /app/ACE-Step-1.5/.venv/bin/python -c "import os, sys; sys.path.insert(0, '/app/ACE-Step-1.5'); from acestep.api.http.watermark import _resolve_checkpoint, get_generator, GENERATOR_CHECKPOINT, GENERATOR_CARD; assert os.path.isfile('/app/ACE-Step-1.5/.cache/audioseal/generator_base.pth'); resolved = _resolve_checkpoint(GENERATOR_CHECKPOINT, GENERATOR_CARD); assert resolved == '/app/ACE-Step-1.5/.cache/audioseal/generator_base.pth', resolved; gen = get_generator(device='cpu'); assert gen is not None; print('Verified 100% offline AudioSeal generator:', resolved)"

WORKDIR /app/ACE-Step-1.5
EXPOSE 8001
CMD ["sh", "-c", "exec uv run --no-sync python -m acestep.api_server --host 0.0.0.0 --port \"${PORT:-8001}\""]
