FROM us-east1-docker.pkg.dev/gen-lang-client-0035632562/compose/acestep-xl-15@sha256:1b1b512f896279c6b04e01e4d4529b95ecad5749f69b8c3b1cd6c206734302ab

COPY overlay /tmp/rawchunks-overlay
COPY source.json /tmp/rawchunks-source.json
COPY patch.py /tmp/rawchunks-patch.py
RUN python3 /tmp/rawchunks-patch.py && rm -r /tmp/rawchunks-overlay /tmp/rawchunks-source.json /tmp/rawchunks-patch.py

# Install redis + audio-separator (BS-RoFormer ep.317) + GCS DirectPath gRPC while asserting pinned torch/torchaudio CUDA wheels remain intact.
RUN uv pip install --python /app/ACE-Step-1.5/.venv/bin/python redis==6.4.0 audio-separator==0.49.1 onnxruntime==1.23.2 "google-cloud-storage[grpc]>=3.0.0" grpcio && \
    /app/ACE-Step-1.5/.venv/bin/python -c "import inspect, torch, torchaudio, audio_separator; from audio_separator.separator import Separator; from google.cloud.storage.asyncio.async_grpc_client import AsyncGrpcClient; from google.cloud.storage.asyncio.async_multi_range_downloader import AsyncMultiRangeDownloader; assert torch.__version__.startswith('2.10.0+cu128'), torch.__version__; assert 'use_native_fp16' in inspect.signature(Separator.__init__).parameters; print('Verified torch:', torch.__version__, 'audio-separator==0.49.1 + gcs-grpc OK')"

WORKDIR /app/ACE-Step-1.5
EXPOSE 8001
CMD ["sh", "-c", "exec uv run --no-sync python -m acestep.api_server --host 0.0.0.0 --port \"${PORT:-8001}\""]
