"""Exercise durable training control flow and artifact validation without a GPU."""
import asyncio
import importlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

OVERLAY = Path(__file__).resolve().parents[2] / "worker/overlay/acestep"


@pytest.fixture
def training(monkeypatch):
    for name, path in [("acestep", OVERLAY), ("acestep.api", OVERLAY/"api"),
            ("acestep.api.jobs", OVERLAY/"api/jobs"), ("acestep.api.http", OVERLAY/"api/http")]:
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, package)
    for name in (
        "acestep.api.training",
        "acestep.api.trainer",
        "acestep.api.role",
        "acestep.api.audio",
        "acestep.api.artifacts",
        "acestep.api.media",
        "acestep.api.net",
        "acestep.api.adapters",
        "acestep.api.jobs.durable",
        "acestep.api.gpu",
        "acestep.api.http.query_result_service",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("acestep.api.training")


def state(tmp_path):
    return types.SimpleNamespace(training_artifact_root=str(tmp_path), role="training", training_checkpoints={
        "acestep-v15-xl-sft": {"fingerprint": "a"*64, "timetable": {"timestep_mu": -.4,"timestep_sigma": 1.,"data_proportion": .5}}
    })


def test_options_publish_defaults_and_exact_timetable(training, tmp_path):
    options = training.training_options(state(tmp_path))
    assert [item["model"] for item in options["models"]] == ["acestep-v15-xl-sft"]
    selected = options["models"][0]
    assert selected["checkpoint_fingerprint"] == "a"*64
    config = selected["training_config"]
    assert (config["lora_rank"], config["lora_alpha"], config["train_epochs"], config["learning_rate"], config["gradient_accumulation"]) == (32, 32, 60, 1e-4, 2)
    assert config["lora_dropout"] == pytest.approx(0.08)
    assert config["snr_gamma"] == pytest.approx(5.0)
    assert config["cfg_ratio"] == pytest.approx(0.15)
    assert config["gradient_checkpointing"] is True
    assert config["timestep_mu"] == -.4


@pytest.mark.parametrize("body", [{}, {"source_audio_url":"https://audio/file", "tensor_dir":"/tensors"},
    {"source_audio_url":"file:///etc/file"}, {"tensor_dir":"/tensors", "training_config":{"learning_rate":float("nan")}},
    {"tensor_dir":"/tensors", "training_config":{"gradient_checkpointing":False}},
    {"tensor_dir":"/tensors", "model":"acestep-v15-turbo"}])
def test_invalid_training_input_fails_closed(training,tmp_path,body):
    with pytest.raises(ValueError):
        training.prepare_training_request(state(tmp_path),body)


def test_timetable_and_fingerprint_are_locked(training,tmp_path):
    with pytest.raises(ValueError,match="timetable"):
        training.prepare_training_request(state(tmp_path),{"tensor_dir":"/tensors","training_config":{"timestep_mu":3}})
    with pytest.raises(ValueError,match="fingerprint"):
        training.prepare_training_request(state(tmp_path),{"tensor_dir":"/tensors","checkpoint_fingerprint":"b"*64})


def test_explicit_lyrics_and_vocal_state_survive_labeling(training):
    trainer = importlib.import_module("acestep.api.trainer")
    lyrics = "[Verse]\nKeep every bracket\n[Chorus]\nAnd every line"
    result = trainer._merge_metadata({"raw_lyrics":lyrics,"lyrics":lyrics,"is_instrumental":False,"caption":"Original","bpm":95},
        {"lyrics":"Wrong", "caption":"Changed", "bpm":110,"keyscale":"C major","is_instrumental":True})
    assert (result["lyrics"],result["raw_lyrics"],result["is_instrumental"],result["caption"],result["bpm"]) == (lyrics,lyrics,False,"Original",95)
    assert result["keyscale"] == "C major"


def test_instrumental_marker_cannot_complete_missing_vocal_transcription(training):
    trainer = importlib.import_module("acestep.api.trainer")
    with pytest.raises(RuntimeError,match=r"Vocal sample labeling returned only \[Instrumental\]"):
        trainer._merge_metadata({"is_instrumental":False},{"lyrics":"  [Instrumental]\n","is_instrumental":True})
    assert trainer._merge_metadata({"is_instrumental":True},{"lyrics":"[Instrumental]"})["lyrics"] == "[Instrumental]"
    # Supplied lyric bytes remain authoritative even when the LM contradicts them.
    supplied="[Verse]\n[Instrumental]\nKeep this literal line"
    assert trainer._merge_metadata({"is_instrumental":False,"raw_lyrics":supplied},{"lyrics":"[Instrumental]"})["lyrics"] == supplied
    assert trainer._merge_metadata({"is_instrumental":False},{"lyrics":"[Verse]\nActual words"})["lyrics"] == "[Verse]\nActual words"


def test_dataset_sample_does_not_invent_an_instrumental_lyric_default():
    import importlib.util
    name="tested_training_sample_models"
    spec=importlib.util.spec_from_file_location(name,OVERLAY/"training/dataset_builder_modules/models.py")
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    try:
        spec.loader.exec_module(module)
        assert module.AudioSample(is_instrumental=False).lyrics == ""
        supplied="[Verse]\nEvery bracket and line"
        sample=module.AudioSample.from_dict({"is_instrumental":False,"lyrics":supplied,"raw_lyrics":supplied})
        assert (sample.lyrics,sample.raw_lyrics,sample.is_instrumental) == (supplied,supplied,False)
    finally:
        sys.modules.pop(name,None)


def update(kind,step=1,loss=.3,msg="message"):
    return types.SimpleNamespace(kind=kind,step=step,loss=loss,msg=msg,steps_per_epoch=1)


@pytest.mark.parametrize("updates,pattern", [([update("fail")],"message"),([update("complete",step=0)],"positive"),
    ([update("complete",loss=float("nan"))],"nonfinite"),([update("step")],"did not complete"),
    ([update("step",step=2),update("complete",step=1)],"regressed")])
def test_trainer_failure_cannot_publish(training,updates,pattern):
    trainer_mod = importlib.import_module("acestep.api.trainer")
    trainer = types.SimpleNamespace(train=lambda **_: iter(updates), training_config=types.SimpleNamespace(max_epochs=1))
    store = Mock();store.client.hget.return_value=None
    with pytest.raises(RuntimeError,match=pattern):
        trainer_mod.consume_updates(trainer,{"should_stop":False},store,"job")


def test_cancellation_cannot_be_mistaken_for_completion(training):
    trainer_mod = importlib.import_module("acestep.api.trainer")
    trainer = types.SimpleNamespace(train=lambda **_: iter([update("complete")]), training_config=types.SimpleNamespace(max_epochs=1))
    store = Mock();store.client.hget.return_value="1"
    with pytest.raises(RuntimeError,match="cancelled"):
        trainer_mod.consume_updates(trainer,{"should_stop":False},store,"job")


def test_positive_finite_optimizer_steps_record_metrics(training):
    trainer_mod = importlib.import_module("acestep.api.trainer")
    trainer = types.SimpleNamespace(train=lambda **_: iter([update("step"),update("complete")]), training_config=types.SimpleNamespace(max_epochs=1))
    store=Mock();store.client.hget.return_value=None
    assert trainer_mod.consume_updates(trainer,{"should_stop":False},store,"job") == (1,.3)
    assert store._update.call_args.args[1]["total_steps"] == 1


def test_train_start_idempotency_and_query_artifact_contract(training,tmp_path):
    app=FastAPI();app.state.training_checkpoints=state(tmp_path).training_checkpoints
    app.state.training_artifact_root=str(tmp_path)
    queue=Mock();queue.admit.return_value=(types.SimpleNamespace(job_id="same-task"),1)
    app.state.job_queue=queue;store=Mock();app.state.job_store=store
    record=types.SimpleNamespace(job_id="same-task",status="succeeded",result={"artifact":{"manifest":"manifest.json"}},
        created_at=1,progress=1,stage="succeeded",step=5,total_steps=5,loss=.1,error=None,progress_text="")
    store.get.return_value=record
    training.register_training_routes(app,lambda:None,lambda data,**_: {"data":data})
    with TestClient(app) as client:
        response=client.post("/v1/training/start",json={"model":"acestep-v15-xl-sft","source_audio_url":"https://audio.example/source.wav"},headers={"Idempotency-Key":"same-task"})
        assert response.status_code == 200
        assert response.json()["data"]["task_id"] == "same-task"
        assert queue.admit.call_args.kwargs["job_id"] == "same-task"
        assert queue.admit.call_args.kwargs["kind"] == "training"
        result=client.post("/v1/training/query_result",json={"task_id_list":["same-task"]}).json()["data"][0]
        assert result["artifact"]["manifest"] == "manifest.json"
        assert (result["stage"],result["step"],result["loss"]) == ("succeeded",5,.1)
        assert client.post("/v1/training/export",json={"lora_output_dir":"/older"}).status_code == 400
        assert client.get("/v1/training/artifact/same-task/unknown.pt").status_code == 404


def test_missing_tensor_input_is_an_explicit_admission_error(training,tmp_path):
    app=FastAPI();app.state.training_checkpoints=state(tmp_path).training_checkpoints
    app.state.training_artifact_root=str(tmp_path);app.state.job_queue=Mock();app.state.job_store=Mock()
    training.register_training_routes(app,lambda:None,lambda data,**_: {"data":data})
    with TestClient(app) as client:
        response=client.post("/v1/training/start",json={"model":"acestep-v15-xl-sft","tensor_dir":str(tmp_path/"missing")})
    assert response.status_code == 400
    assert response.json()["detail"] == "Tensor input directory is unavailable"
    app.state.job_queue.admit.assert_not_called()


def test_artifact_serves_only_exact_validated_files(training,tmp_path):
    artifacts = importlib.import_module("acestep.api.artifacts")
    output=tmp_path/"job"/"artifact";output.mkdir(parents=True)
    for name in ("adapter_config.json","adapter_model.safetensors"):(output/name).write_bytes(b"data")
    request={"model":"acestep-v15-xl-sft","checkpoint_fingerprint":"a"*64,"training_config":{}}
    artifact=artifacts.make_artifact(state(tmp_path),"job",request,output,{"optimizer_steps":1,"final_loss":.1,"effective_update_norm":.5})
    record=types.SimpleNamespace(job_id="job",status="succeeded",stage="succeeded",progress=1,error=None,result={"artifact":artifact})
    app=FastAPI();app.state.training_artifact_root=str(tmp_path);app.state.job_store=Mock();app.state.job_store.get.return_value=record
    training.register_training_routes(app,lambda:None,lambda data,**_: {"data":data})
    with TestClient(app) as client:
        assert client.get("/v1/training/artifact/job/manifest.json").status_code == 200
        (output/"adapter_model.safetensors").write_bytes(b"tampered")
        assert client.get("/v1/training/artifact/job/adapter_model.safetensors").status_code == 409


def test_generation_forwarding_has_no_local_fallback(training,monkeypatch):
    role_mod = importlib.import_module("acestep.api.role")
    monkeypatch.setenv("ACESTEP_ROLE","generation");monkeypatch.delenv("ACESTEP_TRAINING_URL",raising=False)
    app=FastAPI();called=Mock()
    role_mod.register_role_middleware(app)
    @app.post("/v1/training/start")
    async def local(): called();return {}
    with TestClient(app) as client:
        assert client.post("/v1/training/start",json={}).status_code == 503
    called.assert_not_called()


def test_training_role_blocks_generation_entrypoints(training,monkeypatch):
    role_mod = importlib.import_module("acestep.api.role")
    monkeypatch.setenv("ACESTEP_ROLE","training")
    app=FastAPI();role_mod.register_role_middleware(app)
    @app.post("/release_task")
    async def generate():return {}
    with TestClient(app) as client:
        assert client.post("/release_task",json={}).status_code == 409


def test_state_initializes_dataset_attributes(training,monkeypatch):
    monkeypatch.delitem(sys.modules,"acestep.api.train_api_models",raising=False)
    module=importlib.import_module("acestep.api.train_api_models")
    app=FastAPI();module.initialize_training_state(app)
    assert app.state.dataset_builder is None and app.state.dataset_json_path is None
    app.state.dataset_builder="existing";module.initialize_training_state(app)
    assert app.state.dataset_builder == "existing"


def test_generation_manifest_pair_validates_before_admission(training,monkeypatch):
    constants=types.ModuleType("acestep.constants");constants.DEFAULT_DIT_INSTRUCTION="instruction"
    monkeypatch.setitem(sys.modules,"acestep.constants",constants)
    monkeypatch.delitem(sys.modules,"acestep.api.http.release_task_models",raising=False)
    cls=importlib.import_module("acestep.api.http.release_task_models").GenerateMusicRequest
    valid=cls(model="acestep-v15-xl-turbo",lora_manifest_url="https://store/manifest.json",lora_manifest_digest="a"*64)
    assert valid.lora_manifest_digest == "a"*64
    for params in ({"lora_manifest_url":"https://store/manifest.json"},{"lora_manifest_digest":"a"*64},
        {"lora_path":"/adapter","lora_manifest_url":"https://store/manifest.json","lora_manifest_digest":"a"*64}):
        with pytest.raises(ValueError):cls(**params)


def test_decode_audio_preserves_full_file_and_refuses_too_long(training,tmp_path,monkeypatch):
    audio_mod = importlib.import_module("acestep.api.audio")
    source=tmp_path/"source.m4a";source.write_bytes(b"compressed")
    destination=tmp_path/"decoded.wav"
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        if command[0] == "ffprobe":return types.SimpleNamespace(stdout=json.dumps({"streams":[{"channels":2,"duration":"12"}]}))
        destination.write_bytes(b"decoded");return types.SimpleNamespace(stdout="")
    monkeypatch.setattr(audio_mod.subprocess,"run",run)
    audio=types.ModuleType("soundfile");audio.info=lambda _: types.SimpleNamespace(frames=576000,samplerate=48000)
    monkeypatch.setitem(sys.modules,"soundfile",audio)
    assert audio_mod.decode_audio(source,destination) == 12
    command=calls[-1]
    assert "-t" not in command and "-af" not in command and "-ar" in command and "48000" in command
    monkeypatch.setattr(audio_mod.subprocess,"run",lambda *_args,**_kwargs:types.SimpleNamespace(stdout=json.dumps({"streams":[{"channels":2,"duration":"361"}]})))
    with pytest.raises(ValueError,match="360"):audio_mod.decode_audio(source,destination)


def test_role_startup_reuses_namespace_without_generation_handlers(training,monkeypatch,tmp_path):
    # Runtime constructions are exercised with explicit role and store doubles.
    monkeypatch.setenv("ACESTEP_ROLE","training")
    monkeypatch.delitem(sys.modules,"acestep.api.lifespan_runtime",raising=False)
    module=importlib.import_module("acestep.api.lifespan_runtime")
    handler=Mock();lm=Mock();app=FastAPI();store=Mock()
    async def _init_runtime():
        return module.initialize_lifespan_runtime(
            app=app,
            store=store,
            queue_maxsize=10,
            avg_window=4,
            initial_avg_job_seconds=1,
            get_project_root=lambda: str(tmp_path),
            initialize_training_state_fn=lambda _: None,
            ace_handler_cls=handler,
            llm_handler_cls=lm,
        )

    runtime = asyncio.run(_init_runtime())
    try:
        handler.assert_not_called()
        assert runtime.handler is None and runtime.handler2 is None and runtime.handler3 is None
        assert app.state.role == "training"
    finally:runtime.executor.shutdown()


def test_recovered_audio_job_rebuilds_tensors_and_publishes_labeling_stage(training,monkeypatch,tmp_path):
    current=state(tmp_path)
    store=Mock();store.client.hget.return_value=None
    source=tmp_path/"original.aiff";source.write_bytes(b"original")
    root=tmp_path/"recovered-task";tensors=root/"tensors";tensors.mkdir(parents=True)
    (tensors/"sample-0.pt").write_bytes(b"prior-attempt")
    (tensors/"sample-0.tmp.pt").write_bytes(b"partial-attempt")

    def decode(_source,destination):
        # Recovered optimizer counters belong to the prior attempt and reset.
        fields=store._update.call_args.args[1]
        assert fields["stage"] == "running"
        assert (fields["step"],fields["total_steps"],fields["loss"],fields["progress"]) == (0,0,None,.01)
        destination.write_bytes(b"complete-decoded-audio")
        return 1.5

    def label(_state,samples,_model,_store,_task_id):
        assert store._update.call_args.args[1]["stage"] == "labeling"
        assert store._update.call_args.args[1]["total_steps"] == 1
        return samples

    def preprocess(**kwargs):
        output=Path(kwargs["output_dir"])
        assert not output.exists()
        output.mkdir()
        (output/"sample-0.pt").write_bytes(b"new-attempt")
        return {"processed":1,"failed":0,"total":1}

    async def run(_state,function,*args):
        return function(*args)

    trainer_mod = importlib.import_module("acestep.api.trainer")
    monkeypatch.setattr(trainer_mod,"decode_audio",decode)
    monkeypatch.setattr(trainer_mod,"label_samples",label)
    monkeypatch.setattr(trainer_mod,"run_gpu",run)
    package=types.ModuleType("acestep.training");package.__path__=[]
    module=types.ModuleType("acestep.training.preprocess");module.preprocess_audio_files=preprocess
    monkeypatch.setitem(sys.modules,"acestep.training",package)
    monkeypatch.setitem(sys.modules,"acestep.training.preprocess",module)
    current._checkpoint_dir="/exact-checkpoints"
    request={"operation":"preprocess","model":"acestep-v15-xl-sft","samples":[{"audio_path":str(source),"is_instrumental":False}]}
    asyncio.run(trainer_mod.execute_training_job(current,store,"recovered-task",request))
    assert list(tensors.iterdir()) == [tensors/"sample-0.pt"]
    assert (tensors/"sample-0.pt").read_bytes() == b"new-attempt"
    assert json.loads((root/"dataset.json").read_text())["samples"][0]["duration"] == 1.5
    store.mark_succeeded.assert_called_once_with("recovered-task",{"processed":1,"failed":0,"total":1,"tensor_dir":str(tensors)})

@pytest.mark.parametrize("cancel_at", ["decode", "label", "dataset_write", "preprocess"])
def test_dataset_cancellation_blocks_persistence_builder_and_terminal_success(training, monkeypatch, tmp_path, cancel_at):
    from copy import deepcopy
    source = tmp_path / "input.wav"
    source.write_bytes(b"audio")
    sample = {"audio_path": str(source), "caption": "Exact", "lyrics": "[Verse]\nWords", "raw_lyrics": "[Verse]\nWords",
        "bpm": 100, "keyscale": "C major", "timesignature": "4", "is_instrumental": False}
    builder = types.SimpleNamespace(samples=[types.SimpleNamespace(to_dict=lambda: deepcopy(sample))])
    original_samples = builder.samples
    runtime = state(tmp_path / "jobs")
    runtime.dataset_builder = builder
    runtime.dataset_json_path = "original.json"
    runtime._checkpoint_dir = str(tmp_path)
    cancelled = False
    store = Mock()
    store.client.hget.side_effect = lambda *_: "1" if cancelled else None
    def decode(_source, target):
        nonlocal cancelled
        target.write_bytes(b"decoded")
        if cancel_at == "decode": cancelled = True
        return 1.5
    def label(_state, samples, _model, _store, _id):
        nonlocal cancelled
        if cancel_at == "label": cancelled = True
        return samples
    def write(_path, _data):
        nonlocal cancelled
        if cancel_at == "dataset_write": cancelled = True
    def preprocess(**_):
        nonlocal cancelled
        cancelled = True
        return {"processed": 1, "failed": 0}
    async def gpu(_state, function, *args): return function(*args)
    trainer_mod = importlib.import_module("acestep.api.trainer")
    monkeypatch.setattr(trainer_mod, "decode_audio", decode)
    # Exercise the real complete-metadata fast path for cancellation during decode.
    if cancel_at != "decode": monkeypatch.setattr(trainer_mod, "label_samples", label)
    writer = Mock(side_effect=write)
    monkeypatch.setattr(trainer_mod, "write_json", writer)
    monkeypatch.setattr(trainer_mod, "run_gpu", gpu)
    module = types.ModuleType("acestep.training.preprocess")
    module.preprocess_audio_files = preprocess
    monkeypatch.setitem(sys.modules, "acestep.training.preprocess", module)
    model = types.ModuleType("acestep.training.dataset_builder")
    model.AudioSample = types.SimpleNamespace(from_dict=lambda item: item)
    monkeypatch.setitem(sys.modules, "acestep.training.dataset_builder", model)
    request = {"operation": "preprocess" if cancel_at == "preprocess" else "label", "model": "acestep-v15-xl-sft", "samples": [sample]}
    with pytest.raises(RuntimeError, match="cancelled"):
        asyncio.run(trainer_mod.execute_training_job(runtime, store, "cancel-test", request))
    if cancel_at in ("decode", "label"): writer.assert_not_called()
    assert builder.samples is original_samples
    assert runtime.dataset_json_path == "original.json"
    store.mark_succeeded.assert_not_called()


def test_cross_pod_audio_cache_and_peer_fetch(training, monkeypatch, tmp_path):
    media = importlib.import_module("acestep.api.media")
    wav_file = tmp_path / "sample-cross-pod.wav"
    wav_file.write_bytes(b"RIFF-cross-pod-audio")
    kv = {}
    client = types.SimpleNamespace(
        set=lambda k, v, ex=None: kv.__setitem__(k, v),
        get=lambda k: kv.get(k),
        delete=lambda k: kv.pop(k, None),
        exists=lambda k: int(k in kv),
    )
    store = types.SimpleNamespace(client=client)
    media.cache_audio_file(store, wav_file)
    assert f"worker:audio:{wav_file.name}" in kv
    assert media.fetch_cached_audio_bytes(store, wav_file) == b"RIFF-cross-pod-audio"

    # Large WAV (>256 KB) marks pending synchronously and populates Valkey in background
    large_wav = tmp_path / "large-cross-pod.wav"
    large_bytes = b"RIFF" + b"X" * (512 * 1024)
    large_wav.write_bytes(large_bytes)
    media.cache_audio_file(store, large_wav)
    assert media.fetch_cached_audio_bytes(store, large_wav) == large_bytes


def test_engine_single_logit_normal_and_min_snr_weights(monkeypatch):
    torch = pytest.importorskip("torch")
    for name, path in [("acestep", OVERLAY), ("acestep.training", OVERLAY / "training")]:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    dm = types.ModuleType("acestep.training.data_module")
    dm.PreprocessedDataModule = object
    monkeypatch.setitem(sys.modules, "acestep.training.data_module", dm)
    lokr = types.ModuleType("acestep.training.lokr_utils")
    lokr.check_lycoris_available = lambda: False
    lokr.inject_lokr_into_dit = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "acestep.training.lokr_utils", lokr)
    linj = types.ModuleType("acestep.training.lora_injection")
    linj.inject_lora_into_dit = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "acestep.training.lora_injection", linj)
    lutils = types.ModuleType("acestep.training.lora_utils")
    lutils.check_peft_available = lambda: True
    monkeypatch.setitem(sys.modules, "acestep.training.lora_utils", lutils)
    monkeypatch.delitem(sys.modules, "acestep.training.engine", raising=False)
    engine = importlib.import_module("acestep.training.engine")

    cfg = engine.AdapterLoRAConfig()
    tcfg = engine.AdapterTrainingConfig()
    assert (cfg.r, cfg.alpha, cfg.dropout) == (32, 32, 0.08)
    assert (tcfg.learning_rate, tcfg.max_epochs, tcfg.cfg_ratio, tcfg.snr_gamma, tcfg.lm_context_ratio) == (1e-4, 60, 0.15, 5.0, 0.5)

    # Single logit-normal draw must cover low-noise timesteps (P(t <= 0.25) ~ 24.2%, NOT biased ~5.9%)
    torch.manual_seed(42)
    t, _r = engine.sample_timesteps(20000, device=torch.device("cpu"), dtype=torch.float32, timestep_mu=-0.4, timestep_sigma=1.0, data_proportion=1.0)
    low_frac = float((t <= 0.25).float().mean().item())
    assert 0.20 <= low_frac <= 0.29

    # Flow-matching Min-SNR gamma=5.0 weights = (min(SNR, gamma) + 1) / (SNR + 1) in (0, 1]
    probe_t = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32)
    w = engine.compute_min_snr_weights(probe_t, snr_gamma=5.0)
    assert float(w[0]) == pytest.approx(6.0 / 82.0, rel=1e-4)  # SNR=(0.9/0.1)^2=81 -> (5+1)/(81+1)
    assert float(w[1]) == pytest.approx(1.0, rel=1e-4)  # SNR=1.0 -> (1+1)/(1+1)=1.0
    assert float(w[2]) == pytest.approx(1.0, rel=1e-4)  # SNR<5 -> unclipped (w=1.0)


def test_preprocess_inference_parity_lyrics_silence_timbre_and_lm_hints(monkeypatch):
    torch = pytest.importorskip("torch")
    for name, path in [("acestep", OVERLAY), ("acestep.training", OVERLAY / "training"), ("acestep.training.dataset_builder_modules", OVERLAY / "training/dataset_builder_modules")]:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    pa = types.ModuleType("acestep.training.dataset_builder_modules.preprocess_audio")
    pa.load_audio_stereo = lambda *a, **k: (torch.zeros(2, 48000), 48000)
    monkeypatch.setitem(sys.modules, "acestep.training.dataset_builder_modules.preprocess_audio", pa)
    pc = types.ModuleType("acestep.training.dataset_builder_modules.preprocess_context")
    pc.build_context_latents = lambda sl, seq_len, device, dtype, src_latents=None: torch.cat([src_latents[0] if src_latents is not None else sl[0, :seq_len], torch.ones((seq_len, 64), device=device, dtype=dtype)], dim=-1)
    monkeypatch.setitem(sys.modules, "acestep.training.dataset_builder_modules.preprocess_context", pc)
    pt = types.ModuleType("acestep.training.dataset_builder_modules.preprocess_text")
    pt.encode_text = lambda *a, **k: (torch.zeros((1, 4, 8)), torch.ones((1, 4), dtype=torch.bool))
    monkeypatch.setitem(sys.modules, "acestep.training.dataset_builder_modules.preprocess_text", pt)
    ldr = types.ModuleType("acestep.training.loader")
    for fn_name in ("_resolve_dtype", "load_encoder_for_preprocessing", "load_silence_latent", "load_text_encoder", "load_vae", "unload_models"):
        setattr(ldr, fn_name, lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "acestep.training.loader", ldr)
    constants = types.ModuleType("acestep.constants")
    constants.DEFAULT_DIT_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
    constants.SFT_GEN_PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"
    monkeypatch.setitem(sys.modules, "acestep.constants", constants)
    monkeypatch.delitem(sys.modules, "acestep.training.preprocess", raising=False)
    pre = importlib.import_module("acestep.training.preprocess")

    formatted = pre.format_training_lyrics("[Verse]\nSing clearly", "en")
    assert formatted == "# Languages\nen\n\n# Lyric\n[Verse]\nSing clearly<|endoftext|>"

    captured_tok = {}
    class FakeTokenizer:
        def __call__(self, text, **kwargs):
            captured_tok.update(kwargs)
            return types.SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.tensor([[1, 1, 1]]))

    class FakeTextEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(16, 4)

    hidden, mask = pre.encode_training_lyrics(FakeTextEncoder(), FakeTokenizer(), "[Verse]\nHello", "en", "cpu", torch.float32)
    assert captured_tok["max_length"] == 2048
    assert captured_tok["padding"] == "longest"
    assert mask.dtype == torch.bool
    assert hidden.shape == (1, 3, 4)

    # run_condition_encoder MUST pass 750-frame silence_latent (NOT target_latents) and bool masks
    enc_seen = {}
    class FakeEncModel:
        def encoder(self, **kwargs):
            enc_seen.update(kwargs)
            return torch.zeros((1, 4, 8)), torch.ones((1, 4), dtype=torch.bool)
        def tokenize(self, x, sl, mask):
            return x * 0.5, torch.zeros((1, 2), dtype=torch.long), mask
        def detokenize(self, q):
            return q * 2.0

    silence = torch.full((1, 1000, 64), 7.0)
    pre.run_condition_encoder(
        FakeEncModel(),
        torch.zeros((1, 4, 8)),
        torch.ones((1, 4), dtype=torch.long),
        hidden,
        torch.ones((1, 3), dtype=torch.long),
        silence,
        "cpu",
        torch.float32,
    )
    assert enc_seen["refer_audio_acoustic_hidden_states_packed"].shape == (1, 750, 64)
    assert torch.equal(enc_seen["refer_audio_acoustic_hidden_states_packed"], silence[:, :750, :])
    assert enc_seen["text_attention_mask"].dtype == torch.bool
    assert enc_seen["lyric_attention_mask"].dtype == torch.bool

    # build_lm_hint_context_latents builds [seq_len, 128] context with 5Hz FSQ detokenized hints
    target = torch.ones((1, 20, 64))
    lm_ctx = pre.build_lm_hint_context_latents(FakeEncModel(), target, torch.ones((1, 20)), silence, "cpu", torch.float32)
    assert lm_ctx is not None and lm_ctx.shape == (20, 128)


def test_trigger_tag_dual_domain_chunks_and_scratch_hygiene(training, monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    import os
    import shutil
    audio_mod = importlib.import_module("acestep.api.audio")

    def fake_ffmpeg(cmd, **kwargs):
        if cmd and cmd[0] == "ffmpeg":
            src_idx = cmd.index("-i") + 1
            shutil.copyfile(cmd[src_idx], cmd[-1])
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(audio_mod.subprocess, "run", fake_ffmpeg)

    # Deterministic vx_ trigger tag persisted into manifest + metrics
    tag1 = audio_mod._deterministic_trigger_tag("voice-train-0123456789abcdef", {})
    tag2 = audio_mod._deterministic_trigger_tag("voice-train-0123456789abcdef", {})
    assert tag1 == tag2 == "vx_6789abcdef" and len(tag1) == 13
    assert audio_mod._deterministic_trigger_tag("voice-train-0123456789abcdef", {"custom_tag": "vx_custom"}) == "vx_custom"

    # StartTrainingRequest accepts optional mix_audio_url for dual-domain song clones
    prepared = training.prepare_training_request(
        state(tmp_path),
        {"model": "acestep-v15-xl-sft", "source_audio_url": "https://r2.test/vocals.wav", "mix_audio_url": "https://r2.test/mix.wav"},
    )
    assert prepared["mix_audio_url"] == "https://r2.test/mix.wav"

    # Dual-domain chunking produces dry stem chunks with DRY_VOCAL_CAPTION and mix chunks with real song caption
    sr = 48000
    t = np.linspace(0, 18.0, int(18.0 * sr), endpoint=False, dtype=np.float32)
    wave = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 220 * t)], axis=1)
    vocal_wav = tmp_path / "vocal.wav"
    mix_wav = tmp_path / "mix.wav"
    sf.write(str(vocal_wav), wave, sr)
    sf.write(str(mix_wav), wave * 0.8, sr)
    chunks = audio_mod._slice_vocal_chunks(
        vocal_wav,
        tmp_path / "chunks",
        18.0,
        {"caption": "dreamy synth pop ballad", "lyrics": "[Verse]\nTest line", "bpm": 100},
        "task-dual",
        mix_wav=mix_wav,
    )
    stem_chunks = [c for c in chunks if c["caption"] == audio_mod.DRY_VOCAL_CAPTION]
    mix_chunks = [c for c in chunks if c["caption"] == "dreamy synth pop ballad"]
    assert len(stem_chunks) >= 1 and len(mix_chunks) >= 1
    assert len(stem_chunks) == len(mix_chunks)
    assert all(c["custom_tag"] == audio_mod._deterministic_trigger_tag("task-dual", {}) for c in chunks)

    # _sweep_stale_training_roots removes >24h roots; _purge_training_scratch deletes scratch dirs while keeping artifact/
    stale = tmp_path / "old-job"
    fresh = tmp_path / "new-job"
    stale.mkdir()
    fresh.mkdir()
    (stale / "temp.pt").write_bytes(b"123")
    (fresh / "tensors").mkdir()
    (fresh / "tensors" / "chunk.pt").write_bytes(b"456")
    (fresh / "chunks").mkdir()
    (fresh / "source.wav").write_bytes(b"wav")
    (fresh / "artifact").mkdir()
    (fresh / "artifact" / "manifest.json").write_text("{}")
    old_ts = 1_000_000.0
    os.utime(stale, (old_ts, old_ts))
    audio_mod._sweep_stale_training_roots(tmp_path, keep_task_id="new-job")
    assert not stale.exists()
    assert fresh.exists()
    audio_mod._purge_training_scratch(fresh)
    assert not (fresh / "tensors").exists()
    assert not (fresh / "chunks").exists()
    assert not (fresh / "source.wav").exists()
    assert (fresh / "artifact" / "manifest.json").is_file()


