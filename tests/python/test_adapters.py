"""Real filesystem/hash validation for inference artifact materialization."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

spec = importlib.util.spec_from_file_location('artifact_validation', Path(__file__).resolve().parents[2] / 'worker/overlay/acestep/api/adapters.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

@pytest.fixture
def artifact(tmp_path, monkeypatch):
    model = 'acestep-v15-xl-sft'
    directory = tmp_path/model
    directory.mkdir()
    (directory/'model.safetensors').write_bytes(b'checkpoint-weights')
    (directory/'config.json').write_text('{}')
    fingerprint = module.checkpoint_fingerprint(directory)
    files = {'adapter_config.json':b'{"peft_type":"LORA"}', 'adapter_model.safetensors':b'trained-weights'}
    manifest = {'schema_version':1,'model':model,'checkpoint_fingerprint':fingerprint,'files':[{'filename':name,'digest':hashlib.sha256(body).hexdigest()} for name,body in files.items()], 'metrics':{'optimizer_steps':10,'final_loss':.2,'effective_update_norm':.7}}
    state=SimpleNamespace(_checkpoint_dir=str(tmp_path),checkpoint_fingerprints={model:fingerprint})
    def materialize(overrides=None):
        data = {**manifest, **(overrides or {})}
        content = json.dumps(data).encode()
        files['manifest.json']=content
        digest=hashlib.sha256(content).hexdigest()
        monkeypatch.setattr(module,'_download',lambda url,target,maximum:Path(target).write_bytes(files[Path(url).name]))
        return module.materialize_adapter(state, 'https://pub-1b122472089542a8826ac7f695328c46.r2.dev/voice/manifest.json', digest, model)
    return SimpleNamespace(materialize=materialize,files=files,manifest=manifest)

def test_validated_artifact_is_immutable_digest_keyed_cache(artifact):
    first=artifact.materialize()
    assert Path(first,'adapter_config.json').is_file()
    assert first == artifact.materialize()

def test_corrupted_cached_weights_fail_before_gpu(artifact):
    first=artifact.materialize()
    Path(first,'adapter_model.safetensors').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='checksum mismatch'):artifact.materialize()

@pytest.mark.parametrize('overrides',[
 {'model':'acestep-v15-xl-turbo'},
 {'checkpoint_fingerprint':'0'*64},
 {'metrics':{'optimizer_steps':0,'final_loss':.2,'effective_update_norm':1}},
 {'metrics':{'optimizer_steps':1,'final_loss':float('nan'),'effective_update_norm':1}},
 {'metrics':{'optimizer_steps':1,'final_loss':.2,'effective_update_norm':0}},
 {'files':[{'filename':'../outside','digest':'a'*64}]},
])
def test_incompatible_failed_or_unsafe_manifest_is_rejected(artifact,overrides):
    with pytest.raises(ValueError):artifact.materialize(overrides)

def test_outside_object_store_rejected_without_request(tmp_path):
    with pytest.raises(ValueError,match='configured LoRA'):module._download('https://example.com/adapter',tmp_path/'artifact',100)


def test_max_adapter_bytes_and_r2_authenticated_request(monkeypatch):
    assert module.MAX_ADAPTER_BYTES == 175_000_000
    assert module.r2_public_host('loras') == 'pub-1b122472089542a8826ac7f695328c46.r2.dev'
    url = f"https://{module.r2_public_host('loras')}/voices/v1/adapter_model.safetensors"
    monkeypatch.delenv('PYTEST_CURRENT_TEST', raising=False)
    monkeypatch.setenv('CF_ACCOUNT_ID', '0123456789abcdef0123456789abcdef')
    monkeypatch.setenv('CF_GLOBAL_TOKEN', 'secret-token')
    req_url, headers = module.r2_authenticated_request(url)
    assert req_url == 'https://api.cloudflare.com/client/v4/accounts/0123456789abcdef0123456789abcdef/r2/buckets/loras/objects/voices/v1/adapter_model.safetensors'
    assert headers['Authorization'] == 'Bearer secret-token'


def test_xl_base_accepts_validated_xl_sft_adapter_and_rejects_turbo(tmp_path, monkeypatch):
    sft_dir = tmp_path / 'acestep-v15-xl-sft'
    base_dir = tmp_path / 'acestep-v15-xl-base'
    sft_dir.mkdir()
    base_dir.mkdir()
    (sft_dir / 'model.safetensors').write_bytes(b'sft-weights')
    (sft_dir / 'config.json').write_text('{}')
    (base_dir / 'model.safetensors').write_bytes(b'base-weights')
    (base_dir / 'config.json').write_text('{}')
    sft_fp = module.checkpoint_fingerprint(sft_dir)
    base_fp = module.checkpoint_fingerprint(base_dir)
    files = {'adapter_config.json': b'{"peft_type":"LORA"}', 'adapter_model.safetensors': b'sft-adapter'}
    manifest = {
        'schema_version': 1,
        'model': 'acestep-v15-xl-sft',
        'checkpoint_fingerprint': sft_fp,
        'files': [{'filename': k, 'digest': hashlib.sha256(v).hexdigest()} for k, v in files.items()],
        'metrics': {'optimizer_steps': 240, 'final_loss': 0.15, 'effective_update_norm': 0.8},
    }
    content = json.dumps(manifest).encode()
    files['manifest.json'] = content
    digest = hashlib.sha256(content).hexdigest()
    state = SimpleNamespace(
        _checkpoint_dir=str(tmp_path),
        checkpoint_fingerprints={'acestep-v15-xl-sft': sft_fp, 'acestep-v15-xl-base': base_fp},
    )
    monkeypatch.setattr(module, '_download', lambda url, target, maximum: Path(target).write_bytes(files[Path(url).name]))
    url = f"https://{module.r2_public_host('loras')}/voice/manifest.json"
    # Base slot cleanly accepts validated SFT adapter
    path = module.materialize_adapter(state, url, digest, 'acestep-v15-xl-base')
    assert Path(path, 'adapter_model.safetensors').is_file()
    # Turbo slot still rejects SFT adapter
    with pytest.raises(ValueError, match='incompatible'):
        module.materialize_adapter(state, url, digest, 'acestep-v15-xl-turbo')


def test_atomic_lru_disk_cache_eviction_preserves_active_digest(tmp_path):
    import os
    root = tmp_path / 'adapters'
    root.mkdir()
    dirs = []
    for idx in range(4):
        d = root / (f'{idx}' * 64)
        d.mkdir()
        (d / 'adapter_model.safetensors').write_bytes(b'x' * 1000)
        os.utime(d, (1000 + idx, 1000 + idx))
        dirs.append(d)
    module._evict_adapter_cache_lru(root, keep=dirs[0], max_bytes=2200)
    assert dirs[0].exists()  # explicitly kept
    assert dirs[3].exists()  # newest preserved
    assert not dirs[1].exists()  # oldest non-kept evicted

