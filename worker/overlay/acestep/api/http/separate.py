"""Durable queued Demucs separation through the shared GPU executor."""
from __future__ import annotations
import asyncio
import ipaddress
import http.client
import os
import socket
from socket import getaddrinfo as resolve_host
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Optional
from functools import partial

from fastapi import Depends, Header, HTTPException, Request
from pydantic import BaseModel
from threading import RLock
import torch
import demucs.api
from acestep.api.gpu import is_shared_gpu_busy, run_gpu
from acestep.api.jobs.durable import QueueFull

MAX_AUDIO_BYTES = 200 * 1024 * 1024  # Existing API audio upload boundary.
DOWNLOAD_TIMEOUT_SECONDS = 90  # Network I/O bound, not a GPU job deadline.
_DEMUCS_LOCK = RLock()
_ROFORMER_LOCK = RLock()
_demucs_separator = None
_roformer_separator = None
_roformer_model_key = None

_HTDEMUCS_CHECKPOINT_NAME = '955717e8-8726e21a.th'


def _resolve_htdemucs_cache():
    """Locate GCS-staged htdemucs weights locally to avoid external dl.fbaipublicfiles.com fetches."""
    import shutil

    candidates = []
    explicit = os.getenv('ACESTEP_DEMUCS_DIR', '').strip()
    if explicit:
        candidates.append(Path(explicit))
    for env_key in ('ACESTEP_CHECKPOINTS_DIR', 'CHECKPOINTS_DIR'):
        root = os.getenv(env_key, '').strip()
        if root:
            base = Path(root)
            candidates.append(base / 'demucs')
            candidates.append(base / 'torch_hub' / 'checkpoints')
            candidates.append(base / 'hub' / 'checkpoints')

    seen = set()
    for directory in candidates:
        key = str(directory)
        if key in seen or not directory.is_dir():
            continue
        seen.add(key)
        if (directory / 'htdemucs.yaml').is_file() and any(directory.glob('*.th')):
            return 'repo', directory
        ckpt = directory / _HTDEMUCS_CHECKPOINT_NAME
        if ckpt.is_file() and ckpt.stat().st_size > 0:
            hub = getattr(torch, 'hub', None)
            get_dir = getattr(hub, 'get_dir', None) if hub is not None else None
            if callable(get_dir):
                hub_ckpts = Path(get_dir()) / 'checkpoints'
                hub_ckpts.mkdir(parents=True, exist_ok=True)
                target = hub_ckpts / _HTDEMUCS_CHECKPOINT_NAME
                if not target.exists():
                    try:
                        os.symlink(ckpt, target)
                    except OSError:
                        shutil.copy2(ckpt, target)
                return 'torch_hub', target
    return None, None


def get_separator():
    global _demucs_separator
    with _DEMUCS_LOCK:
        if _demucs_separator is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            cache_kind, cache_path = _resolve_htdemucs_cache()
            if cache_kind == 'repo' and cache_path is not None:
                _demucs_separator = demucs.api.Separator(model='htdemucs', repo=cache_path, device=device)
            else:
                _demucs_separator = demucs.api.Separator(model='htdemucs', device=device)
            if hasattr(_demucs_separator, 'update_parameter'):
                _demucs_separator.update_parameter(shifts=0, overlap=0.1)
        return _demucs_separator


def _default_roformer_dir() -> Path:
    explicit = os.getenv('ACESTEP_ROFORMER_DIR', '').strip()
    if explicit:
        return Path(explicit)
    ckpt_root = os.getenv('ACESTEP_CHECKPOINTS_DIR', '').strip()
    if ckpt_root:
        return Path(ckpt_root) / 'roformer'
    return Path('/checkpoints/roformer')


def get_roformer_separator(
    model_dir: Optional[Path] = None,
    model_file: Optional[str] = None,
    work_dir: Optional[Path] = None,
    single_stem: Optional[str] = None,
):
    """Return a GPU-resident BS-RoFormer separator singleton, loading weights only once per process."""
    global _roformer_separator, _roformer_model_key
    from audio_separator.separator import Separator

    resolved_dir = Path(model_dir) if model_dir is not None else _default_roformer_dir()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    resolved_file = str(model_file or os.getenv('ACESTEP_ROFORMER_MODEL', 'model_bs_roformer_ep_317_sdr_12.9755.ckpt'))
    resolved_work_dir = Path(work_dir) if work_dir is not None else Path(os.getenv('ACESTEP_TMPDIR', '/tmp'))
    key = (str(resolved_dir.resolve()), resolved_file)
    with _ROFORMER_LOCK:
        if _roformer_separator is None or _roformer_model_key != key:
            cuda = bool(torch.cuda.is_available())
            use_native_fp16 = cuda and os.getenv('ACESTEP_ROFORMER_FP16', 'true').strip().lower() in ('1', 'true', 'yes')
            sep_kwargs = {
                'model_file_dir': str(resolved_dir),
                'output_dir': str(resolved_work_dir),
                'output_format': 'WAV',
                'output_single_stem': single_stem,
                'sample_rate': 48000,
                'use_autocast': bool(cuda and not use_native_fp16),
                'use_native_fp16': use_native_fp16,
            }
            separator = Separator(**sep_kwargs)
            separator.load_model(model_filename=resolved_file)
            loaded_instance = getattr(separator, 'model_instance', None)
            clear_gpu_fn = getattr(loaded_instance, 'clear_gpu_cache', None) if loaded_instance is not None else None
            if callable(clear_gpu_fn) and not getattr(clear_gpu_fn, '_rawchunks_locked', False):
                def safe_clear_gpu_cache(*args, **kwargs):
                    if is_shared_gpu_busy():
                        return None
                    return clear_gpu_fn(*args, **kwargs)
                safe_clear_gpu_cache._rawchunks_locked = True
                loaded_instance.clear_gpu_cache = safe_clear_gpu_cache
            _roformer_separator = separator
            _roformer_model_key = key
        _roformer_separator.output_dir = str(resolved_work_dir)
        _roformer_separator.output_single_stem = single_stem
        model_instance = getattr(_roformer_separator, 'model_instance', None)
        if model_instance is not None:
            model_instance.output_dir = str(resolved_work_dir)
            model_instance.output_single_stem = single_stem
        return _roformer_separator

class IsolateRequest(BaseModel):
    src_audio_path: str
    stem_type: Optional[Literal['all','vocals','drums','bass','other','instrumental']] = 'all'
    model: Optional[Literal['htdemucs', 'bs_roformer']] = 'htdemucs'
    wait: bool = True

def _public_url(src):
    parsed = urllib.parse.urlsplit(src)
    if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password:
        raise HTTPException(400,'Invalid source audio URL')
    try:
        answers = resolve_host(parsed.hostname,parsed.port or (443 if parsed.scheme=='https' else 80),type=socket.SOCK_STREAM)
    except OSError as exc:
        raise RuntimeError('Source audio host could not be resolved') from exc
    if not answers or any(not ipaddress.ip_address(item[4][0]).is_global for item in answers):
        raise HTTPException(403,'Source audio URL must resolve to a public address')
    ordered = sorted(answers, key=lambda item: 0 if item[0] == socket.AF_INET else 1)
    addresses = list(dict.fromkeys(item[4][0] for item in ordered))
    return parsed, addresses

def _connect_pinned(addresses, port, timeout=None, source_address=None):
    candidates = [addresses] if isinstance(addresses, str) else list(addresses)
    last_exc = None
    for addr in candidates:
        try:
            return socket.create_connection((addr, port), timeout, source_address)
        except OSError as exc:
            last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise OSError('No resolved address available for connection')

class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self,request):
        parsed,addresses=_public_url(request.full_url)
        def connection(host,**kwargs):
            conn=http.client.HTTPConnection(host,**kwargs)
            conn._create_connection=lambda target,timeout=None,source_address=None: _connect_pinned(addresses,parsed.port or 80,timeout,source_address)
            return conn
        return self.do_open(connection,request)

class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self,request):
        parsed,addresses=_public_url(request.full_url)
        def connection(host,**kwargs):
            conn=http.client.HTTPSConnection(host,**kwargs)
            conn._create_connection=lambda target,timeout=None,source_address=None: _connect_pinned(addresses,parsed.port or 443,timeout,source_address)
            return conn
        kwargs={'context':self._context}
        if hasattr(self,'_check_hostname'):kwargs['check_hostname']=self._check_hostname
        return self.do_open(connection,request,**kwargs)

class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _public_url(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def _download(src,target):
    _public_url(src)
    req_url = src
    req_headers = {'User-Agent':'rawchunks-audio-worker'}
    try:
        from acestep.api.adapters import r2_authenticated_request
        req_url, req_headers = r2_authenticated_request(src)
        if req_url != src:
            _public_url(req_url)
    except Exception:
        req_url = src
        req_headers = {'User-Agent':'rawchunks-audio-worker'}
    deadline = time.monotonic()+DOWNLOAD_TIMEOUT_SECONDS
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),_SafeRedirect(),_PinnedHTTPHandler(),_PinnedHTTPSHandler())
    def _open_req(u, h):
        return opener.open(urllib.request.Request(u, headers=h), timeout=DOWNLOAD_TIMEOUT_SECONDS)
    try:
        try:
            resp_ctx = _open_req(req_url, req_headers)
        except urllib.error.HTTPError:
            if req_url == src:
                raise
            resp_ctx = _open_req(src, {'User-Agent':'rawchunks-audio-worker'})
        with resp_ctx as response, open(target,'xb') as out:
            length = response.headers.get('Content-Length')
            if length is not None and int(length)>MAX_AUDIO_BYTES:
                raise HTTPException(413,'Source audio exceeds 50 MiB')
            mime = response.headers.get('Content-Type','').split(';')[0].strip().lower()
            if mime and not (mime.startswith('audio/') or mime=='application/octet-stream'):
                raise HTTPException(400,'Source response is not audio')
            size = 0
            while True:
                remaining = deadline-time.monotonic()
                if remaining<=0: raise TimeoutError('Source audio download deadline exceeded')
                # Bound each body read as well as the complete transfer.
                raw_socket = getattr(getattr(getattr(response,'fp',None),'raw',None),'_sock',None)
                if raw_socket is not None: raw_socket.settimeout(remaining)
                chunk = response.read(min(1024*1024,MAX_AUDIO_BYTES-size+1))
                if not chunk: break
                size += len(chunk)
                if size>MAX_AUDIO_BYTES: raise HTTPException(413,'Source audio exceeds 50 MiB')
                out.write(chunk)
    except BaseException:
        try: target.unlink()
        except FileNotFoundError: pass
        raise

def _local_source(src,temp_dir,store=None):
    parsed = urllib.parse.urlsplit(src)
    if parsed.path in ('/v1/audio','/audio') and parsed.query:
        params = urllib.parse.parse_qs(parsed.query,keep_blank_values=True)
        if set(params) - {'path','download'} or len(params.get('path',[])) != 1:
            raise HTTPException(400,'Invalid audio path query')
        src = params['path'][0]
    elif parsed.scheme:
        raise HTTPException(400,'Unsupported source audio scheme')
    candidate = Path(src).resolve(strict=False)
    try: candidate.relative_to(temp_dir.resolve())
    except ValueError: raise HTTPException(403,'Source audio is outside the audio directory')
    if not candidate.is_file() and store is not None:
        try:
            from acestep.api.training import fetch_cached_audio_bytes
            raw = fetch_cached_audio_bytes(store, candidate)
            if raw:
                candidate.parent.mkdir(parents=True,exist_ok=True)
                candidate.write_bytes(raw)
        except Exception:
            pass
    if not candidate.is_file(): raise HTTPException(404,'Source audio file not found')
    if candidate.stat().st_size>MAX_AUDIO_BYTES: raise HTTPException(413,'Source audio exceeds 50 MiB')
    return candidate

def _execute_bs_roformer(temp_dir, source, job_id, stem_type):
    """Run GPU-resident BS-RoFormer ep.317 (12.98 dB vocal SDR) via audio-separator."""
    import shutil
    import tempfile
    import soundfile as sf
    import torchaudio

    model_dir = _default_roformer_dir()
    model_dir.mkdir(parents=True, exist_ok=True)
    model_file = os.getenv('ACESTEP_ROFORMER_MODEL', 'model_bs_roformer_ep_317_sdr_12.9755.ckpt')
    single = 'Vocals' if stem_type == 'vocals' else ('Instrumental' if stem_type == 'instrumental' else None)
    work_dir = Path(tempfile.mkdtemp(prefix=f'roformer-{job_id}-', dir=str(temp_dir)))
    stems = {}
    paths = []
    try:
        with _ROFORMER_LOCK:
            separator = get_roformer_separator(model_dir, model_file, work_dir, single)
            output_files = separator.separate(str(source))
        produced = [Path(p) if Path(p).is_absolute() else (work_dir / p) for p in output_files]
        target_names = ['vocals'] if stem_type == 'vocals' else (['instrumental'] if stem_type == 'instrumental' else ['vocals', 'instrumental'])
        for name in target_names:
            match = next((p for p in produced if name in p.name.lower()), produced[0] if len(produced) == 1 else None)
            if match is None or not match.is_file():
                raise RuntimeError(f'BS-RoFormer did not produce {name}')
            data, sr = sf.read(str(match), dtype='float32', always_2d=True)
            if sr != 48000:
                wav = torchaudio.functional.resample(torch.from_numpy(data.T), sr, 48000)
                data = wav.clamp(-1.0, 1.0).numpy().T
            else:
                data = data.clip(-1.0, 1.0)
            out_path = temp_dir / f'{job_id}_{name}.wav'
            sf.write(str(out_path), data, 48000, subtype='PCM_16')
            paths.append(str(out_path))
            stems[name] = '/v1/audio?' + urllib.parse.urlencode({'path': str(out_path)})
        return {'task_id': job_id, 'status': 'ready', 'stems': stems, 'audio_paths': paths, 'metas': {'caption': ','.join(stems), 'separator': 'bs_roformer'}}
    except BaseException:
        for path in paths:
            try:
                Path(path).unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _execute(temp_dir,source,job_id,stem_type,model='htdemucs'):
    if model == 'bs_roformer' and stem_type in ('vocals', 'instrumental'):
        return _execute_bs_roformer(temp_dir, source, job_id, stem_type)
    import contextlib
    with _DEMUCS_LOCK:
        separator = get_separator()
        use_amp = torch.cuda.is_available() and hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast')
        amp_dtype = torch.bfloat16 if (use_amp and hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported()) else torch.float16
        amp_ctx = torch.amp.autocast('cuda', dtype=amp_dtype) if use_amp else contextlib.nullcontext()
        no_grad_ctx = torch.no_grad() if hasattr(torch, 'no_grad') else contextlib.nullcontext()
        with no_grad_ctx, amp_ctx:
            separated = None
            if use_amp and hasattr(separator, 'separate_tensor'):
                try:
                    import soundfile as sf
                    import torchaudio
                    data, sr = sf.read(str(source), dtype='float32', always_2d=True)
                    wav = torch.from_numpy(data.T).to('cuda', non_blocking=True)
                    if sr != separator.samplerate:
                        wav = torchaudio.functional.resample(wav, sr, separator.samplerate)
                    _, separated = separator.separate_tensor(wav, separator.samplerate)
                except Exception:
                    separated = None
            if separated is None:
                _, separated = separator.separate_audio_file(str(source))
    order = ['vocals','drums','bass','other'] if stem_type in ('all',None) else [stem_type]
    if stem_type == 'instrumental' and all(name in separated for name in ('drums','bass','other')):
        separated['instrumental'] = separated['drums']+separated['bass']+separated['other']
    stems = {}; paths = []; tasks = []
    def _save_stem(item):
        tensor, out_path = item
        if hasattr(tensor, 'detach'):
            try:
                import soundfile as sf
                arr = tensor.numpy() if getattr(tensor, 'dtype', None) == torch.int16 else tensor.detach().cpu().clamp(-1.0, 1.0).numpy()
                if arr.ndim == 2:
                    arr = arr.T
                sf.write(out_path, arr, separator.samplerate, subtype='PCM_16')
                return
            except Exception:
                pass
        demucs.api.save_audio(tensor, out_path, samplerate=separator.samplerate)
    try:
        for name in order:
            if name not in separated:
                if stem_type not in ('all',None): raise RuntimeError(f'Separator did not produce {name}')
                continue
            tensor = separated[name]
            if hasattr(tensor, 'detach') and getattr(tensor, 'is_cuda', False):
                try:
                    tensor = (tensor.detach().clamp(-1.0, 1.0) * 32767.0).to(torch.int16).cpu()
                except Exception:
                    pass
            path = temp_dir/f'{job_id}_{name}.wav'
            paths.append(str(path)); stems[name] = '/v1/audio?'+urllib.parse.urlencode({'path':str(path)})
            tasks.append((tensor, str(path)))
        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(5, len(tasks))) as pool:
                list(pool.map(_save_stem, tasks))
        elif tasks:
            _save_stem(tasks[0])
        return {'task_id':job_id,'status':'ready','stems':stems,'audio_paths':paths,'metas':{'caption':','.join(stems)}}
    except BaseException:
        for path in paths:
            try: Path(path).unlink()
            except FileNotFoundError: pass
        raise

async def execute_separation_job(state,store,job_id,req):
    store.mark_running(job_id)
    temp_dir = Path(state.temp_audio_dir); temp_dir.mkdir(parents=True,exist_ok=True)
    src = req['src_audio_path']; remote = urllib.parse.urlsplit(src).scheme in ('http','https')
    # Raw task IDs never form filesystem names; caller idempotency keys are
    # accepted by the queue only when safe for public task identifiers.
    shm_dir = Path('/dev/shm') if remote and not os.getenv('K_SERVICE') and os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK) else temp_dir
    input_path = shm_dir/f'{job_id}_input.audio'
    use_url_cache = remote and 'PYTEST_CURRENT_TEST' not in os.environ and os.environ.get('ACESTEP_DISABLE_URL_CACHE') != '1'
    cache_path = None
    if use_url_cache:
        import hashlib
        cache_dir = shm_dir / 'acestep' / 'url_cache'
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(urllib.parse.urlsplit(src).path).suffix.lower()
            if ext not in ('.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac'):
                ext = '.wav'
            cache_path = cache_dir / f'{hashlib.sha256(src.encode("utf-8")).hexdigest()}{ext}'
        except Exception:
            cache_path = None
    try:
        try: input_path.unlink()
        except FileNotFoundError: pass
        if remote and cache_path is not None and cache_path.is_file() and cache_path.stat().st_size > 0:
            source = cache_path
        else:
            source = await asyncio.to_thread(_download,src,input_path) if remote else _local_source(src,temp_dir,store)
            if remote:
                source = input_path
                if cache_path is not None and input_path.is_file():
                    try:
                        import shutil
                        existing = sorted(cache_path.parent.glob('*.*'), key=lambda p: p.stat().st_mtime)
                        for stale in existing[:-15]:
                            stale.unlink(missing_ok=True)
                        tmp_cache = cache_path.with_suffix(f'.{os.getpid()}.tmp')
                        shutil.copyfile(input_path, tmp_cache)
                        os.replace(tmp_cache, cache_path)
                    except Exception:
                        pass
        result = await run_gpu(state,_execute,temp_dir,source,job_id,req.get('stem_type','all'),req.get('model','htdemucs'),shared=True)
        if os.environ.get('ACESTEP_CACHE_STEMS_IN_REDIS', '').lower() in ('1', 'true', 'yes'):
            from acestep.api.training import cache_audio_file
            audio_paths = result.get('audio_paths') or []
            def _cache_all_stems():
                if len(audio_paths) > 1:
                    with ThreadPoolExecutor(max_workers=min(5, len(audio_paths))) as pool:
                        list(pool.map(lambda p: cache_audio_file(store, p), audio_paths))
                elif audio_paths:
                    cache_audio_file(store, audio_paths[0])
            await asyncio.to_thread(_cache_all_stems)
        store.mark_succeeded(job_id,result)
    except BaseException as exc:
        store.mark_failed(job_id,str(exc))
        raise
    finally:
        if remote:
            try: input_path.unlink()
            except FileNotFoundError: pass

def register_separate_route(app,verify_api_key,wrap_response,store):
    @app.post('/isolate')
    @app.post('/v1/isolate')
    async def separate_endpoint(req:IsolateRequest,request:Request,
            idempotency_key:Optional[str]=Header(None),_:None=Depends(verify_api_key)):
        if not req.src_audio_path: raise HTTPException(400,'src_audio_path is required')
        src=req.src_audio_path
        if urllib.parse.urlsplit(src).scheme not in ('http','https'):
            _local_source(src,Path(request.app.state.temp_audio_dir),store)
        else:
            try: await asyncio.to_thread(_public_url,src)
            except HTTPException: raise
            except Exception as exc: raise HTTPException(500,f'Separation failed: {exc}') from exc
        try:
            record,_=app.state.job_queue.admit(req,kind='separate',job_id=idempotency_key)
        except QueueFull as exc: raise HTTPException(429,'Server busy: queue is full') from exc
        except ValueError as exc: raise HTTPException(409,str(exc)) from exc
        if not req.wait:
            return wrap_response({'task_id': record.job_id, 'status': record.status})
        wait_timeout = float(os.environ.get('ACESTEP_ISOLATE_WAIT_TIMEOUT_SEC', '20.0'))
        exec_fn = getattr(app.state, 'execute_job_by_id', None)
        try:
            if exec_fn is not None:
                await asyncio.wait_for(exec_fn(record.job_id), timeout=wait_timeout)
            record = await asyncio.wait_for(app.state.job_queue.wait(record.job_id), timeout=wait_timeout)
        except asyncio.TimeoutError:
            cur = store.get(record.job_id) or record
            return wrap_response({'task_id': record.job_id, 'status': cur.status})
        if record.status=='failed': raise HTTPException(500,f'Separation failed: {record.error}')
        return wrap_response(record.result)
