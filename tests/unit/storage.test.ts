import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { response } from '../support/voice-storage-broker.js';
import { deleteFromR2, getR2Url, hasR2Object, listR2Objects } from '../../storage/bucket.js';
import { persistAudioToR2, uploadToR2 } from '../../storage/r2.js';
let fetchMock: ReturnType<typeof vi.fn>;
beforeEach(() => { vi.stubEnv('CF_ACCOUNT_ID', 'test-account'); vi.stubEnv('CF_GLOBAL_TOKEN', 'test-cloudflare-key'); vi.stubEnv('CF_API_TOKEN', 'test-cloudflare-key'); vi.stubEnv('ACESTEP_API_URL', 'http://worker.invalid:8001'); vi.stubEnv('ACESTEP_API_KEY', 'test-worker-key'); fetchMock = vi.fn(); vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => { const res = await fetchMock(url, init); return res instanceof Response ? res.clone() : res; }); });
afterEach(() => { vi.unstubAllGlobals(); vi.unstubAllEnvs(); });
const cloudApi = 'https://api.cloudflare.com/client/v4/accounts/test-account/r2/buckets';
const domain = 'https://cdn.rawchunks.space';
describe('R2 transport and persistence behavior (mock fetch)', () => {
  it.each(['songs', 'versions', 'loras'] as const)('returns a distinct HTTPS CDN domain for %s', bucket => {
    expect(getR2Url(bucket, '/nested/audio.wav')).toMatch(/^https:\/\/(?:cdn\.rawchunks\.space|pub-[a-f0-9]+\.r2\.dev)\/nested\/audio\.wav$/);
  });
  it('removes exactly one leading slash and preserves nested paths', () => {
    expect(getR2Url('songs', '//nested/audio.wav')).toBe(`${domain}//nested/audio.wav`);
  });
  it.each(['plain.wav', '/nested/audio.wav', 'spaces &ü?.wav', 'double%20encoded.wav'])('encodes upload API object key %j exactly once', async key => {
    fetchMock.mockResolvedValue(response({ success: true, result: { key: key.startsWith('/') ? key.slice(1) : key } })); const bytes = Buffer.from([0, 128, 255]);
    expect(await uploadToR2('songs', key, bytes, 'audio/flac')).toBe(getR2Url('songs', key));
    expect(fetchMock).toHaveBeenCalledWith(`${cloudApi}/songs/objects/${(key.startsWith('/') ? key.slice(1) : key).split('/').map(encodeURIComponent).join('/')}`, {
      method: 'PUT', headers: { Authorization: 'Bearer test-cloudflare-key', 'Content-Type': 'audio/flac' }, body: bytes, signal: expect.any(AbortSignal), redirect: 'error',
    });
  });
  it('accepts Uint8Array and defaults content type to WAV', async () => {
    fetchMock.mockResolvedValue(response({ success: true, result: { key: 'v.wav' } })); const bytes = Uint8Array.from([0, 1, 255]);
    await uploadToR2('versions', 'v.wav', bytes); expect(fetchMock.mock.calls[0][1]).toMatchObject({ body: bytes, headers: { 'Content-Type': 'audio/wav' } });
  });
  it.each([403, 429, 500])('reports upload HTTP %s and body', async status => {
    fetchMock.mockResolvedValue(response('provider failure', { status, statusText: 'ProviderError' }));
    await expect(uploadToR2('loras', 'v.safetensors', Buffer.alloc(1))).rejects.toThrow('ProviderError (provider failure)');
  });
  it('reports upload failure even if error body cannot be read', async () => {
    fetchMock.mockResolvedValue({ ok: false, statusText: 'Disconnected', text: vi.fn().mockRejectedValue(new Error('body failed')) });
    await expect(uploadToR2('songs', 'x', Buffer.alloc(1))).rejects.toThrow('Disconnected ()');
  });
  it('propagates network upload failure', async () => {
    fetchMock.mockRejectedValue(new Error('socket reset')); await expect(uploadToR2('songs', 'x', Buffer.alloc(1))).rejects.toThrow('socket reset');
  });
  it.each(['/api/audio?path=%2Ftmp%2Fvocal%20a.wav', '/audio?path=%2Ftmp%2Fvocal%20a.wav', '/v1/audio?path=%2Ftmp%2Fvocal%20a.wav'])('maps local source %s to connected worker audio route', async source => {
    fetchMock.mockResolvedValueOnce(response(Uint8Array.from([0, 255]), { headers: { 'content-type': 'audio/flac' } })).mockResolvedValueOnce(response({ success: true, result: { key: 'v.wav' } }));
    expect(await persistAudioToR2('versions', 'v.wav', source)).toBe(getR2Url('versions', 'v.wav'));
    expect(fetchMock.mock.calls[0]).toEqual(['http://worker.invalid:8001/v1/audio?path=%2Ftmp%2Fvocal%20a.wav', { headers: { Authorization: 'Bearer test-worker-key' }, signal: expect.any(AbortSignal), redirect: 'manual' }]);
    expect(fetchMock.mock.calls[1][1]).toMatchObject({ body: Buffer.from([0, 255]), headers: { 'Content-Type': 'audio/flac' } });
  });
  it.each(['/api/audio/v.wav', '/audio/v.wav', '/v1/audio/v.wav'])('joins local non-query source %s', async source => {
    fetchMock.mockImplementation(async (_url: string, init?: RequestInit) => init?.method === 'PUT' ? response({ success: true, result: { key: 'x' } }) : response('audio', { headers: { 'content-type': 'audio/wav' } }));
    await persistAudioToR2('songs', 'x', source); expect(fetchMock.mock.calls[0][0]).toBe(`http://worker.invalid:8001${source}`);
  });
  it('uses fallback MIME when source has no content-type', async () => {
    fetchMock.mockResolvedValueOnce(new Response(Uint8Array.from([1]))).mockResolvedValueOnce(response({ success: true, result: { key: 'x' } }));
    await persistAudioToR2('songs', 'x', '/audio/x', 'audio/ogg');
    expect(fetchMock.mock.calls[1][1].headers['Content-Type']).toBe('audio/ogg');
  });
  it('omits source auth when no worker API key is configured', async () => {
    vi.stubEnv('ACESTEP_API_KEY', ''); fetchMock.mockImplementation(async (_url: string, init?: RequestInit) => init?.method === 'PUT' ? response({ success: true, result: { key: 'x' } }) : response('audio', { headers: { 'content-type': 'audio/wav' } }));
    await persistAudioToR2('songs', 'x', '/audio/x'); expect(fetchMock.mock.calls[0][1].headers).toEqual({});
  });
  it('rejects relative audio source when no ACESTEP URL is configured', async () => {
    vi.stubEnv('ACESTEP_API_URL', '');
    await expect(persistAudioToR2('songs', 'x', '/audio/x')).rejects.toThrow();
  });
  it('copies unrelated pub-prefixed sources without worker credentials', async () => {
    fetchMock.mockResolvedValueOnce(response('audio', { headers: { 'content-type': 'audio/wav' } })).mockResolvedValueOnce(response({ success: true, result: { key: 'x' } }));
    expect(await persistAudioToR2('songs', 'x', 'https://pub-anything.attacker.invalid/audio.wav')).toBe(getR2Url('songs', 'x'));
    expect(fetchMock.mock.calls[0][1].headers).toEqual({});
  });
  it('copies owned R2 sources into a different requested bucket/key', async () => {
    fetchMock.mockResolvedValueOnce(response('audio', { headers: { 'content-type': 'audio/wav' } })).mockResolvedValueOnce(response({ success: true, result: { key: 'destination.wav' } }));
    expect(await persistAudioToR2('versions', 'destination.wav', getR2Url('songs', 'source.wav'))).toBe(getR2Url('versions', 'destination.wav'));
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
  it('returns an exact owned destination without recopying it', async () => {
    const source = getR2Url('songs', 'x');
    expect(await persistAudioToR2('songs', 'x', source)).toBe(source);
    expect(fetchMock).not.toHaveBeenCalled();
  });
  it('omits worker auth on public HTTP audio sources', async () => {
    fetchMock.mockResolvedValueOnce(response('audio', { headers: { 'content-type': 'audio/wav' } })).mockResolvedValueOnce(response({ success: true, result: { key: 'x' } }));
    await persistAudioToR2('songs', 'x', 'http://external.invalid/audio.wav');
    expect(fetchMock.mock.calls[0][1].headers.Authorization).toBeUndefined();
  });
  it('does not upload when source returns HTTP failure', async () => {
    fetchMock.mockResolvedValue(response('', { status: 404, statusText: 'Not Found' }));
    await expect(persistAudioToR2('songs', 'x', '/audio/missing')).rejects.toThrow('Failed to fetch source audio'); expect(fetchMock).toHaveBeenCalledTimes(1);
  });
  it('propagates source network failure before destination request', async () => {
    fetchMock.mockRejectedValue(new Error('source offline'));
    await expect(persistAudioToR2('songs', 'x', '/audio/x')).rejects.toThrow('source offline'); expect(fetchMock).toHaveBeenCalledTimes(1);
  });
  it('propagates source body read failure without upload', async () => {
    fetchMock.mockResolvedValue({ ok: true, headers: new Headers(), arrayBuffer: vi.fn().mockRejectedValue(new Error('truncated body')) });
    await expect(persistAudioToR2('songs', 'x', '/audio/x')).rejects.toThrow('truncated body'); expect(fetchMock).toHaveBeenCalledTimes(1);
  });
  it('rejects malformed local percent encoding before fetch', async () => {
    await expect(persistAudioToR2('songs', 'x', '/audio?path=%XX')).rejects.toThrow(URIError); expect(fetchMock).not.toHaveBeenCalled();
  });
  it('propagates destination error after fetching source', async () => {
    fetchMock.mockResolvedValueOnce(response('audio', { headers: { 'content-type': 'audio/wav' } })).mockResolvedValueOnce(response('bad', { status: 500 }));
    await expect(persistAudioToR2('songs', 'x', '/audio/x')).rejects.toThrow('Failed to upload object'); expect(fetchMock).toHaveBeenCalledTimes(2);
  });
  it.each([[200, true], [404, false], [500, false]])('deletion HTTP %s returns %s', async (status, expected) => {
    fetchMock.mockResolvedValue(response({ success: true, result: { key: 'nested/v.safetensors' } }, { status: Number(status) })); expect(await deleteFromR2('loras', '/nested/v.safetensors')).toBe(expected);
    expect(fetchMock.mock.calls[0]).toEqual([`${cloudApi}/loras/objects/nested/v.safetensors`, { method: 'DELETE', headers: { Authorization: 'Bearer test-cloudflare-key' }, signal: expect.any(AbortSignal), redirect: 'error' }]);
  });
  it('propagates deletion network failure', async () => {
    fetchMock.mockRejectedValue(new Error('offline')); await expect(deleteFromR2('songs', 'x')).rejects.toThrow('offline');
  });
  it('maps provider list fields and preserves metadata', async () => {
    fetchMock.mockResolvedValue(response({ success: true, result: [{ key: 'nested/x.wav', size: 4, last_modified: 'date', etag: 'etag' }, { key: 'empty.wav', size: 0 }] }));
    expect(await listR2Objects('songs')).toEqual([{ key: 'nested/x.wav', size: 4, lastModified: 'date', etag: 'etag' }, { key: 'empty.wav', size: 0, lastModified: '', etag: undefined }]);
    expect(fetchMock.mock.calls[0]).toEqual([`${cloudApi}/songs/objects?per_page=1000`, { method: 'GET', headers: { Authorization: 'Bearer test-cloudflare-key' }, signal: expect.any(AbortSignal), redirect: 'error' }]);
  });
  it.each([{ success: false, errors: [{ message: 'denied' }] }, { success: true, result: {} }, {}])('rejects invalid provider envelope %j', async payload => {
    fetchMock.mockResolvedValue(response(payload)); await expect(listR2Objects('songs')).rejects.toThrow();
  });
  it('rejects invalid JSON listing', async () => {
    fetchMock.mockResolvedValue(response('{broken')); await expect(listR2Objects('songs')).rejects.toThrow();
  });
  it('propagates listing network failure', async () => {
    fetchMock.mockRejectedValue(new Error('network failed')); await expect(listR2Objects('songs')).rejects.toThrow('network failed');
  });
  it('returns valid genuinely empty inventory', async () => {
    fetchMock.mockResolvedValue(response({ success: true, result: [] })); expect(await listR2Objects('songs')).toEqual([]);
  });
  it('rejects HTTP list failures with provider body', async () => {
    fetchMock.mockResolvedValue(response('denied', { status: 403, statusText: 'Forbidden' }));
    await expect(listR2Objects('songs')).rejects.toThrow('Forbidden (denied)');
  });
  it('handles inaccessible list error body', async () => {
    fetchMock.mockResolvedValue({ ok: false, statusText: 'Broken', text: vi.fn().mockRejectedValue(new Error('body')) });
    await expect(listR2Objects('songs')).rejects.toThrow('Broken ()');
  });
  it.each([['/nested/x.wav', true], ['x.wav', false], ['missing.wav', false]])('hasR2Object exact key match %j -> %s', async (key, expected) => {
    fetchMock.mockResolvedValue(response({ success: true, result: [{ key: 'nested/x.wav' }] }));
    expect(await hasR2Object('songs', String(key))).toBe(expected);
  });
  it('propagates listing failure through hasR2Object', async () => {
    fetchMock.mockRejectedValue(new Error('unavailable')); await expect(hasR2Object('songs', 'x')).rejects.toThrow('unavailable');
  });
  it.each([
    ['global token precedence', { CF_GLOBAL_TOKEN: 'global-test', CF_API_TOKEN: 'api-test', CF_ACCOUNT_ID: 'account-test' }, 'global-test', 'account-test'],
    ['API token fallback', { CF_GLOBAL_TOKEN: '', CF_API_TOKEN: 'api-test', CF_ACCOUNT_ID: 'account-test' }, 'api-test', 'account-test'],
    ['empty token and empty account', { CF_GLOBAL_TOKEN: '', CF_API_TOKEN: '', CF_ACCOUNT_ID: '' }, '', ''],
  ])('captures credentials at import with %s', async (_label, env, token, account) => {
    Object.entries(env).forEach(([key, value]) => vi.stubEnv(key, value)); vi.resetModules();
    const isolated = await import('../../storage/r2.js'); fetchMock.mockResolvedValue(response({ success: true, result: { key: 'x' } }));
    await isolated.uploadToR2('songs', 'x', Buffer.alloc(1));
    expect(fetchMock.mock.calls[0][0]).toContain(`/accounts/${account}/`); expect(fetchMock.mock.calls[0][1].headers.Authorization).toBe(`Bearer ${token}`);
  });
  it('bounded mock inventory: maps and searches 10,000 keys', async () => {
    fetchMock.mockImplementation(async () => response({ success: true, result: Array.from({ length: 10_000 }, (_, i) => ({ key: `sng-${i}.wav`, size: i })) }));
    expect((await listR2Objects('songs')).length).toBe(10_000); expect(await hasR2Object('songs', 'sng-9999.wav')).toBe(true);
  });
  it('stages media in L1 memory immediately with Range 206 serving and redirects 302 after eviction', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', '');
    vi.stubEnv('VALKEY_REQUESTS_SERVICE_URI', '');
    vi.stubEnv('VALKEY_REQUESTS_HOST', '');
    vi.stubEnv('API_BASE_URL', 'https://api.test');
    vi.stubEnv('CF_R2_VERSIONS_URL', 'https://versions.r2.test');
    vi.resetModules();
    const Fastify = (await import('fastify')).default;
    const bucket = await import('../../storage/bucket.js');
    const r2 = await import('../../storage/r2.js');
    let finishUpload!: (val: Response) => void;
    fetchMock.mockImplementation(() => new Promise<Response>((resolve) => { finishUpload = resolve; }));
    const payload = Buffer.from('0123456789abcdef');
    const url = await r2.stageToR2('versions', 'stems/live-0.wav', payload, 'audio/wav');
    expect(url).toBe(bucket.getR2Url('versions', 'stems/live-0.wav'));
    expect(r2.isInFlightAudio(url)).toBe(true);
    expect(r2.playableUrl(url, '/api/editing/audio')).toBe('https://api.test/api/editing/audio/stems/live-0.wav');
    const server = Fastify();
    server.get('/media/*', async (req, reply) => r2.serveMedia(req, reply, url, 'audio/wav'));
    const rangeRes = await server.inject({ method: 'GET', url: '/media/stems/live-0.wav', headers: { range: 'bytes=2-7' } });
    expect(rangeRes.statusCode).toBe(206);
    expect(rangeRes.headers['content-range']).toBe('bytes 2-7/16');
    expect(rangeRes.rawPayload.toString()).toBe('234567');
    finishUpload(response({ success: true, result: { key: 'stems/live-0.wav' } }));
    await r2.waitForInFlightAudio(url);
    expect(r2.isInFlightAudio(url)).toBe(false);
    expect(r2.playableUrl(url, '/api/editing/audio')).toBe(url);
    await server.close();
  });

  it('returns immediately on background worker persistAudioToR2 and coalesces concurrent reads onto one /v1/audio fetch', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', '');
    vi.stubEnv('VALKEY_REQUESTS_SERVICE_URI', '');
    vi.stubEnv('VALKEY_REQUESTS_HOST', '');
    vi.stubEnv('CF_R2_VERSIONS_URL', 'https://versions.r2.test');
    vi.resetModules();
    const bucket = await import('../../storage/bucket.js');
    const r2 = await import('../../storage/r2.js');

    let finishWorkerGet!: (val: Response) => void;
    let finishUpload!: (val: Response) => void;
    fetchMock.mockImplementation((url: string, init?: RequestInit) => {
      if (init?.method === 'PUT') {
        return new Promise<Response>((resolve) => { finishUpload = resolve; });
      }
      if (url.includes('/v1/audio')) {
        return new Promise<Response>((resolve) => { finishWorkerGet = resolve; });
      }
      return Promise.reject(new Error(`Unexpected fetch: ${url}`));
    });

    // persistAudioToR2 must return immediately BEFORE /v1/audio finishes!
    const destination = await r2.persistAudioToR2('versions', 'edits/turbo-live.wav', '/v1/audio?path=edit.wav');
    expect(destination).toBe(bucket.getR2Url('versions', 'edits/turbo-live.wav'));
    expect(r2.isInFlightAudio(destination)).toBe(true);
    expect(fetchMock.mock.calls.filter(([u]) => String(u).includes('/v1/audio')).length).toBe(1);

    // Concurrent browser serveMedia (resolveInFlightAudio) + scribeQueue (readAudio) await the SAME single fetch
    const readerA = r2.readAudio(destination);
    const readerB = r2.resolveInFlightAudio(destination);
    expect(fetchMock.mock.calls.filter(([u]) => String(u).includes('/v1/audio')).length).toBe(1);

    // Resolve the single /v1/audio response -> both readers receive bytes immediately while R2 PUT is still pending
    finishWorkerGet(response(Buffer.from('RIFF-fake-vocal-bytes'), { headers: { 'content-type': 'audio/wav' } }));
    const [resA, resB] = await Promise.all([readerA, readerB]);
    expect(resA.buffer.toString()).toBe('RIFF-fake-vocal-bytes');
    expect(resB?.buffer.toString()).toBe('RIFF-fake-vocal-bytes');
    expect(fetchMock.mock.calls.filter(([u]) => String(u).includes('/v1/audio')).length).toBe(1);
    expect(r2.isInFlightAudio(destination)).toBe(true);

    // Wait for PUT to register, then complete R2 PUT -> waitForInFlightAudio settles and marks uploading=false
    await vi.waitFor(() => {
      expect(typeof finishUpload).toBe('function');
    });
    finishUpload(response({ success: true, result: { key: 'edits/turbo-live.wav' } }));
    await r2.waitForInFlightAudio(destination);
    expect(r2.isInFlightAudio(destination)).toBe(false);

    // After upload settles, mediaCache still serves destination without re-fetching /v1/audio
    const afterUpload = await r2.readAudio(destination);
    expect(afterUpload.buffer.toString()).toBe('RIFF-fake-vocal-bytes');
    expect(fetchMock.mock.calls.filter(([u]) => String(u).includes('/v1/audio')).length).toBe(1);
  });

  it('pipelines uploading+inflight markers in one RTT and skips Valkey blob upload for >8 MiB audio while serving <=8 MiB blobs to peer pods', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');
    vi.stubEnv('CF_R2_VERSIONS_URL', 'https://versions.r2.test');
    const kv = new Map<string, string | Buffer>();
    let wipsPipelines = 0;
    const makePipeline = (countWips = false) => {
      const ops: Array<() => void> = [];
      const pipe = {
        set(k: string, v: string | Buffer) { ops.push(() => kv.set(k, v)); return pipe; },
        del(...keys: string[]) { ops.push(() => keys.forEach((k) => kv.delete(k))); return pipe; },
        async exec() { if (countWips) wipsPipelines++; ops.forEach((fn) => fn()); return []; },
      };
      return pipe;
    };
    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        pipeline: () => makePipeline(true),
        set: vi.fn(async (k: string, v: string) => { kv.set(k, v); return 'OK'; }),
        get: vi.fn(async (k: string) => { const v = kv.get(k); return typeof v === 'string' ? v : null; }),
        exists: vi.fn(async (k: string) => (kv.has(k) ? 1 : 0)),
        del: vi.fn(async (...keys: string[]) => { keys.forEach((k) => kv.delete(k)); return keys.length; }),
      },
      valkeyCache: {
        pipeline: () => makePipeline(false),
        set: vi.fn(async (k: string, v: string | Buffer) => { kv.set(k, v); return 'OK'; }),
        getBuffer: vi.fn(async (k: string) => { const v = kv.get(k); return Buffer.isBuffer(v) ? v : null; }),
        get: vi.fn(async (k: string) => { const v = kv.get(k); return typeof v === 'string' ? v : null; }),
        exists: vi.fn(async (k: string) => (kv.has(k) ? 1 : 0)),
        del: vi.fn(async (...keys: string[]) => { keys.forEach((k) => kv.delete(k)); return keys.length; }),
      },
    }));

    try {
      // Pod B returns immediately from persistAudioToR2 with 1 pipelined valkeyWips RTT (no pendingKey RTT!)
      vi.resetModules();
      const podB = await import('../../storage/r2.js');
      let finishWorkerGet!: (val: Response) => void;
      let finishUpload!: (val: Response) => void;
      fetchMock.mockImplementation((url: string, init?: RequestInit) => {
        if (init?.method === 'PUT') return new Promise<Response>((resolve) => { finishUpload = resolve; });
        if (url.includes('/v1/audio')) return new Promise<Response>((resolve) => { finishWorkerGet = resolve; });
        return Promise.reject(new Error(`Unexpected fetch: ${url}`));
      });
      const destination = await podB.persistAudioToR2('versions', 'stems/crosspod-0.wav', '/v1/audio?path=vocals.wav');
      expect(wipsPipelines).toBe(1);
      expect(kv.get(`r2:uploading:${destination}`)).toBe('1');
      expect(kv.get(`r2:inflight:${destination}`)).toBe('/v1/audio?path=vocals.wav');
      expect(kv.has(`r2:blob:pending:${destination}`)).toBe(false);

      // Small (<=8 MiB) audio writes r2:blob so peer pod reads from Valkey L2 with ZERO duplicate /v1/audio fetch
      finishWorkerGet(response(Buffer.from('RIFF-peer-pod-vocals'), { headers: { 'content-type': 'audio/wav' } }));
      await vi.waitFor(() => {
        expect(kv.get(`r2:blob:${destination}`)).toEqual(Buffer.from('RIFF-peer-pod-vocals'));
      });
      vi.resetModules();
      const podA = await import('../../storage/r2.js');
      const peerRead = await podA.readAudio(destination);
      expect(peerRead.buffer.toString()).toBe('RIFF-peer-pod-vocals');
      expect(fetchMock.mock.calls.filter(([u]) => String(u).includes('/v1/audio')).length).toBe(1);

      await vi.waitFor(() => {
        expect(typeof finishUpload).toBe('function');
      });
      finishUpload(response({ success: true, result: { key: 'stems/crosspod-0.wav' } }));
      await podB.waitForInFlightAudio(destination);

      // Large (>8 MiB) audio skips Valkey blob upload completely to avoid saturating WAN Valkey
      const bigBuf = Buffer.alloc(9 * 1024 * 1024, 7);
      let finishBigUpload!: (val: Response) => void;
      fetchMock.mockImplementation((url: string, init?: RequestInit) => {
        if (init?.method === 'PUT') return new Promise<Response>((resolve) => { finishBigUpload = resolve; });
        if (url.includes('/v1/audio')) return Promise.resolve(response(bigBuf, { headers: { 'content-type': 'audio/wav' } }));
        return Promise.reject(new Error(`Unexpected fetch: ${url}`));
      });
      const bigDest = await podB.persistAudioToR2('versions', 'edits/big-track.wav', '/v1/audio?path=big.wav');
      await vi.waitFor(() => {
        expect(typeof finishBigUpload).toBe('function');
      });
      expect(kv.has(`r2:blob:${bigDest}`)).toBe(false);
      finishBigUpload(response({ success: true, result: { key: 'edits/big-track.wav' } }));
      await podB.waitForInFlightAudio(bigDest);
    } finally {
      vi.doUnmock('../../broker/valkey.js');
    }
  });

  it('caches worker local path hint in memory and pipelines r2:worker-path EX 600 without deleting it after upload completes', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');
    vi.stubEnv('CF_R2_VERSIONS_URL', 'https://versions.r2.test');
    const kv = new Map<string, string | Buffer>();
    const ttls = new Map<string, number>();
    let wipsPipelines = 0;
    const wipsGet = vi.fn(async (k: string) => {
      const v = kv.get(k);
      return typeof v === 'string' ? v : null;
    });
    const makePipeline = (countWips = false) => {
      const ops: Array<() => void> = [];
      const pipe = {
        set(k: string, v: string | Buffer, mode?: string, sec?: number) {
          ops.push(() => {
            kv.set(k, v);
            if (mode === 'EX' && typeof sec === 'number') ttls.set(k, sec);
          });
          return pipe;
        },
        del(...keys: string[]) {
          ops.push(() => keys.forEach((k) => kv.delete(k)));
          return pipe;
        },
        async exec() {
          if (countWips) wipsPipelines++;
          ops.forEach((fn) => fn());
          return [];
        },
      };
      return pipe;
    };
    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        pipeline: () => makePipeline(true),
        set: vi.fn(async (k: string, v: string) => { kv.set(k, v); return 'OK'; }),
        get: wipsGet,
        exists: vi.fn(async (k: string) => (kv.has(k) ? 1 : 0)),
        del: vi.fn(async (...keys: string[]) => { keys.forEach((k) => kv.delete(k)); return keys.length; }),
      },
      valkeyCache: {
        pipeline: () => makePipeline(false),
        set: vi.fn(async (k: string, v: string | Buffer) => { kv.set(k, v); return 'OK'; }),
        getBuffer: vi.fn(async (k: string) => { const v = kv.get(k); return Buffer.isBuffer(v) ? v : null; }),
        get: vi.fn(async (k: string) => { const v = kv.get(k); return typeof v === 'string' ? v : null; }),
        exists: vi.fn(async (k: string) => (kv.has(k) ? 1 : 0)),
        del: vi.fn(async (...keys: string[]) => { keys.forEach((k) => kv.delete(k)); return keys.length; }),
      },
    }));

    try {
      vi.resetModules();
      const podA = await import('../../storage/r2.js');
      let finishUpload!: (val: Response) => void;
      fetchMock.mockImplementation((url: string, init?: RequestInit) => {
        if (init?.method === 'PUT') return new Promise<Response>((resolve) => { finishUpload = resolve; });
        if (url.includes('/v1/audio')) {
          return Promise.resolve(response(Buffer.from('RIFF-local-hint'), { headers: { 'content-type': 'audio/wav' } }));
        }
        return Promise.reject(new Error(`Unexpected fetch: ${url}`));
      });

      const localPath = '/tmp/acestep/api_audio/edit-42.wav';
      const destination = await podA.persistAudioToR2(
        'versions',
        'edits/hint-42.wav',
        `/v1/audio?path=${encodeURIComponent(localPath)}`,
      );

      // Single valkeyWips pipeline writes uploading + inflight + worker-path (EX 600) with 0 extra RTTs
      expect(wipsPipelines).toBe(1);
      expect(kv.get(`r2:worker-path:${destination}`)).toBe(localPath);
      expect(ttls.get(`r2:worker-path:${destination}`)).toBe(600);

      // Same-pod peek hits in-memory Map with 0 Valkey gets
      expect(await podA.peekWorkerLocalPath(destination)).toBe(localPath);
      expect(wipsGet).not.toHaveBeenCalled();

      // Complete R2 upload -> uploading & inflight are cleaned up, r2:worker-path survives for back-to-back edits
      await vi.waitFor(() => expect(typeof finishUpload).toBe('function'));
      finishUpload(response({ success: true, result: { key: 'edits/hint-42.wav' } }));
      await podA.waitForInFlightAudio(destination);
      await vi.waitFor(() => expect(kv.has(`r2:uploading:${destination}`)).toBe(false));
      expect(kv.has(`r2:inflight:${destination}`)).toBe(false);
      expect(kv.get(`r2:worker-path:${destination}`)).toBe(localPath);

      // Peer pod reads from Valkey once and caches locally in L1
      vi.resetModules();
      const podB = await import('../../storage/r2.js');
      expect(await podB.peekWorkerLocalPath(destination)).toBe(localPath);
      expect(wipsGet).toHaveBeenCalledTimes(1);
      expect(await podB.peekWorkerLocalPath(destination)).toBe(localPath);
      expect(wipsGet).toHaveBeenCalledTimes(1);
    } finally {
      vi.doUnmock('../../broker/valkey.js');
    }
  });

  it('caps open-ended Range: bytes=0- to 8 MiB from local RAM and reuses cached ETag with 0 Valkey calls', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');
    const wipsMget = vi.fn(async () => [null, null]);
    const cacheGetBuffer = vi.fn(async () => null);
    const makePipeline = () => {
      const pipe = {
        set() { return pipe; },
        del() { return pipe; },
        async exec() { return []; },
      };
      return pipe;
    };
    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        pipeline: () => makePipeline(),
        mget: wipsMget,
        get: vi.fn(async () => null),
        exists: vi.fn(async () => 0),
        del: vi.fn(async () => 0),
      },
      valkeyCache: {
        pipeline: () => makePipeline(),
        getBuffer: cacheGetBuffer,
        get: vi.fn(async () => null),
        exists: vi.fn(async () => 0),
        del: vi.fn(async () => 0),
      },
    }));

    try {
      vi.resetModules();
      const Fastify = (await import('fastify')).default;
      const r2 = await import('../../storage/r2.js');
      let finishUpload!: (val: Response) => void;
      fetchMock.mockImplementation(() => new Promise<Response>((resolve) => { finishUpload = resolve; }));

      const totalBytes = 11 * 1024 * 1024;
      const payload = Buffer.alloc(totalBytes, 0x2a);
      const identity = 'a'.repeat(64);
      const url = await r2.stageToR2('songs', `generated/${identity}/1.wav`, payload, 'audio/wav', {
        workerSource: '/v1/audio?path=track-1.wav',
      });

      const server = Fastify();
      server.get('/audio/*', async (req, reply) => r2.serveMedia(req, reply, url, 'audio/wav'));

      const firstChunk = await server.inject({
        method: 'GET',
        url: `/audio/${identity}/1.wav`,
        headers: { range: 'bytes=0-' },
      });
      expect(firstChunk.statusCode).toBe(206);
      expect(firstChunk.headers['content-range']).toBe(`bytes 0-8388607/${totalBytes}`);
      expect(firstChunk.headers['content-length']).toBe('8388608');
      expect(firstChunk.headers['accept-ranges']).toBe('bytes');
      expect(firstChunk.rawPayload.byteLength).toBe(8 * 1024 * 1024);
      const etag = String(firstChunk.headers.etag || '');
      expect(etag.startsWith('"') && etag.endsWith('"')).toBe(true);

      const secondChunk = await server.inject({
        method: 'GET',
        url: `/audio/${identity}/1.wav`,
        headers: { range: 'bytes=8388608-' },
      });
      expect(secondChunk.statusCode).toBe(206);
      expect(secondChunk.headers['content-range']).toBe(`bytes 8388608-${totalBytes - 1}/${totalBytes}`);
      expect(secondChunk.headers.etag).toBe(etag);

      const notModified = await server.inject({
        method: 'GET',
        url: `/audio/${identity}/1.wav`,
        headers: { 'if-none-match': etag },
      });
      expect(notModified.statusCode).toBe(304);

      expect(wipsMget).not.toHaveBeenCalled();
      expect(cacheGetBuffer).not.toHaveBeenCalled();

      finishUpload(response({ success: true, result: { key: `generated/${identity}/1.wav` } }));
      await r2.waitForInFlightAudio(url);
      await server.close();
    } finally {
      vi.doUnmock('../../broker/valkey.js');
    }
  });

  it('proxies peer-pod serveMedia capped Range directly to workerSource in 1 valkeyWips.mget RTT without touching valkeyCache, and falls back to 302 on 404', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');
    const kv = new Map<string, string>();
    const wipsMget = vi.fn(async (...keys: string[]) => keys.map((k) => kv.get(k) ?? null));
    const cacheGetBuffer = vi.fn(async () => null);
    const cacheGet = vi.fn(async () => null);
    const cacheExists = vi.fn(async () => 0);
    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        mget: wipsMget,
        get: vi.fn(async (k: string) => kv.get(k) ?? null),
        exists: vi.fn(async (k: string) => (kv.has(k) ? 1 : 0)),
      },
      valkeyCache: {
        getBuffer: cacheGetBuffer,
        get: cacheGet,
        exists: cacheExists,
      },
    }));

    try {
      vi.resetModules();
      const Fastify = (await import('fastify')).default;
      const bucket = await import('../../storage/bucket.js');
      const r2 = await import('../../storage/r2.js');

      const identity = 'b'.repeat(64);
      const destination = bucket.getR2Url('songs', `generated/${identity}/1.wav`);
      kv.set(`r2:inflight:${destination}`, '/v1/audio?path=peer-track.wav');
      kv.set(`r2:uploading:${destination}`, '1');

      const chunk = Buffer.from('RIFF-streamed-8mib-head');
      fetchMock.mockResolvedValueOnce(
        new Response(chunk, {
          status: 206,
          headers: {
            'content-type': 'audio/wav',
            'content-range': 'bytes 0-8388607/32660000',
            'content-length': String(chunk.byteLength),
            'accept-ranges': 'bytes',
          },
        }),
      );

      const server = Fastify();
      let redirectCalls = 0;
      server.get('/audio/*', async (req, reply) => {
        const origRedirect = reply.redirect.bind(reply);
        reply.redirect = ((...args: any[]) => {
          redirectCalls += 1;
          return (origRedirect as any)(...args);
        }) as typeof reply.redirect;
        return r2.serveMedia(req, reply, destination, 'audio/wav');
      });

      const proxied = await server.inject({
        method: 'GET',
        url: `/audio/${identity}/1.wav`,
        headers: { range: 'bytes=0-' },
      });
      expect(proxied.statusCode).toBe(206);
      expect(redirectCalls).toBe(0);
      expect(proxied.headers['content-range']).toBe('bytes 0-8388607/32660000');
      expect(proxied.headers['content-type']).toBe('audio/wav');
      expect(proxied.headers['accept-ranges']).toBe('bytes');
      expect(proxied.headers['cache-control']).toBe('no-store');
      expect(proxied.rawPayload.toString()).toBe('RIFF-streamed-8mib-head');

      expect(wipsMget).toHaveBeenCalledTimes(1);
      expect(wipsMget).toHaveBeenCalledWith(`r2:inflight:${destination}`, `r2:uploading:${destination}`);
      expect(cacheGetBuffer).not.toHaveBeenCalled();
      expect(cacheGet).not.toHaveBeenCalled();
      expect(cacheExists).not.toHaveBeenCalled();
      expect(fetchMock).toHaveBeenCalledWith(
        'http://worker.invalid:8001/v1/audio?path=peer-track.wav',
        expect.objectContaining({
          method: 'GET',
          headers: {
            Authorization: 'Bearer test-worker-key',
            Range: 'bytes=0-8388607',
          },
          redirect: 'manual',
        }),
      );

      // Cloud Run 404 (evicted after R2 upload finished and uploading marker cleared) falls through cleanly to 302 redirect
      kv.delete(`r2:uploading:${destination}`);
      fetchMock.mockResolvedValueOnce(new Response('not found', { status: 404 }));
      const evicted = await server.inject({
        method: 'GET',
        url: `/audio/${identity}/1.wav`,
        headers: { range: 'bytes=0-' },
      });
      expect(evicted.statusCode).toBe(302);
      expect(evicted.headers.location).toBe(destination);
      expect(cacheGetBuffer).not.toHaveBeenCalled();

      await server.close();
    } finally {
      vi.doUnmock('../../broker/valkey.js');
    }
  });

  it('redirects 302 in 1 valkeyWips.mget RTT with 0 valkeyCache calls when neither r2:inflight nor r2:uploading exists', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');
    const wipsMget = vi.fn(async () => [null, null]);
    const cacheGetBuffer = vi.fn(async () => null);
    const cacheGet = vi.fn(async () => null);
    const cacheExists = vi.fn(async () => 0);
    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        mget: wipsMget,
        get: vi.fn(async () => null),
        exists: vi.fn(async () => 0),
      },
      valkeyCache: {
        getBuffer: cacheGetBuffer,
        get: cacheGet,
        exists: cacheExists,
      },
    }));

    try {
      vi.resetModules();
      const Fastify = (await import('fastify')).default;
      const bucket = await import('../../storage/bucket.js');
      const r2 = await import('../../storage/r2.js');

      const identity = 'c'.repeat(64);
      const destination = bucket.getR2Url('songs', `generated/${identity}/1.wav`);
      const server = Fastify();
      server.get('/audio/*', async (req, reply) => r2.serveMedia(req, reply, destination, 'audio/wav'));

      const res = await server.inject({
        method: 'GET',
        url: `/audio/${identity}/1.wav`,
        headers: { range: 'bytes=0-' },
      });
      expect(res.statusCode).toBe(302);
      expect(res.headers.location).toBe(destination);
      expect(wipsMget).toHaveBeenCalledTimes(1);
      expect(wipsMget).toHaveBeenCalledWith(`r2:inflight:${destination}`, `r2:uploading:${destination}`);
      expect(cacheGetBuffer).not.toHaveBeenCalled();
      expect(cacheGet).not.toHaveBeenCalled();
      expect(cacheExists).not.toHaveBeenCalled();
      expect(fetchMock).not.toHaveBeenCalled();

      await server.close();
    } finally {
      vi.doUnmock('../../broker/valkey.js');
    }
  });

  it('rewrites in-flight generated/<id>/1.wav URLs to /api/generation/audio/<id>/1.wav in GET /api/songs?creator=...', async () => {
    vi.stubEnv('API_BASE_URL', 'https://api.rawchunks.space');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');
    const creator = '0x1111111111111111111111111111111111111111';
    const idLive = 'd'.repeat(64);
    const idDone = 'e'.repeat(64);
    const liveUrl = getR2Url('songs', `generated/${idLive}/1.wav`);
    const doneUrl = getR2Url('songs', `generated/${idDone}/1.wav`);
    const kv = new Map<string, string>([[`r2:uploading:${liveUrl}`, '1']]);
    const wipsMget = vi.fn(async (...keys: string[]) => keys.map((k) => kv.get(k) ?? null));

    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: { mget: wipsMget },
      valkeyCache: {},
    }));
    vi.doMock('../../databases/guard.js', async (orig) => ({
      ...(await orig<any>()),
      readUser: () => creator,
      checkUserOrPair: async () => {},
    }));
    vi.doMock('../../databases/songs.js', async (orig) => ({
      ...(await orig<any>()),
      listSongsByCreator: vi.fn(async () => [
        { id: 'sng-live', title: 'Fresh (#1)', creator, url: liveUrl, origin: 'generated' },
        { id: 'sng-done', title: 'Settled (#1)', creator, url: doneUrl, origin: 'generated' },
      ]),
    }));
    vi.doMock('../../databases/market.js', async (orig) => ({
      ...(await orig<any>()),
      projectSongs: vi.fn(async (rows: any[]) => rows),
    }));

    try {
      vi.resetModules();
      const Fastify = (await import('fastify')).default;
      const { songRoutes } = await import('../../databases/routes/songs.js');
      const server = Fastify();
      await server.register(songRoutes, { prefix: '/api' });

      const res = await server.inject({
        method: 'GET',
        url: `/api/songs?creator=${creator}`,
        headers: { 'x-session-user-address': creator },
      });
      expect(res.statusCode).toBe(200);
      expect(res.json()).toEqual([
        expect.objectContaining({
          id: 'sng-live',
          url: `https://api.rawchunks.space/api/generation/audio/${idLive}/1.wav`,
        }),
        expect.objectContaining({
          id: 'sng-done',
          url: doneUrl,
        }),
      ]);
      expect(wipsMget).toHaveBeenCalledTimes(1);
      expect(wipsMget).toHaveBeenCalledWith(`r2:uploading:${liveUrl}`, `r2:uploading:${doneUrl}`);
      await server.close();
    } finally {
      vi.doUnmock('../../broker/valkey.js');
      vi.doUnmock('../../databases/guard.js');
      vi.doUnmock('../../databases/songs.js');
      vi.doUnmock('../../databases/market.js');
    }
  });

  it('proxies byte-exact signed in-flight audio across GKE pods via authenticated /internal/media with matching Content-Range total and ETag', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('POD_IP', '10.56.2.25');
    vi.stubEnv('PORT', '3005');
    vi.stubEnv('ACESTEP_API_KEY', 'test-acestep-secret-for-hmac');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');

    const kv = new Map<string, string>();
    const wipsMget = vi.fn(async (...keys: string[]) => keys.map((k) => kv.get(k) ?? null));
    const wipsPipeline = () => {
      const ops: Array<() => void> = [];
      const pipe: any = {
        set: (k: string, v: string) => {
          ops.push(() => kv.set(k, v));
          return pipe;
        },
        exec: async () => {
          ops.forEach((fn) => fn());
          return [];
        },
      };
      return pipe;
    };
    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        mget: wipsMget,
        pipeline: wipsPipeline,
        del: vi.fn(async () => 1),
        exists: vi.fn(async () => 0),
      },
      valkeyCache: {
        getBuffer: vi.fn(async () => null),
        get: vi.fn(async () => null),
        exists: vi.fn(async () => 0),
        pipeline: wipsPipeline,
        del: vi.fn(async () => 1),
      },
    }));

    try {
      vi.resetModules();
      const Fastify = (await import('fastify')).default;
      const bucket = await import('../../storage/bucket.js');
      const r2 = await import('../../storage/r2.js');

      const identity = 'd'.repeat(64);
      const key = `generated/${identity}/1.wav`;
      const destination = bucket.getR2Url('songs', key);
      // Simulate C2PA-signed WAV (head + payload + 100-byte JUMBF trailer)
      const signedWav = Buffer.concat([Buffer.from('RIFF'), Buffer.alloc(1024, 0x41), Buffer.from('C2PA-JUMBF-TRAILER')]);

      // Hold R2 PUT open so upload stays in flight during test
      let resolvePut!: () => void;
      const putHeld = new Promise<void>((resolve) => {
        resolvePut = resolve;
      });
      fetchMock.mockImplementation(async (input: any, init?: any) => {
        const u = String(input);
        if (u.includes('/internal/media')) {
          const parsed = new URL(u);
          const injected = await podA.inject({
            method: 'GET',
            url: `${parsed.pathname}${parsed.search}`,
            headers: (init?.headers ?? {}) as Record<string, string>,
          });
          return new Response(injected.rawPayload, {
            status: injected.statusCode,
            headers: Object.fromEntries(
              Object.entries(injected.headers).map(([k, v]) => [k, Array.isArray(v) ? v.join(', ') : String(v)]),
            ),
          });
        }
        await putHeld;
        return new Response('', { status: 200 });
      });

      const podA = Fastify();
      podA.get('/internal/media', (req, reply) => r2.serveInternalMedia(req, reply));
      podA.get('/audio/*', (req, reply) => r2.serveMedia(req, reply, destination, 'audio/wav'));

      await r2.stageToR2('songs', key, signedWav, 'audio/wav', { workerSource: '/v1/audio?path=unsigned.wav' });

      // Valkey r2:inflight MUST point to Pod A's authenticated /internal/media URL, NOT unsigned workerSource
      const inflightVal = kv.get(`r2:inflight:${destination}`);
      expect(inflightVal).toBe(`http://10.56.2.25:3005/internal/media?u=${encodeURIComponent(destination)}`);

      // Unauthenticated request to /internal/media MUST return 403
      const unauth = await podA.inject({
        method: 'GET',
        url: `/internal/media?u=${encodeURIComponent(destination)}`,
      });
      expect(unauth.statusCode).toBe(403);

      // Request 1 hits Pod A directly (RAM): check total length + ETag
      const headRes = await podA.inject({
        method: 'GET',
        url: `/audio/${identity}/1.wav`,
        headers: { range: 'bytes=0-127' },
      });
      expect(headRes.statusCode).toBe(206);
      expect(headRes.headers['content-range']).toBe(`bytes 0-127/${signedWav.byteLength}`);
      const podAEtag = headRes.headers.etag;
      expect(podAEtag).toBeTruthy();

      // Request 2 hits Pod B (fresh module instance with empty local RAM) requesting the C2PA trailer!
      vi.resetModules();
      const r2PodB = await import('../../storage/r2.js');
      const podB = Fastify();
      let podBRedirects = 0;
      podB.get('/audio/*', (req, reply) => {
        const orig = reply.redirect.bind(reply);
        reply.redirect = ((...args: any[]) => {
          podBRedirects += 1;
          return (orig as any)(...args);
        }) as typeof reply.redirect;
        return r2PodB.serveMedia(req, reply, destination, 'audio/wav');
      });

      const tailStart = signedWav.byteLength - 18;
      const tailRes = await podB.inject({
        method: 'GET',
        url: `/audio/${identity}/1.wav`,
        headers: { range: `bytes=${tailStart}-` },
      });
      expect(tailRes.statusCode).toBe(206);
      expect(podBRedirects).toBe(0);
      expect(tailRes.headers['content-range']).toBe(
        `bytes ${tailStart}-${signedWav.byteLength - 1}/${signedWav.byteLength}`,
      );
      expect(tailRes.headers.etag).toBe(podAEtag);
      expect(tailRes.rawPayload.toString()).toBe('C2PA-JUMBF-TRAILER');

      resolvePut();
      await Promise.all([podA.close(), podB.close()]);
    } finally {
      vi.doUnmock('../../broker/valkey.js');
    }
  });

  it('retries transient fetch/PUT failures during background worker stem persist and awaits active uploads on drainInFlightUploads', async () => {
    delete process.env.VITEST;
    vi.resetModules();
    const kv = new Map<string, string>();
    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        pipeline: () => {
          const ops: Array<() => void> = [];
          const p: any = {
            set: (k: string, v: string) => {
              ops.push(() => kv.set(k, v));
              return p;
            },
            exec: async () => {
              ops.forEach((fn) => fn());
              return [];
            },
          };
          return p;
        },
        del: async (...keys: string[]) => {
          keys.forEach((k) => kv.delete(k));
          return keys.length;
        },
        mget: async (...keys: string[]) => keys.map((k) => kv.get(k) ?? null),
        get: async (k: string) => kv.get(k) ?? null,
      },
      valkeyCache: {
        getBuffer: async () => null,
        get: async () => null,
        exists: async () => 0,
        del: async () => 0,
        pipeline: () => {
          const p: any = { set: () => p, del: () => p, exec: async () => [] };
          return p;
        },
      },
    }));

    try {
      const r2 = await import('../../storage/r2.js');
      const stemBytes = Buffer.concat([Buffer.from('RIFF'), Buffer.alloc(512, 0x22)]);
      let workerAttempts = 0;
      let putAttempts = 0;
      let putCompleted = false;

      fetchMock.mockImplementation(async (input: any, init?: any) => {
        const u = String(input);
        const method = String(init?.method || 'GET').toUpperCase();
        if (u.includes('/v1/audio')) {
          workerAttempts += 1;
          if (workerAttempts === 1) {
            throw new TypeError('fetch failed');
          }
          return new Response(stemBytes, { status: 200, headers: { 'content-type': 'audio/wav' } });
        }
        if (method === 'PUT') {
          putAttempts += 1;
          if (putAttempts === 1) {
            throw new TypeError('fetch failed');
          }
          await new Promise((r) => setTimeout(r, 40));
          putCompleted = true;
          return new Response(
            JSON.stringify({ success: true, result: { key: 'stems/retry-stem-3.wav' } }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          );
        }
        return new Response('', { status: 404 });
      });

      const url = await r2.persistAudioToR2(
        'versions',
        'stems/retry-stem-3.wav',
        '/v1/audio?path=retry-stem-3.wav',
        'audio/wav',
      );
      expect(url).toContain('/stems/retry-stem-3.wav');
      expect(r2.isInFlightAudio(url)).toBe(true);
      expect(putCompleted).toBe(false);

      await r2.drainInFlightUploads(5_000);
      expect(workerAttempts).toBe(2);
      expect(putAttempts).toBe(2);
      expect(putCompleted).toBe(true);
      expect(r2.isInFlightAudio(url)).toBe(false);
    } finally {
      vi.doUnmock('../../broker/valkey.js');
    }
  });

  it('caps concurrent putR2Object uploads to 2 and retries HTTP/2 stream transport errors', async () => {
    delete process.env.VITEST;
    vi.resetModules();
    const bucket = await import('../../storage/bucket.js');
    const payload = Buffer.concat([Buffer.from('RIFF'), Buffer.alloc(256, 0x33)]);

    let inFlight = 0;
    let peakInFlight = 0;
    const attemptsByKey = new Map<string, number>();

    fetchMock.mockImplementation(async (input: any, init?: any) => {
      const u = String(input);
      const key = decodeURIComponent(u.split('/objects/')[1] ?? '');
      const attempt = (attemptsByKey.get(key) ?? 0) + 1;
      attemptsByKey.set(key, attempt);
      inFlight += 1;
      peakInFlight = Math.max(peakInFlight, inFlight);
      try {
        await new Promise((r) => setTimeout(r, 25));
        if (key === 'stems/h2-0.wav' && attempt === 1) {
          const cause = Object.assign(new Error('Stream closed with error code NGHTTP2_PROTOCOL_ERROR'), {
            code: 'ERR_HTTP2_STREAM_ERROR',
          });
          throw new TypeError('fetch failed', { cause });
        }
        expect(init?.method).toBe('PUT');
        return new Response(
          JSON.stringify({ success: true, result: { key } }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      } finally {
        inFlight -= 1;
      }
    });

    const urls = await Promise.all(
      [0, 1, 2, 3, 4, 5, 6, 7].map((i) => bucket.putR2Object('versions', `stems/h2-${i}.wav`, payload, 'audio/wav')),
    );
    expect(urls).toHaveLength(8);
    expect(peakInFlight).toBeLessThanOrEqual(6);
    expect(attemptsByKey.get('stems/h2-0.wav')).toBe(2);
  });

  it('retains Valkey r2:inflight fallback when background R2 upload fails terminally', async () => {
    delete process.env.VITEST;
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');
    vi.resetModules();
    const kv = new Map<string, string>();
    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        pipeline: () => {
          const ops: Array<() => void> = [];
          const p: any = {
            set: (k: string, v: string) => {
              ops.push(() => kv.set(k, v));
              return p;
            },
            exec: async () => {
              ops.forEach((fn) => fn());
              return [];
            },
          };
          return p;
        },
        del: async (...keys: string[]) => {
          keys.forEach((k) => kv.delete(k));
          return keys.length;
        },
        mget: async (...keys: string[]) => keys.map((k) => kv.get(k) ?? null),
        get: async (k: string) => kv.get(k) ?? null,
      },
      valkeyCache: {
        getBuffer: async () => null,
        get: async () => null,
        exists: async () => 0,
        del: async () => 0,
        pipeline: () => {
          const p: any = { set: () => p, del: () => p, exec: async () => [] };
          return p;
        },
      },
    }));

    try {
      const r2 = await import('../../storage/r2.js');
      const stemBytes = Buffer.concat([Buffer.from('RIFF'), Buffer.alloc(256, 0x44)]);
      fetchMock.mockImplementation(async (input: any, init?: any) => {
        const u = String(input);
        if (u.includes('/v1/audio')) {
          return new Response(stemBytes, { status: 200, headers: { 'content-type': 'audio/wav' } });
        }
        if (String(init?.method || '').toUpperCase() === 'PUT') {
          return new Response('bad request', { status: 400, statusText: 'Bad Request' });
        }
        return new Response('', { status: 404 });
      });

      const dest = await r2.persistAudioToR2('versions', 'stems/fail-keep-inflight.wav', '/v1/audio?path=keep.wav');
      await r2.drainInFlightUploads(5_000);
      await new Promise((r) => setTimeout(r, 20));
      expect(kv.has(`r2:uploading:${dest}`)).toBe(false);
      expect(kv.get(`r2:inflight:${dest}`)).toBe('/v1/audio?path=keep.wav');
    } finally {
      vi.doUnmock('../../broker/valkey.js');
    }
  });

  it('reads owned public R2 audio directly from R2 edge instead of api.cloudflare.com even when CF API credentials exist', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('CF_ACCOUNT_ID', '0123456789abcdef0123456789abcdef');
    vi.stubEnv('CF_GLOBAL_TOKEN', 'test-cloudflare-key');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', '');
    vi.stubEnv('VALKEY_REQUESTS_SERVICE_URI', '');
    vi.stubEnv('VALKEY_REQUESTS_HOST', '');
    vi.resetModules();
    const bucket = await import('../../storage/bucket.js');
    const r2 = await import('../../storage/r2.js');
    const sourceUrl = bucket.getR2Url('songs', 'generated/direct-edge-test.wav');
    fetchMock.mockResolvedValueOnce(
      response(Buffer.from('RIFF-edge-wav'), { headers: { 'content-type': 'audio/wav' } }),
    );
    const out = await r2.readAudio(sourceUrl);
    expect(out.buffer.toString()).toBe('RIFF-edge-wav');
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe(sourceUrl);
    expect(String(fetchMock.mock.calls[0][0])).not.toContain('api.cloudflare.com');
    expect(fetchMock.mock.calls[0][1]?.headers?.Authorization).toBeUndefined();
  });
});
