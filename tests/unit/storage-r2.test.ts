import { createHash } from 'node:crypto';
import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { response } from '../support/voice-storage-broker.js';

function createMinimalWav(frames = 4096, rate = 48000): Buffer {
  const dataSize = frames * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(rate, 24);
  buf.writeUInt32LE(rate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);
  for (let i = 0; i < frames; i++) {
    buf.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 440 * i) / rate) * 16000), 44 + i * 2);
  }
  return buf;
}

describe('Phase 1 & 2 media streaming, CORS direct stream, Range 8MB, and peak pre-warm', () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    vi.resetModules();
    vi.resetAllMocks();
    vi.stubEnv('CF_ACCOUNT_ID', '0123456789abcdef0123456789abcdef');
    vi.stubEnv('CF_GLOBAL_TOKEN', 'test-cf-token');
    vi.stubEnv('CF_API_TOKEN', 'test-cf-token');
    vi.stubEnv('ACESTEP_API_URL', 'http://worker.invalid:8001');
    vi.stubEnv('ACESTEP_API_KEY', 'test-worker-key');
    vi.stubEnv('API_BASE_URL', 'https://api.rawchunks.space');
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const res = await fetchMock(String(input), init);
      return res instanceof Response ? res.clone() : res;
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
    vi.doUnmock('../../broker/valkey.js');
    vi.doUnmock('../../broker/wip.js');
    vi.doUnmock('../../editing/codec.js');
    vi.restoreAllMocks();
  });

  it('[A1] serveMedia never blocks on local.bufferPromise while worker WAV download is in flight — immediately proxies Range to worker', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', '');
    vi.stubEnv('VALKEY_REQUESTS_SERVICE_URI', '');
    vi.stubEnv('VALKEY_REQUESTS_HOST', '');
    vi.doMock('../../editing/codec.js', async (orig) => ({
      ...(await orig<any>()),
      extractAudioPeaks: vi.fn(async () => ({ mins: [-0.2], maxs: [0.2], duration: 1 })),
    }));

    let resolveFullWorkerDownload!: (res: Response) => void;
    let resolveR2Put!: (res: Response) => void;
    const streamChunk = Buffer.from('RIFF-instant-head-bytes');

    fetchMock.mockImplementation((url: string, init?: RequestInit) => {
      const headers = (init?.headers ?? {}) as Record<string, string>;
      if (init?.method === 'PUT') {
        return new Promise<Response>((resolve) => {
          resolveR2Put = resolve;
        });
      }
      if (url.includes('/v1/audio') && headers.Range) {
        return Promise.resolve(
          new Response(streamChunk, {
            status: 206,
            headers: {
              'content-type': 'audio/wav',
              'content-range': 'bytes 0-8388607/33554432',
              'content-length': String(streamChunk.byteLength),
              'accept-ranges': 'bytes',
            },
          }),
        );
      }
      if (url.includes('/v1/audio')) {
        // Hold the full 33MB background download open so blocking on local.bufferPromise would hang forever!
        return new Promise<Response>((resolve) => {
          resolveFullWorkerDownload = resolve;
        });
      }
      return Promise.reject(new Error(`Unexpected fetch: ${url}`));
    });

    const r2 = await import('../../storage/r2.js');
    const identity = '1'.repeat(64);
    const destination = await r2.persistAudioToR2('songs', `generated/${identity}/1.wav`, '/v1/audio?path=fresh-gen.wav');
    expect(r2.isInFlightAudio(destination)).toBe(true);

    const server = Fastify({ logger: false });
    server.get('/audio/*', (req, reply) => r2.serveMedia(req, reply, destination, 'audio/wav'));

    const res = await server.inject({
      method: 'GET',
      url: `/audio/${identity}/1.wav`,
      headers: { range: 'bytes=0-' },
    });

    expect(res.statusCode).toBe(206);
    expect(res.headers['content-range']).toBe('bytes 0-8388607/33554432');
    expect(res.rawPayload.toString()).toBe('RIFF-instant-head-bytes');
    expect(fetchMock).toHaveBeenCalledWith(
      'http://worker.invalid:8001/v1/audio?path=fresh-gen.wav',
      expect.objectContaining({
        headers: expect.objectContaining({
          Authorization: 'Bearer test-worker-key',
          Range: 'bytes=0-8388607',
        }),
      }),
    );

    // Cleanly settle background download + upload
    resolveFullWorkerDownload(
      new Response(createMinimalWav(1024), {
        status: 200,
        headers: { 'content-type': 'audio/wav' },
      }),
    );
    await vi.waitFor(() => {
      expect(typeof resolveR2Put).toBe('function');
    });
    resolveR2Put(response({ success: true, result: { key: `generated/${identity}/1.wav` } }));
    await r2.waitForInFlightAudio(destination);
    await server.close();
  });

  it('[A3] when proxyWorkerMedia fails while uploading is truthy, serveMedia falls through to Valkey blob / wait instead of emitting premature immutable 302', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');

    const bucket = await import('../../storage/bucket.js');
    const identity = '2'.repeat(64);
    const destination = bucket.getR2Url('songs', `generated/${identity}/1.wav`);
    const blobBytes = Buffer.from('RIFF-valkey-l2-staged-audio');
    let uploadingFlag: string | null = '1';

    const wipsMget = vi.fn(async () => ['/v1/audio?path=evicted.wav', uploadingFlag]);
    const wipsExists = vi.fn(async () => (uploadingFlag ? 1 : 0));
    const cacheGetBuffer = vi.fn(async () => blobBytes);
    const cacheGet = vi.fn(async () => 'audio/wav');
    const cacheExists = vi.fn(async () => 0);

    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: { mget: wipsMget, exists: wipsExists, get: vi.fn(async () => null) },
      valkeyCache: { getBuffer: cacheGetBuffer, get: cacheGet, exists: cacheExists },
    }));

    vi.resetModules();
    const r2 = await import('../../storage/r2.js');

    // Worker returns 404 while uploading is STILL '1'
    fetchMock.mockResolvedValueOnce(new Response('not found', { status: 404 }));

    const server = Fastify({ logger: false });
    server.get('/audio/*', (req, reply) => r2.serveMedia(req, reply, destination, 'audio/wav'));

    const fromBlob = await server.inject({
      method: 'GET',
      url: `/audio/${identity}/1.wav`,
      headers: { range: 'bytes=0-' },
    });
    expect(fromBlob.statusCode).toBe(206);
    expect(fromBlob.headers['cache-control']).toBe('private, max-age=300');
    expect(fromBlob.rawPayload.toString()).toBe('RIFF-valkey-l2-staged-audio');
    expect(cacheGetBuffer).toHaveBeenCalledTimes(1);

    // Case 2: No Valkey blob AND uploading clears after 1 poll -> waits, then redirects cleanly once uploaded
    cacheGetBuffer.mockResolvedValue(null);
    const dest2 = bucket.getR2Url('songs', `generated/${'3'.repeat(64)}/1.wav`);
    wipsMget.mockResolvedValueOnce(['/v1/audio?path=evicted-2.wav', '1']);
    wipsExists.mockResolvedValueOnce(0);
    fetchMock.mockResolvedValueOnce(new Response('not found', { status: 404 }));

    const server2 = Fastify({ logger: false });
    server2.get('/audio/*', (req, reply) => r2.serveMedia(req, reply, dest2, 'audio/wav'));
    const waited = await server2.inject({ method: 'GET', url: `/audio/${'3'.repeat(64)}/1.wav` });
    expect(waited.statusCode).toBe(302);
    expect(waited.headers.location).toBe(dest2);
    expect(wipsExists).toHaveBeenCalled();

    await Promise.all([server.close(), server2.close()]);
  });

  it('[B1] authenticated serveMedia streams finished R2 object directly (206/200 + credentialed CORS, ZERO 302) while unauthenticated public audio still 302s', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');

    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: { mget: vi.fn(async () => [null, null]), exists: vi.fn(async () => 0) },
      valkeyCache: { getBuffer: vi.fn(async () => null), get: vi.fn(async () => null), exists: vi.fn(async () => 0) },
    }));

    vi.resetModules();
    const bucket = await import('../../storage/bucket.js');
    const r2 = await import('../../storage/r2.js');

    const stemDest = bucket.getR2Url('versions', 'stems/sep-abc-0.flac');
    const genDest = bucket.getR2Url('songs', `generated/${'4'.repeat(64)}/1.wav`);
    const flacSlice = Buffer.from('fLaC-streamed-direct-stem');

    fetchMock
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ success: true, result: { id: 'tok-id-b1' } }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      )
      .mockResolvedValueOnce(
        new Response(flacSlice, {
          status: 206,
          headers: {
            'content-type': 'audio/flac',
            'content-range': 'bytes 0-24/1024000',
            'content-length': String(flacSlice.byteLength),
            'accept-ranges': 'bytes',
            etag: '"r2-stem-etag"',
          },
        }),
      );

    const server = Fastify({ logger: false });
    server.get('/api/editing/audio/*', (req, reply) => r2.serveMedia(req, reply, stemDest, 'audio/flac'));
    server.get('/api/generation/audio/*', (req, reply) => r2.serveMedia(req, reply, genDest, 'audio/wav'));

    // Authenticated request (cookie + x-session-user-address + Origin) -> direct 206 stream, NO 302!
    const authRes = await server.inject({
      method: 'GET',
      url: '/api/editing/audio/stems/sep-abc-0.flac?songId=song-1',
      headers: {
        origin: 'https://rawchunks.space',
        cookie: 'rc_session=signed-cookie',
        'x-session-user-address': '0x1111111111111111111111111111111111111111',
        range: 'bytes=0-',
      },
    });
    expect(authRes.statusCode).toBe(206);
    expect(authRes.headers.location).toBeUndefined();
    expect(authRes.headers['access-control-allow-origin']).toBe('https://rawchunks.space');
    expect(authRes.headers['access-control-allow-credentials']).toBe('true');
    expect(authRes.headers['accept-ranges']).toBe('bytes');
    expect(authRes.headers['content-range']).toBe('bytes 0-24/1024000');
    expect(authRes.headers['content-length']).toBe(String(flacSlice.byteLength));
    expect(authRes.headers.etag).toBe('"r2-stem-etag"');
    expect(authRes.headers['cache-control']).toBe('private, max-age=300');
    expect(authRes.rawPayload.toString()).toBe('fLaC-streamed-direct-stem');
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringMatching(/^https:\/\/0123456789abcdef0123456789abcdef\.r2\.cloudflarestorage\.com\/versions\/stems\/sep-abc-0\.flac\?.*X-Amz-Signature=/),
      expect.objectContaining({
        method: 'GET',
        headers: expect.objectContaining({ Range: 'bytes=0-8388607' }),
      }),
    );

    // Unauthenticated public <audio> request -> preserves 302 redirect with immutable Cache-Control
    const pubRes = await server.inject({
      method: 'GET',
      url: `/api/generation/audio/${'4'.repeat(64)}/1.wav`,
    });
    expect(pubRes.statusCode).toBe(302);
    expect(pubRes.headers.location).toBe(genDest);
    expect(pubRes.headers['cache-control']).toBe(r2.IMMUTABLE_CACHE_CONTROL);

    await server.close();
  });

  it('caps open serveBuffer Range at 8 MiB, sets private max-age=300 + ETag/304, and deduplicates cacheWavPeaks to a single Valkey write via extractAudioPeaks', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');

    const setCachedPeaksMock = vi.fn(async () => undefined);
    const extractAudioPeaksMock = vi.fn(async () => ({ mins: [-0.3], maxs: [0.3], duration: 1 }));
    const makePipe = () => {
      const pipe: any = {
        set: () => pipe,
        del: () => pipe,
        exec: async () => [],
      };
      return pipe;
    };

    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        pipeline: makePipe,
        mget: vi.fn(async () => [null, null]),
        del: vi.fn(async () => 1),
        exists: vi.fn(async () => 0),
      },
      valkeyCache: {
        pipeline: makePipe,
        set: vi.fn(async () => 'OK'),
        del: vi.fn(async () => 1),
        getBuffer: vi.fn(async () => null),
        get: vi.fn(async () => null),
        exists: vi.fn(async () => 0),
      },
    }));
    vi.doMock('../../broker/wip.js', () => ({
      setCachedPeaks: setCachedPeaksMock,
    }));
    vi.doMock('../../editing/codec.js', async (orig) => ({
      ...(await orig<any>()),
      extractAudioPeaks: extractAudioPeaksMock,
    }));

    vi.resetModules();
    const r2 = await import('../../storage/r2.js');

    let finishPut!: (res: Response) => void;
    fetchMock.mockImplementation(() => new Promise<Response>((resolve) => { finishPut = resolve; }));

    const wav10Mb = createMinimalWav(5 * 1024 * 1024); // ~10 MiB WAV
    const identity = '5'.repeat(64);
    const destination = await r2.stageToR2('songs', `generated/${identity}/1.wav`, wav10Mb, 'audio/wav');

    const server = Fastify({ logger: false });
    server.get('/audio/*', (req, reply) => r2.serveMedia(req, reply, destination, 'audio/wav'));

    const openRange = await server.inject({
      method: 'GET',
      url: `/audio/${identity}/1.wav`,
      headers: { range: 'bytes=0-' },
    });
    expect(openRange.statusCode).toBe(206);
    expect(openRange.headers['content-range']).toBe(`bytes 0-8388607/${wav10Mb.byteLength}`);
    expect(openRange.headers['content-length']).toBe('8388608');
    expect(openRange.headers['cache-control']).toBe('private, max-age=300');
    const etag = String(openRange.headers.etag || '');
    expect(etag.startsWith('"')).toBe(true);

    const notModified = await server.inject({
      method: 'GET',
      url: `/audio/${identity}/1.wav`,
      headers: { 'if-none-match': etag },
    });
    expect(notModified.statusCode).toBe(304);

    await vi.waitFor(() => {
      expect(extractAudioPeaksMock).toHaveBeenCalledTimes(1);
      expect(setCachedPeaksMock).toHaveBeenCalledTimes(1);
    });
    expect(setCachedPeaksMock).toHaveBeenCalledWith(destination, { mins: [-0.3], maxs: [0.3], duration: 1 }, 512);

    finishPut(response({ success: true, result: { key: `generated/${identity}/1.wav` } }));
    await r2.waitForInFlightAudio(destination);
    await server.close();
  });

  it('[B5] presentAudio/presentItem appends ?songId=... only for in-flight proxy URLs and attaches cached peaks cleanly', async () => {
    const bucket = await import('../../storage/bucket.js');
    const audio = await import('../../editing/audio.js');
    const stems = await import('../../editing/stems.js');

    const stemUrl = bucket.getR2Url('versions', 'stems/sep-1-0.flac');
    const peaks = { mins: [-0.5, -0.2], maxs: [0.5, 0.2], duration: 30 };
    audio.setInMemoryPeaks(stemUrl, peaks, 512);

    const inFlight = new Set<string>([stemUrl]);
    const presentedInFlight = stems.presentItem({ id: 'stm-1', song_id: 'sng-42', url: stemUrl }, inFlight);
    expect(presentedInFlight.url).toBe('https://api.rawchunks.space/api/editing/audio/stems/sep-1-0.flac?songId=sng-42');
    expect(presentedInFlight.peaks).toEqual(peaks);

    // Once settled (not in-flight), URL stays direct canonical R2 URL with NO ?songId= query param
    const presentedSettled = stems.presentItem({ id: 'stm-1', song_id: 'sng-42', url: stemUrl }, new Set());
    expect(presentedSettled.url).toBe(stemUrl);
    expect(presentedSettled.peaks).toEqual(peaks);
  });

  it('[A4] generation service stores canonical R2 URLs in ctx.result and dynamically resolves playableUrls on reads', async () => {
    vi.resetModules();
    const bucket = await import('../../storage/bucket.js');
    const canonical = bucket.getR2Url('songs', `generated/${'9'.repeat(64)}/1.wav`);
    const inFlightSet = new Set<string>([canonical]);
    const savedContexts = new Map<string, any>();
    savedContexts.set('gen-task-1', {
      kind: 'generate',
      songId: 'sng-gen-1',
      songs: [{ id: 'sng-gen-1', variation: 1, title: 'Fresh' }],
      prompt: 'test',
      lyrics: '',
      model: 'acestep-v15-xl-turbo',
      creator: '0x1111111111111111111111111111111111111111',
    });

    vi.doMock('../../broker/valkey.js', () => ({
      getTaskContext: vi.fn(async (id: string) => savedContexts.get(id) ?? null),
      setTaskContext: vi.fn(async (id: string, ctx: any) => {
        savedContexts.set(id, structuredClone(ctx));
      }),
      withJobLock: vi.fn(async (_id: string, fn: (lease: any) => Promise<any>) => {
        const lease = Object.assign(async () => undefined, {
          save: async (id: string, ctx: any) => {
            savedContexts.set(id, structuredClone(ctx));
          },
        });
        return fn(lease);
      }),
    }));
    vi.doMock('../../broker/queues.js', () => ({ enqueueSnippet: vi.fn(async () => undefined) }));
    vi.doMock('../../broker/payment.js', () => ({ settleTaskPayment: vi.fn(async () => undefined) }));
    vi.doMock('../../scribe/queue.js', () => ({ scribeQueue: { enqueue: vi.fn(async () => undefined) } }));
    vi.doMock('../../generation/client.js', async (orig) => ({
      ...(await orig<any>()),
      client: {
        queryResult: vi.fn(async () => ({
          results: {
            'gen-task-1': {
              task_id: 'gen-task-1',
              status: 'ready',
              audio_urls: ['/v1/audio?path=gen1.wav'],
              metas: [{ duration: 42 }],
            },
          },
        })),
      },
    }));
    vi.doMock('../../databases/songs.js', () => ({
      createSong: vi.fn(),
      finalizeSong: vi.fn(async () => undefined),
      getSongById: vi.fn(async () => ({
        id: 'sng-gen-1',
        title: 'Fresh',
        creator: '0x1111111111111111111111111111111111111111',
        duration: 42,
        tags: [],
      })),
      countUntitledSongsByCreator: vi.fn(async () => 0),
    }));
    vi.doMock('../../databases/albums.js', () => ({
      addSongToAlbum: vi.fn(),
      getAlbumById: vi.fn(),
    }));
    vi.doMock('../../storage/r2.js', async (orig) => {
      const actual = await orig<any>();
      return {
        ...actual,
        persistAudioToR2: vi.fn(async () => canonical),
        isInFlightAudio: vi.fn((u: string) => inFlightSet.has(u)),
        filterInFlightUrls: vi.fn(async (urls: Iterable<string | null | undefined>) => {
          const active = new Set<string>();
          for (const u of urls) {
            if (typeof u === 'string' && inFlightSet.has(u)) active.add(u);
          }
          return active;
        }),
      };
    });

    try {
      const { Service } = await import('../../generation/service.js');
      const svc = new Service();

      // First completion while upload is still in flight -> returns /api/generation/audio/... proxy URL
      const first = await svc.checkStatusAndFinalize('gen-task-1', 'sng-gen-1');
      expect(first.primaryUrl).toBe(`https://api.rawchunks.space/api/generation/audio/${'9'.repeat(64)}/1.wav`);
      expect(first.songs[0].url).toBe(`https://api.rawchunks.space/api/generation/audio/${'9'.repeat(64)}/1.wav`);

      // Persisted ctx.result MUST hold canonical R2 URL (never frozen on proxy URL!)
      const persisted = savedContexts.get('gen-task-1')?.result;
      expect(persisted.primaryUrl).toBe(canonical);
      expect(persisted.audioUrls).toEqual([canonical]);
      expect(persisted.songs[0].url).toBe(canonical);

      // Once upload settles, subsequent poll dynamically returns canonical R2 URL!
      inFlightSet.clear();
      const second = await svc.checkStatusAndFinalize('gen-task-1', 'sng-gen-1');
      expect(second.primaryUrl).toBe(canonical);
      expect(second.audioUrls).toEqual([canonical]);
      expect(second.songs[0].url).toBe(canonical);
    } finally {
      vi.doUnmock('../../broker/queues.js');
      vi.doUnmock('../../broker/payment.js');
      vi.doUnmock('../../scribe/queue.js');
      vi.doUnmock('../../generation/client.js');
      vi.doUnmock('../../databases/songs.js');
      vi.doUnmock('../../databases/albums.js');
      vi.doUnmock('../../storage/r2.js');
    }
  });

  it('computes R2-compatible MD5 ETag, honors RFC 9110 If-Range, and returns 503 Retry-After instead of 302 when peer upload never settles', async () => {
    vi.stubEnv('VITEST', '');
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://mock.valkey:6379');

    const makePipe = () => {
      const pipe: any = { set: () => pipe, del: () => pipe, exec: async () => [] };
      return pipe;
    };

    const wipsMget = vi.fn(async () => [null, '1']);
    const wipsExists = vi.fn(async () => 1);
    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        pipeline: makePipe,
        mget: wipsMget,
        del: vi.fn(async () => 1),
        exists: wipsExists,
      },
      valkeyCache: {
        pipeline: makePipe,
        set: vi.fn(async () => 'OK'),
        del: vi.fn(async () => 1),
        getBuffer: vi.fn(async () => null),
        get: vi.fn(async () => null),
        exists: vi.fn(async () => 0),
      },
    }));
    vi.doMock('../../editing/codec.js', async (orig) => ({
      ...(await orig<any>()),
      extractAudioPeaks: vi.fn(async () => ({ mins: [-0.2], maxs: [0.2], duration: 1 })),
    }));

    vi.resetModules();
    const bucket = await import('../../storage/bucket.js');
    const r2 = await import('../../storage/r2.js');

    let finishPut!: (res: Response) => void;
    fetchMock.mockImplementation(() => new Promise<Response>((resolve) => { finishPut = resolve; }));

    const wav = createMinimalWav(8192);
    const expectedMd5Etag = `"${createHash('md5').update(wav).digest('hex')}"`;
    const identity = '6'.repeat(64);
    const destination = await r2.stageToR2('songs', `generated/${identity}/1.wav`, wav, 'audio/wav');

    const server = Fastify({ logger: false });
    server.get('/audio/*', (req, reply) => r2.serveMedia(req, reply, destination, 'audio/wav'));

    // Matching If-Range -> 206 with exact R2 MD5 ETag
    const okRange = await server.inject({
      method: 'GET',
      url: `/audio/${identity}/1.wav`,
      headers: { range: 'bytes=0-1023', 'if-range': expectedMd5Etag },
    });
    expect(okRange.statusCode).toBe(206);
    expect(okRange.headers.etag).toBe(expectedMd5Etag);
    expect(okRange.headers['content-range']).toBe(`bytes 0-1023/${wav.byteLength}`);

    // Mismatched If-Range -> 200 full body per RFC 9110 §13.1.5
    const staleRange = await server.inject({
      method: 'GET',
      url: `/audio/${identity}/1.wav`,
      headers: { range: 'bytes=0-1023', 'if-range': '"00000000000000000000000000000000"' },
    });
    expect(staleRange.statusCode).toBe(200);
    expect(staleRange.headers.etag).toBe(expectedMd5Etag);
    expect(staleRange.rawPayload.byteLength).toBe(wav.byteLength);

    finishPut(response({ success: true, result: { key: `generated/${identity}/1.wav` } }));
    await r2.waitForInFlightAudio(destination);

    // Peer upload still active after wait timeout -> 503 Retry-After: 1 (NEVER 302 to 404 R2!)
    vi.useFakeTimers();
    const uncachedDest = bucket.getR2Url('songs', `generated/${'7'.repeat(64)}/1.wav`);
    const server2 = Fastify({ logger: false });
    server2.get('/audio/*', (req, reply) => r2.serveMedia(req, reply, uncachedDest, 'audio/wav'));

    const pendingReq = server2.inject({ method: 'GET', url: `/audio/${'7'.repeat(64)}/1.wav` });
    await vi.advanceTimersByTimeAsync(35_000);
    const busyRes = await pendingReq;
    vi.useRealTimers();

    expect(busyRes.statusCode).toBe(503);
    expect(busyRes.headers['retry-after']).toBe('1');
    expect(busyRes.headers['cache-control']).toBe('no-store');
    expect(busyRes.headers.location).toBeUndefined();

    await Promise.all([server.close(), server2.close()]);
  });

  it('readAudio fetches cross-pod internal /internal/media URLs with bearer token instead of failing with unsupported source URL', async () => {
    vi.stubEnv('VALKEY_WIPS_SERVICE_URI', 'redis://valkey.internal:6379');
    vi.stubEnv('ACESTEP_API_KEY', 'test-acestep-secret');

    const wav = createMinimalWav(4096);
    const identity = '5'.repeat(64);
    vi.resetModules();
    const bucket = await import('../../storage/bucket.js');
    const destination = bucket.getR2Url('songs', `generated/${identity}/1.wav`);
    const peerUrl = `http://10.56.0.20:3005/internal/media?u=${encodeURIComponent(destination)}`;

    vi.doMock('../../broker/valkey.js', () => ({
      valkeyWips: {
        mget: vi.fn(async () => [peerUrl, '1']),
        get: vi.fn(async () => null),
        getBuffer: vi.fn(async () => null),
        exists: vi.fn(async () => 0),
      },
    }));

    vi.resetModules();
    const r2 = await import('../../storage/r2.js');

    fetchMock.mockImplementation(async (input: any, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.url;
      expect(url).toBe(peerUrl);
      const headers = new Headers(init?.headers);
      expect(headers.get('authorization')).toMatch(/^Bearer [0-9a-f]{64}$/);
      return new Response(new Uint8Array(wav), {
        status: 200,
        headers: { 'content-type': 'audio/wav' },
      });
    });

    const result = await r2.readAudio(destination, 'audio/wav');
    expect(result.contentType).toBe('audio/wav');
    expect(Buffer.compare(result.buffer, wav)).toBe(0);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
