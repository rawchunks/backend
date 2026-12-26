import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('dotenv', () => ({ config: vi.fn() }));
import { Client, client, cleanAudioPath } from '../../generation/client.js';

const reply = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status });
let fetchMock: ReturnType<typeof vi.fn>;
let api: Client;
beforeEach(() => {
  fetchMock = vi.fn();
  vi.stubGlobal('fetch', fetchMock);
  api = new Client('http://worker.test:8001/', 'test-key');
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe('generation Client: audio path decoding', () => {
  it.each([
    [undefined, undefined], ['', undefined],
    ['output/song.wav', 'output/song.wav'],
    ['/app/ACE-Step-1.5/output/song.wav', 'output/song.wav'],
    ['https://media.test/song.wav', 'https://media.test/song.wav'],
    ['/v1/audio?path=%2Fapp%2FACE-Step-1.5%2Foutput%2Fsong.wav', 'output/song.wav'],
    ['/v1/audio?path=%2Fv1%2Faudio%3Fpath%3Doutput%252Fsong.wav', 'output/song.wav'],
    ['/v1/audio?path=%ZZ', '/v1/audio?path=%ZZ'],
  ])('decodes %j into %j without contacting the worker', (input, expected) => {
    expect(cleanAudioPath(input)).toBe(expected);
    expect(fetchMock).not.toHaveBeenCalled();
  });
  it('exports a singleton client instance', () => expect(client).toBeInstanceOf(Client));
});

describe('generation Client: connected transport and release contracts', () => {
  it('normalizes the trailing slash and authenticates health checks', async () => {
    fetchMock.mockResolvedValue(reply({ status: 'healthy', gpu_memory: '20GB' }));
    expect(await api.health()).toEqual({ status: 'healthy', gpu_memory: '20GB' });
    expect(fetchMock).toHaveBeenCalledWith('http://worker.test:8001/health', {
      signal: expect.any(AbortSignal),
      headers: { Authorization: 'Bearer test-key', 'Content-Type': 'application/json' },
    });
  });
  it.each([undefined, ''])('rejects missing model %j before dispatch', async (model) => {
    await expect(api.releaseTask({ model })).rejects.toThrow('Model specification is required');
    expect(fetchMock).not.toHaveBeenCalled();
  });
  it.each([
    [{ model: 'acestep-v15-xl-base' }, 'text2music'],
    [{ model: 'acestep-v15-xl-base', task: 'cover' }, 'cover'],
    [{ model: 'acestep-v15-xl-base', task: 'cover', task_type: 'repaint' }, 'repaint'],
  ])('keeps task and task_type consistent with precedence', async (payload, task) => {
    fetchMock.mockResolvedValue(reply({ data: { task_id: 'task-1' } }));
    await api.releaseTask(payload as any);
    const [url, request] = fetchMock.mock.calls[0];
    expect(url).toBe('http://worker.test:8001/release_task');
    expect(request.method).toBe('POST');
    expect(JSON.parse(request.body)).toMatchObject({ task, task_type: task, model: payload.model });
  });
  it('forwards optional numerical, editing and reference parameters on xl-sft without mutating its input, and blocks reference_audio_path on xl-turbo', async () => {
    fetchMock.mockResolvedValue(reply({ task_id: 'task-1' }));
    const payload = Object.freeze({
      model: 'acestep-v15-xl-sft', prompt: 'drums', lyrics: '[Instrumental]', instrumental: true,
      src_audio_path: '/v1/audio?path=%2Fapp%2FACE-Step-1.5%2Fs.wav',
      reference_audio_path: '/v1/audio?path=r.wav', skip_watermark: true,
      seed: 0, guidance_scale: 7, inference_steps: 50, batch_size: 1,
      audio_duration: 5, repainting_start: 0, repainting_end: 5, repaint_strength: 0,
      track_classes: ['drums'], vocal_language: 'it',
    });
    await api.releaseTask(payload);
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      ...payload, src_audio_path: 's.wav', reference_audio_path: 'r.wav', task: 'text2music', task_type: 'text2music',
    });
    expect(payload.src_audio_path).toContain('/v1/audio?path=');
    await expect(
      api.releaseTask({ model: 'acestep-v15-xl-turbo', reference_audio_path: 'r.wav' }),
    ).rejects.toMatchObject({ statusCode: 400 });
  });
  it('sends a stable worker admission key', async () => {
    fetchMock.mockResolvedValue(reply({ task_id: 'request-1' }));
    await api.releaseTask({ model: 'acestep-v15-xl-turbo' }, { idempotencyKey: 'request-1' });
    expect(fetchMock.mock.calls[0][1].headers['Idempotency-Key']).toBe('request-1');
  });
  it.each(['other-task', undefined])('rejects a release receipt with task ID %j when an admission key is supplied', async (task_id) => {
    fetchMock.mockResolvedValue(reply({ task_id, status: 'pending' }));
    await expect(api.releaseTask({ model: 'acestep-v15-xl-turbo' }, { idempotencyKey: 'request-1' })).rejects.toMatchObject({ statusCode: 502 });
  });
  it.each([
    [{ data: { task_id: 'task-a', status: 'processing', message: 'queued' } }, { task_id: 'task-a', status: 'processing', message: 'queued' }],
    [{ id: 'task-b' }, { task_id: 'task-b', status: 'pending', message: undefined }],
    [{ data: { id: 'task-c' }, error: 'worker warning' }, { task_id: 'task-c', status: 'pending', message: 'worker warning' }],
  ])('accepts wrapped and bare release envelopes', async (response, expected) => {
    fetchMock.mockResolvedValue(reply(response));
    expect(await api.releaseTask({ model: 'acestep-v15-xl-turbo' })).toEqual(expected);
  });
});

describe('generation Client: query envelopes, states and media metadata', () => {
  const item = { task_id: 'task-1', status: 'ready', result: [{ file: 'output/song.wav', metas: { duration: 10, bpm: 120 } }] };
  it.each([
    ['wrapped array', { data: [item] }], ['results dictionary', { results: { 'task-1': item } }],
    ['bare array', [item]], ['bare dictionary', { 'task-1': item }], ['wrapped dictionary', { data: { 'task-1': item } }],
  ])('reads %s query response', async (_label, envelope) => {
    fetchMock.mockResolvedValue(reply(envelope));
    const result = await api.queryResult(['task-1', 'task-2']);
    expect(result.results['task-1']).toMatchObject({
      task_id: 'task-1', status: 'ready', progress: 100,
      audio_urls: ['/api/audio?path=output%2Fsong.wav'], metas: [{ duration: 10, bpm: 120 }]
    });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ task_id_list: ['task-1', 'task-2'], task_ids: ['task-1', 'task-2'] });
  });
  it.each([[1, 'ready'], ['succeeded', 'ready'], ['ready', 'ready'], [2, 'error'], ['failed', 'error'], ['error', 'error'], [0, 'pending'], ['pending', 'pending']])(
    'normalizes worker state %j to %s', async (status, expected) => {
      fetchMock.mockResolvedValue(reply({ data: [{ id: 'task-1', status, error: 'failure' }] }));
      expect((await api.queryResult(['task-1'])).results['task-1']).toMatchObject({ status: expected, error: 'failure' });
    });
  it('reads serialized JSON result lists and uses the last fractional progress entry', async () => {
    fetchMock.mockResolvedValue(reply({
      data: [{
        task_id: 'task-1', status: 0, result: JSON.stringify([
          { file: '/v1/audio?path=%2Fv1%2Faudio%3Fpath%3Doutput%252Fa.wav', progress: .124 },
          { file: 'https://media.test/b.wav', metas: { duration: 10 }, progress: .567, error: 'partial warning' },
          null,
        ])
      }]
    }));
    expect((await api.queryResult(['task-1'])).results['task-1']).toEqual({
      task_id: 'task-1', status: 'pending', progress: 57,
      audio_urls: ['/api/audio?path=output%2Fa.wav', 'https://media.test/b.wav'], metas: [{ duration: 10 }], error: 'partial warning',
    });
  });
  it('keeps explicit outer errors ahead of nested errors and explicit nonzero progress', async () => {
    fetchMock.mockResolvedValue(reply([{ task_id: 'task-1', status: 'error', progress: 22, error: 'outer', result: [{ error: 'inner' }] }]));
    expect((await api.queryResult(['task-1'])).results['task-1']).toMatchObject({ error: 'outer', progress: 22 });
  });
  it.each(['not-json', undefined, []])('handles absent or undecodable result %j without throwing', async (result) => {
    fetchMock.mockResolvedValue(reply([{ task_id: 'task-1', status: 'pending', result }]));
    expect((await api.queryResult(['task-1'])).results['task-1']).toMatchObject({ status: 'pending', audio_urls: undefined });
  });
  it('keeps an undecodable wrapped media path without dropping its sibling', async () => {
    fetchMock.mockResolvedValue(reply([{ task_id: 'task-1', status: 'ready', result: [{ file: '/v1/audio?path=%ZZ' }, { file: 'valid.wav' }] }]));
    expect((await api.queryResult(['task-1'])).results['task-1'].audio_urls).toEqual(['/api/audio?path=%2Fv1%2Faudio%3Fpath%3D%25ZZ', '/api/audio?path=valid.wav']);
  });
  it.each([null, false, 42, 'invalid', []])('handles non-collection query data %j as no results', async (data) => {
    fetchMock.mockResolvedValue(reply({ data }));
    expect(await api.queryResult([])).toEqual({ results: {} });
  });
  it('skips null records and records lacking identifiers', async () => {
    fetchMock.mockResolvedValue(reply({ data: [null, {}, { status: 'ready' }, { id: 'valid', status: 'pending' }] }));
    expect(Object.keys((await api.queryResult(['valid'])).results)).toEqual(['valid']);
  });
});

describe('generation Client: separation, format and sample endpoints', () => {
  it.each([true, false])('reads %s wrapped separation response', async (wrapped) => {
    const data = { task_id: 'sep-1', status: 'ready', stems: { vocals: 'v.wav', drums: 'd.wav' }, audio_paths: ['v.wav', 'd.wav'] };
    fetchMock.mockResolvedValue(reply(wrapped ? { data } : data));
    expect(await api.separate({ src_audio_path: 's.wav', stem_type: 'vocals', wait: false })).toEqual(data);
    expect(fetchMock.mock.calls[0][0]).toBe('http://worker.test:8001/isolate');
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ src_audio_path: 's.wav', stem_type: 'vocals', wait: false });
  });
  it('sends a stable separation admission key', async () => {
    fetchMock.mockResolvedValue(reply({ task_id: 'request-1', status: 'ready', stems: { vocals: 'v.wav' } }));
    await api.separate({ src_audio_path: 'src.wav' }, { idempotencyKey: 'request-1' });
    expect(fetchMock.mock.calls[0][1].headers['Idempotency-Key']).toBe('request-1');
  });
  it.each(['other-task', undefined])('rejects a separation receipt with task ID %j when an admission key is supplied', async (task_id) => {
    fetchMock.mockResolvedValue(reply({ task_id, status: 'ready', stems: { vocals: 'v.wav' } }));
    await expect(api.separate({ src_audio_path: 'src.wav' }, { idempotencyKey: 'request-1' })).rejects.toMatchObject({ statusCode: 502 });
  });
  it.each([
    [{ data: { formatted_caption: 'clean', formatted_lyrics: 'words' } }, 'clean', 'words'],
    [{ caption: 'alias', lyrics: 'alias lyrics' }, 'alias', 'alias lyrics'],
    [{}, 'original', 'original lyrics'],
  ])('formats caption and lyrics with envelope and alias fallbacks', async (body, caption, lyrics) => {
    fetchMock.mockResolvedValue(reply(body));
    expect(await api.formatInput('original', 'original lyrics')).toEqual({ formatted_caption: caption, formatted_lyrics: lyrics });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ prompt: 'original', lyrics: 'original lyrics' });
  });
  it('defaults formatting lyrics to an empty string', async () => {
    fetchMock.mockResolvedValue(reply({}));
    expect((await api.formatInput('caption')).formatted_lyrics).toBe('');
  });
  it.each(['keyscale', 'key_scale'])('normalizes sample %s metadata and forwards language', async (key) => {
    fetchMock.mockResolvedValue(reply({ data: { caption: 'pop', lyrics: 'ciao', bpm: 120, [key]: 'C major', duration: 60 } }));
    expect(await api.createSample('pop', true, 'it')).toEqual({ caption: 'pop', lyrics: 'ciao', bpm: 120, key_scale: 'C major', duration: 60 });
    expect(fetchMock.mock.calls[0][0]).toBe('http://worker.test:8001/v1/create_sample');
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ query: 'pop', instrumental: true, vocal_language: 'it' });
  });
  it('omits absent vocal language and defaults instrumental false', async () => {
    fetchMock.mockResolvedValue(reply({}));
    expect(await api.createSample('query')).toMatchObject({ caption: '', lyrics: '' });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({ query: 'query', instrumental: false });
  });
});

describe('generation Client: failure propagation', () => {
  const calls: Array<[string, (client: Client) => Promise<unknown>]> = [
    ['health', c => c.health()], ['release', c => c.releaseTask({ model: 'acestep-v15-xl-turbo' })],
    ['query', c => c.queryResult(['t'])], ['separate', c => c.separate({ src_audio_path: 's.wav' })],
    ['format', c => c.formatInput('caption')],
    ['sample', c => c.createSample('query')],
  ];
  it.each(calls)('%s rejects non-success HTTP responses', async (_name, call) => {
    fetchMock.mockResolvedValue(new Response('worker unavailable', { status: 503 }));
    await expect(call(api)).rejects.toThrow('503');
  });
  it.each(calls)('%s propagates transport failure', async (_name, call) => {
    fetchMock.mockRejectedValue(new Error('connection reset'));
    await expect(call(api)).rejects.toThrow('connection reset');
  });
  it.each(calls)('%s rejects malformed successful JSON', async (_name, call) => {
    fetchMock.mockResolvedValue(new Response('{ malformed', { status: 200 }));
    await expect(call(api)).rejects.toMatchObject({ statusCode: 502 });
  });
});

describe('generation Client: HSVC voice swap and clean transport contracts', () => {
  it('calls POST /v1/voice/swap with normalized paths, model/index URLs, and 3D space options', async () => {
    fetchMock.mockResolvedValue(reply({
      data: {
        task_id: 'swap-1',
        status: 'ready',
        audio_url: 'https://r2.test/swapped.wav',
        vocal_url: 'https://r2.test/vocal.wav',
        stems: { master: 'https://r2.test/swapped.wav', vocals: 'https://r2.test/vocal.wav' },
        metas: { pitch_shift_st: -3, watermarked: true },
      },
    }));
    const res = await api.voiceSwap(
      {
        src_audio_path: '/v1/audio?path=mix.wav',
        model_url: 'https://r2.test/voices/va-1/model.pth',
        index_url: 'https://r2.test/voices/va-1/model.index',
        pitch: 'auto',
        resemblance: 0.75,
        blend: 0.9,
        keep_harmonies: true,
        space: 'wide',
        watermark_code: 41234,
      },
      { idempotencyKey: 'swap-1' },
    );
    expect(fetchMock.mock.calls[0][0]).toBe('http://worker.test:8001/v1/voice/swap');
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toMatchObject({
      src_audio_path: 'mix.wav',
      model_url: 'https://r2.test/voices/va-1/model.pth',
      index_url: 'https://r2.test/voices/va-1/model.index',
      pitch: 'auto',
      space: 'wide',
      watermark_code: 41234,
      wait: true,
    });
    expect(res).toMatchObject({
      task_id: 'swap-1',
      status: 'ready',
      audio_url: 'https://r2.test/swapped.wav',
      vocal_url: 'https://r2.test/vocal.wav',
    });
  });

  it('calls POST /v1/voice/clean and propagates worker errors', async () => {
    fetchMock.mockResolvedValueOnce(reply({
      data: { task_id: 'clean-1', status: 'ready', audio_url: 'https://r2.test/clean15.wav', metas: { median_f0_hz: 220 } },
    }));
    const res = await api.voiceClean({ src_audio_path: 'https://r2.test/raw.wav', isolate_lead: true, max_duration_sec: 15 });
    expect(fetchMock.mock.calls[0][0]).toBe('http://worker.test:8001/v1/voice/clean');
    expect(res).toMatchObject({ status: 'ready', audio_url: 'https://r2.test/clean15.wav', metas: { median_f0_hz: 220 } });

    fetchMock.mockResolvedValueOnce(reply({ data: { task_id: 'clean-2', status: 'error', error: 'bad audio' } }));
    await expect(api.voiceClean({ src_audio_path: 'https://r2.test/bad.wav' })).rejects.toThrow('bad audio');
  });

  it('preserves worker-returned part.prompt as meta.caption in queryResult', async () => {
    const part = [{ file: '/v1/audio?path=out.wav', status: 1, prompt: 'deep dub techno chords with dusty tape reverb', metas: { bpm: 122, keyscale: 'F minor' } }];
    fetchMock.mockResolvedValue(reply({ data: [{ task_id: 'task-cap', status: 1, result: JSON.stringify(part) }] }));
    const { results } = await api.queryResult(['task-cap'], 'acestep-v15-xl-sft');
    expect(results['task-cap'].metas?.[0]).toMatchObject({
      bpm: 122,
      keyscale: 'F minor',
      caption: 'deep dub techno chords with dusty tape reverb',
    });
  });

  it('propagates worker_loudness_matched through queryResult metas arrays and object metas', async () => {
    const part = [{ file: '/v1/audio?path=edit.wav', status: 1, metas: { duration: 42.5, worker_loudness_matched: true } }];
    fetchMock.mockResolvedValueOnce(reply({ data: [{ task_id: 'task-lm', status: 1, result: JSON.stringify(part) }] }));
    const { results } = await api.queryResult(['task-lm'], 'acestep-v15-xl-turbo');
    expect(results['task-lm'].metas?.[0]).toMatchObject({
      duration: 42.5,
      worker_loudness_matched: true,
    });

    fetchMock.mockResolvedValueOnce(reply({ data: [{ task_id: 'task-lm-obj', status: 'ready', audio_urls: ['out.wav'], metas: { worker_loudness_matched: true } }] }));
    const objRes = await api.queryResult(['task-lm-obj'], 'acestep-v15-xl-turbo');
    expect(objRes.results['task-lm-obj'].metas?.[0]).toMatchObject({ worker_loudness_matched: true });
  });

  it('P1-040-04: preserves upstream HTTP 503 status and caches /health models readiness for 15s', async () => {
    fetchMock.mockResolvedValueOnce(new Response('Clean-room weights missing', { status: 503 }));
    await expect(api.separate({ src_audio_path: 's.wav', model: '6stem' })).rejects.toMatchObject({
      statusCode: 503,
    });

    api.clearModelsReadinessCache();
    fetchMock.mockClear();
    fetchMock.mockResolvedValueOnce(
      reply({
        data: {
          status: 'healthy',
          models: {
            roformer: true,
            demucs: true,
            msst_6stem: false,
            msst_drumkit_5piece: false,
            msst_debleed: false,
            msst_dereverb: true,
          },
        },
      }),
    );

    expect(await api.isSeparatorModelReady('msst_6stem')).toBe(false);
    expect(await api.isSeparatorModelReady('msst_drumkit_5piece')).toBe(false);
    expect(await api.isSeparatorModelReady('msst_dereverb')).toBe(true);
    expect(await api.isSeparatorModelReady('unknown_key')).toBeNull();
    // Cached for 15s: only ONE /health fetch across 4 checks
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe('http://worker.test:8001/health');
  });

  it('handles voiceInstant { status: "running" } directly via POST /v1/wait with 0 /query_result polls', async () => {
    let queryCount = 0;
    let waitCount = 0;
    fetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith('/v1/voice/instant')) {
        return reply({ data: { task_id: 'inst-long-1', status: 'running' } });
      }
      if (url.endsWith('/v1/wait')) {
        waitCount += 1;
        return reply({
          data: {
            task_id: 'inst-long-1',
            status: 'succeeded',
            timed_out: false,
            item: {
              task_id: 'inst-long-1',
              status: 1,
              stage: 'succeeded',
              stems: {
                master: '/v1/audio?path=inst-master.wav',
                vocals: '/v1/audio?path=inst-vocal.wav',
              },
              result: JSON.stringify([
                { file: 'inst-master.wav', status: 1, metas: { pitch_shift_st: 0, watermarked: true } },
                { file: 'inst-vocal.wav', status: 1, metas: { pitch_shift_st: 0, watermarked: true } },
              ]),
            },
          },
        });
      }
      if (url.endsWith('/query_result')) {
        queryCount += 1;
      }
      throw new Error(`Unexpected URL ${url}`);
    });

    const res = await api.voiceInstant(
      {
        src_audio_path: '/v1/audio?path=raw.wav',
        ref_audio_path: 'https://r2.test/ref.wav',
        pitch: 'auto',
        wait: true,
      },
      { idempotencyKey: 'inst-long-1' },
    );

    expect(waitCount).toBe(1);
    expect(queryCount).toBe(0);
    expect(res).toMatchObject({
      task_id: 'inst-long-1',
      status: 'ready',
      audio_url: '/api/audio?path=inst-master.wav',
      vocal_url: '/api/audio?path=inst-vocal.wav',
      stems: {
        master: '/api/audio?path=inst-master.wav',
        vocals: '/api/audio?path=inst-vocal.wav',
      },
    });
  });

  it('suppresses redundant /query_result polls while releaseTask /v1/wait hold is active and serves terminal item from cache', async () => {
    const heldClient = new Client('http://worker.test:8001', 'test-key', { waitEnabled: true });
    let resolveWait!: (res: Response) => void;
    const waitPromise = new Promise<Response>((resolve) => {
      resolveWait = resolve;
    });
    let queryCount = 0;
    let waitCount = 0;

    fetchMock.mockImplementation(async (url: string) => {
      if (url.endsWith('/release_task')) {
        return reply({ data: { task_id: 'gen-held-1', status: 'processing' } });
      }
      if (url.endsWith('/v1/wait')) {
        waitCount += 1;
        return waitPromise;
      }
      if (url.endsWith('/query_result')) {
        queryCount += 1;
        return reply({ data: [] });
      }
      throw new Error(`Unexpected URL ${url}`);
    });

    await heldClient.releaseTask({ model: 'acestep-v15-xl-turbo' }, { idempotencyKey: 'gen-held-1' });
    expect(waitCount).toBe(1);

    // Repeated queryResult polls during active /v1/wait make 0 HTTP hits to /query_result
    const q1 = await heldClient.queryResult(['gen-held-1'], 'acestep-v15-xl-turbo');
    const q2 = await heldClient.queryResult(['gen-held-1'], 'acestep-v15-xl-turbo');
    expect(q1.results['gen-held-1']).toEqual({ task_id: 'gen-held-1', status: 'processing' });
    expect(q2.results['gen-held-1']).toEqual({ task_id: 'gen-held-1', status: 'processing' });
    expect(queryCount).toBe(0);

    // Resolve /v1/wait with terminal item -> next queryResult returns terminal output with 0 /query_result hits
    resolveWait(
      reply({
        data: {
          task_id: 'gen-held-1',
          status: 'succeeded',
          timed_out: false,
          item: {
            task_id: 'gen-held-1',
            status: 1,
            result: JSON.stringify([{ file: 'output/track.wav', status: 1, metas: { duration: 120, bpm: 128 } }]),
          },
        },
      }),
    );
    await new Promise((r) => setTimeout(r, 10));

    const terminal = await heldClient.queryResult(['gen-held-1'], 'acestep-v15-xl-turbo');
    expect(queryCount).toBe(0);
    expect(terminal.results['gen-held-1']).toMatchObject({
      task_id: 'gen-held-1',
      status: 'ready',
      audio_urls: ['/api/audio?path=output%2Ftrack.wav'],
      metas: [{ duration: 120, bpm: 128 }],
    });
  });

  it('calls POST /v1/synth/render and reads models.livesynth from /health', async () => {
    const api = new Client('http://worker.test:8001', 'test-key');
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url.endsWith('/health')) {
        return reply({ data: { status: 'ok', models: { livesynth: true, turbo: true } } });
      }
      if (url.endsWith('/v1/synth/render')) {
        const body = JSON.parse(String(init?.body));
        expect(body.ref_audio_b64).toBe('UklGRg==');
        expect(body.notes).toHaveLength(1);
        expect(body.notes[0]).toMatchObject({ pitch: 60, start_sec: 0, duration_sec: 0.5, velocity: 100 });
        return reply({
          data: {
            audio_b64: 'UklGRmZm',
            sample_rate: 48000,
            duration_sec: 0.85,
            elapsed_ms: 94.2,
          },
        });
      }
      throw new Error(`Unexpected URL ${url}`);
    });

    expect(await api.isSynthReady()).toBe(true);
    const rendered = await api.renderSynth(
      {
        ref_audio_b64: 'UklGRg==',
        notes: [{ pitch: 60, start_sec: 0, duration_sec: 0.5, velocity: 100 }],
        duration_sec: 0.85,
      },
      { idempotencyKey: 'synth-test-1' },
    );
    expect(rendered).toEqual({
      audio_b64: 'UklGRmZm',
      sample_rate: 48000,
      duration_sec: 0.85,
      elapsed_ms: 94.2,
    });
  });

  it('normalizes batched 2-item voiceSwap and voiceInstant items on both sync and /v1/wait responses', async () => {
    const api = new Client('http://worker.test:8001', 'test-key');
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url.endsWith('/v1/voice/swap')) {
        const body = JSON.parse(String(init?.body));
        expect(body.items).toEqual([
          { src_audio_path: 'raw/take1.wav' },
          { src_audio_path: 'raw/take2.wav' },
        ]);
        return reply({
          data: {
            task_id: 'swap-batch-sync',
            status: 'ready',
            audio_url: '/v1/audio?path=out/item0_master.wav',
            vocal_url: '/v1/audio?path=out/item0_vocals.wav',
            items: [
              {
                index: 0,
                audio_url: '/v1/audio?path=out/item0_master.wav',
                vocal_url: '/v1/audio?path=out/item0_vocals.wav',
                stems: { master: '/v1/audio?path=out/item0_master.wav', vocals: '/v1/audio?path=out/item0_vocals.wav' },
              },
              {
                index: 1,
                audio_url: '/v1/audio?path=out/item1_master.wav',
                vocal_url: '/v1/audio?path=out/item1_vocals.wav',
                stems: { master: '/v1/audio?path=out/item1_master.wav', vocals: '/v1/audio?path=out/item1_vocals.wav' },
              },
            ],
          },
        });
      }
      if (url.endsWith('/v1/voice/instant')) {
        return reply({ data: { task_id: 'inst-batch-wait', status: 'processing' } });
      }
      if (url.endsWith('/v1/wait')) {
        return reply({
          data: {
            task_id: 'inst-batch-wait',
            status: 'succeeded',
            timed_out: false,
            item: {
              task_id: 'inst-batch-wait',
              status: 1,
              items: [
                { index: 0, audio_url: '/v1/audio?path=inst/item0.wav', vocal_url: '/v1/audio?path=inst/v0.wav' },
                { index: 1, audio_url: '/v1/audio?path=inst/item1.wav', vocal_url: '/v1/audio?path=inst/v1.wav' },
              ],
            },
          },
        });
      }
      throw new Error(`Unexpected URL ${url}`);
    });

    const syncBatch = await api.voiceSwap({
      items: [
        { src_audio_path: '/v1/audio?path=raw%2Ftake1.wav' },
        { src_audio_path: '/v1/audio?path=raw%2Ftake2.wav' },
      ],
      model_url: 'https://r2.test/loras/v1/model.pth',
      model_digest: 'a'.repeat(64),
    });
    expect(syncBatch.items).toHaveLength(2);
    expect(syncBatch.items?.map((i) => i.audio_url)).toEqual([
      '/api/audio?path=out%2Fitem0_master.wav',
      '/api/audio?path=out%2Fitem1_master.wav',
    ]);

    const asyncBatch = await api.voiceInstant({
      items: [{ src_audio_path: 'a.wav' }, { src_audio_path: 'b.wav' }],
      ref_audio_path: 'https://r2.test/ref.wav',
    });
    expect(asyncBatch.items).toHaveLength(2);
    expect(asyncBatch.items?.map((i) => i.audio_url)).toEqual([
      '/api/audio?path=inst%2Fitem0.wav',
      '/api/audio?path=inst%2Fitem1.wav',
    ]);
  });
});
