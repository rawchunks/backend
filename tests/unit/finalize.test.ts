import { availableParallelism } from 'node:os';
import { monitorEventLoopDelay } from 'node:perf_hooks';
import Fastify from 'fastify';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  decodeToWave,
  encodeAudioToFlac,
  extractAudioPeaks,
  resampleWaveBuffer,
  transcodeAudioToMp3,
} from '../../editing/codec.js';
import { getDspPoolStats, isFastDspTask, shutdownDspPool } from '../../editing/pool.js';
import { stateStreams, streamTask } from '../../broker/stream.js';

const serviceMocks = vi.hoisted(() => ({
  getTaskContext: vi.fn(),
  setTaskContext: vi.fn(),
  withJobLock: vi.fn(),
  enqueueSnippet: vi.fn(),
  settleTaskPayment: vi.fn(),
  queryResult: vi.fn(),
  getSongById: vi.fn(),
  finalizeSong: vi.fn(),
  persistAudioToR2: vi.fn(),
  stageToR2: vi.fn(),
  readAudio: vi.fn(),
  uploadToR2: vi.fn(),
  isInFlightAudio: vi.fn(() => false),
  isProvenanceConfigured: vi.fn(() => false),
  signAudioProvenance: vi.fn(),
  scribeEnqueue: vi.fn(),
}));

vi.mock('../../broker/valkey.js', () => ({
  getTaskContext: serviceMocks.getTaskContext,
  setTaskContext: serviceMocks.setTaskContext,
  withJobLock: serviceMocks.withJobLock,
}));
vi.mock('../../broker/queues.js', () => ({
  enqueueSnippet: serviceMocks.enqueueSnippet,
}));
vi.mock('../../broker/payment.js', () => ({
  settleTaskPayment: serviceMocks.settleTaskPayment,
}));
vi.mock('../../generation/client.js', () => ({
  client: {
    queryResult: serviceMocks.queryResult,
    releaseTask: vi.fn(),
    voiceSwap: vi.fn(),
    voiceInstant: vi.fn(),
    isVoiceOneshotReady: vi.fn(async () => false),
  },
  refinementShift: () => 3,
}));
vi.mock('../../databases/songs.js', () => ({
  createSong: vi.fn(),
  finalizeSong: serviceMocks.finalizeSong,
  getSongById: serviceMocks.getSongById,
  countUntitledSongsByCreator: vi.fn(async () => 0),
}));
vi.mock('../../databases/albums.js', () => ({
  addSongToAlbum: vi.fn(),
  getAlbumById: vi.fn(),
}));
vi.mock('../../storage/r2.js', () => ({
  isInFlightAudio: serviceMocks.isInFlightAudio,
  persistAudioToR2: serviceMocks.persistAudioToR2,
  stageToR2: serviceMocks.stageToR2,
  readAudio: serviceMocks.readAudio,
  uploadToR2: serviceMocks.uploadToR2,
}));
vi.mock('../../generation/provenance.js', () => ({
  isProvenanceConfigured: serviceMocks.isProvenanceConfigured,
  signAudioProvenance: serviceMocks.signAudioProvenance,
}));
vi.mock('../../scribe/queue.js', () => ({
  scribeQueue: { enqueue: serviceMocks.scribeEnqueue },
}));

function makeStereoWav(durationSec: number, sampleRate = 48_000): Buffer {
  const channels = 2;
  const frames = Math.floor(durationSec * sampleRate);
  const dataBytes = frames * channels * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(channels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * channels * 2, 28);
  buf.writeUInt16LE(channels * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);
  const wL = (2 * Math.PI * 220) / sampleRate;
  const wR = (2 * Math.PI * 330) / sampleRate;
  for (let i = 0, off = 44; i < frames; i++, off += 4) {
    buf.writeInt16LE(Math.round(Math.sin(i * wL) * 16_000), off);
    buf.writeInt16LE(Math.round(Math.sin(i * wR) * 16_000), off + 2);
  }
  return buf;
}

describe('worker-thread DSP pool & offloaded codecs', () => {
  let wav120s: Buffer;
  let wav4s: Buffer;

  beforeAll(() => {
    wav120s = makeStereoWav(120, 48_000);
    wav4s = makeStereoWav(4, 48_000);
  });

  afterAll(async () => {
    await shutdownDspPool();
  });

  it('offloads 120s 48kHz stereo MP3, FLAC, resample, peaks, and decode onto bounded worker threads without stalling the event loop', async () => {
    // Warm up the worker thread once so initial V8 isolate boot does not skew lag measurement.
    const warmPeaks = await extractAudioPeaks(wav4s, 64, { forceWorker: true });
    expect(warmPeaks.mins).toHaveLength(64);
    expect(warmPeaks.duration).toBeCloseTo(4, 1);

    const monitor = monitorEventLoopDelay({ resolution: 10 });
    let heartbeatTicks = 0;
    const heartbeat = setInterval(() => {
      heartbeatTicks += 1;
    }, 10);
    monitor.enable();
    try {
      const [mp3, flac, resampled, peaks] = await Promise.all([
        transcodeAudioToMp3(wav120s, { sampleRate: 44100, kbps: 128 }, { forceWorker: true }),
        encodeAudioToFlac(wav4s, 16, { forceWorker: true }),
        resampleWaveBuffer(wav120s, 44100, { format: 1, bits: 16, channels: 2 }, { forceWorker: true }),
        extractAudioPeaks(wav120s, 512, { forceWorker: true }),
      ]);
      const decoded = await decodeToWave(
        mp3.subarray(0, Math.min(mp3.length, 64_000)),
        { format: 1, bits: 16, channels: 2, rate: 44100 },
        { forceWorker: true },
      );

      expect(mp3.byteLength).toBeGreaterThan(1_000_000);
      expect(flac.toString('ascii', 0, 4)).toBe('fLaC');
      expect(resampled.toString('ascii', 0, 4)).toBe('RIFF');
      expect(resampled.readUInt32LE(24)).toBe(44100);
      expect(peaks.mins).toHaveLength(512);
      expect(peaks.maxs).toHaveLength(512);
      expect(peaks.duration).toBeCloseTo(120, 0);
      expect(decoded.toString('ascii', 0, 4)).toBe('RIFF');
    } finally {
      clearInterval(heartbeat);
      monitor.disable();
    }

    // Prove off-thread non-blocking execution even under 91-file parallel Vitest CPU contention:
    // main-thread heartbeat continues ticking throughout multi-hundred-ms DSP encodes and p95/mean stay responsive.
    const p95LagMs = monitor.percentile(95) / 1e6;
    const meanLagMs = monitor.mean / 1e6;
    const maxLagMs = monitor.max / 1e6;
    expect(heartbeatTicks).toBeGreaterThanOrEqual(3);
    expect(meanLagMs).toBeLessThan(30);
    expect(p95LagMs).toBeLessThan(60);
    expect(maxLagMs).toBeLessThan(200);

    const expectedMaxWorkers = Math.max(4, Math.min(8, availableParallelism()));
    const stats = getDspPoolStats();
    expect(stats.active).toBe(0);
    expect(stats.queued).toBe(0);
    expect(stats.idle).toBeLessThanOrEqual(stats.maxWorkers);
    expect(stats.maxWorkers).toBe(expectedMaxWorkers);
  }, 30_000);

  it('reserves 1 dedicated fast DSP slot for peaks/c2paVerify and honors DSP_POOL_WORKERS cap under saturation', async () => {
    expect(isFastDspTask('peaks')).toBe(true);
    expect(isFastDspTask('c2paVerify')).toBe(true);
    expect(isFastDspTask('mp3')).toBe(false);
    expect(isFastDspTask('flac')).toBe(false);
    expect(isFastDspTask('transcribe')).toBe(false);

    const prevCap = process.env.DSP_POOL_WORKERS;
    process.env.DSP_POOL_WORKERS = '3';
    expect(getDspPoolStats().maxWorkers).toBe(3);
    expect(getDspPoolStats().fastReserved).toBe(1);
    if (prevCap === undefined) delete process.env.DSP_POOL_WORKERS;
    else process.env.DSP_POOL_WORKERS = prevCap;

    const maxWorkers = getDspPoolStats().maxWorkers;
    const generalCap = maxWorkers >= 2 ? maxWorkers - 1 : 1;
    // Saturate all heavy general worker slots with heavy 120s stereo MP3 encodes
    const activeHeavy = Array.from({ length: generalCap }, () =>
      transcodeAudioToMp3(wav120s, { sampleRate: 44100, kbps: 128 }, { forceWorker: true }),
    );
    await new Promise<void>((resolve) => setImmediate(resolve));
    expect(getDspPoolStats().active).toBe(generalCap);

    const completionOrder: string[] = [];
    // Enqueue 2 heavy jobs FIRST, then a fast-lane peaks job AFTER them — fast slot executes peaks immediately
    const queuedHeavy1 = transcodeAudioToMp3(wav120s, { sampleRate: 44100, kbps: 128 }, { forceWorker: true }).then(
      (res) => {
        completionOrder.push('heavy-queued-1');
        return res;
      },
    );
    const queuedHeavy2 = transcodeAudioToMp3(wav120s, { sampleRate: 44100, kbps: 128 }, { forceWorker: true }).then(
      (res) => {
        completionOrder.push('heavy-queued-2');
        return res;
      },
    );
    const fastPeaks = extractAudioPeaks(wav4s, 64, { forceWorker: true }).then((res) => {
      completionOrder.push('fast-peaks');
      return res;
    });

    const [peaksResult] = await Promise.all([fastPeaks, queuedHeavy1, queuedHeavy2, ...activeHeavy]);
    expect(peaksResult.mins).toHaveLength(64);
    expect(completionOrder[0]).toBe('fast-peaks');
  }, 45_000);

  it('enforces bounded concurrency across parallel tasks and shuts down cleanly', async () => {
    const tasks = Array.from({ length: 4 }, () =>
      extractAudioPeaks(wav4s, 128, { forceWorker: true }),
    );
    const midStats = getDspPoolStats();
    expect(midStats.active + midStats.idle).toBeLessThanOrEqual(midStats.maxWorkers);
    const results = await Promise.all(tasks);
    expect(results).toHaveLength(4);
    results.forEach((r) => expect(r.mins).toHaveLength(128));

    await shutdownDspPool();
    const expectedMaxWorkers = Math.max(4, Math.min(8, availableParallelism()));
    expect(getDspPoolStats()).toEqual({
      active: 0,
      idle: 0,
      queued: 0,
      maxWorkers: expectedMaxWorkers,
      fastReserved: expectedMaxWorkers >= 2 ? 1 : 0,
    });
  }, 15_000);
});

describe('generation Service finalize fast-shot & 88%->92%->96%->100% progress', () => {
  const contexts = new Map<string, any>();

  beforeEach(() => {
    vi.clearAllMocks();
    contexts.clear();
    serviceMocks.getTaskContext.mockImplementation(async (id: string) =>
      contexts.has(id) ? structuredClone(contexts.get(id)) : null,
    );
    serviceMocks.setTaskContext.mockImplementation(async (id: string, ctx: any) => {
      contexts.set(id, structuredClone(ctx));
    });
    serviceMocks.withJobLock.mockImplementation(async (_key: string, fn: any) => {
      const assertLease = Object.assign(async () => {}, {
        save: async (id: string, ctx: any) => {
          contexts.set(id, structuredClone(ctx));
        },
      });
      return fn(assertLease);
    });
    serviceMocks.enqueueSnippet.mockResolvedValue(undefined);
    serviceMocks.settleTaskPayment.mockResolvedValue(undefined);
    serviceMocks.scribeEnqueue.mockResolvedValue(undefined);
    serviceMocks.finalizeSong.mockResolvedValue(undefined);
    serviceMocks.uploadToR2.mockResolvedValue('https://r2.test/signed.wav');
    serviceMocks.isProvenanceConfigured.mockReturnValue(false);
    serviceMocks.getSongById.mockImplementation(async (id: string) => ({
      id,
      title: `Track ${id}`,
      creator: '0x1111111111111111111111111111111111111111',
      duration: 120,
      licenses: null,
      stream_price: null,
      license_price: null,
      tags: ['ambient'],
      genres: ['ambient'],
      production: [],
      mood: [],
      vocal: [],
      instruments: [],
      image: '',
    }));
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('advances poll progress monotonically 88 -> 92 -> 96 -> 100 without altering <88 progress', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-05-01T12:00:00Z'));

    const { Service } = await import('../../generation/service.js');
    const api = new Service();
    contexts.set('task-poll-88', {
      kind: 'generate',
      songId: 'song-1',
      songs: [{ id: 'song-1', variation: 1, title: 'Track 1' }],
      prompt: 'warm analog synth',
      lyrics: '',
      model: 'acestep-v15-xl-turbo',
      creator: '0x1111111111111111111111111111111111111111',
    });

    serviceMocks.queryResult.mockResolvedValueOnce({
      results: { 'task-poll-88': { task_id: 'task-poll-88', status: 'processing', progress: 50 } },
    });
    expect(await api.checkStatusAndFinalize('task-poll-88', 'song-1')).toEqual({
      status: 'processing',
      progress: 50,
      error: undefined,
    });

    serviceMocks.queryResult.mockResolvedValue({
      results: { 'task-poll-88': { task_id: 'task-poll-88', status: 'processing', progress: 88 } },
    });
    expect((await api.checkStatusAndFinalize('task-poll-88', 'song-1')).progress).toBe(88);

    vi.advanceTimersByTime(500);
    expect((await api.checkStatusAndFinalize('task-poll-88', 'song-1')).progress).toBe(92);

    vi.advanceTimersByTime(600);
    expect((await api.checkStatusAndFinalize('task-poll-88', 'song-1')).progress).toBe(96);

    serviceMocks.queryResult.mockResolvedValueOnce({
      results: {
        'task-poll-88': {
          task_id: 'task-poll-88',
          status: 'ready',
          audio_urls: ['https://worker.test/v1/audio?path=/tmp/a.wav'],
          metas: [{ duration: 120 }],
        },
      },
    });
    serviceMocks.persistAudioToR2.mockResolvedValueOnce('https://r2.test/songs/1.wav');

    const ready = await api.checkStatusAndFinalize('task-poll-88', 'song-1');
    expect(ready.status).toBe('ready');
    expect(ready.progress).toBe(100);
  });

  it('signs C2PA before immutable stageToR2 without post-ready R2 overwrite and logs signing errors explicitly', async () => {
    const { Service, flushPostFinalize } = await import('../../generation/service.js');
    const api = new Service();
    const wav = makeStereoWav(2, 48_000);
    const signedWav = Buffer.concat([wav, Buffer.from('C2PA-MANIFEST-PADDING')]);

    contexts.set('task-fast-2', {
      kind: 'generate',
      songId: 'song-a',
      songs: [
        { id: 'song-a', variation: 1, title: 'Dual (#1)' },
        { id: 'song-b', variation: 2, title: 'Dual (#2)' },
      ],
      prompt: 'deep house',
      lyrics: '',
      model: 'acestep-v15-xl-turbo',
      creator: '0x1111111111111111111111111111111111111111',
    });

    serviceMocks.queryResult.mockResolvedValueOnce({
      results: {
        'task-fast-2': {
          task_id: 'task-fast-2',
          status: 'ready',
          audio_urls: [
            'https://worker.test/v1/audio?path=/tmp/1.wav',
            'https://worker.test/v1/audio?path=/tmp/2.wav',
          ],
          metas: [{ duration: 120 }, { duration: 120 }],
        },
      },
    });
    serviceMocks.stageToR2
      .mockResolvedValueOnce('https://r2.test/songs/1.wav')
      .mockResolvedValueOnce('https://r2.test/songs/2.wav');

    serviceMocks.isProvenanceConfigured.mockReturnValue(true);
    serviceMocks.readAudio.mockResolvedValue({ buffer: wav, contentType: 'audio/wav' });

    let signCalls = 0;
    serviceMocks.signAudioProvenance.mockImplementation(async (_buf: Buffer, _ct: string, meta: { songId?: string }) => {
      signCalls += 1;
      await new Promise((r) => setTimeout(r, 40));
      if (meta?.songId === 'song-b') {
        throw new Error('TSA timestamp unavailable');
      }
      return { buffer: signedWav, signed: true, manifestBytes: 256 };
    });

    const errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const milestones: number[] = [];

    // Fail-closed: when C2PA signing fails on any track, finalization rejects without staging unsigned audio
    await expect(
      api.checkStatusAndFinalize('task-fast-2', 'song-a', (p) => milestones.push(p)),
    ).rejects.toThrow('TSA timestamp unavailable');
    expect(signCalls).toBe(2);
    expect(errorSpy).toHaveBeenCalledWith(
      expect.stringContaining('[Provenance] Pre-stage C2PA signing failed'),
      'TSA timestamp unavailable',
    );
    errorSpy.mockRestore();

    // When all tracks sign cleanly, both tracks stage C2PA-signed bytes in parallel with zero post-ready overwrites
    serviceMocks.queryResult.mockResolvedValueOnce({
      results: {
        'task-fast-2': {
          status: 'ready',
          progress: 100,
          audio_urls: ['http://worker.test/1.wav', 'http://worker.test/2.wav'],
          metas: [{ duration: 120 }, { duration: 120 }],
        },
      },
    });
    serviceMocks.stageToR2.mockReset();
    serviceMocks.stageToR2
      .mockResolvedValueOnce('https://r2.test/songs/1.wav')
      .mockResolvedValueOnce('https://r2.test/songs/2.wav');
    serviceMocks.signAudioProvenance.mockImplementation(async () => ({
      buffer: signedWav,
      signed: true,
      manifestBytes: 256,
    }));
    const milestonesOk: number[] = [];
    const startedAt = performance.now();
    const res = await api.checkStatusAndFinalize('task-fast-2', 'song-a', (p) => milestonesOk.push(p));
    const finalizeMs = performance.now() - startedAt;

    expect(res.status).toBe('ready');
    expect(res.progress).toBe(100);
    expect(res.audioUrls).toEqual(['https://r2.test/songs/1.wav', 'https://r2.test/songs/2.wav']);
    expect(milestonesOk).toEqual([88, 92, 96]);
    expect(finalizeMs).toBeLessThan(1500);
    expect(serviceMocks.stageToR2).toHaveBeenCalledTimes(2);
    const call1 = serviceMocks.stageToR2.mock.calls.find((c: any[]) => String(c[1]).endsWith('/1.wav'));
    const call2 = serviceMocks.stageToR2.mock.calls.find((c: any[]) => String(c[1]).endsWith('/2.wav'));
    expect(call1?.[2]).toEqual(signedWav);
    expect(call2?.[2]).toEqual(signedWav);
    expect(serviceMocks.persistAudioToR2).not.toHaveBeenCalled();

    await flushPostFinalize();
    // Critical invariant: ZERO post-ready in-place R2 overwrites that would mutate Content-Length/ETag mid-playback!
    expect(serviceMocks.uploadToR2).not.toHaveBeenCalled();
  });
});

describe('broker streamTask 88%->92%->96%->100% on SSE/pub-sub and poll paths', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('advances 88 -> 92 -> 96 -> 100 on pub/sub path without duplicate frames', async () => {
    const app = Fastify();
    const streamState = stateStreams(app);
    let publish!: (msg: string) => void;
    let resolveReady!: (value: any) => void;
    let calls = 0;

    app.get('/stream', (request, reply) =>
      streamTask(streamState, request, reply, {
        intervalMs: 60_000,
        subscribe: async (message) => {
          publish = message;
          return async () => {};
        },
        read: async () => {
          calls += 1;
          if (calls === 1) return { status: 'processing', progress: 40 };
          return new Promise((resolve) => {
            resolveReady = resolve;
          });
        },
      }),
    );

    const pending = app.inject({ method: 'GET', url: '/stream' });
    await vi.waitFor(() => expect(calls).toBe(1));

    publish(JSON.stringify({ status: 'running', progress: 0.88 }));
    publish(JSON.stringify({ status: 'succeeded' }));
    await vi.waitFor(() => expect(resolveReady).toBeTypeOf('function'));

    // Wait for 88 -> 92 (500ms) -> 96 (1000ms) milestones to emit
    await new Promise((r) => setTimeout(r, 1_150));
    resolveReady({ status: 'ready', progress: 100, primaryUrl: 'https://r2.test/1.wav' });

    const res = await pending;
    const frames = res.body
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line));
    const progresses = frames.map((f) => f.progress);
    expect(progresses).toEqual([40, 88, 92, 96, 100]);
    expect(frames.at(-1)).toMatchObject({ status: 'ready', progress: 100, primaryUrl: 'https://r2.test/1.wav' });
    await app.close();
  });

  it('advances 88 -> 92 -> 96 -> 100 on pure poll path without pub/sub events or regressions', async () => {
    const app = Fastify();
    const streamState = stateStreams(app);
    let pollCount = 0;

    app.get('/stream-poll', (request, reply) =>
      streamTask(streamState, request, reply, {
        intervalMs: 400,
        subscribe: async () => async () => {},
        read: async () => {
          pollCount += 1;
          if (pollCount <= 3) return { status: 'processing', progress: 88 };
          return { status: 'ready', progress: 100, primaryUrl: 'https://r2.test/poll.wav' };
        },
      }),
    );

    const res = await app.inject({ method: 'GET', url: '/stream-poll' });
    const frames = res.body
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line));
    expect(frames.map((f) => f.progress)).toEqual([88, 92, 96, 100]);
    expect(frames.at(-1)).toMatchObject({ status: 'ready', progress: 100, primaryUrl: 'https://r2.test/poll.wav' });
    await app.close();
  });

  it('logs malformed pub/sub JSON explicitly and recovers via read()', async () => {
    const app = Fastify();
    const streamState = stateStreams(app);
    let publish!: (msg: string) => void;
    let calls = 0;
    const warnSpy = vi.fn();

    app.get('/stream-bad-json', (request, reply) => {
      request.log.warn = warnSpy as any;
      return streamTask(streamState, request, reply, {
        intervalMs: 60_000,
        subscribe: async (message) => {
          publish = message;
          return async () => {};
        },
        read: async (reportProgress) => {
          calls += 1;
          if (calls === 1) return { status: 'processing', progress: 30 };
          reportProgress(88);
          reportProgress(92);
          reportProgress(96);
          return { status: 'ready', progress: 100, primaryUrl: 'https://r2.test/recovered.wav' };
        },
      });
    });

    const pending = app.inject({ method: 'GET', url: '/stream-bad-json' });
    await vi.waitFor(() => expect(calls).toBe(1));
    publish('{malformed-json');
    const res = await pending;
    const frames = res.body
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line));

    expect(warnSpy).toHaveBeenCalledWith(expect.any(SyntaxError), 'Malformed task event payload');
    expect(frames.map((f) => f.progress)).toEqual([30, 88, 92, 96, 100]);
    await app.close();
  });
});
