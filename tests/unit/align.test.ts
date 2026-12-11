import Fastify from 'fastify';
import { afterAll, beforeEach, describe, expect, it, vi } from 'vitest';

const m = vi.hoisted(() => ({
  readAudio: vi.fn(),
  stageToR2: vi.fn(),
  analyzeRhythm: vi.fn(),
}));

vi.mock('../../databases/guard.js', () => ({
  readUser: () => '0x1111111111111111111111111111111111111111',
  readSong: async () => ({
    userAddress: '0x1111111111111111111111111111111111111111',
    song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav' },
  }),
}));

vi.mock('../../databases/stems.js', () => ({
  listStemsBySong: async () => [],
}));
vi.mock('../../databases/takes.js', () => ({
  listTakesBySong: async () => [],
}));
vi.mock('../../storage/r2.js', () => ({
  readAudio: (...args: any[]) => m.readAudio(...args),
  stageToR2: (...args: any[]) => m.stageToR2(...args),
}));
vi.mock('../../editing/analysis.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../editing/analysis.js')>();
  return {
    ...actual,
    analyzeRhythm: (...args: any[]) => m.analyzeRhythm(...args),
  };
});

import { encodeMono16Wave } from '../../editing/audio.js';
import {
  alignBeatGrid,
  alignEditingRoutes,
  alignVocalEnvelope,
  alignVocalEnvelopeAsync,
} from '../../editing/align.js';
import { shutdownDspPool } from '../../editing/pool.js';
import { getR2Url } from '../../storage/bucket.js';

function makeVocalBurstsWav(rate: number, durationSec: number, shiftMs = 0): Buffer {
  const frames = Math.round(rate * durationSec);
  const pcm = Buffer.alloc(frames * 2);
  const bursts = [
    { start: 0.25, len: 0.14, freq: 880 },
    { start: 0.72, len: 0.18, freq: 1100 },
    { start: 1.30, len: 0.12, freq: 740 },
    { start: 1.85, len: 0.20, freq: 1320 },
  ];
  const shiftSec = shiftMs / 1000;
  for (let i = 0; i < frames; i++) {
    const t = i / rate - shiftSec;
    let sample = 0;
    for (const b of bursts) {
      if (t >= b.start && t <= b.start + b.len) {
        const local = (t - b.start) / b.len;
        const env = Math.sin(Math.PI * local);
        sample += 0.65 * env * Math.sin(2 * Math.PI * b.freq * t);
      }
    }
    pcm.writeInt16LE(Math.max(-32767, Math.min(32767, Math.round(sample * 32767))), i * 2);
  }
  return encodeMono16Wave(pcm, rate);
}

function makePulseWav(rate: number, durationSec: number, bpm: number): Buffer {
  const frames = Math.round(rate * durationSec);
  const pcm = Buffer.alloc(frames * 2);
  const beatPeriod = 60 / bpm;
  for (let i = 0; i < frames; i++) {
    const t = i / rate;
    const beatIdx = Math.floor(t / beatPeriod);
    const local = t - beatIdx * beatPeriod;
    let sample = 0;
    if (local < 0.05) {
      const env = Math.exp(-local * 60);
      const isDownbeat = beatIdx % 4 === 0;
      const freq = isDownbeat ? 90 : 180;
      sample = (isDownbeat ? 0.85 : 0.5) * env * Math.sin(2 * Math.PI * freq * local);
    }
    pcm.writeInt16LE(Math.max(-32767, Math.min(32767, Math.round(sample * 32767))), i * 2);
  }
  return encodeMono16Wave(pcm, rate);
}

describe('Vocal/layer lag alignment & coherent onset beat-grid alignment', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterAll(async () => {
    await shutdownDspPool();
  });

  it('executes alignLag and alignGrid inside a real compiled worker_threads Worker with { forceWorker: true }', async () => {
    const ref = makeVocalBurstsWav(16000, 2.2, 0);
    const lagging = makeVocalBurstsWav(16000, 2.2, 42);
    const workerLag = await alignVocalEnvelopeAsync(
      ref,
      lagging,
      { maxLagMs: 250, renderAligned: true },
      { forceWorker: true },
    );
    expect(workerLag.lagMs).toBeGreaterThan(36);
    expect(workerLag.lagMs).toBeLessThan(48);
    expect(workerLag.correlation).toBeGreaterThan(0.85);
    expect(Buffer.isBuffer(workerLag.alignedWav)).toBe(true);

    const pulse = makePulseWav(16000, 6.0, 120);
    const workerGrid = await alignBeatGrid(
      pulse,
      { tracker: 'onset', meter: 4, markersSec: [0.48, 2.04] },
      { forceWorker: true },
    );
    expect(workerGrid.tracker).toBe('onset');
    expect(workerGrid.bpm).toBeGreaterThan(116);
    expect(workerGrid.bpm).toBeLessThan(124);
    expect(workerGrid.beats.length).toBeGreaterThanOrEqual(10);
    expect(workerGrid.downbeats.length).toBeGreaterThanOrEqual(2);
  });

  it('fails closed when tracker=librosa analysis errors instead of emitting a dishonest fallback tracker', async () => {
    const pulse = makePulseWav(16000, 4.0, 120);
    m.analyzeRhythm.mockRejectedValueOnce(new Error('Analyze service unavailable'));
    await expect(alignBeatGrid(pulse, { tracker: 'librosa', meter: 4 })).rejects.toThrow(
      'Analyze service unavailable',
    );
  });

  it('serves /align/lag and /align/grid at FREE 0 CR while rejecting cross-song R2 URLs with 403 before readAudio', async () => {
    vi.stubEnv('NETWORK_MODE', 'testnet');
    const app = Fastify();
    await app.register(alignEditingRoutes, { prefix: '/api/editing' });
    await app.ready();

    try {
      // Foreign non-songScoped R2 URL rejected 403 BEFORE readAudio fetch
      const foreignGrid = await app.inject({
        method: 'POST',
        url: '/api/editing/align/grid',
        headers: { 'x-test-require-session': 'true', 'x-network-id': 'eip155:84532' },
        payload: {
          songId: 'song-1',
          targetAudioUrl: getR2Url('songs', 'generated/victim-other/1.wav'),
        },
      });
      expect(foreignGrid.statusCode).toBe(403);
      expect(m.readAudio).not.toHaveBeenCalled();

      // Valid authorized caller succeeds at FREE 0 CR (no 402 even with x-test-require-session header)
      const pulse = makePulseWav(16000, 4.0, 120);
      m.readAudio.mockResolvedValueOnce({ buffer: pulse, contentType: 'audio/wav' });
      const freeGrid = await app.inject({
        method: 'POST',
        url: '/api/editing/align/grid',
        headers: { 'x-test-require-session': 'true', 'x-network-id': 'eip155:84532' },
        payload: { songId: 'song-1', tracker: 'onset' },
      });
      expect(freeGrid.statusCode).toBe(200);
      expect(freeGrid.json().tracker).toBe('onset');

      const ref = makeVocalBurstsWav(16000, 2.0, 0);
      const tgt = makeVocalBurstsWav(16000, 2.0, 30);
      m.readAudio
        .mockResolvedValueOnce({ buffer: ref, contentType: 'audio/wav' })
        .mockResolvedValueOnce({ buffer: tgt, contentType: 'audio/wav' });
      const freeLag = await app.inject({
        method: 'POST',
        url: '/api/editing/align/lag',
        headers: { 'x-test-require-session': 'true', 'x-network-id': 'eip155:84532' },
        payload: {
          songId: 'song-1',
          referenceAudioUrl: getR2Url('versions', 'sources/song-1/ref.wav'),
          targetAudioUrl: getR2Url('versions', 'sources/song-1/tgt.wav'),
        },
      });
      expect(freeLag.statusCode).toBe(200);
      expect(freeLag.json().lagMs).toBeGreaterThan(24);
    } finally {
      vi.unstubAllEnvs();
      await app.close();
    }
  });

  it('measures positive and negative vocal lag within <= 6ms and shifts WAV back into alignment', () => {
    const ref = makeVocalBurstsWav(16000, 2.6, 0);
    const lagging = makeVocalBurstsWav(16000, 2.6, 45); // target lags behind ref by +45ms
    const resPos = alignVocalEnvelope(ref, lagging, { maxLagMs: 250, renderAligned: true });

    expect(resPos.lagMs).toBeGreaterThan(39);
    expect(resPos.lagMs).toBeLessThan(51);
    expect(resPos.correlation).toBeGreaterThan(0.85);
    expect(resPos.alignedWav).toBeDefined();

    // Re-measuring after applying the rendered shift yields near-zero lag
    const verified = alignVocalEnvelope(ref, resPos.alignedWav!, { maxLagMs: 250 });
    expect(Math.abs(verified.lagMs)).toBeLessThanOrEqual(6);

    const leading = makeVocalBurstsWav(16000, 2.6, -35); // target leads ref by -35ms
    const resNeg = alignVocalEnvelope(ref, leading, { maxLagMs: 250 });
    expect(resNeg.lagMs).toBeGreaterThan(-41);
    expect(resNeg.lagMs).toBeLessThan(-29);
  });

  it('tracks coherent 120 BPM beat grid & downbeats with onset tracker and snaps markers', async () => {
    const pulse = makePulseWav(16000, 8.0, 120);
    const grid = await alignBeatGrid(pulse, {
      tracker: 'onset',
      meter: 4,
      markersSec: [0.48, 2.04],
    });
    expect(grid.tracker).toBe('onset');
    expect(grid.bpm).toBeGreaterThan(116);
    expect(grid.bpm).toBeLessThan(124);
    expect(grid.beats.length).toBeGreaterThanOrEqual(14);
    expect(grid.downbeats.length).toBeGreaterThanOrEqual(3);
    expect(grid.snappedMarkers).toHaveLength(2);
    expect(Math.abs(grid.snappedMarkers![1].snappedSec - 2.0)).toBeLessThan(0.15);
  });

  it('serves strongly-typed nested POST /api/editing/align/lag and /align/grid over Fastify and enforces S6 songId + honest tracker', async () => {
    const ref = makeVocalBurstsWav(16000, 2.5, 0);
    const tgt = makeVocalBurstsWav(16000, 2.5, 30);

    const app = Fastify();
    await app.register(alignEditingRoutes, { prefix: '/api/editing' });
    await app.ready();

    try {
      // Missing songId is rejected with 400
      const noSongLag = await app.inject({
        method: 'POST',
        url: '/api/editing/align/lag',
        payload: {
          referenceWavBase64: ref.toString('base64'),
          targetWavBase64: tgt.toString('base64'),
        },
      });
      expect(noSongLag.statusCode).toBe(400);

      const lagRes = await app.inject({
        method: 'POST',
        url: '/api/editing/align/lag',
        payload: {
          songId: 'song-1',
          referenceWavBase64: ref.toString('base64'),
          targetWavBase64: tgt.toString('base64'),
        },
      });
      expect(lagRes.statusCode).toBe(200);
      const lagBody = lagRes.json();
      expect(lagBody.lagMs).toBeGreaterThan(24);
      expect(lagBody.lagMs).toBeLessThan(36);

      // Fake neural tracker names ('diffusion', 'globaltap') are rejected with 400
      for (const fakeTracker of ['diffusion', 'globaltap']) {
        const badTrackerRes = await app.inject({
          method: 'POST',
          url: '/api/editing/align/grid',
          payload: {
            songId: 'song-1',
            tracker: fakeTracker,
            targetWavBase64: tgt.toString('base64'),
          },
        });
        expect(badTrackerRes.statusCode).toBe(400);
      }

      const gridRes = await app.inject({
        method: 'POST',
        url: '/api/editing/align/grid',
        payload: {
          songId: 'song-1',
          tracker: 'onset',
          targetWavBase64: tgt.toString('base64'),
          hintBpm: 120,
          meter: 4,
        },
      });
      expect(gridRes.statusCode).toBe(200);
      const gridBody = gridRes.json();
      expect(gridBody.tracker).toBe('onset');
      expect(gridBody.beats.length).toBeGreaterThan(0);

      // Cross-tenant R2 URL belonging to another song is rejected with 403
      const crossTenantRes = await app.inject({
        method: 'POST',
        url: '/api/editing/align/grid',
        payload: {
          songId: 'song-1',
          targetAudioUrl: 'https://pub-fe479ba223594154bafa46e42d2fc7c6.r2.dev/sources/victim-song/lead.wav',
        },
      });
      expect(crossTenantRes.statusCode).toBe(403);

      const flatRemoved = await app.inject({
        method: 'POST',
        url: '/api/editing/align',
        payload: { songId: 'song-1', targetWavBase64: tgt.toString('base64') },
      });
      expect(flatRemoved.statusCode).toBe(404);
    } finally {
      await app.close();
    }
  });
});
