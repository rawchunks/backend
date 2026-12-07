import Fastify from 'fastify';
import { describe, expect, it, vi } from 'vitest';

vi.mock('../../databases/guard.js', () => ({
  readUser: () => '0x1111111111111111111111111111111111111111',
  readSong: async () => ({
    userAddress: '0x1111111111111111111111111111111111111111',
    song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav' },
  }),
}));

import { encodeMono16Wave } from '../../editing/audio.js';
import { alignBeatGrid, alignEditingRoutes, alignVocalEnvelope } from '../../editing/align.js';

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

describe('Vocal/layer lag alignment & Masked Diffusion / GlobalTap beat-grid alignment', () => {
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

  it('tracks coherent 120 BPM beat grid & downbeats across diffusion and globaltap trackers and snaps markers', async () => {
    const pulse = makePulseWav(16000, 8.0, 120);
    for (const tracker of ['diffusion', 'globaltap'] as const) {
      const grid = await alignBeatGrid(pulse, {
        tracker,
        meter: 4,
        markersSec: [0.48, 2.04],
      });
      expect(grid.tracker).toBe(tracker);
      expect(grid.bpm).toBeGreaterThan(116);
      expect(grid.bpm).toBeLessThan(124);
      expect(grid.beats.length).toBeGreaterThanOrEqual(14);
      expect(grid.downbeats.length).toBeGreaterThanOrEqual(3);
      expect(grid.snappedMarkers).toHaveLength(2);
      expect(Math.abs(grid.snappedMarkers![1].snappedSec - 2.0)).toBeLessThan(0.15);
    }
  });

  it('serves strongly-typed nested POST /api/editing/align/lag and /align/grid over Fastify', async () => {
    const ref = makeVocalBurstsWav(16000, 2.5, 0);
    const tgt = makeVocalBurstsWav(16000, 2.5, 30);

    const app = Fastify();
    await app.register(alignEditingRoutes, { prefix: '/api/editing' });
    await app.ready();

    try {
      const lagRes = await app.inject({
        method: 'POST',
        url: '/api/editing/align/lag',
        payload: {
          referenceWavBase64: ref.toString('base64'),
          targetWavBase64: tgt.toString('base64'),
        },
      });
      expect(lagRes.statusCode).toBe(200);
      const lagBody = lagRes.json();
      expect(lagBody.lagMs).toBeGreaterThan(24);
      expect(lagBody.lagMs).toBeLessThan(36);

      const gridRes = await app.inject({
        method: 'POST',
        url: '/api/editing/align/grid',
        payload: {
          tracker: 'diffusion',
          targetWavBase64: tgt.toString('base64'),
          hintBpm: 120,
          meter: 4,
        },
      });
      expect(gridRes.statusCode).toBe(200);
      const gridBody = gridRes.json();
      expect(gridBody.tracker).toBe('diffusion');
      expect(gridBody.beats.length).toBeGreaterThan(0);

      const flatRemoved = await app.inject({
        method: 'POST',
        url: '/api/editing/align',
        payload: { targetWavBase64: tgt.toString('base64') },
      });
      expect(flatRemoved.statusCode).toBe(404);
    } finally {
      await app.close();
    }
  });
});
