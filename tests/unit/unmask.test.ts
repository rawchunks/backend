import Fastify from 'fastify';
import { describe, expect, it, vi } from 'vitest';

vi.mock('../../databases/guard.js', () => ({
  readUser: () => '0x1111111111111111111111111111111111111111',
  readSong: async () => ({
    userAddress: '0x1111111111111111111111111111111111111111',
    song: { id: 'song-1', url: 'https://r2.test/songs/song-1.wav' },
  }),
}));

import { encodeMono16Wave, encodeWave, readSample, readWave } from '../../editing/audio.js';
import {
  declipWave,
  dereverbWave,
  restoreBandwidthWave,
  unmaskBandWave,
  unmaskEditingRoutes,
} from '../../editing/unmask.js';

function makeFloat32MonoWav(rate: number, samples: Float32Array): Buffer {
  const fmt = Buffer.alloc(16);
  fmt.writeUInt16LE(3, 0); // IEEE float
  fmt.writeUInt16LE(1, 2); // mono
  fmt.writeUInt32LE(rate, 4);
  fmt.writeUInt32LE(rate * 4, 8);
  fmt.writeUInt16LE(4, 12);
  fmt.writeUInt16LE(32, 14);
  const raw = Buffer.alloc(samples.length * 4);
  for (let i = 0; i < samples.length; i++) raw.writeFloatLE(samples[i], i * 4);
  return encodeWave({ formatChunk: fmt }, raw);
}

function bandEnergy(wavBuf: Buffer, targetHz: number): number {
  const wave = readWave(wavBuf);
  let re = 0;
  let im = 0;
  const n = wave.frames;
  for (let i = 0; i < n; i++) {
    const s = readSample(wave, i, 0);
    const angle = (2 * Math.PI * targetHz * i) / wave.rate;
    re += s * Math.cos(angle);
    im -= s * Math.sin(angle);
  }
  return Math.hypot(re, im) / n;
}

describe('Latent Operator / STFT Spectral Restoration (declip, dereverb, unmask, bandwidth-restore)', () => {
  it('reconstructs hard-clipped spans via cubic Hermite declipping', () => {
    const rate = 16000;
    const n = rate;
    const pcm = Buffer.alloc(n * 2);
    for (let i = 0; i < n; i++) {
      const clipped = Math.max(-0.995, Math.min(0.995, 1.65 * Math.sin((2 * Math.PI * 220 * i) / rate)));
      pcm.writeInt16LE(Math.round(clipped * 32767), i * 2);
    }
    const wav = encodeMono16Wave(pcm, rate);
    const res = declipWave(wav, { threshold: 0.985 });
    expect(res.metrics.mode).toBe('declip');
    expect(res.metrics.clippedSamplesFixed).toBeGreaterThan(500);
    expect(res.metrics.peakAfterDb).toBeLessThan(0);
  });

  it('unmasks a selected frequency band with phase-exact target + residual null sum (< -110 dBFS float32)', () => {
    const rate = 16000;
    const n = rate; // 1 second
    const samples = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      samples[i] =
        0.4 * Math.sin((2 * Math.PI * 440 * i) / rate) +
        0.4 * Math.sin((2 * Math.PI * 3000 * i) / rate);
    }
    const wav = makeFloat32MonoWav(rate, samples);
    const before440 = bandEnergy(wav, 440);
    const before3000 = bandEnergy(wav, 3000);

    const out = unmaskBandWave(wav, { startSec: 0, endSec: 1.0, lowHz: 2400, highHz: 3600, gainDb: -30 });
    const after440 = bandEnergy(out.target, 440);
    const after3000 = bandEnergy(out.target, 3000);

    // 440 Hz untouched; 3000 Hz heavily suppressed; target + residual nulls below -110 dBFS
    expect(after440 / before440).toBeGreaterThan(0.9);
    expect(after3000 / before3000).toBeLessThan(0.15);
    expect(out.metrics.nullResidualDb).toBeLessThan(-110);
  });

  it('suppresses late reverb tail energy via dereverbWave and excites missing upper harmonics via restoreBandwidthWave', () => {
    const rate = 16000;
    const n = rate;
    const reverbSamples = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const t = i / rate;
      reverbSamples[i] = 0.7 * Math.exp(-t * 3.5) * Math.sin(2 * Math.PI * 1000 * t);
    }
    const revWav = makeFloat32MonoWav(rate, reverbSamples);
    const derev = dereverbWave(revWav, { startSec: 0, endSec: 1, lowHz: 200, highHz: 4000, strength: 0.85 });
    expect(bandEnergy(derev.target, 1000)).toBeLessThan(bandEnergy(revWav, 1000));

    // Bandwidth-limited 3000 Hz signal gains harmonic energy above 5500 Hz (6000 Hz 2nd harmonic)
    const bandLimited = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      bandLimited[i] = 0.5 * Math.sin((2 * Math.PI * 3000 * i) / rate);
    }
    const blWav = makeFloat32MonoWav(rate, bandLimited);
    const restored = restoreBandwidthWave(blWav, { startSec: 0, endSec: 1, cutoffHz: 5000, strength: 0.75 });
    expect(bandEnergy(restored.target, 6000)).toBeGreaterThan(bandEnergy(blWav, 6000));
  });

  it('serves strongly-typed nested POST /api/editing/unmask/* routes over Fastify', async () => {
    const rate = 16000;
    const samples = new Float32Array(rate / 2);
    for (let i = 0; i < samples.length; i++) samples[i] = 0.4 * Math.sin((2 * Math.PI * 1200 * i) / rate);
    const wav = makeFloat32MonoWav(rate, samples);

    const app = Fastify();
    await app.register(unmaskEditingRoutes, { prefix: '/api/editing' });
    await app.ready();

    try {
      const bandRes = await app.inject({
        method: 'POST',
        url: '/api/editing/unmask/band',
        payload: {
          wavBase64: wav.toString('base64'),
          startSec: 0,
          endSec: 0.5,
          lowHz: 900,
          highHz: 1500,
          gainDb: -24,
        },
      });
      expect(bandRes.statusCode).toBe(200);
      const body = bandRes.json();
      expect(body.metrics.mode).toBe('band');
      expect(body.metrics.nullResidualDb).toBeLessThan(-110);
      expect(typeof body.targetWavBase64).toBe('string');
      expect(typeof body.residualWavBase64).toBe('string');

      const bwRes = await app.inject({
        method: 'POST',
        url: '/api/editing/unmask/bandwidth',
        payload: { wavBase64: wav.toString('base64'), startSec: 0, endSec: 0.5, cutoffHz: 4000, strength: 0.6 },
      });
      expect(bwRes.statusCode).toBe(200);
      expect(bwRes.json().metrics.mode).toBe('bandwidth');

      const declipRes = await app.inject({
        method: 'POST',
        url: '/api/editing/unmask/declip',
        payload: { wavBase64: wav.toString('base64'), threshold: 0.98 },
      });
      expect(declipRes.statusCode).toBe(200);
      expect(declipRes.json().metrics.mode).toBe('declip');

      const derevRes = await app.inject({
        method: 'POST',
        url: '/api/editing/unmask/dereverb',
        payload: { wavBase64: wav.toString('base64'), strength: 0.5 },
      });
      expect(derevRes.statusCode).toBe(200);
      expect(derevRes.json().metrics.mode).toBe('dereverb');

      const flatRemoved = await app.inject({
        method: 'POST',
        url: '/api/editing/unmask',
        payload: { wavBase64: wav.toString('base64') },
      });
      expect(flatRemoved.statusCode).toBe(404);
    } finally {
      await app.close();
    }
  });
});
