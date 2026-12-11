import { describe, expect, it, vi, beforeEach } from 'vitest';

const cacheMock = vi.hoisted(() => ({
  cacheGet: vi.fn(),
  cacheSet: vi.fn(),
  cached: vi.fn(),
}));

vi.mock('../../databases/cache.js', () => cacheMock);

import { compactWaveForAnalysis, peekCachedRhythm, type Rhythm } from '../../editing/analysis.js';
import { readWave } from '../../editing/audio.js';

function sineWave(freqHz: number, rate: number, durationSec: number, channels = 1): Buffer {
  const frames = Math.round(rate * durationSec);
  const pcm = Buffer.alloc(frames * channels * 2);
  for (let i = 0; i < frames; i++) {
    const sample = Math.round(Math.sin((2 * Math.PI * freqHz * i) / rate) * 24000);
    for (let ch = 0; ch < channels; ch++) {
      pcm.writeInt16LE(sample, (i * channels + ch) * 2);
    }
  }
  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write('WAVE', 8);
  header.write('fmt ', 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(channels, 22);
  header.writeUInt32LE(rate, 24);
  header.writeUInt32LE(rate * channels * 2, 28);
  header.writeUInt16LE(channels * 2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36);
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

function measureRms(wav: Buffer): number {
  const w = readWave(wav);
  let sumSq = 0;
  for (let i = 0; i < w.frames; i++) {
    const v = w.samples.readInt16LE(i * 2) / 32768;
    sumSq += v * v;
  }
  return Math.sqrt(sumSq / w.frames);
}

describe('analysis anti-aliased compaction and cache-only rhythm lookup', () => {
  beforeEach(() => {
    vi.resetAllMocks();
  });

  it('downsamples 48kHz stereo to 22.05kHz mono preserving passband while attenuating out-of-band alias tones', () => {
    const passband = compactWaveForAnalysis(sineWave(440, 48000, 0.5, 2));
    const parsedPass = readWave(passband);
    expect(parsedPass.rate).toBe(22050);
    expect(parsedPass.channels).toBe(1);
    expect(parsedPass.bits).toBe(16);
    const passRms = measureRms(passband);
    expect(passRms).toBeGreaterThan(0.45);

    // 18 kHz is well above the 11.025 kHz Nyquist of 22.05 kHz and would fold back to 4.05 kHz without FIR anti-aliasing
    const stopband = compactWaveForAnalysis(sineWave(18000, 48000, 0.5, 2));
    const stopRms = measureRms(stopband);
    const attenuationDb = 20 * Math.log10(passRms / Math.max(stopRms, 1e-9));
    expect(attenuationDb).toBeGreaterThan(40);
  });

  it('returns cached Rhythm (including keyScale & keyConfidence) from peekCachedRhythm without invoking librosa', async () => {
    const fixture: Rhythm = {
      bpm: 124,
      pulseBpm: 124,
      meter: 4,
      keyScale: 'A minor',
      keyConfidence: 0.82,
      durationSec: 120,
      beats: [],
      bars: [],
      hits: [],
      segments: [],
    };
    cacheMock.cacheGet.mockResolvedValueOnce(fixture);

    const hit = await peekCachedRhythm('https://pub.r2.dev/songs/track.wav');
    expect(hit).toEqual(fixture);
    expect(cacheMock.cacheGet).toHaveBeenCalledWith('analysis:rhythm:url:https://pub.r2.dev/songs/track.wav|bpm=auto|m=4', expect.any(Number));
    expect(cacheMock.cached).not.toHaveBeenCalled();

    cacheMock.cacheGet.mockResolvedValueOnce(undefined);
    expect(await peekCachedRhythm('https://pub.r2.dev/songs/uncached.wav')).toBeNull();
    expect(await peekCachedRhythm('')).toBeNull();
  });
});
