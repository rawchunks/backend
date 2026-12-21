import { describe, expect, it } from 'vitest';
import { composeEdit, decodeWave, spliceWave, readWave, sliceWave, padWave, insertGapWave, mixWaves, extractWavBipolarPeaks, matchLoudness } from '../../editing/audio.js';
import { encodeFlacFromPcmInline } from '../../editing/codec.js';

function wave(samples: number[], rate = 8, channels = 1): Buffer {
  const data = Buffer.alloc(44 + samples.length * 2);
  data.write('RIFF'); data.writeUInt32LE(data.length - 8, 4); data.write('WAVE', 8); data.write('fmt ', 12);
  data.writeUInt32LE(16, 16); data.writeUInt16LE(1, 20); data.writeUInt16LE(channels, 22); data.writeUInt32LE(rate, 24);
  data.writeUInt32LE(rate * channels * 2, 28); data.writeUInt16LE(channels * 2, 32); data.writeUInt16LE(16, 34);
  data.write('data', 36); data.writeUInt32LE(samples.length * 2, 40);
  samples.forEach((sample, index) => data.writeInt16LE(sample, 44 + index * 2));
  return data;
}

describe('deterministic sample composition for reviewable edits', () => {
  it('preserves summed float samples and unchanged PCM values in a committed composition', async () => {
    const source = wave([8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192]);
    const generated = Buffer.alloc(44 + 8 * 4);
    source.copy(generated, 0, 0, 44);
    generated.writeUInt32LE(generated.length - 8, 4);
    generated.writeUInt16LE(3, 20); generated.writeUInt32LE(32, 28);
    generated.writeUInt16LE(4, 32); generated.writeUInt16LE(32, 34); generated.writeUInt32LE(32, 40);
    for (let index = 0; index < 8; index++) generated.writeFloatLE(1.5, 44 + index * 4);
    const result = readWave(await composeEdit(source, generated, {start:.25,end:.75}, .25, true));
    expect(result.format).toBe(3);
    expect(Array.from({length:8}, (_,index) => result.samples.readFloatLE(index * 4))).toEqual([.25,.25,1.5,1.5,1.5,1.5,.25,.25]);
  });
  it('extracts only the selected samples and merges compact audio at its timeline position', () => {
    const source = wave([1, 2, 3, 4, 5, 6, 7, 8]);
    const section = sliceWave(source, { start: .25, end: .75 });
    expect(readWave(section).duration).toBe(.5);
    const result = spliceWave(wave([9, 9, 9, 9, 9, 9, 9, 9]), section, { start: .25, end: .75 }, 0);
    expect(Array.from({ length: 8 }, (_, index) => readWave(result).samples.readInt16LE(index * 2))).toEqual([9, 9, 3, 4, 5, 6, 9, 9]);
  });
  it.each([{ start: -1, end: .5 }, { start: 0, end: 2 }, { start: .5, end: .5 }])('rejects invalid extraction interval %j', region => {
    expect(() => sliceWave(wave([1, 2, 3, 4, 5, 6, 7, 8]), region)).toThrow('interval');
  });
  it('preserves original samples outside the selected region even if the worker changes every sample', () => {
    const source = wave([1, 2, 3, 4, 5, 6, 7, 8]); const generated = wave([9, 9, 9, 9, 9, 9, 9, 9]);
    const result = spliceWave(source, generated, { start: .25, end: .75 });
    expect(Array.from({ length: 8 }, (_, index) => readWave(result).samples.readInt16LE(index * 2))).toEqual([1, 2, 9, 9, 9, 9, 7, 8]);
  });
  it('retains all original frames and appends only the explicit outpaint interval', () => {
    const result = spliceWave(wave([1, 2, 3, 4]), wave([9, 9, 9, 9, 5, 6, 7, 8]), { start: .5, end: 1 });
    expect(readWave(result).duration).toBe(1);
    expect(Array.from({ length: 8 }, (_, index) => readWave(result).samples.readInt16LE(index * 2))).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });
  it('extends source audio with silence while preserving its original samples and format', () => {
    const source = wave([1, 2, 3, 4]);
    const padded = readWave(padWave(source, 1));
    expect(padded.duration).toBe(1);
    expect(padded.formatChunk).toEqual(readWave(source).formatChunk);
    expect(Array.from({ length: 8 }, (_, index) => padded.samples.readInt16LE(index * 2))).toEqual([1, 2, 3, 4, 0, 0, 0, 0]);
  });
  it('rounds extension to a complete audio frame', () => {
    expect(readWave(padWave(wave([1, 2, 3, 4]), .51)).frames).toBe(5);
  });
  it.each([NaN, Infinity, -.1, .25])('rejects invalid extension duration %s', duration => {
    expect(() => padWave(wave([1, 2, 3, 4]), duration)).toThrow('duration');
  });
  it('rejects a shortened worker output rather than truncating the original', () => {
    expect(() => spliceWave(wave([1, 2, 3, 4, 5, 6, 7, 8]), wave([9, 9]), { start: .25, end: .75 })).toThrow('cover');
  });
  it('rejects mismatched sample formats before composition', () => {
    expect(() => spliceWave(wave([1, 2, 3, 4]), wave([9, 9, 9, 9], 16), { start: 0, end: .25 })).toThrow('format');
  });
  it('rejects truncated RIFF input', () => {
    expect(() => readWave(wave([1, 2, 3]).subarray(0, 47))).toThrow();
  });
  it('extracts normalized bipolar peaks and duration directly from WAV bytes', () => {
    const source = wave([16384, -8192, 0, 32767], 4, 1);
    const peaks = extractWavBipolarPeaks(source, 2);
    expect(peaks.duration).toBe(1);
    expect(peaks.maxs[0]).toBeCloseTo(0.5, 3);
    expect(peaks.mins[0]).toBeCloseTo(-0.25, 3);
    expect(peaks.maxs[1]).toBeCloseTo(32767 / 32768, 3);
    expect(peaks.mins[1]).toBe(0);
  });

  it('matches quiet generated AI audio RMS loudness to reference with soft-knee peak limiting', () => {
    const sr = 1000;
    const refSamples = Array.from({ length: sr }, (_, i) => Math.round(Math.sin((2 * Math.PI * 10 * i) / sr) * 16384)); // ~0.5 peak, 0.353 RMS
    const quietGenSamples = Array.from({ length: sr }, (_, i) => Math.round(Math.sin((2 * Math.PI * 10 * i) / sr) * 8192)); // -6 dB quieter
    const matched = readWave(matchLoudness(wave(quietGenSamples, sr, 1), wave(refSamples, sr, 1)));
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i < matched.frames; i++) {
      const v = matched.samples.readInt16LE(i * 2) / 32768;
      sumSq += v * v;
      if (Math.abs(v) > peak) peak = Math.abs(v);
    }
    const rms = Math.sqrt(sumSq / matched.frames);
    expect(rms).toBeCloseTo(0.5 / Math.SQRT2, 2);
    expect(peak).toBeLessThanOrEqual(0.971);
  });

  it('keeps silent generated audio silent without amplifying noise floor', () => {
    const sr = 100;
    const ref = wave(Array.from({ length: sr }, () => 16000), sr, 1);
    const silent = wave(new Array(sr).fill(0), sr, 1);
    const result = matchLoudness(silent, ref);
    expect(result).toEqual(silent);
  });

  it('applies soft-knee peak protection when boosting high-crest material', () => {
    const sr = 1000;
    const ref = wave(Array.from({ length: sr }, (_, i) => Math.round(Math.sin((2 * Math.PI * 5 * i) / sr) * 26000)), sr, 1);
    const spiky = Array.from({ length: sr }, (_, i) => (i % 50 === 0 ? 28000 : Math.round(Math.sin((2 * Math.PI * 5 * i) / sr) * 8000)));
    const matched = readWave(matchLoudness(wave(spiky, sr, 1), ref));
    let peak = 0;
    for (let i = 0; i < matched.frames; i++) {
      const v = Math.abs(matched.samples.readInt16LE(i * 2) / 32768);
      if (v > peak) peak = v;
    }
    expect(peak).toBeLessThanOrEqual(0.975);
    expect(peak).toBeGreaterThan(0.89);
  });

  it('inserts an exact silence gap mid-song and shifts tail frames without altering prefix or tail samples', () => {
    const source = wave([10, 20, 30, 40, 50, 60, 70, 80], 4, 1); // 2.0s @ 4 Hz
    const gapped = readWave(insertGapWave(source, 1.0, 0.5)); // insert 2 zero frames at frame 4
    expect(gapped.duration).toBe(2.5);
    expect(Array.from({ length: gapped.frames }, (_, i) => gapped.samples.readInt16LE(i * 2))).toEqual([
      10, 20, 30, 40, 0, 0, 50, 60, 70, 80,
    ]);
    expect(() => insertGapWave(source, -0.1, 0.5)).toThrow();
    expect(() => insertGapWave(source, 2.5, 0.5)).toThrow();
    expect(() => insertGapWave(source, 1.0, 0)).toThrow();
  });

  it('ramps regional matchLoudness gain smoothly with raised-cosine boundaries and keeps outside samples bit-exact', () => {
    const sr = 1000;
    const ref = wave(Array.from({ length: sr }, () => 16000), sr, 1);
    const gen = wave(Array.from({ length: sr }, () => 4000), sr, 1);
    const matched = readWave(matchLoudness(gen, ref, {
      genRegion: { start: 0.2, end: 0.8 },
      refRegion: { start: 0.2, end: 0.8 },
      applyRegion: { start: 0.2, end: 0.8 },
      rampSec: 0.025,
      targetRatio: 1.0,
    }));
    // Outside [0.2, 0.8] untouched
    expect(matched.samples.readInt16LE(199 * 2)).toBe(4000);
    expect(matched.samples.readInt16LE(801 * 2)).toBe(4000);
    // Deep inside region boosted toward reference (~16000)
    expect(matched.samples.readInt16LE(500 * 2)).toBeGreaterThan(15000);
    // Smooth cosine ramp at boundary: no 1-sample cliff > 1200 (vs raw step jump of 12000!)
    let maxStep = 0;
    for (let i = 195; i <= 235; i++) {
      const step = Math.abs(matched.samples.readInt16LE(i * 2) - matched.samples.readInt16LE((i - 1) * 2));
      if (step > maxStep) maxStep = step;
    }
    expect(maxStep).toBeLessThan(1200);
  });

  it('applies proportional peak-safe headroom scaling in mixWaves without hard clipping', async () => {
    const sr = 100;
    const stem = wave(Array.from({ length: sr }, (_, i) => Math.round(Math.sin((2 * Math.PI * 3 * i) / sr) * 26000)), sr, 1);
    const mixed = readWave(await mixWaves([stem, stem, stem]));
    let peak = 0;
    let clippedSamples = 0;
    for (let i = 0; i < mixed.frames; i++) {
      const v = Math.abs(mixed.samples.readInt16LE(i * 2) / 32768);
      if (v > peak) peak = v;
      if (v >= 0.995) clippedSamples++;
    }
    expect(peak).toBeLessThanOrEqual(0.985);
    expect(peak).toBeGreaterThan(0.95);
    expect(clippedSamples).toBe(0);
  });

  it('vectorizes Float32 WAV matchLoudness with regional raised-cosine ramps and soft-knee peak ceiling', () => {
    const floatWav = (samples: number[], rate = 1000, channels = 1): Buffer => {
      const data = Buffer.alloc(44 + samples.length * 4);
      data.write('RIFF'); data.writeUInt32LE(data.length - 8, 4); data.write('WAVE', 8); data.write('fmt ', 12);
      data.writeUInt32LE(16, 16); data.writeUInt16LE(3, 20); data.writeUInt16LE(channels, 22); data.writeUInt32LE(rate, 24);
      data.writeUInt32LE(rate * channels * 4, 28); data.writeUInt16LE(channels * 4, 32); data.writeUInt16LE(32, 34);
      data.write('data', 36); data.writeUInt32LE(samples.length * 4, 40);
      samples.forEach((s, i) => data.writeFloatLE(s, 44 + i * 4));
      return data;
    };
    const sr = 1000;
    const ref = floatWav(Array.from({ length: sr }, (_, i) => Math.sin((2 * Math.PI * 10 * i) / sr) * 0.5), sr, 1);
    const gen = floatWav(Array.from({ length: sr }, (_, i) => Math.sin((2 * Math.PI * 10 * i) / sr) * 0.125), sr, 1);
    const matched = readWave(matchLoudness(gen, ref, {
      genRegion: { start: 0.2, end: 0.8 },
      refRegion: { start: 0.2, end: 0.8 },
      applyRegion: { start: 0.2, end: 0.8 },
      rampSec: 0.025,
      targetRatio: 1.0,
    }));
    // Outside region untouched
    expect(matched.samples.readFloatLE(100 * 4)).toBeCloseTo(Math.sin((2 * Math.PI * 10 * 100) / sr) * 0.125, 5);
    // Inside region boosted 4x toward 0.5 peak
    let innerPeak = 0;
    for (let i = 300; i < 700; i++) {
      innerPeak = Math.max(innerPeak, Math.abs(matched.samples.readFloatLE(i * 4)));
    }
    expect(innerPeak).toBeCloseTo(0.5, 2);
  });

  it('decodes FLAC via WASM libflac into exact 16-bit PCM WAV when requested', async () => {
    const sr = 48000;
    const frames = 2400;
    const left = new Float32Array(frames);
    const right = new Float32Array(frames);
    for (let i = 0; i < frames; i++) {
      left[i] = Math.sin((2 * Math.PI * 440 * i) / sr) * 0.5;
      right[i] = Math.cos((2 * Math.PI * 880 * i) / sr) * 0.25;
    }
    const flacBytes = await encodeFlacFromPcmInline({ left, right, channels: 2, sampleRate: sr }, 16);
    expect(flacBytes.subarray(0, 4).toString('ascii')).toBe('fLaC');

    const decoded = await decodeWave(flacBytes, { format: 1, bits: 16 });
    const parsed = readWave(decoded);
    expect(parsed.format).toBe(1);
    expect(parsed.bits).toBe(16);
    expect(parsed.channels).toBe(2);
    expect(parsed.rate).toBe(sr);
    expect(parsed.frames).toBe(frames);
    expect(parsed.samples.readInt16LE(100 * 4) / 32768).toBeCloseTo(left[100], 3);
    expect(parsed.samples.readInt16LE(100 * 4 + 2) / 32768).toBeCloseTo(right[100], 3);

    // 24-bit FLAC WASM decode path too
    const flac24 = await encodeFlacFromPcmInline({ left, right, channels: 2, sampleRate: sr }, 24);
    const decoded24 = await decodeWave(flac24, { format: 1, bits: 16 });
    const parsed24 = readWave(decoded24);
    expect(parsed24.format).toBe(1);
    expect(parsed24.bits).toBe(16);
    expect(parsed24.samples.readInt16LE(100 * 4) / 32768).toBeCloseTo(left[100], 3);

    // Already-matching 16-bit WAV returns immediately without re-encoding
    expect(await decodeWave(decoded, { format: 1, bits: 16 })).toBe(decoded);
  });
});
