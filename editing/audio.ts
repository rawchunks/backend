import { isMainThread } from 'node:worker_threads';
import { decodeToWave, extractAudioPeaks, type Target } from './codec.js';
import { isDspPoolInline, resolveCompiledWorkerPath } from './pool.js';

export interface Wave {
  format: number;
  channels: number;
  rate: number;
  bits: number;
  frameBytes: number;
  frames: number;
  duration: number;
  formatChunk: Buffer;
  samples: Buffer;
}

export function readWave(data: Buffer): Wave {
  if (data.length < 44 || data.toString('ascii', 0, 4) !== 'RIFF' || data.toString('ascii', 8, 12) !== 'WAVE') throw new Error('Invalid RIFF WAV audio');
  let formatChunk: Buffer | undefined, samples: Buffer | undefined;
  for (let offset = 12; offset + 8 <= data.length;) {
    const name = data.toString('ascii', offset, offset + 4), length = data.readUInt32LE(offset + 4);
    const end = offset + 8 + length;
    if (end > data.length) throw new Error('Truncated WAV chunk');
    if (name === 'fmt ') formatChunk = data.subarray(offset + 8, end);
    if (name === 'data') samples = data.subarray(offset + 8, end);
    offset = end + length % 2;
  }
  if (!formatChunk || formatChunk.length < 16 || !samples?.length) throw new Error('WAV format and samples are required');
  let format = formatChunk.readUInt16LE(0);
  if (format === 0xfffe && formatChunk.length >= 40) format = formatChunk.readUInt16LE(24);
  const channels = formatChunk.readUInt16LE(2), rate = formatChunk.readUInt32LE(4), frameBytes = formatChunk.readUInt16LE(12), bits = formatChunk.readUInt16LE(14);
  if (![1, 3].includes(format) || !channels || !rate || !(format === 3 ? [32, 64] : [8, 16, 24, 32]).includes(bits) || frameBytes !== channels * bits / 8 || samples.length % frameBytes) throw new Error('Unsupported WAV sample format');
  const frames = samples.length / frameBytes;
  return { format, channels, rate, bits, frameBytes, frames, duration: frames / rate, formatChunk, samples };
}

export function encodeWave(format: Pick<Wave, 'formatChunk'>, samples: Buffer): Buffer {
  const fmtLength = format.formatChunk.length, fmtPadding = fmtLength % 2;
  const header = Buffer.alloc(28 + fmtLength + fmtPadding);
  header.write('RIFF'); header.writeUInt32LE(header.length + samples.length - 8, 4); header.write('WAVE', 8);
  header.write('fmt ', 12); header.writeUInt32LE(fmtLength, 16); format.formatChunk.copy(header, 20);
  header.write('data', 20 + fmtLength + fmtPadding); header.writeUInt32LE(samples.length, 24 + fmtLength + fmtPadding);
  return Buffer.concat([header, samples]);
}

export function encodeMono16Wave(pcm: Buffer, rate: number): Buffer {
  const header = Buffer.alloc(44);
  header.write('RIFF', 0, 'ascii');
  header.writeUInt32LE(36 + pcm.length, 4);
  header.write('WAVE', 8, 'ascii');
  header.write('fmt ', 12, 'ascii');
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(rate, 24);
  header.writeUInt32LE(rate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36, 'ascii');
  header.writeUInt32LE(pcm.length, 40);
  return Buffer.concat([header, pcm]);
}

function floatWave(data: Buffer): Buffer {
  const source = readWave(data);
  if (source.format === 3 && source.bits === 32) return data;
  const samples = Buffer.alloc(source.frames * source.channels * 4);
  for (let index = 0; index < source.frames * source.channels; index++) {
    const offset = index * source.bits / 8;
    const value = source.format === 3 ? source.samples.readDoubleLE(offset)
      : source.bits === 8 ? (source.samples[offset] - 128) / 128
      : source.samples.readIntLE(offset, source.bits / 8) / 2 ** (source.bits - 1);
    samples.writeFloatLE(value, index * 4);
  }
  const formatChunk = Buffer.alloc(16);
  formatChunk.writeUInt16LE(3, 0); formatChunk.writeUInt16LE(source.channels, 2);
  formatChunk.writeUInt32LE(source.rate, 4); formatChunk.writeUInt32LE(source.rate * source.channels * 4, 8);
  formatChunk.writeUInt16LE(source.channels * 4, 12); formatChunk.writeUInt16LE(32, 14);
  return encodeWave({ ...source, formatChunk }, samples);
}

export function sliceWave(data: Buffer, region: { start: number; end: number }): Buffer {
  const source = readWave(data);
  const latentStepToleranceSec = source.rate >= 1000 ? 0.05 : 0;
  if (!Number.isFinite(region.start) || !Number.isFinite(region.end) || region.start < 0 || region.end <= region.start || region.end > source.duration + latentStepToleranceSec) throw new Error('Invalid extract audio interval');
  const startFrame = Math.min(source.frames, Math.round(region.start * source.rate)), endFrame = Math.min(source.frames, Math.round(region.end * source.rate));
  if (endFrame <= startFrame) throw new Error('Invalid extract audio interval');
  return encodeWave(source, source.samples.subarray(startFrame * source.frameBytes, endFrame * source.frameBytes));
}

export function padWave(data: Buffer, duration: number): Buffer {
  const source = readWave(data);
  if (!Number.isFinite(duration) || duration < source.duration) throw new Error('Invalid extension duration');
  const samples = Buffer.alloc(Math.ceil(duration * source.rate) * source.frameBytes, source.format === 1 && source.bits === 8 ? 128 : 0);
  source.samples.copy(samples);
  return encodeWave(source, samples);
}

export function silentWave(data: Buffer): Buffer {
  const source = readWave(data);
  const samples = Buffer.alloc(source.samples.length, source.format === 1 && source.bits === 8 ? 128 : 0);
  return encodeWave(source, samples);
}

export function insertGapWave(data: Buffer, atSec: number, gapSec: number): Buffer {
  const source = readWave(data);
  if (!Number.isFinite(atSec) || !Number.isFinite(gapSec) || atSec < 0 || atSec > source.duration || gapSec <= 0) {
    throw new Error('Invalid insertion point or gap duration');
  }
  const splitFrame = Math.min(source.frames, Math.round(atSec * source.rate));
  const gapFrames = Math.max(1, Math.round(gapSec * source.rate));
  const totalFrames = source.frames + gapFrames;
  const samples = Buffer.alloc(totalFrames * source.frameBytes, source.format === 1 && source.bits === 8 ? 128 : 0);
  const splitByte = splitFrame * source.frameBytes;
  const tailTargetByte = (splitFrame + gapFrames) * source.frameBytes;
  source.samples.copy(samples, 0, 0, splitByte);
  source.samples.copy(samples, tailTargetByte, splitByte, source.samples.length);
  return encodeWave(source, samples);
}

export function readSample(wave: Wave, frame: number, channel: number, buf: Buffer = wave.samples): number {
  const bytesPerSample = wave.bits / 8;
  const offset = (frame * wave.channels + channel) * bytesPerSample;
  if (wave.format === 3) return wave.bits === 64 ? buf.readDoubleLE(offset) : buf.readFloatLE(offset);
  if (wave.bits === 8) return (buf[offset] - 128) / 128;
  return buf.readIntLE(offset, bytesPerSample) / 2 ** (wave.bits - 1);
}

function writeSampleValue(wave: Wave, buf: Buffer, frame: number, channel: number, value: number): void {
  const bytesPerSample = wave.bits / 8;
  const offset = (frame * wave.channels + channel) * bytesPerSample;
  const clamped = Math.max(-1, Math.min(1, value));
  if (wave.format === 3) {
    if (wave.bits === 64) buf.writeDoubleLE(clamped, offset);
    else buf.writeFloatLE(clamped, offset);
    return;
  }
  if (wave.bits === 8) {
    buf[offset] = Math.max(0, Math.min(255, Math.round(clamped * 128 + 128)));
    return;
  }
  const scale = 2 ** (wave.bits - 1);
  const intVal = Math.max(-scale, Math.min(scale - 1, Math.round(clamped * scale)));
  buf.writeIntLE(intVal, offset, bytesPerSample);
}

export function spliceWave(sourceData: Buffer, generatedData: Buffer, region: { start: number; end: number }, offset = region.start, crossfadeSec = 0.025): Buffer {
  const source = readWave(sourceData), generated = readWave(generatedData);
  if ([source.format, source.channels, source.rate, source.bits].some((value, index) => value !== [generated.format, generated.channels, generated.rate, generated.bits][index])) throw new Error('Source and generated WAV format must match');
  if (!Number.isFinite(region.start) || !Number.isFinite(region.end) || region.start < 0 || region.end <= region.start || region.start > source.duration) throw new Error('Invalid edit audio interval');
  const startFrame = Math.round(region.start * source.rate);
  let endFrame = Math.round(region.end * source.rate);
  const generatedStart = Math.round(offset * source.rate);
  let generatedEnd = generatedStart + endFrame - startFrame;
  const latentStepTolerance = Math.floor(source.rate * 0.05);
  if (generated.frames < generatedEnd && generatedEnd - generated.frames <= latentStepTolerance && generated.frames > generatedStart) {
    generatedEnd = generated.frames;
    endFrame = startFrame + (generatedEnd - generatedStart);
  }
  if (!Number.isFinite(offset) || offset < 0 || generated.frames < generatedEnd) throw new Error('Generated audio does not cover the selected edit interval');
  const frames = Math.max(source.frames, endFrame), samples = Buffer.alloc(frames * source.frameBytes);
  source.samples.copy(samples);
  generated.samples.copy(samples, startFrame * source.frameBytes, generatedStart * source.frameBytes, generatedEnd * source.frameBytes);

  const regionFrames = endFrame - startFrame;
  const maxCf = source.rate >= 1000 && crossfadeSec > 0 ? Math.min(Math.round(crossfadeSec * source.rate), Math.floor(regionFrames / 4)) : 0;
  if (maxCf > 0) {
    const leftCf = startFrame > 0 ? Math.min(maxCf, startFrame, source.frames - startFrame) : 0;
    for (let i = 0; i < leftCf; i++) {
      const theta = (0.5 * Math.PI * (i + 1)) / (leftCf + 1);
      const srcGain = Math.cos(theta);
      const genGain = Math.sin(theta);
      const sFrame = startFrame + i;
      const gFrame = generatedStart + i;
      for (let ch = 0; ch < source.channels; ch++) {
        const srcVal = readSample(source, sFrame, ch);
        const genVal = readSample(generated, gFrame, ch);
        writeSampleValue(source, samples, sFrame, ch, srcGain * srcVal + genGain * genVal);
      }
    }
    const rightCf = endFrame < source.frames ? Math.min(maxCf, source.frames - endFrame, regionFrames) : 0;
    for (let i = 0; i < rightCf; i++) {
      const theta = (0.5 * Math.PI * (i + 1)) / (rightCf + 1);
      const genGain = Math.cos(theta);
      const srcGain = Math.sin(theta);
      const sFrame = endFrame - rightCf + i;
      const gFrame = generatedEnd - rightCf + i;
      for (let ch = 0; ch < source.channels; ch++) {
        const srcVal = readSample(source, sFrame, ch);
        const genVal = readSample(generated, gFrame, ch);
        writeSampleValue(source, samples, sFrame, ch, srcGain * srcVal + genGain * genVal);
      }
    }
  }
  return encodeWave(source, samples);
}

async function transcode(data: Buffer, target?: Target): Promise<Buffer> {
  return decodeToWave(data, target);
}

export async function decodeWave(data: Buffer, target?: Target): Promise<Buffer> {
  try {
    const wave = readWave(data);
    if (
      !target ||
      ((target.format === undefined || wave.format === target.format) &&
        (target.bits === undefined || wave.bits === target.bits) &&
        (target.channels === undefined || wave.channels === target.channels) &&
        (target.rate === undefined || wave.rate === target.rate))
    ) {
      return data;
    }
  } catch {
    // Non-WAV input falls through to codec decode below.
  }
  return transcode(data, target);
}

const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

function measureWaveRmsAndPeak(
  wave: Wave,
  region?: { start: number; end: number }
): { rms: number; peak: number } {
  if (wave.frames <= 0 || wave.channels <= 0) return { rms: 0, peak: 0 };
  const startFrame = region
    ? Math.max(0, Math.min(wave.frames, Math.floor(Math.max(0, region.start) * wave.rate)))
    : 0;
  const endFrame = region
    ? Math.max(startFrame, Math.min(wave.frames, Math.ceil(Math.max(0, region.end) * wave.rate)))
    : wave.frames;
  const span = endFrame - startFrame;
  if (span <= 0) return { rms: 0, peak: 0 };
  const stride = Math.max(1, Math.floor(span / 48000));
  const gate = 0.00316; // -50 dBFS noise floor gate so silence does not skew RMS down
  let sumSq = 0;
  let activeCount = 0;
  let peak = 0;
  const channels = wave.channels;

  if (IS_LITTLE_ENDIAN && wave.format === 1 && wave.bits === 16 && (wave.samples.byteOffset & 1) === 0) {
    const view = new Int16Array(wave.samples.buffer, wave.samples.byteOffset, wave.frames * channels);
    const invScale = 1 / 32768;
    const step = stride * channels;
    const endIdx = endFrame * channels;
    for (let base = startFrame * channels; base < endIdx; base += step) {
      for (let ch = 0; ch < channels; ch++) {
        const raw = view[base + ch];
        const a = (raw < 0 ? -raw : raw) * invScale;
        if (a > peak) peak = a;
        if (a >= gate) {
          sumSq += a * a;
          activeCount++;
        }
      }
    }
  } else if (IS_LITTLE_ENDIAN && wave.format === 3 && wave.bits === 32 && (wave.samples.byteOffset & 3) === 0) {
    const view = new Float32Array(wave.samples.buffer, wave.samples.byteOffset, wave.frames * channels);
    const step = stride * channels;
    const endIdx = endFrame * channels;
    for (let base = startFrame * channels; base < endIdx; base += step) {
      for (let ch = 0; ch < channels; ch++) {
        const raw = view[base + ch];
        const a = raw < 0 ? -raw : raw;
        if (a > peak) peak = a;
        if (a >= gate) {
          sumSq += a * a;
          activeCount++;
        }
      }
    }
  } else {
    for (let frame = startFrame; frame < endFrame; frame += stride) {
      for (let ch = 0; ch < channels; ch++) {
        const a = Math.abs(readSample(wave, frame, ch));
        if (a > peak) peak = a;
        if (a >= gate) {
          sumSq += a * a;
          activeCount++;
        }
      }
    }
  }

  return {
    rms: activeCount > 0 ? Math.sqrt(sumSq / activeCount) : 0,
    peak,
  };
}

export interface Activity {
  durationSec: number;
  activeSec: number;
  peakDbfs: number;
  rmsDbfs: number;
}

const ACTIVITY_FRAME_SEC = 0.1;
const ACTIVITY_GATE_LINEAR = 10 ** (-45 / 20);
const ACTIVITY_GATE_SQ = ACTIVITY_GATE_LINEAR * ACTIVITY_GATE_LINEAR;

function linearToDbfs(value: number): number {
  return value > 0 ? 20 * Math.log10(value) : -Infinity;
}

/**
 * Measures duration, active vocal/audio duration (100 ms frames exceeding -45 dBFS RMS),
 * peak dBFS, and overall RMS dBFS directly from a PCM/IEEE-float WAV buffer.
 */
export function analyzeWaveActivity(data: Buffer): Activity {
  const wave = readWave(data);
  if (wave.frames <= 0 || wave.channels <= 0 || wave.rate <= 0) {
    return { durationSec: 0, activeSec: 0, peakDbfs: -Infinity, rmsDbfs: -Infinity };
  }

  const channels = wave.channels;
  const totalFrames = wave.frames;
  const windowFrames = Math.max(1, Math.round(wave.rate * ACTIVITY_FRAME_SEC));
  let activeFrames = 0;
  let peak = 0;
  let totalSumSq = 0;
  let totalSamples = 0;

  if (IS_LITTLE_ENDIAN && wave.format === 1 && wave.bits === 16 && (wave.samples.byteOffset & 1) === 0) {
    const view = new Int16Array(wave.samples.buffer, wave.samples.byteOffset, totalFrames * channels);
    const invScale = 1 / 32768;
    for (let wStart = 0; wStart < totalFrames; wStart += windowFrames) {
      const wEnd = Math.min(totalFrames, wStart + windowFrames);
      const startIdx = wStart * channels;
      const endIdx = wEnd * channels;
      let winSumSq = 0;
      for (let idx = startIdx; idx < endIdx; idx++) {
        const s = view[idx] * invScale;
        const abs = s < 0 ? -s : s;
        if (abs > peak) peak = abs;
        winSumSq += s * s;
      }
      const winCount = endIdx - startIdx;
      totalSumSq += winSumSq;
      totalSamples += winCount;
      if (winCount > 0 && winSumSq / winCount >= ACTIVITY_GATE_SQ) {
        activeFrames += wEnd - wStart;
      }
    }
  } else if (IS_LITTLE_ENDIAN && wave.format === 3 && wave.bits === 32 && (wave.samples.byteOffset & 3) === 0) {
    const view = new Float32Array(wave.samples.buffer, wave.samples.byteOffset, totalFrames * channels);
    for (let wStart = 0; wStart < totalFrames; wStart += windowFrames) {
      const wEnd = Math.min(totalFrames, wStart + windowFrames);
      const startIdx = wStart * channels;
      const endIdx = wEnd * channels;
      let winSumSq = 0;
      for (let idx = startIdx; idx < endIdx; idx++) {
        const s = view[idx];
        const abs = s < 0 ? -s : s;
        if (abs > peak) peak = abs;
        winSumSq += s * s;
      }
      const winCount = endIdx - startIdx;
      totalSumSq += winSumSq;
      totalSamples += winCount;
      if (winCount > 0 && winSumSq / winCount >= ACTIVITY_GATE_SQ) {
        activeFrames += wEnd - wStart;
      }
    }
  } else {
    for (let wStart = 0; wStart < totalFrames; wStart += windowFrames) {
      const wEnd = Math.min(totalFrames, wStart + windowFrames);
      let winSumSq = 0;
      let winCount = 0;
      for (let frame = wStart; frame < wEnd; frame++) {
        for (let ch = 0; ch < channels; ch++) {
          const s = readSample(wave, frame, ch);
          const abs = s < 0 ? -s : s;
          if (abs > peak) peak = abs;
          winSumSq += s * s;
          winCount++;
        }
      }
      totalSumSq += winSumSq;
      totalSamples += winCount;
      if (winCount > 0 && winSumSq / winCount >= ACTIVITY_GATE_SQ) {
        activeFrames += wEnd - wStart;
      }
    }
  }

  const rms = totalSamples > 0 ? Math.sqrt(totalSumSq / totalSamples) : 0;
  return {
    durationSec: wave.duration,
    activeSec: activeFrames / wave.rate,
    peakDbfs: linearToDbfs(peak),
    rmsDbfs: linearToDbfs(rms),
  };
}

export interface LoudnessMatchOptions {
  genRegion?: { start: number; end: number };
  refRegion?: { start: number; end: number };
  applyRegion?: { start: number; end: number };
  rampSec?: number;
  targetRatio?: number;
  maxGain?: number;
  minGain?: number;
}

/**
 * Matches noise-gated RMS loudness of a generated WAV buffer against a reference WAV buffer,
 * applying smooth raised-cosine boundary ramps when scoped to a region and transparent
 * soft-knee true-peak protection (-1.0 dBFS knee, -0.26 dBFS ceiling).
 */
export function matchLoudness(
  generatedData: Buffer,
  referenceData: Buffer,
  options: LoudnessMatchOptions = {}
): Buffer {
  const gen = readWave(generatedData);
  const ref = readWave(referenceData);
  const genStats = measureWaveRmsAndPeak(gen, options.genRegion);
  if (genStats.rms <= 0.003) return generatedData;

  let refStats = measureWaveRmsAndPeak(ref, options.refRegion);
  if (refStats.rms <= 0.003 && options.refRegion) {
    refStats = measureWaveRmsAndPeak(ref);
  }
  if (refStats.rms <= 0.003) return generatedData;

  const targetRatio = options.targetRatio ?? 1.0;
  const minGain = options.minGain ?? 0.5;
  const maxGain = options.maxGain ?? 4.0;
  const rawGain = (refStats.rms * targetRatio) / genStats.rms;
  const gain = Math.max(minGain, Math.min(maxGain, rawGain));
  if (Math.abs(gain - 1.0) < 0.03) return generatedData;

  const startFrame = options.applyRegion
    ? Math.max(0, Math.min(gen.frames, Math.floor(Math.max(0, options.applyRegion.start) * gen.rate)))
    : 0;
  const endFrame = options.applyRegion
    ? Math.max(startFrame, Math.min(gen.frames, Math.ceil(Math.max(0, options.applyRegion.end) * gen.rate)))
    : gen.frames;
  const span = endFrame - startFrame;
  const rampSec = options.applyRegion ? (options.rampSec ?? 0.025) : 0;
  const rampFrames =
    gen.rate >= 1000 && rampSec > 0 && span > 0
      ? Math.min(Math.round(rampSec * gen.rate), Math.floor(span / 4))
      : 0;
  const leftRamp = startFrame > 0 ? rampFrames : 0;
  const rightRamp = endFrame < gen.frames ? rampFrames : 0;
  const flatStartFrame = startFrame + leftRamp;
  const flatEndFrame = endFrame - rightRamp;

  const knee = 0.891;    // -1.0 dBFS
  const ceiling = 0.97;  // -0.26 dBFS
  const headroom = ceiling - knee;
  const invHeadroom = 1 / headroom;
  const channels = gen.channels;

  // Allocate an 8-byte aligned copy for zero-overhead Int16Array / Float32Array in-place vectorization
  const outSamples = Buffer.allocUnsafeSlow(gen.samples.length);
  gen.samples.copy(outSamples);

  if (IS_LITTLE_ENDIAN && gen.format === 1 && gen.bits === 16) {
    const view = new Int16Array(outSamples.buffer, outSamples.byteOffset, gen.frames * channels);
    const scale = 32768;
    const invScale = 1 / scale;
    const processInt16Frame = (frame: number, effGain: number) => {
      const base = frame * channels;
      const softThreshold = (knee * scale) / effGain;
      for (let ch = 0; ch < channels; ch++) {
        const s = view[base + ch];
        const absS = s < 0 ? -s : s;
        if (absS <= softThreshold) {
          const v = Math.round(s * effGain);
          view[base + ch] = v < -32768 ? -32768 : v > 32767 ? 32767 : v;
        } else {
          const scaled = s * invScale * effGain;
          const absVal = scaled < 0 ? -scaled : scaled;
          const limited = (scaled < 0 ? -1 : 1) * (knee + headroom * Math.tanh((absVal - knee) * invHeadroom));
          const intVal = Math.round(limited * scale);
          view[base + ch] = intVal < -32768 ? -32768 : intVal > 32767 ? 32767 : intVal;
        }
      }
    };

    for (let frame = startFrame; frame < flatStartFrame; frame++) {
      const alpha = 0.5 * (1 - Math.cos((Math.PI * (frame - startFrame + 1)) / (leftRamp + 1)));
      processInt16Frame(frame, 1 + (gain - 1) * alpha);
    }

    if (flatEndFrame > flatStartFrame) {
      const softThreshold = (knee * scale) / gain;
      const flatStartIdx = flatStartFrame * channels;
      const flatEndIdx = flatEndFrame * channels;
      for (let idx = flatStartIdx; idx < flatEndIdx; idx++) {
        const s = view[idx];
        const absS = s < 0 ? -s : s;
        if (absS <= softThreshold) {
          const v = Math.round(s * gain);
          view[idx] = v < -32768 ? -32768 : v > 32767 ? 32767 : v;
        } else {
          const scaled = s * invScale * gain;
          const absVal = scaled < 0 ? -scaled : scaled;
          const limited = (scaled < 0 ? -1 : 1) * (knee + headroom * Math.tanh((absVal - knee) * invHeadroom));
          const intVal = Math.round(limited * scale);
          view[idx] = intVal < -32768 ? -32768 : intVal > 32767 ? 32767 : intVal;
        }
      }
    }

    for (let frame = flatEndFrame; frame < endFrame; frame++) {
      const alpha = 0.5 * (1 - Math.cos((Math.PI * (endFrame - frame)) / (rightRamp + 1)));
      processInt16Frame(frame, 1 + (gain - 1) * alpha);
    }

    return encodeWave(gen, outSamples);
  }

  if (IS_LITTLE_ENDIAN && gen.format === 3 && gen.bits === 32) {
    const view = new Float32Array(outSamples.buffer, outSamples.byteOffset, gen.frames * channels);
    const processFloat32Frame = (frame: number, effGain: number) => {
      const base = frame * channels;
      const softThreshold = knee / effGain;
      for (let ch = 0; ch < channels; ch++) {
        const s = view[base + ch];
        const absS = s < 0 ? -s : s;
        if (absS <= softThreshold) {
          const v = s * effGain;
          view[base + ch] = v < -1 ? -1 : v > 1 ? 1 : v;
        } else {
          const scaled = s * effGain;
          const absVal = scaled < 0 ? -scaled : scaled;
          const limited = (scaled < 0 ? -1 : 1) * (knee + headroom * Math.tanh((absVal - knee) * invHeadroom));
          view[base + ch] = limited < -1 ? -1 : limited > 1 ? 1 : limited;
        }
      }
    };

    for (let frame = startFrame; frame < flatStartFrame; frame++) {
      const alpha = 0.5 * (1 - Math.cos((Math.PI * (frame - startFrame + 1)) / (leftRamp + 1)));
      processFloat32Frame(frame, 1 + (gain - 1) * alpha);
    }

    if (flatEndFrame > flatStartFrame) {
      const softThreshold = knee / gain;
      const flatStartIdx = flatStartFrame * channels;
      const flatEndIdx = flatEndFrame * channels;
      for (let idx = flatStartIdx; idx < flatEndIdx; idx++) {
        const s = view[idx];
        const absS = s < 0 ? -s : s;
        if (absS <= softThreshold) {
          const v = s * gain;
          view[idx] = v < -1 ? -1 : v > 1 ? 1 : v;
        } else {
          const scaled = s * gain;
          const absVal = scaled < 0 ? -scaled : scaled;
          const limited = (scaled < 0 ? -1 : 1) * (knee + headroom * Math.tanh((absVal - knee) * invHeadroom));
          view[idx] = limited < -1 ? -1 : limited > 1 ? 1 : limited;
        }
      }
    }

    for (let frame = flatEndFrame; frame < endFrame; frame++) {
      const alpha = 0.5 * (1 - Math.cos((Math.PI * (endFrame - frame)) / (rightRamp + 1)));
      processFloat32Frame(frame, 1 + (gain - 1) * alpha);
    }

    return encodeWave(gen, outSamples);
  }

  for (let frame = startFrame; frame < endFrame; frame++) {
    let effGain = gain;
    const fromStart = frame - startFrame;
    const fromEnd = endFrame - 1 - frame;
    if (leftRamp > 0 && fromStart < leftRamp) {
      const alpha = 0.5 * (1 - Math.cos((Math.PI * (fromStart + 1)) / (leftRamp + 1)));
      effGain = 1 + (gain - 1) * alpha;
    } else if (rightRamp > 0 && fromEnd < rightRamp) {
      const alpha = 0.5 * (1 - Math.cos((Math.PI * (fromEnd + 1)) / (rightRamp + 1)));
      effGain = 1 + (gain - 1) * alpha;
    }
    for (let ch = 0; ch < channels; ch++) {
      let val = readSample(gen, frame, ch) * effGain;
      const absVal = Math.abs(val);
      if (absVal > knee) {
        val = Math.sign(val) * (knee + headroom * Math.tanh((absVal - knee) * invHeadroom));
      }
      writeSampleValue(gen, outSamples, frame, ch, val);
    }
  }
  return encodeWave(gen, outSamples);
}

export async function composeEdit(
  sourceData: Buffer,
  generatedData: Buffer,
  region: { start: number; end: number },
  offset = region.start,
  floating = false,
  crossfadeSec = 0.025,
): Promise<Buffer> {
  let sourceDataWave = await decodeWave(sourceData), source = readWave(sourceDataWave);
  if (floating && (source.format !== 3 || source.bits !== 32)) {
    sourceDataWave = floatWave(sourceDataWave);
    source = readWave(sourceDataWave);
  }
  let generatedDataWave = await decodeWave(generatedData), generated = readWave(generatedDataWave);
  if (floating && source.rate === generated.rate && source.channels === generated.channels) {
    generatedDataWave = floatWave(generatedDataWave);
    generated = readWave(generatedDataWave);
  }
  if ([source.format, source.channels, source.rate, source.bits].some((value, index) => value !== [generated.format, generated.channels, generated.rate, generated.bits][index])) generatedDataWave = await transcode(generatedData, source);
  return spliceWave(sourceDataWave, generatedDataWave, region, offset, crossfadeSec);
}

export async function mixWaves(buffers: Buffer[]): Promise<Buffer> {
  if (!buffers.length) throw new Error('At least one audio buffer is required to mix');
  const firstDecoded = await decodeWave(buffers[0]);
  if (buffers.length === 1) return firstDecoded;
  const base = readWave(firstDecoded);
  const waves: Wave[] = [base];
  let maxFrames = base.frames;
  for (let i = 1; i < buffers.length; i++) {
    let decoded = await decodeWave(buffers[i]);
    let wave = readWave(decoded);
    if ([base.format, base.channels, base.rate, base.bits].some((value, idx) => value !== [wave.format, wave.channels, wave.rate, wave.bits][idx])) {
      decoded = await transcode(buffers[i], base);
      wave = readWave(decoded);
    }
    waves.push(wave);
    if (wave.frames > maxFrames) maxFrames = wave.frames;
  }
  let peak = 0;
  for (let frame = 0; frame < maxFrames; frame++) {
    for (let ch = 0; ch < base.channels; ch++) {
      let sum = 0;
      for (const wave of waves) {
        if (frame < wave.frames) {
          sum += readSample(wave, frame, ch);
        }
      }
      const abs = Math.abs(sum);
      if (abs > peak) peak = abs;
    }
  }
  const headroomScale = peak > 0.98 ? 0.98 / peak : 1.0;
  const samples = Buffer.alloc(maxFrames * base.frameBytes, base.format === 1 && base.bits === 8 ? 128 : 0);
  for (let frame = 0; frame < maxFrames; frame++) {
    for (let ch = 0; ch < base.channels; ch++) {
      let sum = 0;
      for (const wave of waves) {
        if (frame < wave.frames) {
          sum += readSample(wave, frame, ch);
        }
      }
      writeSampleValue(base, samples, frame, ch, sum * headroomScale);
    }
  }
  return encodeWave(base, samples);
}

export function muteWaveRanges(
  data: Buffer,
  ranges: Array<{ start: number; end: number }>,
  crossfadeSec = 0.025,
): Buffer {
  const source = readWave(data);
  const cleaned = ranges
    .filter((r) => Number.isFinite(r.start) && Number.isFinite(r.end) && r.end > r.start)
    .map((r) => ({
      start: Math.max(0, Math.min(source.duration, r.start)),
      end: Math.max(0, Math.min(source.duration, r.end)),
    }))
    .filter((r) => r.end > r.start)
    .sort((a, b) => a.start - b.start);
  if (!cleaned.length) return data;
  const merged: Array<{ start: number; end: number }> = [cleaned[0]];
  for (let i = 1; i < cleaned.length; i++) {
    const prev = merged[merged.length - 1];
    if (cleaned[i].start <= prev.end) {
      prev.end = Math.max(prev.end, cleaned[i].end);
    } else {
      merged.push({ ...cleaned[i] });
    }
  }
  const samples = Buffer.from(source.samples);
  const zeroByte = source.format === 1 && source.bits === 8 ? 128 : 0;
  for (const range of merged) {
    const startFrame = Math.max(0, Math.min(source.frames, Math.round(range.start * source.rate)));
    const endFrame = Math.max(startFrame, Math.min(source.frames, Math.round(range.end * source.rate)));
    const regionFrames = endFrame - startFrame;
    if (regionFrames <= 0) continue;
    const maxCf =
      source.rate >= 1000 && crossfadeSec > 0
        ? Math.min(Math.round(crossfadeSec * source.rate), Math.floor(regionFrames / 4))
        : 0;
    const leftCf = startFrame > 0 ? Math.min(maxCf, startFrame, source.frames - startFrame) : 0;
    const rightCf = endFrame < source.frames ? Math.min(maxCf, source.frames - endFrame, regionFrames) : 0;
    for (let i = 0; i < leftCf; i++) {
      const alpha = 0.5 * (1 - Math.cos((Math.PI * (i + 1)) / (leftCf + 1)));
      const frame = startFrame + i;
      for (let ch = 0; ch < source.channels; ch++) {
        writeSampleValue(source, samples, frame, ch, (1 - alpha) * readSample(source, frame, ch));
      }
    }
    const muteStart = startFrame + leftCf;
    const muteEnd = endFrame - rightCf;
    if (muteEnd > muteStart) {
      samples.fill(zeroByte, muteStart * source.frameBytes, muteEnd * source.frameBytes);
    }
    for (let i = 0; i < rightCf; i++) {
      const alpha = 0.5 * (1 + Math.cos((Math.PI * (i + 1)) / (rightCf + 1)));
      const frame = endFrame - rightCf + i;
      for (let ch = 0; ch < source.channels; ch++) {
        writeSampleValue(source, samples, frame, ch, (1 - alpha) * readSample(source, frame, ch));
      }
    }
  }
  return encodeWave(source, samples);
}

export function extractWavBipolarPeaks(
  data: Buffer,
  numBins = 512
): { mins: number[]; maxs: number[]; duration: number } {
  const wav = readWave(data);
  const count = Math.max(1, Math.min(2048, Math.floor(numBins)));
  const mins = new Array<number>(count).fill(0);
  const maxs = new Array<number>(count).fill(0);
  const frames = wav.frames;
  const channels = wav.channels;

  if (frames > 0 && channels > 0) {
    for (let bin = 0; bin < count; bin++) {
      const start = Math.floor((bin * frames) / count);
      const end = Math.max(start + 1, Math.min(frames, Math.floor(((bin + 1) * frames) / count)));
      const span = end - start;
      const step = Math.max(1, Math.floor(span / 64));
      let minVal = 0;
      let maxVal = 0;
      for (let frame = start; frame < end; frame += step) {
        for (let ch = 0; ch < channels; ch++) {
          const sample = readSample(wav, frame, ch);
          if (sample < minVal) minVal = sample;
          if (sample > maxVal) maxVal = sample;
        }
      }
      mins[bin] = Number(minVal.toFixed(4));
      maxs[bin] = Number(maxVal.toFixed(4));
    }
  }

  return {
    mins,
    maxs,
    duration: Number(wav.duration.toFixed(4)),
  };
}

export async function extractPeaks(
  data: Buffer,
  numBins = 512,
): Promise<{ mins: number[]; maxs: number[]; duration: number }> {
  if (isMainThread && !isDspPoolInline() && resolveCompiledWorkerPath()) {
    return extractAudioPeaks(data, numBins);
  }
  const wav = await decodeWave(data);
  return extractWavBipolarPeaks(wav, numBins);
}

const inMemoryPeaksCache = new Map<string, { mins: number[]; maxs: number[]; duration: number }>();

function peaksKey(url: string, bins = 512): string {
  const sep = url.lastIndexOf('|');
  if (sep > 0) {
    const tail = url.slice(sep + 1);
    const parsed = Number(tail);
    if (tail.length > 0 && Number.isInteger(parsed) && parsed > 0 && String(parsed) === tail) {
      return url;
    }
  }
  return `${url}|${bins}`;
}

export function setInMemoryPeaks(
  url: string,
  peaks: { mins: number[]; maxs: number[]; duration: number },
  bins = 512,
): void {
  if (!url) return;
  const key = peaksKey(url, bins);
  if (inMemoryPeaksCache.has(key)) {
    inMemoryPeaksCache.delete(key);
  } else if (inMemoryPeaksCache.size >= 256) {
    const oldest = inMemoryPeaksCache.keys().next().value;
    if (oldest !== undefined) inMemoryPeaksCache.delete(oldest);
  }
  inMemoryPeaksCache.set(key, peaks);
}

export function getInMemoryPeaks(
  url: string,
  bins = 512,
): { mins: number[]; maxs: number[]; duration: number } | undefined {
  if (!url) return undefined;
  return inMemoryPeaksCache.get(peaksKey(url, bins));
}


