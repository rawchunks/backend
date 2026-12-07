import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { readSong, readUser } from '../databases/guard.js';
import { readAudio, stageToR2 } from '../storage/r2.js';
import { decodeWave, encodeWave, readSample, readWave, type Wave } from './audio.js';
import { canonicalUrl } from './lineage.js';
import { audioUrlSchema } from './schema.js';

export type UnmaskMode = 'declip' | 'dereverb' | 'band' | 'bandwidth';

export interface UnmaskMetrics {
  mode: UnmaskMode;
  sampleRate: number;
  channels: number;
  durationSec: number;
  region: { startSec: number; endSec: number; lowHz: number; highHz: number };
  clippedSamplesFixed?: number;
  peakBeforeDb: number;
  peakAfterDb: number;
  nullResidualDb?: number;
}

const unmaskBaseFields = {
  songId: z.string().min(1).optional(),
  audioUrl: audioUrlSchema.optional(),
  wavBase64: z.string().min(1).optional(),
  startSec: z.number().finite().min(0).default(0),
  endSec: z.number().finite().positive().optional(),
  persist: z.boolean().default(false),
};

export const unmaskDeclipSchema = z.object({
  ...unmaskBaseFields,
  threshold: z.number().finite().min(0.7).max(0.9999).default(0.985),
});

export const unmaskDereverbSchema = z.object({
  ...unmaskBaseFields,
  lowHz: z.number().finite().min(20).max(24000).default(200),
  highHz: z.number().finite().min(40).max(24000).default(4000),
  strength: z.number().finite().min(0).max(1).default(0.65),
});

export const unmaskBandSchema = z.object({
  ...unmaskBaseFields,
  lowHz: z.number().finite().min(20).max(24000).default(200),
  highHz: z.number().finite().min(40).max(24000).default(4000),
  gainDb: z.number().finite().min(-48).max(18).default(-18),
});

export const unmaskBandwidthSchema = z.object({
  ...unmaskBaseFields,
  cutoffHz: z.number().finite().min(2000).max(18000).default(8000),
  strength: z.number().finite().min(0).max(1).default(0.4),
});

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function ampToDb(amp: number): number {
  return round3(20 * Math.log10(Math.max(1e-7, amp)));
}

function writeChannelSamples(wave: Wave, channelData: Float64Array[]): Buffer {
  const out = Buffer.alloc(wave.frames * wave.frameBytes);
  const bytesPerSample = wave.bits / 8;
  const scale = wave.format === 1 && wave.bits !== 8 ? 2 ** (wave.bits - 1) : 1;
  for (let f = 0; f < wave.frames; f++) {
    for (let ch = 0; ch < wave.channels; ch++) {
      const offset = (f * wave.channels + ch) * bytesPerSample;
      const v = Math.max(-1, Math.min(1, channelData[ch][f]));
      if (wave.format === 3) {
        if (wave.bits === 64) out.writeDoubleLE(v, offset);
        else out.writeFloatLE(v, offset);
      } else if (wave.bits === 8) {
        out[offset] = Math.max(0, Math.min(255, Math.round(v * 128 + 128)));
      } else {
        const iv = Math.max(-scale, Math.min(scale - 1, Math.round(v * scale)));
        out.writeIntLE(iv, offset, bytesPerSample);
      }
    }
  }
  return encodeWave(wave, out);
}

function readChannelSamples(wave: Wave): Float64Array[] {
  const channels = Array.from({ length: wave.channels }, () => new Float64Array(wave.frames));
  for (let f = 0; f < wave.frames; f++) {
    for (let ch = 0; ch < wave.channels; ch++) {
      channels[ch][f] = readSample(wave, f, ch);
    }
  }
  return channels;
}

function measurePeak(channels: Float64Array[]): number {
  let peak = 0;
  for (const ch of channels) {
    for (let i = 0; i < ch.length; i++) {
      const a = Math.abs(ch[i]);
      if (a > peak) peak = a;
    }
  }
  return peak;
}

/** In-place radix-2 Cooley-Tukey FFT/IFFT (size must be power of 2). */
function fftRadix2(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const angle = (sign * 2 * Math.PI) / len;
    const wStepR = Math.cos(angle);
    const wStepI = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let wr = 1;
      let wi = 0;
      for (let j = 0; j < half; j++) {
        const uR = re[i + j];
        const uI = im[i + j];
        const vR = re[i + j + half] * wr - im[i + j + half] * wi;
        const vI = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j] = uR + vR;
        im[i + j] = uI + vI;
        re[i + j + half] = uR - vR;
        im[i + j + half] = uI - vI;
        const nextWr = wr * wStepR - wi * wStepI;
        wi = wr * wStepI + wi * wStepR;
        wr = nextWr;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

/** COLA Hann-windowed STFT/ISTFT processor (N=1024, hop=256, 75% overlap). */
function processChannelStft(
  input: Float64Array,
  rate: number,
  startFrame: number,
  endFrame: number,
  transformFrame: (re: Float64Array, im: Float64Array, frameIndex: number, binHz: number) => void,
): Float64Array {
  const n = 1024;
  const hop = 256;
  const binHz = rate / n;
  const win = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / n));
  }

  const out = new Float64Array(input);
  const segLen = Math.max(0, endFrame - startFrame);
  if (segLen < 16) return out;

  const accum = new Float64Array(segLen + n);
  const norm = new Float64Array(segLen + n);
  const re = new Float64Array(n);
  const im = new Float64Array(n);

  let frameIdx = 0;
  for (let pos = 0; pos < segLen + hop; pos += hop) {
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < n; i++) {
      const srcIdx = startFrame + pos - hop + i;
      const sample = srcIdx >= 0 && srcIdx < input.length ? input[srcIdx] : 0;
      re[i] = sample * win[i];
    }
    fftRadix2(re, im, false);
    transformFrame(re, im, frameIdx++, binHz);
    fftRadix2(re, im, true);
    for (let i = 0; i < n; i++) {
      const dst = pos - hop + i;
      if (dst >= 0 && dst < segLen) {
        accum[dst] += re[i] * win[i];
        norm[dst] += win[i] * win[i];
      }
    }
  }

  const fadeLen = Math.min(Math.round(0.015 * rate), Math.floor(segLen / 4));
  for (let i = 0; i < segLen; i++) {
    const processed = norm[i] > 1e-8 ? accum[i] / norm[i] : input[startFrame + i];
    let blend = 1.0;
    if (fadeLen > 1 && i < fadeLen) {
      blend = 0.5 * (1 - Math.cos((Math.PI * (i + 1)) / (fadeLen + 1)));
    } else if (fadeLen > 1 && segLen - 1 - i < fadeLen) {
      blend = 0.5 * (1 - Math.cos((Math.PI * (segLen - i)) / (fadeLen + 1)));
    }
    out[startFrame + i] = input[startFrame + i] * (1 - blend) + processed * blend;
  }
  return out;
}

/** Reconstruct clipped waveform spans using cubic Hermite interpolation + headroom protection. */
export function declipWave(
  wavBuffer: Buffer,
  options: { startSec?: number; endSec?: number; threshold?: number } = {},
): { target: Buffer; residual: Buffer; metrics: UnmaskMetrics } {
  const wave = readWave(wavBuffer);
  const channels = readChannelSamples(wave);
  const startSec = Math.max(0, options.startSec ?? 0);
  const endSec = Math.min(wave.duration, options.endSec ?? wave.duration);
  const startFrame = Math.floor(startSec * wave.rate);
  const endFrame = Math.min(wave.frames, Math.ceil(endSec * wave.rate));
  const threshold = options.threshold ?? 0.985;
  const peakBefore = measurePeak(channels);

  const restored = channels.map((ch) => new Float64Array(ch));
  let fixedCount = 0;

  for (let c = 0; c < restored.length; c++) {
    const data = restored[c];
    let i = startFrame;
    while (i < endFrame) {
      if (Math.abs(data[i]) >= threshold) {
        const spanStart = i;
        while (i < endFrame && Math.abs(data[i]) >= threshold) i++;
        const spanEnd = i;
        const spanLen = spanEnd - spanStart;
        if (spanLen >= 2 && spanStart >= 2 && spanEnd + 1 < wave.frames) {
          const y0 = data[spanStart - 1];
          const m0 = y0 - data[spanStart - 2];
          const y1 = data[spanEnd];
          const m1 = data[spanEnd + 1] - y1;
          const total = spanLen + 1;
          for (let k = 1; k <= spanLen; k++) {
            const t = k / total;
            const t2 = t * t;
            const t3 = t2 * t;
            const h00 = 2 * t3 - 3 * t2 + 1;
            const h10 = t3 - 2 * t2 + t;
            const h01 = -2 * t3 + 3 * t2;
            const h11 = t3 - t2;
            data[spanStart + k - 1] = h00 * y0 + h10 * m0 * total + h01 * y1 + h11 * m1 * total;
            fixedCount++;
          }
        }
      } else {
        i++;
      }
    }
  }

  // Soft peak headroom scaling if reconstructed crests exceed 0.98
  const rawPeakAfter = measurePeak(restored);
  if (rawPeakAfter > 0.98) {
    const scale = 0.98 / rawPeakAfter;
    for (const ch of restored) {
      for (let f = 0; f < ch.length; f++) ch[f] *= scale;
    }
  }
  const residual = channels.map((orig, c) => {
    const diff = new Float64Array(orig.length);
    for (let f = 0; f < orig.length; f++) diff[f] = orig[f] - restored[c][f];
    return diff;
  });

  return {
    target: writeChannelSamples(wave, restored),
    residual: writeChannelSamples(wave, residual),
    metrics: {
      mode: 'declip',
      sampleRate: wave.rate,
      channels: wave.channels,
      durationSec: round3(wave.duration),
      region: { startSec: round3(startSec), endSec: round3(endSec), lowHz: 20, highHz: Math.round(wave.rate / 2) },
      clippedSamplesFixed: fixedCount,
      peakBeforeDb: ampToDb(peakBefore),
      peakAfterDb: ampToDb(measurePeak(restored)),
    },
  };
}

/** Spectral late-reverb suppression inside [startSec, endSec] x [lowHz, highHz]. */
export function dereverbWave(
  wavBuffer: Buffer,
  options: { startSec?: number; endSec?: number; lowHz?: number; highHz?: number; strength?: number } = {},
): { target: Buffer; residual: Buffer; metrics: UnmaskMetrics } {
  const wave = readWave(wavBuffer);
  const channels = readChannelSamples(wave);
  const startSec = Math.max(0, options.startSec ?? 0);
  const endSec = Math.min(wave.duration, options.endSec ?? wave.duration);
  const lowHz = Math.max(20, options.lowHz ?? 150);
  const highHz = Math.min(wave.rate * 0.5, Math.max(lowHz + 20, options.highHz ?? wave.rate * 0.48));
  const strength = Math.max(0, Math.min(1, options.strength ?? 0.65));
  const startFrame = Math.floor(startSec * wave.rate);
  const endFrame = Math.min(wave.frames, Math.ceil(endSec * wave.rate));
  const peakBefore = measurePeak(channels);

  const restored = channels.map((ch) => {
    const tailPower = new Float64Array(513);
    const decay = 0.86;
    return processChannelStft(ch, wave.rate, startFrame, endFrame, (re, im, _frameIdx, binHz) => {
      const n = re.length;
      const half = n >> 1;
      for (let k = 0; k <= half; k++) {
        const freq = k * binHz;
        const mag2 = re[k] * re[k] + im[k] * im[k];
        const prevTail = tailPower[k];
        tailPower[k] = decay * prevTail + (1 - decay) * mag2;
        if (freq < lowHz || freq > highHz) continue;
        const reverbEst = prevTail * strength * 0.9;
        const gain = Math.max(0.08, Math.min(1, (mag2 - reverbEst) / Math.max(1e-12, mag2)));
        re[k] *= gain;
        im[k] *= gain;
        if (k > 0 && k < half) {
          re[n - k] *= gain;
          im[n - k] *= gain;
        }
      }
    });
  });

  const residual = channels.map((orig, c) => {
    const diff = new Float64Array(orig.length);
    for (let f = 0; f < orig.length; f++) diff[f] = orig[f] - restored[c][f];
    return diff;
  });

  return {
    target: writeChannelSamples(wave, restored),
    residual: writeChannelSamples(wave, residual),
    metrics: {
      mode: 'dereverb',
      sampleRate: wave.rate,
      channels: wave.channels,
      durationSec: round3(wave.duration),
      region: { startSec: round3(startSec), endSec: round3(endSec), lowHz, highHz },
      peakBeforeDb: ampToDb(peakBefore),
      peakAfterDb: ampToDb(measurePeak(restored)),
    },
  };
}

/**
 * Phase-exact time-frequency band unmasking over [startSec, endSec] x [lowHz, highHz],
 * producing paired `target` + `residual` WAVs whose sum reconstructs original audio.
 */
export function unmaskBandWave(
  wavBuffer: Buffer,
  options: { startSec?: number; endSec?: number; lowHz: number; highHz: number; gainDb?: number } = { lowHz: 200, highHz: 4000 },
): { target: Buffer; residual: Buffer; metrics: UnmaskMetrics } {
  const wave = readWave(wavBuffer);
  const channels = readChannelSamples(wave);
  const startSec = Math.max(0, options.startSec ?? 0);
  const endSec = Math.min(wave.duration, options.endSec ?? wave.duration);
  const lowHz = Math.max(20, options.lowHz);
  const highHz = Math.min(wave.rate * 0.5, Math.max(lowHz + 20, options.highHz));
  const linearGain = Math.pow(10, (options.gainDb ?? -18) / 20);
  const startFrame = Math.floor(startSec * wave.rate);
  const endFrame = Math.min(wave.frames, Math.ceil(endSec * wave.rate));
  const peakBefore = measurePeak(channels);

  const featherHz = Math.max(40, (highHz - lowHz) * 0.08);
  const targetCh = channels.map((ch) =>
    processChannelStft(ch, wave.rate, startFrame, endFrame, (re, im, _frameIdx, binHz) => {
      const n = re.length;
      const half = n >> 1;
      for (let k = 0; k <= half; k++) {
        const freq = k * binHz;
        let mask = 0;
        if (freq >= lowHz && freq <= highHz) {
          mask = 1;
        } else if (freq >= lowHz - featherHz && freq < lowHz) {
          mask = 0.5 * (1 - Math.cos((Math.PI * (freq - (lowHz - featherHz))) / featherHz));
        } else if (freq > highHz && freq <= highHz + featherHz) {
          mask = 0.5 * (1 + Math.cos((Math.PI * (freq - highHz)) / featherHz));
        }
        if (mask <= 0) continue;
        const g = 1 + (linearGain - 1) * mask;
        re[k] *= g;
        im[k] *= g;
        if (k > 0 && k < half) {
          re[n - k] *= g;
          im[n - k] *= g;
        }
      }
    }),
  );

  // Exact phase-complementary residual: target + residual == original
  const residualCh = channels.map((orig, c) => {
    const res = new Float64Array(orig.length);
    for (let f = 0; f < orig.length; f++) res[f] = orig[f] - targetCh[c][f];
    return res;
  });

  // Measure quantized null-sum error
  const targetBuf = writeChannelSamples(wave, targetCh);
  const residualBuf = writeChannelSamples(wave, residualCh);
  const tWave = readWave(targetBuf);
  const rWave = readWave(residualBuf);
  let errSq = 0;
  let totalCount = 0;
  for (let f = 0; f < wave.frames; f++) {
    for (let c = 0; c < wave.channels; c++) {
      const err = readSample(tWave, f, c) + readSample(rWave, f, c) - readSample(wave, f, c);
      errSq += err * err;
      totalCount++;
    }
  }
  const nullRms = Math.sqrt(errSq / Math.max(1, totalCount));

  return {
    target: targetBuf,
    residual: residualBuf,
    metrics: {
      mode: 'band',
      sampleRate: wave.rate,
      channels: wave.channels,
      durationSec: round3(wave.duration),
      region: { startSec: round3(startSec), endSec: round3(endSec), lowHz, highHz },
      peakBeforeDb: ampToDb(peakBefore),
      peakAfterDb: ampToDb(measurePeak(targetCh)),
      nullResidualDb: ampToDb(nullRms),
    },
  };
}

/** Harmonic upper-band spectral restoration above `cutoffHz`. */
export function restoreBandwidthWave(
  wavBuffer: Buffer,
  options: { startSec?: number; endSec?: number; cutoffHz?: number; strength?: number } = {},
): { target: Buffer; residual: Buffer; metrics: UnmaskMetrics } {
  const wave = readWave(wavBuffer);
  const channels = readChannelSamples(wave);
  const startSec = Math.max(0, options.startSec ?? 0);
  const endSec = Math.min(wave.duration, options.endSec ?? wave.duration);
  const cutoffHz = Math.min(wave.rate * 0.45, Math.max(2000, options.cutoffHz ?? 8000));
  const strength = Math.max(0, Math.min(1, options.strength ?? 0.4));
  const startFrame = Math.floor(startSec * wave.rate);
  const endFrame = Math.min(wave.frames, Math.ceil(endSec * wave.rate));
  const peakBefore = measurePeak(channels);

  const restored = channels.map((ch) =>
    processChannelStft(ch, wave.rate, startFrame, endFrame, (re, im, _frameIdx, binHz) => {
      const n = re.length;
      const half = n >> 1;
      const startBin = Math.max(2, Math.floor(cutoffHz / binHz));
      for (let k = startBin; k < half; k++) {
        const srcBin = Math.max(1, Math.floor(k / 2));
        const srcMag = Math.hypot(re[srcBin], im[srcBin]);
        const curMag = Math.hypot(re[k], im[k]);
        if (srcMag > curMag * 1.2) {
          const phase = Math.atan2(im[srcBin], re[srcBin]) * 2;
          const addMag = (srcMag - curMag) * strength * 0.35 * (1 - (k - startBin) / Math.max(1, half - startBin));
          re[k] += Math.cos(phase) * addMag;
          im[k] += Math.sin(phase) * addMag;
          re[n - k] = re[k];
          im[n - k] = -im[k];
        }
      }
    }),
  );

  const residual = channels.map((orig, c) => {
    const diff = new Float64Array(orig.length);
    for (let f = 0; f < orig.length; f++) diff[f] = orig[f] - restored[c][f];
    return diff;
  });

  return {
    target: writeChannelSamples(wave, restored),
    residual: writeChannelSamples(wave, residual),
    metrics: {
      mode: 'bandwidth',
      sampleRate: wave.rate,
      channels: wave.channels,
      durationSec: round3(wave.duration),
      region: { startSec: round3(startSec), endSec: round3(endSec), lowHz: cutoffHz, highHz: Math.round(wave.rate / 2) },
      peakBeforeDb: ampToDb(peakBefore),
      peakAfterDb: ampToDb(measurePeak(restored)),
    },
  };
}

async function resolveUnmaskWave(
  request: Parameters<typeof readSong>[0],
  body: { songId?: string; audioUrl?: string; wavBase64?: string },
): Promise<Buffer> {
  let resolvedUrl = body.audioUrl ? canonicalUrl(body.audioUrl) : undefined;
  if (body.songId) {
    const { song } = await readSong(request, body.songId, { allowRole: 'editor' });
    if (!resolvedUrl) resolvedUrl = canonicalUrl(song.url);
  } else {
    readUser(request);
  }
  if (body.wavBase64) return decodeWave(Buffer.from(body.wavBase64, 'base64'));
  if (resolvedUrl) return decodeWave((await readAudio(resolvedUrl)).buffer);
  throw Object.assign(new Error('Audio source (songId, audioUrl, or wavBase64) is required'), { statusCode: 400 });
}

async function formatUnmaskResponse(
  output: { target: Buffer; residual: Buffer; metrics: UnmaskMetrics },
  persist: boolean,
) {
  if (persist) {
    const opId = randomUUID();
    const [targetAudioUrl, residualAudioUrl] = await Promise.all([
      stageToR2('versions', `edits/unmask-${opId}-target.wav`, output.target, 'audio/wav'),
      stageToR2('versions', `edits/unmask-${opId}-residual.wav`, output.residual, 'audio/wav'),
    ]);
    return { metrics: output.metrics, targetAudioUrl, residualAudioUrl };
  }
  return {
    metrics: output.metrics,
    targetWavBase64: output.target.toString('base64'),
    residualWavBase64: output.residual.toString('base64'),
  };
}

export const unmaskEditingRoutes: FastifyPluginAsync = async (fastify) => {
  fastify.post('/unmask/declip', async (request, reply) => {
    try {
      const body = unmaskDeclipSchema.parse(request.body);
      const wavBuffer = await resolveUnmaskWave(request, body);
      const output = declipWave(wavBuffer, {
        startSec: body.startSec,
        endSec: body.endSec,
        threshold: body.threshold,
      });
      return reply.send(await formatUnmaskResponse(output, body.persist));
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Declip restoration failed',
      });
    }
  });

  fastify.post('/unmask/dereverb', async (request, reply) => {
    try {
      const body = unmaskDereverbSchema.parse(request.body);
      const wavBuffer = await resolveUnmaskWave(request, body);
      const output = dereverbWave(wavBuffer, {
        startSec: body.startSec,
        endSec: body.endSec,
        lowHz: body.lowHz,
        highHz: body.highHz,
        strength: body.strength,
      });
      return reply.send(await formatUnmaskResponse(output, body.persist));
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Dereverb restoration failed',
      });
    }
  });

  fastify.post('/unmask/band', async (request, reply) => {
    try {
      const body = unmaskBandSchema.parse(request.body);
      const wavBuffer = await resolveUnmaskWave(request, body);
      const output = unmaskBandWave(wavBuffer, {
        startSec: body.startSec,
        endSec: body.endSec,
        lowHz: body.lowHz,
        highHz: body.highHz,
        gainDb: body.gainDb,
      });
      return reply.send(await formatUnmaskResponse(output, body.persist));
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Band unmasking failed',
      });
    }
  });

  fastify.post('/unmask/bandwidth', async (request, reply) => {
    try {
      const body = unmaskBandwidthSchema.parse(request.body);
      const wavBuffer = await resolveUnmaskWave(request, body);
      const output = restoreBandwidthWave(wavBuffer, {
        startSec: body.startSec,
        endSec: body.endSec,
        cutoffHz: body.cutoffHz,
        strength: body.strength,
      });
      return reply.send(await formatUnmaskResponse(output, body.persist));
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Bandwidth restoration failed',
      });
    }
  });
};
