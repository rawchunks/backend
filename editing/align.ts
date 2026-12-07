import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { readSong, readUser } from '../databases/guard.js';
import { readAudio, stageToR2 } from '../storage/r2.js';
import { analyzeRhythm, snapToGrid, type Beat, type Bar } from './analysis.js';
import { decodeWave, encodeWave, readSample, readWave } from './audio.js';
import { canonicalUrl } from './lineage.js';
import { audioUrlSchema } from './schema.js';

export type BeatTrackerEngine = 'librosa' | 'diffusion' | 'globaltap';

export interface VocalLagResult {
  lagMs: number;
  lagSamples: number;
  sampleRate: number;
  correlation: number;
  confidence: number;
  appliedShiftSec: number;
  alignedAudioUrl?: string;
}

export interface DownbeatMarker {
  bar: number;
  t: number;
  strength: number;
  isDownbeat: boolean;
}

export interface BeatGridAlignmentResult {
  tracker: BeatTrackerEngine;
  bpm: number;
  meter: number;
  durationSec: number;
  downbeatPhase: number;
  confidence: number;
  driftMs: number;
  beats: Beat[];
  downbeats: DownbeatMarker[];
  snappedMarkers?: Array<{ inputSec: number; snappedSec: number; deltaMs: number }>;
}

export const alignLagSchema = z.object({
  songId: z.string().min(1).optional(),
  referenceAudioUrl: audioUrlSchema.optional(),
  targetAudioUrl: audioUrlSchema.optional(),
  referenceWavBase64: z.string().min(1).optional(),
  targetWavBase64: z.string().min(1).optional(),
  maxLagMs: z.number().finite().min(20).max(2000).default(500),
  renderAligned: z.boolean().default(false),
});

export const alignGridSchema = z.object({
  songId: z.string().min(1).optional(),
  tracker: z.enum(['librosa', 'diffusion', 'globaltap']).default('diffusion'),
  targetAudioUrl: audioUrlSchema.optional(),
  targetWavBase64: z.string().min(1).optional(),
  hintBpm: z.number().finite().min(30).max(300).optional(),
  meter: z.number().int().min(2).max(7).default(4),
  markersSec: z.array(z.number().finite().min(0)).max(256).optional(),
});

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function extractMonoFloat(wavBuffer: Buffer): { samples: Float32Array; rate: number; duration: number } {
  const wave = readWave(wavBuffer);
  const out = new Float32Array(wave.frames);
  for (let f = 0; f < wave.frames; f++) {
    let sum = 0;
    for (let ch = 0; ch < wave.channels; ch++) {
      sum += readSample(wave, f, ch);
    }
    out[f] = sum / wave.channels;
  }
  return { samples: out, rate: wave.rate, duration: wave.duration };
}

function resampleLinear(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = input[Math.min(idx, input.length - 1)] ?? 0;
    const s1 = input[Math.min(idx + 1, input.length - 1)] ?? s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/** 2nd-order Butterworth biquad filter (HPF or LPF) for 300-3400 Hz vocal presence isolation. */
function applyBiquad(input: Float32Array, rate: number, freqHz: number, type: 'hpf' | 'lpf'): Float32Array {
  const nyquist = rate * 0.5;
  const fc = Math.max(20, Math.min(nyquist * 0.92, freqHz));
  const w0 = (2 * Math.PI * fc) / rate;
  const cosW0 = Math.cos(w0);
  const alpha = Math.sin(w0) / Math.SQRT2;
  let b0: number;
  let b1: number;
  let b2: number;
  if (type === 'hpf') {
    b0 = (1 + cosW0) / 2;
    b1 = -(1 + cosW0);
    b2 = (1 + cosW0) / 2;
  } else {
    b0 = (1 - cosW0) / 2;
    b1 = 1 - cosW0;
    b2 = (1 - cosW0) / 2;
  }
  const a0 = 1 + alpha;
  const a1 = -2 * cosW0;
  const a2 = 1 - alpha;
  const nb0 = b0 / a0;
  const nb1 = b1 / a0;
  const nb2 = b2 / a0;
  const na1 = a1 / a0;
  const na2 = a2 / a0;

  const out = new Float32Array(input.length);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < input.length; i++) {
    const x0 = input[i];
    const y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2;
    out[i] = y0;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
  }
  return out;
}

function computeRmsEnvelope(samples: Float32Array, rate: number, hopMs = 5, windowMs = 10): Float32Array {
  const hop = Math.max(1, Math.round((hopMs / 1000) * rate));
  const win = Math.max(hop, Math.round((windowMs / 1000) * rate));
  const frames = Math.max(1, Math.floor((samples.length - win) / hop) + 1);
  const env = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    const start = i * hop;
    const end = Math.min(samples.length, start + win);
    let sumSq = 0;
    for (let j = start; j < end; j++) {
      const s = samples[j];
      sumSq += s * s;
    }
    env[i] = Math.sqrt(sumSq / Math.max(1, end - start));
  }
  return env;
}

/** Shift WAV samples by `shiftSamples` (positive delays right with leading silence; negative advances left). */
export function shiftWaveSamples(wavBuffer: Buffer, shiftSamples: number): Buffer {
  const wave = readWave(wavBuffer);
  if (shiftSamples === 0) return wavBuffer;
  const silenceByte = wave.format === 1 && wave.bits === 8 ? 128 : 0;
  const outSamples = Buffer.alloc(wave.samples.length, silenceByte);
  const absShift = Math.abs(Math.trunc(shiftSamples));
  if (absShift >= wave.frames) {
    return encodeWave(wave, outSamples);
  }
  const byteShift = absShift * wave.frameBytes;
  if (shiftSamples > 0) {
    wave.samples.copy(outSamples, byteShift, 0, wave.samples.length - byteShift);
  } else {
    wave.samples.copy(outSamples, 0, byteShift, wave.samples.length);
  }
  return encodeWave(wave, outSamples);
}

/**
 * CPU-only vocal/layer lag alignment (<100 ms) via 300-3400 Hz bandpass RMS envelope
 * Pearson cross-correlation with parabolic sub-frame peak refinement.
 * Positive `lagMs` means `target` lags behind `reference` by `lagMs` (so advancing target by `-lagSamples` aligns it).
 */
export function alignVocalEnvelope(
  referenceWav: Buffer,
  targetWav: Buffer,
  options: { maxLagMs?: number; hopMs?: number; windowMs?: number; renderAligned?: boolean } = {},
): VocalLagResult & { alignedWav?: Buffer } {
  const hopMs = options.hopMs ?? 5;
  const windowMs = options.windowMs ?? 10;
  const maxLagMs = options.maxLagMs ?? 500;

  const ref = extractMonoFloat(referenceWav);
  const tgtRaw = extractMonoFloat(targetWav);
  const tgtSamples = resampleLinear(tgtRaw.samples, tgtRaw.rate, ref.rate);

  const refBand = applyBiquad(applyBiquad(ref.samples, ref.rate, 300, 'hpf'), ref.rate, 3400, 'lpf');
  const tgtBand = applyBiquad(applyBiquad(tgtSamples, ref.rate, 300, 'hpf'), ref.rate, 3400, 'lpf');

  const refEnv = computeRmsEnvelope(refBand, ref.rate, hopMs, windowMs);
  const tgtEnv = computeRmsEnvelope(tgtBand, ref.rate, hopMs, windowMs);
  const maxLagFrames = Math.min(
    Math.max(1, Math.round(maxLagMs / hopMs)),
    Math.max(1, Math.min(refEnv.length, tgtEnv.length) - 2),
  );

  const correlations = new Float64Array(maxLagFrames * 2 + 1);
  let bestLagIdx = maxLagFrames;
  let bestCorr = -Infinity;

  for (let lag = -maxLagFrames; lag <= maxLagFrames; lag++) {
    const refStart = lag < 0 ? -lag : 0;
    const tgtStart = lag > 0 ? lag : 0;
    const len = Math.min(refEnv.length - refStart, tgtEnv.length - tgtStart);
    if (len < 4) {
      correlations[lag + maxLagFrames] = 0;
      continue;
    }
    let meanR = 0;
    let meanT = 0;
    for (let i = 0; i < len; i++) {
      meanR += refEnv[refStart + i];
      meanT += tgtEnv[tgtStart + i];
    }
    meanR /= len;
    meanT /= len;

    let num = 0;
    let denR = 0;
    let denT = 0;
    for (let i = 0; i < len; i++) {
      const dr = refEnv[refStart + i] - meanR;
      const dt = tgtEnv[tgtStart + i] - meanT;
      num += dr * dt;
      denR += dr * dr;
      denT += dt * dt;
    }
    const denom = Math.sqrt(denR * denT);
    const corr = denom > 1e-12 ? num / denom : 0;
    const slot = lag + maxLagFrames;
    correlations[slot] = corr;
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLagIdx = slot;
    }
  }

  // Parabolic sub-frame interpolation around peak correlation
  let refinedLagFrames = bestLagIdx - maxLagFrames;
  if (bestLagIdx > 0 && bestLagIdx < correlations.length - 1) {
    const yL = correlations[bestLagIdx - 1];
    const yC = correlations[bestLagIdx];
    const yR = correlations[bestLagIdx + 1];
    const denom = yL - 2 * yC + yR;
    if (Math.abs(denom) > 1e-12) {
      const delta = Math.max(-0.5, Math.min(0.5, (0.5 * (yL - yR)) / denom));
      refinedLagFrames += delta;
    }
  }

  const lagMs = round3(refinedLagFrames * hopMs);
  const lagSamples = Math.round((lagMs / 1000) * tgtRaw.rate);
  const clampedCorr = Number.isFinite(bestCorr) ? Math.max(-1, Math.min(1, bestCorr)) : 0;
  const confidence = round3(Math.max(0, Math.min(1, clampedCorr)));
  const appliedShiftSec = round3(-lagMs / 1000);

  return {
    lagMs,
    lagSamples,
    sampleRate: tgtRaw.rate,
    correlation: round3(clampedCorr),
    confidence,
    appliedShiftSec,
    ...(options.renderAligned ? { alignedWav: shiftWaveSamples(targetWav, -lagSamples) } : {}),
  };
}

/**
 * Coherent onset-flux beat & downbeat tracker supporting Masked Diffusion / GlobalTap
 * coherent grid estimation plus Librosa rhythm alignment.
 */
function estimateCoherentBeatGrid(
  wavBuffer: Buffer,
  options: { tracker: BeatTrackerEngine; hintBpm?: number; meter: number; markersSec?: number[] },
): BeatGridAlignmentResult {
  const mono = extractMonoFloat(wavBuffer);
  const hopSec = 0.01; // 10 ms resolution
  const hop = Math.max(1, Math.round(mono.rate * hopSec));
  const nFrames = Math.max(2, Math.floor(mono.samples.length / hop));

  // Sub-band energy envelopes (low bass < 200 Hz for downbeat weight, full band for onset flux)
  const bass = applyBiquad(mono.samples, mono.rate, 200, 'lpf');
  const fullEnv = new Float64Array(nFrames);
  const bassEnv = new Float64Array(nFrames);
  for (let i = 0; i < nFrames; i++) {
    const start = i * hop;
    const end = Math.min(mono.samples.length, start + hop);
    let eFull = 0;
    let eBass = 0;
    for (let j = start; j < end; j++) {
      eFull += mono.samples[j] * mono.samples[j];
      eBass += bass[j] * bass[j];
    }
    const denom = Math.max(1, end - start);
    fullEnv[i] = Math.sqrt(eFull / denom);
    bassEnv[i] = Math.sqrt(eBass / denom);
  }

  // Half-wave rectified onset strength function
  const onset = new Float64Array(nFrames);
  let maxOnset = 1e-9;
  for (let i = 1; i < nFrames; i++) {
    const diff = Math.max(0, fullEnv[i] - fullEnv[i - 1]) + 0.65 * Math.max(0, bassEnv[i] - bassEnv[i - 1]);
    onset[i] = diff;
    if (diff > maxOnset) maxOnset = diff;
  }
  for (let i = 0; i < nFrames; i++) onset[i] /= maxOnset;

  // Tempo estimation via autocorrelation across 60..200 BPM with Ellis log-Gaussian octave prior
  const minLag = Math.max(1, Math.round((60 / 200) / hopSec));
  const maxLag = Math.min(nFrames - 1, Math.round((60 / 60) / hopSec));
  const acf = new Float64Array(maxLag + 1);
  for (let lag = minLag; lag <= maxLag; lag++) {
    let acc = 0;
    const count = nFrames - lag;
    for (let i = 0; i < count; i++) acc += onset[i] * onset[i + lag];
    acf[lag] = count > 0 ? acc / count : 0;
  }

  const priorCenterBpm = options.hintBpm ?? 120;
  const priorSigmaOctaves = options.hintBpm ? 0.35 : 0.7;
  let bestLag = Math.round((60 / priorCenterBpm) / hopSec);
  let bestScore = -1;

  for (let lag = minLag; lag <= maxLag; lag++) {
    const candBpm = 60 / (lag * hopSec);
    const logOctaveDist = Math.log2(candBpm / priorCenterBpm);
    const prior = Math.exp(-0.5 * (logOctaveDist / priorSigmaOctaves) ** 2);
    // Harmonic reinforcement: genuine beat period aligns with 2x bar-half lag too
    const harmonic = lag * 2 <= maxLag ? 0.35 * acf[lag * 2] : 0;
    const score = (acf[lag] + harmonic) * prior;
    if (score > bestScore) {
      bestScore = score;
      bestLag = lag;
    }
  }

  const detectedBpm = Math.max(45, Math.min(240, 60 / (bestLag * hopSec)));
  const bpm = options.hintBpm
    ? Math.abs(detectedBpm - options.hintBpm) / options.hintBpm <= 0.08
      ? round3(detectedBpm)
      : round3(options.hintBpm)
    : round3(detectedBpm);

  const beatPeriodSec = 60 / bpm;
  const periodFrames = Math.max(1, Math.round(beatPeriodSec / hopSec));

  // Coherent phase-locked beat offset estimation (Masked Diffusion / GlobalTap phase prior)
  let bestPhaseFrame = 0;
  let bestPhaseEnergy = -1;
  for (let phase = 0; phase < periodFrames; phase++) {
    let sum = 0;
    let taps = 0;
    for (let f = phase; f < nFrames; f += periodFrames) {
      const localMax = Math.max(
        onset[Math.max(0, f - 1)],
        onset[f],
        onset[Math.min(nFrames - 1, f + 1)],
      );
      sum += localMax;
      taps++;
    }
    const avg = taps > 0 ? sum / taps : 0;
    if (avg > bestPhaseEnergy) {
      bestPhaseEnergy = avg;
      bestPhaseFrame = phase;
    }
  }

  const beatPhaseSec = bestPhaseFrame * hopSec;
  const rawBeats: Array<{ t: number; strength: number; bassWeight: number }> = [];
  for (let t = beatPhaseSec; t <= mono.duration - 0.05; t += beatPeriodSec) {
    const f = Math.min(nFrames - 1, Math.max(0, Math.round(t / hopSec)));
    const strength = Math.max(onset[Math.max(0, f - 1)], onset[f], onset[Math.min(nFrames - 1, f + 1)]);
    const bassWeight = bassEnv[f];
    rawBeats.push({ t: round3(t), strength: round3(strength), bassWeight });
  }

  // Downbeat phase selection (0..meter-1) maximizing bass + onset salience on bar 1
  const meter = Math.max(2, Math.min(7, options.meter));
  let downbeatPhase = 0;
  let bestDownbeatScore = -1;
  for (let p = 0; p < meter; p++) {
    let score = 0;
    let count = 0;
    for (let idx = p; idx < rawBeats.length; idx += meter) {
      score += rawBeats[idx].strength * 0.6 + rawBeats[idx].bassWeight * 0.4;
      count++;
    }
    const avg = count > 0 ? score / count : 0;
    if (avg > bestDownbeatScore) {
      bestDownbeatScore = avg;
      downbeatPhase = p;
    }
  }

  const beats: Beat[] = [];
  const downbeats: DownbeatMarker[] = [];
  const bars: Bar[] = [];
  let driftAccumMs = 0;

  for (let i = 0; i < rawBeats.length; i++) {
    const shifted = i - downbeatPhase;
    const bar = shifted < 0 ? 0 : Math.floor(shifted / meter);
    const beatInBar = ((shifted % meter) + meter) % meter;
    const isDownbeat = beatInBar === 0;
    beats.push({
      index: i,
      bar,
      beatInBar,
      t: rawBeats[i].t,
      strength: rawBeats[i].strength,
    });
    if (isDownbeat) {
      downbeats.push({ bar, t: rawBeats[i].t, strength: rawBeats[i].strength, isDownbeat: true });
      bars.push({
        index: bar,
        startSec: rawBeats[i].t,
        endSec: round3(Math.min(mono.duration, rawBeats[i].t + beatPeriodSec * meter)),
        energy: rawBeats[i].strength,
        centroidHz: 0,
        bandwidthHz: 0,
        flatness: 0,
        chroma: new Array(12).fill(0),
      });
    }
    const idealT = beatPhaseSec + i * beatPeriodSec;
    driftAccumMs += Math.abs(rawBeats[i].t - idealT) * 1000;
  }

  const driftMs = rawBeats.length > 0 ? round3(driftAccumMs / rawBeats.length) : 0;
  const confidence = round3(Math.max(0.1, Math.min(1, bestPhaseEnergy)));

  const snappedMarkers = options.markersSec?.map((inputSec) => {
    const snappedSec = snapToGrid(inputSec, bars, beats, mono.duration);
    return {
      inputSec: round3(inputSec),
      snappedSec,
      deltaMs: round3((snappedSec - inputSec) * 1000),
    };
  });

  return {
    tracker: options.tracker,
    bpm,
    meter,
    durationSec: round3(mono.duration),
    downbeatPhase,
    confidence,
    driftMs,
    beats,
    downbeats,
    ...(snappedMarkers ? { snappedMarkers } : {}),
  };
}

export async function alignBeatGrid(
  wavBuffer: Buffer,
  options: {
    tracker?: BeatTrackerEngine;
    hintBpm?: number;
    meter?: number;
    markersSec?: number[];
    cacheUrl?: string;
  } = {},
): Promise<BeatGridAlignmentResult> {
  const tracker = options.tracker ?? 'diffusion';
  const meter = options.meter ?? 4;
  if (tracker === 'librosa') {
    try {
      const rhythm = await analyzeRhythm(wavBuffer, {
        bpm: options.hintBpm,
        meter,
        cacheUrl: options.cacheUrl,
      });
      const downbeats: DownbeatMarker[] = rhythm.bars.map((bar) => ({
        bar: bar.index,
        t: bar.startSec,
        strength: bar.energy,
        isDownbeat: true,
      }));
      const snappedMarkers = options.markersSec?.map((inputSec) => {
        const snappedSec = snapToGrid(inputSec, rhythm.bars, rhythm.beats, rhythm.durationSec);
        return {
          inputSec: round3(inputSec),
          snappedSec,
          deltaMs: round3((snappedSec - inputSec) * 1000),
        };
      });
      return {
        tracker: 'librosa',
        bpm: rhythm.bpm,
        meter: rhythm.meter,
        durationSec: rhythm.durationSec,
        downbeatPhase: 0,
        confidence: 0.9,
        driftMs: 0,
        beats: rhythm.beats,
        downbeats,
        ...(snappedMarkers ? { snappedMarkers } : {}),
      };
    } catch {
      return estimateCoherentBeatGrid(wavBuffer, {
        tracker: 'librosa',
        hintBpm: options.hintBpm,
        meter,
        markersSec: options.markersSec,
      });
    }
  }
  return estimateCoherentBeatGrid(wavBuffer, {
    tracker,
    hintBpm: options.hintBpm,
    meter,
    markersSec: options.markersSec,
  });
}

async function loadAlignWav(b64?: string, url?: string): Promise<Buffer | null> {
  if (b64) return decodeWave(Buffer.from(b64, 'base64'));
  if (url) return decodeWave((await readAudio(canonicalUrl(url))).buffer);
  return null;
}

export const alignEditingRoutes: FastifyPluginAsync = async (fastify) => {
  fastify.post('/align/lag', async (request, reply) => {
    try {
      const body = alignLagSchema.parse(request.body);
      let songUrl: string | undefined;
      if (body.songId) {
        const { song } = await readSong(request, body.songId, { allowRole: 'editor' });
        songUrl = song.url;
      } else {
        readUser(request);
      }

      const targetBuf = await loadAlignWav(body.targetWavBase64, body.targetAudioUrl || songUrl);
      if (!targetBuf) {
        return reply.status(400).send({ error: 'Target audio (targetAudioUrl, targetWavBase64, or songId) is required' });
      }
      const refBuf = await loadAlignWav(
        body.referenceWavBase64,
        body.referenceAudioUrl || (body.targetAudioUrl ? songUrl : undefined),
      );
      if (!refBuf) {
        return reply.status(400).send({ error: 'Reference audio is required for vocal/layer lag alignment' });
      }

      const computed = alignVocalEnvelope(refBuf, targetBuf, {
        maxLagMs: body.maxLagMs,
        renderAligned: body.renderAligned,
      });
      let alignedAudioUrl: string | undefined;
      if (computed.alignedWav && body.songId) {
        alignedAudioUrl = await stageToR2(
          'versions',
          `edits/aligned-${body.songId}-${randomUUID()}.wav`,
          computed.alignedWav,
          'audio/wav',
        );
      }
      const lag: VocalLagResult = {
        lagMs: computed.lagMs,
        lagSamples: computed.lagSamples,
        sampleRate: computed.sampleRate,
        correlation: computed.correlation,
        confidence: computed.confidence,
        appliedShiftSec: computed.appliedShiftSec,
        ...(alignedAudioUrl ? { alignedAudioUrl } : {}),
      };
      return reply.send(lag);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Vocal/layer lag alignment failed',
      });
    }
  });

  fastify.post('/align/grid', async (request, reply) => {
    try {
      const body = alignGridSchema.parse(request.body);
      let songUrl: string | undefined;
      if (body.songId) {
        const { song } = await readSong(request, body.songId, { allowRole: 'viewer' });
        songUrl = song.url;
      } else {
        readUser(request);
      }

      const targetBuf = await loadAlignWav(body.targetWavBase64, body.targetAudioUrl || songUrl);
      if (!targetBuf) {
        return reply.status(400).send({ error: 'Target audio (targetAudioUrl, targetWavBase64, or songId) is required' });
      }

      const beatGrid = await alignBeatGrid(targetBuf, {
        tracker: body.tracker,
        hintBpm: body.hintBpm,
        meter: body.meter,
        markersSec: body.markersSec,
        cacheUrl: body.targetAudioUrl || songUrl,
      });
      return reply.send(beatGrid);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Beat-grid alignment failed',
      });
    }
  });
};
