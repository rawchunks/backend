import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { decodeWave, readWave, sliceWave } from '../../editing/audio.js';
import { readAudio } from '../../storage/r2.js';
import { probeVideoStream, runProcess } from './assemble.js';
import { createClient, readAssetBuffer } from './frames.js';
import { CancelledError, FPS, isAbortError, withAbort, type Quality, type Review, type Shot } from './state.js';

export const DECISION_MODEL = 'gemini-decision-1';

const PROBE_W = 64;
const PROBE_H = 36;
const PROBE_FRAME_BYTES = PROBE_W * PROBE_H;
const FREEZE_STRIDE_FRAMES = Math.round(FPS * 0.5);
const FROZEN_STRIDE_MEAN_THRESHOLD = 0.0012;
const FROZEN_STRIDE_PAIR_EPSILON = 0.001;
const FROZEN_STRIDE_RATIO_THRESHOLD = 0.94;
const VOCAL_ENV_SR = 16000;
const VOCAL_ENV_HOP_MS = 10;
const VOCAL_ENV_HOP_SAMPLES = Math.round((VOCAL_ENV_SR * VOCAL_ENV_HOP_MS) / 1000);
const MAX_VOCAL_LAG_SEC = 0.45;

function rmsEnvelope(pcm: Float32Array, hopSamples = VOCAL_ENV_HOP_SAMPLES): Float32Array {
  const frames = Math.floor(pcm.length / hopSamples);
  const env = new Float32Array(Math.max(0, frames));
  for (let f = 0; f < frames; f++) {
    const base = f * hopSamples;
    let sum = 0;
    for (let i = 0; i < hopSamples; i++) {
      const s = pcm[base + i];
      sum += s * s;
    }
    env[f] = Math.sqrt(sum / hopSamples);
  }
  return env;
}

/**
 * Pure normalized cross-correlation over lags [-maxLagSec, +maxLagSec].
 * Positive lagSec means `candEnv` occurs LATER than `refEnv` (so trim further in by +lagSec).
 */
export function computeCrossCorrelationLag(
  refEnv: Float32Array,
  candEnv: Float32Array,
  hopSec = VOCAL_ENV_HOP_MS / 1000,
  maxLagSec = MAX_VOCAL_LAG_SEC
): { lagSec: number; correlation: number } {
  const n = Math.min(refEnv.length, candEnv.length);
  if (n < 12) return { lagSec: 0, correlation: 0 };

  const maxLag = Math.min(Math.floor(n / 3), Math.round(maxLagSec / hopSec));
  let bestLag = 0;
  let bestCorr = -1;

  for (let lag = -maxLag; lag <= maxLag; lag++) {
    const start = Math.max(0, -lag);
    const end = Math.min(refEnv.length, candEnv.length - lag);
    const len = end - start;
    if (len < 10) continue;

    let meanR = 0;
    let meanC = 0;
    for (let i = start; i < end; i++) {
      meanR += refEnv[i];
      meanC += candEnv[i + lag];
    }
    meanR /= len;
    meanC /= len;

    let num = 0;
    let denR = 0;
    let denC = 0;
    for (let i = start; i < end; i++) {
      const dr = refEnv[i] - meanR;
      const dc = candEnv[i + lag] - meanC;
      num += dr * dc;
      denR += dr * dr;
      denC += dc * dc;
    }
    const denom = Math.sqrt(denR * denC);
    const corr = denom > 1e-8 ? num / denom : 0;
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLag = lag;
    }
  }

  return {
    lagSec: Math.round(bestLag * hopSec * 1000) / 1000,
    correlation: Math.round(Math.max(0, bestCorr) * 1000) / 1000,
  };
}

async function extractBandpassPcm(inputPath: string, signal?: AbortSignal): Promise<Float32Array | null> {
  try {
    const { stdout } = await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-i',
        inputPath,
        '-vn',
        '-ac',
        '1',
        '-ar',
        String(VOCAL_ENV_SR),
        '-af',
        'highpass=f=300,lowpass=f=3400',
        '-f',
        'f32le',
        'pipe:1',
      ],
      20_000,
      signal
    );
    if (stdout.length < VOCAL_ENV_HOP_SAMPLES * 4 * 8) return null;
    const count = Math.floor(stdout.length / 4);
    const arr = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      arr[i] = stdout.readFloatLE(i * 4);
    }
    return arr;
  } catch {
    return null;
  }
}

/**
 * Deterministic vocal-band (300-3400 Hz) cross-correlation between Omni's native generated
 * audio stream and the real master song audio slice to lock trimInSec to the exact millisecond.
 */
export async function alignVocalEnvelope(opts: {
  mp4Buffer: Buffer;
  songAudioUrl?: string | null;
  masterWavBuffer?: Buffer | null;
  shotStartSec: number;
  shotEndSec: number;
  leadInSec: number;
  clipDurationSec: number;
  signal?: AbortSignal;
}): Promise<{ alignedTrimSec: number; syncOffsetMs: number; correlation: number }> {
  const slotDurSec = Math.max(0.5, opts.shotEndSec - opts.shotStartSec);
  const maxSlack = Math.max(0, opts.clipDurationSec - slotDurSec);
  const baseTrim = Math.max(0, Math.min(maxSlack, opts.leadInSec));

  if (!opts.masterWavBuffer && !opts.songAudioUrl) {
    return { alignedTrimSec: Math.round(baseTrim * 1000) / 1000, syncOffsetMs: 0, correlation: 0 };
  }

  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-vsync-'));
  const mp4Path = join(dir, 'clip.mp4');
  const wavPath = join(dir, 'song.wav');
  try {
    await writeFile(mp4Path, opts.mp4Buffer);
    const candPcm = await extractBandpassPcm(mp4Path, opts.signal);
    if (!candPcm) {
      return { alignedTrimSec: Math.round(baseTrim * 1000) / 1000, syncOffsetMs: 0, correlation: 0 };
    }
    const candEnv = rmsEnvelope(candPcm);

    const wav = opts.masterWavBuffer
      ? opts.masterWavBuffer
      : await decodeWave((await readAudio(opts.songAudioUrl!)).buffer);
    const wavDur = readWave(wav).duration;
    const desiredStart = opts.shotStartSec - opts.leadInSec;
    const actualStart = Math.max(0, Math.min(Math.max(0, wavDur - 0.1), desiredStart));
    const missingPreSec = Math.max(0, -desiredStart);
    const sliceEnd = Math.min(wavDur, Math.max(actualStart + 0.1, opts.shotEndSec + 0.5));
    if (sliceEnd - actualStart < 0.05) {
      return { alignedTrimSec: Math.round(baseTrim * 1000) / 1000, syncOffsetMs: 0, correlation: 0 };
    }
    const sliced = sliceWave(wav, { start: actualStart, end: sliceEnd });
    await writeFile(wavPath, sliced);

    const refRawPcm = await extractBandpassPcm(wavPath, opts.signal);
    if (!refRawPcm) {
      return { alignedTrimSec: Math.round(baseTrim * 1000) / 1000, syncOffsetMs: 0, correlation: 0 };
    }
    const refRawEnv = rmsEnvelope(refRawPcm);
    const padFrames = Math.round(missingPreSec / (VOCAL_ENV_HOP_MS / 1000));
    const refEnv = new Float32Array(padFrames + refRawEnv.length);
    refEnv.set(refRawEnv, padFrames);

    const { lagSec, correlation } = computeCrossCorrelationLag(refEnv, candEnv);
    if (correlation < 0.25) {
      return { alignedTrimSec: Math.round(baseTrim * 1000) / 1000, syncOffsetMs: 0, correlation };
    }
    const alignedTrimSec = Math.round(Math.max(0, Math.min(maxSlack, baseTrim + lagSec)) * 1000) / 1000;
    return {
      alignedTrimSec,
      syncOffsetMs: Math.round(lagSec * 1000),
      correlation,
    };
  } catch {
    return { alignedTrimSec: Math.round(baseTrim * 1000) / 1000, syncOffsetMs: 0, correlation: 0 };
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

export interface MotionAudit {
  durationSec: number;
  frames: number;
  frozen: boolean;
  motionMean: number;
  motionPeakSec: number;
}

/**
 * Pure deterministic two-scale freeze & kinetic-peak analyzer over 64x36 8-bit grayscale frames:
 * - 1-frame deltas locate the sharpest visual kinetic peak (`motionPeakSec`) for beat alignment.
 * - 0.5s-stride (12-frame) deltas separate genuine dead-frozen clips (`strideMean < 0.0012` or >94% identical)
 *   from atmospheric slow-pan / gentle-drift 24fps cinema (which legitimately has small 41.6ms single-frame diffs).
 */
export function evaluateMotionFrames(
  rawGray: Buffer,
  durationSec: number
): MotionAudit {
  const totalFrames = Math.floor(rawGray.length / PROBE_FRAME_BYTES);
  if (totalFrames < 2) {
    return {
      durationSec,
      frames: totalFrames,
      frozen: true,
      motionMean: 0,
      motionPeakSec: 0,
    };
  }

  let sum1 = 0;
  let peakVal = -1;
  let peakIdx = 0;

  for (let f = 1; f < totalFrames; f++) {
    const prevOff = (f - 1) * PROBE_FRAME_BYTES;
    const curOff = f * PROBE_FRAME_BYTES;
    let diff = 0;
    for (let p = 0; p < PROBE_FRAME_BYTES; p++) {
      diff += Math.abs(rawGray[curOff + p] - rawGray[prevOff + p]);
    }
    const norm = diff / (PROBE_FRAME_BYTES * 255);
    sum1 += norm;

    // Ignore the very first 2 frames (codec I-frame settle) when locating kinetic peak
    if (f >= 3 && norm > peakVal) {
      peakVal = norm;
      peakIdx = f;
    }
  }

  const stride = Math.min(FREEZE_STRIDE_FRAMES, totalFrames - 1);
  let strideSum = 0;
  let strideStaticPairs = 0;
  const strideCount = Math.max(1, totalFrames - stride);

  for (let f = stride; f < totalFrames; f++) {
    const prevOff = (f - stride) * PROBE_FRAME_BYTES;
    const curOff = f * PROBE_FRAME_BYTES;
    let diff = 0;
    for (let p = 0; p < PROBE_FRAME_BYTES; p++) {
      diff += Math.abs(rawGray[curOff + p] - rawGray[prevOff + p]);
    }
    const norm = diff / (PROBE_FRAME_BYTES * 255);
    strideSum += norm;
    if (norm < FROZEN_STRIDE_PAIR_EPSILON) strideStaticPairs += 1;
  }

  const motionMean = sum1 / Math.max(1, totalFrames - 1);
  const strideMean = strideSum / strideCount;
  const strideStaticRatio = strideStaticPairs / strideCount;
  const frozen = strideMean < FROZEN_STRIDE_MEAN_THRESHOLD || strideStaticRatio > FROZEN_STRIDE_RATIO_THRESHOLD;
  const motionPeakSec = Math.round((peakIdx / FPS) * 1000) / 1000;

  return {
    durationSec,
    frames: totalFrames,
    frozen,
    motionMean: Math.round(motionMean * 10000) / 10000,
    motionPeakSec,
  };
}

/**
 * Gate A (Deterministic Programmatic Probe, $0, <200ms):
 * 1. Verifies exact video stream duration (`ffprobe -select_streams v:0`)
 * 2. Downscales to 64x36 8-bit luma frames and runs two-scale freeze & kinetic-peak audit.
 */
export async function auditClipMotion(mp4Buffer: Buffer, signal?: AbortSignal): Promise<MotionAudit> {
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-qa-'));
  const filePath = join(dir, 'shot.mp4');
  try {
    await writeFile(filePath, mp4Buffer);
    const probe = await probeVideoStream(filePath, signal);

    const { stdout } = await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-i',
        filePath,
        '-an',
        '-vf',
        `fps=${FPS},scale=${PROBE_W}:${PROBE_H},format=gray`,
        '-f',
        'rawvideo',
        'pipe:1',
      ],
      30_000,
      signal
    );

    return evaluateMotionFrames(stdout, probe.durationSec);
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

async function downscaleClipForCritic(mp4Buffer: Buffer, signal?: AbortSignal): Promise<Buffer> {
  if (mp4Buffer.length <= 1_800_000) return mp4Buffer;
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-qaclip-'));
  const inPath = join(dir, 'in.mp4');
  const outPath = join(dir, 'low.mp4');
  try {
    await writeFile(inPath, mp4Buffer);
    await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-i',
        inPath,
        '-vf',
        'scale=640:360:force_original_aspect_ratio=decrease,fps=12',
        '-c:v',
        'libx264',
        '-preset',
        'ultrafast',
        '-crf',
        '25',
        '-an',
        outPath,
      ],
      20_000,
      signal
    );
    return await readFile(outPath);
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError();
    return mp4Buffer;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

export async function extractInspectionStills(
  mp4Buffer: Buffer,
  durationSec: number,
  signal?: AbortSignal
): Promise<Array<{ label: string; jpeg: Buffer }>> {
  if (!Number.isFinite(durationSec) || durationSec < 0.4) return [];
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-qastills-'));
  const inPath = join(dir, 'in.mp4');
  const points = [
    { frac: 0.2, label: 'early (20%)' },
    { frac: 0.5, label: 'middle (50%)' },
    { frac: 0.8, label: 'late (80%)' },
  ];
  try {
    await writeFile(inPath, mp4Buffer);
    const results: Array<{ label: string; jpeg: Buffer }> = [];
    for (let i = 0; i < points.length; i++) {
      if (signal?.aborted) throw new CancelledError();
      const ts = Math.max(0.05, Math.min(Math.max(0.1, durationSec - 0.08), durationSec * points[i].frac));
      const outPath = join(dir, `still_${i}.jpg`);
      try {
        await runProcess(
          'ffmpeg',
          [
            '-nostdin',
            '-hide_banner',
            '-loglevel',
            'error',
            '-y',
            '-ss',
            ts.toFixed(3),
            '-i',
            inPath,
            '-frames:v',
            '1',
            '-vf',
            'scale=min(960\\,iw):-2',
            '-q:v',
            '2',
            outPath,
          ],
          15_000,
          signal
        );
        const jpeg = await readFile(outPath);
        if (jpeg.length > 512) {
          results.push({ label: points[i].label, jpeg });
        }
      } catch (err) {
        if (isAbortError(err) || signal?.aborted) throw new CancelledError();
      }
    }
    return results;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

async function extractSongAudioSlice(opts: {
  songAudioUrl?: string | null;
  masterWavBuffer?: Buffer | null;
  startSec: number;
  endSec: number;
  signal?: AbortSignal;
}): Promise<Buffer | null> {
  if (!opts.masterWavBuffer && !opts.songAudioUrl) return null;
  try {
    const wav = opts.masterWavBuffer
      ? opts.masterWavBuffer
      : await decodeWave((await readAudio(opts.songAudioUrl!)).buffer);
    const wavDur = readWave(wav).duration;
    const safeStart = Math.max(0, Math.min(Math.max(0, wavDur - 0.1), opts.startSec));
    const safeEnd = Math.min(wavDur, Math.max(safeStart + 0.1, opts.endSec));
    if (safeEnd - safeStart < 0.05) return null;
    const clipped = sliceWave(wav, { start: safeStart, end: safeEnd });
    const dir = await mkdtemp(join(tmpdir(), 'rawchunks-aslice-'));
    const inPath = join(dir, 'slice.wav');
    const outPath = join(dir, 'slice.mp3');
    try {
      await writeFile(inPath, clipped);
      await runProcess(
        'ffmpeg',
        [
          '-nostdin',
          '-hide_banner',
          '-loglevel',
          'error',
          '-y',
          '-i',
          inPath,
          '-ac',
          '1',
          '-ar',
          '24000',
          '-b:a',
          '64k',
          outPath,
        ],
        20_000,
        opts.signal
      );
      return await readFile(outPath);
    } finally {
      await rm(dir, { recursive: true, force: true }).catch(() => {});
    }
  } catch {
    return null;
  }
}