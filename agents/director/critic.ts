import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { decodeWave, readWave, sliceWave } from '../../editing/audio.js';
import { readAudio } from '../../storage/r2.js';
import { probeVideoStream, runProcess } from './assemble.js';
import { createClient, readAssetBuffer } from './frames.js';
import { CancelledError, FPS, isAbortError, MAX_ASSETS, withAbort, type Quality, type Review, type Shot } from './state.js';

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
  mp4Path?: string;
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
  const mp4Path = opts.mp4Path ?? join(dir, 'clip.mp4');
  const wavPath = join(dir, 'song.wav');
  try {
    if (!opts.mp4Path) {
      await writeFile(mp4Path, opts.mp4Buffer);
    }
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

    const [candPcm, refRawPcm] = await Promise.all([
      extractBandpassPcm(mp4Path, opts.signal),
      extractBandpassPcm(wavPath, opts.signal),
    ]);
    if (!candPcm || !refRawPcm) {
      return { alignedTrimSec: Math.round(baseTrim * 1000) / 1000, syncOffsetMs: 0, correlation: 0 };
    }
    const candEnv = rmsEnvelope(candPcm);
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
  durationSec: number,
  sampleFps = FPS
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
  const settleFrames = Math.max(1, Math.round((3 * sampleFps) / FPS));

  for (let f = 1; f < totalFrames; f++) {
    const prevOff = (f - 1) * PROBE_FRAME_BYTES;
    const curOff = f * PROBE_FRAME_BYTES;
    let diff = 0;
    for (let p = 0; p < PROBE_FRAME_BYTES; p++) {
      diff += Math.abs(rawGray[curOff + p] - rawGray[prevOff + p]);
    }
    const norm = diff / (PROBE_FRAME_BYTES * 255);
    sum1 += norm;

    // Ignore codec I-frame settle when locating kinetic peak
    if (f >= settleFrames && norm > peakVal) {
      peakVal = norm;
      peakIdx = f;
    }
  }

  const strideFrames = Math.max(1, Math.round(sampleFps * 0.5));
  const stride = Math.min(strideFrames, totalFrames - 1);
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
  const motionPeakSec = Math.round((peakIdx / sampleFps) * 1000) / 1000;

  return {
    durationSec,
    frames: totalFrames,
    frozen,
    motionMean: Math.round(motionMean * 10000) / 10000,
    motionPeakSec,
  };
}

/**
 * Pure midpoint brightness computation (0..1) directly from the 64x36 8-bit grayscale stream
 * already extracted for motion audit — zero extra FFmpeg spawns needed for Producer EDL grading.
 */
export function computeMeanLumaFromGray(rawGray: Buffer): number {
  const totalFrames = Math.floor(rawGray.length / PROBE_FRAME_BYTES);
  if (totalFrames <= 0) return 0.5;
  const midIdx = Math.floor(totalFrames / 2);
  const start = midIdx * PROBE_FRAME_BYTES;
  let sum = 0;
  for (let p = 0; p < PROBE_FRAME_BYTES; p++) {
    sum += rawGray[start + p];
  }
  return Math.round((sum / (PROBE_FRAME_BYTES * 255)) * 1000) / 1000;
}

const PROBE_FPS = 12;

interface SinglePassProbeResult {
  motion: MotionAudit;
  meanLuma: number;
  startThumbB64?: string;
  midThumbB64?: string;
  criticMp4?: Buffer;
  inspectionStills?: Array<{ label: string; jpeg: Buffer }>;
}

/**
 * Single-pass FFmpeg media probe: decodes `filePath` ONCE to produce:
 * - 64x36@12fps grayscale motion & midpoint luma stream
 * - 320x180 start + mid Producer thumbnails (cached onto Take to eliminate double R2 downloads)
 * - Optional Gate-B 20/50/80% 960px inspection stills + 640x360@12fps proxy MP4 (when `includeGateB`)
 */
async function probeClipSinglePass(
  filePath: string,
  dir: string,
  opts: { mp4Bytes: number; includeGateB: boolean; signal?: AbortSignal }
): Promise<SinglePassProbeResult> {
  const probe = await probeVideoStream(filePath, opts.signal);
  const dur = probe.durationSec;
  const clampTs = (t: number) => Math.max(0, Math.min(Math.max(0, dur - 0.08), t)).toFixed(3);

  const grayPath = join(dir, 'gray.raw');
  const startThumbPath = join(dir, 'thumb_start.jpg');
  const midThumbPath = join(dir, 'thumb_mid.jpg');
  const needProxy = opts.includeGateB && opts.mp4Bytes > 1_800_000;
  const lowPath = join(dir, 'low.mp4');
  const stillSpecs = opts.includeGateB && Number.isFinite(dur) && dur >= 0.4
    ? [
        { ts: clampTs(dur * 0.2), label: 'early (20%)', path: join(dir, 'still_0.jpg') },
        { ts: clampTs(dur * 0.5), label: 'middle (50%)', path: join(dir, 'still_1.jpg') },
        { ts: clampTs(dur * 0.8), label: 'late (80%)', path: join(dir, 'still_2.jpg') },
      ]
    : [];

  const splitLabels = ['[vg]', '[vts]', '[vtm]'];
  for (let i = 0; i < stillSpecs.length; i++) splitLabels.push(`[vs${i}]`);
  if (needProxy) splitLabels.push('[vlow]');

  const tStart = clampTs(Math.min(0.25, dur * 0.15));
  const tMid = clampTs(Math.max(Math.min(0.25, dur * 0.15) + 0.05, dur * 0.5));

  const filterParts = [
    `[0:v]split=${splitLabels.length}${splitLabels.join('')}`,
    `[vg]fps=${PROBE_FPS},scale=${PROBE_W}:${PROBE_H},format=gray[og]`,
    `[vts]select='gte(t\\,${tStart})',scale=320:180:force_original_aspect_ratio=decrease[ots]`,
    `[vtm]select='gte(t\\,${tMid})',scale=320:180:force_original_aspect_ratio=decrease[otm]`,
  ];
  stillSpecs.forEach((st, i) => {
    filterParts.push(`[vs${i}]select='gte(t\\,${st.ts})',scale='min(960,iw)':-2[os${i}]`);
  });
  if (needProxy) {
    filterParts.push('[vlow]fps=12,scale=640:360:force_original_aspect_ratio=decrease[olow]');
  }

  const ffArgs = [
    '-nostdin',
    '-hide_banner',
    '-loglevel',
    'error',
    '-y',
    '-i',
    filePath,
    '-filter_complex',
    filterParts.join(';'),
    '-map',
    '[og]',
    '-an',
    '-f',
    'rawvideo',
    grayPath,
    '-map',
    '[ots]',
    '-fps_mode',
    'vfr',
    '-frames:v',
    '1',
    '-q:v',
    '7',
    startThumbPath,
    '-map',
    '[otm]',
    '-fps_mode',
    'vfr',
    '-frames:v',
    '1',
    '-q:v',
    '7',
    midThumbPath,
  ];
  stillSpecs.forEach((st, i) => {
    ffArgs.push('-map', `[os${i}]`, '-fps_mode', 'vfr', '-frames:v', '1', '-q:v', '2', st.path);
  });
  if (needProxy) {
    ffArgs.push(
      '-map',
      '[olow]',
      '-c:v',
      'libx264',
      '-preset',
      'ultrafast',
      '-crf',
      '25',
      '-an',
      lowPath
    );
  }

  await runProcess('ffmpeg', ffArgs, 35_000, opts.signal);

  const [rawGray, startThumbBuf, midThumbBuf, lowBuf, stillBufs] = await Promise.all([
    readFile(grayPath).catch(() => Buffer.alloc(0)),
    readFile(startThumbPath).catch(() => null),
    readFile(midThumbPath).catch(() => null),
    needProxy ? readFile(lowPath).catch(() => null) : Promise.resolve(null),
    Promise.all(
      stillSpecs.map(async (st) => {
        const jpeg = await readFile(st.path).catch(() => null);
        return jpeg && jpeg.length > 512 ? { label: st.label, jpeg } : null;
      })
    ),
  ]);

  const motion = evaluateMotionFrames(rawGray, dur, PROBE_FPS);
  const meanLuma = computeMeanLumaFromGray(rawGray);
  const inspectionStills = stillBufs
    .filter((x): x is NonNullable<typeof x> => x !== null)
    .map((x) => ({ label: x.label, jpeg: Buffer.from(x.jpeg) }));

  return {
    motion,
    meanLuma,
    startThumbB64: startThumbBuf && startThumbBuf.length > 256 ? startThumbBuf.toString('base64') : undefined,
    midThumbB64: midThumbBuf && midThumbBuf.length > 256 ? midThumbBuf.toString('base64') : undefined,
    criticMp4: lowBuf && lowBuf.length > 1024 ? lowBuf : undefined,
    inspectionStills: opts.includeGateB ? inspectionStills : undefined,
  };
}

async function auditClipMotionFromPath(filePath: string, signal?: AbortSignal): Promise<MotionAudit> {
  const [probe, { stdout }] = await Promise.all([
    probeVideoStream(filePath, signal),
    runProcess(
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
        `fps=${PROBE_FPS},scale=${PROBE_W}:${PROBE_H},format=gray`,
        '-f',
        'rawvideo',
        'pipe:1',
      ],
      30_000,
      signal
    ),
  ]);
  return evaluateMotionFrames(stdout, probe.durationSec, PROBE_FPS);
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
    return await auditClipMotionFromPath(filePath, signal);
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

export interface GateAResult {
  gateA: MotionAudit;
  vocalSync: { alignedTrimSec: number; syncOffsetMs: number; correlation: number } | null;
  review: Review;
}

/**
 * Fast synchronous Gate A (<180ms, $0):
 * Verifies valid stream duration, detects dead-frozen frames, and aligns vocal envelope for lipSync shots.
 */
export async function evaluateGateA(opts: {
  mp4Buffer: Buffer;
  shot: Shot;
  songAudioUrl?: string | null;
  masterWavBuffer?: Buffer | null;
  leadInSec?: number;
  signal?: AbortSignal;
}): Promise<GateAResult> {
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-gatea-'));
  const mp4Path = join(dir, 'shot.mp4');
  let gateA: MotionAudit;
  let vocalSync: { alignedTrimSec: number; syncOffsetMs: number; correlation: number } | null = null;
  try {
    await writeFile(mp4Path, opts.mp4Buffer);
    const needsVocalSync = !opts.shot.chainedFromPrev && Boolean(opts.shot.lipSync && (opts.masterWavBuffer || opts.songAudioUrl));
    const [motionAudit, aligned] = await Promise.all([
      auditClipMotionFromPath(mp4Path, opts.signal),
      needsVocalSync
        ? alignVocalEnvelope({
            mp4Buffer: opts.mp4Buffer,
            mp4Path,
            songAudioUrl: opts.songAudioUrl,
            masterWavBuffer: opts.masterWavBuffer,
            shotStartSec: opts.shot.startSec,
            shotEndSec: opts.shot.endSec,
            leadInSec: opts.leadInSec ?? 0,
            clipDurationSec: opts.shot.renderSec,
            signal: opts.signal,
          })
        : Promise.resolve(null),
    ]);
    gateA = motionAudit;
    if (opts.shot.chainedFromPrev) {
      vocalSync = { alignedTrimSec: 0, syncOffsetMs: 0, correlation: 1 };
    } else if (aligned) {
      const slotDurSec = Math.max(0.5, opts.shot.endSec - opts.shot.startSec);
      const maxSlack = Math.max(0, gateA.durationSec - slotDurSec);
      vocalSync = {
        ...aligned,
        alignedTrimSec: Math.round(Math.max(0, Math.min(maxSlack, aligned.alignedTrimSec)) * 1000) / 1000,
      };
    }
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }

  const failed = gateA.frozen || gateA.durationSec < 1.5;
  const review: Review = {
    passed: !failed,
    frozen: gateA.frozen,
    motionMean: gateA.motionMean,
    motionPeakSec: gateA.motionPeakSec,
    durationSec: gateA.durationSec,
    alignedTrimSec: vocalSync?.alignedTrimSec,
    syncOffsetMs: vocalSync?.syncOffsetMs,
    score: failed ? 0.05 : 0.85,
    notes: failed ? (gateA.frozen ? 'Static or frozen frames detected' : 'Clip shorter than minimum duration') : undefined,
  };
  return { gateA, vocalSync, review };
}

/**
 * Gate B (Strictly Least-Privilege Blind Multimodal Critic via `gemini-decision-1`):
 * Skipped on 544p Draft previews for speed/cost; runs on downscaled proxy clips for 720p/1080p renders.
 * Accepts optional precomputed `precomputedGateA` so callers can deliver clips immediately after Gate A
 * and run Gate B asynchronously without re-running FFmpeg motion/vocal probes.
 */
export async function evaluateClip(opts: {
  mp4Buffer: Buffer;
  shot: Shot;
  quality?: Quality;
  songAudioUrl?: string | null;
  masterWavBuffer?: Buffer | null;
  referenceUrls?: string[];
  leadInSec?: number;
  precomputedGateA?: GateAResult;
  signal?: AbortSignal;
}): Promise<Review> {
  const { gateA, vocalSync, review: gateAReview } = opts.precomputedGateA ?? (await evaluateGateA(opts));

  // Fast fail on true dead-freeze or corrupt stream
  if (!gateAReview.passed) {
    return gateAReview;
  }

  // Draft tier (544p): skip multimodal Gate-B critic so artists review rough cuts fast & cheaply
  if (opts.quality === '544p') {
    return gateAReview;
  }

  try {
    const client = createClient();
    const input: Array<Record<string, unknown>> = [];
    const [criticMp4, inspectionStills] = await Promise.all([
      downscaleClipForCritic(opts.mp4Buffer, opts.signal),
      extractInspectionStills(opts.mp4Buffer, gateA.durationSec, opts.signal),
    ]);

    const refUrls = (opts.referenceUrls ?? []).slice(0, 3);
    for (let i = 0; i < refUrls.length; i++) {
      try {
        const { buffer, mimeType } = await readAssetBuffer(refUrls[i]);
        input.push({ type: 'text', text: `Reference image ${i + 1}:\n` });
        input.push({
          type: 'image',
          mime_type: mimeType === 'image/png' || mimeType === 'image/webp' ? mimeType : 'image/jpeg',
          resolution: 'low',
          data: buffer.toString('base64'),
        });
      } catch {
        // Skip unreadable ref
      }
    }

    if (opts.masterWavBuffer || opts.songAudioUrl) {
      const audioSlice = await extractSongAudioSlice({
        songAudioUrl: opts.songAudioUrl,
        masterWavBuffer: opts.masterWavBuffer,
        startSec: opts.shot.startSec,
        endSec: opts.shot.endSec,
        signal: opts.signal,
      });
      if (audioSlice) {
        input.push({ type: 'text', text: '\nAccompanying musical phrase:\n' });
        input.push({
          type: 'audio',
          mime_type: 'audio/mp3',
          data: audioSlice.toString('base64'),
        });
      }
    }

    input.push({ type: 'text', text: '\nCandidate generated video clip:\n' });
    input.push({
      type: 'video',
      mime_type: 'video/mp4',
      resolution: 'low',
      data: criticMp4.toString('base64'),
    });

    for (let i = 0; i < inspectionStills.length; i++) {
      const st = inspectionStills[i];
      input.push({ type: 'text', text: `\nHigh-resolution inspection still ${i + 1} (${st.label}) for hand, finger, face, and contact audit:\n` });
      input.push({
        type: 'image',
        mime_type: 'image/jpeg',
        resolution: 'medium',
        data: st.jpeg.toString('base64'),
      });
    }

    input.push({
      type: 'text',
      text: `\nIntended shot direction: ${opts.shot.prompt}${opts.shot.camera ? ` | Camera: ${opts.shot.camera}` : ''}${opts.shot.motion ? ` | Motion: ${opts.shot.motion}` : ''}\n`,
    });

    const questions: Record<string, unknown> = {
      has_motion: {
        type: 'noul',
        instructions: 'Does the candidate video exhibit clear, genuine subject or camera motion across the clip rather than remaining frozen or barely shifting?',
      },
      follows_direction: {
        type: 'noul',
        instructions: 'Does the candidate video faithfully depict the intended shot direction, subject, and atmosphere?',
      },
      artifact_free: {
        type: 'noul',
        instructions: 'Is the candidate video free from severe visual collapse, heavy flicker glitches, temporal warping, or garbled unintended text?',
      },
      anatomy_intact: {
        type: 'noul',
        instructions:
          'Inspect all visible hands, fingers, wrists, limbs, and faces across the video and high-resolution stills. Are hands, finger counts, joints, and facial features anatomically coherent and natural without fused or extra fingers, impossible bends, extra limbs, or melting faces?',
      },
      physics_plausible: {
        type: 'noul',
        instructions:
          'Do body weight, gravity, cloth, object grips, and spatial permanence behave naturally without objects teleporting, merging through solid surfaces, floating impossibly, or limbs passing through bodies?',
      },
      energy_fit: {
        type: 'score',
        instructions: 'How well do the visual motion intensity and pacing of the video fit the accompanying musical phrase?',
        criteria: [
          'Complete mismatch between visual energy and music',
          'Weak alignment with musical intensity',
          'Acceptable alignment',
          'Strong visual energy match to the music',
          'Tight, expressive match to the musical rhythm and intensity',
        ],
      },
    };

    if (refUrls.length > 0) {
      questions.matches_references = {
        type: 'noul',
        instructions: 'Do the primary subject identity, palette, and environment stay consistent with the provided reference image(s)?',
      };
    }

    if (opts.shot.lipSync) {
      questions.lip_sync = {
        type: 'noul',
        instructions:
          'When comparing the singing/speaking character mouth movements in the video against the accompanying vocal phrase, do the lip openings, phrasing pauses, and mouth articulation align convincingly with the sung words?',
      };
    }

    const res: any = await withAbort(
      (client.decisions.create as any)({
        model: DECISION_MODEL,
        input,
        questions,
      }),
      opts.signal
    );

    const answers = res?.answers ?? {};
    const hasMotion = typeof answers.has_motion?.noul === 'number' ? answers.has_motion.noul : 0.8;
    const followsDirection = typeof answers.follows_direction?.noul === 'number' ? answers.follows_direction.noul : 0.8;
    const artifactFree = typeof answers.artifact_free?.noul === 'number' ? answers.artifact_free.noul : 0.8;
    const anatomyIntact = typeof answers.anatomy_intact?.noul === 'number' ? answers.anatomy_intact.noul : 0.8;
    const physicsPlausible = typeof answers.physics_plausible?.noul === 'number' ? answers.physics_plausible.noul : 0.8;
    const matchesReferences =
      typeof answers.matches_references?.noul === 'number' ? answers.matches_references.noul : undefined;
    const lipSyncScore = typeof answers.lip_sync?.noul === 'number' ? answers.lip_sync.noul : undefined;
    const energyFit = typeof answers.energy_fit?.score === 'number' ? answers.energy_fit.score / 4 : 0.7;

    const hardFail =
      (hasMotion < 0.35 && (answers.has_motion?.confidence ?? 0) >= 0.7) ||
      (artifactFree < 0.30 && (answers.artifact_free?.confidence ?? 0) >= 0.7) ||
      (anatomyIntact < 0.45 && (answers.anatomy_intact?.confidence ?? 0) >= 0.7) ||
      (physicsPlausible < 0.40 && (answers.physics_plausible?.confidence ?? 0) >= 0.7) ||
      (followsDirection < 0.25 && (answers.follows_direction?.confidence ?? 0) >= 0.75) ||
      (lipSyncScore !== undefined && lipSyncScore < 0.45 && (answers.lip_sync?.confidence ?? 0) >= 0.7);

    const reasons: string[] = [];
    if (hasMotion < 0.45) reasons.push('Low visual motion');
    if (followsDirection < 0.45) reasons.push('Weak match to direction');
    if (artifactFree < 0.45) reasons.push('Visual artifacts detected');
    if (anatomyIntact < 0.55) reasons.push('Deformed hands, limbs, or facial anatomy detected');
    if (physicsPlausible < 0.50) reasons.push('Unnatural physics, object merging, or gravity violation detected');
    if (matchesReferences !== undefined && matchesReferences < 0.45) reasons.push('Reference drift');
    if (lipSyncScore !== undefined && lipSyncScore < 0.55) reasons.push('Weak vocal lip-sync alignment');

    const scoreParts = [hasMotion, followsDirection, artifactFree, anatomyIntact, physicsPlausible, energyFit];
    if (matchesReferences !== undefined) scoreParts.push(matchesReferences);
    if (lipSyncScore !== undefined) scoreParts.push(lipSyncScore);
    const compositeScore = Math.round((scoreParts.reduce((s, v) => s + v, 0) / scoreParts.length) * 1000) / 1000;

    return {
      passed: !hardFail,
      frozen: false,
      motionMean: gateA.motionMean,
      motionPeakSec: gateA.motionPeakSec,
      durationSec: gateA.durationSec,
      hasMotion: Math.round(hasMotion * 1000) / 1000,
      followsDirection: Math.round(followsDirection * 1000) / 1000,
      matchesReferences: matchesReferences !== undefined ? Math.round(matchesReferences * 1000) / 1000 : undefined,
      artifactFree: Math.round(artifactFree * 1000) / 1000,
      anatomyIntact: Math.round(anatomyIntact * 1000) / 1000,
      physicsPlausible: Math.round(physicsPlausible * 1000) / 1000,
      energyFit: Math.round(energyFit * 1000) / 1000,
      lipSyncScore: lipSyncScore !== undefined ? Math.round(lipSyncScore * 1000) / 1000 : undefined,
      alignedTrimSec: vocalSync?.alignedTrimSec,
      syncOffsetMs: vocalSync?.syncOffsetMs,
      score: compositeScore,
      notes: reasons.length > 0 ? reasons.join('; ') : undefined,
    };
  } catch (err) {
    if (isAbortError(err) || opts.signal?.aborted) throw new CancelledError();
    // If Decisions API is transiently unavailable, Gate A deterministic verification still governs
    return {
      passed: true,
      frozen: false,
      motionMean: gateA.motionMean,
      motionPeakSec: gateA.motionPeakSec,
      durationSec: gateA.durationSec,
      alignedTrimSec: vocalSync?.alignedTrimSec,
      syncOffsetMs: vocalSync?.syncOffsetMs,
    };
  }
}
