import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { decodeWave, readWave, sliceWave } from '../../editing/audio.js';
import { decodePcm, encodeMp3FromPcm, resampleChannel, type Pcm } from '../../editing/codec.js';
import { readAudio } from '../../storage/r2.js';
import { sliceAudioWindow } from './clips/audio.js';
import { createClient } from './gemini.js';
import { CancelledError, isAbortError, withAbort } from './jobs.js';
import { probeVideoStream, readAssetBuffer, round3, runMedia } from './media.js';
import { FPS, MAX_ASSETS, type Quality, type Review, type Shot } from './types.js';

export const DECISION_MODEL = 'gemini-decision-1';

const PROBE_W = 64;
const PROBE_H = 36;
const PROBE_FRAME_BYTES = PROBE_W * PROBE_H;
const PROBE_FPS = 12;
const FROZEN_STRIDE_MEAN_THRESHOLD = 0.0012;
const FROZEN_STRIDE_PAIR_EPSILON = 0.001;
const FROZEN_STRIDE_RATIO_THRESHOLD = 0.94;
const BLANK_LUMA_STDDEV_THRESHOLD = 0.025;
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
    lagSec: round3(bestLag * hopSec),
    correlation: round3(Math.max(0, bestCorr)),
  };
}

function applyBiquad(samples: Float32Array, b0: number, b1: number, b2: number, a1: number, a2: number): void {
  let z1 = 0;
  let z2 = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i];
    const y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    samples[i] = y;
  }
}

export function bandpassVocalPcm(pcm: Pcm): Float32Array | null {
  const n = pcm.left.length;
  if (n === 0 || !Number.isFinite(pcm.sampleRate) || pcm.sampleRate <= 0) return null;
  const monoRaw = new Float32Array(n);
  if (pcm.channels >= 2) {
    for (let i = 0; i < n; i++) monoRaw[i] = 0.5 * (pcm.left[i] + pcm.right[i]);
  } else {
    monoRaw.set(pcm.left);
  }
  const mono =
    pcm.sampleRate === VOCAL_ENV_SR ? monoRaw : resampleChannel(monoRaw, pcm.sampleRate, VOCAL_ENV_SR);
  if (mono.length < VOCAL_ENV_HOP_SAMPLES * 8) return null;

  // 2nd-order Butterworth 300 Hz high-pass
  const wHp = (2 * Math.PI * 300) / VOCAL_ENV_SR;
  const cHp = Math.cos(wHp);
  const aHp = Math.sin(wHp) / (2 * Math.SQRT1_2);
  const a0Hp = 1 + aHp;
  applyBiquad(
    mono,
    (1 + cHp) / (2 * a0Hp),
    -(1 + cHp) / a0Hp,
    (1 + cHp) / (2 * a0Hp),
    (-2 * cHp) / a0Hp,
    (1 - aHp) / a0Hp
  );

  // 2nd-order Butterworth 3400 Hz low-pass
  const wLp = (2 * Math.PI * 3400) / VOCAL_ENV_SR;
  const cLp = Math.cos(wLp);
  const aLp = Math.sin(wLp) / (2 * Math.SQRT1_2);
  const a0Lp = 1 + aLp;
  applyBiquad(
    mono,
    (1 - cLp) / (2 * a0Lp),
    (1 - cLp) / a0Lp,
    (1 - cLp) / (2 * a0Lp),
    (-2 * cLp) / a0Lp,
    (1 - aLp) / a0Lp
  );

  return mono;
}

interface Mp4Box {
  type: string;
  start: number;
  end: number;
}

function scanMp4Boxes(buf: Buffer, start: number, end: number): Mp4Box[] {
  const out: Mp4Box[] = [];
  let pos = start;
  while (pos + 8 <= end) {
    const size32 = buf.readUInt32BE(pos);
    const type = buf.toString('ascii', pos + 4, pos + 8);
    let boxSize = size32;
    let hdr = 8;
    if (size32 === 1) {
      if (pos + 16 > end) break;
      boxSize = Number(buf.readBigUInt64BE(pos + 8));
      hdr = 16;
    } else if (size32 === 0) {
      boxSize = end - pos;
    }
    if (boxSize < hdr || pos + boxSize > end) break;
    out.push({ type, start: pos + hdr, end: pos + boxSize });
    pos += boxSize;
  }
  return out;
}

function findMp4Box(buf: Buffer, start: number, end: number, target: string): Mp4Box | null {
  for (const b of scanMp4Boxes(buf, start, end)) {
    if (b.type === target) return b;
  }
  return null;
}

/**
 * Pure-TS ISO-BMFF audio track extractor (`mp4a` MP3 `0x6B`/`0x69` or raw PCM `sowt`/`twos`/`fl32`).
 */
export async function extractMp4AudioPcm(mp4: Buffer): Promise<Pcm | null> {
  if (!Buffer.isBuffer(mp4) || mp4.length < 32) return null;
  const moov = findMp4Box(mp4, 0, mp4.length, 'moov');
  if (!moov) return null;

  for (const trak of scanMp4Boxes(mp4, moov.start, moov.end)) {
    if (trak.type !== 'trak') continue;
    const mdia = findMp4Box(mp4, trak.start, trak.end, 'mdia');
    if (!mdia) continue;
    const hdlr = findMp4Box(mp4, mdia.start, mdia.end, 'hdlr');
    if (!hdlr || hdlr.end - hdlr.start < 12) continue;
    if (mp4.toString('ascii', hdlr.start + 8, hdlr.start + 12) !== 'soun') continue;

    const minf = findMp4Box(mp4, mdia.start, mdia.end, 'minf');
    if (!minf) continue;
    const stbl = findMp4Box(mp4, minf.start, minf.end, 'stbl');
    if (!stbl) continue;

    const stsd = findMp4Box(mp4, stbl.start, stbl.end, 'stsd');
    const stsz = findMp4Box(mp4, stbl.start, stbl.end, 'stsz');
    const stsc = findMp4Box(mp4, stbl.start, stbl.end, 'stsc');
    const stco = findMp4Box(mp4, stbl.start, stbl.end, 'stco');
    const co64 = findMp4Box(mp4, stbl.start, stbl.end, 'co64');
    if (!stsd || !stsz || !stsc || (!stco && !co64)) continue;

    const entry = scanMp4Boxes(mp4, stsd.start + 8, stsd.end)[0];
    if (!entry || entry.end - entry.start < 28) continue;
    const channels = mp4.readUInt16BE(entry.start + 16) || 2;
    const sampleSizeBits = mp4.readUInt16BE(entry.start + 18) || 16;
    const sampleRate = (mp4.readUInt32BE(entry.start + 24) >>> 16) || 48000;

    // Sample sizes
    if (stsz.end - stsz.start < 12) continue;
    const uniformSize = mp4.readUInt32BE(stsz.start + 4);
    const sampleCount = mp4.readUInt32BE(stsz.start + 8);
    if (sampleCount === 0) continue;
    const sizes: number[] = new Array(sampleCount);
    if (uniformSize > 0) {
      sizes.fill(uniformSize);
    } else {
      if (stsz.start + 12 + sampleCount * 4 > stsz.end) continue;
      for (let i = 0; i < sampleCount; i++) sizes[i] = mp4.readUInt32BE(stsz.start + 12 + i * 4);
    }

    // Chunk offsets
    const chunkOffsets: number[] = [];
    if (stco && stco.end - stco.start >= 8) {
      const cnt = mp4.readUInt32BE(stco.start + 4);
      for (let i = 0; i < cnt && stco.start + 8 + i * 4 + 4 <= stco.end; i++) {
        chunkOffsets.push(mp4.readUInt32BE(stco.start + 8 + i * 4));
      }
    } else if (co64 && co64.end - co64.start >= 8) {
      const cnt = mp4.readUInt32BE(co64.start + 4);
      for (let i = 0; i < cnt && co64.start + 8 + i * 8 + 8 <= co64.end; i++) {
        chunkOffsets.push(Number(mp4.readBigUInt64BE(co64.start + 8 + i * 8)));
      }
    }
    if (chunkOffsets.length === 0) continue;

    // stsc runs
    if (stsc.end - stsc.start < 8) continue;
    const stscCount = mp4.readUInt32BE(stsc.start + 4);
    const runs: Array<{ firstChunk: number; spc: number }> = [];
    for (let i = 0; i < stscCount && stsc.start + 8 + i * 12 + 12 <= stsc.end; i++) {
      runs.push({
        firstChunk: mp4.readUInt32BE(stsc.start + 8 + i * 12),
        spc: mp4.readUInt32BE(stsc.start + 8 + i * 12 + 4),
      });
    }

    const slices: Buffer[] = [];
    let sIdx = 0;
    for (let cIdx = 0; cIdx < chunkOffsets.length && sIdx < sampleCount; cIdx++) {
      const chunkNum = cIdx + 1;
      let spc = 1;
      for (const r of runs) {
        if (r.firstChunk <= chunkNum) spc = r.spc;
        else break;
      }
      let off = chunkOffsets[cIdx];
      for (let k = 0; k < spc && sIdx < sampleCount; k++) {
        const sz = sizes[sIdx++];
        if (off + sz <= mp4.length) {
          slices.push(mp4.subarray(off, off + sz));
        }
        off += sz;
      }
    }
    if (slices.length === 0) continue;
    const payload = Buffer.concat(slices);

    if (entry.type === 'mp4a' || entry.type === '.mp3') {
      try {
        return await decodePcm(payload);
      } catch {
        return null;
      }
    }
    if (entry.type === 'sowt' || entry.type === 'twos' || entry.type === 'fl32') {
      const bytesPerSample = entry.type === 'fl32' ? 4 : Math.max(1, sampleSizeBits / 8);
      const frameBytes = channels * bytesPerSample;
      const frames = Math.floor(payload.length / frameBytes);
      if (frames <= 0) return null;
      const left = new Float32Array(frames);
      const right = new Float32Array(frames);
      for (let i = 0; i < frames; i++) {
        for (let ch = 0; ch < Math.min(2, channels); ch++) {
          const off = i * frameBytes + ch * bytesPerSample;
          let v = 0;
          if (entry.type === 'fl32') v = payload.readFloatBE(off);
          else if (entry.type === 'sowt') v = payload.readInt16LE(off) / 32768;
          else v = payload.readInt16BE(off) / 32768;
          if (ch === 0) left[i] = v;
          else right[i] = v;
        }
        if (channels === 1) right[i] = left[i];
      }
      return { left, right, channels, sampleRate };
    }
  }
  return null;
}

/**
 * Deterministic vocal-band (300-3400 Hz) cross-correlation between native generated
 * audio and the real master song audio slice to lock trimInSec to the exact millisecond.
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
    return { alignedTrimSec: round3(baseTrim), syncOffsetMs: 0, correlation: 0 };
  }
  if (opts.signal?.aborted) {
    return { alignedTrimSec: round3(baseTrim), syncOffsetMs: 0, correlation: 0 };
  }

  try {
    const wav = opts.masterWavBuffer
      ? opts.masterWavBuffer
      : await decodeWave((await readAudio(opts.songAudioUrl!)).buffer);
    const wavDur = readWave(wav).duration;
    const desiredStart = opts.shotStartSec - opts.leadInSec;
    const actualStart = Math.max(0, Math.min(Math.max(0, wavDur - 0.1), desiredStart));
    const missingPreSec = Math.max(0, -desiredStart);
    const sliceEnd = Math.min(wavDur, Math.max(actualStart + 0.1, opts.shotEndSec + 0.5));
    if (sliceEnd - actualStart < 0.05) {
      return { alignedTrimSec: round3(baseTrim), syncOffsetMs: 0, correlation: 0 };
    }
    const sliced = sliceWave(wav, { start: actualStart, end: sliceEnd });

    const [candRawPcm, refDecodedPcm] = await Promise.all([
      extractMp4AudioPcm(opts.mp4Buffer),
      decodePcm(sliced).catch(() => null),
    ]);
    const candPcm = candRawPcm ? bandpassVocalPcm(candRawPcm) : null;
    const refRawPcm = refDecodedPcm ? bandpassVocalPcm(refDecodedPcm) : null;
    if (!candPcm || !refRawPcm) {
      return { alignedTrimSec: round3(baseTrim), syncOffsetMs: 0, correlation: 0 };
    }
    const candEnv = rmsEnvelope(candPcm);
    const refRawEnv = rmsEnvelope(refRawPcm);
    const padFrames = Math.round(missingPreSec / (VOCAL_ENV_HOP_MS / 1000));
    const refEnv = new Float32Array(padFrames + refRawEnv.length);
    refEnv.set(refRawEnv, padFrames);

    const { lagSec, correlation } = computeCrossCorrelationLag(refEnv, candEnv);
    if (correlation < 0.25) {
      return { alignedTrimSec: round3(baseTrim), syncOffsetMs: 0, correlation };
    }
    return {
      alignedTrimSec: round3(Math.max(0, Math.min(maxSlack, baseTrim + lagSec))),
      syncOffsetMs: Math.round(lagSec * 1000),
      correlation,
    };
  } catch {
    return { alignedTrimSec: round3(baseTrim), syncOffsetMs: 0, correlation: 0 };
  }
}

export interface Audit {
  durationSec: number;
  frames: number;
  frozen: boolean;
  motionMean: number;
  motionPeakSec: number;
}

/**
 * Pure deterministic two-scale freeze & kinetic-peak analyzer over 64x36 8-bit grayscale frames.
 */
export function evaluateMotionFrames(
  rawGray: Buffer,
  durationSec: number,
  sampleFps = FPS
): Audit {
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

  return {
    durationSec,
    frames: totalFrames,
    frozen,
    motionMean: Math.round(motionMean * 10000) / 10000,
    motionPeakSec: round3(peakIdx / sampleFps),
  };
}

/**
 * Pure midpoint brightness computation (0..1) directly from the 64x36 8-bit grayscale stream.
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
  return round3(sum / (PROBE_FRAME_BYTES * 255));
}

/**
 * Pure max spatial luma standard deviation (0..0.5) sampled across 20%, 50%, and 80% frames.
 * Deterministically catches collapsed uniform blank white/black clips (< 0.025) at $0 cost
 * while cleanly passing high-contrast minimalist art styles (stickmen >= 0.15).
 */
export function computeLumaStdDevFromGray(rawGray: Buffer): number {
  const totalFrames = Math.floor(rawGray.length / PROBE_FRAME_BYTES);
  if (totalFrames <= 0) return 0.5;
  let maxStd = 0;
  for (const frac of [0.2, 0.5, 0.8]) {
    const idx = Math.min(totalFrames - 1, Math.max(0, Math.floor(totalFrames * frac)));
    const start = idx * PROBE_FRAME_BYTES;
    let sum = 0;
    for (let p = 0; p < PROBE_FRAME_BYTES; p++) {
      sum += rawGray[start + p];
    }
    const mean = sum / (PROBE_FRAME_BYTES * 255);
    let varSum = 0;
    for (let p = 0; p < PROBE_FRAME_BYTES; p++) {
      const diff = rawGray[start + p] / 255 - mean;
      varSum += diff * diff;
    }
    const std = Math.sqrt(varSum / PROBE_FRAME_BYTES);
    if (std > maxStd) maxStd = std;
  }
  return round3(maxStd);
}

interface Probe {
  motion: Audit;
  meanLuma: number;
  lumaStdDev: number;
  startThumbB64?: string;
  midThumbB64?: string;
  criticMp4?: Buffer;
  inspectionStills?: Array<{ label: string; jpeg: Buffer }>;
}

/**
 * Single-pass zero-GPL media probe: decodes `filePath` ONCE via Cisco `libopenh264` for motion,
 * luma, Producer thumbs, and optional Gate-B inspection stills + proxy MP4.
 */
async function probeClipSinglePass(
  filePath: string,
  dir: string,
  opts: { mp4Bytes: number; includeGateB: boolean; signal?: AbortSignal }
): Promise<Probe> {
  const probe = await probeVideoStream(filePath, opts.signal);
  const dur = probe.durationSec;
  const clampTs = (t: number) => round3(Math.max(0, Math.min(Math.max(0, dur - 0.08), t)));

  const grayPath = join(dir, 'gray.raw');
  const startThumbPath = join(dir, 'thumb_start.jpg');
  const midThumbPath = join(dir, 'thumb_mid.jpg');
  const needProxy = opts.includeGateB && opts.mp4Bytes > 1_800_000;
  const lowPath = join(dir, 'low.mp4');
  const stillSpecs =
    opts.includeGateB && Number.isFinite(dur) && dur >= 0.4
      ? [
          { ts: clampTs(dur * 0.2), label: 'early (20%)', path: join(dir, 'still_0.jpg') },
          { ts: clampTs(dur * 0.5), label: 'middle (50%)', path: join(dir, 'still_1.jpg') },
          { ts: clampTs(dur * 0.8), label: 'late (80%)', path: join(dir, 'still_2.jpg') },
        ]
      : [];

  const tStart = clampTs(Math.min(0.25, dur * 0.15));
  const tMid = clampTs(Math.max(Math.min(0.25, dur * 0.15) + 0.05, dur * 0.5));

  const spec: Record<string, unknown> = {
    gray: {
      outPath: grayPath,
      width: PROBE_W,
      height: PROBE_H,
      fps: PROBE_FPS,
    },
    startThumb: {
      outPath: startThumbPath,
      atSec: tStart,
      maxWidth: 320,
      maxHeight: 180,
      quality: 78,
    },
    midThumb: {
      outPath: midThumbPath,
      atSec: tMid,
      maxWidth: 320,
      maxHeight: 180,
      quality: 78,
    },
    stills: stillSpecs.map((st) => ({
      outPath: st.path,
      atSec: st.ts,
      maxWidth: 960,
      quality: 92,
    })),
  };
  if (needProxy) {
    spec.proxy = {
      outPath: lowPath,
      maxWidth: 640,
      maxHeight: 360,
      fps: 12,
      bitrateKbps: 650,
    };
  }

  await runMedia(['probe-clip', filePath, '--spec', JSON.stringify(spec)], 35_000, opts.signal);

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
  const lumaStdDev = computeLumaStdDevFromGray(rawGray);
  const inspectionStills = stillBufs
    .filter((x): x is NonNullable<typeof x> => x !== null)
    .map((x) => ({ label: x.label, jpeg: Buffer.from(x.jpeg) }));

  return {
    motion,
    meanLuma,
    lumaStdDev,
    startThumbB64: startThumbBuf && startThumbBuf.length > 256 ? startThumbBuf.toString('base64') : undefined,
    midThumbB64: midThumbBuf && midThumbBuf.length > 256 ? midThumbBuf.toString('base64') : undefined,
    criticMp4: lowBuf && lowBuf.length > 1024 ? lowBuf : undefined,
    inspectionStills: opts.includeGateB ? inspectionStills : undefined,
  };
}

async function extractGateBMedia(
  mp4Buffer: Buffer,
  durationSec: number,
  signal?: AbortSignal
): Promise<{ criticMp4?: Buffer; inspectionStills: Array<{ label: string; jpeg: Buffer }> }> {
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-gateb-'));
  const inPath = join(dir, 'in.mp4');
  const lowPath = join(dir, 'low.mp4');
  try {
    await writeFile(inPath, mp4Buffer);
    const dur = Number.isFinite(durationSec) && durationSec > 0 ? durationSec : (await probeVideoStream(inPath, signal)).durationSec;
    const clampTs = (t: number) => round3(Math.max(0, Math.min(Math.max(0, dur - 0.08), t)));
    const needProxy = mp4Buffer.length > 1_800_000;
    const stillSpecs =
      Number.isFinite(dur) && dur >= 0.4
        ? [
            { ts: clampTs(dur * 0.2), label: 'early (20%)', path: join(dir, 'still_0.jpg') },
            { ts: clampTs(dur * 0.5), label: 'middle (50%)', path: join(dir, 'still_1.jpg') },
            { ts: clampTs(dur * 0.8), label: 'late (80%)', path: join(dir, 'still_2.jpg') },
          ]
        : [];
    if (!needProxy && stillSpecs.length === 0) {
      return { inspectionStills: [] };
    }
    const spec: Record<string, unknown> = {
      stills: stillSpecs.map((st) => ({
        outPath: st.path,
        atSec: st.ts,
        maxWidth: 960,
        quality: 92,
      })),
    };
    if (needProxy) {
      spec.proxy = {
        outPath: lowPath,
        maxWidth: 640,
        maxHeight: 360,
        fps: 12,
        bitrateKbps: 650,
      };
    }
    await runMedia(['probe-clip', inPath, '--spec', JSON.stringify(spec)], 35_000, signal);
    const [lowBuf, stillBufs] = await Promise.all([
      needProxy ? readFile(lowPath).catch(() => null) : Promise.resolve(null),
      Promise.all(
        stillSpecs.map(async (st) => {
          const jpeg = await readFile(st.path).catch(() => null);
          return jpeg && jpeg.length > 512 ? { label: st.label, jpeg } : null;
        })
      ),
    ]);
    return {
      criticMp4: lowBuf && lowBuf.length > 1024 ? lowBuf : undefined,
      inspectionStills: stillBufs
        .filter((x): x is NonNullable<typeof x> => x !== null)
        .map((x) => ({ label: x.label, jpeg: Buffer.from(x.jpeg) })),
    };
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
  const res = await extractGateBMedia(mp4Buffer, durationSec, signal);
  return res.inspectionStills;
}

export async function extractSongAudioSlice(opts: {
  songAudioUrl?: string | null;
  masterWavBuffer?: Buffer | null;
  startSec: number;
  endSec: number;
  signal?: AbortSignal;
}): Promise<Buffer | null> {
  if (!opts.masterWavBuffer && !opts.songAudioUrl) return null;
  if (opts.signal?.aborted) return null;
  try {
    const wav = opts.masterWavBuffer
      ? opts.masterWavBuffer
      : await decodeWave((await readAudio(opts.songAudioUrl!)).buffer);
    const clipped = sliceAudioWindow(wav, opts.startSec, opts.endSec);
    if (!clipped) return null;
    const pcm = await decodePcm(clipped);
    const len = pcm.left.length;
    if (len === 0) return null;
    const mono = new Float32Array(len);
    if (pcm.channels >= 2) {
      for (let i = 0; i < len; i++) mono[i] = 0.5 * (pcm.left[i] + pcm.right[i]);
    } else {
      mono.set(pcm.left);
    }
    return await encodeMp3FromPcm(
      { left: mono, right: mono, channels: 1, sampleRate: pcm.sampleRate },
      { sampleRate: 32000, kbps: 64 }
    );
  } catch {
    return null;
  }
}

export interface Gate {
  gateA: Audit;
  meanLuma: number;
  startThumbB64?: string;
  midThumbB64?: string;
  criticMp4?: Buffer;
  inspectionStills?: Array<{ label: string; jpeg: Buffer }>;
  vocalSync: { alignedTrimSec: number; syncOffsetMs: number; correlation: number } | null;
  review: Review;
}

/**
 * Fast synchronous Gate A (<250ms, $0, single MP4 write + single combined media probe pass).
 */
export async function evaluateGateA(opts: {
  mp4Buffer: Buffer;
  shot: Shot;
  quality?: Quality;
  songAudioUrl?: string | null;
  masterWavBuffer?: Buffer | null;
  leadInSec?: number;
  includeGateB?: boolean;
  signal?: AbortSignal;
}): Promise<Gate> {
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-gatea-'));
  const mp4Path = join(dir, 'shot.mp4');
  let singlePass: Probe;
  let vocalSync: { alignedTrimSec: number; syncOffsetMs: number; correlation: number } | null = null;
  try {
    await writeFile(mp4Path, opts.mp4Buffer);
    const needsVocalSync = !opts.shot.chainedFromPrev && Boolean(opts.shot.lipSync && (opts.masterWavBuffer || opts.songAudioUrl));
    const includeGateB = Boolean(opts.includeGateB && opts.quality !== '544p');
    const [probeRes, aligned] = await Promise.all([
      probeClipSinglePass(mp4Path, dir, {
        mp4Bytes: opts.mp4Buffer.length,
        includeGateB,
        signal: opts.signal,
      }),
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
    singlePass = probeRes;
    if (opts.shot.chainedFromPrev) {
      vocalSync = { alignedTrimSec: 0, syncOffsetMs: 0, correlation: 1 };
    } else if (aligned) {
      const slotDurSec = Math.max(0.5, opts.shot.endSec - opts.shot.startSec);
      const maxSlack = Math.max(0, singlePass.motion.durationSec - slotDurSec);
      vocalSync = {
        ...aligned,
        alignedTrimSec: round3(Math.max(0, Math.min(maxSlack, aligned.alignedTrimSec))),
      };
    }
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }

  const gateA = singlePass.motion;
  const blank = singlePass.lumaStdDev < BLANK_LUMA_STDDEV_THRESHOLD;
  const failed = gateA.frozen || blank || gateA.durationSec < 1.5;
  const review: Review = {
    passed: !failed,
    frozen: gateA.frozen || blank,
    motionMean: gateA.motionMean,
    motionPeakSec: gateA.motionPeakSec,
    durationSec: gateA.durationSec,
    alignedTrimSec: vocalSync?.alignedTrimSec,
    syncOffsetMs: vocalSync?.syncOffsetMs,
    score: failed ? 0.05 : 0.85,
    notes: failed
      ? blank
        ? 'Blank or uniform empty frame detected'
        : gateA.frozen
          ? 'Static or frozen frames detected'
          : 'Clip shorter than minimum duration'
      : undefined,
    gateBStatus: opts.quality === '544p' ? 'skipped' : undefined,
  };
  return {
    gateA,
    meanLuma: singlePass.meanLuma,
    startThumbB64: singlePass.startThumbB64,
    midThumbB64: singlePass.midThumbB64,
    criticMp4: singlePass.criticMp4,
    inspectionStills: singlePass.inspectionStills,
    vocalSync,
    review,
  };
}

/**
 * Gate B (Strictly Least-Privilege Blind Multimodal Critic via `gemini-decision-1`).
 */
export async function evaluateClip(opts: {
  mp4Buffer: Buffer;
  shot: Shot;
  quality?: Quality;
  style?: string;
  bibleLook?: string;
  songAudioUrl?: string | null;
  masterWavBuffer?: Buffer | null;
  referenceUrls?: string[];
  leadInSec?: number;
  precomputedGateA?: Gate;
  signal?: AbortSignal;
}): Promise<Review> {
  const pre = opts.precomputedGateA ?? (await evaluateGateA(opts));
  const { gateA, vocalSync, review: gateAReview } = pre;

  if (!gateAReview.passed) {
    return gateAReview;
  }

  if (opts.quality === '544p') {
    return { ...gateAReview, gateBStatus: 'skipped' };
  }

  try {
    const client = createClient();
    const input: Array<Record<string, unknown>> = [];
    const needsLazyGateB = pre.inspectionStills === undefined || (pre.criticMp4 === undefined && opts.mp4Buffer.length > 1_800_000);
    const refUrls = (opts.referenceUrls ?? []).slice(0, MAX_ASSETS);
    const [gateBMedia, loadedRefs, audioSlice] = await Promise.all([
      needsLazyGateB ? extractGateBMedia(opts.mp4Buffer, gateA.durationSec, opts.signal) : Promise.resolve(null),
      Promise.all(
        refUrls.map(async (url) => {
          try {
            return await readAssetBuffer(url);
          } catch {
            return null;
          }
        })
      ),
      opts.masterWavBuffer || opts.songAudioUrl
        ? extractSongAudioSlice({
            songAudioUrl: opts.songAudioUrl,
            masterWavBuffer: opts.masterWavBuffer,
            startSec: opts.shot.startSec,
            endSec: opts.shot.endSec,
            signal: opts.signal,
          })
        : Promise.resolve(null),
    ]);
    const criticMp4 = pre.criticMp4 ?? gateBMedia?.criticMp4 ?? opts.mp4Buffer;
    const inspectionStills = pre.inspectionStills ?? gateBMedia?.inspectionStills ?? [];

    for (let i = 0; i < loadedRefs.length; i++) {
      const ref = loadedRefs[i];
      if (!ref) continue;
      input.push({ type: 'text', text: `Reference image ${i + 1}:\n` });
      input.push({
        type: 'image',
        mime_type: ref.mimeType === 'image/png' || ref.mimeType === 'image/webp' ? ref.mimeType : 'image/jpeg',
        resolution: 'low',
        data: ref.buffer.toString('base64'),
      });
    }

    if (audioSlice) {
      input.push({ type: 'text', text: '\nAccompanying musical phrase:\n' });
      input.push({
        type: 'audio',
        mime_type: 'audio/mp3',
        data: audioSlice.toString('base64'),
      });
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
      input.push({
        type: 'text',
        text: `\nHigh-resolution inspection still ${i + 1} (${st.label}) for hand, finger, face, and contact audit:\n`,
      });
      input.push({
        type: 'image',
        mime_type: 'image/jpeg',
        resolution: 'medium',
        data: st.jpeg.toString('base64'),
      });
    }

    const styleHeader = [
      opts.style && opts.style !== 'auto' ? `Visual style: ${opts.style}` : '',
      opts.bibleLook ? `Visual medium & look: ${opts.bibleLook}` : '',
    ]
      .filter(Boolean)
      .join(' | ');

    input.push({
      type: 'text',
      text: `\n${styleHeader ? `${styleHeader}\n` : ''}Intended shot direction: ${opts.shot.prompt}${opts.shot.camera ? ` | Camera: ${opts.shot.camera}` : ''}${opts.shot.motion ? ` | Motion: ${opts.shot.motion}` : ''}\n`,
    });

    const questions: Record<string, unknown> = {
      has_motion: {
        type: 'noul',
        instructions:
          'Does the candidate video exhibit clear, genuine subject or camera motion across the clip rather than remaining frozen, blank, or barely shifting?',
      },
      follows_direction: {
        type: 'noul',
        instructions: 'Does the candidate video faithfully depict the intended shot direction, subject, and artistic style?',
      },
      artifact_free: {
        type: 'noul',
        instructions:
          'Evaluating faithfully relative to the intended artistic medium (whether live-action, ink stickmen, cel anime, watercolor, clay, diorama, or woodcut), is the clip free from unintended visual collapse, blank/empty frames, severe glitching, or garbled unintended text/watermarks?',
      },
      anatomy_intact: {
        type: 'noul',
        instructions:
          'Evaluating strictly relative to the intended visual style (never demanding photorealistic five-fingered hands or realistic faces on stylized minimalist/ink/stickman/clay/animated characters), are subjects coherent for their medium without unintentional extra/severed limbs, melted faces, or awkward unintended edge cropping?',
      },
      physics_plausible: {
        type: 'noul',
        instructions:
          'Relative to the chosen visual style, do subject movement, grounding, object contacts, and spatial permanence behave coherently without unintentional teleporting, broken geometry, or limbs clipping through solid objects?',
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
        instructions: 'Do the primary subject identity, palette, and artistic medium stay consistent with the provided reference image(s)?',
      };
    }

    if (opts.shot.lipSync) {
      questions.lip_sync = {
        type: 'noul',
        instructions:
          'Relative to the artistic style (including simplified animated or drawn mouths), do the singing character mouth openings, phrasing pauses, and head/jaw rhythm align convincingly with the accompanying vocal phrase?',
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
    const hasMotion = typeof answers.has_motion?.noul === 'number' ? answers.has_motion.noul : undefined;
    const followsDirection = typeof answers.follows_direction?.noul === 'number' ? answers.follows_direction.noul : undefined;
    const artifactFree = typeof answers.artifact_free?.noul === 'number' ? answers.artifact_free.noul : undefined;
    const anatomyIntact = typeof answers.anatomy_intact?.noul === 'number' ? answers.anatomy_intact.noul : undefined;
    const physicsPlausible = typeof answers.physics_plausible?.noul === 'number' ? answers.physics_plausible.noul : undefined;
    const matchesReferences = typeof answers.matches_references?.noul === 'number' ? answers.matches_references.noul : undefined;
    const lipSyncScore = typeof answers.lip_sync?.noul === 'number' ? answers.lip_sync.noul : undefined;
    const energyFit = typeof answers.energy_fit?.score === 'number' ? answers.energy_fit.score / 4 : undefined;

    const scoreParts = [
      hasMotion,
      followsDirection,
      artifactFree,
      anatomyIntact,
      physicsPlausible,
      energyFit,
      matchesReferences,
      lipSyncScore,
    ].filter((v): v is number => typeof v === 'number' && Number.isFinite(v));

    if (scoreParts.length === 0) {
      return {
        passed: false,
        frozen: false,
        motionMean: gateA.motionMean,
        motionPeakSec: gateA.motionPeakSec,
        durationSec: gateA.durationSec,
        alignedTrimSec: vocalSync?.alignedTrimSec,
        syncOffsetMs: vocalSync?.syncOffsetMs,
        notes: 'Visual quality verification returned incomplete scores',
        gateBStatus: 'error',
        gateBError: 'No numeric critic scores returned',
      };
    }

    const hardFail =
      (hasMotion !== undefined && hasMotion < 0.35 && (answers.has_motion?.confidence ?? 0) >= 0.7) ||
      (artifactFree !== undefined && artifactFree < 0.3 && (answers.artifact_free?.confidence ?? 0) >= 0.7) ||
      (anatomyIntact !== undefined && anatomyIntact < 0.45 && (answers.anatomy_intact?.confidence ?? 0) >= 0.7) ||
      (physicsPlausible !== undefined && physicsPlausible < 0.4 && (answers.physics_plausible?.confidence ?? 0) >= 0.7) ||
      (followsDirection !== undefined && followsDirection < 0.25 && (answers.follows_direction?.confidence ?? 0) >= 0.75) ||
      (lipSyncScore !== undefined && lipSyncScore < 0.45 && (answers.lip_sync?.confidence ?? 0) >= 0.7);

    const reasons: string[] = [];
    if (hasMotion !== undefined && hasMotion < 0.45) reasons.push('Low visual motion');
    if (followsDirection !== undefined && followsDirection < 0.45) reasons.push('Weak match to direction');
    if (artifactFree !== undefined && artifactFree < 0.45) reasons.push('Visual artifacts or unintended text detected');
    if (anatomyIntact !== undefined && anatomyIntact < 0.55) reasons.push('Deformed hands, cropped limbs, or facial anatomy issue detected');
    if (physicsPlausible !== undefined && physicsPlausible < 0.5) reasons.push('Unnatural physics, object merging, or gravity violation detected');
    if (matchesReferences !== undefined && matchesReferences < 0.45) reasons.push('Reference drift');
    if (lipSyncScore !== undefined && lipSyncScore < 0.55) reasons.push('Weak vocal lip-sync alignment');

    const compositeScore = round3(scoreParts.reduce((s, v) => s + v, 0) / scoreParts.length);

    return {
      passed: !hardFail,
      frozen: false,
      motionMean: gateA.motionMean,
      motionPeakSec: gateA.motionPeakSec,
      durationSec: gateA.durationSec,
      hasMotion: hasMotion !== undefined ? round3(hasMotion) : undefined,
      followsDirection: followsDirection !== undefined ? round3(followsDirection) : undefined,
      matchesReferences: matchesReferences !== undefined ? round3(matchesReferences) : undefined,
      artifactFree: artifactFree !== undefined ? round3(artifactFree) : undefined,
      anatomyIntact: anatomyIntact !== undefined ? round3(anatomyIntact) : undefined,
      physicsPlausible: physicsPlausible !== undefined ? round3(physicsPlausible) : undefined,
      energyFit: energyFit !== undefined ? round3(energyFit) : undefined,
      lipSyncScore: lipSyncScore !== undefined ? round3(lipSyncScore) : undefined,
      alignedTrimSec: vocalSync?.alignedTrimSec,
      syncOffsetMs: vocalSync?.syncOffsetMs,
      score: compositeScore,
      notes: reasons.length > 0 ? reasons.join('; ') : undefined,
      gateBStatus: 'ok',
    };
  } catch (err) {
    if (isAbortError(err) || opts.signal?.aborted) throw new CancelledError();
    const errMsg = err instanceof Error ? err.message : String(err);
    console.warn(`[Director Critic] Gate B evaluation error for ${opts.shot.id}:`, errMsg.slice(0, 200));
    return {
      passed: false,
      frozen: false,
      motionMean: gateA.motionMean,
      motionPeakSec: gateA.motionPeakSec,
      durationSec: gateA.durationSec,
      alignedTrimSec: vocalSync?.alignedTrimSec,
      syncOffsetMs: vocalSync?.syncOffsetMs,
      notes: 'Visual quality verification unavailable',
      gateBStatus: 'error',
      gateBError: errMsg.slice(0, 180),
    };
  }
}
