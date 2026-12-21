import { mkdir, readFile, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { decodeWave, readWave, sliceWave } from '../../../editing/audio.js';
import { decodePcm, encodeWaveFromPcm, resampleChannel } from '../../../editing/codec.js';
import { readAudio, readAudioWaveSlice } from '../../../storage/r2.js';
import { CancelledError, isAbortError, withAbort } from '../jobs.js';
import { sha16 } from '../media.js';
import type { Shot } from '../types.js';

const WAV_CACHE_DIR = join(tmpdir(), 'rawchunks-wav-cache');
const WAV_CACHE_TTL_MS = 20 * 60_000;
const WAV_CACHE_MAX_FILES = 24;
const wavCacheEntries = new Map<string, { path: string; expiresAt: number }>();
const inflightWavDecodes = new Map<string, Promise<Buffer | null>>();

function pruneWavCache(): void {
  const now = Date.now();
  for (const [url, entry] of wavCacheEntries.entries()) {
    if (entry.expiresAt <= now) {
      wavCacheEntries.delete(url);
      void unlink(entry.path).catch(() => {});
    }
  }
  while (wavCacheEntries.size > WAV_CACHE_MAX_FILES) {
    const oldest = wavCacheEntries.keys().next().value;
    if (!oldest) break;
    const entry = wavCacheEntries.get(oldest);
    wavCacheEntries.delete(oldest);
    if (entry) void unlink(entry.path).catch(() => {});
  }
}

/**
 * Read a song master or persisted Song R2 stem WAV from local tmpfs cache (0ms hit after pre-warm)
 * or download+decode once with in-flight deduplication across concurrent operations.
 */
export async function readOrWarmAudioWav(url: string, signal?: AbortSignal): Promise<Buffer | null> {
  if (!url) return null;
  if (signal?.aborted) throw new CancelledError('Render cancelled');

  if (!process.env.VITEST) {
    pruneWavCache();
    const cached = wavCacheEntries.get(url);
    if (cached && cached.expiresAt > Date.now()) {
      try {
        const buf = await readFile(cached.path);
        if (buf.length > 44) {
          cached.expiresAt = Date.now() + WAV_CACHE_TTL_MS;
          return buf;
        }
      } catch {
        wavCacheEntries.delete(url);
      }
    }
  }

  let pending = inflightWavDecodes.get(url);
  if (!pending) {
    pending = (async () => {
      try {
        const { buffer } = await readAudio(url);
        const decoded = await decodeWave(buffer, { format: 1, bits: 16 });
        if (!process.env.VITEST && decoded.length > 44) {
          await mkdir(WAV_CACHE_DIR, { recursive: true }).catch(() => {});
          const filePath = join(WAV_CACHE_DIR, `${sha16(url)}.wav`);
          await writeFile(filePath, decoded).catch(() => {});
          wavCacheEntries.set(url, { path: filePath, expiresAt: Date.now() + WAV_CACHE_TTL_MS });
          pruneWavCache();
        }
        return decoded;
      } catch {
        return null;
      } finally {
        inflightWavDecodes.delete(url);
      }
    })();
    inflightWavDecodes.set(url, pending);
  }
  return await withAbort(pending, signal);
}

function isWaveUrl(url: string): boolean {
  try {
    return new URL(url).pathname.toLowerCase().endsWith('.wav');
  } catch {
    return url.toLowerCase().endsWith('.wav');
  }
}

export function isAudioWavWarm(url: string): boolean {
  if (!url || process.env.VITEST) return false;
  const cached = wavCacheEntries.get(url);
  return Boolean(cached && cached.expiresAt > Date.now());
}

/**
 * Fast cold-path audio slicer for single-shot renders/edits:
 * - Uses 0ms tmpfs cache when full WAV is already warm on this pod.
 * - Uses ~80ms HTTP Range slicing (`readAudioWaveSlice`) for cold `.wav` masters while warming the
 *   full WAV asynchronously in the background for post-LTX Gate A/B checks.
 * - Falls back to `readOrWarmAudioWav` for compressed stems (`.flac`/`.mp3`/etc.).
 */
export async function sliceColdAudioUrlB64(opts: {
  shot: Shot;
  url: string;
  isVocal: boolean;
  startSec: number;
  endSec: number;
  warmFullInBg?: boolean;
  signal?: AbortSignal;
}): Promise<{ audioB64?: string; fullWav: Buffer | null; fullWavPromise?: Promise<Buffer | null> }> {
  const { shot, url, isVocal, startSec, endSec, warmFullInBg = true, signal } = opts;
  if (!url) return { fullWav: null };
  if (signal?.aborted) throw new CancelledError('Render cancelled');

  if (!isAudioWavWarm(url) && isWaveUrl(url)) {
    const ranged = await withAbort(readAudioWaveSlice(url, { start: startSec, end: endSec }), signal).catch(() => null);
    if (ranged && ranged.buffer.length > 44) {
      const normalized = await decodeWave(ranged.buffer, { format: 1, bits: 16 }).catch(() => ranged.buffer);
      const prepped = isVocal && shot.lipSync ? await prepareVocalAudioForA2V(normalized, signal) : normalized;
      const fullWavPromise = warmFullInBg ? readOrWarmAudioWav(url, signal).catch(() => null) : undefined;
      return {
        audioB64: prepped.toString('base64'),
        fullWav: null,
        fullWavPromise,
      };
    }
  }

  const fullWav = await readOrWarmAudioWav(url, signal);
  if (!fullWav) return { fullWav: null };
  const rawSlice = sliceAudioWindow(fullWav, startSec, endSec);
  if (!rawSlice) return { fullWav };
  const prepped = isVocal && shot.lipSync ? await prepareVocalAudioForA2V(rawSlice, signal) : rawSlice;
  return { audioB64: prepped.toString('base64'), fullWav };
}

export function sliceAudioWindow(wav: Buffer, startSec: number, endSec: number): Buffer | null {
  const { duration } = readWave(wav);
  if (!Number.isFinite(duration) || duration <= 0.05) return null;
  const safeStart = Math.max(0, Math.min(Math.max(0, duration - 0.05), startSec));
  const safeEnd = Math.min(duration, Math.max(safeStart + 0.05, endSec));
  if (safeEnd - safeStart < 0.04) return null;
  return sliceWave(wav, { start: safeStart, end: safeEnd });
}

/**
 * Single source of truth mapping a shot's `lipSync` + `audioTrack` to a stem key (`vocals`, `drums`, etc.)
 * or `null` when silent (`none`) or using master mix (`mix`).
 */
export function resolveShotStemKey(
  shot: Shot,
  hasKey: (key: string) => boolean
): { key: string | null; silent: boolean; isVocal: boolean } {
  if (shot.lipSync) {
    return { key: hasKey('vocals') ? 'vocals' : null, silent: false, isVocal: true };
  }
  const track = (shot.audioTrack || 'mix').toLowerCase();
  if (track === 'none') {
    return { key: null, silent: true, isVocal: false };
  }
  if (track === 'vocals') {
    return { key: hasKey('vocals') ? 'vocals' : null, silent: false, isVocal: true };
  }
  if (track === 'guitar') {
    const key = hasKey('guitar') ? 'guitar' : hasKey('other') ? 'other' : null;
    return { key, silent: false, isVocal: false };
  }
  if (track === 'piano') {
    const key = hasKey('piano') ? 'piano' : hasKey('other') ? 'other' : null;
    return { key, silent: false, isVocal: false };
  }
  if (track === 'drums' || track === 'bass' || track === 'other' || track === 'instrumental') {
    return { key: hasKey(track) ? track : null, silent: false, isVocal: false };
  }
  return { key: null, silent: false, isVocal: false };
}

/**
 * Resolve which decoded WAV buffer drives a shot's Audio-to-Video performance conditioning.
 */
export function resolveShotAudioWav(
  shot: Shot,
  stemsWav: Map<string, Buffer>,
  masterWav: Buffer | null
): { wav: Buffer | null; isVocal: boolean } {
  const { key, silent, isVocal } = resolveShotStemKey(shot, (k) => stemsWav.has(k));
  if (silent) return { wav: null, isVocal: false };
  return { wav: (key ? stemsWav.get(key) : undefined) ?? masterWav, isVocal };
}

function applyBiquadInPlace(
  samples: Float32Array,
  b0: number,
  b1: number,
  b2: number,
  a1: number,
  a2: number
): void {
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

function applyHighpass80(samples: Float32Array, sampleRate: number): void {
  const w0 = (2 * Math.PI * 80) / sampleRate;
  const cosw = Math.cos(w0);
  const alpha = Math.sin(w0) / (2 * Math.SQRT1_2);
  const a0 = 1 + alpha;
  const b0 = (1 + cosw) / (2 * a0);
  const b1 = -(1 + cosw) / a0;
  const b2 = (1 + cosw) / (2 * a0);
  const a1 = (-2 * cosw) / a0;
  const a2 = (1 - alpha) / a0;
  applyBiquadInPlace(samples, b0, b1, b2, a1, a2);
}

function applyPresencePeaking2500(samples: Float32Array, sampleRate: number): void {
  const gainDb = 2.5;
  const q = 1.2;
  const a = Math.pow(10, gainDb / 40);
  const w0 = (2 * Math.PI * 2500) / sampleRate;
  const cosw = Math.cos(w0);
  const alpha = Math.sin(w0) / (2 * q);
  const a0 = 1 + alpha / a;
  const b0 = (1 + alpha * a) / a0;
  const b1 = (-2 * cosw) / a0;
  const b2 = (1 - alpha * a) / a0;
  const a1 = (-2 * cosw) / a0;
  const a2 = (1 - alpha / a) / a0;
  applyBiquadInPlace(samples, b0, b1, b2, a1, a2);
}

function applyDynamicRmsNormalization(samples: Float32Array, sampleRate: number): void {
  const frameLen = Math.max(1, Math.round(0.15 * sampleRate));
  const numFrames = Math.ceil(samples.length / frameLen);
  if (numFrames === 0) return;

  const targetRms = 0.2;
  const peakCeiling = 0.92;
  const maxGain = 10.0;
  const noiseFloor = 1e-4;
  const rawGains = new Float32Array(numFrames);

  for (let f = 0; f < numFrames; f++) {
    const start = f * frameLen;
    const end = Math.min(samples.length, start + frameLen);
    let sumSq = 0;
    let peak = 0;
    for (let i = start; i < end; i++) {
      const s = samples[i];
      const abs = s < 0 ? -s : s;
      if (abs > peak) peak = abs;
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, end - start));
    if (rms <= noiseFloor) {
      rawGains[f] = 1.0;
    } else {
      rawGains[f] = Math.min(maxGain, targetRms / rms, peakCeiling / Math.max(peak, 1e-6));
    }
  }

  // 15-frame Gaussian smoothing window matching dynaudnorm f=150:g=15
  const radius = 7;
  const sigma = 3.0;
  const kernel = new Float32Array(radius * 2 + 1);
  for (let k = -radius; k <= radius; k++) {
    kernel[k + radius] = Math.exp(-(k * k) / (2 * sigma * sigma));
  }

  const smoothGains = new Float32Array(numFrames);
  for (let f = 0; f < numFrames; f++) {
    let wSum = 0;
    let gSum = 0;
    for (let k = -radius; k <= radius; k++) {
      const idx = Math.max(0, Math.min(numFrames - 1, f + k));
      const w = kernel[k + radius];
      gSum += rawGains[idx] * w;
      wSum += w;
    }
    smoothGains[f] = wSum > 0 ? gSum / wSum : 1.0;
  }

  for (let i = 0; i < samples.length; i++) {
    const pos = i / frameLen - 0.5;
    const f0 = Math.max(0, Math.min(numFrames - 1, Math.floor(pos)));
    const f1 = Math.max(0, Math.min(numFrames - 1, f0 + 1));
    const frac = Math.max(0, Math.min(1, pos - f0));
    const gain = smoothGains[f0] * (1 - frac) + smoothGains[f1] * frac;
    samples[i] *= gain;
  }
}

/**
 * Pure-TS dry-vocal conditioning (80 Hz HPF + dynamic RMS gain smoothing + 2.5 kHz +2.5 dB peaking EQ
 * -> 48 kHz mono 16-bit WAV) used ONLY on the A2V vocal guide slice. Zero subprocesses.
 */
export async function prepareVocalAudioForA2V(wavSlice: Buffer, signal?: AbortSignal): Promise<Buffer> {
  if (signal?.aborted) throw new CancelledError('Render cancelled');
  try {
    const pcm = await decodePcm(wavSlice);
    if (signal?.aborted) throw new CancelledError('Render cancelled');
    const len = pcm.left.length;
    if (len === 0) return wavSlice;

    const monoRaw = new Float32Array(len);
    if (pcm.channels >= 2) {
      for (let i = 0; i < len; i++) {
        monoRaw[i] = 0.5 * (pcm.left[i] + pcm.right[i]);
      }
    } else {
      monoRaw.set(pcm.left);
    }

    const targetRate = 48000;
    const mono = pcm.sampleRate === targetRate ? monoRaw : resampleChannel(monoRaw, pcm.sampleRate, targetRate);

    applyHighpass80(mono, targetRate);
    applyDynamicRmsNormalization(mono, targetRate);
    applyPresencePeaking2500(mono, targetRate);

    // Smooth soft ceiling above 0.92 to prevent digital clipping
    for (let i = 0; i < mono.length; i++) {
      const s = mono[i];
      const abs = s < 0 ? -s : s;
      if (abs > 0.92) {
        const excess = (abs - 0.92) / 0.08;
        const limited = 0.92 + 0.06 * Math.tanh(excess);
        mono[i] = s < 0 ? -limited : limited;
      }
    }

    return encodeWaveFromPcm(
      { left: mono, right: mono, channels: 1, sampleRate: targetRate },
      { format: 1, channels: 1, rate: targetRate, bits: 16 }
    );
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError('Render cancelled');
    return wavSlice;
  }
}

/**
 * Resolve and slice a shot's A2V audio conditioning window into base64 WAV, applying
 * dry-vocal conditioning when `lipSync` is active on a vocal stem.
 */
export async function sliceShotAudioB64(opts: {
  shot: Shot;
  stemsWav: Map<string, Buffer>;
  masterWav: Buffer | null;
  startSec: number;
  endSec: number;
  signal?: AbortSignal;
}): Promise<{ wav: Buffer | null; audioB64?: string }> {
  const { wav, isVocal } = resolveShotAudioWav(opts.shot, opts.stemsWav, opts.masterWav);
  if (!wav) return { wav: null };
  const rawSlice = sliceAudioWindow(wav, opts.startSec, opts.endSec);
  if (!rawSlice) return { wav };
  const prepped = isVocal && opts.shot.lipSync ? await prepareVocalAudioForA2V(rawSlice, opts.signal) : rawSlice;
  return { wav, audioB64: prepped.toString('base64') };
}
