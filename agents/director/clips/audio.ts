import { mkdir, mkdtemp, readFile, rm, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { decodeWave, readWave, sliceWave } from '../../../editing/audio.js';
import { readAudio } from '../../../storage/r2.js';
import { CancelledError, isAbortError, withAbort } from '../jobs.js';
import { runProcess, sha16 } from '../media.js';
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
        const decoded = await decodeWave(buffer);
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

/**
 * Lightweight FFmpeg dry-vocal conditioning (HPF 80 Hz + dynamic normalization + 2.5 kHz presence)
 * used ONLY on the A2V vocal guide slice (final assembly always muxes untouched master WAV).
 */
export async function prepareVocalAudioForA2V(wavSlice: Buffer, signal?: AbortSignal): Promise<Buffer> {
  if (process.env.VITEST) return wavSlice;
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-vprep-'));
  const inPath = join(dir, 'in.wav');
  const outPath = join(dir, 'out.wav');
  try {
    await writeFile(inPath, wavSlice);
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
        '-af',
        'highpass=f=80,dynaudnorm=f=150:g=15,equalizer=f=2500:t=q:w=1.2:g=2.5',
        '-ar',
        '48000',
        '-ac',
        '1',
        outPath,
      ],
      20_000,
      signal
    );
    return await readFile(outPath);
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError('Render cancelled');
    return wavSlice;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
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
