import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { withJobLock } from '../broker/valkey.js';
import { cached, cacheGet, cacheSet } from '../databases/cache.js';
import { encodeMono16Wave, readSample, readWave } from './audio.js';
import { runDspTask } from './pool.js';
import { runtime } from '../config.js';

export function setAnalysisCrossPodLock(enabled: boolean): void {
  runtime.analysisCrossPodLockDefault = enabled;
}

export interface Beat {
  index: number;
  bar: number;
  beatInBar: number;
  t: number;
  strength: number;
}

export interface Bar {
  index: number;
  startSec: number;
  endSec: number;
  energy: number;
  centroidHz: number;
  bandwidthHz: number;
  flatness: number;
  chroma: number[];
}

export interface Hit {
  t: number;
  strength: number;
}

export interface Rhythm {
  bpm: number;
  pulseBpm: number;
  meter: number;
  keyScale?: string | null;
  keyConfidence?: number;
  durationSec: number;
  beats: Beat[];
  bars: Bar[];
  hits: Hit[];
  segments: number[];
}

export interface Highlight {
  startSec: number;
  endSec: number;
  durationSec: number;
  bpm: number;
  score: number;
  peaks: number[];
}

export interface Cue {
  kind: 'chorus' | 'line';
  start: number;
  end?: number;
}

const ANALYSIS_CACHE_TTL_SEC = 7 * 24 * 3600;
const ANALYSIS_L1_TTL_MS = 10 * 60_000;
const ANALYZE_SCRIPT_PATH = fileURLToPath(new URL('./analyze.py', import.meta.url));

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function resolveLibrosaPython(): string {
  const envPy = process.env.LIBROSA_PYTHON?.trim();
  if (envPy && existsSync(envPy)) return envPy;
  const localVenv = join(process.cwd(), '.venv', 'bin', 'python');
  if (existsSync(localVenv)) return localVenv;
  const optVenv = '/opt/librosa-venv/bin/python';
  if (existsSync(optVenv)) return optVenv;
  return 'python3';
}

interface Job {
  resolve: (value: any) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout;
  cleanup?: () => void;
}

function createAnalysisAbortError(): Error {
  return Object.assign(new Error('Audio analysis aborted'), { name: 'AbortError', statusCode: 499 });
}

class LibrosaWorker {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private pending = new Map<string, Job>();
  private stderrTail = '';

  private ensureProcess(): ChildProcessWithoutNullStreams {
    if (this.proc && !this.proc.killed && this.proc.exitCode === null) {
      return this.proc;
    }
    const pythonBin = resolveLibrosaPython();
    const child = spawn(pythonBin, [ANALYZE_SCRIPT_PATH], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: {
        ...process.env,
        PYTHONUNBUFFERED: '1',
        OMP_NUM_THREADS: '1',
        OPENBLAS_NUM_THREADS: '1',
        MKL_NUM_THREADS: '1',
        NUMBA_CACHE_DIR: process.env.NUMBA_CACHE_DIR || join(tmpdir(), 'numba-cache'),
      },
    });
    child.unref();
    this.stderrTail = '';

    const rl = createInterface({ input: child.stdout });
    rl.on('line', (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      try {
        const msg = JSON.parse(trimmed) as { id?: string; ok?: boolean; result?: unknown; error?: string };
        if (!msg.id) return;
        const job = this.pending.get(msg.id);
        if (!job) return;
        this.pending.delete(msg.id);
        clearTimeout(job.timer);
        job.cleanup?.();
        if (msg.ok && msg.result) {
          job.resolve(msg.result);
        } else {
          job.reject(new Error(msg.error || 'Librosa analysis failed'));
        }
      } catch {
        // ignore non-JSON stdout lines
      }
    });

    child.stderr.on('data', (chunk) => {
      this.stderrTail = (this.stderrTail + String(chunk)).slice(-2048);
    });

    const failAll = (reason: string) => {
      for (const [id, job] of this.pending.entries()) {
        clearTimeout(job.timer);
        job.cleanup?.();
        job.reject(new Error(reason));
        this.pending.delete(id);
      }
      if (this.proc === child) {
        this.proc = null;
      }
    };

    child.on('error', (err) => {
      failAll(`Librosa worker spawn failed: ${err.message}`);
    });
    child.on('exit', (code, sig) => {
      const detail = this.stderrTail.trim();
      failAll(`Librosa worker exited (${code ?? sig ?? 'unknown'})${detail ? `: ${detail}` : ''}`);
    });

    this.proc = child;
    return child;
  }

  request<T>(payload: Record<string, unknown>, signal?: AbortSignal): Promise<T> {
    if (signal?.aborted) {
      return Promise.reject(createAnalysisAbortError());
    }
    const child = this.ensureProcess();
    const id = randomUUID();
    return new Promise<T>((resolve, reject) => {
      let onAbort: (() => void) | undefined;
      const cleanup = () => {
        if (signal && onAbort) {
          signal.removeEventListener('abort', onAbort);
          onAbort = undefined;
        }
      };
      const timer = setTimeout(() => {
        if (this.pending.delete(id)) {
          cleanup();
          reject(new Error('Librosa analysis timed out'));
        }
      }, 120_000);
      timer.unref?.();
      if (signal) {
        onAbort = () => {
          if (this.pending.delete(id)) {
            clearTimeout(timer);
            cleanup();
            reject(createAnalysisAbortError());
          }
        };
        signal.addEventListener('abort', onAbort, { once: true });
      }
      this.pending.set(id, { resolve, reject, timer, cleanup });
      const req = JSON.stringify({ id, ...payload });
      child.stdin.write(`${req}\n`, (err) => {
        if (err && this.pending.delete(id)) {
          clearTimeout(timer);
          cleanup();
          reject(err);
        }
      });
    });
  }
}

const localWorker = new LibrosaWorker();

export function compactWaveForAnalysis(audioBuffer: Buffer): Buffer {
  // Librosa always decodes at 22,050 Hz mono; downmixing/resampling large PCM WAVs keeps even 600s tracks < 27 MiB (Cloud Run HTTP/1.1 cap is 32 MiB).
  if (audioBuffer.length < 44 || audioBuffer.toString('ascii', 0, 4) !== 'RIFF' || audioBuffer.toString('ascii', 8, 12) !== 'WAVE') {
    return audioBuffer;
  }
  try {
    const w = readWave(audioBuffer);
    const targetRate = Math.min(w.rate, 22050);
    if (w.channels === 1 && w.bits === 16 && w.format === 1 && w.rate <= targetRate) return audioBuffer;
    const outFrames = Math.max(1, Math.round((w.frames * targetRate) / w.rate));
    const pcm = Buffer.alloc(outFrames * 2);
    const readMono = (frame: number): number => {
      const f = frame < 0 ? 0 : frame >= w.frames ? w.frames - 1 : frame;
      let sum = 0;
      for (let ch = 0; ch < w.channels; ch++) {
        sum += readSample(w, f, ch);
      }
      return sum / w.channels;
    };
    const ratio = w.rate / targetRate;
    const halfTaps = 8;
    const taps = halfTaps * 2 + 1;
    const phases = 64;
    const fc = Math.min(0.45, 0.45 / ratio);
    const kernel = new Float64Array(phases * taps);
    for (let p = 0; p < phases; p++) {
      const frac = p / (phases - 1);
      let sum = 0;
      const base = p * taps;
      for (let k = -halfTaps; k <= halfTaps; k++) {
        const d = k - frac;
        const u = (k + halfTaps - frac) / (taps - 1);
        const win = u >= 0 && u <= 1
          ? 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u)
          : 0;
        const x = 2 * fc * d;
        const sinc = Math.abs(x) < 1e-8 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
        const weight = sinc * win;
        kernel[base + k + halfTaps] = weight;
        sum += weight;
      }
      if (sum !== 0) {
        for (let idx = 0; idx < taps; idx++) kernel[base + idx] /= sum;
      }
    }
    for (let i = 0; i < outFrames; i++) {
      const pos = i * ratio;
      const f0 = Math.floor(pos);
      const frac = pos - f0;
      const phaseBase = Math.round(frac * (phases - 1)) * taps;
      let s = 0;
      for (let k = -halfTaps; k <= halfTaps; k++) {
        s += readMono(f0 + k) * kernel[phaseBase + k + halfTaps];
      }
      const clamped = s < -1 ? -1 : s > 1 ? 1 : s;
      pcm.writeInt16LE(Math.round(clamped * 32767), i * 2);
    }
    return encodeMono16Wave(pcm, targetRate);
  } catch {
    return audioBuffer;
  }
}

async function callRemote<T>(
  endpoint: '/rhythm' | '/highlight',
  audioBuffer: Buffer,
  options: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<T> {
  if (signal?.aborted) {
    throw createAnalysisAbortError();
  }
  const baseUrl = (process.env.ANALYZE_API_URL || '').trim().replace(/\/+$/, '');
  const apiKey = (process.env.ACESTEP_API_KEY || '').trim();
  const rawPayload = await runDspTask<Uint8Array>(
    'compactWave',
    { wav: audioBuffer },
    () => compactWaveForAnalysis(audioBuffer),
    15_000,
  );
  if (signal?.aborted) {
    throw createAnalysisAbortError();
  }
  const payload = Buffer.isBuffer(rawPayload)
    ? rawPayload
    : Buffer.from(rawPayload.buffer, rawPayload.byteOffset, rawPayload.byteLength);
  const headers: Record<string, string> = {
    'content-type': 'application/octet-stream',
    'x-analyze-options': Buffer.from(JSON.stringify(options), 'utf8').toString('base64'),
  };
  if (apiKey) headers.authorization = `Bearer ${apiKey}`;
  const timeoutSignal = AbortSignal.timeout(120_000);
  const fetchSignal = signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal;
  let response: Response;
  try {
    response = await fetch(`${baseUrl}${endpoint}`, {
      method: 'POST',
      headers,
      body: new Uint8Array(payload),
      signal: fetchSignal,
    });
  } catch (err) {
    if (signal?.aborted) {
      throw createAnalysisAbortError();
    }
    throw err;
  }
  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText);
    throw new Error(`Analyze service ${endpoint} failed (${response.status}): ${detail}`);
  }
  return (await response.json()) as T;
}

function analysisCacheKey(kind: 'rhythm' | 'highlight', audioBuffer: Buffer, options: Record<string, unknown>): string {
  const audioHash = createHash('sha256').update(audioBuffer).digest('hex');
  const optsHash = createHash('sha256').update(JSON.stringify(options)).digest('hex').slice(0, 16);
  return `analysis:${kind}:${audioHash}:${optsHash}`;
}

function normalizeMeter(raw?: string | number): number {
  let num: number;
  if (typeof raw === 'string') {
    const head = raw.trim().split('/')[0];
    num = Number(head);
  } else {
    num = Number(raw);
  }
  return Number.isFinite(num) && num >= 2 && num <= 7 ? Math.round(num) : 4;
}

function normalizeRhythmOptions(options?: { bpm?: number; meter?: string | number }): { bpm?: number; meter: number } {
  const rawBpm = options?.bpm;
  const bpm =
    rawBpm !== undefined && Number.isFinite(Number(rawBpm)) && Number(rawBpm) > 0
      ? Math.round(Number(rawBpm) * 100) / 100
      : undefined;
  const meter = normalizeMeter(options?.meter);
  return { ...(bpm !== undefined ? { bpm } : {}), meter };
}

export function rhythmUrlCacheKey(
  canonicalUrl: string,
  options?: { bpm?: number; meter?: string | number },
): string {
  const normalized = normalizeRhythmOptions(options);
  const bpmPart = normalized.bpm !== undefined ? String(normalized.bpm) : 'auto';
  return `analysis:rhythm:url:${canonicalUrl}|bpm=${bpmPart}|m=${normalized.meter}`;
}

/**
 * Non-blocking cache-only rhythm lookup (<2 ms) for dispatchEditTask and /analysis hot paths.
 * Never downloads audio or invokes librosa synchronously.
 */
export async function peekCachedRhythm(
  canonicalUrl: string,
  options?: { bpm?: number; meter?: string | number },
): Promise<Rhythm | null> {
  if (!canonicalUrl) return null;
  const hit = await cacheGet<Rhythm>(rhythmUrlCacheKey(canonicalUrl, options), ANALYSIS_L1_TTL_MS);
  return hit ?? null;
}

/**
 * Objective Librosa 1.0.1 musical analysis (beats, bars, spectral features, chroma, key, onsets, segments).
 */
export async function analyzeRhythm(
  audioBuffer: Buffer,
  options: { bpm?: number; meter?: string | number; cacheUrl?: string; signal?: AbortSignal } = {},
): Promise<Rhythm> {
  const signal = options.signal;
  if (signal?.aborted) {
    throw createAnalysisAbortError();
  }
  const normalized = normalizeRhythmOptions(options);
  const key = analysisCacheKey('rhythm', audioBuffer, normalized);
  const computeRhythm = async (): Promise<Rhythm> => {
    if (signal?.aborted) {
      throw createAnalysisAbortError();
    }
    if ((process.env.ANALYZE_API_URL || '').trim()) {
      return callRemote<Rhythm>('/rhythm', audioBuffer, normalized, signal);
    }
    const dir = await mkdtemp(join(tmpdir(), 'rawchunks-librosa-'));
    const filePath = join(dir, 'audio.wav');
    try {
      if (signal?.aborted) {
        throw createAnalysisAbortError();
      }
      await writeFile(filePath, audioBuffer);
      return await localWorker.request<Rhythm>({ path: filePath, ...normalized }, signal);
    } finally {
      await rm(dir, { recursive: true, force: true }).catch((rmErr) => {
        console.warn('[Analysis] Failed to remove temp librosa dir:', dir, rmErr instanceof Error ? rmErr.message : rmErr);
      });
    }
  };
  const useCrossPodLock = runtime.analysisCrossPodLockDefault || process.env.TEST_CACHE_ENABLED === 'true';
  const result = await cached<Rhythm>(key, ANALYSIS_CACHE_TTL_SEC, ANALYSIS_L1_TTL_MS, async () => {
    if (!useCrossPodLock) {
      return computeRhythm();
    }
    return withJobLock(key, async () => {
      const peerHit = await cacheGet<Rhythm>(key, ANALYSIS_L1_TTL_MS);
      if (peerHit) return peerHit;
      const computed = await computeRhythm();
      await cacheSet(key, computed, ANALYSIS_CACHE_TTL_SEC, ANALYSIS_L1_TTL_MS).catch((cacheErr) => {
        console.warn('[Analysis] Failed to cache rhythm by hash:', key, cacheErr instanceof Error ? cacheErr.message : cacheErr);
      });
      return computed;
    });
  });
  if (signal?.aborted) {
    throw createAnalysisAbortError();
  }
  if (options.cacheUrl) {
    void cacheSet(rhythmUrlCacheKey(options.cacheUrl, normalized), result, ANALYSIS_CACHE_TTL_SEC, ANALYSIS_L1_TTL_MS).catch((cacheErr) => {
      console.warn('[Analysis] Failed to cache rhythm by URL:', options.cacheUrl, cacheErr instanceof Error ? cacheErr.message : cacheErr);
    });
  }
  return result;
}

/**
 * Objective Librosa 1.0.1 musical hook / chorus window detector.
 */
export async function analyzeHighlight(
  audioBuffer: Buffer,
  options: {
    targetSec?: number;
    minSec?: number;
    maxSec?: number;
    bpm?: number;
    meter?: number;
    lyricsCues?: Cue[];
    peakBins?: number;
    signal?: AbortSignal;
  } = {},
): Promise<Highlight> {
  const signal = options.signal;
  if (signal?.aborted) {
    throw createAnalysisAbortError();
  }
  const normalized = {
    targetSec: options.targetSec ?? 18,
    minSec: options.minSec ?? 15,
    maxSec: options.maxSec ?? 20,
    ...(options.bpm !== undefined && Number.isFinite(options.bpm) ? { bpm: options.bpm } : {}),
    meter: options.meter && options.meter >= 2 && options.meter <= 7 ? Math.round(options.meter) : 4,
    ...(options.lyricsCues?.length ? { lyricsCues: options.lyricsCues } : {}),
    peakBins: options.peakBins ?? 64,
  };
  const key = analysisCacheKey('highlight', audioBuffer, normalized);
  return cached<Highlight>(key, ANALYSIS_CACHE_TTL_SEC, ANALYSIS_L1_TTL_MS, async () => {
    if (signal?.aborted) {
      throw createAnalysisAbortError();
    }
    if ((process.env.ANALYZE_API_URL || '').trim()) {
      return callRemote<Highlight>('/highlight', audioBuffer, normalized, signal);
    }
    const dir = await mkdtemp(join(tmpdir(), 'rawchunks-highlight-'));
    const filePath = join(dir, 'audio.wav');
    try {
      if (signal?.aborted) {
        throw createAnalysisAbortError();
      }
      await writeFile(filePath, audioBuffer);
      return await localWorker.request<Highlight>({ mode: 'highlight', path: filePath, ...normalized }, signal);
    } finally {
      await rm(dir, { recursive: true, force: true }).catch((rmErr) => {
        console.warn('[Analysis] Failed to remove temp highlight dir:', dir, rmErr instanceof Error ? rmErr.message : rmErr);
      });
    }
  });
}

export interface ScoreSection {
  id: string;
  label: string;
  startSec: number;
  endSec: number;
  energy: number;
}

export interface ScoreChord {
  chord: string;
  root: string;
  quality: 'maj' | 'min' | '7' | 'm7' | 'maj7';
  startSec: number;
  endSec: number;
  confidence: number;
}

export interface ScoreWord {
  text: string;
  start: number;
  end: number;
}

export interface SongScore extends Rhythm {
  sections: ScoreSection[];
  chords: ScoreChord[];
  words: ScoreWord[];
}

const CHROMA_ROOTS = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'] as const;

const CHORD_TEMPLATES: Array<{ quality: ScoreChord['quality']; suffix: string; intervals: number[] }> = [
  { quality: 'maj', suffix: '', intervals: [0, 4, 7] },
  { quality: 'min', suffix: 'm', intervals: [0, 3, 7] },
  { quality: '7', suffix: '7', intervals: [0, 4, 7, 10] },
  { quality: 'm7', suffix: 'm7', intervals: [0, 3, 7, 10] },
  { quality: 'maj7', suffix: 'maj7', intervals: [0, 4, 7, 11] },
];

export function matchChromaToChord(chroma: number[]): { chord: string; root: string; quality: ScoreChord['quality']; confidence: number } | null {
  if (!Array.isArray(chroma) || chroma.length !== 12) return null;
  let norm = 0;
  for (let i = 0; i < 12; i++) norm += chroma[i] * chroma[i];
  if (norm <= 1e-9) return null;
  const invNorm = 1 / Math.sqrt(norm);

  let bestScore = -1;
  let bestRoot = 'C';
  let bestQuality: ScoreChord['quality'] = 'maj';
  let bestSuffix = '';

  for (let rootIdx = 0; rootIdx < 12; rootIdx++) {
    for (const tpl of CHORD_TEMPLATES) {
      let dot = 0;
      for (const iv of tpl.intervals) {
        dot += chroma[(rootIdx + iv) % 12] * invNorm;
      }
      // Small parsimony preference for triads unless 7th clearly adds energy
      const score = dot / Math.sqrt(tpl.intervals.length) - (tpl.intervals.length > 3 ? 0.03 : 0);
      if (score > bestScore) {
        bestScore = score;
        bestRoot = CHROMA_ROOTS[rootIdx];
        bestQuality = tpl.quality;
        bestSuffix = tpl.suffix;
      }
    }
  }
  if (bestScore < 0.35) return null;
  return {
    chord: `${bestRoot}${bestSuffix}`,
    root: bestRoot,
    quality: bestQuality,
    confidence: round3(clamp(bestScore, 0, 1)),
  };
}

/**
 * Enrich Librosa Rhythm into a normalized SongScore (sections, chords, words)
 * while preserving every Rhythm field verbatim.
 */
export function buildSongScore(rhythm: Rhythm, words: ScoreWord[] = []): SongScore {
  const duration = Math.max(0, rhythm.durationSec || 0);
  const rawBounds = [
    0,
    ...(rhythm.segments || []).filter((t) => Number.isFinite(t) && t > 0.5 && t < duration - 0.5),
    duration,
  ].sort((a, b) => a - b);
  const bounds: number[] = [];
  for (const t of rawBounds) {
    if (bounds.length === 0 || t - bounds[bounds.length - 1] >= 0.5) bounds.push(round3(t));
  }
  if (bounds.length < 2 && duration > 0) {
    bounds.splice(0, bounds.length, 0, round3(duration));
  }

  const sectionEnergies = bounds.slice(0, -1).map((startSec, idx) => {
    const endSec = bounds[idx + 1];
    const inSec = (rhythm.bars || []).filter((b) => b.startSec < endSec && b.endSec > startSec);
    const energy = inSec.length ? inSec.reduce((acc, b) => acc + (b.energy || 0), 0) / inSec.length : 0.5;
    return { startSec, endSec, energy: round3(energy) };
  });
  const maxEnergy = sectionEnergies.reduce((m, s) => Math.max(m, s.energy), 0.001);
  const sections: ScoreSection[] = sectionEnergies.map((s, idx) => {
    const ratio = s.energy / maxEnergy;
    const isFirst = idx === 0;
    const isLast = idx === sectionEnergies.length - 1 && sectionEnergies.length > 2;
    const label = isFirst && ratio < 0.72
      ? 'Intro'
      : isLast && ratio < 0.75
        ? 'Outro'
        : ratio >= 0.85
          ? 'Chorus'
          : ratio < 0.55
            ? 'Bridge'
            : 'Verse';
    return {
      id: `sec-${idx + 1}`,
      label,
      startSec: s.startSec,
      endSec: s.endSec,
      energy: s.energy,
    };
  });

  const chords: ScoreChord[] = [];
  for (const bar of rhythm.bars || []) {
    const matched = matchChromaToChord(bar.chroma);
    if (!matched) continue;
    const prev = chords[chords.length - 1];
    if (prev && prev.chord === matched.chord && Math.abs(prev.endSec - bar.startSec) <= 0.15) {
      prev.endSec = round3(bar.endSec);
      prev.confidence = round3((prev.confidence + matched.confidence) / 2);
    } else {
      chords.push({
        chord: matched.chord,
        root: matched.root,
        quality: matched.quality,
        startSec: round3(bar.startSec),
        endSec: round3(bar.endSec),
        confidence: matched.confidence,
      });
    }
  }

  return {
    ...rhythm,
    sections,
    chords,
    words,
  };
}

/**
 * Snap a timestamp to the nearest bar boundary (within tolerance) or beat boundary.
 */
export function snapToGrid(t: number, bars: Bar[], beats: Beat[], durationSec: number): number {
  if (t <= 0.15) return 0;
  if (durationSec - t <= 0.15) return round3(durationSec);

  let bestBar = -1;
  let bestBarDist = Infinity;
  for (const b of bars) {
    const d = Math.abs(b.startSec - t);
    if (d < bestBarDist) {
      bestBarDist = d;
      bestBar = b.startSec;
    }
  }
  if (bestBar >= 0 && bestBarDist <= 0.65) return round3(bestBar);

  let bestBeat = t;
  let bestBeatDist = Infinity;
  for (const bt of beats) {
    const d = Math.abs(bt.t - t);
    if (d < bestBeatDist) {
      bestBeatDist = d;
      bestBeat = bt.t;
    }
  }
  return round3(clamp(bestBeat, 0, durationSec));
}
