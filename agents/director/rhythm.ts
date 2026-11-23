import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { getDirectorLimits } from './skills.js';
import {
  FPS,
  MAX_ASSETS,
  type Accent,
  type Asset,
  type Bar,
  type Beat,
  type Continuity,
  type Hit,
  type Lyric,
  type Mode,
  type Quality,
  type Shot,
  type Structure,
  type Track,
  type Transition,
  type Vocal,
} from './state.js';

export interface Rhythm {
  bpm: number;
  pulseBpm: number;
  meter: number;
  durationSec: number;
  beats: Beat[];
  bars: Bar[];
  hits: Hit[];
  segments: number[];
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

const ANALYZE_SCRIPT_PATH = fileURLToPath(new URL('./analyze.py', import.meta.url));

function resolveLibrosaPython(): string {
  const envPy = process.env.LIBROSA_PYTHON?.trim();
  if (envPy && existsSync(envPy)) return envPy;
  const localVenv = join(process.cwd(), '.venv', 'bin', 'python');
  if (existsSync(localVenv)) return localVenv;
  const optVenv = '/opt/librosa-venv/bin/python';
  if (existsSync(optVenv)) return optVenv;
  return 'python3';
}

interface PendingJob {
  resolve: (value: Rhythm) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout;
}

class LibrosaWorker {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private pending = new Map<string, PendingJob>();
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
        const msg = JSON.parse(trimmed) as { id?: string; ok?: boolean; result?: Rhythm; error?: string };
        if (!msg.id) return;
        const job = this.pending.get(msg.id);
        if (!job) return;
        this.pending.delete(msg.id);
        clearTimeout(job.timer);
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

  analyzePath(path: string, options: { bpm?: number; meter?: number } = {}): Promise<Rhythm> {
    const child = this.ensureProcess();
    const id = randomUUID();
    return new Promise<Rhythm>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending.delete(id)) {
          reject(new Error('Librosa analysis timed out'));
        }
      }, 60_000);
      timer.unref?.();
      this.pending.set(id, { resolve, reject, timer });
      const req = JSON.stringify({
        id,
        path,
        ...(options.bpm !== undefined && Number.isFinite(options.bpm) ? { bpm: options.bpm } : {}),
        meter: options.meter && options.meter >= 2 && options.meter <= 7 ? Math.round(options.meter) : 4,
      });
      child.stdin.write(`${req}\n`, (err) => {
        if (err && this.pending.delete(id)) {
          clearTimeout(timer);
          reject(err);
        }
      });
    });
  }
}

const librosaWorker = new LibrosaWorker();

/**
 * Objective Librosa 1.0.1 musical analysis (beats, bars, spectral features, chroma, onsets, segments).
 */
export async function analyzeRhythm(
  audioBuffer: Buffer,
  options: { bpm?: number; meter?: number } = {}
): Promise<Rhythm> {
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-librosa-'));
  const filePath = join(dir, 'audio.wav');
  try {
    await writeFile(filePath, audioBuffer);
    return await librosaWorker.analyzePath(filePath, options);
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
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

export function findPrimaryHit(startSec: number, endSec: number, hits: Hit[], segments: number[] = []): number | null {
  const margin = Math.min(0.25, (endSec - startSec) * 0.15);
  const insideSegment = segments.find((t) => t >= startSec + margin && t <= endSec - margin);
  if (insideSegment !== undefined) return insideSegment;

  const insideHits = hits.filter((h) => h.t >= startSec + margin && h.t <= endSec - margin);
  if (insideHits.length === 0) return null;
  let best = insideHits[0];
  for (const h of insideHits) {
    if (h.strength > best.strength) best = h;
  }
  return best.t;
}

/**
 * Snap a desired render duration to LTX-2.5's exact causal temporal grid (`8k + 1` frames @ 24fps):
 * 73f (3.042s), 97f (4.042s), 121f (5.042s), ..., 361f (15.042s).
 */
export function framesForDuration(sec: number): number {
  const raw = Math.ceil(Math.max(3.0, sec) * FPS);
  const k = Math.max(9, Math.min(45, Math.ceil((raw - 1) / 8)));
  return 8 * k + 1;
}

export function computeRenderSec(
  slotDurSec: number,
  opts: { lipSync?: boolean; hasEndFrame?: boolean } = {}
): number {
  const desired = opts.lipSync ? slotDurSec + 0.5 : slotDurSec + 0.25;
  const frames = framesForDuration(clamp(desired, 3.0, 15.0));
  return round3(frames / FPS);
}

/**
 * Extract exact shot-local millisecond + 24fps frame vocal cues from Scribe v3 word alignment.
 */
export function extractShotVocals(startSec: number, endSec: number, lyrics: Lyric[]): Vocal[] {
  const shotStartMs = Math.round(startSec * 1000);
  const shotEndMs = Math.round(endSec * 1000);
  const slotDurMs = Math.max(100, shotEndMs - shotStartMs);
  const out: Vocal[] = [];

  for (const line of lyrics) {
    if (line.endSec < startSec - 0.04 || line.startSec > endSec + 0.04) continue;
    const words = Array.isArray(line.words) && line.words.length > 0
      ? line.words
      : [{ text: line.text, start: line.startSec, end: line.endSec }];

    for (const w of words) {
      const text = String(w.text || '').trim();
      if (!text) continue;
      const wStartMs = Math.round(w.start * 1000);
      const wEndMs = Math.max(wStartMs + 40, Math.round(w.end * 1000));
      if (wEndMs <= shotStartMs - 40 || wStartMs >= shotEndMs + 40) continue;

      const localStartMs = clamp(wStartMs - shotStartMs, 0, slotDurMs - 40);
      const localEndMs = clamp(wEndMs - shotStartMs, localStartMs + 40, slotDurMs);
      out.push({
        text,
        songStartMs: wStartMs,
        songEndMs: wEndMs,
        localStartMs,
        localEndMs,
        startFrame: Math.round((localStartMs / 1000) * FPS),
        endFrame: Math.max(Math.round((localStartMs / 1000) * FPS) + 1, Math.round((localEndMs / 1000) * FPS)),
      });
    }
  }

  out.sort((a, b) => a.localStartMs - b.localStartMs);
  return out;
}