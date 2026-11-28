import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { cached, cacheGet, cacheSet } from '../databases/cache.js';
import { readWave } from './audio.js';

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

interface PendingJob {
  resolve: (value: any) => void;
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

  request<T>(payload: Record<string, unknown>): Promise<T> {
    const child = this.ensureProcess();
    const id = randomUUID();
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.pending.delete(id)) {
          reject(new Error('Librosa analysis timed out'));
        }
      }, 60_000);
      timer.unref?.();
      this.pending.set(id, { resolve, reject, timer });
      const req = JSON.stringify({ id, ...payload });
      child.stdin.write(`${req}\n`, (err) => {
        if (err && this.pending.delete(id)) {
          clearTimeout(timer);
          reject(err);
        }
      });
    });
  }
}