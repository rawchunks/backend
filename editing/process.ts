import { spawn } from 'node:child_process';
import { setPriority } from 'node:os';

export interface Options {
  timeoutMs?: number;
  signal?: AbortSignal;
  maxStderrBytes?: number;
  captureStdout?: boolean;
  killGraceMs?: number;
  priority?: number;
}

export interface Output {
  stdout: Buffer;
  stderr: string;
}

export function runProcess(
  command: string,
  args: string[],
  opts: Options = {},
): Promise<Output> {
  const timeoutMs = opts.timeoutMs ?? 60_000;
  const maxStderrBytes = opts.maxStderrBytes ?? 2048;
  const captureStdout = opts.captureStdout ?? true;
  const killGraceMs = opts.killGraceMs ?? 1500;
  const { signal } = opts;

  if (signal?.aborted) {
    return Promise.reject(Object.assign(new Error(`${command} aborted`), { name: 'AbortError' }));
  }

  return new Promise<Output>((resolve, reject) => {
    const child = spawn(command, args, {
      stdio: ['ignore', captureStdout ? 'pipe' : 'ignore', 'pipe'],
    });
    if (typeof opts.priority === 'number' && Number.isFinite(opts.priority) && typeof child.pid === 'number') {
      try {
        setPriority(child.pid, Math.round(opts.priority));
      } catch {
        // Non-fatal: container policy may restrict renice
      }
    }
    const outChunks: Buffer[] = [];
    let stderr = '';
    let settled = false;
    let killTimer: ReturnType<typeof setTimeout> | null = null;

    const cleanup = () => {
      clearTimeout(timer);
      if (killTimer) clearTimeout(killTimer);
      signal?.removeEventListener('abort', onAbort);
    };

    const terminate = () => {
      try {
        child.kill('SIGTERM');
      } catch {
        // Process already exited
      }
      killTimer = setTimeout(() => {
        try {
          child.kill('SIGKILL');
        } catch {
          // Process already exited
        }
      }, killGraceMs);
      killTimer.unref?.();
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      terminate();
      reject(Object.assign(new Error(`${command} aborted`), { name: 'AbortError' }));
    };

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      terminate();
      reject(Object.assign(new Error(`${command} timed out after ${Math.round(timeoutMs / 1000)}s`), { name: 'TimeoutError' }));
    }, timeoutMs);
    timer.unref?.();

    signal?.addEventListener('abort', onAbort, { once: true });

    if (captureStdout && child.stdout) {
      child.stdout.on('data', (chunk: Buffer) => outChunks.push(chunk));
    }
    child.stderr?.on('data', (chunk) => {
      stderr = (stderr + String(chunk)).slice(-maxStderrBytes);
    });
    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    });
    child.on('close', (code) => {
      if (settled) return;
      settled = true;
      cleanup();
      if (code === 0) {
        resolve({ stdout: Buffer.concat(outChunks), stderr });
      } else {
        reject(new Error(`${command} exited ${code}: ${stderr.trim()}`));
      }
    });
  });
}
