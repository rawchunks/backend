import { CancelledError } from './jobs.js';

export interface Meta {
  status: number;
  code: string;
  message: string;
}

export function extractApiErrorMeta(err: unknown): Meta {
  const anyErr = err as { status?: unknown; statusCode?: unknown; code?: unknown; message?: unknown };
  const status = Number(anyErr?.status || anyErr?.statusCode || 0);
  const code = typeof anyErr?.code === 'string' ? anyErr.code.trim() : '';
  const message = String(anyErr?.message || err || 'Video generation failed').trim();
  return { status, code, message };
}

function hasInternalLeak(text: string): boolean {
  const low = text.toLowerCase();
  return (
    low.includes('http://') ||
    low.includes('https://') ||
    low.includes('run.app') ||
    low.includes('googleapis') ||
    low.includes('traceback') ||
    low.includes('](') ||
    low.startsWith('400 ') ||
    low.startsWith('429 ') ||
    low.startsWith('500 ') ||
    low.startsWith('503 ')
  );
}

/**
 * Map runtime errors to clean, plain-language artist copy.
 * Never exposes HTTP status codes, internal URLs, or stack traces.
 */
export function formatUserError(
  err: unknown,
  fallback = 'Could not render this shot. Adjust the direction or references and retry.'
): string {
  const meta = extractApiErrorMeta(err);
  if (meta.status === 429) {
    return 'Render queue is busy right now. Please retry in a moment.';
  }
  if (meta.status === 500 || meta.status === 502 || meta.status === 503 || meta.status === 504) {
    return 'Temporary rendering hiccup. Please retry this shot.';
  }
  const low = meta.message.toLowerCase();
  if (low.includes('econnreset') || low.includes('etimedout') || low.includes('fetch failed') || low.includes('timed out')) {
    return 'Temporary connection hiccup while rendering. Please retry.';
  }
  if (meta.status === 0 && !meta.code && meta.message.length > 0 && meta.message.length <= 180 && !hasInternalLeak(meta.message)) {
    return meta.message;
  }
  return fallback;
}

export function sanitizeDirectorReason(reason: string | undefined, err: unknown): string {
  const clean = (reason || '').trim();
  if (clean.length > 0 && clean.length <= 200 && !hasInternalLeak(clean)) {
    return clean;
  }
  return formatUserError(err);
}

export function isTransientError(err: unknown): boolean {
  const { status, message } = extractApiErrorMeta(err);
  if (status === 429 || status === 500 || status === 502 || status === 503 || status === 504) {
    return true;
  }
  const low = message.toLowerCase();
  return low.includes('econnreset') || low.includes('etimedout') || low.includes('fetch failed') || low.includes('timed out');
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new CancelledError());
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(new CancelledError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}
