import { RequestError } from '../databases/error.js';
import { readWave, sliceWave } from '../editing/audio.js';

export interface EmbedResult {
  active_sec: number;
  total_sec: number;
  needs_isolation: boolean;
  accompaniment_ratio?: number;
  encoder: string;
  embeddings: number[][];
}

export interface LivenessResult {
  active_sec: number;
  spoof_score: number;
  bona_fide: boolean;
  speaker_score: number;
  raw_cosine: number;
  band: 'pass' | 'borderline' | 'fail';
}

export interface WatermarkResult {
  detected: boolean;
  probability: number;
  bits: number[];
  code: number | null;
}

export interface Span {
  index: number;
  startSec: number;
  endSec: number;
  isParenthetical?: boolean;
}

export interface Cluster {
  id: string;
  gender: 'male' | 'female';
  genderMargin: number;
  confidence: number;
  lineCount: number;
  foregroundLineCount: number;
  isPrimary: boolean;
}

export interface Line {
  index: number;
  startSec: number;
  endSec: number;
  vocalistId: string;
  gender: 'male' | 'female';
  lineGender: 'male' | 'female';
  genderMargin: number;
  cosToLead: number;
  rmsDb: number;
  relRmsDb: number;
  msDb: number;
  deltaMsDb: number;
  rLr: number;
}

export interface VocalResult {
  encoder: string;
  nap_applied: boolean;
  active_sec: number;
  total_sec: number;
  mode: 'instrumental' | 'solo' | 'duet';
  vocalists: Cluster[];
  lines: Line[];
}

const DEFAULT_TIMEOUT_MS = 30_000;

function verifyBaseUrl(): string {
  return (process.env.VERIFY_API_URL || '').trim().replace(/\/+$/, '');
}

function authHeaders(): Record<string, string> {
  const key = (process.env.ACESTEP_API_KEY || '').trim();
  return key ? { Authorization: `Bearer ${key}` } : {};
}

export function isVerifyConfigured(): boolean {
  return verifyBaseUrl().length > 0;
}

async function postForm<T>(path: string, form: FormData, timeoutMs = DEFAULT_TIMEOUT_MS): Promise<T> {
  const baseUrl = verifyBaseUrl();
  if (!baseUrl) {
    throw new RequestError('Voice verification service is unavailable', 503);
  }
  let res: Response;
  try {
    res = await fetch(`${baseUrl}${path}`, {
      method: 'POST',
      headers: authHeaders(),
      body: form,
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch {
    throw new RequestError('Voice verification service is temporarily unavailable', 503);
  }
  if (!res.ok) {
    const status = res.status === 400 || res.status === 413 ? res.status : 503;
    if (status === 413) {
      throw new RequestError('Audio file exceeds upload limit', 413);
    }
    if (status === 400) {
      throw new RequestError('Audio file could not be processed', 400);
    }
    throw new RequestError('Voice verification service is temporarily unavailable', 503);
  }
  try {
    return (await res.json()) as T;
  } catch {
    throw new RequestError('Voice verification service returned an invalid response', 503);
  }
}

export async function embedAudio(
  buffer: Buffer,
  filename = 'audio.wav',
  options?: {
    minActiveSec?: number;
    windowSec?: number;
    hopSec?: number;
    isolationThreshold?: number;
  },
): Promise<EmbedResult> {
  const form = new FormData();
  form.append('file', new Blob([new Uint8Array(buffer)], { type: 'application/octet-stream' }), filename);
  if (options?.minActiveSec !== undefined) form.append('min_active_sec', String(options.minActiveSec));
  if (options?.windowSec !== undefined) form.append('window_sec', String(options.windowSec));
  if (options?.hopSec !== undefined) form.append('hop_sec', String(options.hopSec));
  if (options?.isolationThreshold !== undefined) form.append('isolation_threshold', String(options.isolationThreshold));

  const data = await postForm<EmbedResult>('/embed', form);
  if (
    typeof data.active_sec !== 'number' ||
    typeof data.total_sec !== 'number' ||
    typeof data.needs_isolation !== 'boolean' ||
    typeof data.encoder !== 'string' ||
    !Array.isArray(data.embeddings)
  ) {
    throw new RequestError('Voice verification service returned an invalid embedding response', 503);
  }
  return data;
}

export async function checkLiveness(input: {
  buffer: Buffer;
  filename?: string;
  referenceEmbeddings: number[][];
  cohortEmbeddings?: number[][];
  passThreshold?: number;
  borderlineThreshold?: number;
  spoofThreshold?: number;
  minActiveSec?: number;
}): Promise<LivenessResult> {
  const form = new FormData();
  form.append(
    'file',
    new Blob([new Uint8Array(input.buffer)], { type: 'audio/wav' }),
    input.filename || 'live.wav',
  );
  form.append('reference_embeddings', JSON.stringify(input.referenceEmbeddings));
  if (input.cohortEmbeddings && input.cohortEmbeddings.length >= 2) {
    form.append('cohort_embeddings', JSON.stringify(input.cohortEmbeddings));
  }
  if (input.passThreshold !== undefined) form.append('pass_threshold', String(input.passThreshold));
  if (input.borderlineThreshold !== undefined) form.append('borderline_threshold', String(input.borderlineThreshold));
  if (input.spoofThreshold !== undefined) form.append('spoof_threshold', String(input.spoofThreshold));
  if (input.minActiveSec !== undefined) form.append('min_active_sec', String(input.minActiveSec));

  const data = await postForm<LivenessResult>('/liveness', form);
  if (
    typeof data.active_sec !== 'number' ||
    typeof data.spoof_score !== 'number' ||
    typeof data.bona_fide !== 'boolean' ||
    typeof data.speaker_score !== 'number' ||
    typeof data.raw_cosine !== 'number' ||
    !['pass', 'borderline', 'fail'].includes(data.band)
  ) {
    throw new RequestError('Voice verification service returned an invalid liveness response', 503);
  }
  return data;
}

export async function detectWatermark(
  buffer: Buffer,
  filename = 'audio.wav',
  options?: { sampleSec?: number; threshold?: number },
): Promise<WatermarkResult> {
  const sampleSec = options?.sampleSec ?? 8.0;
  let payload = buffer;
  try {
    const wave = readWave(buffer);
    if (wave.duration > sampleSec) {
      payload = sliceWave(buffer, { start: 0, end: sampleSec });
    }
  } catch {
    // Non-WAV input is forwarded unchanged; verify/app.py slices frames on decode.
  }
  const form = new FormData();
  form.append('file', new Blob([new Uint8Array(payload)], { type: 'application/octet-stream' }), filename);
  if (options?.sampleSec !== undefined) form.append('sample_sec', String(options.sampleSec));
  if (options?.threshold !== undefined) form.append('threshold', String(options.threshold));

  const data = await postForm<{
    detected: boolean;
    probability: number;
    bits: number[];
    code?: number | null;
  }>('/watermark/detect', form);

  if (
    typeof data.detected !== 'boolean' ||
    typeof data.probability !== 'number' ||
    !Array.isArray(data.bits)
  ) {
    throw new RequestError('Voice verification service returned an invalid watermark response', 503);
  }
  const code = data.detected && typeof data.code === 'number' && Number.isInteger(data.code) ? data.code : null;
  return {
    detected: data.detected,
    probability: data.probability,
    bits: data.bits.map((b) => (Number(b) ? 1 : 0)),
    code,
  };
}

export async function analyzeVocalAudio(
  buffer: Buffer,
  lines: Span[] = [],
  filename = 'vocals.wav',
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<VocalResult> {
  const form = new FormData();
  form.append('file', new Blob([new Uint8Array(buffer)], { type: 'application/octet-stream' }), filename);
  if (lines.length > 0) {
    form.append('lines', JSON.stringify(lines));
  }
  const data = await postForm<VocalResult>('/vocal/analyze', form, timeoutMs);
  if (
    typeof data.active_sec !== 'number' ||
    typeof data.total_sec !== 'number' ||
    !['instrumental', 'solo', 'duet'].includes(data.mode) ||
    !Array.isArray(data.vocalists) ||
    !Array.isArray(data.lines)
  ) {
    throw new RequestError('Voice verification service returned an invalid vocal analysis response', 503);
  }
  return data;
}
