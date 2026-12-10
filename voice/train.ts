import { createHmac, timingSafeEqual } from 'node:crypto';
import { GoogleAuth } from 'google-auth-library';
import { RequestError } from '../databases/error.js';

export const CLOUD_RUN_REGION = 'us-central1';
export const CLOUD_RUN_JOB = 'voice-train';
export const CLOUD_RUN_API_BASE = 'https://run.googleapis.com/v2';
export const DEFAULT_TOKEN_TTL_MS = 20 * 60_000;
export const DEFAULT_TARGET_EPOCHS = 50;
export const DEFAULT_MIN_STEPS = 150;
export const DEFAULT_F0_METHOD = 'swiftf0';
export const MAX_TRAINING_CLIPS = 10;

export interface Clip {
  idx: number;
  denoise?: boolean;
}

export interface Launch {
  jobId: string;
  clips: Clip[];
  targetEpochs?: number;
  minSteps?: number;
  f0Method?: string;
  callbackBaseUrl?: string;
  tokenTtlMs?: number;
}

export interface Token {
  token: string;
  expiresAt: number;
}

export interface AuthClient {
  getAccessToken: () => Promise<string | null | undefined>;
  getProjectId: () => Promise<string>;
}

export interface TrainerDeps {
  auth?: AuthClient;
  fetch?: typeof fetch;
  projectId?: string;
  region?: string;
  jobName?: string;
  apiBaseUrl?: string;
}

let cachedAuth: GoogleAuth | undefined;

function defaultAuth(): AuthClient {
  if (!cachedAuth) {
    cachedAuth = new GoogleAuth({
      scopes: ['https://www.googleapis.com/auth/cloud-platform'],
    });
  }
  const auth = cachedAuth;
  return {
    getAccessToken: () => auth.getAccessToken(),
    getProjectId: () => auth.getProjectId(),
  };
}

function signingSecret(): string {
  const secret = (process.env.ACESTEP_API_KEY || '').trim();
  if (!secret) {
    throw new RequestError('Voice training signing key is not configured', 503);
  }
  return secret;
}

function hmacHex(secret: string, jobId: string, expiresAt: number): string {
  return createHmac('sha256', secret)
    .update(`voice-train:${jobId}:${expiresAt}`, 'utf8')
    .digest('hex');
}

function isSafeSegment(segment: string): boolean {
  if (!segment || segment.length > 128) return false;
  if (segment === '.' || segment === '..') return false;
  for (let i = 0; i < segment.length; i++) {
    const c = segment.charCodeAt(i);
    const ok =
      (c >= 48 && c <= 57) ||
      (c >= 65 && c <= 90) ||
      (c >= 97 && c <= 122) ||
      c === 45 ||
      c === 95;
    if (!ok) return false;
  }
  return true;
}

export function isValidExecutionName(value: string): boolean {
  if (typeof value !== 'string') return false;
  const parts = value.split('/');
  if (parts.length !== 8) return false;
  if (
    parts[0] !== 'projects' ||
    parts[2] !== 'locations' ||
    parts[4] !== 'jobs' ||
    parts[6] !== 'executions'
  ) {
    return false;
  }
  return (
    isSafeSegment(parts[1]) &&
    isSafeSegment(parts[3]) &&
    isSafeSegment(parts[5]) &&
    isSafeSegment(parts[7])
  );
}

export function mintCallbackToken(
  jobId: string,
  ttlMs = DEFAULT_TOKEN_TTL_MS,
  now = Date.now(),
): Token {
  if (!jobId || !jobId.trim()) {
    throw new RequestError('Training job identifier is required', 400);
  }
  if (!Number.isFinite(ttlMs) || ttlMs <= 0) {
    throw new RequestError('Callback token TTL must be positive', 400);
  }
  const secret = signingSecret();
  const expiresAt = Math.floor(now + ttlMs);
  const signature = hmacHex(secret, jobId, expiresAt);
  return { token: `${expiresAt}.${signature}`, expiresAt };
}

export function verifyCallbackToken(
  jobId: string,
  authorization?: string,
  now = Date.now(),
): boolean {
  const secret = (process.env.ACESTEP_API_KEY || '').trim();
  if (!secret || !jobId || typeof authorization !== 'string') return false;
  if (!authorization.startsWith('Bearer ')) return false;
  const raw = authorization.slice(7).trim();
  const dot = raw.indexOf('.');
  if (dot <= 0 || dot !== raw.lastIndexOf('.')) return false;

  const expRaw = raw.slice(0, dot);
  const sigHex = raw.slice(dot + 1);
  if (sigHex.length !== 64) return false;

  const expiresAt = Number(expRaw);
  if (!Number.isSafeInteger(expiresAt) || String(expiresAt) !== expRaw || expiresAt <= now) {
    return false;
  }

  const expected = hmacHex(secret, jobId, expiresAt);
  const expectedBuf = Buffer.from(expected, 'utf8');
  const suppliedBuf = Buffer.from(sigHex, 'utf8');
  if (expectedBuf.length !== suppliedBuf.length) return false;
  return timingSafeEqual(expectedBuf, suppliedBuf);
}

async function accessToken(auth: AuthClient): Promise<string> {
  const token = await auth.getAccessToken();
  if (!token || typeof token !== 'string') {
    throw new RequestError('Cloud Run authentication token is unavailable', 503);
  }
  return token;
}

async function resolveProjectId(deps: TrainerDeps, auth: AuthClient): Promise<string> {
  const configured = (deps.projectId ?? process.env.GOOGLE_CLOUD_PROJECT_ID ?? '').trim();
  if (configured) return configured;
  const detected = (await auth.getProjectId().catch(() => '')).trim();
  if (!detected) {
    throw new RequestError('Google Cloud project identifier is not configured', 503);
  }
  return detected;
}

export async function launchTrainingJob(
  input: Launch,
  deps: TrainerDeps = {},
): Promise<{ executionName: string; callbackBaseUrl: string; expiresAt: number }> {
  if (!input.jobId || !input.jobId.trim()) {
    throw new RequestError('Training job identifier is required', 400);
  }
  if (!Array.isArray(input.clips) || input.clips.length === 0) {
    throw new RequestError('At least one vocal clip is required for training', 400);
  }

  const auth = deps.auth ?? defaultAuth();
  const fetchFn = deps.fetch ?? fetch;
  const projectId = await resolveProjectId(deps, auth);
  const region = deps.region ?? CLOUD_RUN_REGION;
  const jobName = deps.jobName ?? CLOUD_RUN_JOB;
  const apiBase = (deps.apiBaseUrl ?? process.env.API_BASE_URL ?? '').trim().replace(/\/+$/, '');
  if (!input.callbackBaseUrl && !apiBase) {
    throw new RequestError('API_BASE_URL is required for voice training callbacks', 503);
  }

  const callbackBaseUrl =
    input.callbackBaseUrl ??
    `${apiBase}/api/voices/internal/train/${encodeURIComponent(input.jobId)}`;
  const { token, expiresAt } = mintCallbackToken(input.jobId, input.tokenTtlMs);
  const bearer = await accessToken(auth);

  const endpoint = `${CLOUD_RUN_API_BASE}/projects/${encodeURIComponent(projectId)}/locations/${encodeURIComponent(region)}/jobs/${encodeURIComponent(jobName)}:run`;
  const env = [
    { name: 'JOB_ID', value: input.jobId },
    { name: 'CALLBACK_BASE_URL', value: callbackBaseUrl },
    { name: 'CALLBACK_HMAC', value: token },
    { name: 'CLIP_URLS_JSON', value: JSON.stringify(input.clips) },
    { name: 'TARGET_EPOCHS', value: String(input.targetEpochs ?? DEFAULT_TARGET_EPOCHS) },
    { name: 'MIN_STEPS', value: String(input.minSteps ?? DEFAULT_MIN_STEPS) },
    { name: 'F0_METHOD', value: input.f0Method ?? DEFAULT_F0_METHOD },
  ];

  const response = await fetchFn(endpoint, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${bearer}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      overrides: {
        containerOverrides: [{ env }],
      },
    }),
    signal: AbortSignal.timeout(30_000),
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => '');
    throw new RequestError(
      `Failed to launch voice training job (${response.status}): ${detail || response.statusText}`,
      502,
    );
  }

  const data = (await response.json().catch(() => null)) as {
    name?: string;
    metadata?: { name?: string };
    response?: { name?: string };
  } | null;

  const executionName = data?.metadata?.name ?? data?.response?.name ?? data?.name ?? '';
  if (!executionName || !isValidExecutionName(executionName)) {
    throw new RequestError('Cloud Run Jobs API returned an invalid execution identifier', 502);
  }

  return { executionName, callbackBaseUrl, expiresAt };
}

export async function cancelTrainingExecution(
  executionName: string,
  deps: TrainerDeps = {},
): Promise<{ cancelled: boolean; statusCode: number }> {
  if (!isValidExecutionName(executionName)) {
    throw new RequestError('Invalid Cloud Run execution identifier', 400);
  }
  const auth = deps.auth ?? defaultAuth();
  const fetchFn = deps.fetch ?? fetch;
  const bearer = await accessToken(auth);

  const response = await fetchFn(`${CLOUD_RUN_API_BASE}/${executionName}:cancel`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${bearer}`,
      'Content-Type': 'application/json',
    },
    body: '{}',
    signal: AbortSignal.timeout(15_000),
  });

  if (response.ok) {
    return { cancelled: true, statusCode: response.status };
  }
  if (response.status === 404 || response.status === 409 || response.status === 412) {
    return { cancelled: false, statusCode: response.status };
  }

  const detail = await response.text().catch(() => '');
  throw new RequestError(
    `Failed to cancel voice training execution (${response.status}): ${detail || response.statusText}`,
    502,
  );
}
