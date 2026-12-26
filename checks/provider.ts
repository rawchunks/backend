import { createHash, randomUUID } from 'node:crypto';
import { transcodeAudioToMp3 } from '../editing/codec.js';
import {
  cleanText,
  finiteNumber,
  interpretSampleScan,
  interpretScan,
  type SampleInterpreted,
  type Scan,
} from './parse.js';
import { deriveWebhookSecret } from './webhook.js';

const CONSOLE_API = 'https://api-v2.acrcloud.com/api';
const CONTAINER_NAME = 'checks';
const SAMPLES_CONTAINER_NAME = 'samples';
const ALLOWLIST_BUCKET_NAME = 'allowlist';
const CONTAINER_REGION = 'us-west-2';
const DEFAULT_API_BASE_URL = 'https://api.rawchunks.space';
const REQUEST_TIMEOUT_MS = 30_000;
const UPLOAD_RETRY_DELAY_MS = 400;
const CREATE_PUT_RETRY_DELAYS_MS = [500, 1000, 2000] as const;
const VALID_REGIONS = new Set(['eu-west-1', 'us-west-2', 'ap-southeast-1']);

function resolveCallbackUrl(): string {
  const base = (process.env.API_BASE_URL || DEFAULT_API_BASE_URL).trim().replace(/\/+$/, '');
  return `${base}/api/checks/webhook`;
}

function isRetryableUploadStatus(status: number): boolean {
  return status === 408 || status === 429 || status >= 500;
}

async function postUploadWithBoundedRetry(
  fetchFn: typeof fetch,
  url: string,
  token: string,
  buildForm: () => FormData,
): Promise<Response> {
  let lastErr: unknown;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const res = await fetchFn(url, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: 'application/json',
        },
        body: buildForm(),
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
      if (res.ok || !isRetryableUploadStatus(res.status) || attempt === 1) {
        return res;
      }
    } catch (err) {
      lastErr = err;
      if (attempt === 1) throw err;
    }
    await new Promise((resolve) => setTimeout(resolve, UPLOAD_RETRY_DELAY_MS));
  }
  throw lastErr;
}

export interface Container {
  id: number;
  region: string;
  callbackSecret: string;
}

export interface Bucket {
  id: number;
  name: string;
  region: string;
}

export interface SamplesContainer extends Container {
  allowlistBucketId: number;
}

export interface Submission {
  providerJobId: string;
  durationMs?: number;
}

export interface Deps {
  fetch?: typeof fetch;
  transcode?: (buffer: Buffer, contentType: string, checkId: string) => Promise<Buffer>;
}

interface Cached<T> {
  tokenDigest: string;
  value: T;
}

interface Raw {
  id?: unknown;
  name?: unknown;
  region?: unknown;
  engine?: unknown;
  audio_type?: unknown;
  callback_url?: unknown;
  deepright?: unknown;
  buckets?: unknown;
  policy?: unknown;
}

interface RawBucket {
  id?: unknown;
  name?: unknown;
  region?: unknown;
  type?: unknown;
}

let cachedContainer: Cached<Container> | null = null;
let containerFlight: Promise<Container> | null = null;
let cachedAllowlist: Cached<Bucket> | null = null;
let allowlistFlight: Promise<Bucket> | null = null;
let cachedSamplesContainer: Cached<SamplesContainer> | null = null;
let samplesFlight: Promise<SamplesContainer> | null = null;

function readPat(): string {
  const token = process.env.ACRCLOUD_PAT?.trim() ?? '';
  if (!token) {
    throw Object.assign(new Error('Audio originality checking is not configured'), { statusCode: 503 });
  }
  return token;
}

export function isChecksConfigured(): boolean {
  return Boolean(process.env.ACRCLOUD_PAT?.trim());
}

export function resetProviderCache(): void {
  cachedContainer = null;
  containerFlight = null;
  cachedAllowlist = null;
  allowlistFlight = null;
  cachedSamplesContainer = null;
  samplesFlight = null;
}

export function getCachedAllowlistBucketId(): number | null {
  const token = process.env.ACRCLOUD_PAT?.trim() ?? '';
  if (!token || !cachedAllowlist) return null;
  const tokenDigest = createHash('sha256').update(token).digest('hex');
  return cachedAllowlist.tokenDigest === tokenDigest ? cachedAllowlist.value.id : null;
}

function extensionForMime(contentType: string): string {
  const base = contentType.split(';')[0].trim().toLowerCase();
  if (base === 'audio/mpeg' || base === 'audio/mp3') return 'mp3';
  if (base === 'audio/wav' || base === 'audio/x-wav' || base === 'audio/wave') return 'wav';
  if (base === 'audio/flac' || base === 'audio/x-flac') return 'flac';
  if (base === 'audio/ogg') return 'ogg';
  if (base === 'audio/mp4' || base === 'audio/m4a' || base === 'audio/aac') return 'm4a';
  if (base === 'audio/webm') return 'webm';
  return 'bin';
}

export async function transcodeToMp3(buffer: Buffer, _contentType?: string, _checkId?: string): Promise<Buffer> {
  return transcodeAudioToMp3(buffer, { sampleRate: 44100, kbps: 128 });
}

function parseContainerRecord(raw: Raw | null | undefined, callbackSecret: string): Container | null {
  if (!raw || typeof raw !== 'object') return null;
  const id = finiteNumber(raw.id);
  const region = cleanText(raw.region);
  if (id === null || !Number.isInteger(id) || id <= 0 || !region || !VALID_REGIONS.has(region)) return null;
  return { id, region, callbackSecret };
}

async function putContainerConfig(
  fetchFn: typeof fetch,
  id: number,
  headers: Record<string, string>,
  body: Record<string, unknown>,
  retryOn404: boolean,
): Promise<Response> {
  const delays = retryOn404 ? CREATE_PUT_RETRY_DELAYS_MS : [];
  let res!: Response;
  for (let attempt = 0; attempt <= delays.length; attempt++) {
    res = await fetchFn(`${CONSOLE_API}/fs-containers/${id}`, {
      method: 'PUT',
      headers: { ...headers, 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (res.status !== 404 || attempt === delays.length) break;
    await new Promise((resolve) => setTimeout(resolve, delays[attempt]));
  }
  return res;
}

export async function resolveContainer(fetchFn: typeof fetch = fetch): Promise<Container> {
  const token = readPat();
  const tokenDigest = createHash('sha256').update(token).digest('hex');
  if (cachedContainer && cachedContainer.tokenDigest === tokenDigest) {
    return cachedContainer.value;
  }
  if (containerFlight) return containerFlight;

  const callbackSecret = deriveWebhookSecret(token);
  const headers = {
    Authorization: `Bearer ${token}`,
    Accept: 'application/json',
  };

  containerFlight = (async (): Promise<Container> => {
    const listRes = await fetchFn(`${CONSOLE_API}/fs-containers`, {
      method: 'GET',
      headers,
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (!listRes.ok) {
      throw Object.assign(new Error(`Scan container discovery failed (${listRes.status})`), { statusCode: 502 });
    }
    const listJson = (await listRes.json().catch(() => null)) as { data?: Raw[] } | null;
    const rows = Array.isArray(listJson?.data) ? listJson.data : [];
    const checkRows = rows.filter((row) => cleanText(row?.name) !== SAMPLES_CONTAINER_NAME);
    const callbackUrl = resolveCallbackUrl();
    const matched =
      checkRows.find((row) => cleanText(row?.name) === CONTAINER_NAME) ??
      checkRows.find((row) => cleanText(row?.callback_url) === callbackUrl) ??
      checkRows.find((row) => finiteNumber(row?.engine) === 3);

    let resolved = parseContainerRecord(matched, callbackSecret);
    if (!resolved) {
      const createRes = await fetchFn(`${CONSOLE_API}/fs-containers`, {
        method: 'POST',
        headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: CONTAINER_NAME,
          region: CONTAINER_REGION,
          buckets: ['ACRCloud Music'],
          audio_type: 'linein',
          engine: 3,
          policy: { type: 'traverse', interval: 0, rec_length: 10 },
          callback_url: callbackUrl,
          deepright: 0,
        }),
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
      if (!createRes.ok) {
        throw Object.assign(new Error(`Scan container provisioning failed (${createRes.status})`), { statusCode: 502 });
      }
      const createdJson = (await createRes.json().catch(() => null)) as { data?: Raw } | null;
      resolved = parseContainerRecord(createdJson?.data, callbackSecret);
      if (!resolved) {
        throw Object.assign(new Error('Scan container response was incomplete'), { statusCode: 502 });
      }
      await putContainerConfig(
        fetchFn,
        resolved.id,
        headers,
        {
          name: CONTAINER_NAME,
          buckets: ['ACRCloud Music'],
          audio_type: 'linein',
          engine: 3,
          policy: { type: 'traverse', interval: 0, rec_length: 10 },
          callback_url: callbackUrl,
          callback_sign_secret: { kid: CONTAINER_NAME, secret: callbackSecret },
          deepright: 0,
        },
        true,
      ).catch(() => {});
    }

    cachedContainer = { tokenDigest, value: resolved };
    return resolved;
  })().finally(() => {
    containerFlight = null;
  });

  return containerFlight;
}

function parseBucketRecord(raw: RawBucket | null | undefined): Bucket | null {
  if (!raw || typeof raw !== 'object') return null;
  const id = finiteNumber(raw.id);
  const name = cleanText(raw.name) ?? ALLOWLIST_BUCKET_NAME;
  const region = cleanText(raw.region) ?? CONTAINER_REGION;
  if (id === null || !Number.isInteger(id) || id <= 0 || !VALID_REGIONS.has(region)) return null;
  return { id, name, region };
}

export async function resolveAllowlistBucket(fetchFn: typeof fetch = fetch): Promise<Bucket> {
  const token = readPat();
  const tokenDigest = createHash('sha256').update(token).digest('hex');
  if (cachedAllowlist && cachedAllowlist.tokenDigest === tokenDigest) {
    return cachedAllowlist.value;
  }
  if (allowlistFlight) return allowlistFlight;

  const headers = {
    Authorization: `Bearer ${token}`,
    Accept: 'application/json',
  };

  allowlistFlight = (async (): Promise<Bucket> => {
    const listUrl = `${CONSOLE_API}/buckets?region=${encodeURIComponent(CONTAINER_REGION)}&type=File`;
    const listRes = await fetchFn(listUrl, {
      method: 'GET',
      headers,
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (!listRes.ok) {
      throw Object.assign(new Error(`Allowlist bucket discovery failed (${listRes.status})`), { statusCode: 502 });
    }
    const listJson = (await listRes.json().catch(() => null)) as { data?: RawBucket[] } | null;
    const rows = Array.isArray(listJson?.data) ? listJson.data : [];
    const matched = rows.find((row) => cleanText(row?.name) === ALLOWLIST_BUCKET_NAME);
    let resolved = parseBucketRecord(matched);

    if (!resolved) {
      const createRes = await fetchFn(`${CONSOLE_API}/buckets`, {
        method: 'POST',
        headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: ALLOWLIST_BUCKET_NAME,
          type: 'File',
          region: CONTAINER_REGION,
          net_type: 1,
          labels: ['Music'],
        }),
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
      if (!createRes.ok) {
        throw Object.assign(new Error(`Allowlist bucket provisioning failed (${createRes.status})`), { statusCode: 502 });
      }
      const createdJson = (await createRes.json().catch(() => null)) as { data?: RawBucket } | null;
      resolved = parseBucketRecord(createdJson?.data);
      if (!resolved) {
        throw Object.assign(new Error('Allowlist bucket response was incomplete'), { statusCode: 502 });
      }
    }

    cachedAllowlist = { tokenDigest, value: resolved };
    return resolved;
  })().finally(() => {
    allowlistFlight = null;
  });

  return allowlistFlight;
}

export function samplesContainerDrifted(raw: Raw, allowlistBucketId: number): boolean {
  const policy = raw.policy && typeof raw.policy === 'object' ? (raw.policy as Record<string, unknown>) : null;
  const deepright =
    policy?.deepright === true ||
    finiteNumber(policy?.deepright) === 1 ||
    raw.deepright === true ||
    finiteNumber(raw.deepright) === 1;
  if (!deepright) return true;
  if (finiteNumber(raw.engine) !== 3) return true;
  if (cleanText(raw.audio_type) !== 'linein') return true;
  if (cleanText(raw.callback_url) !== resolveCallbackUrl()) return true;

  if (
    !policy ||
    cleanText(policy.type) !== 'traverse' ||
    finiteNumber(policy.interval) !== 0 ||
    finiteNumber(policy.rec_length) !== 10
  ) {
    return true;
  }

  if (cleanText((policy.callback_sign_secret as { kid?: unknown } | undefined)?.kid) !== CONTAINER_NAME) {
    return true;
  }

  if (!Array.isArray(raw.buckets) || raw.buckets.length !== 2) return true;
  let hasAllowlist = false;
  let hasMusic = false;
  for (const entry of raw.buckets) {
    if (typeof entry === 'number' && entry === allowlistBucketId) {
      hasAllowlist = true;
    } else if (typeof entry === 'string') {
      const trimmed = entry.trim();
      if (trimmed === String(allowlistBucketId) || trimmed === ALLOWLIST_BUCKET_NAME) hasAllowlist = true;
      if (trimmed === 'ACRCloud Music') hasMusic = true;
    } else if (entry && typeof entry === 'object') {
      const rec = entry as { id?: unknown; name?: unknown };
      if (finiteNumber(rec.id) === allowlistBucketId) hasAllowlist = true;
      if (cleanText(rec.name) === 'ACRCloud Music') hasMusic = true;
    }
  }
  return !(hasAllowlist && hasMusic);
}

export async function resolveSamplesContainer(fetchFn: typeof fetch = fetch): Promise<SamplesContainer> {
  const token = readPat();
  const tokenDigest = createHash('sha256').update(token).digest('hex');
  if (cachedSamplesContainer && cachedSamplesContainer.tokenDigest === tokenDigest) {
    return cachedSamplesContainer.value;
  }
  if (samplesFlight) return samplesFlight;

  const callbackSecret = deriveWebhookSecret(token);
  const headers = {
    Authorization: `Bearer ${token}`,
    Accept: 'application/json',
  };

  samplesFlight = (async (): Promise<SamplesContainer> => {
    const allowlist = await resolveAllowlistBucket(fetchFn);
    const desiredConfig = {
      name: SAMPLES_CONTAINER_NAME,
      buckets: [allowlist.id, 'ACRCloud Music'] as Array<number | string>,
      audio_type: 'linein',
      engine: 3,
      policy: { type: 'traverse', interval: 0, rec_length: 10 },
      callback_url: resolveCallbackUrl(),
      callback_sign_secret: { kid: CONTAINER_NAME, secret: callbackSecret },
      deepright: 1,
    };

    const listRes = await fetchFn(`${CONSOLE_API}/fs-containers`, {
      method: 'GET',
      headers,
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (!listRes.ok) {
      throw Object.assign(new Error(`Sample container discovery failed (${listRes.status})`), { statusCode: 502 });
    }
    const listJson = (await listRes.json().catch(() => null)) as { data?: Raw[] } | null;
    const rows = Array.isArray(listJson?.data) ? listJson.data : [];
    const matched = rows.find((row) => cleanText(row?.name) === SAMPLES_CONTAINER_NAME);

    let resolved = parseContainerRecord(matched, callbackSecret);
    let needsReconcile = false;
    let newlyCreated = false;

    if (!resolved) {
      const createRes = await fetchFn(`${CONSOLE_API}/fs-containers`, {
        method: 'POST',
        headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: desiredConfig.name,
          region: CONTAINER_REGION,
          buckets: desiredConfig.buckets,
          audio_type: desiredConfig.audio_type,
          engine: desiredConfig.engine,
          policy: desiredConfig.policy,
          callback_url: desiredConfig.callback_url,
          deepright: desiredConfig.deepright,
        }),
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
      if (!createRes.ok) {
        throw Object.assign(new Error(`Sample container provisioning failed (${createRes.status})`), { statusCode: 502 });
      }
      const createdJson = (await createRes.json().catch(() => null)) as { data?: Raw } | null;
      resolved = parseContainerRecord(createdJson?.data, callbackSecret);
      if (!resolved) {
        throw Object.assign(new Error('Sample container response was incomplete'), { statusCode: 502 });
      }
      needsReconcile = true;
      newlyCreated = true;
    } else if (matched && samplesContainerDrifted(matched, allowlist.id)) {
      needsReconcile = true;
    }

    if (needsReconcile) {
      const putRes = await putContainerConfig(fetchFn, resolved.id, headers, desiredConfig, newlyCreated);
      if (!putRes.ok) {
        throw Object.assign(new Error(`Sample container reconciliation failed (${putRes.status})`), { statusCode: 502 });
      }
    }

    const full: SamplesContainer = { ...resolved, allowlistBucketId: allowlist.id };
    cachedSamplesContainer = { tokenDigest, value: full };
    return full;
  })().finally(() => {
    samplesFlight = null;
  });

  return samplesFlight;
}

export async function submitAudio(
  buffer: Buffer,
  contentType: string,
  checkId: string,
  deps?: Deps,
): Promise<Submission> {
  const fetchFn = deps?.fetch ?? fetch;
  const transcode = deps?.transcode ?? transcodeToMp3;
  const token = readPat();
  const container = await resolveContainer(fetchFn);
  const mp3 = await transcode(buffer, contentType, checkId);

  const filename = `${checkId}.mp3`;
  const url = `https://api-${container.region}.acrcloud.com/api/fs-containers/${container.id}/files`;
  const res = await postUploadWithBoundedRetry(fetchFn, url, token, () => {
    const form = new FormData();
    form.append('data_type', 'audio');
    form.append('name', filename);
    form.append('file', new Blob([new Uint8Array(mp3)], { type: 'audio/mpeg' }), filename);
    return form;
  });
  if (!res.ok) {
    throw Object.assign(new Error(`Scan submission failed (${res.status})`), { statusCode: 502 });
  }
  const json = (await res.json().catch(() => null)) as { data?: { id?: unknown; file_id?: unknown; duration?: unknown } } | null;
  const providerJobId = cleanText(json?.data?.id) ?? cleanText(json?.data?.file_id);
  if (!providerJobId) {
    throw Object.assign(new Error('Scan provider did not return a job identifier'), { statusCode: 502 });
  }
  const durationSec = finiteNumber(json?.data?.duration);
  return {
    providerJobId,
    ...(durationSec !== null && durationSec > 0 ? { durationMs: Math.round(durationSec * 1000) } : {}),
  };
}

export async function fetchJobResult(providerJobId: string, deps?: Deps): Promise<Scan> {
  const fetchFn = deps?.fetch ?? fetch;
  const token = readPat();
  const container = await resolveContainer(fetchFn);
  const url = `https://api-${container.region}.acrcloud.com/api/fs-containers/${container.id}/files/${encodeURIComponent(providerJobId)}`;
  const res = await fetchFn(url, {
    method: 'GET',
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: 'application/json',
    },
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!res.ok) {
    throw Object.assign(new Error(`Scan status lookup failed (${res.status})`), { statusCode: 502 });
  }
  const json = (await res.json().catch(() => null)) as { data?: unknown } | null;
  const entry = Array.isArray(json?.data) ? json.data[0] : json?.data;
  if (!entry || typeof entry !== 'object') {
    throw Object.assign(new Error('Scan status payload was empty'), { statusCode: 502 });
  }
  return interpretScan(entry as { state?: unknown; duration?: unknown; results?: unknown });
}

export async function submitSampleAudio(
  scanId: string,
  mp3Buffer: Buffer,
  deps?: Pick<Deps, 'fetch'>,
): Promise<Submission> {
  const fetchFn = deps?.fetch ?? fetch;
  const token = readPat();
  const container = await resolveSamplesContainer(fetchFn);

  const filename = `${scanId}.mp3`;
  const url = `https://api-${container.region}.acrcloud.com/api/fs-containers/${container.id}/files`;
  const res = await postUploadWithBoundedRetry(fetchFn, url, token, () => {
    const form = new FormData();
    form.append('data_type', 'audio');
    form.append('name', filename);
    form.append('file', new Blob([new Uint8Array(mp3Buffer)], { type: 'audio/mpeg' }), filename);
    return form;
  });
  if (!res.ok) {
    throw Object.assign(new Error(`Sample scan submission failed (${res.status})`), { statusCode: 502 });
  }
  const json = (await res.json().catch(() => null)) as {
    data?: { id?: unknown; file_id?: unknown; duration?: unknown };
  } | null;
  const providerJobId = cleanText(json?.data?.id) ?? cleanText(json?.data?.file_id);
  if (!providerJobId) {
    throw Object.assign(new Error('Sample scan did not return a job identifier'), { statusCode: 502 });
  }
  const durationSec = finiteNumber(json?.data?.duration);
  return {
    providerJobId,
    ...(durationSec !== null && durationSec > 0 ? { durationMs: Math.round(durationSec * 1000) } : {}),
  };
}

export async function fetchSampleJobResult(
  providerJobId: string,
  deps?: Pick<Deps, 'fetch'>,
): Promise<SampleInterpreted> {
  const fetchFn = deps?.fetch ?? fetch;
  const token = readPat();
  const container = await resolveSamplesContainer(fetchFn);
  const url = `https://api-${container.region}.acrcloud.com/api/fs-containers/${container.id}/files/${encodeURIComponent(providerJobId)}`;
  const res = await fetchFn(url, {
    method: 'GET',
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: 'application/json',
    },
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!res.ok) {
    throw Object.assign(new Error(`Sample scan lookup failed (${res.status})`), { statusCode: 502 });
  }
  const json = (await res.json().catch(() => null)) as { data?: unknown } | null;
  const entry = Array.isArray(json?.data) ? json.data[0] : json?.data;
  if (!entry || typeof entry !== 'object') {
    throw Object.assign(new Error('Sample scan payload was empty'), { statusCode: 502 });
  }
  return interpretSampleScan(entry as { state?: unknown; duration?: unknown; results?: unknown }, {
    allowlistBucketId: container.allowlistBucketId,
  });
}

export async function uploadToAllowlistBucket(
  input: {
    buffer: Buffer;
    title: string;
    metadata: Record<string, unknown>;
    contentType?: string;
  },
  deps?: Pick<Deps, 'fetch'>,
): Promise<{ acrid?: string; audioId?: string }> {
  const fetchFn = deps?.fetch ?? fetch;
  const token = readPat();
  const bucket = await resolveAllowlistBucket(fetchFn);
  const contentType = input.contentType || 'audio/mpeg';
  const ext = extensionForMime(contentType);
  const fileName = `allowlist-${randomUUID()}.${ext}`;

  const url = `https://api-${bucket.region}.acrcloud.com/api/buckets/${bucket.id}/files`;
  const res = await postUploadWithBoundedRetry(fetchFn, url, token, () => {
    const form = new FormData();
    form.append('data_type', 'audio');
    form.append('title', input.title);
    form.append('user_defined', JSON.stringify(input.metadata));
    form.append('file', new Blob([new Uint8Array(input.buffer)], { type: contentType }), fileName);
    return form;
  });
  if (!res.ok) {
    throw Object.assign(new Error(`Allowlist upload failed (${res.status})`), { statusCode: 502 });
  }
  const json = (await res.json().catch(() => null)) as {
    data?: { acrid?: unknown; audio_id?: unknown };
  } | null;
  const acrid = cleanText(json?.data?.acrid) ?? undefined;
  const audioId = cleanText(json?.data?.audio_id) ?? undefined;
  return {
    ...(acrid ? { acrid } : {}),
    ...(audioId ? { audioId } : {}),
  };
}
