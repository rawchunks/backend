import { createHash, randomUUID } from 'node:crypto';
import { readFile, unlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { runFfmpeg } from '../editing/process.js';
import { cleanText, finiteNumber, interpretScan, type Scan } from './parse.js';
import { deriveWebhookSecret } from './webhook.js';

const CONSOLE_API = 'https://api-v2.acrcloud.com/api';
const CONTAINER_NAME = 'checks';
const CONTAINER_REGION = 'us-west-2';
const CALLBACK_URL = 'https://api.rawchunks.space/api/checks/webhook';
const FFMPEG_TIMEOUT_MS = 45_000;
const REQUEST_TIMEOUT_MS = 30_000;
const VALID_REGIONS = new Set(['eu-west-1', 'us-west-2', 'ap-southeast-1']);

export interface Container {
  id: number;
  region: string;
  callbackSecret: string;
}

export interface Submission {
  providerJobId: string;
  durationMs?: number;
}

export interface Deps {
  fetch?: typeof fetch;
  transcode?: (buffer: Buffer, contentType: string, checkId: string) => Promise<Buffer>;
}

interface Cached {
  tokenDigest: string;
  container: Container;
}

interface Raw {
  id?: unknown;
  name?: unknown;
  region?: unknown;
  engine?: unknown;
  callback_url?: unknown;
}

let cachedContainer: Cached | null = null;
let containerFlight: Promise<Container> | null = null;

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

export async function transcodeToMp3(buffer: Buffer, contentType: string, checkId: string): Promise<Buffer> {
  const nonce = randomUUID();
  const safeId = checkId.split('/').join('_').split('..').join('_');
  const inputPath = join('/tmp', `check-in-${safeId}-${nonce}.${extensionForMime(contentType)}`);
  const outputPath = join('/tmp', `check-out-${safeId}-${nonce}.mp3`);
  try {
    await writeFile(inputPath, buffer);
    await runFfmpeg(
      ['-y', '-i', inputPath, '-vn', '-ar', '44100', '-ac', '2', '-b:a', '128k', outputPath],
      { timeoutMs: FFMPEG_TIMEOUT_MS, maxStderrBytes: 1024 },
    );
    return await readFile(outputPath);
  } finally {
    await Promise.all([
      unlink(inputPath).catch(() => {}),
      unlink(outputPath).catch(() => {}),
    ]);
  }
}

function parseContainerRecord(raw: Raw | null | undefined, callbackSecret: string): Container | null {
  if (!raw || typeof raw !== 'object') return null;
  const id = finiteNumber(raw.id);
  const region = cleanText(raw.region);
  if (id === null || !Number.isInteger(id) || id <= 0 || !region || !VALID_REGIONS.has(region)) return null;
  return { id, region, callbackSecret };
}

export async function resolveContainer(fetchFn: typeof fetch = fetch): Promise<Container> {
  const token = readPat();
  const tokenDigest = createHash('sha256').update(token).digest('hex');
  if (cachedContainer && cachedContainer.tokenDigest === tokenDigest) {
    return cachedContainer.container;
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
    const matched =
      rows.find((row) => cleanText(row?.name) === CONTAINER_NAME) ??
      rows.find((row) => cleanText(row?.callback_url) === CALLBACK_URL) ??
      rows.find((row) => finiteNumber(row?.engine) === 3);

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
          callback_url: CALLBACK_URL,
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
      await fetchFn(`${CONSOLE_API}/fs-containers/${resolved.id}`, {
        method: 'PUT',
        headers: { ...headers, 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: CONTAINER_NAME,
          buckets: ['ACRCloud Music'],
          audio_type: 'linein',
          engine: 3,
          policy: { type: 'traverse', interval: 0, rec_length: 10 },
          callback_url: CALLBACK_URL,
          callback_sign_secret: { kid: CONTAINER_NAME, secret: callbackSecret },
          deepright: 0,
        }),
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      }).catch(() => {});
    }

    cachedContainer = { tokenDigest, container: resolved };
    return resolved;
  })().finally(() => {
    containerFlight = null;
  });

  return containerFlight;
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

  const form = new FormData();
  const filename = `${checkId}.mp3`;
  form.append('data_type', 'audio');
  form.append('name', filename);
  form.append('file', new Blob([new Uint8Array(mp3)], { type: 'audio/mpeg' }), filename);

  const url = `https://api-${container.region}.acrcloud.com/api/fs-containers/${container.id}/files`;
  const res = await fetchFn(url, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: 'application/json',
    },
    body: form,
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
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
