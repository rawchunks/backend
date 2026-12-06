import { createHash, createHmac, randomUUID, timingSafeEqual } from 'node:crypto';
import { spawn } from 'node:child_process';
import { readFile, unlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { Links, Match, Risk, Segment } from '../databases/schema/checks.js';

export const THRESHOLDS = { caution: 50, match: 80 } as const;

const CONSOLE_API = 'https://api-v2.acrcloud.com/api';
const CONTAINER_NAME = 'checks';
const CONTAINER_REGION = 'us-west-2';
const CALLBACK_URL = 'https://api.rawchunks.space/api/checks/webhook';
const FFMPEG_TIMEOUT_MS = 45_000;
const REQUEST_TIMEOUT_MS = 30_000;
const VALID_REGIONS = new Set(['eu-west-1', 'us-west-2', 'ap-southeast-1']);
const KIND_PRIORITY: Record<Match['kind'], number> = { audio: 3, derivative: 2, melody: 1 };

export interface Container {
  id: number;
  region: string;
  callbackSecret: string;
}

export interface Scan {
  state: number;
  durationMs?: number;
  matches: Match[];
  score: number | null;
  risk: Risk | null;
}

export interface Submission {
  providerJobId: string;
  durationMs?: number;
}

export interface ProviderDependencies {
  fetch?: typeof fetch;
  transcode?: (buffer: Buffer, contentType: string, checkId: string) => Promise<Buffer>;
}

interface CachedContainer {
  tokenDigest: string;
  container: Container;
}

let cachedContainer: CachedContainer | null = null;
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

export function deriveWebhookSecret(token: string): string {
  return createHmac('sha256', token).update('checks:webhook').digest('hex');
}

export function resetProviderCache(): void {
  cachedContainer = null;
  containerFlight = null;
}

function roundSeconds(value: number): number {
  return Math.round(value * 100) / 100;
}

function finiteNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim()) {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

function cleanText(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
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

function runFfmpeg(args: string[]): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    const proc = spawn('ffmpeg', ['-nostdin', '-hide_banner', '-loglevel', 'error', ...args], {
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    let stderr = '';
    const timer = setTimeout(() => {
      proc.kill('SIGKILL');
      reject(new Error('Audio transcoding timed out'));
    }, FFMPEG_TIMEOUT_MS);
    proc.stderr.on('data', (chunk) => {
      stderr = (stderr + String(chunk)).slice(-1024);
    });
    proc.on('error', (err) => {
      clearTimeout(timer);
      reject(new Error(`Audio transcoder unavailable: ${err.message}`));
    });
    proc.on('exit', (code) => {
      clearTimeout(timer);
      if (code === 0) resolve();
      else reject(new Error(`Audio transcoding failed (${code}): ${stderr.trim()}`));
    });
  });
}

export async function transcodeToMp3(buffer: Buffer, contentType: string, checkId: string): Promise<Buffer> {
  const nonce = randomUUID();
  const safeId = checkId.split('/').join('_').split('..').join('_');
  const inputPath = join('/tmp', `check-in-${safeId}-${nonce}.${extensionForMime(contentType)}`);
  const outputPath = join('/tmp', `check-out-${safeId}-${nonce}.mp3`);
  try {
    await writeFile(inputPath, buffer);
    await runFfmpeg(['-y', '-i', inputPath, '-vn', '-ar', '44100', '-ac', '2', '-b:a', '128k', outputPath]);
    return await readFile(outputPath);
  } finally {
    await Promise.all([
      unlink(inputPath).catch(() => {}),
      unlink(outputPath).catch(() => {}),
    ]);
  }
}

interface RawContainer {
  id?: unknown;
  name?: unknown;
  region?: unknown;
  engine?: unknown;
  callback_url?: unknown;
}

function parseContainerRecord(raw: RawContainer | null | undefined, callbackSecret: string): Container | null {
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
    const listJson = (await listRes.json().catch(() => null)) as { data?: RawContainer[] } | null;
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
      const createdJson = (await createRes.json().catch(() => null)) as { data?: RawContainer } | null;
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
  deps?: ProviderDependencies,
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

interface RawArtist {
  name?: unknown;
}

interface RawRightsClaim {
  distributor?: { name?: unknown } | null;
  rights_owners?: Array<{ name?: unknown; share_percentage?: unknown }> | null;
}

interface RawExternalMetadata {
  spotify?: { track?: { id?: unknown } | null } | null;
  apple?: { track?: { id?: unknown } | null } | null;
  deezer?: { track?: { id?: unknown } | null } | null;
  youtube?: { vid?: unknown } | null;
}

interface RawHitResult {
  title?: unknown;
  artists?: unknown;
  album?: { name?: unknown } | null;
  label?: unknown;
  release_date?: unknown;
  duration_ms?: unknown;
  distributors?: unknown;
  rights_claim?: RawRightsClaim[] | null;
  score?: unknown;
  sample_begin_time_offset_ms?: unknown;
  sample_end_time_offset_ms?: unknown;
  db_begin_time_offset_ms?: unknown;
  db_end_time_offset_ms?: unknown;
  time_skew?: unknown;
  frequency_skew?: unknown;
  external_ids?: { isrc?: unknown } | null;
  external_metadata?: RawExternalMetadata | null;
}

interface RawHitItem {
  offset?: unknown;
  played_duration?: unknown;
  type?: unknown;
  engine_type?: unknown;
  score?: unknown;
  result?: RawHitResult | null;
}

interface RawResultsEnvelope {
  music?: unknown;
  cover_songs?: unknown;
  cover_files?: unknown;
}

function extractArtists(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const names: string[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    const name = cleanText((item as RawArtist | null)?.name);
    if (!name) continue;
    const key = name.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    names.push(name);
  }
  return names;
}

function extractSegment(item: RawHitItem, result: RawHitResult): Segment {
  const offset = finiteNumber(item.offset);
  const playedDuration = finiteNumber(item.played_duration);
  const sampleBeginMs = finiteNumber(result.sample_begin_time_offset_ms);
  const sampleEndMs = finiteNumber(result.sample_end_time_offset_ms);

  let start = 0;
  let end = 0;
  if (offset !== null && playedDuration !== null && playedDuration > 0) {
    start = roundSeconds(Math.max(0, offset));
    end = roundSeconds(Math.max(start, offset + playedDuration));
  } else if (sampleBeginMs !== null && sampleEndMs !== null) {
    start = roundSeconds(Math.max(0, sampleBeginMs / 1000));
    end = roundSeconds(Math.max(start, sampleEndMs / 1000));
  } else if (offset !== null) {
    start = roundSeconds(Math.max(0, offset));
    end = start;
  }

  const dbBeginMs = finiteNumber(result.db_begin_time_offset_ms);
  const dbEndMs = finiteNumber(result.db_end_time_offset_ms);
  const sourceStart = dbBeginMs !== null ? roundSeconds(Math.max(0, dbBeginMs / 1000)) : undefined;
  const sourceEnd =
    dbEndMs !== null ? roundSeconds(Math.max(sourceStart ?? 0, dbEndMs / 1000)) : undefined;

  return {
    start,
    end,
    ...(sourceStart !== undefined ? { sourceStart } : {}),
    ...(sourceEnd !== undefined ? { sourceEnd } : {}),
  };
}

function resolveMusicKind(_item: RawHitItem, result: RawHitResult): Match['kind'] {
  const timeSkew = finiteNumber(result.time_skew);
  const freqSkew = finiteNumber(result.frequency_skew);
  if ((timeSkew !== null && timeSkew !== 0) || (freqSkew !== null && freqSkew !== 0)) {
    return 'derivative';
  }
  return 'audio';
}

function metadataIdentityKey(title: string, artists: string[]): string {
  const normTitle = title.trim().toLowerCase();
  const normArtists = [...artists].map((a) => a.trim().toLowerCase()).sort().join(',');
  return `${normTitle}|${normArtists}`;
}

function extractOwner(res: RawHitResult): string | null {
  if (Array.isArray(res.rights_claim)) {
    for (const claim of res.rights_claim) {
      if (Array.isArray(claim?.rights_owners)) {
        for (const owner of claim.rights_owners) {
          const name = cleanText(owner?.name);
          if (name) return name;
        }
      }
      const distName = cleanText(claim?.distributor?.name);
      if (distName) return distName;
    }
  }
  if (Array.isArray(res.distributors)) {
    for (const dist of res.distributors) {
      const name = cleanText(dist);
      if (name) return name;
    }
  }
  return cleanText(res.label);
}

function extractId(value: unknown): string | null {
  if (typeof value === 'string' && value.trim()) return value.trim();
  if (typeof value === 'number' && Number.isFinite(value)) return String(Math.trunc(value));
  return null;
}

function extractLinks(res: RawHitResult, sourceStart?: number): Links | undefined {
  const ext = res.external_metadata;
  if (!ext || typeof ext !== 'object') return undefined;
  const links: Links = {};
  const spotifyId = extractId(ext.spotify?.track?.id);
  if (spotifyId) links.spotify = `https://open.spotify.com/track/${encodeURIComponent(spotifyId)}`;
  const appleId = extractId(ext.apple?.track?.id);
  if (appleId) links.apple = `https://music.apple.com/song/${encodeURIComponent(appleId)}`;
  const deezerId = extractId(ext.deezer?.track?.id);
  if (deezerId) links.deezer = `https://www.deezer.com/track/${encodeURIComponent(deezerId)}`;
  const ytId = extractId(ext.youtube?.vid);
  if (ytId) {
    const t = sourceStart !== undefined && sourceStart > 0 ? `&t=${Math.floor(sourceStart)}s` : '';
    links.youtube = `https://www.youtube.com/watch?v=${encodeURIComponent(ytId)}${t}`;
  }
  return Object.keys(links).length > 0 ? links : undefined;
}