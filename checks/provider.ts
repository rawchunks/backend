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

export function parseResults(rawResults: unknown): { matches: Match[]; score: number | null; risk: Risk } {
  const envelope =
    rawResults && typeof rawResults === 'object' && !Array.isArray(rawResults)
      ? (rawResults as RawResultsEnvelope)
      : {};
  const musicItems = Array.isArray(envelope.music) ? (envelope.music as RawHitItem[]) : [];
  const coverItems = [
    ...(Array.isArray(envelope.cover_songs) ? (envelope.cover_songs as RawHitItem[]) : []),
    ...(Array.isArray(envelope.cover_files) ? (envelope.cover_files as RawHitItem[]) : []),
  ];

  interface Group {
    kind: Match['kind'];
    title: string;
    artists: string[];
    artistSet: Set<string>;
    album: string | null;
    label: string | null;
    owner: string | null;
    released: string | null;
    duration: number | null;
    isrc: string | null;
    score: number | null;
    links: Links;
    segments: Map<string, Segment>;
  }

  const groups: Group[] = [];
  const byIsrc = new Map<string, Group>();
  const byMeta = new Map<string, Group>();

  const ingest = (item: RawHitItem, source: 'music' | 'cover') => {
    if (!item || typeof item !== 'object') return;
    const res = item.result;
    if (!res || typeof res !== 'object') return;
    const title = cleanText(res.title);
    if (!title) return;

    const artists = extractArtists(res.artists);
    const album = cleanText(res.album?.name);
    const label = cleanText(res.label);
    const owner = extractOwner(res);
    const released = cleanText(res.release_date);
    const durationMs = finiteNumber(res.duration_ms);
    const duration = durationMs !== null && durationMs > 0 ? roundSeconds(durationMs / 1000) : null;
    const rawIsrc = cleanText(res.external_ids?.isrc);
    const isrc = rawIsrc ? rawIsrc.toUpperCase() : null;
    const rawScore = finiteNumber(res.score) ?? finiteNumber(item.score);
    const score = rawScore !== null ? Math.max(0, Math.min(100, Math.round(rawScore))) : null;
    const kind: Match['kind'] = source === 'cover' ? 'melody' : resolveMusicKind(item, res);
    const segment = extractSegment(item, res);
    const links = extractLinks(res, segment.sourceStart) ?? {};
    const segKey = `${segment.start}:${segment.end}:${segment.sourceStart ?? ''}:${segment.sourceEnd ?? ''}`;

    const metaKey = metadataIdentityKey(title, artists);
    let group = (isrc ? byIsrc.get(isrc) : undefined) ?? byMeta.get(metaKey);
    if (!group) {
      group = {
        kind,
        title,
        artists: [...artists],
        artistSet: new Set(artists.map((a) => a.toLowerCase())),
        album,
        label,
        owner,
        released,
        duration,
        isrc,
        score,
        links: { ...links },
        segments: new Map([[segKey, segment]]),
      };
      groups.push(group);
    } else {
      if (KIND_PRIORITY[kind] > KIND_PRIORITY[group.kind]) {
        group.kind = kind;
      }
      if (score !== null && (group.score === null || score > group.score)) {
        group.score = score;
      }
      if (!group.album && album) group.album = album;
      if (!group.label && label) group.label = label;
      if (!group.owner && owner) group.owner = owner;
      if (!group.released && released) group.released = released;
      if (!group.duration && duration) group.duration = duration;
      if (!group.isrc && isrc) group.isrc = isrc;
      if (!group.links.spotify && links.spotify) group.links.spotify = links.spotify;
      if (!group.links.apple && links.apple) group.links.apple = links.apple;
      if (!group.links.deezer && links.deezer) group.links.deezer = links.deezer;
      if (!group.links.youtube && links.youtube) group.links.youtube = links.youtube;
      for (const artist of artists) {
        const lower = artist.toLowerCase();
        if (!group.artistSet.has(lower)) {
          group.artistSet.add(lower);
          group.artists.push(artist);
        }
      }
      if (!group.segments.has(segKey)) {
        group.segments.set(segKey, segment);
      }
    }

    byMeta.set(metaKey, group);
    if (group.isrc) byIsrc.set(group.isrc, group);
  };

  for (const item of musicItems) ingest(item, 'music');
  for (const item of coverItems) ingest(item, 'cover');

  const matches: Match[] = groups
    .map((group) => {
      const sortedSegments = [...group.segments.values()].sort((a, b) => a.start - b.start || a.end - b.end);
      const start = sortedSegments[0]?.start ?? 0;
      const end = sortedSegments.reduce((max, seg) => (seg.end > max ? seg.end : max), start);
      const firstSource = sortedSegments.find((s) => s.sourceStart !== undefined);
      const hasLinks = Object.keys(group.links).length > 0;
      return {
        kind: group.kind,
        title: group.title,
        artists: group.artists,
        album: group.album,
        label: group.label,
        owner: group.owner,
        released: group.released,
        duration: group.duration,
        isrc: group.isrc,
        score: group.score,
        start,
        end,
        ...(firstSource?.sourceStart !== undefined ? { sourceStart: firstSource.sourceStart } : {}),
        ...(firstSource?.sourceEnd !== undefined ? { sourceEnd: firstSource.sourceEnd } : {}),
        ...(hasLinks ? { links: group.links } : {}),
        segments: sortedSegments,
      };
    })
    .sort((a, b) => {
      const scoreDiff = (b.score ?? -1) - (a.score ?? -1);
      if (scoreDiff !== 0) return scoreDiff;
      const kindDiff = KIND_PRIORITY[b.kind] - KIND_PRIORITY[a.kind];
      if (kindDiff !== 0) return kindDiff;
      const spanDiff = (b.end - b.start) - (a.end - a.start);
      if (spanDiff !== 0) return spanDiff;
      return a.start - b.start;
    });

  const numericScores = matches.map((m) => m.score).filter((s): s is number => typeof s === 'number');
  const topScore = numericScores.length > 0 ? Math.max(...numericScores) : null;

  let risk: Risk = 'clear';
  if (matches.length > 0) {
    if (topScore !== null && topScore >= THRESHOLDS.match) {
      risk = 'match';
    } else if (
      (topScore !== null && topScore >= THRESHOLDS.caution) ||
      matches.some((m) => m.kind === 'melody' || m.kind === 'derivative')
    ) {
      risk = 'caution';
    }
  }

  return { matches, score: topScore, risk };
}

function parseTrailingId(url: string | undefined, prefix: string): string | null {
  if (!url || !url.startsWith(prefix)) return null;
  const tail = url.slice(prefix.length).split(/[/?#]/)[0]?.trim();
  return tail || null;
}

export async function enrichMatches(matches: Match[], fetchFn: typeof fetch = fetch): Promise<Match[]> {
  if (!matches.length) return matches;
  const ENRICH_LIMIT = 10;
  const ENRICH_TIMEOUT_MS = 4_000;

  const enriched = await Promise.all(
    matches.map(async (match, idx): Promise<Match> => {
      if (idx >= ENRICH_LIMIT) return match;
      let preview = match.preview ?? null;
      let artwork = match.artwork ?? null;
      const links: Links = { ...(match.links ?? {}) };

      const appleId = parseTrailingId(links.apple, 'https://music.apple.com/song/');
      if (appleId && (!preview || !artwork)) {
        try {
          const res = await fetchFn(`https://itunes.apple.com/lookup?id=${encodeURIComponent(appleId)}`, {
            method: 'GET',
            headers: { Accept: 'application/json' },
            signal: AbortSignal.timeout(ENRICH_TIMEOUT_MS),
          });
          if (res.ok) {
            const json = (await res.json().catch(() => null)) as {
              results?: Array<{ previewUrl?: unknown; trackViewUrl?: unknown; artworkUrl100?: unknown }>;
            } | null;
            const hit = Array.isArray(json?.results) ? json.results[0] : null;
            const pUrl = cleanText(hit?.previewUrl);
            const viewUrl = cleanText(hit?.trackViewUrl);
            const artUrl = cleanText(hit?.artworkUrl100);
            if (pUrl && !preview) preview = pUrl;
            if (viewUrl) links.apple = viewUrl;
            if (artUrl && !artwork) artwork = artUrl;
          }
        } catch {
          // Non-fatal metadata enrichment
        }
      }

      const deezerId = parseTrailingId(links.deezer, 'https://www.deezer.com/track/');
      if (deezerId && (!preview || !artwork)) {
        try {
          const res = await fetchFn(`https://api.deezer.com/track/${encodeURIComponent(deezerId)}`, {
            method: 'GET',
            headers: { Accept: 'application/json' },
            signal: AbortSignal.timeout(ENRICH_TIMEOUT_MS),
          });
          if (res.ok) {
            const json = (await res.json().catch(() => null)) as {
              preview?: unknown;
              link?: unknown;
              album?: { cover_medium?: unknown; cover_small?: unknown } | null;
            } | null;
            const pUrl = cleanText(json?.preview);
            const linkUrl = cleanText(json?.link);
            const artUrl = cleanText(json?.album?.cover_medium) ?? cleanText(json?.album?.cover_small);
            if (pUrl && !preview) preview = pUrl;
            if (linkUrl) links.deezer = linkUrl;
            if (artUrl && !artwork) artwork = artUrl;
          }
        } catch {
          // Non-fatal metadata enrichment
        }
      }

      const hasLinks = Object.keys(links).length > 0;
      return {
        ...match,
        ...(hasLinks ? { links } : {}),
        ...(preview ? { preview } : {}),
        ...(artwork ? { artwork } : {}),
      };
    }),
  );

  return enriched;
}

export function interpretScan(payload: { state?: unknown; duration?: unknown; results?: unknown }): Scan {
  const state = finiteNumber(payload.state);
  const durationSec = finiteNumber(payload.duration);
  const durationMs = durationSec !== null && durationSec > 0 ? Math.round(durationSec * 1000) : undefined;

  if (state === -1) {
    return { state: -1, matches: [], score: null, risk: 'clear', ...(durationMs !== undefined ? { durationMs } : {}) };
  }
  if (state === 1) {
    const parsed = parseResults(payload.results);
    return { state: 1, ...parsed, ...(durationMs !== undefined ? { durationMs } : {}) };
  }
  if (state === -2 || state === -3) {
    return { state, matches: [], score: null, risk: null, ...(durationMs !== undefined ? { durationMs } : {}) };
  }
  return { state: 0, matches: [], score: null, risk: null, ...(durationMs !== undefined ? { durationMs } : {}) };
}

export async function fetchJobResult(providerJobId: string, deps?: ProviderDependencies): Promise<Scan> {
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

function readHeader(headers: Record<string, unknown>, names: string[]): string | null {
  for (const name of names) {
    const val = headers[name] ?? headers[name.toLowerCase()];
    if (typeof val === 'string' && val.trim()) return val.trim();
    if (Array.isArray(val) && typeof val[0] === 'string' && val[0].trim()) return val[0].trim();
  }
  return null;
}

function constantTimeEquals(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf8');
  const bufB = Buffer.from(b, 'utf8');
  if (bufA.length !== bufB.length) return false;
  return timingSafeEqual(bufA, bufB);
}

function parseStructuredHeader(value: string): Map<string, string> | null {
  if (!value.includes('=')) return null;
  const pairs = new Map<string, string>();
  for (const part of value.split(',')) {
    const idx = part.indexOf('=');
    if (idx <= 0) continue;
    const k = part.slice(0, idx).trim().toLowerCase();
    const v = part.slice(idx + 1).trim();
    if (k && v) pairs.set(k, v);
  }
  return pairs.size > 0 ? pairs : null;
}

export function describeSignatureShape(headers: Record<string, unknown>): Record<string, unknown> {
  const sigHeader = readHeader(headers, [
    'x-signature',
    'x-acr-signature',
    'x-acrcloud-signature',
    'x-hub-signature-256',
  ]);
  if (!sigHeader) return { present: false };
  const kv = parseStructuredHeader(sigHeader);
  if (kv) return { present: true, kind: 'kv', keys: [...kv.keys()], length: sigHeader.length };
  const dotParts = sigHeader.split('.');
  if (dotParts.length === 3) {
    let alg: string | undefined;
    try {
      const h = JSON.parse(Buffer.from(dotParts[0], 'base64url').toString('utf8')) as { alg?: unknown };
      if (typeof h?.alg === 'string') alg = h.alg;
    } catch { /* non-JSON */ }
    return { present: true, kind: 'dots', parts: 3, ...(alg ? { alg } : {}), length: sigHeader.length };
  }
  return {
    present: true,
    kind: 'raw',
    hasColon: sigHeader.includes(':'),
    hasSpace: sigHeader.includes(' '),
    length: sigHeader.length,
  };
}

export function verifyWebhookSignature(
  rawBody: string | Buffer,
  headers: Record<string, unknown>,
  explicitSecret?: string,
): boolean {
  const pat = process.env.ACRCLOUD_PAT?.trim() ?? '';
  const secret = explicitSecret ?? (pat ? deriveWebhookSecret(pat) : '');
  if (!secret) return false;

  const sigHeader = readHeader(headers, [
    'x-signature',
    'x-acr-signature',
    'x-acrcloud-signature',
    'x-hub-signature-256',
  ]);
  if (!sigHeader) return false;

  const bodyBuf = Buffer.isBuffer(rawBody) ? rawBody : Buffer.from(rawBody, 'utf8');

  const matchesHmac = (payload: Buffer, provided: string): boolean => {
    const clean = provided.startsWith('sha256=')
      ? provided.slice(7).trim()
      : provided.startsWith('sha1=')
        ? provided.slice(5).trim()
        : provided.trim();
    if (!clean) return false;
    const candidates = [
      createHmac('sha256', secret).update(payload).digest('hex'),
      createHmac('sha256', secret).update(payload).digest('base64'),
      createHmac('sha256', secret).update(payload).digest('base64url'),
      createHmac('sha1', secret).update(payload).digest('hex'),
      createHmac('sha1', secret).update(payload).digest('base64'),
    ];
    return candidates.some((expected) => constantTimeEquals(expected, clean));
  };

  // Structured k=v header (e.g. t=...,v1=...,kid=... or kid=...,sig=...)
  const kv = parseStructuredHeader(sigHeader);
  if (kv) {
    const provided =
      kv.get('v1') ?? kv.get('sig') ?? kv.get('signature') ?? kv.get('s') ?? kv.get('sha256') ?? kv.get('hmac');
    if (provided) {
      const ts = kv.get('t') ?? kv.get('ts') ?? kv.get('timestamp');
      if (ts) {
        const dotPayload = Buffer.concat([Buffer.from(`${ts}.`, 'utf8'), bodyBuf]);
        const nlPayload = Buffer.concat([Buffer.from(`${ts}\n`, 'utf8'), bodyBuf]);
        if (matchesHmac(dotPayload, provided) || matchesHmac(nlPayload, provided)) return true;
      }
      if (matchesHmac(bodyBuf, provided)) return true;
    }
  }

  // JWS / JWT header (HS256 / HS512)
  const dotParts = sigHeader.split('.');
  if (dotParts.length === 3 && dotParts[0] && dotParts[1] && dotParts[2]) {
    const signingInput = Buffer.from(`${dotParts[0]}.${dotParts[1]}`, 'utf8');
    const hs256 = createHmac('sha256', secret).update(signingInput).digest('base64url');
    const hs512 = createHmac('sha512', secret).update(signingInput).digest('base64url');
    if (constantTimeEquals(hs256, dotParts[2]) || constantTimeEquals(hs512, dotParts[2])) return true;
  }

  // Direct HMAC (raw or kid:digest)
  if (matchesHmac(bodyBuf, sigHeader)) return true;
  const colonIdx = sigHeader.indexOf(':');
  if (colonIdx > 0 && colonIdx < 32) {
    const afterColon = sigHeader.slice(colonIdx + 1).trim();
    if (afterColon && matchesHmac(bodyBuf, afterColon)) return true;
  }

  // Separate timestamp header
  const timestamp = readHeader(headers, ['x-acr-timestamp', 'x-timestamp']);
  if (timestamp) {
    const dotPayload = Buffer.concat([Buffer.from(`${timestamp}.`, 'utf8'), bodyBuf]);
    const nlPayload = Buffer.concat([Buffer.from(`${timestamp}\n`, 'utf8'), bodyBuf]);
    if (matchesHmac(dotPayload, sigHeader) || matchesHmac(nlPayload, sigHeader)) return true;
  }

  return false;
}
