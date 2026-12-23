import type { FastifyPluginAsync } from 'fastify';
import { getNetworkMode } from '../broker/chains.js';
import { getR2Url, parseR2Url } from '../storage/bucket.js';
import { parseByteRange } from '../storage/chunks.js';
import { readAudio, uploadToR2 } from '../storage/r2.js';
import { encodeWave, sliceWave } from '../editing/audio.js';
import { SEPARATED_STEMS } from '../options/catalog.js';
import { cacheGet, cacheSet, cached, singleFlight } from './cache.js';
import { getSongById } from './songs.js';
import { isPublicInMode, projectSongs, queryPublicSongs } from './market.js';
import type { Snippet } from './schema/songs.js';
import { listStemsBySong } from './stems.js';
import { getWalletPairsByAddresses } from './users.js';
import { ensureSnippet } from '../snippets/service.js';

const EXTRACT_SECONDS = 16;
const EXTRACT_OFFSET = 20;
const EXTRACT_STALE_TTL = 86_400;
const STEMS = ['master', ...SEPARATED_STEMS] as const;
export type Stem = (typeof STEMS)[number];
export type Separated = (typeof SEPARATED_STEMS)[number];

const STEM_SET = new Set<string>(STEMS);
const SEPARATED_SET = new Set<string>(SEPARATED_STEMS);

export interface Track {
  id: string;
  title: string;
  creator: string;
  creatorHandle: string | null;
  cover: string | null;
  tags: string[];
  duration: number;
  plays: number;
  likes: number;
  licensePrice: number;
  licenses: number;
  stems: Separated[];
  extractSeconds: number;
  snippetStart?: number;
  peaks?: number[];
}

export interface Catalog {
  totalPublished: number;
  tracks: Track[];
}

export interface Header {
  formatChunk: Buffer;
  channels: number;
  rate: number;
  byteRate: number;
  blockAlign: number;
  bits: number;
  dataOffset: number;
  dataSize: number;
}

export function parseWaveHeader(head: Buffer): Header | null {
  if (head.length < 44 || head.toString('ascii', 0, 4) !== 'RIFF' || head.toString('ascii', 8, 12) !== 'WAVE') {
    return null;
  }
  let formatChunk: Buffer | undefined;
  let dataOffset = -1;
  let dataSize = 0;

  for (let offset = 12; offset + 8 <= head.length;) {
    const id = head.toString('ascii', offset, offset + 4);
    const len = head.readUInt32LE(offset + 4);
    const bodyStart = offset + 8;
    if (id === 'data') {
      dataOffset = bodyStart;
      dataSize = len;
      break;
    }
    const bodyEnd = bodyStart + len;
    if (bodyEnd > head.length) return null;
    if (id === 'fmt ') formatChunk = Buffer.from(head.subarray(bodyStart, bodyEnd));
    offset = bodyEnd + (len & 1);
  }

  if (!formatChunk || formatChunk.length < 16 || dataOffset < 0 || dataSize <= 0) return null;
  let format = formatChunk.readUInt16LE(0);
  if (format === 0xfffe && formatChunk.length >= 40) format = formatChunk.readUInt16LE(24);
  const channels = formatChunk.readUInt16LE(2);
  const rate = formatChunk.readUInt32LE(4);
  const byteRate = formatChunk.readUInt32LE(8);
  const blockAlign = formatChunk.readUInt16LE(12);
  const bits = formatChunk.readUInt16LE(14);
  if (![1, 3].includes(format) || !channels || !rate || !byteRate || !blockAlign || blockAlign !== (channels * bits) / 8) {
    return null;
  }
  return { formatChunk, channels, rate, byteRate, blockAlign, bits, dataOffset, dataSize };
}

export function extractWindow(
  totalSeconds: number,
  snippet?: Pick<Snippet, 'start' | 'end'> | null,
): { start: number; end: number } {
  if (
    snippet &&
    Number.isFinite(snippet.start) &&
    Number.isFinite(snippet.end) &&
    snippet.end > snippet.start &&
    snippet.end - snippet.start <= 20.5
  ) {
    const start = Math.max(0, Math.min(totalSeconds > 0 ? totalSeconds : snippet.end, snippet.start));
    const end = totalSeconds > 0 ? Math.min(totalSeconds, snippet.end) : snippet.end;
    if (end > start + 0.5) return { start, end };
  }
  if (!Number.isFinite(totalSeconds) || totalSeconds <= 0) return { start: 0, end: EXTRACT_SECONDS };
  if (totalSeconds <= EXTRACT_SECONDS) return { start: 0, end: totalSeconds };
  if (totalSeconds >= EXTRACT_OFFSET + EXTRACT_SECONDS + 4) {
    return { start: EXTRACT_OFFSET, end: EXTRACT_OFFSET + EXTRACT_SECONDS };
  }
  const start = Math.max(0, Math.floor((totalSeconds - EXTRACT_SECONDS) / 2));
  return { start, end: Math.min(totalSeconds, start + EXTRACT_SECONDS) };
}

async function fetchRange(url: string, start: number, end: number): Promise<Buffer | null> {
  const res = await fetch(url, { headers: { Range: `bytes=${start}-${end}` } });
  if (res.status !== 206 && res.status !== 200) return null;
  const buf = Buffer.from(await res.arrayBuffer());
  if (res.status === 200 && buf.length > end - start + 1) {
    return buf.subarray(start, end + 1);
  }
  return buf;
}

async function sliceRemoteExtract(
  sourceUrl: string,
  snippet?: Pick<Snippet, 'start' | 'end'> | null,
): Promise<Buffer> {
  const head = await fetchRange(sourceUrl, 0, 4095);
  const parsed = head ? parseWaveHeader(head) : null;
  if (parsed) {
    const totalFrames = Math.floor(parsed.dataSize / parsed.blockAlign);
    const totalSeconds = totalFrames / parsed.rate;
    const win = extractWindow(totalSeconds, snippet);
    const startFrame = Math.min(totalFrames, Math.floor(win.start * parsed.rate));
    const endFrame = Math.min(totalFrames, Math.floor(win.end * parsed.rate));
    const byteStart = parsed.dataOffset + startFrame * parsed.blockAlign;
    const byteLen = Math.max(parsed.blockAlign, (endFrame - startFrame) * parsed.blockAlign);
    const pcm = await fetchRange(sourceUrl, byteStart, byteStart + byteLen - 1);
    if (pcm && pcm.length >= parsed.blockAlign) {
      const alignedLen = pcm.length - (pcm.length % parsed.blockAlign);
      return encodeWave(parsed, pcm.subarray(0, alignedLen));
    }
  }
  const { buffer } = await readAudio(sourceUrl, 'audio/wav');
  const fullHead = parseWaveHeader(buffer);
  const totalSec = fullHead ? fullHead.dataSize / fullHead.blockAlign / fullHead.rate : 180;
  const win = extractWindow(totalSec, snippet);
  return sliceWave(buffer, win);
}

function normalizeStemName(raw?: string | null): Stem | null {
  const clean = (raw || '').trim().toLowerCase();
  if (clean === 'master') return 'master';
  if (SEPARATED_SET.has(clean)) return clean as Separated;
  return null;
}

function isValidCover(url?: string | null): string | null {
  if (!url || typeof url !== 'string') return null;
  const trimmed = url.trim();
  return /^https?:\/\//i.test(trimmed) ? trimmed : null;
}

async function buildCatalog(): Promise<Catalog> {
  const query = await queryPublicSongs({ sort: 'popular', limit: 24, offset: 0 });
  const projected = await projectSongs(query.items);
  const withAudio = projected.filter(
    (s) =>
      Boolean(s.id && s.url && parseR2Url(s.url)) &&
      typeof s.license_price === 'number' &&
      typeof s.licenses === 'number' &&
      typeof s.stream_price === 'number',
  );

  const creators = Array.from(new Set(withAudio.map((s) => s.creator).filter(Boolean)));
  const [stemLists, profiles] = await Promise.all([
    Promise.all(withAudio.map((s) => listStemsBySong(s.id).catch(() => []))),
    creators.length ? getWalletPairsByAddresses(creators).catch(() => []) : Promise.resolve([]),
  ]);

  const handleByAddr = new Map<string, string>();
  for (const profile of profiles) {
    const nick = profile.nickname?.trim();
    if (!nick) continue;
    if (profile.evmAddress) handleByAddr.set(profile.evmAddress.toLowerCase(), nick);
    if (profile.svmAddress) handleByAddr.set(profile.svmAddress.toLowerCase(), nick);
  }

  const tracks: Track[] = withAudio.map((song, i) => {
    const rows = stemLists[i] || [];
    const available = new Set<Separated>();
    for (const row of rows) {
      const kind = normalizeStemName(row.name);
      if (kind && kind !== 'master' && row.url && parseR2Url(row.url)) {
        available.add(kind);
      }
    }
    const orderedStems: Separated[] = SEPARATED_STEMS.filter((k) => available.has(k));
    const tags = Array.isArray(song.tags)
      ? song.tags.filter((t): t is string => typeof t === 'string' && t.trim().length > 0).slice(0, 4)
      : [];

    return {
      id: song.id,
      title: song.title,
      creator: song.creator,
      creatorHandle: handleByAddr.get(song.creator.toLowerCase()) ?? null,
      cover: isValidCover(song.image),
      tags,
      duration: typeof song.duration === 'number' && song.duration > 0 ? Math.round(song.duration) : 180,
      plays: song.plays ?? 0,
      likes: song.likes ?? 0,
      licensePrice: song.license_price as number,
      licenses: song.licenses as number,
      stems: orderedStems,
      extractSeconds: song.snippet?.duration ? Math.round(song.snippet.duration) : EXTRACT_SECONDS,
      ...(song.snippet ? { snippetStart: song.snippet.start, peaks: song.snippet.peaks } : {}),
    };
  });

  tracks.sort((a, b) => {
    const score = (t: Track) =>
      (t.stems.length === 4 ? 1000 : t.stems.length * 100) +
      (t.cover ? 50 : 0) +
      (t.licensePrice > 0 && t.licenses > 0 ? 40 : 0) +
      Math.min(39, Math.floor(t.plays / 5));
    return score(b) - score(a) || b.plays - a.plays;
  });

  return {
    totalPublished: query.total,
    tracks: tracks.slice(0, 10),
  };
}

export const showcaseRouter: FastifyPluginAsync = async (app) => {
  app.get('/showcase', async (_request, reply) => {
    const mode = getNetworkMode();
    const data = await cached<Catalog>(`showcase:catalog:${mode}`, 300, 60_000, buildCatalog);
    reply.header('Cache-Control', 'public, max-age=120, stale-while-revalidate=600');
    return reply.send(data);
  });

  app.get('/showcase/:id/audio', async (request, reply) => {
    const { id } = request.params as { id: string };
    const rawStem = String((request.query as { stem?: string } | undefined)?.stem || 'master').trim().toLowerCase();
    if (!STEM_SET.has(rawStem)) {
      return reply.status(400).send({ error: 'Invalid stem name' });
    }
    const stem = rawStem as Stem;

    const song = await getSongById(id);
    if (!song || !isPublicInMode(song)) {
      return reply.status(404).send({ error: 'Track not found' });
    }

    const smartSnippet = song.snippet?.url ? song.snippet : await ensureSnippet(song).catch(() => null);

    if (stem === 'master' && smartSnippet?.url) {
      reply.header('Cache-Control', 'public, max-age=86400');
      return reply.redirect(smartSnippet.url, 302);
    }

    const windowTag = smartSnippet
      ? `${smartSnippet.source}-${Math.round(smartSnippet.start * 10)}-${Math.round(smartSnippet.end * 10)}`
      : 'default';
    const extractKey = `extracts/${song.id}/${stem}-${windowTag}.wav`;
    const extractUrl = getR2Url('versions', extractKey);
    const cacheKey = `showcase:ext:${song.id}:${stem}:${windowTag}`;

    const knownUrl = await cacheGet<string>(cacheKey, 60_000);
    if (knownUrl) {
      reply.header('Cache-Control', 'public, max-age=86400');
      return reply.redirect(knownUrl, 302);
    }

    try {
      const head = await fetch(extractUrl, { method: 'HEAD' });
      if (head.ok) {
        await cacheSet(cacheKey, extractUrl, EXTRACT_STALE_TTL, 60_000);
        reply.header('Cache-Control', 'public, max-age=86400');
        return reply.redirect(extractUrl, 302);
      }
    } catch {
      // Proceed to slice and store
    }

    let sourceUrl: string | null = null;
    if (stem === 'master') {
      sourceUrl = song.url || null;
    } else {
      const rows = await listStemsBySong(song.id);
      const match = rows.find((r) => normalizeStemName(r.name) === stem && Boolean(r.url));
      sourceUrl = match?.url || null;
    }

    if (!sourceUrl || !parseR2Url(sourceUrl)) {
      return reply.status(404).send({ error: 'Stem extract not available' });
    }

    const sliced = await singleFlight(`showcase:slice:${song.id}:${stem}:${windowTag}`, async () => {
      const wav = await sliceRemoteExtract(sourceUrl!, smartSnippet);
      await uploadToR2('versions', extractKey, wav, 'audio/wav').catch((err) => {
        request.log.warn({ err, extractKey }, 'Failed to cache showcase extract in R2');
      });
      await cacheSet(cacheKey, extractUrl, EXTRACT_STALE_TTL, 60_000);
      return wav;
    });

    const total = sliced.byteLength;
    reply.header('Content-Type', 'audio/wav');
    reply.header('Accept-Ranges', 'bytes');
    reply.header('Cache-Control', 'public, max-age=86400, immutable');

    const rangeHeader = typeof request.headers.range === 'string' ? request.headers.range : undefined;
    if (rangeHeader) {
      const parsedRange = parseByteRange(rangeHeader, total);
      if (parsedRange === 'unsatisfiable') {
        reply.header('Content-Range', `bytes */${total}`);
        return reply.status(416).send();
      }
      if (parsedRange) {
        const part = sliced.subarray(parsedRange.start, parsedRange.end + 1);
        reply.header('Content-Range', `bytes ${parsedRange.start}-${parsedRange.end}/${total}`);
        reply.header('Content-Length', String(part.byteLength));
        return reply.status(206).send(part);
      }
    }

    reply.header('Content-Length', String(total));
    return reply.send(sliced);
  });
};
