import { createHash, randomUUID } from 'node:crypto';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import type {} from '@fastify/multipart';
import { and, eq, or } from 'drizzle-orm';
import { z } from 'zod';
import { runtime } from '../config.js';
import { verifyWalletSignature } from '../auth/challenge.js';
import { getNetworkMode } from '../broker/chains.js';
import { applyExposedHeaders, PaymentError } from '../broker/compose.js';
import { sanitizeClientError, sanitizeTaskError } from '../broker/errors.js';
import {
  abortPreparedPayment,
  bindTaskPayment,
  deferPayment,
  ensurePaymentPrepared,
  requireSessionPayment,
  schedulePostCloseSettlement,
  settleTaskPayment,
} from '../broker/payment.js';
import {
  PRICING,
  priceEdit,
  priceExtract,
  priceIsolate,
  priceVoiceCapture,
  priceVoiceSwap,
} from '../broker/pricing.js';
import { stateStreams, streamTask } from '../broker/stream.js';
import { getTaskContext, subscribeTask, valkeyCache } from '../broker/valkey.js';
import {
  deleteWipState,
  getCachedPeaks,
  getWipState,
  setCachedPeaks,
  setWipState,
  WIP_TTL_SECONDS,
} from '../broker/wip.js';
import { isChecksConfigured } from '../checks/provider.js';
import {
  getSampleScanStatus,
  reconcileSampleScan,
  startSampleScan,
  subscribeScan,
  waitForSampleScan,
} from '../checks/samples.js';
import { onL1Invalidate } from '../databases/cache.js';
import { songDb } from '../databases/client.js';
import { getBlob, getMemberRole, listBranches, listLanes, listSnapshots, recordBlob } from '../databases/dag.js';
import * as guard from '../databases/guard.js';
import { attachScanLicense } from '../databases/scans.js';
import { blobs } from '../databases/schema/blobs.js';
import type { LicenseSource, Scan } from '../databases/schema/scans.js';
import { isPublishedState, songs } from '../databases/schema/songs.js';
import { stems } from '../databases/schema/stems.js';
import { takes } from '../databases/schema/takes.js';
import { getSongById } from '../databases/songs.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong } from '../databases/takes.js';
import { getWalletPair } from '../databases/users.js';
import { readStoredAlignment } from '../scribe/store.js';
import * as bucket from '../storage/bucket.js';
import { putChunk } from '../storage/chunks.js';
import * as r2 from '../storage/r2.js';
import { detectWatermark, isVerifyConfigured } from '../voice/client.js';
import { client as workerClient } from '../generation/client.js';
import { analyzeRhythm, buildSongScore, peekCachedRhythm } from './analysis.js';
import { decodeWave, extractPeaks, getInMemoryPeaks, readWave, setInMemoryPeaks, sliceWave } from './audio.js';
import { dagEditingRoutes } from './dag.js';
import { buildDisclosure } from './disclosure.js';
import { exportSignRoutes } from './verify.js';
import {
  assertSeparatorModelAvailable,
  assertSeparatorModeReady,
  assertSongAudioAllowed,
  findCachedExtractedTrack,
  findCachedSeparatedStems,
  isSeparableExtractRequest,
  primeEditDispatchPrep,
  resolveSeparatorChoice,
  validateIsolateRequest,
  validatePaidEditParams,
  type SeparatorMode,
  type SeparatorModel,
} from './dispatch.js';
import { exportEditingRoutes } from './export.js';
import { canonicalUrl } from './lineage.js';
import { transcribeEditingRoutes } from './transcribe.js';
import {
  accompanySchema,
  activateSchema,
  applySchema,
  assertNoRawVoiceOverrides,
  commitSchema,
  editSectionSchema,
  editorVoiceSchema,
  extendSchema,
  extractAiSchema,
  layerSchema,
  mixerSchema,
  parseOwnedAudioUrl,
  remixSchema,
  separateSchema,
  sliceSchema,
  statusQuerySchema,
  wipPayloadSchema,
} from './schema.js';
import { service, type Edit } from './service.js';

const DISPATCH_WARM_ROUTES = new Set(['/edit', '/layer', '/extend', '/accompany', '/remix', '/apply']);
const PUBLIC_PEAKS_CACHE_CONTROL = 'public, max-age=86400';
const PRIVATE_PEAKS_CACHE_CONTROL = 'private, max-age=300';
const PUBLIC_VERDICT_KEY_PREFIX = 'peaks:pub:';
const PUBLIC_VERDICT_L1_TTL_MS = 30_000;
const PUBLIC_VERDICT_L2_TTL_SEC = 120;
const AUTHZ_L1_TTL_MS = 60_000;
const MAX_MEDIA_CACHE_ENTRIES = 4_096;

type Song = NonNullable<Awaited<ReturnType<typeof getSongById>>>;

interface Media {
  publicVerdicts: Map<string, { isPublic: boolean; expiresAt: number }>;
  audioAuthz: Map<string, number>;
}

function createMediaCache(): Media {
  return {
    publicVerdicts: new Map(),
    audioAuthz: new Map(),
  };
}

function pruneBoundedMap<V>(map: Map<string, V>, maxEntries: number): void {
  while (map.size >= maxEntries) {
    const oldest = map.keys().next().value;
    if (oldest === undefined) break;
    map.delete(oldest);
  }
}

function readPublicVerdictL1(cache: Media, canonical: string): boolean | undefined {
  const entry = cache.publicVerdicts.get(canonical);
  if (!entry) return undefined;
  if (entry.expiresAt <= Date.now()) {
    cache.publicVerdicts.delete(canonical);
    return undefined;
  }
  cache.publicVerdicts.delete(canonical);
  cache.publicVerdicts.set(canonical, entry);
  return entry.isPublic;
}

function writePublicVerdictL1(cache: Media, canonical: string, isPublic: boolean): void {
  if (cache.publicVerdicts.has(canonical)) {
    cache.publicVerdicts.delete(canonical);
  } else {
    pruneBoundedMap(cache.publicVerdicts, MAX_MEDIA_CACHE_ENTRIES);
  }
  cache.publicVerdicts.set(canonical, { isPublic, expiresAt: Date.now() + PUBLIC_VERDICT_L1_TTL_MS });
}

export function configureEditingRouterRuntime(options: {
  publicVerdictL2Default?: boolean;
  dispatchWarmPrefetchEnabled?: boolean;
}): void {
  if (options.publicVerdictL2Default !== undefined) {
    runtime.publicVerdictL2Default = options.publicVerdictL2Default;
  }
  if (options.dispatchWarmPrefetchEnabled !== undefined) {
    runtime.dispatchWarmPrefetchEnabled = options.dispatchWarmPrefetchEnabled;
  }
}

function canUsePublicVerdictL2(): boolean {
  if (!valkeyCache || typeof valkeyCache.get !== 'function' || typeof valkeyCache.set !== 'function') {
    return false;
  }
  if (runtime.publicVerdictL2Default) return true;
  return (
    process.env.TEST_CACHE_ENABLED === 'true' ||
    valkeyCache.status === 'ready' ||
    typeof (valkeyCache.get as { mock?: unknown }).mock === 'object'
  );
}

async function readPublicVerdictCache(
  request: FastifyRequest,
  cache: Media,
  canonical: string,
): Promise<boolean | undefined> {
  const l1Hit = readPublicVerdictL1(cache, canonical);
  if (l1Hit !== undefined) return l1Hit;
  if (!canUsePublicVerdictL2()) return undefined;
  try {
    const raw = await valkeyCache.get(`${PUBLIC_VERDICT_KEY_PREFIX}${canonical}`);
    if (raw === '1') {
      writePublicVerdictL1(cache, canonical, true);
      return true;
    }
    if (raw === '0') {
      writePublicVerdictL1(cache, canonical, false);
      return false;
    }
  } catch (err) {
    request.log.warn({ err, url: canonical }, '[EditingRouter] Failed to read public peaks verdict from Valkey');
  }
  return undefined;
}

function writePublicVerdictCache(
  request: FastifyRequest,
  cache: Media,
  canonical: string,
  isPublic: boolean,
): void {
  writePublicVerdictL1(cache, canonical, isPublic);
  if (!canUsePublicVerdictL2()) return;
  void valkeyCache
    .set(`${PUBLIC_VERDICT_KEY_PREFIX}${canonical}`, isPublic ? '1' : '0', 'EX', PUBLIC_VERDICT_L2_TTL_SEC)
    .catch((err) => {
      request.log.warn({ err, url: canonical }, '[EditingRouter] Failed to write public peaks verdict to Valkey');
    });
}

function readAuthzCache(cache: Media, key: string): boolean {
  const expiresAt = cache.audioAuthz.get(key);
  if (expiresAt === undefined) return false;
  if (expiresAt <= Date.now()) {
    cache.audioAuthz.delete(key);
    return false;
  }
  cache.audioAuthz.delete(key);
  cache.audioAuthz.set(key, expiresAt);
  return true;
}

function writeAuthzCache(cache: Media, key: string): void {
  if (cache.audioAuthz.has(key)) {
    cache.audioAuthz.delete(key);
  } else {
    pruneBoundedMap(cache.audioAuthz, MAX_MEDIA_CACHE_ENTRIES);
  }
  cache.audioAuthz.set(key, Date.now() + AUTHZ_L1_TTL_MS);
}

function extractSongAudioProxyId(rawUrl: string): string | null {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch (err) {
    console.warn('[EditingRouter] Ignoring malformed peaks audio URL:', err instanceof Error ? err.message : err);
    return null;
  }
  const parts = parsed.pathname.split('/');
  if (
    parts.length === 5 &&
    parts[0] === '' &&
    parts[1] === 'api' &&
    parts[2] === 'songs' &&
    parts[3].length > 0 &&
    parts[4] === 'audio'
  ) {
    try {
      const decoded = decodeURIComponent(parts[3]).trim();
      return decoded.length > 0 ? decoded : null;
    } catch (err) {
      console.warn('[EditingRouter] Failed to decode songId in audio proxy URL:', err instanceof Error ? err.message : err);
      return null;
    }
  }
  return null;
}

function isPublishedPublicSong(song: {
  public?: boolean | null;
  testnet?: string | null;
  mainnet?: string | null;
  chain_song_id?: { testnet?: string; mainnet?: string } | null;
}): boolean {
  if (!song.public) return false;
  const mode = getNetworkMode();
  if (song.chain_song_id?.[mode]) return true;
  return !song.testnet && !song.mainnet && !song.chain_song_id;
}

async function resolvePublicSongAudioUrl(
  request: FastifyRequest,
  cache: Media,
  canonical: string,
  parsedR2: { bucket: bucket.R2Bucket; key: string } | null,
  explicitSongId?: string,
): Promise<{ isPublic: boolean; prefetchedSong?: Song }> {
  if (!parsedR2) return { isPublic: false };

  const cachedVerdict = await readPublicVerdictCache(request, cache, canonical);
  if (cachedVerdict !== undefined) {
    return { isPublic: cachedVerdict };
  }

  if (explicitSongId) {
    if (typeof getSongById !== 'function') return { isPublic: false };
    const song = await getSongById(explicitSongId);
    if (!song) return { isPublic: false };
    const matchesDirect = Boolean(
      (song.url && canonicalUrl(song.url) === canonical) ||
        (song.snippet?.url && canonicalUrl(song.snippet.url) === canonical),
    );
    if (!isPublishedPublicSong(song)) {
      if (matchesDirect) {
        writePublicVerdictCache(request, cache, canonical, false);
      }
      return { isPublic: false, prefetchedSong: song };
    }
    if (matchesDirect) {
      writePublicVerdictCache(request, cache, canonical, true);
      return { isPublic: true, prefetchedSong: song };
    }
    const [songStems, songTakes] = await Promise.all([
      listStemsBySong(song.id),
      listTakesBySong(song.id),
    ]);
    const knownUrls = new Set<string>(
      [...songStems.map((s) => s.url), ...songTakes.map((t) => t.url)]
        .filter((u): u is string => typeof u === 'string' && u.length > 0)
        .map(canonicalUrl),
    );
    const matched = knownUrls.has(canonical);
    if (matched) {
      writePublicVerdictCache(request, cache, canonical, true);
    }
    return { isPublic: matched, prefetchedSong: song };
  }

  try {
    if (parsedR2.bucket === 'songs') {
      const parts = parsedR2.key.split('/');
      if (parts[0] === 'snippets' && parts.length >= 3 && typeof getSongById === 'function') {
        const song = await getSongById(parts[1]);
        const isPublic = Boolean(song && isPublishedPublicSong(song));
        writePublicVerdictCache(request, cache, canonical, isPublic);
        return { isPublic, ...(song ? { prefetchedSong: song } : {}) };
      }
      if (typeof songDb?.select !== 'function') return { isPublic: false };
      const matchedSongs = await songDb
        .select({
          id: songs.id,
          public: songs.public,
          testnet: songs.testnet,
          mainnet: songs.mainnet,
          chain_song_id: songs.chain_song_id,
        })
        .from(songs)
        .where(and(eq(songs.public, true), eq(songs.url, canonical)))
        .limit(5);
      const isPublic = matchedSongs.some((row) => isPublishedPublicSong(row));
      writePublicVerdictCache(request, cache, canonical, isPublic);
      return { isPublic };
    }

    if (parsedR2.bucket === 'versions') {
      const parts = parsedR2.key.split('/');
      if (parts[0] === 'snippets' && parts.length >= 3 && typeof getSongById === 'function') {
        const song = await getSongById(parts[1]);
        const isPublic = Boolean(song && isPublishedPublicSong(song));
        writePublicVerdictCache(request, cache, canonical, isPublic);
        return { isPublic, ...(song ? { prefetchedSong: song } : {}) };
      }
      if (typeof songDb?.select !== 'function') return { isPublic: false };
      const [directSongs, stemSongs, takeSongs] = await Promise.all([
        songDb
          .select({
            id: songs.id,
            public: songs.public,
            testnet: songs.testnet,
            mainnet: songs.mainnet,
            chain_song_id: songs.chain_song_id,
          })
          .from(songs)
          .where(and(eq(songs.public, true), eq(songs.url, canonical)))
          .limit(5),
        songDb
          .select({
            id: songs.id,
            public: songs.public,
            testnet: songs.testnet,
            mainnet: songs.mainnet,
            chain_song_id: songs.chain_song_id,
          })
          .from(stems)
          .innerJoin(songs, eq(songs.id, stems.song_id))
          .where(and(eq(songs.public, true), or(eq(stems.url, canonical), eq(stems.waveform_peaks_url, canonical))))
          .limit(5),
        songDb
          .select({
            id: songs.id,
            public: songs.public,
            testnet: songs.testnet,
            mainnet: songs.mainnet,
            chain_song_id: songs.chain_song_id,
          })
          .from(takes)
          .innerJoin(songs, eq(songs.id, takes.song_id))
          .where(and(eq(songs.public, true), or(eq(takes.url, canonical), eq(takes.waveform_url, canonical))))
          .limit(5),
      ]);
      const isPublic = [...directSongs, ...stemSongs, ...takeSongs].some((row) => isPublishedPublicSong(row));
      writePublicVerdictCache(request, cache, canonical, isPublic);
      return { isPublic };
    }
  } catch (err) {
    request.log.warn({ err, url: canonical }, '[EditingRouter] Public song lookup failed for peaks');
    return { isPublic: false };
  }

  return { isPublic: false };
}

const licenseSourceSchema = z.enum(['tracklib', 'splice', 'loopcloud', 'original', 'other']);
const MAX_PROOF_BYTES = 25 * 1024 * 1024;
const PROOF_MIME_EXTENSIONS: Record<string, string> = {
  'application/pdf': 'pdf',
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/webp': 'webp',
  'text/plain': 'txt',
  'application/json': 'json',
};

function isWavMagic(buf: Buffer): boolean {
  return buf.length >= 12 && buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WAVE';
}

function isFlacMagic(buf: Buffer): boolean {
  return buf.length >= 4 && buf.toString('ascii', 0, 4) === 'fLaC';
}

type GuardedRequest = FastifyRequest & {
  guardedSong?: Awaited<ReturnType<typeof guard.readSong>>['song'];
  guardedSongId?: string;
  prefetchedStemsPromise?: Promise<Awaited<ReturnType<typeof listStemsBySong>>>;
  paymentPreparedInGuard?: boolean;
};

function isValidEditingAudioKey(key: string): boolean {
  const allowedPrefixes = ['stems/', 'sections/', 'edits/', 'sources/'];
  if (!allowedPrefixes.some((prefix) => key.startsWith(prefix))) return false;
  const lower = key.toLowerCase();
  if (!lower.endsWith('.wav') && !lower.endsWith('.flac')) return false;
  const parts = key.split('/');
  if (parts.length < 2) return false;
  for (const part of parts) {
    if (!part || part === '.' || part === '..') return false;
    for (let i = 0; i < part.length; i++) {
      const code = part.charCodeAt(i);
      const ok =
        (code >= 48 && code <= 57) ||
        (code >= 65 && code <= 90) ||
        (code >= 97 && code <= 122) ||
        code === 45 ||
        code === 46 ||
        code === 95;
      if (!ok) return false;
    }
  }
  return true;
}

async function verifyEditingAudioAccess(
  request: FastifyRequest,
  userAddress: string,
  canonical: string,
  parsedR2: { bucket: bucket.R2Bucket; key: string },
  explicitSongId?: string,
  prefetchedSong?: Song,
): Promise<void> {
  let isAdmin = false;
  try {
    const pair = await getWalletPair(userAddress);
    isAdmin = Boolean(pair?.isAdmin);
  } catch (err) {
    request.log.warn({ err }, '[EditingRouter] Failed to resolve admin status for audio access check');
  }
  if (isAdmin) return;

  const isOwnedByUser = async (creator: string): Promise<boolean> => {
    try {
      await assertSameOwner(userAddress, creator);
      return true;
    } catch (err) {
      if ((err as { statusCode?: number })?.statusCode !== 403) {
        request.log.warn({ err }, '[EditingRouter] Owner check failed during audio access check');
      }
      return false;
    }
  };

  const canAccessSong = async (song: { id: string; creator: string; public: boolean }): Promise<boolean> => {
    if (song.public) return true;
    if (await isOwnedByUser(song.creator)) return true;
    const role = await getMemberRole(song.id, userAddress);
    return Boolean(role);
  };

  if (explicitSongId) {
    const readOptions = prefetchedSong
      ? { allowRole: 'viewer' as const, prefetchedSong }
      : { allowRole: 'viewer' as const };
    const { song } = await guard.readSong(request, explicitSongId, readOptions);
    if (song.url && canonicalUrl(song.url) === canonical) return;
    const keyParts = parsedR2.key.split('/');
    if (
      parsedR2.bucket === 'versions' &&
      (keyParts[0] === 'sources' || keyParts[0] === 'samples' || keyParts[0] === 'exports') &&
      keyParts[1] === song.id
    ) {
      return;
    }
    const [songStems, songTakes] = await Promise.all([
      listStemsBySong(song.id),
      listTakesBySong(song.id),
    ]);
    const knownUrls = new Set<string>(
      [...songStems.map((s) => s.url), ...songTakes.map((t) => t.url)]
        .filter((u): u is string => typeof u === 'string' && u.length > 0)
        .map(canonicalUrl),
    );
    if (knownUrls.has(canonical)) return;
  }

  if (parsedR2.bucket === 'songs') {
    const songParts = parsedR2.key.split('/');
    if (songParts[0] === 'snippets' && songParts.length >= 3) {
      const song = await getSongById(songParts[1]);
      if (song && (await canAccessSong(song))) return;
      throw Object.assign(new Error('You do not have access to this audio resource'), { statusCode: 403 });
    }
    const matchedSongs = await songDb
      .select({ id: songs.id, creator: songs.creator, public: songs.public })
      .from(songs)
      .where(or(eq(songs.url, canonical), eq(songs.image, canonical), eq(songs.video, canonical)))
      .limit(5);
    for (const song of matchedSongs) {
      if (await canAccessSong(song)) return;
    }
    throw Object.assign(new Error('You do not have access to this audio resource'), { statusCode: 403 });
  }

  const parts = parsedR2.key.split('/');
  if (
    parsedR2.bucket === 'versions' &&
    (parts[0] === 'sources' || parts[0] === 'samples' || parts[0] === 'exports' || parts[0] === 'snippets') &&
    parts.length >= 3
  ) {
    const song = await getSongById(parts[1]);
    if (song && (await canAccessSong(song))) return;
    throw Object.assign(new Error('You do not have access to this audio resource'), { statusCode: 403 });
  }

  const [directSongs, stemSongs, takeSongs, matchedBlobs] = await Promise.all([
    parsedR2.bucket === 'versions'
      ? songDb
          .select({ id: songs.id, creator: songs.creator, public: songs.public })
          .from(songs)
          .where(eq(songs.url, canonical))
          .limit(5)
      : Promise.resolve([]),
    songDb
      .select({ id: songs.id, creator: songs.creator, public: songs.public })
      .from(stems)
      .innerJoin(songs, eq(songs.id, stems.song_id))
      .where(or(eq(stems.url, canonical), eq(stems.waveform_peaks_url, canonical)))
      .limit(5),
    songDb
      .select({ id: songs.id, creator: songs.creator, public: songs.public })
      .from(takes)
      .innerJoin(songs, eq(songs.id, takes.song_id))
      .where(or(eq(takes.url, canonical), eq(takes.waveform_url, canonical)))
      .limit(5),
    songDb
      .select({ song_id: blobs.song_id, created_by: blobs.created_by })
      .from(blobs)
      .where(and(eq(blobs.r2_bucket, parsedR2.bucket), eq(blobs.r2_key, parsedR2.key)))
      .limit(5),
  ]);

  for (const song of [...directSongs, ...stemSongs, ...takeSongs]) {
    if (await canAccessSong(song)) return;
  }
  for (const blob of matchedBlobs) {
    if (blob.created_by && (await isOwnedByUser(blob.created_by))) return;
    if (blob.song_id) {
      const song = await getSongById(blob.song_id);
      if (song && (await canAccessSong(song))) return;
    }
  }

  throw Object.assign(new Error('You do not have access to this audio resource'), { statusCode: 403 });
}

async function assertEditingAudioAccess(
  request: FastifyRequest,
  cache: Media,
  userAddress: string,
  targetUrl: string,
  explicitSongId?: string,
  prefetchedSong?: Song,
): Promise<void> {
  const canonical = canonicalUrl(targetUrl);
  const parsedR2 = bucket.parseR2Url(canonical);
  if (!parsedR2) {
    throw Object.assign(new Error('Only managed audio storage URLs are permitted'), { statusCode: 403 });
  }
  const normalizedUser = userAddress.toLowerCase();
  const genericKey = `${normalizedUser}||${canonical}`;
  const authzKey = explicitSongId ? `${normalizedUser}|${explicitSongId}|${canonical}` : genericKey;
  if (readAuthzCache(cache, authzKey) || (explicitSongId ? readAuthzCache(cache, genericKey) : false)) {
    return;
  }
  await verifyEditingAudioAccess(request, userAddress, canonical, parsedR2, explicitSongId, prefetchedSong);
  writeAuthzCache(cache, authzKey);
  if (explicitSongId) {
    writeAuthzCache(cache, genericKey);
  }
}

const branchQuerySchema = z.object({
  branchId: z.string().min(1).max(128).optional(),
});

const MAX_SYNTH_REF_AUDIO_BYTES = 24 * 1024 * 1024;

const synthNoteSchema = z.object({
  pitch: z.number().finite().min(0).max(127),
  startSec: z.number().finite().min(0).max(30),
  durationSec: z.number().finite().gt(0).max(30),
  velocity: z.number().finite().min(0).max(127),
  bendSemitones: z.number().finite().min(-24).max(24).optional(),
  pressure: z.number().finite().min(0).max(1).optional(),
  slide: z.number().finite().min(0).max(1).optional(),
});

const synthRenderSchema = z
  .object({
    songId: z.string().min(1).max(128).optional(),
    refAudioB64: z.string().min(16).optional(),
    refAudioUrl: z.string().min(1).max(2048).optional(),
    notes: z.array(synthNoteSchema).min(1).max(2048),
    durationSec: z.number().finite().min(0.25).max(30).optional(),
    sampleRate: z.number().int().min(8000).max(192000).optional(),
    eulerSteps: z.number().int().min(4).max(32).optional(),
    seed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
    storeInCas: z.boolean().optional(),
  })
  .refine((value) => Boolean(value.refAudioB64 || value.refAudioUrl), {
    message: 'Provide refAudioB64 or refAudioUrl for neural synth rendering',
  });

function isSupportedSampleMagic(buf: Buffer): boolean {
  if (isWavMagic(buf)) return true;
  if (buf.length >= 3 && buf.toString('ascii', 0, 3) === 'ID3') return true;
  if (
    buf.length >= 4 &&
    buf[0] === 0xff &&
    (buf[1] & 0xe0) === 0xe0 &&
    (buf[1] & 0x06) !== 0 &&
    (buf[2] & 0xf0) !== 0xf0 &&
    (buf[2] & 0x0c) !== 0x0c
  ) {
    return true;
  }
  if (buf.length >= 4 && buf.toString('ascii', 0, 4) === 'fLaC') return true;
  if (buf.length >= 4 && buf.toString('ascii', 0, 4) === 'OggS') return true;
  if (buf.length >= 12 && buf.toString('ascii', 4, 8) === 'ftyp') return true;
  if (buf.length >= 4 && buf.readUInt32BE(0) === 0x1a45dfa3) return true;
  if (buf.length >= 12 && buf.toString('ascii', 0, 4) === 'FORM' && buf.toString('ascii', 8, 12) === 'AIFF') {
    return true;
  }
  return false;
}

function proofExtension(contentType?: string, filename?: string): string {
  const mime = typeof contentType === 'string' ? contentType.split(';')[0].trim().toLowerCase() : '';
  if (Object.hasOwn(PROOF_MIME_EXTENSIONS, mime)) return PROOF_MIME_EXTENSIONS[mime];
  if (typeof filename === 'string' && filename.includes('.')) {
    const ext = filename.split('.').pop()?.trim().toLowerCase() ?? '';
    if (ext === 'pdf' || ext === 'png' || ext === 'jpg' || ext === 'jpeg' || ext === 'webp' || ext === 'txt') {
      return ext === 'jpeg' ? 'jpg' : ext;
    }
  }
  return 'bin';
}

async function assertSameOwner(userAddress: string, targetAddress: string): Promise<void> {
  if (typeof guard.checkUserOrPair === 'function') {
    await guard.checkUserOrPair(userAddress, targetAddress);
    return;
  }
  guard.checkUser(userAddress, targetAddress);
}

async function promoteStagedSample(scan: Scan): Promise<string> {
  const songId = scan.song_id;
  if (!songId) {
    throw Object.assign(new Error('Sample scan is not bound to a song'), { statusCode: 400 });
  }
  const stagingKey = `staging/samples/${scan.id}.wav`;
  const finalKey = `samples/${songId}/${scan.audio_hash}.wav`;
  const finalUrl = bucket.getR2Url('versions', finalKey);

  try {
    const staged = await r2.readFromR2('versions', stagingKey);
    const url = await r2.uploadToR2('versions', finalKey, staged.buffer, 'audio/wav');
    if (typeof bucket.deleteFromR2 === 'function') {
      void bucket.deleteFromR2('versions', stagingKey).catch((delErr) => {
        console.warn('[EditingRouter] Failed to delete staged sample after promotion:', stagingKey, delErr instanceof Error ? delErr.message : delErr);
      });
    }
    return url;
  } catch (err) {
    if (typeof bucket.hasR2Object === 'function') {
      const exists = await bucket.hasR2Object('versions', finalKey).catch((checkErr) => {
        console.warn('[EditingRouter] Failed to verify promoted sample existence:', finalKey, checkErr instanceof Error ? checkErr.message : checkErr);
        return false;
      });
      if (exists) return finalUrl;
    }
    throw err;
  }
}

const PAID_EDIT_ACTIONS: Record<string, string> = {
  '/edit': 'edit-edit',
  '/layer': 'edit-layer',
  '/extend': 'edit-extend',
  '/accompany': 'edit-accompany',
  '/remix': 'edit-remix',
  '/extract': 'edit-extract',
  '/apply': 'edit-apply',
};

const PAID_EDIT_SCHEMAS: Record<string, z.ZodTypeAny> = {
  'edit-edit': editSectionSchema,
  'edit-layer': layerSchema,
  'edit-extend': extendSchema,
  'edit-accompany': accompanySchema,
  'edit-remix': remixSchema,
  'edit-extract': extractAiSchema,
  'edit-apply': applySchema,
};

const resolveEditAction = (url: string, routeUrl?: string, body?: unknown): string | null => {
  const pathname = routeUrl || url.split('?')[0].replace(/\/+$/, '');
  const matched =
    (routeUrl && PAID_EDIT_ACTIONS[routeUrl]) ||
    Object.entries(PAID_EDIT_ACTIONS).find(([path]) => pathname.endsWith(path))?.[1] ||
    null;
  if (matched === 'edit-extract') {
    const raw = (body ?? {}) as Record<string, unknown>;
    if (typeof raw.trackName !== 'string' && typeof raw.stemType !== 'string') {
      return null;
    }
  }
  return matched;
};

export const editingRouter: FastifyPluginAsync = async (fastify) => {
  const streamState = stateStreams(fastify);
  const mediaCache = createMediaCache();
  const unsubscribeMediaCache =
    typeof onL1Invalidate === 'function'
      ? onL1Invalidate((keys) => {
          if (!keys) {
            mediaCache.publicVerdicts.clear();
            mediaCache.audioAuthz.clear();
            return;
          }
          for (const key of keys) {
            if (key.startsWith(PUBLIC_VERDICT_KEY_PREFIX)) {
              mediaCache.publicVerdicts.delete(key.slice(PUBLIC_VERDICT_KEY_PREFIX.length));
            }
          }
        })
      : null;
  if (unsubscribeMediaCache) {
    fastify.addHook('onClose', async () => {
      unsubscribeMediaCache();
    });
  }

  // 1. Auth, song access, published-song 409 check, and payment admission.
  //    T16: Strictly complete song authorization, published-song 409 check, and user match
  //    BEFORE initiating or awaiting durable payment admission.
  fastify.addHook('preHandler', async (request, reply) => {
    try {
      const isWipRoute =
        request.routeOptions?.url?.startsWith('/wip/') ||
        request.url.includes('/editing/wip/');
      const isAuthenticatedMediaRoute =
        request.routeOptions?.url === '/peaks' ||
        request.url.includes('/editing/peaks') ||
        request.routeOptions?.url?.startsWith('/audio/') ||
        request.url.includes('/editing/audio/');
      if (isWipRoute || isAuthenticatedMediaRoute) {
        return;
      }
      const params = request.params as Record<string, string>;
      const body = request.body as Record<string, unknown> | null;
      const query = request.query as Record<string, unknown>;
      const songId = params.songId ?? body?.songId ?? query.songId;
      const guardedReq = request as GuardedRequest;
      const routePath = (request.routeOptions?.url || request.url.split('?')[0]).replace(/\/+$/, '');
      const tail = `/${routePath.split('/').pop() || ''}`;
      const access = {
        allowRole: (request.method === 'GET' ? 'viewer' : 'editor') as 'viewer' | 'editor',
      };
      const isIsolateRoute = request.method === 'POST' && tail === '/isolate';

      if (body && typeof body === 'object' && !Array.isArray(body) && body.separatorModel !== undefined) {
        guard.readUser(request);
        assertSeparatorModelAvailable(body.separatorModel);
      }

      const action =
        request.method === 'POST'
          ? resolveEditAction(request.url, request.routeOptions?.url, request.body)
          : null;

      const buildEditPaymentConfig = () => {
        if (!action) return null;
        const isExtract = action === 'edit-extract' || (action === 'edit-apply' && body?.task === 'extract');
        if (isExtract) {
          const requestedTrack =
            typeof body?.trackName === 'string'
              ? body.trackName
              : typeof body?.stemType === 'string'
                ? body.stemType
                : undefined;
          const editStart =
            typeof body?.editStart === 'number' ? body.editStart : typeof body?.start === 'number' ? body.start : undefined;
          const editEnd =
            typeof body?.editEnd === 'number' ? body.editEnd : typeof body?.end === 'number' ? body.end : undefined;
          const rawSeparatorMode = typeof body?.separatorMode === 'string' ? body.separatorMode : undefined;
          const rawSeparatorModel = typeof body?.separatorModel === 'string' ? body.separatorModel : undefined;
          const separable = isSeparableExtractRequest({
            task: 'extract',
            trackName: requestedTrack,
            editStart,
            editEnd,
            separatorMode: rawSeparatorMode,
            separatorModel: rawSeparatorModel,
          });
          if (separable) {
            const { workerModel } = resolveSeparatorChoice(
              rawSeparatorMode as SeparatorMode | undefined,
              rawSeparatorModel as SeparatorModel | undefined,
              requestedTrack || 'all',
            );
            return priceExtract({
              separable: true,
              stemType: requestedTrack,
              separatorMode: rawSeparatorMode,
              separatorModel: workerModel,
            });
          }
          return priceExtract({
            separable: false,
            qualityTier: typeof body?.qualityTier === 'string' ? body.qualityTier : undefined,
            modelQuality: typeof body?.modelQuality === 'string' ? body.modelQuality : undefined,
            modelVariant: typeof body?.modelVariant === 'string' ? body.modelVariant : undefined,
            batchSize: typeof body?.batchSize === 'number' ? body.batchSize : undefined,
            variations: typeof body?.variations === 'number' ? body.variations : undefined,
            action: 'edit-extract',
          });
        }
        const isVoiceSwapRemix =
          (action === 'edit-remix' || (action === 'edit-apply' && body?.task === 'remix')) &&
          body?.remixMode === 'voice';
        if (isVoiceSwapRemix) {
          return priceVoiceSwap();
        }
        return priceEdit({
          qualityTier: typeof body?.qualityTier === 'string' ? body.qualityTier : undefined,
          modelQuality: typeof body?.modelQuality === 'string' ? body.modelQuality : undefined,
          modelVariant: typeof body?.modelVariant === 'string' ? body.modelVariant : undefined,
          batchSize: typeof body?.batchSize === 'number' ? body.batchSize : undefined,
          variations: typeof body?.variations === 'number' ? body.variations : undefined,
          action,
        });
      };

      const checkVoiceSwapReady = async (): Promise<boolean> => {
        if (!action) return true;
        const isVoiceSwapRemix =
          (action === 'edit-remix' || (action === 'edit-apply' && body?.task === 'remix')) &&
          body?.remixMode === 'voice';
        if (isVoiceSwapRemix && body?.voiceMode !== undefined && body.voiceMode !== 'trained') {
          const oneshotReady =
            typeof workerClient.isVoiceOneshotReady === 'function'
              ? await workerClient.isVoiceOneshotReady()
              : false;
          if (!oneshotReady) {
            return false;
          }
        }
        return true;
      };

      let authedUser: string | undefined;
      if (typeof songId === 'string' && songId) {
        const { userAddress, song } = await guard.readSong(request, songId, access);
        authedUser = userAddress;
        guardedReq.guardedSong = song;
        guardedReq.guardedSongId = songId;
        if (request.method !== 'GET' && isPublishedState(song)) {
          return reply.status(409).send({ error: 'Open an editable version before changing this song' });
        }
        const supplied = body?.userAddress ?? query.userAddress;
        if (typeof supplied === 'string') {
          await guard.checkUser(userAddress, supplied);
        }
        if (isIsolateRoute || action === 'edit-extract' || (action === 'edit-apply' && body?.task === 'extract')) {
          guardedReq.prefetchedStemsPromise = listStemsBySong(songId).catch((prefetchErr) => {
            request.log.warn({ err: prefetchErr, songId }, '[EditingRouter] Stems prefetch failed before cache check');
            return [];
          });
        } else if (runtime.dispatchWarmPrefetchEnabled && request.method === 'POST' && DISPATCH_WARM_ROUTES.has(tail)) {
          void listStemsBySong(songId).catch((warmErr) => {
            request.log.warn({ err: warmErr, songId }, '[EditingRouter] Non-fatal stems prefetch failed');
          });
        }
      } else if (params.id) {
        const { userAddress, song } = await guard.readTake(request, params.id, undefined, access);
        authedUser = userAddress;
        if (request.method !== 'GET' && isPublishedState(song)) {
          return reply.status(409).send({ error: 'Open an editable version before changing this song' });
        }
      } else if (params.stemId) {
        const { userAddress, song } = await guard.readStem(request, params.stemId, access);
        authedUser = userAddress;
        if (request.method !== 'GET' && isPublishedState(song)) {
          return reply.status(409).send({ error: 'Open an editable version before changing this song' });
        }
      } else {
        authedUser = guard.readUser(request);
      }

      if (action && !guardedReq.paymentPreparedInGuard) {
        if (authedUser && request.body && typeof request.body === 'object' && !Array.isArray(request.body) && !(request.body as any).userAddress) {
          (request.body as any).userAddress = authedUser;
        }
        assertNoRawVoiceOverrides(request.body);
        const schemaForAction = PAID_EDIT_SCHEMAS[action];
        if (schemaForAction) {
          const parsedBody = schemaForAction.safeParse(request.body);
          if (!parsedBody.success) {
            return reply.status(400).send({ error: parsedBody.error.issues[0]?.message || 'Invalid edit request' });
          }
          const data = parsedBody.data as Record<string, unknown>;
          validatePaidEditParams(action, data);
          const resolvedTask = action === 'edit-apply' ? data.task : action === 'edit-extract' ? 'extract' : undefined;
          if (resolvedTask === 'extract' && typeof data.songId === 'string') {
            const requestedTrack =
              typeof data.trackName === 'string'
                ? data.trackName
                : typeof data.stemType === 'string'
                  ? data.stemType
                  : undefined;
            const editStart =
              typeof data.editStart === 'number' ? data.editStart : typeof data.start === 'number' ? data.start : undefined;
            const editEnd =
              typeof data.editEnd === 'number' ? data.editEnd : typeof data.end === 'number' ? data.end : undefined;
            if (
              isSeparableExtractRequest({
                task: 'extract',
                trackName: requestedTrack,
                editStart,
                editEnd,
                separatorMode: typeof data.separatorMode === 'string' ? data.separatorMode : undefined,
                separatorModel: typeof data.separatorModel === 'string' ? data.separatorModel : undefined,
              })
            ) {
              const prefetchedStems = guardedReq.prefetchedStemsPromise ? await guardedReq.prefetchedStemsPromise : undefined;
              const requestedStem = (requestedTrack || 'all').trim();
              const cachedStems = await findCachedSeparatedStems(data.songId, requestedStem || 'all', {
                srcAudioUrl: typeof data.srcAudioUrl === 'string' ? data.srcAudioUrl : undefined,
                songUrl: guardedReq.guardedSong?.url,
                separatorMode: typeof data.separatorMode === 'string' ? data.separatorMode : undefined,
                separatorModel: typeof data.separatorModel === 'string' ? data.separatorModel : undefined,
                prefetchedStems,
              });
              if (cachedStems) {
                (request as any).cachedExtractStems = cachedStems;
                return;
              }
              await assertSeparatorModeReady({
                stemType: requestedStem,
                trackName: requestedTrack,
                separatorMode: typeof data.separatorMode === 'string' ? data.separatorMode : undefined,
                separatorModel: typeof data.separatorModel === 'string' ? data.separatorModel : undefined,
              });
            } else if (requestedTrack) {
              const cachedExtract = await findCachedExtractedTrack(data.songId, {
                trackName: requestedTrack,
                srcAudioUrl: typeof data.srcAudioUrl === 'string' ? data.srcAudioUrl : undefined,
                songUrl: guardedReq.guardedSong?.url,
                modelQuality: typeof data.modelQuality === 'string' ? data.modelQuality : undefined,
                modelVariant: typeof data.modelVariant === 'string' ? data.modelVariant : undefined,
                qualityTier: typeof data.qualityTier === 'string' ? data.qualityTier : undefined,
                editStart,
                editEnd,
              });
              if (cachedExtract) {
                (request as any).cachedExtractResult = cachedExtract;
                return;
              }
            }
          }
        }
        if (!(await checkVoiceSwapReady())) {
          return reply.status(409).send({ error: 'Voice swap requires a trained voice profile' });
        }
        const config = buildEditPaymentConfig()!;
        const handler = requireSessionPayment(config, { overlap: true });
        await handler(request, reply);
        if (reply.sent) return;
        guardedReq.paymentPreparedInGuard = true;
      }
    } catch (error: any) {
      await abortPreparedPayment(request, error?.message || 'Editing preHandler error');
      if (reply.sent) return reply;
      if ((error?.statusCode ?? 500) >= 500) request.log.error(error);
      return reply.status(error.statusCode ?? 500).send({
        error: sanitizeClientError(error, 'Request failed. Please try again.'),
      });
    }
  });

  const finalizeOrBindEditPayment = async (
    request: FastifyRequest,
    reply: FastifyReply,
    res: any,
    params: { songId: string; stemId?: string; userAddress?: string; task: Edit['task'] },
  ): Promise<void> => {
    if (res?.cached) {
      schedulePostCloseSettlement(request, reply, false, { reason: 'Cached stems reused' });
      return;
    }
    if (res?.taskId && res?.status !== 'ready' && res?.status !== 'error') {
      await bindTaskPayment(
        request,
        {
          kind: 'edit',
          taskId: res.taskId,
          params,
        },
        reply,
      );
      return;
    }
    schedulePostCloseSettlement(
      request,
      reply,
      res?.status === 'ready',
      res?.status === 'error' ? { reason: typeof res?.error === 'string' ? res.error : 'Edit task failed' } : undefined,
    );
  };

  const overlapEditPrep = async (
    request: FastifyRequest,
    params: { songId?: string; srcAudioUrl?: string; extraTakeIds?: string[] },
  ): Promise<void> => {
    const hasPendingPayment = Boolean((request as any).sessionPaymentPending || (request as any).creditBilling?.reservePromise);
    if (!hasPendingPayment || !params.songId) return;
    const guardedReq = request as GuardedRequest;
    const song = guardedReq.guardedSongId === params.songId ? guardedReq.guardedSong : undefined;
    try {
      const prefetchedStems = guardedReq.prefetchedStemsPromise ? await guardedReq.prefetchedStemsPromise : undefined;
      await primeEditDispatchPrep({
        songId: params.songId,
        song,
        srcAudioUrl: params.srcAudioUrl,
        prefetchedStems,
        extraTakeIds: params.extraTakeIds,
      });
    } catch (prepErr: any) {
      request.log.warn({ err: prepErr, songId: params.songId }, '[EditingRouter] Concurrent read-only prep deferred to post-payment dispatch');
    }
  };

  const registerEditRoute = <S extends z.ZodTypeAny>(
    path: string,
    task: Edit['task'],
    schema: S,
    fallbackError: string,
    build: (parsed: z.infer<S>) => Edit,
  ) => {
    fastify.post(path, async (request, reply) => {
      try {
        assertNoRawVoiceOverrides(request.body);
        const parsed = schema.parse(request.body) as z.infer<S>;
        const edit = build(parsed);
        deferPayment(request);
        await overlapEditPrep(request, {
          songId: edit.songId,
          srcAudioUrl: edit.srcAudioUrl,
          extraTakeIds: [
            ...(edit.sourceTakeId ? [edit.sourceTakeId] : []),
            ...(edit.composition?.overlayTakeIds ?? []),
          ],
        });
        await ensurePaymentPrepared(request, reply);
        const res = await service.dispatchEditTask(edit);
        await finalizeOrBindEditPayment(request, reply, res, {
          songId: edit.songId,
          stemId: edit.stemId,
          userAddress: edit.userAddress,
          task,
        });
        return reply.status(202).send(res);
      } catch (err: any) {
        if (err instanceof PaymentError) {
          applyExposedHeaders(reply, err.headers);
          return reply.status(err.statusCode).send(err.body);
        }
        await abortPreparedPayment(request, err?.message || fallbackError);
        request.log.error(err);
        return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
          error: sanitizeClientError(err, fallbackError),
        });
      }
    });
  };

  fastify.post('/source', async (request, reply) => {
    try {
      const { songId, purpose } = z
        .object({
          songId: z.string().min(1),
          purpose: z.enum(['check', 'render']).optional(),
        })
        .parse(request.query);
      const file = await request.file();
      if (!file) return reply.code(400).send({ error: 'Reference audio is required' });
      const rawAudio = await file.toBuffer();
      const uploadedFlac = isFlacMagic(rawAudio);
      let audio: Buffer;
      if (isWavMagic(rawAudio)) {
        readWave(rawAudio);
        audio = rawAudio;
      } else if (uploadedFlac) {
        audio = await decodeWave(rawAudio);
        readWave(audio);
      } else {
        return reply.code(400).send({ error: 'Reference audio must be WAV or FLAC' });
      }

      if (purpose === 'check') {
        const url = await r2.uploadToR2('versions', `checks-staging/${songId}/${randomUUID()}.wav`, audio, 'audio/wav');
        return reply.code(201).send({ url });
      }

      const verifyEnabled = isVerifyConfigured();
      if (verifyEnabled) {
        const watermarkFilename = uploadedFlac ? 'source.wav' : file.filename || 'source.wav';
        const watermark = await detectWatermark(audio, watermarkFilename);
        if (watermark.detected) {
          const url = await r2.stageToR2('versions', `sources/${songId}/${randomUUID()}.wav`, audio, 'audio/wav');
          return reply.code(200).send({ url });
        }
      }

      if (verifyEnabled || isChecksConfigured()) {
        const userAddress = guard.readUser(request);
        let started: { scan: Scan; cached: boolean };
        try {
          started = await startSampleScan({
            kind: 'sample',
            creator: userAddress,
            songId,
            buffer: rawAudio,
            filename: file.filename || (uploadedFlac ? 'source.flac' : 'source.wav'),
            contentType: file.mimetype || (uploadedFlac ? 'audio/flac' : 'audio/wav'),
          });
        } catch (scanErr: any) {
          if (scanErr?.statusCode === 502 || scanErr?.statusCode === 503) {
            return reply.code(503).send({ error: 'Audio verification timed out. Please try again.' });
          }
          throw scanErr;
        }

        let finalScan: Scan | null = started.scan;
        if (finalScan.status === 'pending' || finalScan.status === 'processing') {
          finalScan = await waitForSampleScan(finalScan.id, 25_000);
        }

        if (!finalScan || finalScan.status !== 'ready') {
          return reply.code(503).send({ error: 'Audio verification timed out. Please try again.' });
        }
        if (finalScan.risk === 'clear' || finalScan.risk === 'exempt') {
          const url = await r2.stageToR2('versions', `sources/${songId}/${randomUUID()}.wav`, audio, 'audio/wav');
          return reply.code(200).send({ url, scan: finalScan, cached: started.cached });
        }
        if (finalScan.risk === 'match' || finalScan.risk === 'caution') {
          return reply.code(422).send({
            error: 'Audio contains copyrighted material and cannot be saved.',
            scan: finalScan,
          });
        }
        return reply.code(503).send({ error: 'Audio verification timed out. Please try again.' });
      }

      const url = await r2.stageToR2('versions', `sources/${songId}/${randomUUID()}.wav`, audio, 'audio/wav');
      return reply.code(201).send({ url });
    } catch (error: any) {
      request.log.error(error);
      const status =
        error.code === 'FST_REQ_FILE_TOO_LARGE'
          ? 413
          : error instanceof z.ZodError ||
              (typeof error.message === 'string' &&
                (error.message.includes('WAV') ||
                  error.message.includes('FLAC') ||
                  error.message.includes('Audio decoding failed')))
            ? 400
            : error.statusCode ?? 500;
      const message = sanitizeClientError(error, 'Could not save reference audio');
      return reply.code(status).send({ error: message });
    }
  });

  fastify.post('/sample', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.query);
      const { userAddress } = await guard.readSong(request, songId, { allowRole: 'editor' });
      const file = await request.file();
      if (!file) return reply.code(400).send({ error: 'Sample audio is required' });
      const rawAudio = await file.toBuffer();
      if (!rawAudio.length || !isSupportedSampleMagic(rawAudio)) {
        return reply.code(400).send({ error: 'Sample must be a valid audio file' });
      }
      if (isWavMagic(rawAudio)) {
        readWave(rawAudio);
      }

      const audioHash = createHash('sha256').update(rawAudio).digest('hex');
      const filename = file.filename || 'sample.wav';
      const contentType = file.mimetype || 'audio/wav';
      const { scan, cached } = await startSampleScan({
        kind: 'sample',
        creator: userAddress,
        songId,
        buffer: rawAudio,
        filename,
        contentType,
      });

      if (scan.status === 'ready' && (scan.risk === 'clear' || scan.risk === 'exempt')) {
        const wavBuffer = isWavMagic(rawAudio) ? rawAudio : await decodeWave(rawAudio);
        const url = await r2.uploadToR2('versions', `samples/${songId}/${audioHash}.wav`, wavBuffer, 'audio/wav');
        return reply.code(201).send({
          url,
          scanId: scan.id,
          scan,
          cached,
          exempt: scan.risk === 'exempt',
          aiAllowed: scan.ai_allowed,
        });
      }

      if (scan.status === 'ready' && (scan.risk === 'match' || scan.risk === 'caution')) {
        const wavBuffer = isWavMagic(rawAudio) ? rawAudio : await decodeWave(rawAudio);
        await r2.uploadToR2('versions', `staging/samples/${scan.id}.wav`, wavBuffer, 'audio/wav');
        return reply.code(200).send({
          scanId: scan.id,
          scan,
          cached,
          aiAllowed: false,
        });
      }

      if (scan.status === 'pending' || scan.status === 'processing') {
        const wavBuffer = isWavMagic(rawAudio) ? rawAudio : await decodeWave(rawAudio);
        await r2.uploadToR2('versions', `staging/samples/${scan.id}.wav`, wavBuffer, 'audio/wav');
        return reply.code(202).send({
          scanId: scan.id,
          scan,
          cached: false,
        });
      }

      return reply.code(502).send({
        error: sanitizeTaskError(scan.error, 'Sample verification failed'),
        scanId: scan.id,
        scan,
      });
    } catch (error: any) {
      request.log.error(error);
      const status =
        error.code === 'FST_REQ_FILE_TOO_LARGE'
          ? 413
          : error instanceof z.ZodError || (typeof error.message === 'string' && error.message.includes('WAV'))
            ? 400
            : error.statusCode ?? 500;
      return reply.code(status).send({
        error: sanitizeClientError(error, 'Could not process sample audio'),
        ...(error?.scan ? { scan: error.scan, scanId: error.scan.id } : {}),
      });
    }
  });

  fastify.get<{ Params: { scanId: string } }>('/sample/events/:scanId', async (request, reply) => {
    try {
      const { scanId } = z.object({ scanId: z.string().min(1).max(128) }).parse(request.params);
      const userAddress = guard.readUser(request);
      const initial = await getSampleScanStatus(scanId);
      if (!initial) return reply.status(404).send({ error: 'Sample scan not found' });
      await assertSameOwner(userAddress, initial.creator);
      if (!initial.song_id) {
        return reply.status(400).send({ error: 'Sample scan is missing song context' });
      }
      const { song: initialSong } = await guard.readSong(request, initial.song_id, { allowRole: 'editor' });
      if (isPublishedState(initialSong)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }

      return streamState(request, reply, {
        read: async () => {
          let current = await getSampleScanStatus(scanId);
          if (!current) throw Object.assign(new Error('Sample scan not found'), { statusCode: 404 });
          await assertSameOwner(userAddress, current.creator);

          if (current.status === 'pending' || current.status === 'processing') {
            const createdMs =
              current.created_at instanceof Date
                ? current.created_at.getTime()
                : Date.parse(String(current.created_at));
            if (Number.isFinite(createdMs) && Date.now() - createdMs >= 4000) {
              current =
                (await reconcileSampleScan(scanId).catch((reconcileErr) => {
                  request.log.warn({ err: reconcileErr, scanId }, '[EditingRouter] Sample scan reconciliation failed');
                  return null;
                })) ?? current;
            }
          }

          if (current.status === 'ready') {
            if (current.risk === 'clear' || current.risk === 'exempt') {
              const url = await promoteStagedSample(current);
              return {
                type: 'complete' as const,
                scan: current,
                url,
                aiAllowed: current.ai_allowed,
              };
            }
            return {
              type: 'complete' as const,
              scan: current,
              aiAllowed: false,
            };
          }

          if (current.status === 'error') {
            if (typeof bucket.deleteFromR2 === 'function') {
              void bucket.deleteFromR2('versions', `staging/samples/${current.id}.wav`).catch((delErr) => {
                request.log.warn({ err: delErr, scanId: current.id }, '[EditingRouter] Failed to delete failed sample staging object');
              });
            }
            return {
              type: 'error' as const,
              scan: current,
              error: sanitizeTaskError(current.error, 'Sample verification failed'),
            };
          }

          return {
            type: 'status' as const,
            scan: current,
          };
        },
        terminal: (event) => event.scan.status === 'ready' || event.scan.status === 'error',
        subscribe: (message, error) => subscribeScan(scanId, message, error),
        intervalMs: 5000,
      });
    } catch (error: any) {
      if ((error?.statusCode ?? 500) >= 500) request.log.error(error);
      return reply.status(error instanceof z.ZodError ? 400 : error.statusCode ?? 500).send({
        error: sanitizeClientError(error, 'Failed to stream sample verification'),
      });
    }
  });

  fastify.post<{ Params: { scanId: string } }>('/sample/:scanId/license', async (request, reply) => {
    try {
      const { scanId } = z.object({ scanId: z.string().min(1).max(128) }).parse(request.params);
      const userAddress = guard.readUser(request);
      const scan = await getSampleScanStatus(scanId);
      if (!scan) return reply.status(404).send({ error: 'Sample scan not found' });
      await assertSameOwner(userAddress, scan.creator);

      if (scan.status !== 'ready') {
        return reply.status(409).send({ error: 'Sample scan must finish before attaching a license' });
      }

      let proofBuffer: Buffer | null = null;
      let proofFilename = 'license.pdf';
      let proofContentType = 'application/octet-stream';
      let sourceRaw = '';
      let addressRaw = '';
      let signatureRaw = '';
      let messageRaw = '';
      let songIdOverride = '';

      if (typeof (request as any).isMultipart === 'function' && (request as any).isMultipart()) {
        for await (const part of request.parts()) {
          if (part.type === 'file') {
            if (part.fieldname === 'file' || part.fieldname === 'proof') {
              proofBuffer = await part.toBuffer();
              proofFilename = part.filename || proofFilename;
              proofContentType = part.mimetype || proofContentType;
            } else {
              await part.toBuffer();
            }
          } else {
            const val = typeof part.value === 'string' ? part.value : String(part.value ?? '');
            if (part.fieldname === 'source') sourceRaw = val;
            else if (part.fieldname === 'address') addressRaw = val;
            else if (part.fieldname === 'signature') signatureRaw = val;
            else if (part.fieldname === 'message') messageRaw = val;
            else if (part.fieldname === 'songId') songIdOverride = val;
          }
        }
      } else {
        const body = z
          .object({
            source: licenseSourceSchema,
            address: z.string().trim().min(1),
            signature: z.string().trim().min(1),
            message: z.string().trim().min(1),
            proofBase64: z.string().min(1).optional(),
            fileBase64: z.string().min(1).optional(),
            filename: z.string().min(1).max(256).optional(),
            contentType: z.string().min(1).max(128).optional(),
            songId: z.string().min(1).optional(),
          })
          .parse(request.body ?? {});
        const encoded = body.proofBase64 ?? body.fileBase64;
        if (encoded) proofBuffer = Buffer.from(encoded, 'base64');
        proofFilename = body.filename || proofFilename;
        proofContentType = body.contentType || proofContentType;
        sourceRaw = body.source;
        addressRaw = body.address;
        signatureRaw = body.signature;
        messageRaw = body.message;
        songIdOverride = body.songId || '';
      }

      if (!proofBuffer || proofBuffer.length === 0) {
        return reply.status(400).send({ error: 'Clearance proof file is required' });
      }
      if (proofBuffer.length > MAX_PROOF_BYTES) {
        return reply.status(413).send({ error: 'Clearance proof file exceeds size limit' });
      }

      const source: LicenseSource = licenseSourceSchema.parse(sourceRaw.trim());
      const address = z.string().trim().min(1).parse(addressRaw);
      const signature = z.string().trim().min(1).parse(signatureRaw);
      const message = z.string().trim().min(1).parse(messageRaw);
      const targetSongId = scan.song_id;
      if (!targetSongId) {
        return reply.status(400).send({ error: 'Sample scan is missing song context' });
      }
      if (songIdOverride.trim() && songIdOverride.trim() !== targetSongId) {
        return reply.status(403).send({ error: 'Sample scan does not belong to the requested song' });
      }

      const { song } = await guard.readSong(request, targetSongId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }

      await assertSameOwner(userAddress, address);

      if (!message.includes(scan.id) || !message.includes(scan.audio_hash)) {
        return reply.status(400).send({
          error: 'Signed clearance message must bind the sample scan identifier and audio hash',
        });
      }

      await verifyWalletSignature({
        address,
        message,
        signature,
      });

      const ext = proofExtension(proofContentType, proofFilename);
      const proofKey = `licenses/${scan.id}/${randomUUID()}.${ext}`;
      const licenseProofUrl = await r2.uploadToR2('versions', proofKey, proofBuffer, proofContentType);

      const updated = await attachScanLicense(scan.id, {
        licenseProofUrl,
        licenseSource: source,
        aiAllowed: false,
      });
      if (!updated) {
        return reply.status(404).send({ error: 'Sample scan not found' });
      }

      const url = await promoteStagedSample(updated);
      return reply.status(201).send({
        url,
        scan: updated,
        aiAllowed: false,
      });
    } catch (error: any) {
      request.log.error(error);
      const status =
        error.code === 'FST_REQ_FILE_TOO_LARGE'
          ? 413
          : error instanceof z.ZodError
            ? 400
            : error.statusCode ?? 500;
      return reply.status(status).send({
        error: sanitizeClientError(error, 'Could not verify sample license'),
      });
    }
  });

  fastify.post('/slice', async (request, reply) => {
    try {
      const params = sliceSchema.parse(request.body);
      const guardedReq = request as GuardedRequest;
      const prefetchedSong = guardedReq.guardedSongId === params.songId ? guardedReq.guardedSong : undefined;
      return reply.code(201).send(
        await service.extractSection({
          ...params,
          userAddress: guard.readUser(request),
          ...(prefetchedSong ? { prefetchedSong } : {}),
        }),
      );
    } catch (error: any) {
      const status = error instanceof z.ZodError ? 400 : error.statusCode ?? 400;
      if (status >= 500) request.log.error(error);
      return reply.code(status).send({ error: sanitizeClientError(error, 'Failed to extract audio section') });
    }
  });

  // Flow 4a: Sample-to-Voice from an Editor vocal selection (0 CR instant; 5 CR trained on voice_eligible songs; Phase 1 KYC for uploads/recordings)
  fastify.post(
    '/voice',
    {
      preHandler: [
        async (request, reply) => {
          try {
            const parsed = editorVoiceSchema.parse(request.body);
            const userAddress = guard.readUser(request);
            const guardedReq = request as GuardedRequest;
            const song =
              guardedReq.guardedSongId === parsed.songId && guardedReq.guardedSong
                ? guardedReq.guardedSong
                : (await guard.readSong(request, parsed.songId, { allowRole: 'editor' })).song;
            if (!song) {
              return reply.code(404).send({ error: 'Song not found' });
            }

            const [stems, takes] = await Promise.all([
              listStemsBySong(song.id),
              listTakesBySong(song.id),
            ]);
            const requestedStemId = parsed.trackId ?? parsed.stemId;
            const master = stems.find((s) => s.name.toLowerCase() === 'master');
            const targetStem = requestedStemId ? stems.find((s) => s.id === requestedStemId) : master;
            if (requestedStemId && !targetStem) {
              return reply.code(409).send({ error: 'Track does not belong to the song' });
            }
            const sourceTake =
              (parsed.sourceTakeId ? takes.find((t) => t.id === parsed.sourceTakeId) : undefined) ??
              takes.find((t) => t.is_active && t.stem_id === (targetStem?.id ?? null));
            const rawSourceUrl = parsed.srcAudioUrl ?? sourceTake?.url ?? targetStem?.url ?? song.url;
            if (!rawSourceUrl) {
              return reply.code(400).send({ error: 'Track audio is unavailable' });
            }
            const knownUrls = new Set<string>(
              [song.url, ...stems.map((s) => s.url), ...takes.map((t) => t.url)]
                .filter((u): u is string => typeof u === 'string' && u.length > 0)
                .map(canonicalUrl),
            );
            const sourceUrl = await assertSongAudioAllowed({
              rawUrl: rawSourceUrl,
              songId: song.id,
              knownUrls,
              purpose: 'mix',
            });

            const ownedSource = (() => {
              try {
                return parseOwnedAudioUrl(sourceUrl, song.id);
              } catch (parseErr) {
                request.log.warn({ err: parseErr, songId: song.id }, '[EditingRouter] Source audio is not an owned sample URL');
                return null;
              }
            })();
            const sourceIsExternalSample = Boolean(ownedSource?.sampleHash || ownedSource?.chunkHash);
            const { voiceService } = await import('../voice/service.js');
            const eligibility = await voiceService.isSongVoiceEligible(parsed.songId, userAddress, song);
            const eligible = eligibility.eligible && !sourceIsExternalSample;
            const reason = sourceIsExternalSample
              ? 'Uploaded or recorded samples require ownership verification'
              : eligibility.reason;

            const isAlreadyVocalStem =
              Boolean(targetStem) &&
              (targetStem!.name.toLowerCase() === 'vocals' || targetStem!.name.toLowerCase() === 'lead');

            (request as any).editorVoiceContext = {
              parsed,
              song,
              targetStem,
              sourceUrl,
              eligible,
              isAlreadyVocalStem,
              reason,
            };

            if (eligible) {
              const voicePrice = priceVoiceCapture({ mode: parsed.mode, isAlreadyVocalStem });
              if (voicePrice) {
                const pay = requireSessionPayment(voicePrice, { overlap: true });
                await pay(request, reply);
                if (reply.sent) return;
              }
            }
          } catch (error: any) {
            const status = error instanceof z.ZodError ? 400 : error.statusCode ?? 400;
            if (status >= 500) request.log.error(error);
            return reply
              .code(status)
              .send({ error: sanitizeClientError(error, 'Invalid voice selection request') });
          }
        },
      ],
    },
    async (request, reply) => {
      let vocalBuffer: Buffer | undefined;
      try {
        const ctx = (request as any).editorVoiceContext as {
          parsed: z.infer<typeof editorVoiceSchema>;
          song: NonNullable<GuardedRequest['guardedSong']>;
          targetStem: Awaited<ReturnType<typeof listStemsBySong>>[number] | undefined;
          sourceUrl: string;
          eligible: boolean;
          isAlreadyVocalStem: boolean;
          reason?: string;
        };
        const { parsed, song, targetStem, sourceUrl, eligible, isAlreadyVocalStem, reason } = ctx;
        const userAddress = guard.readUser(request);

        if (!eligible && !parsed.originMode) {
          return reply.code(200).send({
            requiresVerification: true,
            reason:
              reason || 'Ownership verification is required for uploaded or recorded audio',
            songId: parsed.songId,
            trackId: targetStem?.id ?? null,
            startSec: parsed.startSec,
            endSec: parsed.endSec,
          });
        }

        // Overlap read-only R2 audio fetch + WAV decode + slice with in-flight billing prepare
        // strictly BEFORE payment admission and any R2 upload or paid worker call.
        const loaded = await r2.readAudio(sourceUrl);
        const decoded = await decodeWave(loaded.buffer);
        const sliced = sliceWave(decoded, { start: parsed.startSec, end: parsed.endSec });

        if (eligible) {
          await ensurePaymentPrepared(request, reply);
        }

        if (!eligible) {
          vocalBuffer = sliced;
          const { stageVerificationFromBuffer } = await import('../voice/verify.js');
          const staged = await stageVerificationFromBuffer({
            userAddress,
            buffer: vocalBuffer,
            filename: `${parsed.name.replace(/[^a-z0-9_-]+/gi, '_') || 'voice'}.wav`,
            mimeType: 'audio/wav',
            mode: parsed.originMode!,
            name: parsed.name,
            biometricConsent: parsed.biometricConsent,
          });
          return reply.code(staged.statusCode).send({
            requiresVerification: true,
            ...staged.payload,
          });
        }

        let detectedMedianF0Hz: number | undefined;
        let detectedF0IqrSt: number | undefined;
        if (isAlreadyVocalStem) {
          vocalBuffer = sliced;
        } else {
          const tempKey = `staging/voices/slice-${randomUUID()}.wav`;
          const tempUrl = await r2.uploadToR2('versions', tempKey, sliced, 'audio/wav');
          try {
            const cleaned = await workerClient.voiceClean({
              src_audio_path: tempUrl,
              isolate_lead: true,
              denoise: false,
              wait: true,
            });
            if (typeof cleaned.metas?.median_f0_hz === 'number' && Number.isFinite(cleaned.metas.median_f0_hz)) {
              detectedMedianF0Hz = cleaned.metas.median_f0_hz;
            }
            if (typeof cleaned.metas?.f0_iqr_st === 'number' && Number.isFinite(cleaned.metas.f0_iqr_st)) {
              detectedF0IqrSt = cleaned.metas.f0_iqr_st;
            }
            vocalBuffer = (await r2.readAudio(cleaned.audio_url, 'audio/wav')).buffer;
          } finally {
            await bucket.deleteFromR2('versions', tempKey).catch((delErr) => {
              request.log.warn({ err: delErr, tempKey }, '[EditingRouter] Failed to delete temporary voice slice');
              return false;
            });
          }
        }

        const { voiceService } = await import('../voice/service.js');
        const voice = await voiceService.createVoiceFromSongSlice({
          songId: song.id,
          creator: userAddress,
          name: parsed.name,
          audioBuffer: vocalBuffer,
          metadata: {
            source_track_id: targetStem?.id ?? null,
            start_sec: parsed.startSec,
            end_sec: parsed.endSec,
            ...(detectedMedianF0Hz !== undefined ? { median_f0_hz: detectedMedianF0Hz } : {}),
            ...(detectedF0IqrSt !== undefined ? { f0_iqr_st: detectedF0IqrSt } : {}),
          },
        });
        if (parsed.mode === 'trained') {
          deferPayment(request);
          const started = await voiceService.startTraining(voice.id, userAddress);
          await bindTaskPayment(request, { kind: 'voice', taskId: started.jobId }, reply);
          return reply.code(202).send({
            success: true,
            requiresVerification: false,
            voice: started.voice,
            jobId: started.jobId,
            executionName: started.executionName,
          });
        }
        if (!isAlreadyVocalStem) {
          schedulePostCloseSettlement(request, reply, true);
        }
        return reply.code(201).send({
          success: true,
          requiresVerification: false,
          voice,
        });
      } catch (error: any) {
        if (error instanceof PaymentError) {
          applyExposedHeaders(reply, error.headers);
          return reply.code(error.statusCode).send(error.body);
        }
        await abortPreparedPayment(request, error?.message || 'Could not sample voice from track');
        request.log.error(error);
        return reply
          .code(error instanceof z.ZodError ? 400 : error.statusCode ?? 500)
          .send({ error: sanitizeClientError(error, 'Could not sample voice from track') });
      } finally {
        if (vocalBuffer) vocalBuffer.fill(0);
      }
    },
  );

  fastify.post('/extract', { config: { rateLimit: { max: 40, timeWindow: '1 minute' } } }, async (request, reply) => {
    try {
      assertNoRawVoiceOverrides(request.body);
      const raw = (request.body ?? {}) as Record<string, unknown>;
      if (typeof raw.trackName === 'string' || typeof raw.stemType === 'string') {
        const p = extractAiSchema.parse(request.body);
        const cachedStems = (request as any).cachedExtractStems;
        if (cachedStems) {
          return reply.status(202).send({
            status: 'ready',
            cached: true,
            songId: p.songId,
            task: 'extract',
            stems: cachedStems,
          });
        }
        const cachedExtract = (request as any).cachedExtractResult;
        if (cachedExtract) {
          return reply.status(202).send({
            status: 'ready',
            cached: true,
            songId: p.songId,
            task: 'extract',
            ...cachedExtract,
          });
        }
        deferPayment(request);
        await overlapEditPrep(request, { songId: p.songId, srcAudioUrl: p.srcAudioUrl });
        await ensurePaymentPrepared(request, reply);
        const resolvedExtractQuality =
          p.modelQuality ?? p.modelVariant ?? (p.qualityTier === 'master' ? 'sft' : 'base');
        const res = await service.dispatchEditTask({
          ...p,
          task: 'extract',
          trackName: (p.trackName || p.stemType || 'vocals').trim(),
          modelQuality: resolvedExtractQuality,
          editStart: p.editStart ?? p.start,
          editEnd: p.editEnd ?? p.end,
        });
        await finalizeOrBindEditPayment(request, reply, res, {
          songId: p.songId,
          stemId: p.stemId,
          userAddress: p.userAddress,
          task: 'extract',
        });
        return reply.status(202).send(res);
      }
      const params = sliceSchema.parse(request.body);
      const guardedReq = request as GuardedRequest;
      const prefetchedSong = guardedReq.guardedSongId === params.songId ? guardedReq.guardedSong : undefined;
      return reply.code(201).send(
        await service.extractSection({
          ...params,
          userAddress: guard.readUser(request),
          ...(prefetchedSong ? { prefetchedSong } : {}),
        }),
      );
    } catch (error: any) {
      if (error instanceof PaymentError) {
        applyExposedHeaders(reply, error.headers);
        return reply.code(error.statusCode).send(error.body);
      }
      await abortPreparedPayment(request, error?.message || 'Extract failed');
      const status = error instanceof z.ZodError ? 400 : error.statusCode ?? 400;
      if (status >= 500) request.log.error(error);
      return reply.code(status).send({ error: sanitizeClientError(error, 'Extract failed') });
    }
  });

  registerEditRoute('/edit', 'edit', editSectionSchema, 'Edit failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'edit',
    editStart: start,
    editEnd: end,
  }));

  registerEditRoute('/layer', 'lego', layerSchema, 'Layer failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'lego',
    editStart: rest.editStart ?? start,
    editEnd: rest.editEnd ?? end,
  }));

  const handleCommit = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const rawBody = (request.body ?? {}) as Record<string, unknown>;
      const branchId = typeof rawBody.branchId === 'string' && rawBody.branchId.trim() ? rawBody.branchId.trim() : undefined;
      const { snapshot, ...p } = commitSchema.parse(request.body);
      const res = await service.createCommitSnapshot({ ...p, timelineSnapshot: p.timelineSnapshot ?? snapshot });
      await deleteWipState(p.songId, branchId).catch((wipErr) => {
        request.log.warn({ err: wipErr, songId: p.songId, branchId }, '[EditingRouter] Failed to clear WIP state after commit');
      });
      return reply.status(201).send(res);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to create commit'),
      });
    }
  };
  fastify.post('/commits', handleCommit);

  fastify.get('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { branchId } = branchQuerySchema.parse(request.query ?? {});
      await guard.readSong(request, songId, { allowRole: 'viewer' });
      const wip = await getWipState(songId, branchId);
      return reply.send({ wip, ttlSeconds: WIP_TTL_SECONDS });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to load WIP state'),
      });
    }
  });

  fastify.put('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { branchId: queryBranchId } = branchQuerySchema.parse(request.query ?? {});
      const { song } = await guard.readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const rawBody = (request.body ?? {}) as Record<string, any>;
      const candidate = rawBody.wip && typeof rawBody.wip === 'object' ? rawBody.wip : rawBody;
      const payload = wipPayloadSchema.parse(candidate);
      const bodyBranchId = typeof rawBody.branchId === 'string' && rawBody.branchId.trim() ? rawBody.branchId.trim() : undefined;
      const branchId = queryBranchId ?? bodyBranchId ?? payload.branchId;
      const wip = await setWipState(songId, branchId ? { ...payload, branchId } : payload, branchId);
      return reply.send({ success: true, wip, ttlSeconds: WIP_TTL_SECONDS });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to save WIP state'),
      });
    }
  });

  fastify.delete('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { branchId } = branchQuerySchema.parse(request.query ?? {});
      const { song } = await guard.readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const cleared = await deleteWipState(songId, branchId);
      return reply.send({ success: true, cleared });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to clear WIP state'),
      });
    }
  });

  const PUBLIC_PEAK_BINS = new Set([64, 128, 256, 512, 1024, 2048]);
  const MAX_CONCURRENT_UNCACHED_PEAKS = 16;
  let activeUncachedPeaks = 0;
  const inFlightPeaks = new Map<string, Promise<{ mins: number[]; maxs: number[]; duration: number }>>();

  fastify.get('/peaks', async (request, reply) => {
    try {
      const { url: rawUrl, bins, songId } = z
        .object({
          url: z.string().url().optional(),
          bins: z.coerce.number().int().min(16).max(2048).optional(),
          songId: z.string().min(1).optional(),
        })
        .refine((q) => Boolean(q.url || q.songId), {
          message: 'Either url or songId is required',
        })
        .parse(request.query);

      const proxySongId = rawUrl ? extractSongAudioProxyId(rawUrl) : null;
      let url: string;
      let isPublicSong = false;
      let resolvedSongId = songId;
      let prefetchedSong: Song | undefined;

      if (!rawUrl || proxySongId) {
        if (proxySongId && songId && proxySongId !== songId) {
          return reply.status(400).send({ error: 'songId does not match audio proxy URL' });
        }
        const targetSongId = proxySongId ?? songId!;
        resolvedSongId = targetSongId;
        const song = typeof getSongById === 'function' ? await getSongById(targetSongId) : null;
        if (!song || !song.url) {
          return reply.status(404).send({ error: 'Song audio is not ready yet' });
        }
        prefetchedSong = song;
        url = canonicalUrl(song.url);
        isPublicSong = isPublishedPublicSong(song);
        writePublicVerdictCache(request, mediaCache, url, isPublicSong);
      } else {
        url = canonicalUrl(rawUrl);
        const parsedR2 = bucket.parseR2Url(url);
        const lookup = await resolvePublicSongAudioUrl(request, mediaCache, url, parsedR2, songId);
        isPublicSong = lookup.isPublic;
        prefetchedSong = lookup.prefetchedSong;
      }

      if (!isPublicSong) {
        const userAddress = guard.readUser(request);
        await assertEditingAudioAccess(request, mediaCache, userAddress, url, resolvedSongId, prefetchedSong);
      } else if (bins !== undefined && !PUBLIC_PEAK_BINS.has(bins)) {
        let authenticated = false;
        try {
          guard.readUser(request);
          authenticated = true;
        } catch (authErr: any) {
          if (authErr?.statusCode !== 401) {
            request.log.warn({ err: authErr }, '[EditingRouter] Unexpected auth check failure on public peaks request');
          }
        }
        if (!authenticated) {
          return reply.status(400).send({
            error: 'Public waveform peaks require a canonical bin count (64, 128, 256, 512, 1024, or 2048)',
          });
        }
      }
      const cacheControl = isPublicSong ? PUBLIC_PEAKS_CACHE_CONTROL : PRIVATE_PEAKS_CACHE_CONTROL;
      const targetBins = bins ?? 512;
      const cacheKey = `${url}|${targetBins}`;
      const memPeaks = getInMemoryPeaks(url, targetBins);
      if (memPeaks) {
        reply.header('Cache-Control', cacheControl);
        return reply.send(memPeaks);
      }
      const cached = await getCachedPeaks(url, targetBins);
      if (cached) {
        setInMemoryPeaks(url, cached, targetBins);
        reply.header('Cache-Control', cacheControl);
        return reply.send(cached);
      }
      let pending = inFlightPeaks.get(cacheKey);
      if (!pending) {
        if (activeUncachedPeaks >= MAX_CONCURRENT_UNCACHED_PEAKS) {
          reply.header('Retry-After', '2');
          return reply.status(429).send({
            error: 'Waveform peak extraction is temporarily busy. Please retry shortly.',
          });
        }
        activeUncachedPeaks += 1;
        pending = (async () => {
          const loaded = await r2.readAudio(url);
          const computed = await extractPeaks(loaded.buffer, targetBins);
          setInMemoryPeaks(url, computed, targetBins);
          void setCachedPeaks(url, computed, targetBins).catch((cacheErr) => {
            request.log.warn({ err: cacheErr, url }, '[EditingRouter] Failed to persist waveform peaks cache');
          });
          return computed;
        })().finally(() => {
          activeUncachedPeaks = Math.max(0, activeUncachedPeaks - 1);
          inFlightPeaks.delete(cacheKey);
        });
        inFlightPeaks.set(cacheKey, pending);
      }
      const peaks = await pending;
      reply.header('Cache-Control', cacheControl);
      return reply.send(peaks);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to compute waveform peaks'),
      });
    }
  });

  const handleReset = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const params = (request.params ?? {}) as Record<string, string>;
      const body = (request.body ?? {}) as Record<string, unknown>;
      const { branchId: queryBranchId } = branchQuerySchema.parse(request.query ?? {});
      const bodyBranchId = typeof body.branchId === 'string' && body.branchId.trim() ? body.branchId.trim() : undefined;
      const { songId } = z.object({ songId: z.string().min(1) }).parse({
        songId: params.songId ?? body.songId,
      });
      await deleteWipState(songId, queryBranchId ?? bodyBranchId).catch((wipErr) => {
        request.log.warn({ err: wipErr, songId }, '[EditingRouter] Failed to clear WIP state during reset');
      });
      const history = await service.getTimelineHistory(songId);
      return reply.send({ success: true, songId, ...history });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to reset song edits'),
      });
    }
  };
  fastify.post('/reset', handleReset);
  fastify.post('/reset/:songId', handleReset);

  registerEditRoute('/extend', 'extend', extendSchema, 'Extend failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'extend',
    editStart: rest.editStart ?? start,
    editEnd: rest.editEnd ?? end,
  }));

  registerEditRoute('/accompany', 'complete', accompanySchema, 'Accompany failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'complete',
    editStart: rest.editStart ?? start,
    editEnd: rest.editEnd ?? end,
  }));

  registerEditRoute('/remix', 'remix', remixSchema, 'Remix failed to initiate', ({ start, end, ...rest }) => ({
    ...rest,
    task: 'remix',
    editStart: rest.editStart ?? start,
    editEnd: rest.editEnd ?? end,
  }));

  fastify.post(
    '/isolate',
    {
      config: { rateLimit: { max: 40, timeWindow: '1 minute' } },
      preHandler: [
        async (request, reply) => {
          const parsed = separateSchema.safeParse(request.body);
          if (!parsed.success) {
            return reply.status(400).send({ error: parsed.error.issues[0]?.message || 'Invalid isolate request' });
          }
          const p = parsed.data;
          try {
            validateIsolateRequest({
              stemType: p.stemType,
              separatorMode: p.separatorMode,
              separatorModel: p.separatorModel,
            });
          } catch (valErr: any) {
            return reply.status(valErr?.statusCode || 400).send({
              error: valErr?.message || 'Invalid isolate request',
            });
          }
          const guardedReq = request as GuardedRequest;
          const guardedSong = guardedReq.guardedSong;
          const prefetchedStems = guardedReq.prefetchedStemsPromise
            ? await guardedReq.prefetchedStemsPromise
            : undefined;
          const cachedStems = await findCachedSeparatedStems(p.songId, p.stemType || 'all', {
            srcAudioUrl: p.srcAudioUrl,
            songUrl: guardedSong?.url,
            separatorMode: p.separatorMode,
            separatorModel: p.separatorModel,
            prefetchedStems,
          });
          if (cachedStems) {
            if (guardedReq.paymentPreparedInGuard) {
              await abortPreparedPayment(request, 'Cached stems reused');
            }
            (request as any).cachedIsolateStems = cachedStems;
            return;
          }
          try {
            await assertSeparatorModeReady({
              stemType: p.stemType,
              separatorMode: p.separatorMode,
              separatorModel: p.separatorModel,
            });
          } catch (readyErr: any) {
            const status = readyErr?.statusCode || 503;
            return reply.status(status).send({
              error: sanitizeClientError(readyErr, 'This mode is temporarily unavailable — please try again shortly.'),
            });
          }
          if (!guardedReq.paymentPreparedInGuard) {
            const { workerModel } = resolveSeparatorChoice(p.separatorMode, p.separatorModel, p.stemType || 'all');
            const pay = requireSessionPayment(
              priceIsolate({
                stemType: p.stemType,
                separatorMode: p.separatorMode,
                separatorModel: workerModel,
              }),
              { overlap: true },
            );
            await pay(request, reply);
            if (reply.sent) return;
            guardedReq.paymentPreparedInGuard = true;
          }
        },
      ],
    },
    async (request, reply) => {
      try {
        const p = separateSchema.parse(request.body);
        const cachedStems = (request as any).cachedIsolateStems;
        if (cachedStems) {
          return reply.status(200).send({
            status: 'ready',
            cached: true,
            songId: p.songId,
            task: 'extract',
            stems: cachedStems,
          });
        }
        deferPayment(request);
        await overlapEditPrep(request, { songId: p.songId, srcAudioUrl: p.srcAudioUrl });
        await ensurePaymentPrepared(request, reply);
        const res = await service.separateStems({
          songId: p.songId,
          stemType: p.stemType || 'all',
          srcAudioUrl: p.srcAudioUrl,
          userAddress: p.userAddress,
          ...(p.separatorMode ? { separatorMode: p.separatorMode } : {}),
          ...(p.separatorModel ? { separatorModel: p.separatorModel } : {}),
          ...(p.quality ? { quality: p.quality } : {}),
          ...(p.mimoPasses !== undefined ? { mimoPasses: p.mimoPasses } : {}),
          ...(p.audioFormat ? { audioFormat: p.audioFormat } : {}),
        });
        await finalizeOrBindEditPayment(request, reply, res, {
          songId: p.songId,
          userAddress: p.userAddress,
          task: 'extract',
        });
        return reply.status(200).send(res);
      } catch (err: any) {
        if (err instanceof PaymentError) {
          applyExposedHeaders(reply, err.headers);
          return reply.status(err.statusCode).send(err.body);
        }
        await abortPreparedPayment(request, err?.message || 'Isolate failed to initiate');
        request.log.error(err);
        return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
          error: sanitizeClientError(err, 'Isolate failed to initiate'),
        });
      }
    },
  );

  fastify.post('/cancel/:jobId', async (request, reply) => {
    try {
      const userAddress = guard.readUser(request);
      const { jobId } = z.object({ jobId: z.string().min(1).max(256) }).parse(request.params);
      const ctx = await getTaskContext<{
        songId?: string;
        creator?: string;
        params?: { songId?: string; userAddress?: string };
        model?: string;
        result?: { status?: string; cancelled?: boolean };
      }>(jobId).catch((ctxErr) => {
        request.log.warn({ err: ctxErr, jobId }, '[EditingRouter] Failed to load edit job context during cancel');
        return null;
      });
      if (!ctx) {
        return reply.status(404).send({ error: 'Job not found' });
      }
      const targetSongId = ctx.params?.songId ?? ctx.songId;
      const targetCreator = ctx.params?.userAddress ?? ctx.creator;
      if (targetSongId) {
        await guard.readSong(request, targetSongId, { allowRole: 'editor' });
      } else if (targetCreator) {
        await guard.checkUserOrPair(userAddress, targetCreator);
      } else {
        return reply.status(404).send({ error: 'Job ownership cannot be verified' });
      }
      if (ctx.result?.status === 'ready') {
        return reply.status(200).send({ jobId, status: 'ready', cancelled: false });
      }
      const cancelled = await service.cancelEditTask(jobId, { model: ctx?.model });
      const latestCtx = await getTaskContext<{ result?: { status?: string } }>(jobId).catch(() => null);
      if (cancelled.cancelled && latestCtx?.result?.status !== 'ready') {
        await settleTaskPayment(jobId, false, { reason: 'Cancelled by user' }).catch((refundErr) => {
          request.log.warn({ err: refundErr, jobId }, '[EditingRouter] Failed to settle refund after edit cancel');
        });
      }
      return reply.status(200).send(cancelled);
    } catch (err: any) {
      const status = err instanceof z.ZodError ? 400 : err.statusCode || 500;
      if (status >= 500) request.log.error(err);
      return reply.status(status).send({
        error: sanitizeClientError(err, 'Failed to cancel edit job'),
      });
    }
  });

  fastify.post('/apply', async (request, reply) => {
    try {
      assertNoRawVoiceOverrides(request.body);
      const parsed = applySchema.parse(request.body);
      const cachedStems = (request as any).cachedExtractStems;
      if (parsed.task === 'extract' && cachedStems) {
        return reply.status(202).send({
          status: 'ready',
          cached: true,
          songId: parsed.songId,
          task: 'extract',
          stems: cachedStems,
        });
      }
      const cachedExtract = (request as any).cachedExtractResult;
      if (parsed.task === 'extract' && cachedExtract) {
        return reply.status(202).send({
          status: 'ready',
          cached: true,
          songId: parsed.songId,
          task: 'extract',
          ...cachedExtract,
        });
      }
      deferPayment(request);
      await overlapEditPrep(request, {
        songId: parsed.songId,
        srcAudioUrl: parsed.srcAudioUrl,
        extraTakeIds: [
          ...(parsed.sourceTakeId ? [parsed.sourceTakeId] : []),
          ...(parsed.composition?.overlayTakeIds ?? []),
        ],
      });
      await ensurePaymentPrepared(request, reply);
      const result = await service.dispatchEditTask({
        ...parsed,
        editStart: parsed.editStart ?? parsed.start,
        editEnd: parsed.editEnd ?? parsed.end,
      });
      await finalizeOrBindEditPayment(request, reply, result, {
        songId: parsed.songId,
        stemId: parsed.stemId,
        userAddress: parsed.userAddress,
        task: parsed.task,
      });
      return reply.status(202).send(result);
    } catch (err: any) {
      if (err instanceof PaymentError) {
        applyExposedHeaders(reply, err.headers);
        return reply.status(err.statusCode).send(err.body);
      }
      await abortPreparedPayment(request, err?.message || 'Failed to dispatch edit task');
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to dispatch edit task'),
      });
    }
  });

  fastify.get('/status/:taskId', async (request, reply) => {
    try {
      const { taskId } = z.object({ taskId: z.string().min(1) }).parse(request.params);
      const query = statusQuerySchema.parse(request.query);
      const result = await service.finalizeEditResult({ taskId, ...query });
      return reply.send(result);
    } catch (err: any) {
      request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to check edit status'),
      });
    }
  });

  fastify.get('/events/:taskId', async (request, reply) => {
    let taskId: string;
    let queryParams: z.infer<typeof statusQuerySchema>;
    try {
      ({ taskId } = z.object({ taskId: z.string().min(1).max(256) }).parse(request.params));
      queryParams = statusQuerySchema.parse(request.query);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 400).send({
        error: sanitizeClientError(err, 'Failed to stream edit events'),
      });
    }
    return streamTask(streamState, request, reply, {
      read: () => service.finalizeEditResult({ taskId, ...queryParams }),
      subscribe: (message, error) => subscribeTask(taskId, message, error),
      intervalMs: 750,
    });
  });

  const handleActivate = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const { songId, stemId, takeId, userAddress, action, composition } = activateSchema.parse(request.body);
      const result = action
        ? await service.switchActiveTake(songId, stemId || null, takeId, userAddress, action, composition)
        : await service.switchActiveTake(songId, stemId || null, takeId, userAddress);
      return reply.send(result);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to activate take'),
      });
    }
  };
  fastify.post('/activate', handleActivate);
  fastify.post('/takes/activate', handleActivate);

  fastify.delete('/takes/:id', async (request, reply) => {
    const { id } = request.params as { id: string };
    if (!id) {
      return reply.status(400).send({ error: 'take id is required' });
    }
    try {
      const result = await service.deleteTake(id);
      return reply.send(result);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to delete take'),
      });
    }
  });

  fastify.patch('/mixer/:stemId', async (request, reply) => {
    const { stemId } = request.params as { stemId: string };
    try {
      const mixer = mixerSchema.parse(request.body);
      const updated = await service.updateTrackMixer(stemId, mixer);
      return reply.send(updated);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to update mixer settings'),
      });
    }
  });

  fastify.get('/history/:songId', async (request, reply) => {
    const { songId } = request.params as { songId: string };
    try {
      const history = await service.getTimelineHistory(songId);
      return reply.send(history);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to load timeline history'),
      });
    }
  });

  fastify.get('/analysis/:songId', async (request, reply) => {
    const { songId } = request.params as { songId: string };
    const query = (request.query as { bpm?: string; meter?: string } | undefined) ?? {};
    const hintBpm = query.bpm !== undefined && Number.isFinite(Number(query.bpm)) ? Number(query.bpm) : undefined;
    const meter =
      query.meter !== undefined && query.meter.trim().length > 0
        ? Number.isFinite(Number(query.meter))
          ? Number(query.meter)
          : query.meter.trim()
        : undefined;
    try {
      const guardedReq = request as GuardedRequest;
      const song =
        guardedReq.guardedSongId === songId && guardedReq.guardedSong
          ? guardedReq.guardedSong
          : (await guard.readSong(request, songId, { allowRole: 'viewer' })).song;
      if (!song?.url) return reply.status(404).send({ error: 'Song audio is not ready yet' });
      const [cachedRhythm, takes] = await Promise.all([
        peekCachedRhythm(song.url, { bpm: hintBpm, meter }),
        listTakesBySong(songId).catch((takesErr) => {
          request.log.warn({ err: takesErr, songId }, '[EditingRouter] Failed to load takes for song analysis');
          return [];
        }),
      ]);
      let rhythm = cachedRhythm;
      if (!rhythm) {
        const { buffer } = await r2.readAudio(song.url);
        rhythm = await analyzeRhythm(buffer, { bpm: hintBpm, meter, cacheUrl: song.url });
      }
      const aligned = readStoredAlignment(takes);
      const words = Array.isArray(aligned?.words)
        ? aligned.words.map((w) => ({ text: w.text, start: w.start, end: w.end }))
        : [];
      reply.header('Cache-Control', 'private, max-age=300');
      return reply.send(buildSongScore(rhythm, words));
    } catch (err: any) {
      const status = err instanceof z.ZodError ? 400 : err.statusCode || 500;
      if (status >= 500) request.log.error(err);
      return reply.status(status).send({ error: sanitizeClientError(err, 'Audio analysis failed') });
    }
  });

  fastify.post(
    '/synth/render',
    {
      bodyLimit: Math.ceil((MAX_SYNTH_REF_AUDIO_BYTES * 4) / 3) + 1024 * 1024,
    },
    async (request, reply) => {
    try {
      const userAddress = guard.readUser(request);
      const parsed = synthRenderSchema.parse(request.body ?? {});
      const guardedReq = request as GuardedRequest;
      const guardedSong =
        parsed.songId && guardedReq.guardedSongId === parsed.songId ? guardedReq.guardedSong : undefined;

      let refAudioB64: string;
      if (parsed.refAudioB64) {
        const trimmed = parsed.refAudioB64.trim();
        const commaIdx = trimmed.startsWith('data:') ? trimmed.indexOf(',') : -1;
        const cleaned = commaIdx >= 0 ? trimmed.slice(commaIdx + 1).trim() : trimmed;
        const estimatedBytes = Math.floor((cleaned.length * 3) / 4);
        if (estimatedBytes > MAX_SYNTH_REF_AUDIO_BYTES) {
          return reply.status(413).send({ error: 'Reference audio exceeds maximum size of 24 MB' });
        }
        const decoded = Buffer.from(cleaned, 'base64');
        if (decoded.byteLength === 0 || decoded.byteLength > MAX_SYNTH_REF_AUDIO_BYTES) {
          return reply.status(decoded.byteLength === 0 ? 400 : 413).send({
            error: decoded.byteLength === 0 ? 'Reference audio is empty' : 'Reference audio exceeds maximum size of 24 MB',
          });
        }
        if (!isSupportedSampleMagic(decoded)) {
          return reply.status(400).send({ error: 'Reference audio must be WAV, FLAC, MP3, or OGG' });
        }
        refAudioB64 = decoded.toString('base64');
      } else {
        const owned = parseOwnedAudioUrl(parsed.refAudioUrl!, parsed.songId);
        await assertEditingAudioAccess(request, mediaCache, userAddress, owned.url, parsed.songId, guardedSong);
        const fetched = await r2.readAudio(owned.url);
        if (fetched.buffer.byteLength === 0) {
          return reply.status(400).send({ error: 'Reference audio is empty' });
        }
        if (fetched.buffer.byteLength > MAX_SYNTH_REF_AUDIO_BYTES) {
          return reply.status(413).send({ error: 'Reference audio exceeds maximum size of 24 MB' });
        }
        if (!isSupportedSampleMagic(fetched.buffer)) {
          return reply.status(400).send({ error: 'Reference audio must be WAV, FLAC, MP3, or OGG' });
        }
        refAudioB64 = fetched.buffer.toString('base64');
      }

      const synthReady =
        typeof workerClient.isSynthReady === 'function' ? await workerClient.isSynthReady() : true;
      if (!synthReady) {
        return reply.status(503).send({ error: 'Neural synthesizer is temporarily unavailable' });
      }

      const paymentHandler = requireSessionPayment(PRICING.synthRender, { overlap: true });
      await paymentHandler(request, reply);
      if (reply.sent) return;
      await ensurePaymentPrepared(request, reply);

      const rendered = await workerClient.renderSynth(
        {
          ref_audio_b64: refAudioB64,
          notes: parsed.notes.map((note) => ({
            pitch: note.pitch,
            start_sec: note.startSec,
            duration_sec: note.durationSec,
            velocity: note.velocity,
            ...(note.bendSemitones !== undefined ? { bend_semitones: note.bendSemitones } : {}),
            ...(note.pressure !== undefined ? { pressure: note.pressure } : {}),
            ...(note.slide !== undefined ? { slide: note.slide } : {}),
          })),
          ...(parsed.durationSec !== undefined ? { duration_sec: parsed.durationSec } : {}),
          ...(parsed.sampleRate !== undefined ? { sample_rate: parsed.sampleRate } : {}),
          ...(parsed.eulerSteps !== undefined ? { euler_steps: parsed.eulerSteps } : {}),
          ...(parsed.seed !== undefined ? { seed: parsed.seed } : {}),
        },
        { idempotencyKey: `synth-${randomUUID()}` },
      );

      let cas:
        | {
            hash: string;
            key: string;
            url: string;
            size: number;
            contentType: string;
            deduplicated: boolean;
          }
        | undefined;
      if (parsed.storeInCas) {
        const wavBuffer = Buffer.from(rendered.audio_b64, 'base64');
        if (wavBuffer.byteLength === 0 || !isWavMagic(wavBuffer)) {
          throw Object.assign(new Error('Neural synth returned invalid WAV output'), { statusCode: 502 });
        }
        const chunk = await putChunk(wavBuffer, { contentType: 'audio/wav' });
        await recordBlob({
          hash: chunk.hash,
          songId: parsed.songId ?? null,
          r2Bucket: 'versions',
          r2Key: chunk.key,
          contentType: chunk.contentType,
          byteSize: chunk.size,
          durationSec: rendered.duration_sec,
          sampleRate: rendered.sample_rate,
          channels: 1,
          createdBy: userAddress,
        });
        cas = {
          hash: chunk.hash,
          key: chunk.key,
          url: chunk.url,
          size: chunk.size,
          contentType: chunk.contentType,
          deduplicated: chunk.deduplicated,
        };
      }

      schedulePostCloseSettlement(request, reply, true);
      return reply.status(200).send({
        audioB64: rendered.audio_b64,
        sampleRate: rendered.sample_rate,
        durationSec: rendered.duration_sec,
        elapsedMs: rendered.elapsed_ms,
        contentType: 'audio/wav',
        ...(cas ? { cas } : {}),
      });
    } catch (error: any) {
      if (error instanceof PaymentError) {
        applyExposedHeaders(reply, error.headers);
        return reply.status(error.statusCode).send(error.body);
      }
      await abortPreparedPayment(request, error?.message || 'Synth render failed');
      const status = error instanceof z.ZodError ? 400 : error?.statusCode ?? 500;
      if (status >= 500) request.log.error(error, '[EditingRouter] Neural synth render failed');
      return reply.status(status).send({
        error: sanitizeClientError(error, 'Neural synth render failed'),
      });
    }
  });

  fastify.get('/provenance/:songId', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const { branchId } = branchQuerySchema.parse(request.query ?? {});
      const guardedReq = request as GuardedRequest;
      const song =
        guardedReq.guardedSongId === songId && guardedReq.guardedSong
          ? guardedReq.guardedSong
          : (await guard.readSong(request, songId, { allowRole: 'viewer' })).song;
      const branches = await listBranches(songId);
      const activeBranch =
        (branchId ? branches.find((b) => b.id === branchId) : null) ??
        branches.find((b) => b.is_active) ??
        branches[0] ??
        null;
      const [snapshots, lanes, songTakes] = await Promise.all([
        listSnapshots(songId, { branchId: activeBranch?.id, limit: 30 }),
        listLanes(songId, activeBranch?.id),
        listTakesBySong(songId),
      ]);
      const headSnapshot =
        (activeBranch?.head_snapshot_id
          ? snapshots.find((s) => s.id === activeBranch.head_snapshot_id)
          : null) ??
        snapshots[0] ??
        null;
      const uniqueHashes = Array.from(
        new Set(lanes.map((lane) => lane.blob_hash).filter((h): h is string => typeof h === 'string' && h.length > 0)),
      );
      const blobRows = await Promise.all(uniqueHashes.map((hash) => getBlob(hash)));
      const blobMap = new Map(
        blobRows
          .filter((row): row is NonNullable<typeof row> => Boolean(row))
          .map((row) => [row.hash, row]),
      );
      const disclosure = buildDisclosure({
        song,
        branch: activeBranch,
        snapshot: headSnapshot,
        snapshots,
        lanes,
        takes: songTakes,
        blobs: blobMap,
      });
      return reply.send({
        songId,
        verified: disclosure.verified,
        c2paManifestId: disclosure.c2paManifestId,
        c2paSignedAt: disclosure.c2paSignedAt,
        audioSha256: disclosure.audioSha256,
        merkleRoot: disclosure.snapshot?.merkleRoot ?? null,
        schema: disclosure.schema,
        ernVersion: disclosure.ernVersion,
        classification: disclosure.classification,
        aiDisclosure: disclosure.aiDisclosure,
        softBinding: disclosure.softBinding,
        c2paActions: disclosure.c2paActions,
        regionsOfInterest: disclosure.regionsOfInterest,
        disclosure,
      });
    } catch (err: any) {
      const status = err instanceof z.ZodError ? 400 : err?.statusCode || 500;
      if (status >= 500) request.log.error(err, '[EditingRouter] Failed to assemble song provenance');
      return reply.status(status).send({ error: sanitizeClientError(err, 'Failed to load song provenance') });
    }
  });

  fastify.get(
    '/audio/*',
    { config: { rateLimit: { max: 1200, timeWindow: '1 minute' } } },
    async (request, reply) => {
    try {
      const userAddress = guard.readUser(request);
      let rawKey = (request.params as Record<string, string>)['*'] || '';
      while (rawKey.startsWith('/')) {
        rawKey = rawKey.slice(1);
      }
      let key: string;
      try {
        key = decodeURIComponent(rawKey);
      } catch (decodeErr) {
        request.log.warn({ err: decodeErr, rawKey }, '[EditingRouter] Invalid percent-encoding in editing audio key');
        return reply.status(400).send({ error: 'Invalid editing audio identifier' });
      }
      if (!isValidEditingAudioKey(key)) {
        return reply.status(400).send({ error: 'Invalid editing audio identifier' });
      }
      const query = (request.query ?? {}) as { songId?: unknown };
      const songId = typeof query.songId === 'string' && query.songId.trim() ? query.songId.trim() : undefined;
      const destination = bucket.getR2Url('versions', key);
      await assertEditingAudioAccess(request, mediaCache, userAddress, destination, songId);
      const contentType = key.toLowerCase().endsWith('.flac') ? 'audio/flac' : 'audio/wav';
      return r2.serveMedia(request, reply, destination, contentType);
    } catch (err: any) {
      return reply.status(err?.statusCode || 500).send({
        error: err?.message || 'Failed to stream editing audio',
      });
    }
  });
};

export const frontierEditingRouter: FastifyPluginAsync = async (fastify) => {
  await fastify.register(dagEditingRoutes);
  await fastify.register(transcribeEditingRoutes);
  await fastify.register(exportEditingRoutes);
  await fastify.register(exportSignRoutes);
};
