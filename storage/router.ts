import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import type {} from '@fastify/multipart';
import { and, eq, inArray, or } from 'drizzle-orm';
import { z } from 'zod';
import { sanitizeClientError } from '../broker/errors.js';
import { startSampleScan } from '../checks/samples.js';
import { normalizeAddress } from '../databases/address.js';
import { songDb } from '../databases/client.js';
import { getMemberRole } from '../databases/dag.js';
import { RequestError } from '../databases/error.js';
import * as guard from '../databases/guard.js';
import { blobs, songBlobs } from '../databases/schema/blobs.js';
import { lanes } from '../databases/schema/lanes.js';
import { scans } from '../databases/schema/scans.js';
import { isPublishedState, songs } from '../databases/schema/songs.js';
import { stems } from '../databases/schema/stems.js';
import { takes } from '../databases/schema/takes.js';
import { verifications } from '../databases/schema/verifications.js';
import { voiceAdapters, voices } from '../databases/schema/voices.js';
import { getSongById } from '../databases/songs.js';
import { getWalletPair } from '../databases/users.js';
import { readWave } from '../editing/audio.js';
import { MAX_OBJECT_BYTES, getR2Url, headR2Object, objectKey, type R2Bucket } from './bucket.js';
import {
  assertStagingChunkKeyForSong,
  blake3Hex,
  checkChunks,
  deleteStagedChunk,
  headChunk,
  isAllowedChunkContentType,
  isValidHex64,
  normalizeBlake3Hex,
  presignChunkUrl,
  putChunk,
  readStagedChunk,
  serveChunk,
} from './chunks.js';
import {
  getIpfsStatus,
  isValidCid,
  pinFileToIpfs,
  pinJsonToIpfs,
  unpinFromIpfs,
} from './ipfs.js';

const hex64Schema = z
  .string()
  .trim()
  .refine((v) => isValidHex64(v.toLowerCase()), 'Invalid BLAKE3 chunk hash');

const checkChunksSchema = z.object({
  hashes: z.array(hex64Schema).min(1).max(256),
  songId: z.string().trim().min(1).optional(),
});

const jsonChunkUploadSchema = z.object({
  dataBase64: z.string().min(1),
  contentType: z.string().min(1).optional(),
  expectedHash: hex64Schema.optional(),
  songId: z.string().trim().min(1).optional(),
});

const presignChunkSchema = z.object({
  hash: hex64Schema,
  method: z.enum(['PUT', 'GET']),
  contentType: z.string().min(1).max(256).optional(),
  contentLength: z.number().int().min(1).max(MAX_OBJECT_BYTES).optional(),
  expiresInSec: z.number().int().min(1).max(3600).optional(),
  songId: z.string().trim().min(1).optional(),
  sha256: z.string().trim().min(32).max(64).optional(),
});

const commitChunkSchema = z.object({
  songId: z.string().trim().min(1),
  stagingKey: z.string().trim().min(1).max(512),
  expectedHash: hex64Schema,
  contentType: z.string().min(1).max(256).optional(),
  sha256: z.string().trim().min(32).max(64).optional(),
});

function detectAudioMagic(buffer: Buffer): { isAudio: boolean; contentType?: string } {
  if (buffer.length >= 12 && buffer.toString('ascii', 0, 4) === 'RIFF' && buffer.toString('ascii', 8, 12) === 'WAVE') {
    return { isAudio: true, contentType: 'audio/wav' };
  }
  if (buffer.length >= 3 && buffer.toString('ascii', 0, 3) === 'ID3') {
    return { isAudio: true, contentType: 'audio/mpeg' };
  }
  if (
    buffer.length >= 4 &&
    buffer[0] === 0xff &&
    (buffer[1] & 0xe0) === 0xe0 &&
    (buffer[1] & 0x06) !== 0 &&
    (buffer[2] & 0xf0) !== 0xf0 &&
    (buffer[2] & 0x0c) !== 0x0c
  ) {
    return { isAudio: true, contentType: 'audio/mpeg' };
  }
  if (buffer.length >= 4 && buffer.toString('ascii', 0, 4) === 'fLaC') {
    return { isAudio: true, contentType: 'audio/flac' };
  }
  if (buffer.length >= 4 && buffer.toString('ascii', 0, 4) === 'OggS') {
    return { isAudio: true, contentType: 'audio/ogg' };
  }
  if (buffer.length >= 12 && buffer.toString('ascii', 4, 8) === 'ftyp') {
    return { isAudio: true, contentType: 'audio/mp4' };
  }
  if (buffer.length >= 4 && buffer.readUInt32BE(0) === 0x1a45dfa3) {
    return { isAudio: true, contentType: 'audio/webm' };
  }
  if (buffer.length >= 12 && buffer.toString('ascii', 0, 4) === 'FORM' && buffer.toString('ascii', 8, 12) === 'AIFF') {
    return { isAudio: true, contentType: 'audio/aiff' };
  }
  return { isAudio: false };
}

function readChunkSongId(request: FastifyRequest, bodySongId?: string): string | null {
  const query = request.query as Record<string, unknown> | undefined;
  const fromQuery = typeof query?.songId === 'string' && query.songId.trim() ? query.songId.trim() : null;
  if (fromQuery) return fromQuery;
  const header = request.headers['x-song-id'];
  const fromHeader = typeof header === 'string' && header.trim() ? header.trim() : null;
  if (fromHeader) return fromHeader;
  return bodySongId && bodySongId.trim() ? bodySongId.trim() : null;
}

async function lookupBlobRow(hash: string): Promise<{
  hash: string;
  song_id: string | null;
  scan_status: string;
  ai_allowed: boolean;
  created_by: string;
  byte_size: number;
} | null> {
  if (typeof songDb?.select !== 'function') return null;
  const rows = await songDb
    .select({
      hash: blobs.hash,
      song_id: blobs.song_id,
      scan_status: blobs.scan_status,
      ai_allowed: blobs.ai_allowed,
      created_by: blobs.created_by,
      byte_size: blobs.byte_size,
    })
    .from(blobs)
    .where(eq(blobs.hash, hash))
    .limit(1);
  return rows[0] ?? null;
}

async function linkSongBlobRow(songId: string, hash: string): Promise<void> {
  if (typeof songDb?.insert !== 'function') return;
  await songDb
    .insert(songBlobs)
    .values({ song_id: songId, hash })
    .onConflictDoNothing();
}

async function hasSongBlobReference(songId: string, hash: string): Promise<boolean> {
  if (typeof songDb?.select !== 'function') return false;
  const rows = await songDb
    .select({ song_id: songBlobs.song_id })
    .from(songBlobs)
    .where(and(eq(songBlobs.song_id, songId), eq(songBlobs.hash, hash)))
    .limit(1);
  return rows.length > 0;
}

async function isBlobAccessibleForPresign(
  request: FastifyRequest,
  userAddress: string,
  blob: { hash: string; song_id: string | null; created_by: string },
  songId: string,
): Promise<boolean> {
  // Fast-path: caller already authorized as editor on songId.
  if (blob.song_id === songId) return true;
  if (await hasSongBlobReference(songId, blob.hash)) return true;

  let isAdmin = false;
  try {
    const pair = await getWalletPair(userAddress);
    isAdmin = Boolean(pair?.isAdmin);
  } catch (err) {
    request.log.warn({ err }, '[StorageRouter] Failed to resolve wallet admin status during chunk presign');
  }
  if (isAdmin) return true;

  if (blob.created_by) {
    if (typeof guard.checkUserOrPair === 'function') {
      try {
        await guard.checkUserOrPair(userAddress, blob.created_by);
        return true;
      } catch (err) {
        if ((err as { statusCode?: number })?.statusCode !== 403) {
          request.log.warn({ err }, '[StorageRouter] Owner comparison failed during chunk presign');
        }
      }
    } else if (normalizeAddress(blob.created_by) === normalizeAddress(userAddress)) {
      return true;
    }
  }

  const canAccessSong = async (targetSongId: string): Promise<boolean> => {
    const target = await getSongById(targetSongId);
    if (!target) return false;
    if (target.public) return true;
    if (typeof guard.checkUserOrPair === 'function') {
      try {
        await guard.checkUserOrPair(userAddress, target.creator);
        return true;
      } catch (err) {
        if ((err as { statusCode?: number })?.statusCode !== 403) {
          request.log.warn({ err, songId: targetSongId }, '[StorageRouter] Creator comparison failed during chunk presign');
        }
      }
    } else if (normalizeAddress(target.creator) === normalizeAddress(userAddress)) {
      return true;
    }
    return Boolean(await getMemberRole(target.id, userAddress));
  };

  if (blob.song_id && (await canAccessSong(blob.song_id))) {
    return true;
  }

  if (typeof songDb?.select === 'function') {
    const refSongBlobs = await songDb
      .select({ song_id: songBlobs.song_id })
      .from(songBlobs)
      .where(eq(songBlobs.hash, blob.hash))
      .limit(10);
    for (const ref of refSongBlobs) {
      if (ref.song_id && (await canAccessSong(ref.song_id))) {
        return true;
      }
    }
  }

  return false;
}

const CHUNK_AUTHZ_CACHE_TTL_MS = 60_000;
const CHUNK_AUTHZ_CACHE_MAX = 4_096;
const CHECK_CONCURRENCY = 8;
const chunkAuthzCache = new Map<string, number>();

export function clearChunkAuthzCache(): void {
  chunkAuthzCache.clear();
}

function chunkAuthzCacheKey(userAddress: string, hash: string, requestedSongId: string | null): string {
  return `${normalizeAddress(userAddress)}:${requestedSongId ?? '*'}:${hash}`;
}

function hasCachedChunkAuthz(key: string): boolean {
  const expiresAt = chunkAuthzCache.get(key);
  if (expiresAt === undefined) return false;
  if (expiresAt <= Date.now()) {
    chunkAuthzCache.delete(key);
    return false;
  }
  chunkAuthzCache.delete(key);
  chunkAuthzCache.set(key, expiresAt);
  return true;
}

function rememberChunkAuthz(key: string): void {
  const now = Date.now();
  if (chunkAuthzCache.has(key)) {
    chunkAuthzCache.delete(key);
  } else if (chunkAuthzCache.size >= CHUNK_AUTHZ_CACHE_MAX) {
    let pruned = 0;
    for (const [candidate, expiresAt] of chunkAuthzCache) {
      if (expiresAt <= now) {
        chunkAuthzCache.delete(candidate);
        pruned += 1;
        if (pruned >= 64) break;
      }
    }
    if (chunkAuthzCache.size >= CHUNK_AUTHZ_CACHE_MAX) {
      const oldest = chunkAuthzCache.keys().next().value;
      if (oldest !== undefined) chunkAuthzCache.delete(oldest);
    }
  }
  chunkAuthzCache.set(key, now + CHUNK_AUTHZ_CACHE_TTL_MS);
}

async function runBounded<T>(items: readonly T[], limit: number, worker: (item: T) => Promise<void>): Promise<void> {
  for (let i = 0; i < items.length; i += limit) {
    const batch = items.slice(i, i + limit);
    await Promise.all(batch.map(worker));
  }
}

async function filterAccessibleCheckHashes(
  request: FastifyRequest,
  userAddress: string,
  rawHashes: string[],
  requestedSongId: string | null,
): Promise<{ unique: string[]; accessible: string[] }> {
  const unique = Array.from(new Set(rawHashes.map(normalizeBlake3Hex)));
  if (unique.length === 0) return { unique, accessible: [] };

  let isAdmin = false;
  try {
    const pair = await getWalletPair(userAddress);
    isAdmin = Boolean(pair?.isAdmin);
  } catch (err) {
    request.log.warn({ err }, '[StorageRouter] Failed to resolve wallet admin status during chunk check');
  }

  if (requestedSongId) {
    await guard.readSong(request, requestedSongId, { allowRole: 'viewer' });
  }

  if (typeof songDb?.select !== 'function') {
    return { unique, accessible: [] };
  }

  const blobRows = await songDb
    .select({
      hash: blobs.hash,
      song_id: blobs.song_id,
      created_by: blobs.created_by,
    })
    .from(blobs)
    .where(inArray(blobs.hash, unique))
    .limit(unique.length);

  const byHash = new Map<string, { hash: string; song_id: string | null; created_by: string }>();
  for (const row of blobRows) {
    if (row && typeof row.hash === 'string') {
      byHash.set(row.hash, row);
    }
  }

  const accessibleSet = new Set<string>();

  if (requestedSongId) {
    const needsLaneCheck: string[] = [];
    for (const hash of unique) {
      const blob = byHash.get(hash);
      if (!blob) continue;
      if (blob.song_id === requestedSongId) {
        accessibleSet.add(hash);
      } else {
        needsLaneCheck.push(hash);
      }
    }
    if (needsLaneCheck.length > 0) {
      const matchedSongBlobs = await songDb
        .select({ hash: songBlobs.hash })
        .from(songBlobs)
        .where(and(eq(songBlobs.song_id, requestedSongId), inArray(songBlobs.hash, needsLaneCheck)))
        .limit(needsLaneCheck.length);
      for (const row of matchedSongBlobs) {
        if (row && typeof row.hash === 'string') {
          accessibleSet.add(row.hash);
        }
      }
    }
    return { unique, accessible: unique.filter((hash) => accessibleSet.has(hash)) };
  }

  if (isAdmin) {
    for (const hash of unique) {
      if (byHash.has(hash)) accessibleSet.add(hash);
    }
    return { unique, accessible: unique.filter((hash) => accessibleSet.has(hash)) };
  }

  const ownerCheckCache = new Map<string, boolean>();
  const uniqueCreators = Array.from(
    new Set(
      Array.from(byHash.values())
        .map((blob) => blob.created_by)
        .filter((creator): creator is string => typeof creator === 'string' && creator.length > 0),
    ),
  );
  await runBounded(uniqueCreators, CHECK_CONCURRENCY, async (creator) => {
    try {
      await guard.checkUserOrPair(userAddress, creator);
      ownerCheckCache.set(creator, true);
    } catch (err) {
      if ((err as { statusCode?: number })?.statusCode !== 403) {
        request.log.warn({ err }, '[StorageRouter] Owner comparison failed during chunk check');
      }
      ownerCheckCache.set(creator, false);
    }
  });

  const songAccessCache = new Map<string, boolean>();
  const canAccessSong = async (songId: string): Promise<boolean> => {
    const cached = songAccessCache.get(songId);
    if (cached !== undefined) return cached;
    const song = await getSongById(songId);
    if (!song) {
      songAccessCache.set(songId, false);
      return false;
    }
    if (song.public) {
      songAccessCache.set(songId, true);
      return true;
    }
    try {
      await guard.checkUserOrPair(userAddress, song.creator);
      songAccessCache.set(songId, true);
      return true;
    } catch (err) {
      if ((err as { statusCode?: number })?.statusCode !== 403) {
        request.log.warn({ err, songId }, '[StorageRouter] Creator comparison failed during chunk check');
      }
    }
    const role = await getMemberRole(song.id, userAddress);
    const allowed = Boolean(role);
    songAccessCache.set(songId, allowed);
    return allowed;
  };

  const pendingSongIds = new Set<string>();
  const remainingAfterOwner: string[] = [];
  for (const hash of unique) {
    const blob = byHash.get(hash);
    if (!blob) continue;
    if (blob.created_by && ownerCheckCache.get(blob.created_by) === true) {
      accessibleSet.add(hash);
      continue;
    }
    remainingAfterOwner.push(hash);
    if (blob.song_id) {
      pendingSongIds.add(blob.song_id);
    }
  }

  if (pendingSongIds.size > 0) {
    await runBounded(Array.from(pendingSongIds), CHECK_CONCURRENCY, async (songId) => {
      await canAccessSong(songId);
    });
  }

  const needsLaneCheck: string[] = [];
  for (const hash of remainingAfterOwner) {
    const blob = byHash.get(hash)!;
    if (blob.song_id && songAccessCache.get(blob.song_id) === true) {
      accessibleSet.add(hash);
    } else {
      needsLaneCheck.push(hash);
    }
  }

  if (needsLaneCheck.length > 0) {
    const refSongBlobs = await songDb
      .select({ hash: songBlobs.hash, song_id: songBlobs.song_id })
      .from(songBlobs)
      .where(inArray(songBlobs.hash, needsLaneCheck))
      .limit(needsLaneCheck.length * 10);

    const extraSongIds = Array.from(
      new Set(
        refSongBlobs
          .map((ref) => ref?.song_id)
          .filter((sid): sid is string => typeof sid === 'string' && sid.length > 0 && !songAccessCache.has(sid)),
      ),
    );
    if (extraSongIds.length > 0) {
      await runBounded(extraSongIds, CHECK_CONCURRENCY, async (songId) => {
        await canAccessSong(songId);
      });
    }
    for (const ref of refSongBlobs) {
      if (ref && typeof ref.hash === 'string' && ref.song_id && songAccessCache.get(ref.song_id) === true) {
        accessibleSet.add(ref.hash);
      }
    }
  }

  return { unique, accessible: unique.filter((hash) => accessibleSet.has(hash)) };
}

async function assertChunkReadAccess(
  request: FastifyRequest,
  userAddress: string,
  rawHash: string,
  requestedSongId: string | null,
): Promise<string> {
  const hash = normalizeBlake3Hex(rawHash);
  const authzKey = chunkAuthzCacheKey(userAddress, hash, requestedSongId);
  if (hasCachedChunkAuthz(authzKey)) {
    return hash;
  }

  let isAdmin = false;
  try {
    const pair = await getWalletPair(userAddress);
    isAdmin = Boolean(pair?.isAdmin);
  } catch (err) {
    request.log.warn({ err }, '[StorageRouter] Failed to resolve wallet admin status');
  }

  const blob = await lookupBlobRow(hash);

  if (requestedSongId) {
    await guard.readSong(request, requestedSongId, { allowRole: 'viewer' });
    if (!blob) {
      throw new RequestError('Chunk not found for this song', 404);
    }
    if (blob.song_id === requestedSongId || (await hasSongBlobReference(requestedSongId, hash))) {
      rememberChunkAuthz(authzKey);
      return hash;
    }
    throw new RequestError('Chunk does not belong to this song', 403);
  }

  if (!blob) {
    throw new RequestError('Chunk not found', 404);
  }
  if (isAdmin) {
    rememberChunkAuthz(authzKey);
    return hash;
  }

  if (blob.created_by) {
    try {
      await guard.checkUserOrPair(userAddress, blob.created_by);
      rememberChunkAuthz(authzKey);
      return hash;
    } catch (err) {
      if ((err as { statusCode?: number })?.statusCode !== 403) {
        request.log.warn({ err }, '[StorageRouter] Owner comparison failed for chunk read');
      }
    }
  }

  const canAccessSong = async (songId: string): Promise<boolean> => {
    const song = await getSongById(songId);
    if (!song) return false;
    if (song.public) return true;
    try {
      await guard.checkUserOrPair(userAddress, song.creator);
      return true;
    } catch (err) {
      if ((err as { statusCode?: number })?.statusCode !== 403) {
        request.log.warn({ err, songId }, '[StorageRouter] Creator comparison failed for chunk read');
      }
    }
    const role = await getMemberRole(song.id, userAddress);
    return Boolean(role);
  };

  if (blob.song_id && (await canAccessSong(blob.song_id))) {
    rememberChunkAuthz(authzKey);
    return hash;
  }

  if (typeof songDb?.select === 'function') {
    const refSongBlobs = await songDb
      .select({ song_id: songBlobs.song_id })
      .from(songBlobs)
      .where(eq(songBlobs.hash, hash))
      .limit(10);
    for (const ref of refSongBlobs) {
      if (ref.song_id && (await canAccessSong(ref.song_id))) {
        rememberChunkAuthz(authzKey);
        return hash;
      }
    }
  }

  throw new RequestError('You do not have access to this audio chunk', 403);
}

async function persistChunkWithGate(
  request: FastifyRequest,
  reply: FastifyReply,
  input: {
    buffer: Buffer;
    contentType: string;
    expectedHash?: string;
    songId: string | null;
  },
) {
  if (!input.songId) {
    return reply.status(400).send({ error: 'songId is required for chunk uploads' });
  }
  const { userAddress, song } = await guard.readSong(request, input.songId, { allowRole: 'editor' });
  if (isPublishedState(song)) {
    return reply.status(409).send({ error: 'Open an editable version before changing this song' });
  }

  if (input.expectedHash !== undefined) {
    const expected = normalizeBlake3Hex(input.expectedHash);
    const actual = blake3Hex(input.buffer);
    if (expected !== actual) {
      return reply.status(400).send({ error: `BLAKE3 digest mismatch: expected ${expected}, computed ${actual}` });
    }
  }

  const magic = detectAudioMagic(input.buffer);
  const declaredBase = input.contentType.split(';')[0].trim().toLowerCase();
  const effectiveType = magic.isAudio ? (magic.contentType || input.contentType) : input.contentType;
  if (!isAllowedChunkContentType(effectiveType)) {
    return reply.status(415).send({ error: 'Unsupported chunk content type' });
  }

  const effectiveBase = effectiveType.split(';')[0].trim().toLowerCase();
  const isSymbolicMidi = effectiveBase === 'audio/midi' || effectiveBase === 'audio/x-midi';
  const isAudioUpload = magic.isAudio || (declaredBase.startsWith('audio/') && !isSymbolicMidi);

  if (!isAudioUpload) {
    const record = await putChunk(input.buffer, {
      contentType: effectiveType,
      expectedHash: input.expectedHash,
    });
    if (typeof songDb?.insert === 'function') {
      await songDb
        .insert(blobs)
        .values({
          hash: record.hash,
          song_id: input.songId,
          r2_bucket: 'versions',
          r2_key: record.key,
          content_type: record.contentType,
          byte_size: record.size,
          scan_status: 'exempt',
          ai_allowed: false,
          created_by: normalizeAddress(userAddress),
        })
        .onConflictDoNothing();
      await linkSongBlobRow(input.songId, record.hash);
    }
    reply.header('ETag', record.etag);
    return reply.status(record.deduplicated ? 200 : 201).send(record);
  }

  let scan: Awaited<ReturnType<typeof startSampleScan>>['scan'];
  try {
    ({ scan } = await startSampleScan({
      kind: 'chunk',
      creator: userAddress,
      songId: input.songId,
      buffer: input.buffer,
      contentType: effectiveType,
    }));
  } catch (scanErr) {
    request.log.warn(
      { err: scanErr, contentType: effectiveType, sniffedAudio: magic.isAudio },
      '[StorageRouter] Audio chunk failed copyright scan or decoding',
    );
    return reply.status(magic.isAudio ? 422 : 415).send({
      error: magic.isAudio
        ? 'Audio chunk could not be decoded for copyright verification'
        : 'Unrecognized or unscannable audio chunk payload',
    });
  }

  if (scan.status === 'pending' || scan.status === 'processing') {
    return reply.status(202).send({ scanId: scan.id, scan });
  }
  if (scan.status === 'error') {
    return reply.status(magic.isAudio ? 422 : 415).send({
      error: magic.isAudio
        ? 'Audio chunk could not be decoded for copyright verification'
        : 'Unrecognized or unscannable audio chunk payload',
      scan,
    });
  }
  if (scan.status !== 'ready' || (scan.risk !== 'clear' && scan.risk !== 'exempt')) {
    return reply.status(403).send({
      error: 'Audio chunk did not clear copyright verification',
      scan,
    });
  }

  const record = await putChunk(input.buffer, {
    contentType: effectiveType,
    expectedHash: input.expectedHash,
  });

  let wavMeta: { duration: number; rate: number; channels: number } | null = null;
  if (effectiveType === 'audio/wav') {
    try {
      const wave = readWave(input.buffer);
      wavMeta = { duration: wave.duration, rate: wave.rate, channels: wave.channels };
    } catch (wavErr) {
      request.log.warn({ err: wavErr, hash: record.hash }, '[StorageRouter] Unable to parse WAV metadata for verified audio chunk');
      wavMeta = null;
    }
  }

  // Never overwrite existing blobs.song_id on content-hash conflict; bind multi-song CAS membership in song_blobs.
  await songDb
    .insert(blobs)
    .values({
      hash: record.hash,
      song_id: input.songId,
      r2_bucket: 'versions',
      r2_key: record.key,
      content_type: record.contentType,
      byte_size: record.size,
      duration_sec: wavMeta?.duration ?? scan.duration_sec ?? null,
      sample_rate: wavMeta?.rate ?? null,
      channels: wavMeta?.channels ?? null,
      scan_id: scan.id,
      scan_status: scan.risk,
      ai_allowed: scan.ai_allowed,
      created_by: normalizeAddress(userAddress),
    })
    .onConflictDoNothing();
  await linkSongBlobRow(input.songId, record.hash);

  reply.header('ETag', record.etag);
  return reply.status(record.deduplicated ? 200 : 201).send({
    ...record,
    scanId: scan.id,
    scanStatus: scan.risk,
    aiAllowed: scan.ai_allowed,
  });
}

async function assertR2HeadAccess(
  userAddress: string,
  bucket: R2Bucket,
  key: string,
): Promise<void> {
  const pair = await getWalletPair(userAddress).catch((err) => {
    console.warn('[StorageRouter] Wallet pair lookup failed during R2 HEAD check:', err instanceof Error ? err.message : String(err));
    return null;
  });
  if (pair?.isAdmin) return;

  const isOwnedByUser = async (creator: string): Promise<boolean> => {
    try {
      await guard.checkUserOrPair(userAddress, creator);
      return true;
    } catch (err) {
      if (!(err instanceof RequestError)) {
        console.warn('[StorageRouter] Ownership check error during R2 HEAD check:', err instanceof Error ? err.message : String(err));
      }
      return false;
    }
  };

  const canAccessSong = async (song: { id: string; creator: string; public: boolean }): Promise<boolean> => {
    if (song.public) return true;
    if (await isOwnedByUser(song.creator)) return true;
    const role = await getMemberRole(song.id, userAddress).catch((err) => {
      console.warn('[StorageRouter] Member role lookup failed during R2 HEAD check:', song.id, err instanceof Error ? err.message : String(err));
      return null;
    });
    return Boolean(role);
  };

  const url = getR2Url(bucket, key);

  if (bucket === 'songs') {
    const matchedSongs = await songDb
      .select({ id: songs.id, creator: songs.creator, public: songs.public })
      .from(songs)
      .where(or(eq(songs.url, url), eq(songs.image, url), eq(songs.video, url)))
      .limit(5);
    for (const song of matchedSongs) {
      if (await canAccessSong(song)) return;
    }
    throw new RequestError('You do not have access to this storage object', 403);
  }

  if (bucket === 'loras') {
    const matchedVoices = await songDb
      .select({ creator: voices.creator })
      .from(voiceAdapters)
      .innerJoin(voices, eq(voices.training_group, voiceAdapters.training_group))
      .where(or(eq(voiceAdapters.artifact_url, url), eq(voiceAdapters.index_key, key)))
      .limit(10);
    for (const row of matchedVoices) {
      if (await isOwnedByUser(row.creator)) return;
    }
    throw new RequestError('You do not have access to this storage object', 403);
  }

  const parts = key.split('/');
  const prefixSongId =
    parts[0] === 'videos' && parts[1] === 'wip' && parts.length >= 4
      ? parts[2]
      : (parts[0] === 'sources' || parts[0] === 'samples' || parts[0] === 'snippets' || parts[0] === 'exports') && parts.length >= 3
        ? parts[1]
        : null;
  if (prefixSongId) {
    const song = await getSongById(prefixSongId);
    if (song && (await canAccessSong(song))) return;
    throw new RequestError('You do not have access to this storage object', 403);
  }

  const matchedBlobs = await songDb
    .select({ hash: blobs.hash, song_id: blobs.song_id, created_by: blobs.created_by })
    .from(blobs)
    .where(and(eq(blobs.r2_bucket, 'versions'), eq(blobs.r2_key, key)))
    .limit(5);
  for (const blob of matchedBlobs) {
    if (blob.created_by && (await isOwnedByUser(blob.created_by))) return;
    if (blob.song_id) {
      const song = await getSongById(blob.song_id);
      if (song && (await canAccessSong(song))) return;
    }
    const linkedSongs = await songDb
      .select({ song_id: songBlobs.song_id })
      .from(songBlobs)
      .where(eq(songBlobs.hash, blob.hash))
      .limit(10);
    for (const linked of linkedSongs) {
      const song = await getSongById(linked.song_id);
      if (song && (await canAccessSong(song))) return;
    }
  }

  const [stemSongs, takeSongs] = await Promise.all([
    songDb
      .select({ id: songs.id, creator: songs.creator, public: songs.public })
      .from(stems)
      .innerJoin(songs, eq(songs.id, stems.song_id))
      .where(or(eq(stems.url, url), eq(stems.waveform_peaks_url, url)))
      .limit(5),
    songDb
      .select({ id: songs.id, creator: songs.creator, public: songs.public })
      .from(takes)
      .innerJoin(songs, eq(songs.id, takes.song_id))
      .where(or(eq(takes.url, url), eq(takes.waveform_url, url)))
      .limit(5),
  ]);
  for (const song of [...stemSongs, ...takeSongs]) {
    if (await canAccessSong(song)) return;
  }

  const [matchedVoices, matchedVerifications, matchedScans] = await Promise.all([
    songDb.select({ creator: voices.creator }).from(voices).where(eq(voices.sample_url, url)).limit(5),
    songDb
      .select({ creator: verifications.creator })
      .from(verifications)
      .where(eq(verifications.staging_url, url))
      .limit(5),
    songDb
      .select({ creator: scans.creator })
      .from(scans)
      .where(eq(scans.license_proof_url, url))
      .limit(5),
  ]);
  for (const row of [...matchedVoices, ...matchedVerifications, ...matchedScans]) {
    if (await isOwnedByUser(row.creator)) return;
  }

  throw new RequestError('You do not have access to this storage object', 403);
}

const bucketSchema = z.enum(['songs', 'versions', 'loras']);

const pinJsonSchema = z.object({
  content: z.record(z.string(), z.unknown()),
  name: z.string().min(1).max(128).optional(),
  keyvalues: z.record(z.string(), z.string()).optional(),
});

const pinFileJsonSchema = z.object({
  dataBase64: z.string().min(1),
  filename: z.string().min(1).max(128),
  contentType: z.string().min(1).optional(),
  name: z.string().min(1).max(128).optional(),
  keyvalues: z.record(z.string(), z.string()).optional(),
});

export const storageRouter: FastifyPluginAsync = async (fastify) => {
  fastify.addContentTypeParser(
    [
      'application/octet-stream',
      'application/vnd.rawchunks.loro+octet-stream',
      'audio/wav',
      'audio/wave',
      'audio/vnd.wave',
      'audio/x-wav',
      'audio/flac',
      'audio/x-flac',
      'audio/mpeg',
      'audio/mp3',
      'audio/mp4',
      'audio/m4a',
      'audio/x-m4a',
      'audio/aac',
      'audio/ogg',
      'audio/opus',
      'audio/webm',
      'audio/aiff',
      'audio/x-aiff',
      'audio/midi',
      'audio/x-midi',
    ],
    { parseAs: 'buffer', bodyLimit: MAX_OBJECT_BYTES },
    (_request, body, done) => done(null, body),
  );

  fastify.post('/chunks/check', async (request, reply) => {
    try {
      const userAddress = guard.readUser(request);
      const { hashes, songId: bodySongId } = checkChunksSchema.parse(request.body);
      const requestedSongId = readChunkSongId(request, bodySongId);
      const { unique, accessible } = await filterAccessibleCheckHashes(
        request,
        userAddress,
        hashes,
        requestedSongId,
      );
      const checked = accessible.length > 0 ? await checkChunks(accessible) : { existing: {}, missing: [] };
      const missing = unique.filter((hash) => !checked.existing[hash]);
      return reply.send({ existing: checked.existing, missing });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to check chunk presence'),
      });
    }
  });

  fastify.post('/chunks/presign', async (request, reply) => {
    try {
      const userAddress = guard.readUser(request);
      const parsed = presignChunkSchema.parse(request.body);
      const hash = normalizeBlake3Hex(parsed.hash);
      const songId = readChunkSongId(request, parsed.songId);
      if (!songId) {
        return reply.status(400).send({ error: 'songId is required for chunk presigning' });
      }

      if (parsed.method === 'GET') {
        await assertChunkReadAccess(request, userAddress, hash, songId);
        const signed = await presignChunkUrl({
          hash,
          method: 'GET',
          expiresInSec: parsed.expiresInSec,
        });
        return reply.status(200).send({
          ...signed,
          deduplicated: false,
        });
      }

      const { song } = await guard.readSong(request, songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      if (parsed.contentLength === undefined) {
        return reply.status(400).send({ error: 'contentLength is required for staged chunk PUT presigning' });
      }
      const contentType = parsed.contentType || 'application/octet-stream';
      if (!isAllowedChunkContentType(contentType)) {
        return reply.status(415).send({ error: 'Unsupported upload content type' });
      }

      // Only deduplicate when BOTH a caller-accessible verified DB blob record and matching R2 CAS object exist.
      const existingBlob = await lookupBlobRow(hash);
      if (
        existingBlob &&
        (existingBlob.scan_status === 'clear' || existingBlob.scan_status === 'exempt') &&
        (await isBlobAccessibleForPresign(request, userAddress, existingBlob, songId))
      ) {
        let existing: Awaited<ReturnType<typeof headChunk>> = null;
        try {
          existing = await headChunk(hash);
        } catch (err) {
          request.log.warn({ err, hash }, '[StorageRouter] HEAD chunk failed during presign deduplication check');
          existing = null;
        }
        if (existing && existing.size === parsed.contentLength) {
          await linkSongBlobRow(songId, hash);
          return reply.status(200).send({
            hash: existing.hash,
            key: existing.key,
            method: 'PUT',
            deduplicated: true,
            publicUrl: existing.url,
            size: existing.size,
            etag: existing.etag,
            headers: {},
          });
        }
      }

      // Presign strictly to an ephemeral tenant-scoped staging object; promotion to canonical
      // chunks/<prefix>/<hash> happens exclusively server-side in POST /chunks/commit after BLAKE3 + scan verification.
      const signed = await presignChunkUrl({
        hash,
        method: 'PUT',
        songId,
        sha256: parsed.sha256,
        contentType,
        contentLength: parsed.contentLength,
        expiresInSec: parsed.expiresInSec,
      });

      return reply.status(200).send({
        ...signed,
        deduplicated: false,
      });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to presign chunk URL'),
      });
    }
  });

  fastify.post('/chunks/commit', async (request, reply) => {
    try {
      guard.readUser(request);
      const parsed = commitChunkSchema.parse(request.body);
      const expectedHash = normalizeBlake3Hex(parsed.expectedHash);
      const { song } = await guard.readSong(request, parsed.songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const cleanStagingKey = assertStagingChunkKeyForSong(parsed.stagingKey, parsed.songId);

      let staged: { buffer: Buffer; contentType: string; hash: string };
      try {
        staged = await readStagedChunk(cleanStagingKey, expectedHash, {
          expectedSha256: parsed.sha256,
        });
      } catch (err) {
        await deleteStagedChunk(cleanStagingKey);
        throw err;
      }

      try {
        return await persistChunkWithGate(request, reply, {
          buffer: staged.buffer,
          contentType: parsed.contentType || staged.contentType,
          expectedHash,
          songId: parsed.songId,
        });
      } finally {
        await deleteStagedChunk(cleanStagingKey);
      }
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to commit staged audio chunk'),
      });
    }
  });

  fastify.post('/chunks', { bodyLimit: MAX_OBJECT_BYTES }, async (request, reply) => {
    try {
      guard.readUser(request);
      let buffer: Buffer;
      let contentType = 'application/octet-stream';
      let expectedHash: string | undefined;
      let bodySongId: string | undefined;

      if (typeof (request as any).isMultipart === 'function' && (request as any).isMultipart()) {
        const file = await request.file();
        if (!file) return reply.status(400).send({ error: 'Chunk file is required' });
        buffer = await file.toBuffer();
        contentType = file.mimetype || contentType;
        const hashHeader = request.headers['x-chunk-blake3'];
        if (typeof hashHeader === 'string' && hashHeader.trim()) expectedHash = hashHeader.trim();
      } else if (Buffer.isBuffer(request.body)) {
        buffer = request.body;
        contentType = (request.headers['content-type'] || contentType).split(';')[0].trim();
        const hashHeader = request.headers['x-chunk-blake3'];
        if (typeof hashHeader === 'string' && hashHeader.trim()) expectedHash = hashHeader.trim();
      } else {
        const parsed = jsonChunkUploadSchema.parse(request.body);
        buffer = Buffer.from(parsed.dataBase64, 'base64');
        contentType = parsed.contentType || contentType;
        expectedHash = parsed.expectedHash;
        bodySongId = parsed.songId;
      }

      const songId = readChunkSongId(request, bodySongId);
      return await persistChunkWithGate(request, reply, { buffer, contentType, expectedHash, songId });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to store audio chunk'),
      });
    }
  });

  fastify.put('/chunks/:hash', { bodyLimit: MAX_OBJECT_BYTES }, async (request, reply) => {
    try {
      guard.readUser(request);
      const { hash } = request.params as { hash: string };
      const expectedHash = normalizeBlake3Hex(hash);
      let buffer: Buffer;
      let contentType = 'application/octet-stream';
      let bodySongId: string | undefined;

      if (Buffer.isBuffer(request.body)) {
        buffer = request.body;
        contentType = (request.headers['content-type'] || contentType).split(';')[0].trim();
      } else if (request.body && typeof request.body === 'object' && 'dataBase64' in (request.body as Record<string, unknown>)) {
        const parsed = jsonChunkUploadSchema.parse(request.body);
        buffer = Buffer.from(parsed.dataBase64, 'base64');
        contentType = parsed.contentType || contentType;
        bodySongId = parsed.songId;
      } else {
        return reply.status(400).send({ error: 'Binary chunk body or dataBase64 payload is required' });
      }

      const songId = readChunkSongId(request, bodySongId);
      return await persistChunkWithGate(request, reply, { buffer, contentType, expectedHash, songId });
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to store audio chunk'),
      });
    }
  });

  fastify.head('/chunks/:hash', async (request, reply) => {
    try {
      const userAddress = guard.readUser(request);
      const { hash } = request.params as { hash: string };
      const songId = readChunkSongId(request);
      const verifiedHash = await assertChunkReadAccess(request, userAddress, hash, songId);
      const meta = await headChunk(verifiedHash);
      if (!meta) return reply.status(404).send();
      reply.header('Cross-Origin-Resource-Policy', 'cross-origin');
      if (!reply.getHeader('access-control-allow-origin')) {
        reply.header('Access-Control-Allow-Origin', '*');
      }
      reply.header('ETag', meta.etag);
      reply.header('Accept-Ranges', 'bytes');
      reply.header('Content-Length', meta.size);
      reply.header('Content-Type', meta.contentType);
      reply.header('Cache-Control', 'public, max-age=31536000, immutable');
      return reply.status(200).send();
    } catch (err: any) {
      return reply.status(err.statusCode || 400).send();
    }
  });

  fastify.get('/chunks/:hash', async (request, reply) => {
    try {
      const userAddress = guard.readUser(request);
      const { hash } = request.params as { hash: string };
      const songId = readChunkSongId(request);
      const verifiedHash = await assertChunkReadAccess(request, userAddress, hash, songId);
      return await serveChunk(request, reply, verifiedHash);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to stream audio chunk'),
      });
    }
  });

  fastify.get('/head/:bucket/*', async (request, reply) => {
    try {
      const userAddress = guard.readUser(request);
      const params = request.params as { bucket: string; '*': string };
      const bucket: R2Bucket = bucketSchema.parse(params.bucket);
      let key: string;
      try {
        key = objectKey(decodeURIComponent((params['*'] || '').replace(/^\/+/, '')));
      } catch (keyErr) {
        request.log.warn({ err: keyErr }, '[StorageRouter] Rejected malformed R2 object key');
        return reply.status(400).send({ error: 'Invalid R2 object key' });
      }
      await assertR2HeadAccess(userAddress, bucket, key);
      const meta = await headR2Object(bucket, key);
      if (!meta) return reply.status(404).send({ error: 'Object not found' });
      if (meta.etag) reply.header('ETag', meta.etag);
      return reply.send(meta);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to inspect storage object'),
      });
    }
  });
};

export const ipfsRouter: FastifyPluginAsync = async (fastify) => {
  fastify.post('/file', async (request, reply) => {
    try {
      guard.readUser(request);
      if (typeof (request as any).isMultipart === 'function' && (request as any).isMultipart()) {
        const file = await request.file();
        if (!file) return reply.status(400).send({ error: 'File upload is required' });
        const buffer = await file.toBuffer();
        const result = await pinFileToIpfs(buffer, {
          filename: file.filename || 'audio.bin',
          contentType: file.mimetype || 'application/octet-stream',
        });
        return reply.status(201).send(result);
      }
      const parsed = pinFileJsonSchema.parse(request.body);
      const buffer = Buffer.from(parsed.dataBase64, 'base64');
      const result = await pinFileToIpfs(buffer, {
        filename: parsed.filename,
        contentType: parsed.contentType,
        name: parsed.name,
        keyvalues: parsed.keyvalues,
      });
      return reply.status(201).send(result);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to pin file'),
      });
    }
  });

  fastify.post('/json', async (request, reply) => {
    try {
      guard.readUser(request);
      const body = request.body as Record<string, unknown> | null;
      const parsed =
        body && typeof body === 'object' && 'content' in body
          ? pinJsonSchema.parse(body)
          : { content: z.record(z.string(), z.unknown()).parse(body) };
      const result = await pinJsonToIpfs(parsed.content, {
        name: parsed.name,
        keyvalues: parsed.keyvalues,
      });
      return reply.status(201).send(result);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to pin metadata'),
      });
    }
  });

  fastify.get(
    '/:cid',
    {
      config: {
        rateLimit: {
          max: 60,
          timeWindow: '1 minute',
        },
      },
    },
    async (request, reply) => {
      try {
        guard.readUser(request);
        const { cid } = request.params as { cid: string };
        if (!isValidCid(cid)) return reply.status(400).send({ error: 'Invalid IPFS CID' });
        const status = await getIpfsStatus(cid);
        return reply.send(status);
      } catch (err: any) {
        if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
        return reply.status(err.statusCode || 500).send({
          error: sanitizeClientError(err, 'Failed to inspect pin status'),
        });
      }
    },
  );

  fastify.delete('/:cid', async (request, reply) => {
    try {
      const userAddress = guard.readUser(request);
      const { cid } = request.params as { cid: string };
      if (!isValidCid(cid)) return reply.status(400).send({ error: 'Invalid IPFS CID' });

      const pair = await getWalletPair(userAddress).catch((err) => {
        request.log.warn({ err }, '[IpfsRouter] Wallet pair lookup failed during unpin check');
        return null;
      });
      if (!pair?.isAdmin) {
        const pinnedSongs = await songDb
          .select({ creator: songs.creator })
          .from(songs)
          .where(eq(songs.metadata_cid, cid))
          .limit(10);
        let isOwner = false;
        for (const song of pinnedSongs) {
          try {
            await guard.checkUserOrPair(userAddress, song.creator);
            isOwner = true;
            break;
          } catch (ownerErr) {
            if (!(ownerErr instanceof RequestError)) {
              request.log.warn({ err: ownerErr }, '[IpfsRouter] Ownership check failed during unpin');
            }
          }
        }
        if (!isOwner) {
          return reply.status(403).send({ error: 'Only the owner of the pinned song or an admin can unpin this CID' });
        }
      }

      const result = await unpinFromIpfs(cid);
      return reply.send(result);
    } catch (err: any) {
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Failed to remove pin'),
      });
    }
  });
};
