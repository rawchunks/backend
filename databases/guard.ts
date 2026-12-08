import type { FastifyRequest } from 'fastify';
import { songSql } from './client.js';
import * as cache from './cache.js';
import { RequestError } from './error.js';
import { parseAddress, normalizeAddress } from './address.js';
import * as dag from './dag.js';
import type { MemberRole } from './schema/members.js';
import { getWalletPair } from './users.js';
import * as songsDb from './songs.js';
import { getSongById } from './songs.js';
import type { Song } from './schema/songs.js';
import { getCachedTokenIdentity, verifyCachedTokenAddress } from '../credits/token.js';
import { readSignedSessionToken, type Payload } from '../auth/token.js';

type WalletPairRecord = Awaited<ReturnType<typeof getWalletPair>>;

const PAIR_CACHE_TTL_MS = 30_000;
const MAX_PAIR_CACHE_ENTRIES = 4_096;
const GUARD_L1_TTL_MS = 30_000;
const pairLru = new Map<string, { value: WalletPairRecord; expiresAt: number }>();

function isPairCacheEnabled(): boolean {
  return !process.env.VITEST || process.env.TEST_CACHE_ENABLED === 'true';
}

export function resetGuardCaches(): void {
  pairLru.clear();
}

async function getCachedWalletPair(address: string): Promise<WalletPairRecord> {
  const key = normalizeAddress(address);
  if (isPairCacheEnabled()) {
    const hit = pairLru.get(key);
    if (hit) {
      if (hit.expiresAt > Date.now()) {
        pairLru.delete(key);
        pairLru.set(key, hit);
        return hit.value;
      }
      pairLru.delete(key);
    }
  }
  const value = await getWalletPair(key);
  if (isPairCacheEnabled()) {
    const expiresAt = Date.now() + PAIR_CACHE_TTL_MS;
    const setEntry = (addr: string) => {
      if (pairLru.has(addr)) {
        pairLru.delete(addr);
      } else if (pairLru.size >= MAX_PAIR_CACHE_ENTRIES) {
        const oldest = pairLru.keys().next().value;
        if (oldest !== undefined) pairLru.delete(oldest);
      }
      pairLru.set(addr, { value, expiresAt });
    };
    setEntry(key);
    if (value?.evmAddress) setEntry(normalizeAddress(value.evmAddress));
    if (value?.svmAddress) setEntry(normalizeAddress(value.svmAddress));
  }
  return value;
}

export function parseSessionAddressHeader(request: FastifyRequest): string {
  const value = request.headers['x-session-user-address'];
  if (value === undefined) throw new RequestError('userAddress header is required');
  if (typeof value !== 'string') throw new RequestError('Invalid userAddress header');
  try {
    return parseAddress(value).value;
  } catch (err) {
    throw new RequestError('Invalid userAddress header', 400);
  }
}

export function readUser(request: FastifyRequest): string {
  const req = request as FastifyRequest & { verifiedSession?: Payload };
  const value = request.headers['x-session-user-address'];

  if (value === undefined) {
    const verified = req.verifiedSession ?? readSignedSessionToken(request);
    if (verified?.sub) {
      return parseAddress(verified.sub).value;
    }
    throw new RequestError('Verified session authentication is required', 401);
  }
  if (typeof value !== 'string') throw new RequestError('Invalid userAddress header');
  let parsed: string;
  try {
    parsed = parseAddress(value).value;
  } catch (err) {
    throw new RequestError('Invalid userAddress header', 400);
  }

  const verified = req.verifiedSession ?? readSignedSessionToken(request, parsed);
  const walletToken = request.headers['x-wallet-auth-token'];
  if (typeof walletToken === 'string' && walletToken.length > 0 && !verifyCachedTokenAddress(walletToken, parsed)) {
    throw new RequestError('userAddress does not belong to authenticated wallet', 403);
  }

  if (verified?.sub) {
    const allowed = [verified.sub, verified.evm, verified.svm]
      .filter((a): a is string => typeof a === 'string' && a.length > 0)
      .map(normalizeAddress);
    if (!allowed.includes(parsed)) {
      throw new RequestError('userAddress does not belong to authenticated session', 403);
    }
    return parsed;
  }

  const hasVerifiedWalletToken =
    typeof walletToken === 'string' &&
    walletToken.length > 0 &&
    Boolean(getCachedTokenIdentity(walletToken, parsed));
  if (hasVerifiedWalletToken) {
    return parsed;
  }

  throw new RequestError('Verified session authentication is required', 401);
}

export function checkUser(userAddress: string, raw: string): void {
  let value: string;
  try {
    value = parseAddress(raw).value;
  } catch (err) {
    throw new RequestError('Invalid userAddress', 400);
  }
  if (value !== userAddress) throw new RequestError('userAddress does not match this resource', 403);
}

export async function checkUserOrPair(userAddress: string, raw: string): Promise<void> {
  try {
    checkUser(userAddress, raw);
  } catch (error) {
    if (!(error instanceof RequestError) || error.statusCode !== 403) throw error;
    const userParsed = parseAddress(userAddress);
    const targetParsed = parseAddress(raw);
    if (userParsed.kind === targetParsed.kind) throw error;
    const target = targetParsed.value;
    const [userPair, targetPair] = await Promise.all([
      getCachedWalletPair(userParsed.value),
      getCachedWalletPair(target),
    ]);
    const pair = userPair ?? targetPair;
    if (
      !pair ||
      !((userParsed.value === pair.evmAddress || userParsed.value === pair.svmAddress) &&
        (target === pair.evmAddress || target === pair.svmAddress))
    ) {
      throw error;
    }
  }
}

export async function readSong(
  request: FastifyRequest,
  songId: string,
  options?: { allowRole?: 'viewer' | 'editor'; prefetchedSong?: Song },
): Promise<{
  userAddress: string;
  song: NonNullable<Awaited<ReturnType<typeof getSongById>>>;
  role: MemberRole;
}> {
  const userAddress = readUser(request);
  const req = request as FastifyRequest & { verifiedSession?: Payload };
  const verified = req.verifiedSession ?? readSignedSessionToken(request);
  const sessionAddrs = verified
    ? [verified.sub, verified.evm, verified.svm]
        .filter((addr): addr is string => typeof addr === 'string' && addr.length > 0)
        .map(normalizeAddress)
    : [];

  // Zero-I/O RAM fast-path: check bounded song read cache / L1 BEFORE triggering Valkey cacheMGet.
  // Owners never populate dag:role/dag:members, so checking cached owner first saves a ~120ms Valkey RTT on every warm request (including warm 409s).
  let ramSong: Song | undefined =
    options?.prefetchedSong && options.prefetchedSong.id === songId
      ? options.prefetchedSong
      : undefined;
  if (!ramSong) {
    const peekSong = Object.hasOwn(songsDb, 'peekSongReadCache') ? songsDb.peekSongReadCache : undefined;
    if (typeof peekSong === 'function') {
      ramSong = peekSong(songId);
    }
    if (!ramSong && Object.hasOwn(cache, 'l1Get') && typeof cache.l1Get === 'function') {
      ramSong = cache.l1Get<Song>(`songs:id:${songId}`);
    }
  }
  if (ramSong) {
    const ramCreatorNorm = normalizeAddress(ramSong.creator);
    if (ramCreatorNorm === userAddress || sessionAddrs.includes(ramCreatorNorm)) {
      return { userAddress, song: ramSong, role: 'owner' };
    }
  }

  // Collapse cold-L1 song + role + member Valkey reads into a single MGET RTT when role fallback is enabled.
  if (
    !ramSong &&
    options?.allowRole &&
    typeof cache.cacheMGet === 'function' &&
    typeof dag.dagRoleCacheKey === 'function' &&
    typeof dag.dagMembersCacheKey === 'function'
  ) {
    await cache.cacheMGet(
      [
        `songs:id:${songId}`,
        dag.dagRoleCacheKey(songId, userAddress),
        dag.dagMembersCacheKey(songId),
      ],
      GUARD_L1_TTL_MS,
    );
  }

  const song = ramSong ?? (await getSongById(songId));
  if (!song) throw new RequestError('Song not found', 404);

  // Zero-I/O owner fast-path: signed JWT already carries the user's verified EVM + SVM addresses.
  const creatorNorm = normalizeAddress(song.creator);
  if (creatorNorm === userAddress || sessionAddrs.includes(creatorNorm)) {
    return { userAddress, song, role: 'owner' };
  }

  try {
    await checkUserOrPair(userAddress, song.creator);
    return { userAddress, song, role: 'owner' };
  } catch (ownerErr) {
    if (!options?.allowRole) throw ownerErr;
    const memberRole = await dag.getMemberRole(songId, userAddress, sessionAddrs, song).catch((err) => {
      console.warn(`[Guard] Member role lookup failed for song=${songId}:`, err instanceof Error ? err.message : err);
      return null;
    });
    if (!memberRole) throw ownerErr;
    if (options.allowRole === 'editor' && memberRole === 'viewer') {
      throw new RequestError('Viewers have read-only access to this song', 403);
    }
    return { userAddress, song, role: memberRole };
  }
}

export async function readTake(
  request: FastifyRequest,
  takeId: string,
  songId?: string,
  options?: { allowRole?: 'viewer' | 'editor' },
) {
  readUser(request);
  const rows = await songSql`SELECT song_id FROM takes WHERE id = ${takeId} LIMIT 1`;
  if (!rows[0] || (songId && rows[0].song_id !== songId)) throw new RequestError('Take not found', 404);
  return readSong(request, rows[0].song_id, options);
}

export async function readStem(
  request: FastifyRequest,
  stemId: string,
  options?: { allowRole?: 'viewer' | 'editor' },
) {
  readUser(request);
  const rows = await songSql`SELECT song_id FROM stems WHERE id = ${stemId} LIMIT 1`;
  if (!rows[0]) throw new RequestError('Stem not found', 404);
  return readSong(request, rows[0].song_id, options);
}
