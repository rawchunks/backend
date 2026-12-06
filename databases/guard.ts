import type { FastifyRequest } from 'fastify';
import { songSql } from './client.js';
import { RequestError } from './error.js';
import { parseAddress, normalizeAddress } from './address.js';
import { getWalletPair } from './users.js';
import { getSongById } from './songs.js';
import { getCachedTokenIdentity, verifyCachedTokenAddress } from '../credits/token.js';
import { readSignedSessionToken, type Payload } from '../auth/token.js';

export function parseSessionAddressHeader(request: FastifyRequest): string {
  const value = request.headers['x-session-user-address'];
  if (value === undefined) throw new RequestError('userAddress header is required');
  if (typeof value !== 'string') throw new RequestError('Invalid userAddress header');
  try {
    return parseAddress(value).value;
  } catch {
    throw new RequestError('Invalid userAddress header');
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
  } catch {
    throw new RequestError('Invalid userAddress header');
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
  } catch {
    throw new RequestError('Invalid userAddress');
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
    const pair = (await getWalletPair(userParsed.value)) ?? (await getWalletPair(target));
    if (
      !pair ||
      !((userParsed.value === pair.evmAddress || userParsed.value === pair.svmAddress) &&
        (target === pair.evmAddress || target === pair.svmAddress))
    ) {
      throw error;
    }
  }
}

export async function readSong(request: FastifyRequest, songId: string) {
  const userAddress = readUser(request);
  const song = await getSongById(songId);
  if (!song) throw new RequestError('Song not found', 404);
  await checkUserOrPair(userAddress, song.creator);
  return { userAddress, song };
}

export async function readTake(request: FastifyRequest, takeId: string, songId?: string) {
  readUser(request);
  const rows = await songSql`SELECT song_id FROM takes WHERE id = ${takeId} LIMIT 1`;
  if (!rows[0] || (songId && rows[0].song_id !== songId)) throw new RequestError('Take not found', 404);
  return readSong(request, rows[0].song_id);
}

export async function readStem(request: FastifyRequest, stemId: string) {
  readUser(request);
  const rows = await songSql`SELECT song_id FROM stems WHERE id = ${stemId} LIMIT 1`;
  if (!rows[0]) throw new RequestError('Stem not found', 404);
  return readSong(request, rows[0].song_id);
}
