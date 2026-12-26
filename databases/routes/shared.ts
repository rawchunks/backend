import type { FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { RequestError } from '../error.js';
import { parseAddress } from '../address.js';
import { checkUserOrPair, readSong, readUser } from '../guard.js';
import { getSongById } from '../songs.js';
import { isPublicInMode, projectSongs } from '../market.js';
import type { NewSong } from '../schema/songs.js';
import {
  PaymentError,
  extractSessionToken,
  parseComposeToken,
  verifyComposeToken,
} from '../../broker/compose.js';
import { sanitizeClientError } from '../../broker/errors.js';
import { readSignedSessionToken } from '../../auth/token.js';

export const PUBLIC_CACHE_CONTROL = 'public, max-age=15, stale-while-revalidate=60';
export const OWNER_CACHE_CONTROL = 'private, no-store';
export const OWNER_VARY_HEADER = 'x-session-user-address, x-wallet-auth-token, authorization';

export const text = z.string().refine((value) => value.trim().length > 0, 'Value must not be empty');
export const address = text.refine((value) => {
  try {
    parseAddress(value);
    return true;
  } catch (err) {
    if (!(err instanceof Error)) {
      console.warn('[DatabaseRoutes] Unexpected wallet address validation failure:', err);
    }
    return false;
  }
}, 'Invalid wallet address');
export const songIdBody = z.object({ songId: text });

export function isPrivateWorkspacePlaybackContext(request: FastifyRequest): boolean {
  const playbackContext = String(request.headers['x-playback-context'] || '').trim().toLowerCase();
  return playbackContext.startsWith('profile') || playbackContext.startsWith('dashboard');
}

interface Session {
  sub?: string;
  evm?: string;
  svm?: string;
  addresses?: readonly string[];
}

export function extractVerifiedSessionAddresses(request: FastifyRequest): string[] {
  const session = (request as FastifyRequest & { verifiedSession?: Session }).verifiedSession;
  if (!session) return [];
  const raw: unknown[] = [
    ...(Array.isArray(session.addresses) ? session.addresses : []),
    session.sub,
    session.evm,
    session.svm,
  ];
  const out: string[] = [];
  for (const entry of raw) {
    if (typeof entry !== 'string' || !entry.trim()) continue;
    try {
      out.push(parseAddress(entry).value);
    } catch (err) {
      if (!(err instanceof Error && err.message === 'Invalid wallet address')) {
        request.log.warn({ err }, '[DatabaseRoutes] Unexpected address parse failure in verifiedSession');
      }
    }
  }
  return Array.from(new Set(out));
}

export async function isAuthenticatedOwner(request: FastifyRequest, ownerAddress: string): Promise<boolean> {
  const sessionAddrs = extractVerifiedSessionAddresses(request);
  if (sessionAddrs.length > 0) {
    const rawHeader = request.headers['x-session-user-address'];
    if (rawHeader !== undefined) {
      if (typeof rawHeader !== 'string') return false;
      let parsedHeader: string;
      try {
        parsedHeader = parseAddress(rawHeader).value;
      } catch (error) {
        if (error instanceof Error && error.message === 'Invalid wallet address') return false;
        throw error;
      }
      if (!sessionAddrs.includes(parsedHeader)) return false;
    }
    let parsedOwner: string;
    try {
      parsedOwner = parseAddress(ownerAddress).value;
    } catch (error) {
      if (error instanceof Error && error.message === 'Invalid wallet address') return false;
      throw error;
    }
    if (sessionAddrs.includes(parsedOwner)) return true;
    for (const addr of sessionAddrs) {
      try {
        await checkUserOrPair(addr, parsedOwner);
        return true;
      } catch (error) {
        if (error instanceof RequestError || (error instanceof Error && error.message === 'Invalid wallet address')) {
          continue;
        }
        throw error;
      }
    }
    return false;
  }
  if (request.headers['x-session-user-address'] !== undefined) {
    try {
      const userAddress = readUser(request);
      await checkUserOrPair(userAddress, ownerAddress);
      return true;
    } catch (error) {
      if (error instanceof RequestError) return false;
      throw error;
    }
  }
  const token = extractSessionToken(request);
  if (token) {
    const payload = await verifyComposeToken(token);
    if (payload?.sub) {
      try {
        const parsedSub = parseAddress(payload.sub).value;
        await checkUserOrPair(parsedSub, ownerAddress);
        return true;
      } catch (error) {
        if (error instanceof RequestError || (error instanceof Error && error.message === 'Invalid wallet address')) {
          return false;
        }
        throw error;
      }
    }
  }
  const signedSession = readSignedSessionToken(request, ownerAddress);
  if (signedSession?.sub) {
    try {
      await checkUserOrPair(parseAddress(signedSession.sub).value, ownerAddress);
      return true;
    } catch (error) {
      if (error instanceof RequestError || (error instanceof Error && error.message === 'Invalid wallet address')) {
        return false;
      }
      request.log.warn({ err: error }, '[DatabaseRoutes] Signed session owner check failed');
      return false;
    }
  }
  return false;
}

export function resolveViewerAddresses(request: FastifyRequest): string[] {
  const raw = [
    request.headers['x-user-address'],
    request.headers['x-paired-svm-address'],
    request.headers['x-account-address'],
    request.headers['x-session-user-address'],
  ];
  const token = extractSessionToken(request);
  if (token) {
    const parsed = parseComposeToken(token);
    if (parsed?.sub) raw.push(parsed.sub);
  }
  const out: string[] = [];
  for (const entry of raw) {
    if (typeof entry === 'string') {
      for (const part of entry.split(',')) {
        const trimmed = part.trim();
        if (trimmed) out.push(trimmed);
      }
    }
  }
  return Array.from(new Set(out));
}

export async function requireSongReader(request: FastifyRequest, id: string) {
  const song = await getSongById(id);
  if (!song) throw new RequestError('Song not found', 404);
  if (!isPublicInMode(song)) await readSong(request, id, { allowRole: 'viewer', prefetchedSong: song });
  return song;
}

export async function projectOne<T extends Partial<NewSong>>(
  song: T,
  options?: { includePrivateAlbums?: boolean },
) {
  return (await projectSongs([song], options))[0];
}

export function failure(request: FastifyRequest, reply: FastifyReply, error: unknown, message: string) {
  if (error instanceof PaymentError) {
    for (const [name, value] of Object.entries(error.headers)) reply.header(name, value);
    reply.header('access-control-expose-headers', Object.keys(error.headers).join(', '));
    return reply.status(error.statusCode).send(error.body);
  }
  if (error && typeof error === 'object' && 'statusCode' in error && typeof error.statusCode === 'number') {
    if (error.statusCode >= 500) request.log.error(error);
    return reply.status(error.statusCode).send({ error: sanitizeClientError(error, message) });
  }
  if (error instanceof RequestError) {
    if (error.statusCode >= 500) request.log.error(error);
    return reply.status(error.statusCode).send({ error: sanitizeClientError(error, message) });
  }
  request.log.error(error);
  let cause: any = error;
  while (cause?.cause) cause = cause.cause;
  const causeMessage = typeof cause?.message === 'string' ? cause.message : '';
  const invalidAddressMessage =
    causeMessage.startsWith('Invalid wallet address') ||
    causeMessage.startsWith('Wallet pair not found') ||
    causeMessage.startsWith('EVM address must') ||
    causeMessage.startsWith('SVM address must');
  const invalid =
    error instanceof z.ZodError ||
    cause?.code === '23514' ||
    cause?.code === '23502' ||
    cause?.code === '23503' ||
    invalidAddressMessage;
  const status = cause?.code === '23505' ? 409 : invalid ? 400 : 500;
  return reply.status(status).send({
    error: status === 409 ? 'Record conflicts with existing data' : invalid ? 'Invalid request' : message,
  });
}
