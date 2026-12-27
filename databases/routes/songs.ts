import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { RequestError } from '../error.js';
import { normalizeAddress, parseAddress } from '../address.js';
import { checkUserOrPair, readSong, readTake, readUser } from '../guard.js';
import { resolveIdentityAddresses } from '../users.js';
import {
  buildRemixDraft,
  copySong,
  createSong,
  deleteSong,
  getFullSongProject,
  getSongById,
  listSongsByCreator,
  updateSong,
} from '../songs.js';
import * as songsModule from '../songs.js';
import {
  getMarketFolds,
  isPublicInMode,
  listAllSongs,
  projectSongs,
  queryPublicSongs,
  type Folds,
} from '../market.js';
import * as marketModule from '../market.js';
import { incrementSongPlay } from '../social.js';
import { listStemsBySong } from '../stems.js';
import { deleteTake, listTakesBySong } from '../takes.js';
import { ensureGenreCovers } from '../genres.js';
import { verifyOnChainRemixLicense } from '../chain.js';
import { recordSongEarning } from '../earnings/ledger.js';
import { isPublishedState, type NewSong } from '../schema/songs.js';
import { getNetworkMode } from '../../broker/chains.js';
import { instrumentTagsSchema } from '../../options/tags.js';
import { computeCreatorShare, type Config } from '../../broker/pricing.js';
import { extractSessionToken, verifyComposeToken } from '../../broker/compose.js';
import { requireSessionPayment } from '../../broker/payment.js';
import { settleStreamCheckpoint } from '../../broker/playback.js';
import { readSignedSessionToken } from '../../auth/token.js';
import { licensesStore } from '../../licenses/store.js';
import { parseR2Url } from '../../storage/bucket.js';
import { filterInFlightUrls, playableUrl, waitForInFlightAudio } from '../../storage/r2.js';
import {
  OWNER_CACHE_CONTROL,
  OWNER_VARY_HEADER,
  PUBLIC_CACHE_CONTROL,
  address,
  extractVerifiedSessionAddresses,
  failure,
  isAuthenticatedOwner,
  isPrivateWorkspacePlaybackContext,
  projectOne,
  requireSongReader,
  resolveViewerAddresses,
  text,
} from './shared.js';

const integerQuery = (minimum: number) =>
  z
    .string()
    .regex(/^\d+$/)
    .transform(Number)
    .refine((value) => Number.isSafeInteger(value) && value >= minimum);

const listQuery = z.object({
  creator: z.string().optional(),
  limit: integerQuery(1).optional(),
  offset: integerQuery(0).optional(),
  sort: z.enum(['new', 'popular']).optional(),
  genre: z.string().optional(),
  search: z.string().optional(),
  sinceMinutes: integerQuery(1).optional(),
  paginated: z.string().optional(),
});

const songPatch = z
  .object({
    title: text.optional(),
    version: z.number().int().positive().optional(),
    licenses: z.number().int().nonnegative().optional(),
    stream_price: z.number().finite().nonnegative().optional(),
    license_price: z.number().finite().nonnegative().optional(),
    duration: z.number().finite().nonnegative().nullable().optional(),
    tags: z.array(z.string()).optional(),
    genres: z.array(z.string()).optional(),
    production: z.array(z.string()).optional(),
    mood: z.array(z.string()).optional(),
    vocal: z.array(z.string()).optional(),
    instruments: instrumentTagsSchema.optional(),
    metadata_cid: z.string().nullable().optional(),
    image: z.string().nullable().optional(),
    video: z.string().nullable().optional(),
    public: z.boolean().optional(),
    network: text.nullable().optional(),
    chain_song_id: text.nullable().optional(),
    tx_hash: text.nullable().optional(),
  })
  .strict()
  .refine((data) => Object.keys(data).length > 0, 'At least one song field is required');

const EDITING_PREFIXES = ['stems/', 'sections/', 'edits/', 'sources/'] as const;
const IN_FLIGHT_WINDOW_MS = 10 * 60 * 1000;

export function resolveInFlightRoutePrefix(url: string): '/api/generation/audio' | '/api/editing/audio' | null {
  const parsed = parseR2Url(url);
  if (!parsed) return null;
  if (parsed.bucket === 'songs' && parsed.key.startsWith('generated/')) {
    const segments = parsed.key.split('/');
    if (segments.length === 3 && segments[1].length === 64 && segments[2].endsWith('.wav')) {
      return '/api/generation/audio';
    }
    return null;
  }
  const lower = parsed.key.toLowerCase();
  if (
    parsed.bucket === 'versions' &&
    EDITING_PREFIXES.some((prefix) => parsed.key.startsWith(prefix)) &&
    (lower.endsWith('.wav') || lower.endsWith('.flac'))
  ) {
    return '/api/editing/audio';
  }
  return null;
}

function parseTimestampMs(value: unknown): number | null {
  if (value instanceof Date) {
    const ms = value.getTime();
    return Number.isFinite(ms) ? ms : null;
  }
  if (typeof value === 'string' || typeof value === 'number') {
    const ms = new Date(value).getTime();
    return Number.isFinite(ms) ? ms : null;
  }
  return null;
}

function shouldCheckInFlightProject(
  song: { created_at?: unknown; published_at?: unknown } | null | undefined,
  stems: ReadonlyArray<{ created_at?: unknown }>,
  takes: ReadonlyArray<{ created_at?: unknown }>,
  isPrivateRead: boolean,
): boolean {
  if (isPrivateRead) return true;
  const now = Date.now();
  const songCreatedMs = parseTimestampMs(song?.created_at);
  if (songCreatedMs === null || now - songCreatedMs <= IN_FLIGHT_WINDOW_MS) return true;
  const publishedMs = parseTimestampMs(song?.published_at);
  if (publishedMs !== null && now - publishedMs <= IN_FLIGHT_WINDOW_MS) return true;
  for (const stem of stems) {
    const ms = parseTimestampMs(stem?.created_at);
    if (ms === null || now - ms <= IN_FLIGHT_WINDOW_MS) return true;
  }
  for (const take of takes) {
    const ms = parseTimestampMs(take?.created_at);
    if (ms === null || now - ms <= IN_FLIGHT_WINDOW_MS) return true;
  }
  return false;
}

async function resolveInFlightProjectUrls(urls: Iterable<string | null | undefined>): Promise<Set<string>> {
  if (typeof filterInFlightUrls !== 'function' || typeof playableUrl !== 'function') {
    return new Set();
  }
  const candidates: string[] = [];
  for (const url of urls) {
    if (typeof url === 'string' && url && resolveInFlightRoutePrefix(url)) {
      candidates.push(url);
    }
  }
  if (candidates.length === 0) return new Set();
  return filterInFlightUrls(candidates);
}

function presentInFlightUrl<T extends string | null | undefined>(url: T, inFlight: ReadonlySet<string>): T {
  if (typeof url !== 'string' || !url || !inFlight.has(url)) return url;
  const prefix = resolveInFlightRoutePrefix(url);
  if (!prefix) return url;
  return playableUrl(url, prefix, inFlight) as T;
}

async function applyOffChainLicenseSupply<T extends { id?: string; licenses?: number | null }>(songs: T[]): Promise<T[]> {
  const candidates = songs.filter(
    (s): s is T & { id: string; licenses: number } =>
      typeof s?.id === 'string' && s.id.length > 0 && typeof s.licenses === 'number' && s.licenses > 0,
  );
  if (candidates.length === 0) return songs;
  const counts = await licensesStore()
    .countLicensesForSongs(
      getNetworkMode(),
      candidates.map((s) => s.id),
    )
    .catch(() => new Map<string, number>());
  if (counts.size === 0) return songs;
  return songs.map((song) => {
    const sold = song?.id ? counts.get(song.id) ?? 0 : 0;
    if (sold <= 0 || typeof song.licenses !== 'number') return song;
    return {
      ...song,
      licenses: Math.max(0, song.licenses - sold),
      offchain_licenses_sold: sold,
    };
  });
}

export async function projectFolds(folds: Folds) {
  const uniqueById = new Map<string, Folds['newReleases']['songs'][number]>();
  const collect = (list: Folds['newReleases']['songs']) => {
    for (const song of list) {
      if (song?.id && !uniqueById.has(song.id)) {
        uniqueById.set(song.id, song);
      }
    }
  };
  collect(folds.newReleases.songs);
  collect(folds.popular.songs);
  for (const group of folds.genres) collect(group.songs);
  for (const group of folds.creators) collect(group.songs);

  const uniqueSongs = Array.from(uniqueById.values());
  const rawProjectedList = uniqueSongs.length > 0 ? await marketModule.projectSongs(uniqueSongs) : [];
  const projectedList = await applyOffChainLicenseSupply(rawProjectedList);
  type Projected = (typeof projectedList)[number];
  const projectedById = new Map<string, Projected>();
  for (let i = 0; i < uniqueSongs.length; i++) {
    const songId = uniqueSongs[i].id;
    const projected = projectedList[i];
    if (songId && projected) {
      projectedById.set(songId, projected);
    }
  }

  const rehydrate = (list: Folds['newReleases']['songs']): Projected[] => {
    const out: Projected[] = [];
    for (const song of list) {
      const hit = song?.id ? projectedById.get(song.id) : undefined;
      if (hit) out.push(hit);
    }
    return out;
  };

  return {
    ...folds,
    newReleases: { ...folds.newReleases, songs: rehydrate(folds.newReleases.songs) },
    popular: { ...folds.popular, songs: rehydrate(folds.popular.songs) },
    genres: folds.genres.map((group) => ({ ...group, songs: rehydrate(group.songs) })),
    creators: folds.creators.map((group) => ({ ...group, songs: rehydrate(group.songs) })),
  };
}

export async function resolveSongStreamPayment(request: FastifyRequest): Promise<Config | null> {
  const { id } = request.params as { id: string };
  const song = await getSongById(id);
  if (!song) {
    throw new RequestError('Song not found', 404);
  }
  (request as any).song = song;

  const creator = normalizeAddress(song.creator);
  const publicInMode = isPublicInMode(song);
  let verifiedCreator = false;
  const sessionAddrs = extractVerifiedSessionAddresses(request);
  if (sessionAddrs.length > 0) {
    if (sessionAddrs.includes(creator)) {
      verifiedCreator = true;
    } else {
      for (const addr of sessionAddrs) {
        try {
          await checkUserOrPair(addr, song.creator);
          verifiedCreator = true;
          break;
        } catch (err) {
          if (!(err instanceof RequestError && err.statusCode === 403)) {
            request.log.warn({ err }, '[SongRoutes] Creator pair check failed for verifiedSession');
          }
        }
      }
    }
    if (verifiedCreator && !request.headers['x-session-user-address']) {
      request.headers['x-session-user-address'] = sessionAddrs[0];
    }
  } else if (typeof request.headers['x-wallet-auth-token'] === 'string' && request.headers['x-wallet-auth-token'].trim().length > 0) {
    const { authenticate } = await import('../../credits/auth.js');
    const identity = await authenticate(request);
    if (identity.addresses.includes(creator)) verifiedCreator = true;
  } else {
    const token = extractSessionToken(request);
    const payload = token ? await verifyComposeToken(token) : null;
    if (payload?.sub) {
      const sub = normalizeAddress(payload.sub);
      let isCreator = sub === creator;
      if (!isCreator) {
        try {
          await checkUserOrPair(sub, song.creator);
          isCreator = true;
        } catch (err) {
          if (!(err instanceof RequestError && err.statusCode === 403)) {
            request.log.warn({ err }, '[SongRoutes] Creator pair check failed for compose token');
          }
        }
      }
      if (isCreator) {
        request.headers['x-session-user-address'] = payload.sub;
        verifiedCreator = true;
      }
    } else {
      const signedSession = readSignedSessionToken(request, song.creator);
      if (signedSession?.sub) {
        try {
          await checkUserOrPair(parseAddress(signedSession.sub).value, song.creator);
          verifiedCreator = true;
        } catch (err) {
          if (!(err instanceof RequestError && err.statusCode === 403)) {
            request.log.warn({ err }, '[SongRoutes] Creator pair check failed for signed session');
          }
        }
      }
    }
  }
  if (verifiedCreator) return null;
  if (!publicInMode) {
    await readSong(request, song.id, { allowRole: 'viewer', prefetchedSong: song });
    return null;
  }
  if (typeof song.stream_price !== 'number' || !Number.isFinite(song.stream_price) || song.stream_price < 0) {
    throw new RequestError('Streaming price or duration unavailable', 503);
  }
  const rate = Math.round(song.stream_price * 1000000);
  const durationSec = song.duration && song.duration > 0 ? song.duration : 180;
  const durationMs = Math.ceil(durationSec * 1000);
  if (!Number.isSafeInteger(rate) || rate < 0 || !Number.isSafeInteger(durationMs) || durationMs <= 0) {
    throw new RequestError('Streaming price or duration unavailable', 503);
  }
  if (!rate) return null;
  return {
    amountWei: String((BigInt(rate) * BigInt(durationMs) + 59999n) / 60000n),
    priceUsd: song.stream_price,
    durationMs,
    action: 'stream-playback',
    creatorAddress: song.creator,
  };
}

export const songRoutes: FastifyPluginAsync = async (app) => {
  app.get('/songs', async (request, reply) => {
    try {
      const query = listQuery.parse(request.query);
      if (query.creator && !query.paginated && !query.sort && !query.genre && !query.search) {
        address.parse(query.creator);
        await checkUserOrPair(readUser(request), query.creator);
        const rows =
          query.limit === undefined && query.offset === undefined
            ? await listSongsByCreator(query.creator)
            : await listSongsByCreator(query.creator, query.limit, query.offset);
        const projected = await projectSongs(rows, { includePrivateAlbums: true });
        if (typeof filterInFlightUrls === 'function' && typeof playableUrl === 'function') {
          const candidates: string[] = [];
          const scanLimit = projected.length <= 20 ? projected.length : 10;
          for (let i = 0; i < scanLimit; i++) {
            const url = projected[i]?.url;
            if (typeof url !== 'string' || !url) continue;
            const parsed = parseR2Url(url);
            if (parsed?.bucket === 'songs' && parsed.key.startsWith('generated/')) {
              const segments = parsed.key.split('/');
              if (segments.length === 3 && segments[1].length === 64 && segments[2].endsWith('.wav')) {
                candidates.push(url);
              }
            }
          }
          if (candidates.length > 0) {
            const inFlight = await filterInFlightUrls(candidates);
            if (inFlight.size > 0) {
              return reply.send(
                projected.map((song) =>
                  typeof song.url === 'string' && inFlight.has(song.url)
                    ? { ...song, url: playableUrl(song.url, '/api/generation/audio', inFlight) }
                    : song,
                ),
              );
            }
          }
        }
        return reply.send(projected);
      }
      if (query.paginated === 'true' || query.sort || query.genre || query.search || query.sinceMinutes) {
        reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
        const result = await queryPublicSongs({
          sort: query.sort,
          limit: query.limit,
          offset: query.offset,
          creator: query.creator,
          genre: query.genre,
          search: query.search,
          sinceMinutes: query.sinceMinutes,
        });
        const items = await applyOffChainLicenseSupply(await projectSongs(result.items));
        return reply.send(query.paginated === 'true' ? { ...result, items } : items);
      }
      reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
      const rows =
        query.limit === undefined && query.offset === undefined
          ? await listAllSongs()
          : await listAllSongs(query.limit, query.offset);
      return reply.send(await applyOffChainLicenseSupply(await projectSongs(rows)));
    } catch (error) {
      return failure(request, reply, error, 'Failed to list songs');
    }
  });

  app.get('/songs/new', async (request, reply) => {
    try {
      reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
      const query = listQuery.parse(request.query);
      const result = await queryPublicSongs({
        sort: 'new',
        limit: query.limit ?? 20,
        offset: query.offset ?? 0,
        creator: query.creator,
        genre: query.genre,
        search: query.search,
        sinceMinutes: query.sinceMinutes,
      });
      return reply.send({ ...result, items: await applyOffChainLicenseSupply(await projectSongs(result.items)) });
    } catch (error) {
      return failure(request, reply, error, 'Failed to list new songs');
    }
  });

  app.get('/songs/popular', async (request, reply) => {
    try {
      reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
      const query = listQuery.parse(request.query);
      const result = await queryPublicSongs({
        sort: 'popular',
        limit: query.limit ?? 20,
        offset: query.offset ?? 0,
        creator: query.creator,
        genre: query.genre,
        search: query.search,
      });
      return reply.send({ ...result, items: await applyOffChainLicenseSupply(await projectSongs(result.items)) });
    } catch (error) {
      return failure(request, reply, error, 'Failed to list popular songs');
    }
  });

  app.get('/market/folds', async (request, reply) => {
    try {
      reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
      const { limit, windowMinutes } = request.query as { limit?: string; windowMinutes?: string };
      const foldLimit = limit ? Math.min(Math.max(Number(limit) || 50, 4), 100) : 50;
      const winMin = windowMinutes ? Number(windowMinutes) || 60 : 60;
      const folds = await getMarketFolds(foldLimit, winMin);
      return reply.send(await projectFolds(folds));
    } catch (error) {
      return failure(request, reply, error, 'Failed to load market folds');
    }
  });

  app.get('/genres/covers', async (request, reply) => {
    try {
      reply.header('Cache-Control', 'public, max-age=300, stale-while-revalidate=3600');
      const { genres } = request.query as { genres?: string | string[] };
      const rawList = (
        Array.isArray(genres) ? genres : typeof genres === 'string' ? genres.split(',') : []
      ).slice(0, 24);
      const covers = await ensureGenreCovers(rawList, { restrictGenerationToKnown: true });
      return reply.send({ covers });
    } catch (error) {
      return failure(request, reply, error, 'Failed to load genre covers');
    }
  });

  app.post('/songs/:id/play', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      if (isPrivateWorkspacePlaybackContext(request)) {
        const existing = await getSongById(id);
        if (!existing) return reply.status(404).send({ error: 'Song not found' });
        return reply.send({
          id: existing.id,
          plays: existing.plays ?? 0,
          last_played_at: existing.last_played_at,
          skipped: true,
        });
      }
      const viewerAddresses = resolveViewerAddresses(request);
      const fallbackViewer =
        (request.headers['cf-connecting-ip'] as string | undefined) || request.ip || undefined;
      const updated = await incrementSongPlay(
        id,
        viewerAddresses.length > 0 ? viewerAddresses : fallbackViewer,
      );
      if (!updated) return reply.status(404).send({ error: 'Song not found' });
      return reply.send({
        id: updated.id,
        plays: updated.plays ?? 0,
        last_played_at: updated.last_played_at,
      });
    } catch (error) {
      return failure(request, reply, error, 'Failed to record song play');
    }
  });

  app.get('/songs/:id', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const creator =
        typeof (request.query as { creator?: string })?.creator === 'string'
          ? (request.query as { creator?: string }).creator!.trim()
          : undefined;
      let existing = await getSongById(id);
      if (!existing && typeof marketModule.getSongByTitleSlug === 'function') {
        existing = await marketModule.getSongByTitleSlug(id, creator);
      }
      if (!existing) return reply.status(404).send({ error: 'Song not found' });
      let viewerIsOwner = false;
      let isPrivateRead = false;
      if (!isPublicInMode(existing)) {
        const access = await readSong(request, existing.id, { allowRole: 'viewer', prefetchedSong: existing });
        viewerIsOwner = (access.role ?? 'owner') === 'owner';
        isPrivateRead = true;
      } else {
        viewerIsOwner = await isAuthenticatedOwner(request, existing.creator);
      }
      reply.header('Vary', OWNER_VARY_HEADER);
      if (viewerIsOwner || isPrivateRead) {
        reply.header('Cache-Control', OWNER_CACHE_CONTROL);
      } else {
        reply.header('Cache-Control', 'public, max-age=30, stale-while-revalidate=120');
      }
      const project = await getFullSongProject(existing.id);
      if (!project?.song) return reply.status(404).send({ error: 'Song not found' });
      const [projectedSong] = await projectSongs([project.song], {
        includePrivateAlbums: viewerIsOwner,
        ...(project.song.id
          ? { takesBySong: new Map([[project.song.id, project.takes ?? []]]) }
          : {}),
      });
      const [song] = projectedSong ? await applyOffChainLicenseSupply([projectedSong]) : [projectedSong];
      const inFlight = shouldCheckInFlightProject(
        project.song,
        project.stems ?? [],
        project.takes ?? [],
        isPrivateRead,
      )
        ? await resolveInFlightProjectUrls([
            song?.url,
            ...(project.stems ?? []).map((stem) => stem.url),
            ...(project.takes ?? []).map((take) => take.url),
          ])
        : new Set<string>();
      if (
        typeof song?.url === 'string' &&
        inFlight.has(song.url) &&
        resolveInFlightRoutePrefix(song.url) === '/api/editing/audio'
      ) {
        if (typeof waitForInFlightAudio === 'function') {
          await waitForInFlightAudio(song.url);
        }
        inFlight.delete(song.url);
      }
      if (inFlight.size > 0) {
        return reply.send({
          ...project,
          song: song && typeof song.url === 'string' ? { ...song, url: presentInFlightUrl(song.url, inFlight) } : song,
          stems: (project.stems ?? []).map((stem) =>
            typeof stem.url === 'string' && inFlight.has(stem.url)
              ? { ...stem, url: presentInFlightUrl(stem.url, inFlight) }
              : stem,
          ),
          takes: (project.takes ?? []).map((take) =>
            typeof take.url === 'string' && inFlight.has(take.url)
              ? { ...take, url: presentInFlightUrl(take.url, inFlight) }
              : take,
          ),
        });
      }
      return reply.send({
        ...project,
        song,
      });
    } catch (error) {
      return failure(request, reply, error, 'Failed to retrieve song');
    }
  });

  const streamSongHandler = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const { id } = request.params as { id: string };
      const song = (request as any).song || (await getSongById(id));
      if (!song) return reply.status(404).send({ error: 'Song not found' });

      const isCreator = reply.getHeader('x-creator-exempt') === 'true';
      const paymentIntentId = (request as any).paymentIntentId || null;

      if (!isCreator && (typeof song.stream_price !== 'number' || !Number.isFinite(song.stream_price) || song.stream_price < 0)) {
        return reply.status(503).send({ error: 'Streaming price or duration unavailable' });
      }

      if (typeof waitForInFlightAudio === 'function' && song.url) {
        await waitForInFlightAudio(song.url);
      }

      if (request.headers.accept?.includes('application/json')) {
        const streamPrice = isCreator ? 0 : song.stream_price;
        return reply.send({
          id: song.id,
          title: song.title,
          url: song.url,
          duration: song.duration,
          creator: song.creator,
          isCreator,
          paymentIntentId,
          streamPriceUsd: streamPrice,
          streamPriceWei: isCreator ? '0' : Math.round(streamPrice * 1_000_000).toString(),
        });
      }

      return reply.redirect(song.url);
    } catch (error) {
      return failure(request, reply, error, 'Failed to stream song');
    }
  };

  const streamCheckpointHandler = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const { id } = request.params as { id: string };
      const listenedSeconds = (request.body as any)?.listenedSeconds;
      if (
        typeof listenedSeconds !== 'number' ||
        !Number.isFinite(listenedSeconds) ||
        listenedSeconds < 0 ||
        ((request.body as any)?.terminal !== undefined && typeof (request.body as any)?.terminal !== 'boolean')
      ) {
        throw new RequestError('Invalid playback checkpoint', 400);
      }
      const isPrivateWorkspacePlayback = isPrivateWorkspacePlaybackContext(request);
      const viewerAddresses = resolveViewerAddresses(request);
      const viewer =
        (request.headers['x-user-address'] as string | undefined) ||
        (request.headers['x-session-user-address'] as string | undefined) ||
        request.ip;

      const intentId = String((request.body as any)?.paymentIntentId || '');
      const song = await getSongById(id);
      if (!song) return reply.status(404).send({ error: 'Song not found' });

      if (intentId.startsWith('crd:')) {
        if (process.env.CREDITS_ENABLED !== 'true') {
          return reply.status(503).send({ error: 'Credits unavailable' });
        }
        const { authenticate, resolveCreditOwner } = await import('../../credits/auth.js');
        const { creditStore } = await import('../../credits/store.js');
        const hasWalletToken =
          typeof request.headers['x-wallet-auth-token'] === 'string' &&
          request.headers['x-wallet-auth-token'].trim().length > 0;
        const identity = hasWalletToken ? await authenticate(request) : await resolveCreditOwner(request);
        const result = await creditStore().settleCreditStreamCheckpoint({
          holdId: intentId,
          owner: identity.owner,
          songId: id,
          listenedSeconds,
          terminal: (request.body as any)?.terminal === true,
        });

        if (listenedSeconds >= 10 && !isPrivateWorkspacePlayback) {
          await incrementSongPlay(
            id,
            viewerAddresses.length > 0 ? viewerAddresses : identity.addresses,
          ).catch(() => {});
        }

        if (BigInt(result.billedWei) > 0n) {
          void recordSongEarning({
            id: `crd:${intentId}`,
            songId: id,
            creator: song.creator,
            network: 'credits',
            kind: 'stream',
            grossAtomics: BigInt(result.billedWei),
            creatorAtomics: BigInt(result.creatorRoyaltiesWei),
            streamedMs: Math.round(result.acceptedListenedSeconds * 1000),
            txHash: null,
            payer: identity.userAddress,
          }).catch(() => {});
        }

        return reply.status(200).send({ success: true, result });
      }

      const body = request.body as { paymentIntentId?: string; listenedSeconds?: number } | undefined;
      const paymentIntentId = body?.paymentIntentId;
      if (!paymentIntentId) {
        return reply.status(400).send({ error: 'paymentIntentId is required for stream checkpoint' });
      }

      const network = request.headers['x-network-id'] as string;
      if (!network) throw new RequestError('x-network-id is required', 400);

      const result = await settleStreamCheckpoint({
        paymentIntentId,
        network,
        listenedSeconds,
        token: extractSessionToken(request) || undefined,
        songId: id,
        terminal: (request.body as any)?.terminal === true,
      });

      if (listenedSeconds >= 10 && !isPrivateWorkspacePlayback) {
        await incrementSongPlay(id, viewerAddresses.length > 0 ? viewerAddresses : viewer || paymentIntentId).catch(
          () => {},
        );
      }

      for (const [name, value] of Object.entries(result.headers || {})) reply.header(name, value);
      reply.header('access-control-expose-headers', Object.keys(result.headers || {}).join(', '));
      return reply
        .status(result.status === 'queued' || result.status === 'submitted' ? 202 : 200)
        .send({ success: true, result });
    } catch (error) {
      return failure(request, reply, error, 'Failed to settle stream checkpoint');
    }
  };

  app.get('/songs/:id/stream', { preHandler: [requireSessionPayment(resolveSongStreamPayment, { metered: true })] }, streamSongHandler);
  app.get('/stream/:id', { preHandler: [requireSessionPayment(resolveSongStreamPayment, { metered: true })] }, streamSongHandler);
  app.post('/songs/:id/stream/checkpoint', streamCheckpointHandler);
  app.post('/stream/:id/checkpoint', streamCheckpointHandler);

  app.get('/songs/:id/stems', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      await requireSongReader(request, id);
      const stems = await listStemsBySong(id);
      const inFlight = await resolveInFlightProjectUrls(stems.map((stem) => stem.url));
      return reply.send(
        inFlight.size > 0
          ? stems.map((stem) =>
              typeof stem.url === 'string' && inFlight.has(stem.url)
                ? { ...stem, url: presentInFlightUrl(stem.url, inFlight) }
                : stem,
            )
          : stems,
      );
    } catch (error) {
      return failure(request, reply, error, 'Failed to retrieve stems');
    }
  });

  app.patch('/songs/:id', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      await readSong(request, id);
      const { network, chain_song_id, tx_hash, ...rest } = songPatch.parse(request.body);
      const mode = getNetworkMode();
      const patch: Partial<NewSong> = {
        ...rest,
        ...(network !== undefined ? { [mode]: network } : {}),
        ...(chain_song_id !== undefined ? { chain_song_id: chain_song_id ? { [mode]: chain_song_id } : null } : {}),
        ...(tx_hash !== undefined ? { tx_hash: tx_hash ? { [mode]: tx_hash } : null } : {}),
      };
      const updated = await updateSong(id, patch);
      return updated
        ? reply.send(await projectOne(updated, { includePrivateAlbums: true }))
        : reply.status(404).send({ error: 'Song not found' });
    } catch (error) {
      return failure(request, reply, error, 'Failed to update song');
    }
  });

  app.post('/songs/:id/remix', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const creator = readUser(request);
      const source = await requireSongReader(request, id);
      const mode = getNetworkMode();
      const sourceNetwork = source[mode];
      const sourceChainSongId = source.chain_song_id?.[mode];
      if (source.source || source.is_remix) throw new RequestError('Remixes cannot be remixed', 409);
      if (!sourceChainSongId || !sourceNetwork || !source.url) {
        throw new RequestError('The source song has not been minted', 409);
      }
      const isSourceOwner = await checkUserOrPair(creator, source.creator).then(
        () => true,
        () => false,
      );
      let licensedAddress = normalizeAddress(creator);
      let usedOffChainLicense = false;
      if (!isSourceOwner) {
        const callerAddresses = await resolveIdentityAddresses(creator).catch(() => [creator]);
        const candidates = Array.from(new Set([creator, ...callerAddresses]));
        const offChainLicensed = await licensesStore()
          .hasOffChainLicense(mode, source.id, candidates)
          .catch(() => false);
        const onChainLicensed = offChainLicensed
          ? false
          : await verifyOnChainRemixLicense(
              sourceNetwork,
              sourceChainSongId,
              candidates,
            );
        if (!offChainLicensed && !onChainLicensed) {
          throw new RequestError('A purchased license is required to remix this song', 403);
        }
        usedOffChainLicense = offChainLicensed;
        const normalizedCandidates = candidates.map(normalizeAddress);
        licensedAddress =
          (sourceNetwork.startsWith('solana:')
            ? normalizedCandidates.find((a) => !a.startsWith('0x'))
            : normalizedCandidates.find((a) => a.startsWith('0x'))) ?? normalizeAddress(creator);
      }
      const ensureOnly = Boolean((request.body as { ensureOnly?: boolean } | null | undefined)?.ensureOnly);
      if (ensureOnly) {
        const existingSongs = (await listSongsByCreator(creator)) || [];
        const existing = existingSongs.find((s) => s.source === source.id);
        if (existing) {
          return reply.status(200).send(await projectOne(existing, { includePrivateAlbums: true }));
        }
      }
      const song = await createSong(
        buildRemixDraft(source, creator, {
          parentChainSongId: sourceChainSongId,
          mode,
          network: sourceNetwork,
        }),
      );
      if (!isSourceOwner && !usedOffChainLicense && typeof source.license_price === 'number' && source.license_price > 0 && sourceNetwork) {
        const gross = BigInt(Math.round(source.license_price * 1_000_000));
        void recordSongEarning({
          id: `lic:${mode}:${source.id}:${licensedAddress}`,
          songId: source.id,
          creator: source.creator,
          network: sourceNetwork,
          kind: 'license',
          grossAtomics: gross,
          creatorAtomics: computeCreatorShare(gross),
          streamedMs: 0n,
          txHash: null,
          payer: licensedAddress,
        }).catch(() => {});
      }
      return reply.status(201).send(await projectOne(song, { includePrivateAlbums: true }));
    } catch (error) {
      return failure(request, reply, error, 'Could not create remix');
    }
  });

  app.delete('/songs/:id', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      await readSong(request, id);
      const licensees = Array.isArray((request.body as { licensees?: string[] } | null | undefined)?.licensees)
        ? (request.body as { licensees: string[] }).licensees
        : undefined;
      if (!licensees && typeof songsModule.preserveLicensedRemixesBeforeDelete === 'function') {
        await songsModule.preserveLicensedRemixesBeforeDelete(id);
      }
      return (await (licensees ? deleteSong(id, licensees) : deleteSong(id)))
        ? reply.send({ success: true, id })
        : reply.status(404).send({ error: 'Song not found' });
    } catch (error) {
      return failure(request, reply, error, 'Failed to delete song');
    }
  });

  app.post('/songs/:id/version', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      await readSong(request, id);
      return reply.status(201).send(await projectOne(await copySong(id), { includePrivateAlbums: true }));
    } catch (error) {
      return failure(request, reply, error, 'Could not open a song version');
    }
  });

  app.get('/songs/:id/takes', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      await requireSongReader(request, id);
      const takes = await listTakesBySong(id);
      const inFlight = await resolveInFlightProjectUrls(takes.map((take) => take.url));
      return reply.send(
        inFlight.size > 0
          ? takes.map((take) =>
              typeof take.url === 'string' && inFlight.has(take.url)
                ? { ...take, url: presentInFlightUrl(take.url, inFlight) }
                : take,
            )
          : takes,
      );
    } catch (error) {
      return failure(request, reply, error, 'Failed to retrieve takes');
    }
  });

  app.delete('/songs/:id/takes/:takeId', async (request, reply) => {
    try {
      const { id, takeId } = request.params as { id: string; takeId: string };
      const { song } = await readTake(request, takeId, id, { allowRole: 'editor' });
      if (isPublishedState(song)) throw new RequestError('Open an editable version before changing this song', 409);
      return (await deleteTake(takeId, id))
        ? reply.send({ success: true, id: takeId })
        : reply.status(404).send({ error: 'Take not found' });
    } catch (error) {
      return failure(request, reply, error, 'Failed to delete take');
    }
  });

  app.delete('/takes/:id', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const { song } = await readTake(request, id, undefined, { allowRole: 'editor' });
      if (isPublishedState(song)) throw new RequestError('Open an editable version before changing this song', 409);
      return (await deleteTake(id, song.id))
        ? reply.send({ success: true, id })
        : reply.status(404).send({ error: 'Take not found' });
    } catch (error) {
      return failure(request, reply, error, 'Failed to delete take');
    }
  });
};
