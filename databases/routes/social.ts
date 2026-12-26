import type { FastifyPluginAsync, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { normalizeAddress } from '../address.js';
import { readSong, readUser } from '../guard.js';
import { isPublicInMode } from '../market.js';
import { getSongById } from '../songs.js';
import { getWalletPair, getWalletPairsByAddresses } from '../users.js';
import {
  addSongComment,
  deleteSongComment,
  getCreatorFollowStats,
  getFollowedCreators,
  getSongComments,
  getUserLikedSongIds,
  toggleCreatorFollow,
  toggleSongLike,
} from '../social.js';
import {
  OWNER_CACHE_CONTROL,
  OWNER_VARY_HEADER,
  PUBLIC_CACHE_CONTROL,
  address,
  failure,
} from './shared.js';

function hasViewerHeaders(request: FastifyRequest): boolean {
  return Boolean(
    request.headers['x-session-user-address'] ||
      request.headers['x-wallet-auth-token'] ||
      request.headers['x-session-token'] ||
      request.headers.authorization ||
      (request as FastifyRequest & { verifiedSession?: { sub?: string } }).verifiedSession?.sub,
  );
}

const commentBody = z.object({
  body: z.string().trim().min(1).max(280),
  timestampSec: z.number().min(0).max(3600).default(0),
});

const likeBody = z.object({ liked: z.boolean().optional() }).optional();
const followBody = z.object({ following: z.boolean().optional() }).optional();

export const socialRoutes: FastifyPluginAsync = async (app) => {
  app.get('/songs/:id/comments', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const song = await getSongById(id);
      if (!song) return reply.status(404).send({ error: 'Song not found' });
      const isPublic = isPublicInMode(song);
      if (!isPublic) {
        await readSong(request, id, { allowRole: 'viewer' });
      }
      const rows = await getSongComments(id);
      const authorAddresses = Array.from(new Set(rows.map((r) => r.author)));
      const pairs = authorAddresses.length > 0 ? await getWalletPairsByAddresses(authorAddresses) : [];
      const profileMap = new Map<string, { nickname?: string | null; avatar?: string | null }>();
      for (const p of pairs) {
        if (p.evmAddress) profileMap.set(p.evmAddress.toLowerCase(), p);
        if (p.svmAddress) profileMap.set(p.svmAddress, p);
      }
      const enriched = rows.map((row) => {
        const key = normalizeAddress(row.author);
        const prof = profileMap.get(key) || profileMap.get(row.author);
        return {
          ...row,
          authorNickname: prof?.nickname ?? null,
          authorAvatar: prof?.avatar ?? null,
        };
      });
      if (!isPublic) {
        reply.header('Vary', OWNER_VARY_HEADER);
        reply.header('Cache-Control', OWNER_CACHE_CONTROL);
      } else {
        reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
      }
      return reply.send(enriched);
    } catch (error) {
      return failure(request, reply, error, 'Failed to fetch song comments');
    }
  });

  app.post('/songs/:id/comments', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const userAddress = readUser(request);
      const parsed = commentBody.parse(request.body);
      const created = await addSongComment({
        songId: id,
        author: userAddress,
        body: parsed.body,
        timestampSec: parsed.timestampSec,
      });
      const prof = await getWalletPair(created.author);
      return reply.status(201).send({
        ...created,
        authorNickname: prof?.nickname ?? null,
        authorAvatar: prof?.avatar ?? null,
      });
    } catch (error) {
      return failure(request, reply, error, 'Failed to post song comment');
    }
  });

  app.delete('/songs/:id/comments/:commentId', async (request, reply) => {
    try {
      const { id, commentId } = request.params as { id: string; commentId: string };
      const userAddress = readUser(request);
      const deleted = await deleteSongComment(id, commentId, userAddress);
      if (!deleted) return reply.status(404).send({ error: 'Comment not found' });
      return reply.send({ success: true, id: commentId });
    } catch (error) {
      return failure(request, reply, error, 'Failed to delete song comment');
    }
  });

  app.get('/likes', async (request, reply) => {
    try {
      const { user } = request.query as { user?: string };
      const isPrivate = hasViewerHeaders(request);
      reply.header('Vary', OWNER_VARY_HEADER);
      reply.header('Cache-Control', isPrivate ? OWNER_CACHE_CONTROL : PUBLIC_CACHE_CONTROL);
      const targetUser = user?.trim() || (request.headers['x-session-user-address'] as string | undefined)?.trim();
      if (!targetUser) {
        return reply.send({ songIds: [] });
      }
      address.parse(targetUser);
      const songIds = await getUserLikedSongIds(targetUser);
      return reply.send({ songIds });
    } catch (error) {
      return failure(request, reply, error, 'Failed to retrieve liked songs');
    }
  });

  app.post('/songs/:id/like', async (request, reply) => {
    try {
      const { id } = request.params as { id: string };
      const userAddress = readUser(request);
      const parsed = likeBody.parse(request.body ?? {});
      const result = await toggleSongLike(id, userAddress, parsed?.liked);
      return reply.send(result);
    } catch (error) {
      return failure(request, reply, error, 'Failed to update song like');
    }
  });

  app.get('/follows', async (request, reply) => {
    try {
      const { user } = request.query as { user?: string };
      const isPrivate = hasViewerHeaders(request);
      reply.header('Vary', OWNER_VARY_HEADER);
      reply.header('Cache-Control', isPrivate ? OWNER_CACHE_CONTROL : PUBLIC_CACHE_CONTROL);
      const targetUser = user?.trim() || (request.headers['x-session-user-address'] as string | undefined)?.trim();
      if (!targetUser) {
        return reply.send({ creators: [] });
      }
      address.parse(targetUser);
      const creators = await getFollowedCreators(targetUser);
      return reply.send({ creators });
    } catch (error) {
      return failure(request, reply, error, 'Failed to retrieve followed creators');
    }
  });

  app.get('/creators/:creatorAddress/social', async (request, reply) => {
    try {
      const { creatorAddress } = request.params as { creatorAddress: string };
      address.parse(creatorAddress);
      const { viewer } = request.query as { viewer?: string };
      const viewerAddr =
        viewer?.trim() ||
        (request.headers['x-session-user-address'] as string | undefined)?.trim() ||
        null;
      const isPrivate = Boolean(viewerAddr) || hasViewerHeaders(request);
      reply.header('Vary', OWNER_VARY_HEADER);
      reply.header('Cache-Control', isPrivate ? OWNER_CACHE_CONTROL : PUBLIC_CACHE_CONTROL);
      const stats = await getCreatorFollowStats(creatorAddress, viewerAddr);
      return reply.send(stats);
    } catch (error) {
      return failure(request, reply, error, 'Failed to retrieve creator social stats');
    }
  });

  app.post('/creators/:creatorAddress/follow', async (request, reply) => {
    try {
      const { creatorAddress } = request.params as { creatorAddress: string };
      address.parse(creatorAddress);
      const userAddress = readUser(request);
      const parsed = followBody.parse(request.body ?? {});
      const stats = await toggleCreatorFollow(userAddress, creatorAddress, parsed?.following);
      return reply.send(stats);
    } catch (error) {
      return failure(request, reply, error, 'Failed to update creator follow state');
    }
  });
};
