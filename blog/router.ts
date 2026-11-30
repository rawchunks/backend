import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import {
  getWalletPair,
  listRoleMembers,
  parseAddress,
  putWalletPair,
  RequestError,
  setWalletRoles,
  updateProfile,
} from '../databases/users.js';
import { uploadToR2 } from '../storage/r2.js';
import {
  clearSessionCookies,
  createChallenge,
  requireBlogRole,
  resolveEmbeddedWalletToken,
  resolveSession,
  setSessionCookies,
  verifySignedChallenge,
} from './session.js';
import {
  createPost,
  deletePost,
  getAdminPost,
  getAuthorArchive,
  getPublishedPost,
  listAdminPosts,
  listPublishedPosts,
  updatePost,
} from './store.js';

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const ALLOWED_IMAGE_MIME: Record<string, string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/jpg': 'jpg',
  'image/webp': 'webp',
  'image/gif': 'gif',
  'image/avif': 'avif',
};

const addressSchema = z.string().refine((val) => {
  try {
    parseAddress(val);
    return true;
  } catch {
    return false;
  }
}, 'Invalid wallet address');

const faqSchema = z.object({
  q: z.string().min(1).max(300),
  a: z.string().min(1).max(2000),
});

const createPostSchema = z.object({
  slug: z.string().max(120).optional(),
  title: z.string().trim().min(1, 'Title is required').max(180),
  description: z.string().trim().min(1, 'Description is required').max(400),
  tldr: z.string().max(800).optional(),
  body: z.string().max(300_000).optional(),
  cover: z.string().max(2048).nullable().optional(),
  coverAlt: z.string().max(240).nullable().optional(),
  tags: z.array(z.string().max(48)).max(8).optional(),
  featured: z.boolean().optional(),
  track: z.string().max(120).nullable().optional(),
  faqs: z.array(faqSchema).max(16).optional(),
  canonical: z.string().url().max(512).nullable().or(z.literal('')).optional(),
  status: z.enum(['draft', 'published']).optional(),
});

const patchPostSchema = createPostSchema.partial();

const socialLinkSchema = z.object({
  platform: z.enum([
    'x',
    'instagram',
    'tiktok',
    'farcaster',
    'spotify',
    'soundcloud',
    'youtube',
    'discord',
    'telegram',
    'github',
    'twitch',
    'google',
    'apple',
  ]),
  handle: z.string().max(120),
  url: z.string().max(512),
  verified: z.boolean().optional(),
  providerId: z.string().max(160).optional(),
});

const profilePatchSchema = z.object({
  nickname: z.string().max(50).nullable().optional(),
  avatar: z.string().max(2048).nullable().optional(),
  bio: z.string().max(280).nullable().optional(),
  banner: z.string().max(2048).nullable().optional(),
  socials: z.array(socialLinkSchema).max(16).nullable().optional(),
});

const rolePatchSchema = z.object({
  identifier: z.string().trim().min(1).max(120),
  isAdmin: z.boolean().optional(),
  isWriter: z.boolean().optional(),
}).refine((data) => data.isAdmin !== undefined || data.isWriter !== undefined, 'Provide isAdmin or isWriter');

const challengeBodySchema = z.object({
  address: addressSchema,
});

const sessionBodySchema = z.object({
  address: addressSchema.optional(),
  message: z.string().optional(),
  signature: z.string().optional(),
  challengeToken: z.string().optional(),
}).optional();

function fail(request: FastifyRequest, reply: FastifyReply, error: unknown, fallback: string) {
  if (error instanceof RequestError) {
    return reply.status(error.statusCode).send({ error: error.message });
  }
  if (error && typeof error === 'object' && 'statusCode' in error && typeof (error as any).statusCode === 'number') {
    return reply.status((error as any).statusCode).send({ error: error instanceof Error ? error.message : fallback });
  }
  if (error instanceof z.ZodError) {
    return reply.status(400).send({ error: error.issues[0]?.message || 'Invalid request' });
  }
  const pgCode = (error as any)?.code || (error as any)?.cause?.code;
  if (pgCode === '23505') {
    return reply.status(409).send({ error: 'An article with this slug already exists' });
  }
  request.log.error(error);
  return reply.status(500).send({ error: fallback });
}

export const authRouter: FastifyPluginAsync = async (app) => {
  app.post('/challenge', async (request, reply) => {
    try {
      const { address } = challengeBodySchema.parse(request.body || {});
      return reply.send(createChallenge(address));
    } catch (error) {
      return fail(request, reply, error, 'Failed to create sign-in challenge');
    }
  });

  app.post('/session', async (request, reply) => {
    try {
      const walletToken = request.headers['x-wallet-auth-token'];
      let pair = null;

      if (typeof walletToken === 'string' && walletToken.trim().length > 0) {
        const reqAddr = typeof request.headers['x-session-user-address'] === 'string'
          ? request.headers['x-session-user-address']
          : null;
        const identity = await resolveEmbeddedWalletToken(walletToken, reqAddr);
        pair =
          (await getWalletPair(identity.owner).catch(() => null)) ||
          (identity.addresses[1] ? await getWalletPair(identity.addresses[1]).catch(() => null) : null);
        if (!pair) {
          pair = await putWalletPair({
            evmAddress: identity.addresses[0] ?? null,
            svmAddress: identity.addresses[1] ?? null,
          });
        }
      } else {
        const body = sessionBodySchema.parse(request.body);
        if (!body?.address || !body?.message || !body?.signature || !body?.challengeToken) {
          throw new RequestError('Wallet authentication token or signed challenge is required', 401);
        }
        const verifiedAddress = await verifySignedChallenge({
          address: body.address,
          message: body.message,
          signature: body.signature,
          challengeToken: body.challengeToken,
        });
        pair = await getWalletPair(verifiedAddress);
        if (!pair) {
          const parsed = parseAddress(verifiedAddress);
          pair = await putWalletPair(
            parsed.kind === 'evm' ? { evmAddress: parsed.value } : { svmAddress: parsed.value },
          );
        }
      }

      const token = setSessionCookies(request, reply, pair);
      return reply.send({
        authenticated: true,
        authorized: Boolean(pair.isAdmin || pair.isWriter),
        user: pair,
        token,
      });
    } catch (error) {
      return fail(request, reply, error, 'Failed to establish session');
    }
  });

  app.post('/logout', async (request, reply) => {
    clearSessionCookies(request, reply);
    return reply.send({ ok: true });
  });
};