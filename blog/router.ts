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
  app.get('/session', async (request, reply) => {
    try {
      const session = await resolveSession(request);
      if (!session) {
        return reply.status(401).send({ authenticated: false });
      }
      const token = setSessionCookies(request, reply, session.pair);
      return reply.send({
        authenticated: true,
        authorized: Boolean(session.pair.isAdmin || session.pair.isWriter),
        user: session.pair,
        token,
      });
    } catch (error) {
      return fail(request, reply, error, 'Failed to read session');
    }
  });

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

export const blogRouter: FastifyPluginAsync = async (app) => {
  // Public publication endpoints
  app.get('/posts', async (request, reply) => {
    try {
      const q = request.query as { tag?: string; author?: string; q?: string; sort?: string };
      const sort = q.sort === 'oldest' || q.sort === 'quick' ? q.sort : 'latest';
      reply.header('Cache-Control', 'public, max-age=15, stale-while-revalidate=60');
      return reply.send(await listPublishedPosts({
        tag: q.tag,
        author: q.author,
        q: q.q,
        sort,
      }));
    } catch (error) {
      return fail(request, reply, error, 'Failed to list articles');
    }
  });

  app.get('/posts/:slug', async (request, reply) => {
    try {
      const { slug } = request.params as { slug: string };
      const post = await getPublishedPost(slug);
      if (!post) return reply.status(404).send({ error: 'Article not found' });
      reply.header('Cache-Control', 'public, max-age=15, stale-while-revalidate=60');
      return reply.send(post);
    } catch (error) {
      return fail(request, reply, error, 'Failed to load article');
    }
  });

  app.get('/authors/:handle', async (request, reply) => {
    try {
      const { handle } = request.params as { handle: string };
      const data = await getAuthorArchive(handle);
      if (!data) return reply.status(404).send({ error: 'Author not found' });
      reply.header('Cache-Control', 'public, max-age=15, stale-while-revalidate=60');
      return reply.send(data);
    } catch (error) {
      return fail(request, reply, error, 'Failed to load author');
    }
  });

  // Admin & writer studio endpoints
  app.get('/admin/me', async (request, reply) => {
    try {
      const thirdwebClientId = (process.env.THIRDWEB_CLIENT_ID || '').trim();
      const session = await resolveSession(request);
      if (!session) {
        return reply.status(200).send({
          authenticated: false,
          authorized: false,
          thirdwebClientId,
        });
      }
      const token = setSessionCookies(request, reply, session.pair);
      const authorized = Boolean(session.pair.isAdmin || session.pair.isWriter);
      return reply.status(authorized ? 200 : 403).send({
        authenticated: true,
        authorized,
        user: session.pair,
        token,
        thirdwebClientId,
      });
    } catch (error) {
      return fail(request, reply, error, 'Failed to verify editorial session');
    }
  });

  app.get('/admin/posts', async (request, reply) => {
    try {
      await requireBlogRole(request, 'writer');
      const posts = await listAdminPosts();
      return reply.send({ posts });
    } catch (error) {
      return fail(request, reply, error, 'Failed to list editorial posts');
    }
  });

  app.get('/admin/posts/:id', async (request, reply) => {
    try {
      await requireBlogRole(request, 'writer');
      const { id } = request.params as { id: string };
      const post = await getAdminPost(id);
      if (!post) return reply.status(404).send({ error: 'Article not found' });
      return reply.send(post);
    } catch (error) {
      return fail(request, reply, error, 'Failed to load article');
    }
  });

  app.post('/admin/posts', async (request, reply) => {
    try {
      const session = await requireBlogRole(request, 'writer');
      const body = createPostSchema.parse(request.body || {});
      const created = await createPost(
        { ...body, canonical: body.canonical || null },
        session.address,
      );
      return reply.status(201).send(created);
    } catch (error) {
      return fail(request, reply, error, 'Failed to create article');
    }
  });

  app.patch('/admin/posts/:id', async (request, reply) => {
    try {
      const session = await requireBlogRole(request, 'writer');
      const { id } = request.params as { id: string };
      const body = patchPostSchema.parse(request.body || {});
      const updated = await updatePost(
        id,
        { ...body, ...(body.canonical === '' ? { canonical: null } : {}) },
        session.pair,
      );
      return reply.send(updated);
    } catch (error) {
      return fail(request, reply, error, 'Failed to update article');
    }
  });

  app.delete('/admin/posts/:id', async (request, reply) => {
    try {
      const session = await requireBlogRole(request, 'writer');
      const { id } = request.params as { id: string };
      const deleted = await deletePost(id, session.pair);
      if (!deleted) return reply.status(404).send({ error: 'Article not found' });
      return reply.send({ ok: true, id });
    } catch (error) {
      return fail(request, reply, error, 'Failed to delete article');
    }
  });

  app.post('/admin/media', async (request, reply) => {
    try {
      await requireBlogRole(request, 'writer');
      if (!request.isMultipart()) {
        return reply.status(400).send({ error: 'Multipart image upload required' });
      }
      let file: { bytes: Buffer; mime: string } | undefined;
      for await (const part of request.files({ limits: { files: 1, fileSize: MAX_IMAGE_BYTES } })) {
        file = { bytes: await part.toBuffer(), mime: part.mimetype.toLowerCase() };
      }
      if (!file || !file.bytes.length) {
        return reply.status(400).send({ error: 'Upload an image file' });
      }
      const ext = ALLOWED_IMAGE_MIME[file.mime];
      if (!ext) {
        return reply.status(400).send({ error: 'Unsupported image format (use PNG, JPEG, WebP, GIF, or AVIF)' });
      }
      const url = await uploadToR2(
        'songs',
        `blog/${randomUUID()}.${ext}`,
        file.bytes,
        file.mime,
        'public, max-age=31536000, immutable',
      );
      return reply.status(201).send({ url, imageUrl: url });
    } catch (error: any) {
      if (error?.code === 'FST_REQ_FILE_TOO_LARGE') {
        return reply.status(413).send({ error: 'Image must be 10 MB or smaller' });
      }
      return fail(request, reply, error, 'Failed to upload image');
    }
  });

  app.patch('/admin/profile', async (request, reply) => {
    try {
      const session = await requireBlogRole(request, 'writer');
      const parsed = profilePatchSchema.parse(request.body || {});
      const updated = await updateProfile({
        address: session.address,
        nickname: parsed.nickname,
        avatar: parsed.avatar,
        bio: parsed.bio,
        banner: parsed.banner,
        socials: parsed.socials,
      });
      setSessionCookies(request, reply, updated);
      return reply.send(updated);
    } catch (error) {
      return fail(request, reply, error, 'Failed to update profile');
    }
  });

  app.get('/admin/roles', async (request, reply) => {
    try {
      await requireBlogRole(request, 'admin');
      const { q } = request.query as { q?: string };
      const members = await listRoleMembers(q);
      return reply.send({ members });
    } catch (error) {
      return fail(request, reply, error, 'Failed to list team roles');
    }
  });

  app.patch('/admin/roles', async (request, reply) => {
    try {
      const session = await requireBlogRole(request, 'admin');
      const body = rolePatchSchema.parse(request.body || {});
      if (body.isAdmin === false) {
        const members = await listRoleMembers();
        const admins = members.filter((m) => m.isAdmin);
        const targetLower = body.identifier.toLowerCase();
        const isSelf =
          (session.pair.evmAddress && session.pair.evmAddress.toLowerCase() === targetLower) ||
          (session.pair.svmAddress && session.pair.svmAddress.toLowerCase() === targetLower) ||
          (session.pair.nickname && session.pair.nickname.toLowerCase() === targetLower);
        if (isSelf && admins.length <= 1) {
          throw new RequestError('Cannot remove the last admin', 400);
        }
      }
      const updated = await setWalletRoles(body.identifier, {
        isAdmin: body.isAdmin,
        isWriter: body.isWriter,
      });
      return reply.send(updated);
    } catch (error) {
      return fail(request, reply, error, 'Failed to update roles');
    }
  });
};
