import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { verifyWalletSignature } from '../../auth/challenge.js';
import type { Payload } from '../../auth/token.js';
import { RequestError } from '../error.js';
import { parseAddress } from '../address.js';
import { checkUserOrPair, readUser } from '../guard.js';
import {
  getUserConsent,
  getUserGuides,
  getWalletPair,
  getWalletPairByAddressOrNickname,
  getWalletPairsByAddresses,
  putUserConsent,
  putUserGuides,
  putWalletPair,
  searchUsers,
  socialLinkSchema,
  updateProfile,
} from '../users.js';
import { getCreatorEarnings } from '../earnings/report.js';
import { PUBLIC_CACHE_CONTROL, address, failure, text } from './shared.js';

const pairBody = z
  .object({
    evmAddress: address.optional(),
    svmAddress: address.optional(),
  })
  .refine((data) => Boolean(data.evmAddress || data.svmAddress), 'At least one wallet address is required');

const profileBody = z.object({
  address: address.optional(),
  nickname: z.string().max(50).nullable().optional(),
  avatar: z.string().max(2048).nullable().optional(),
  bio: z.string().max(280).nullable().optional(),
  banner: z.string().max(2048).nullable().optional(),
  socials: z.array(socialLinkSchema).max(16).nullable().optional(),
  svmAddress: address.optional(),
  evmAddress: address.optional(),
});

const consentBody = z
  .object({
    address: address.optional(),
    evmAddress: address.optional(),
    svmAddress: address.optional(),
    disclaimerType: text.optional(),
    policyVersion: text.default('1.0.0'),
    signature: text,
    message: z.string().optional(),
    metadata: z.record(z.string(), z.unknown()).optional(),
    chainId: z.number().int().positive().optional(),
  })
  .refine((data) => data.address || data.evmAddress || data.svmAddress, 'At least one address must be provided');

const guidesBody = z.object({
  address: address.optional(),
  guides: z.array(text).max(32),
});

const consentQuery = z.object({ version: text.optional(), type: text.optional() });

export const userRoutes: FastifyPluginAsync = async (app) => {
  app.put('/user', async (request, reply) => {
    try {
      const parsed = pairBody.parse(request.body);
      const userAddress = readUser(request);
      const evmVal = parsed.evmAddress ? parseAddress(parsed.evmAddress).value : null;
      const svmVal = parsed.svmAddress ? parseAddress(parsed.svmAddress).value : null;
      if (userAddress !== evmVal && userAddress !== svmVal) {
        throw new RequestError('userAddress does not match this pair', 403);
      }
      if (evmVal && svmVal) {
        const session = (request as FastifyRequest & { verifiedSession?: Payload }).verifiedSession;
        const sessionProvesBoth = session?.evm === evmVal && session?.svm === svmVal;
        if (!sessionProvesBoth) {
          if (userAddress !== evmVal) {
            const existingEvm = await getWalletPair(evmVal);
            if (existingEvm && existingEvm.svmAddress !== svmVal) {
              throw new RequestError('Only the EVM wallet owner can link a Solana address to this account', 403);
            }
          }
          if (userAddress !== svmVal) {
            const existingSvm = await getWalletPair(svmVal);
            if (existingSvm && existingSvm.evmAddress !== evmVal) {
              throw new RequestError('Only the Solana wallet owner can link an EVM address to this account', 403);
            }
          }
        }
      }
      return reply.send(await putWalletPair(parsed));
    } catch (error) {
      return failure(request, reply, error, 'Failed to register wallet pair');
    }
  });

  app.get('/users', async (request, reply) => {
    try {
      const { addresses, q, limit } = request.query as {
        addresses?: string;
        q?: string;
        limit?: string;
      };
      if (typeof q === 'string') {
        reply.header('Cache-Control', 'public, max-age=15, stale-while-revalidate=30');
        const trimmed = q.trim();
        if (!trimmed) return reply.send([]);
        const parsedLimit = limit !== undefined && Number.isFinite(Number(limit)) ? Number(limit) : 5;
        return reply.send(await searchUsers(trimmed, parsedLimit));
      }
      reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
      if (!addresses || typeof addresses !== 'string') return reply.send([]);
      const rawList = Array.from(new Set(addresses.split(',').map((s) => s.trim()).filter(Boolean))).slice(0, 100);
      return reply.send(await getWalletPairsByAddresses(rawList));
    } catch (error) {
      return failure(request, reply, error, 'Failed to lookup wallet pairs');
    }
  });

  app.get('/user/:address', async (request, reply) => {
    try {
      reply.header('Cache-Control', PUBLIC_CACHE_CONTROL);
      const { address: raw } = request.params as { address: string };
      const isAddr = address.safeParse(raw).success;
      if (isAddr) {
        const pair = await getWalletPair(raw);
        return pair ? reply.send(pair) : reply.status(404).send({ error: 'Wallet pair not found' });
      }
      const byHandle = await getWalletPairByAddressOrNickname(raw);
      if (byHandle) return reply.send(byHandle);
      if ((request.query as { handle?: string })?.handle === '1') {
        return reply.status(404).send({ error: 'Creator profile not found' });
      }
      address.parse(raw);
      return reply.status(404).send({ error: 'Wallet pair not found' });
    } catch (error) {
      return failure(request, reply, error, 'Failed to lookup wallet pair');
    }
  });

  const handleProfile = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const parsed = profileBody.parse(request.body || {});
      const userAddress = readUser(request);
      const targetAddress = parsed.address || userAddress;
      await checkUserOrPair(userAddress, targetAddress);
      const pair = await updateProfile({
        address: targetAddress,
        nickname: parsed.nickname,
        avatar: parsed.avatar,
        bio: parsed.bio,
        banner: parsed.banner,
        socials: parsed.socials,
        svmAddress: parsed.svmAddress,
        evmAddress: parsed.evmAddress,
      });
      return reply.send(pair);
    } catch (error) {
      return failure(request, reply, error, 'Failed to update user profile');
    }
  };
  app.patch('/user/profile', handleProfile);
  app.put('/user/profile', handleProfile);
  app.post('/user/profile', handleProfile);

  app.get('/user/consent/:address', async (request, reply) => {
    try {
      const { address: raw } = request.params as { address: string };
      address.parse(raw);
      const query = consentQuery.parse(request.query);
      const record = await getUserConsent({ address: raw, policyVersion: query.version, disclaimerType: query.type });
      return reply.send({
        consented: Boolean(record),
        evmAddress: record?.evmAddress ?? null,
        svmAddress: record?.svmAddress ?? null,
        record: record ?? null,
      });
    } catch (error) {
      return failure(request, reply, error, 'Failed to check consent');
    }
  });

  const recordConsent = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const parsed = consentBody.parse(request.body);
      const userAddress = readUser(request);
      const signingAddress = parsed.address ?? parsed.evmAddress ?? parsed.svmAddress!;
      await checkUserOrPair(userAddress, signingAddress);
      if (!parsed.message?.trim()) {
        throw new RequestError('A signed consent message is required', 400);
      }
      const session = (request as FastifyRequest & { verifiedSession?: Payload }).verifiedSession;
      await verifyWalletSignature({
        address: signingAddress,
        message: parsed.message,
        signature: parsed.signature,
        allowEmbeddedSmartAccount: Boolean(session?.emb),
      });
      const record = await putUserConsent({
        address: signingAddress,
        svmAddress: parsed.svmAddress,
        chainId: parsed.chainId,
        disclaimerType: parsed.disclaimerType,
        policyVersion: parsed.policyVersion,
        signature: parsed.signature,
        message: parsed.message,
        metadata: parsed.metadata,
      });
      return reply.send(record);
    } catch (error) {
      return failure(request, reply, error, 'Failed to record consent');
    }
  };
  app.post('/user/consent', recordConsent);
  app.put('/user/consent', recordConsent);

  app.get('/user/guides/:address', async (request, reply) => {
    try {
      const { address: raw } = request.params as { address: string };
      address.parse(raw);
      return reply.send({ guides: await getUserGuides(raw) });
    } catch (error) {
      return failure(request, reply, error, 'Failed to lookup user guides');
    }
  });

  const recordGuides = async (request: FastifyRequest, reply: FastifyReply) => {
    try {
      const parsed = guidesBody.parse(request.body || {});
      const userAddress = readUser(request);
      const targetAddress = parsed.address || userAddress;
      await checkUserOrPair(userAddress, targetAddress);
      const guides = await putUserGuides({ address: targetAddress, guides: parsed.guides });
      return reply.send({ guides });
    } catch (error) {
      return failure(request, reply, error, 'Failed to update user guides');
    }
  };
  app.post('/user/guides', recordGuides);
  app.put('/user/guides', recordGuides);

  app.get('/earnings', async (request, reply) => {
    try {
      const { creator, network, refresh } = request.query as {
        creator?: string;
        network?: string;
        refresh?: string;
      };
      if (!creator || !creator.trim()) {
        return reply.status(400).send({ error: 'creator address is required' });
      }
      address.parse(creator);
      const userAddress = readUser(request);
      await checkUserOrPair(userAddress, creator);
      const data = await getCreatorEarnings(creator, {
        network,
        refresh: refresh === 'true',
      });
      return reply.send(data);
    } catch (error) {
      return failure(request, reply, error, 'Failed to retrieve creator earnings');
    }
  });
};
