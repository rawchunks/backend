import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { verifySignedChallenge, verifyWalletSignature } from '../../auth/challenge.js';
import { readSignedSessionToken, type Payload } from '../../auth/token.js';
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
import { OWNER_CACHE_CONTROL, OWNER_VARY_HEADER, PUBLIC_CACHE_CONTROL, address, failure, text } from './shared.js';

const counterpartProofSchema = z.object({
  address,
  message: z.string().min(1),
  signature: z.string().min(1),
  challengeToken: z.string().min(1),
});

const pairBody = z
  .object({
    evmAddress: address.optional(),
    svmAddress: address.optional(),
    counterpartProof: counterpartProofSchema.optional(),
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
  counterpartProof: counterpartProofSchema.optional(),
});

const consentBody = z
  .object({
    address: address.optional(),
    evmAddress: address.optional(),
    svmAddress: address.optional(),
    counterpartProof: counterpartProofSchema.optional(),
    disclaimerType: text.optional(),
    policyVersion: text.default('1.0.0'),
    signature: text,
    message: z.string().optional(),
    metadata: z.record(z.string(), z.unknown()).optional(),
    chainId: z.number().int().positive().optional(),
  })
  .refine((data) => data.address || data.evmAddress || data.svmAddress, 'At least one address must be provided');

async function requireCounterpartProof(
  proof: z.infer<typeof counterpartProofSchema> | undefined,
  counterpartAddr: string,
): Promise<void> {
  if (!proof || parseAddress(proof.address).value !== counterpartAddr) {
    throw new RequestError(
      'A signed challenge proving ownership of the counterpart wallet is required',
      403,
    );
  }
  try {
    const verified = await verifySignedChallenge(proof);
    if (verified !== counterpartAddr) {
      throw new RequestError('Counterpart wallet ownership verification failed', 403);
    }
  } catch (err) {
    if (err instanceof RequestError && err.statusCode === 403) throw err;
    throw new RequestError(
      err instanceof Error ? err.message : 'Counterpart wallet ownership verification failed',
      403,
    );
  }
}

const guidesBody = z.object({
  address: address.optional(),
  guides: z.array(text).max(32),
});

const consentQuery = z.object({ version: text.optional(), type: text.optional() });

const MAX_CONSENT_AGE_MS = 15 * 60 * 1000;
const MAX_CONSENT_FUTURE_SKEW_MS = 5 * 60 * 1000;

function parseConsentFields(message: string): Map<string, string> {
  const fields = new Map<string, string>();
  for (const rawLine of message.split('\n')) {
    const line = rawLine.trim();
    const colon = line.indexOf(':');
    if (colon <= 0) continue;
    const key = line.slice(0, colon).trim().toLowerCase();
    const value = line.slice(colon + 1).trim();
    if (key && value && !fields.has(key)) {
      fields.set(key, value);
    }
  }
  return fields;
}

export function assertValidConsentMessage(
  message: string,
  signingAddress: string,
  policyVersion?: string,
  nowMs = Date.now(),
): void {
  const trimmed = message.trim();
  if (!trimmed) {
    throw new RequestError('A signed consent message is required', 400);
  }
  const lines = trimmed
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);
  const firstLine = (lines[0] ?? '').toLowerCase();
  const fields = parseConsentFields(trimmed);

  const domainField = (fields.get('domain') ?? fields.get('purpose') ?? '').toLowerCase();
  const hasDomain = firstLine.includes('rawchunks') || domainField.includes('rawchunks');
  const hasPurpose =
    firstLine.includes('disclaimer') ||
    firstLine.includes('terms') ||
    firstLine.includes('consent') ||
    domainField.includes('disclaimer') ||
    domainField.includes('terms') ||
    domainField.includes('consent');
  if (!hasDomain || !hasPurpose) {
    throw new RequestError('Consent message must bind to Rawchunks consent terms', 400);
  }

  const signerRaw = fields.get('signer address') ?? fields.get('address') ?? '';
  if (!signerRaw) {
    throw new RequestError('Consent message must include Signer Address', 400);
  }
  let msgSigner: string;
  try {
    msgSigner = parseAddress(signerRaw).value;
  } catch (err) {
    throw new RequestError(
      err instanceof Error ? `Invalid consent Signer Address: ${err.message}` : 'Invalid consent Signer Address',
      400,
    );
  }
  const expectedSigner = parseAddress(signingAddress).value;
  if (msgSigner !== expectedSigner) {
    throw new RequestError('Consent message signer does not match signing address', 400);
  }

  const versionLine = fields.get('policy version');
  if (policyVersion && versionLine) {
    const versionToken = versionLine.split(' ')[0]?.trim() ?? '';
    if (versionToken !== policyVersion.trim()) {
      throw new RequestError('Consent message policy version does not match request', 400);
    }
  }

  const tsRaw = fields.get('timestamp') ?? fields.get('issued at') ?? '';
  if (!tsRaw) {
    throw new RequestError('Consent message must include a fresh Timestamp', 400);
  }
  const parsedTs = Date.parse(tsRaw);
  if (!Number.isFinite(parsedTs)) {
    throw new RequestError('Consent message contains an invalid Timestamp', 400);
  }
  const ageMs = nowMs - parsedTs;
  if (ageMs > MAX_CONSENT_AGE_MS || ageMs < -MAX_CONSENT_FUTURE_SKEW_MS) {
    throw new RequestError('Consent message timestamp is expired or invalid', 400);
  }
}

async function resolveOptionalOwner(
  request: FastifyRequest,
  targetAddress: string,
): Promise<'owner' | 'anonymous'> {
  let userAddress: string;
  try {
    userAddress = readUser(request);
  } catch (error) {
    if (error instanceof RequestError && error.statusCode === 401) {
      return 'anonymous';
    }
    throw error;
  }
  await checkUserOrPair(userAddress, targetAddress);
  return 'owner';
}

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
        const session =
          (request as FastifyRequest & { verifiedSession?: Payload }).verifiedSession ??
          readSignedSessionToken(request);
        const sessionProvesBoth = session?.evm === evmVal && session?.svm === svmVal;
        if (!sessionProvesBoth) {
          const existingSelf = await getWalletPair(userAddress);
          const alreadyLinked = Boolean(
            existingSelf && existingSelf.evmAddress === evmVal && existingSelf.svmAddress === svmVal,
          );
          if (!alreadyLinked) {
            const counterpartAddr = userAddress === evmVal ? svmVal : evmVal;
            const existingCounterpart = await getWalletPair(counterpartAddr);
            if (
              existingCounterpart &&
              ((counterpartAddr === evmVal &&
                existingCounterpart.svmAddress &&
                existingCounterpart.svmAddress !== svmVal) ||
                (counterpartAddr === svmVal &&
                  existingCounterpart.evmAddress &&
                  existingCounterpart.evmAddress !== evmVal))
            ) {
              throw new RequestError('Wallet address is already linked to a different account', 409);
            }
            await requireCounterpartProof(parsed.counterpartProof, counterpartAddr);
          }
        }
      }
      const pairInput: { evmAddress?: string; svmAddress?: string } = {};
      if (parsed.evmAddress !== undefined) pairInput.evmAddress = parsed.evmAddress;
      if (parsed.svmAddress !== undefined) pairInput.svmAddress = parsed.svmAddress;
      return reply.send(await putWalletPair(pairInput));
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
      const session =
        (request as FastifyRequest & { verifiedSession?: Payload }).verifiedSession ??
        readSignedSessionToken(request);
      const verifiedCounterparts =
        session?.evm && session?.svm ? new Set<string>([session.evm, session.svm]) : undefined;
      const pair = await updateProfile({
        address: targetAddress,
        nickname: parsed.nickname,
        avatar: parsed.avatar,
        bio: parsed.bio,
        banner: parsed.banner,
        socials: parsed.socials,
        svmAddress: parsed.svmAddress,
        evmAddress: parsed.evmAddress,
        counterpartProof: parsed.counterpartProof,
        verifiedCounterparts,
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
      const access = await resolveOptionalOwner(request, raw);
      const query = consentQuery.parse(request.query);
      const record = await getUserConsent({ address: raw, policyVersion: query.version, disclaimerType: query.type });
      reply.header('Vary', OWNER_VARY_HEADER);
      reply.header('Cache-Control', OWNER_CACHE_CONTROL);
      if (access !== 'owner') {
        return reply.send({
          consented: Boolean(record),
          evmAddress: null,
          svmAddress: null,
          record: null,
        });
      }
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
      assertValidConsentMessage(parsed.message, signingAddress, parsed.policyVersion);
      await verifyWalletSignature({
        address: signingAddress,
        message: parsed.message,
        signature: parsed.signature,
      });
      const parsedSigning = parseAddress(signingAddress);
      const expectedKind: 'evm' | 'svm' = parsedSigning.kind === 'evm' ? 'svm' : 'evm';
      const metaEvm =
        typeof parsed.metadata?.evmAddress === 'string' && parsed.metadata.evmAddress.trim()
          ? parsed.metadata.evmAddress.trim()
          : undefined;
      const metaSvm =
        typeof parsed.metadata?.svmAddress === 'string' && parsed.metadata.svmAddress.trim()
          ? parsed.metadata.svmAddress.trim()
          : undefined;
      if (
        expectedKind === 'evm' &&
        parsed.evmAddress &&
        metaEvm &&
        parseAddress(parsed.evmAddress).value !== parseAddress(metaEvm).value
      ) {
        throw new RequestError('Invalid wallet pair', 400);
      }
      if (
        expectedKind === 'svm' &&
        parsed.svmAddress &&
        metaSvm &&
        parseAddress(parsed.svmAddress).value !== parseAddress(metaSvm).value
      ) {
        throw new RequestError('Invalid wallet pair', 400);
      }
      const counterpartRaw =
        expectedKind === 'svm'
          ? (parsed.svmAddress ?? metaSvm)
          : (metaEvm ?? parsed.evmAddress);
      let counterpartVerified = false;
      if (counterpartRaw) {
        const parsedCounterpart = parseAddress(counterpartRaw);
        if (parsedCounterpart.kind !== expectedKind) {
          throw new RequestError('Invalid wallet pair', 400);
        }
        const expectedEvm = expectedKind === 'evm' ? parsedCounterpart.value : parsedSigning.value;
        const expectedSvm = expectedKind === 'svm' ? parsedCounterpart.value : parsedSigning.value;
        const session =
          (request as FastifyRequest & { verifiedSession?: Payload }).verifiedSession ??
          readSignedSessionToken(request);
        const sessionProvesBoth = Boolean(
          session?.evm &&
            session?.svm &&
            parseAddress(session.evm).value === expectedEvm &&
            parseAddress(session.svm).value === expectedSvm,
        );
        const existingPair = await getWalletPair(parsedSigning.value);
        const alreadyPaired = Boolean(
          existingPair &&
            existingPair.evmAddress === expectedEvm &&
            existingPair.svmAddress === expectedSvm,
        );
        if (!sessionProvesBoth && !alreadyPaired) {
          await requireCounterpartProof(parsed.counterpartProof, parsedCounterpart.value);
          const existingCounterpart = await getWalletPair(parsedCounterpart.value);
          if (
            existingCounterpart &&
            ((expectedKind === 'evm' &&
              existingCounterpart.svmAddress &&
              existingCounterpart.svmAddress !== parsedSigning.value) ||
              (expectedKind === 'svm' &&
                existingCounterpart.evmAddress &&
                existingCounterpart.evmAddress !== parsedSigning.value))
          ) {
            throw new RequestError('Wallet address is already linked to a different account', 409);
          }
        }
        counterpartVerified = true;
      }
      const record = await putUserConsent({
        address: signingAddress,
        ...(parsed.evmAddress !== undefined ? { evmAddress: parsed.evmAddress } : {}),
        svmAddress: parsed.svmAddress,
        ...(counterpartVerified ? { counterpartVerified: true } : {}),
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
      await resolveOptionalOwner(request, raw);
      reply.header('Vary', OWNER_VARY_HEADER);
      reply.header('Cache-Control', OWNER_CACHE_CONTROL);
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
