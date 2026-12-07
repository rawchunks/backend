import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { parseAddress } from '../databases/address.js';
import { RequestError } from '../databases/error.js';
import { getWalletPair, putWalletPair } from '../databases/users.js';
import { createChallenge, verifySignedChallenge } from './challenge.js';
import { ensureEmbeddedPair, resolveSession } from './session.js';
import { clearSessionCookies, setSessionCookies } from './token.js';

const addressSchema = z.string().refine((val) => {
  try {
    parseAddress(val);
    return true;
  } catch {
    return false;
  }
}, 'Invalid wallet address');

const challengeBodySchema = z.object({
  address: addressSchema,
});

const sessionBodySchema = z
  .object({
    address: addressSchema.optional(),
    message: z.string().optional(),
    signature: z.string().optional(),
    challengeToken: z.string().optional(),
  })
  .optional();

function fail(request: FastifyRequest, reply: FastifyReply, error: unknown, fallback: string) {
  if (error instanceof RequestError) {
    return reply.status(error.statusCode).send({ error: error.message });
  }
  if (
    error &&
    typeof error === 'object' &&
    'statusCode' in error &&
    typeof (error as any).statusCode === 'number'
  ) {
    return reply
      .status((error as any).statusCode)
      .send({ error: error instanceof Error ? error.message : fallback });
  }
  if (error instanceof z.ZodError) {
    return reply.status(400).send({ error: error.issues[0]?.message || 'Invalid request' });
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
      return reply.send(await createChallenge(address));
    } catch (error) {
      return fail(request, reply, error, 'Failed to create sign-in challenge');
    }
  });

  app.post('/session', async (request, reply) => {
    try {
      const walletToken = request.headers['x-wallet-auth-token'];
      let pair = null;
      let isEmbedded = false;

      if (typeof walletToken === 'string' && walletToken.trim().length > 0) {
        const reqAddr =
          typeof request.headers['x-session-user-address'] === 'string'
            ? request.headers['x-session-user-address']
            : null;
        pair = await ensureEmbeddedPair(walletToken, reqAddr);
        isEmbedded = true;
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

      const token = setSessionCookies(request, reply, pair, { embedded: isEmbedded });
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
