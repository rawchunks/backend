import type { FastifyPluginAsync, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { getActiveNetworks, getNetworkMode } from '../broker/chains.js';
import { resolveCreditOwner } from '../credits/auth.js';
import { packs } from '../credits/packs.js';
import {
  Bridge,
  isValidEvmAddress,
  isValidSolanaAddress,
  resolveOwnerAddresses,
} from './bridge.js';
import {
  Failure,
  isDecimalValue,
  normalizePublicIp,
  resolveStripeConfig,
  resolveStripeTarget,
} from './stripe.js';

export interface Options {
  bridge?: Bridge;
}

export interface Geo {
  country: string | null;
  subdivision: string | null;
  supported: boolean;
  sourceCurrency: 'usd' | 'eur';
}

const EU_COUNTRIES = new Set<string>([
  'AT', 'BE', 'BG', 'CY', 'CZ', 'DE', 'DK', 'EE', 'ES', 'FI', 'FR', 'GR', 'HR', 'HU',
  'IE', 'IT', 'LT', 'LU', 'LV', 'MT', 'NL', 'PL', 'PT', 'RO', 'SE', 'SI', 'SK',
]);

const IGNORED_GEO_CODES = new Set<string>(['XX', 'T1', 'ZZ', 'UNKNOWN']);

const cleanId = z.string().trim().min(1).max(128);
const cleanToken = z.string().trim().min(1).max(256);

function isEmailShape(value: string): boolean {
  const trimmed = value.trim();
  if (trimmed.length < 3 || trimmed.length > 800 || trimmed !== value) return false;
  const atIdx = trimmed.indexOf('@');
  if (atIdx <= 0 || atIdx !== trimmed.lastIndexOf('@') || atIdx >= trimmed.length - 1) return false;
  for (let i = 0; i < trimmed.length; i += 1) {
    if (trimmed.charCodeAt(i) <= 32) return false;
  }
  const domain = trimmed.slice(atIdx + 1);
  const dotIdx = domain.indexOf('.');
  return dotIdx > 0 && dotIdx < domain.length - 1;
}

const quoteQuerySchema = z.object({
  network: cleanId,
  destinationAmount: z
    .string()
    .trim()
    .refine((value) => isDecimalValue(value, 2), 'Invalid amount'),
  sourceCurrency: z.string().trim().min(3).max(8).optional(),
});

const customerQuerySchema = z.object({
  fresh: z.enum(['1', 'true', '0', 'false']).optional(),
  network: cleanId.optional(),
  walletAddress: cleanId.optional(),
});

const linkIntentSchema = z.object({
  email: z.string().trim().refine(isEmailShape, 'Valid email address is required'),
});

const linkExchangeSchema = z.object({
  authIntentId: cleanToken,
  customerId: cleanToken,
  email: z.string().trim().refine(isEmailShape, 'Valid email address is required').optional(),
});

const createSessionSchema = z.object({
  purpose: z.enum(['topup', 'license']),
  network: cleanId,
  walletAddress: cleanId.optional(),
  destinationAmount: z
    .string()
    .trim()
    .refine((value) => isDecimalValue(value, 2), 'Invalid amount'),
  paymentToken: cleanToken,
  sourceCurrency: z.string().trim().min(3).max(8).optional(),
});

const sessionParamSchema = z.object({
  id: cleanId,
});

const tokenParamSchema = z.object({
  tokenId: cleanToken,
});

const checkoutBodySchema = z
  .object({
    mandate: z
      .object({
        acceptedAt: z.number().int().positive(),
        ipAddress: z.string().trim().min(1).max(64).optional(),
        userAgent: z.string().trim().min(1).max(512).optional(),
      })
      .optional(),
  })
  .optional();

function parseInput<T extends z.ZodType>(schema: T, raw: unknown): z.infer<T> {
  const parsed = schema.safeParse(raw);
  if (!parsed.success) {
    throw new Failure('Invalid payment request parameters.', 400, 'invalid_request', false);
  }
  return parsed.data;
}

function readHeaderString(req: FastifyRequest, names: readonly string[]): string | null {
  for (const name of names) {
    const raw = req.headers[name];
    if (typeof raw === 'string') {
      const trimmed = raw.trim();
      if (trimmed.length > 0) return trimmed;
    }
  }
  return null;
}

export function resolveGeo(req: FastifyRequest): Geo {
  const rawCountry = readHeaderString(req, [
    'cf-ipcountry',
    'x-vercel-ip-country',
    'x-appengine-country',
    'x-country-code',
  ]);
  const upperCountry = rawCountry ? rawCountry.toUpperCase() : null;
  const country = upperCountry && upperCountry.length === 2 && !IGNORED_GEO_CODES.has(upperCountry) ? upperCountry : null;

  const rawSub = readHeaderString(req, [
    'cf-region-code',
    'x-vercel-ip-country-region',
    'x-appengine-region',
    'x-region-code',
  ]);
  let subdivision: string | null = null;
  if (rawSub) {
    const upperSub = rawSub.toUpperCase();
    const dashIdx = upperSub.indexOf('-');
    const candidate = dashIdx !== -1 ? upperSub.slice(dashIdx + 1) : upperSub;
    if (candidate.length > 0 && candidate.length <= 8 && !IGNORED_GEO_CODES.has(candidate)) {
      subdivision = candidate;
    }
  }

  if (!country) {
    return { country: null, subdivision: null, supported: true, sourceCurrency: 'usd' };
  }
  if (country === 'US') {
    return {
      country: 'US',
      subdivision,
      supported: subdivision !== 'NY',
      sourceCurrency: 'usd',
    };
  }
  if (EU_COUNTRIES.has(country)) {
    return {
      country,
      subdivision,
      supported: true,
      sourceCurrency: 'eur',
    };
  }
  return {
    country,
    subdivision,
    supported: false,
    sourceCurrency: 'usd',
  };
}

export function readClientIp(req: FastifyRequest): string | undefined {
  return normalizePublicIp(typeof req.ip === 'string' ? req.ip : undefined);
}

function readMandateIp(req: FastifyRequest): string {
  const publicIp = readClientIp(req);
  if (publicIp) return publicIp;
  const raw = typeof req.ip === 'string' ? req.ip.trim() : '';
  if (!raw) return '127.0.0.1';
  return raw.toLowerCase().startsWith('::ffff:') ? raw.slice(7) : raw;
}

function resolveNetworkWallet(
  network: string | undefined,
  requestedWallet: string | undefined,
  ownerAddresses: readonly string[],
): string | undefined {
  const allowedSet = new Set(ownerAddresses.map((addr) => addr.toLowerCase()));
  if (requestedWallet !== undefined) {
    const trimmed = requestedWallet.trim();
    if (!allowedSet.has(trimmed.toLowerCase())) {
      throw new Failure('Destination does not match the authenticated account.', 403, 'forbidden', false);
    }
    if (!network) return trimmed;
    if (network.startsWith('eip155:') && isValidEvmAddress(trimmed)) return trimmed;
    if (network.startsWith('solana:') && isValidSolanaAddress(trimmed)) return trimmed;
  }
  if (!network) return undefined;
  if (network.startsWith('eip155:')) {
    return ownerAddresses.find((addr) => isValidEvmAddress(addr));
  }
  if (network.startsWith('solana:')) {
    return ownerAddresses.find((addr) => isValidSolanaAddress(addr));
  }
  return undefined;
}

function sanitizeErrorStatus(error: unknown): { statusCode: number; code: string; message: string; retryable: boolean } {
  if (error instanceof Failure) {
    return {
      statusCode: error.statusCode,
      code: error.code,
      message: error.message,
      retryable: error.retryable,
    };
  }
  const statusCode =
    typeof error === 'object' &&
    error !== null &&
    'statusCode' in error &&
    typeof (error as { statusCode: unknown }).statusCode === 'number'
      ? (error as { statusCode: number }).statusCode
      : 500;
  if (statusCode === 400) {
    return { statusCode: 400, code: 'invalid_request', message: 'Invalid payment request.', retryable: false };
  }
  if (statusCode === 401) {
    return { statusCode: 401, code: 'unauthorized', message: 'Authentication is required to continue.', retryable: false };
  }
  if (statusCode === 402) {
    return { statusCode: 402, code: 'insufficient_balance', message: 'Insufficient balance for this purchase.', retryable: false };
  }
  if (statusCode === 403) {
    return { statusCode: 403, code: 'forbidden', message: 'Account access denied.', retryable: false };
  }
  if (statusCode === 404) {
    return { statusCode: 404, code: 'not_found', message: 'Payment record was not found.', retryable: false };
  }
  if (statusCode === 409) {
    return { statusCode: 409, code: 'conflict', message: 'Payment is currently being processed. Please retry shortly.', retryable: true };
  }
  if (statusCode === 429) {
    return { statusCode: 429, code: 'rate_limited', message: 'Too many payment requests. Please wait and try again.', retryable: true };
  }
  return {
    statusCode: statusCode >= 500 && statusCode < 600 ? statusCode : 500,
    code: 'internal_error',
    message: 'Card checkout request could not be completed.',
    retryable: statusCode >= 500,
  };
}

export const onrampRouter: FastifyPluginAsync<Options> = async (app, opts) => {
  let cachedMode: string | undefined;
  let cachedBridge: Bridge | undefined;
  const pendingWebhooks = new Set<Promise<void>>();

  app.addHook('onClose', async () => {
    if (pendingWebhooks.size > 0) {
      await Promise.allSettled([...pendingWebhooks]);
    }
  });

  const getBridge = (): Bridge => {
    if (opts.bridge) return opts.bridge;
    const mode = getNetworkMode();
    if (!cachedBridge || cachedMode !== mode) {
      cachedMode = mode;
      cachedBridge = new Bridge({
        mode,
        logger: {
          warn: (obj, msg) => app.log.warn(obj, msg),
          error: (obj, msg) => app.log.error(obj, msg),
        },
      });
    }
    return cachedBridge;
  };

  app.setErrorHandler((error, req, reply) => {
    const mapped = sanitizeErrorStatus(error);
    if (mapped.statusCode >= 500) {
      req.log.error({ err: error, code: mapped.code }, 'Onramp route failed');
    }
    return reply.code(mapped.statusCode).send({
      error: mapped.message,
      code: mapped.code,
      retryable: mapped.retryable,
    });
  });

  app.get('/onramp/config', async (req, reply) => {
    const mode = getNetworkMode();
    const cfg = resolveStripeConfig(mode);
    const geo = resolveGeo(req);
    const networks = getActiveNetworks().filter((net) => resolveStripeTarget(net) !== null);
    reply.header('Cache-Control', 'public, max-age=300, stale-while-revalidate=3600');
    reply.header('Vary', 'CF-IPCountry, CF-Region-Code, X-Vercel-IP-Country, X-Vercel-IP-Country-Region');
    return {
      mode,
      publishableKey: cfg.publishableKey,
      appId: cfg.appId,
      networks,
      packs,
      geo,
    };
  });

  app.get('/onramp/quote', async (req, reply) => {
    const query = parseInput(quoteQuerySchema, req.query);
    reply.header('Cache-Control', 'public, max-age=15, stale-while-revalidate=30');
    return getBridge().getQuote({
      network: query.network,
      destinationAmount: query.destinationAmount,
      sourceCurrency: query.sourceCurrency,
    });
  });

  app.post('/onramp/link/intent', async (req) => {
    await resolveCreditOwner(req);
    const input = parseInput(linkIntentSchema, req.body);
    return getBridge().createLinkIntent(input.email);
  });

  app.post('/onramp/link/exchange', async (req) => {
    const identity = await resolveCreditOwner(req);
    const input = parseInput(linkExchangeSchema, req.body);
    return getBridge().exchangeLinkTokens({
      userId: identity.owner,
      authIntentId: input.authIntentId,
      customerId: input.customerId,
      email: input.email,
    });
  });

  app.get('/onramp/customer', async (req) => {
    const identity = await resolveCreditOwner(req);
    const query = parseInput(customerQuerySchema, req.query);
    const ownerAddresses = resolveOwnerAddresses(identity.owner, identity.addresses);
    const walletAddress = resolveNetworkWallet(query.network, query.walletAddress, ownerAddresses);
    const fresh = query.fresh === '1' || query.fresh === 'true';
    return getBridge().getCustomer(identity.owner, {
      fresh,
      network: query.network,
      walletAddress,
      customerIpAddress: readClientIp(req),
    });
  });

  app.delete('/onramp/payment-tokens/:tokenId', async (req) => {
    const identity = await resolveCreditOwner(req);
    const params = parseInput(tokenParamSchema, req.params);
    return getBridge().deletePaymentToken(identity.owner, params.tokenId);
  });

  app.post('/onramp/sessions', async (req) => {
    const identity = await resolveCreditOwner(req);
    const input = parseInput(createSessionSchema, req.body);
    const ownerAddresses = resolveOwnerAddresses(identity.owner, identity.addresses);
    const allowedSet = new Set(ownerAddresses.map((addr) => addr.toLowerCase()));
    const walletAddress =
      input.walletAddress ||
      resolveNetworkWallet(input.network, undefined, ownerAddresses) ||
      identity.userAddress;
    if (!allowedSet.has(walletAddress.trim().toLowerCase())) {
      throw new Failure('Destination does not match the authenticated account.', 403, 'forbidden', false);
    }

    return getBridge().createSession(identity.owner, {
      purpose: input.purpose,
      network: input.network,
      walletAddress,
      destinationAmount: input.destinationAmount,
      paymentToken: input.paymentToken,
      sourceCurrency: input.sourceCurrency,
      customerIpAddress: readClientIp(req),
    });
  });

  app.get('/onramp/sessions/:id', async (req) => {
    const identity = await resolveCreditOwner(req);
    const params = parseInput(sessionParamSchema, req.params);
    const session = await getBridge().getSession(identity.owner, params.id, true);
    return { session };
  });

  app.post('/onramp/sessions/:id/authorize', async (req) => {
    const identity = await resolveCreditOwner(req);
    const params = parseInput(sessionParamSchema, req.params);
    const session = await getBridge().authorizeSession(identity.owner, params.id, req.body);
    return { session };
  });

  app.post('/onramp/sessions/:id/checkout', async (req) => {
    const identity = await resolveCreditOwner(req);
    const params = parseInput(sessionParamSchema, req.params);
    const body = parseInput(checkoutBodySchema, req.body);
    const mandate = body?.mandate
      ? {
          acceptedAt: body.mandate.acceptedAt,
          ipAddress: body.mandate.ipAddress || readMandateIp(req),
          userAgent:
            body.mandate.userAgent ||
            (typeof req.headers['user-agent'] === 'string' && req.headers['user-agent'].trim()
              ? req.headers['user-agent'].trim()
              : 'unknown'),
        }
      : undefined;
    return getBridge().checkoutSession(identity.owner, params.id, mandate);
  });

  await app.register(async (rawScope) => {
    rawScope.addContentTypeParser('application/json', { parseAs: 'string' }, (_req, raw, done) => {
      done(null, raw);
    });

    rawScope.post('/webhooks/stripe', async (req) => {
      if (typeof req.body !== 'string' || req.body.length === 0) {
        throw new Failure('Event payload must be raw text.', 400, 'invalid_webhook', false);
      }
      const signature = typeof req.headers['stripe-signature'] === 'string' ? req.headers['stripe-signature'] : undefined;
      const bridge = getBridge();
      const event = bridge.stripe.verifyWebhook(req.body, signature);

      if (event.type !== 'crypto.onramp_session.updated' || !event.session) {
        return { received: true, ignored: true };
      }

      const remoteSession = event.session;
      const claim = await bridge.store.claimEvent(event.id, event.type, remoteSession.id);
      if (claim === 'duplicate') {
        return { received: true, duplicate: true };
      }
      if (claim === 'in_progress') {
        throw new Failure('Event is already being processed.', 409, 'event_in_progress', true);
      }

      // Synchronous fast pre-commit race check (1 query): release & return 503 if session row hasn't committed yet.
      let existing;
      try {
        existing = await bridge.store.getSessionByStripeId(remoteSession.id);
      } catch (lookupError) {
        try {
          await bridge.store.releaseEvent(event.id);
        } catch (releaseError) {
          req.log.warn(
            { eventId: event.id, error: releaseError instanceof Error ? releaseError.message : String(releaseError) },
            'Failed to release event after lookup error',
          );
        }
        throw lookupError;
      }

      if (!existing) {
        if (bridge.isPreCommitRace(remoteSession, event.created)) {
          try {
            await bridge.store.releaseEvent(event.id);
          } catch (releaseError) {
            req.log.warn(
              { eventId: event.id, error: releaseError instanceof Error ? releaseError.message : String(releaseError) },
              'Failed to release event during pre-commit race',
            );
          }
          throw new Failure('Payment is still initializing. Please retry shortly.', 503, 'session_pending_commit', true);
        }
        await bridge.store.completeEvent(event.id);
        return { received: true };
      }

      // Webhook Bug #2 fix: ACK 200 immediately and run fulfillment asynchronously (with startOnrampRecovery safety net).
      const backgroundTask = (async () => {
        try {
          await bridge.handleWebhookSession(remoteSession, event.created);
          await bridge.store.completeEvent(event.id);
        } catch (error) {
          req.log.error(
            {
              eventId: event.id,
              stripeSessionId: remoteSession.id,
              error: error instanceof Error ? error.message : String(error),
            },
            'Async webhook fulfillment failed; releasing event for retry',
          );
          try {
            await bridge.store.releaseEvent(event.id);
          } catch (releaseError) {
            req.log.warn(
              { eventId: event.id, error: releaseError instanceof Error ? releaseError.message : String(releaseError) },
              'Failed to release unclaimed webhook event',
            );
          }
        }
      })();
      pendingWebhooks.add(backgroundTask);
      void backgroundTask.finally(() => {
        pendingWebhooks.delete(backgroundTask);
      });

      return { received: true };
    });
  });
};
