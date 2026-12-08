import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { authenticate, resolveCreditOwner } from './auth.js';
import { packs } from './packs.js';
import { creditStore, type CreditStore } from './store.js';
import { isSwapProvider, swapMeta, swapRouter } from './swap.js';
import { resolveErrorStatus, sanitizeClientError } from '../broker/errors.js';
import { valkeyCache } from '../broker/valkey.js';

const PROMO_SUBNET_WINDOW_SEC = 24 * 60 * 60;
const PROMO_SUBNET_MAX_CLAIMS = 3;
const PROMO_SUBNET_FALLBACK_MAX_KEYS = 2048;
const promoSubnetClaims = new Map<string, number[]>();

function clientSubnetKey(req: { ip?: string }): string {
  const raw = (req.ip || 'unknown').trim().replace(/^::ffff:/i, '');
  const ipv4 = raw.split('.');
  if (ipv4.length === 4 && ipv4.every((part) => /^\d+$/.test(part))) {
    return `${ipv4[0]}.${ipv4[1]}.${ipv4[2]}.0/24`;
  }
  if (raw.includes(':')) {
    const parts = raw.toLowerCase().split(':').slice(0, 3);
    return `${parts.join(':')}::/48`;
  }
  return raw;
}

async function checkPromoSubnetLimit(subnet: string): Promise<void> {
  const key = `promo:subnet:${subnet}`;
  try {
    const current = Number((await valkeyCache.get(key)) ?? '0');
    if (Number.isFinite(current) && current >= PROMO_SUBNET_MAX_CLAIMS) {
      throw Object.assign(new Error('Too many campaign claims from this network. Please try again later.'), { statusCode: 429 });
    }
    return;
  } catch (err: any) {
    if (err?.statusCode === 429) throw err;
    console.warn('[CreditsRouter] Promo subnet limit lookup degraded to local cache:', err instanceof Error ? err.message : err);
  }
  const now = Date.now();
  const active = (promoSubnetClaims.get(subnet) ?? []).filter((ts) => now - ts < PROMO_SUBNET_WINDOW_SEC * 1000);
  if (active.length >= PROMO_SUBNET_MAX_CLAIMS) {
    throw Object.assign(new Error('Too many campaign claims from this network. Please try again later.'), { statusCode: 429 });
  }
}

async function recordPromoSubnetClaim(subnet: string): Promise<void> {
  const key = `promo:subnet:${subnet}`;
  try {
    const count = await valkeyCache.incr(key);
    if (count === 1) await valkeyCache.expire(key, PROMO_SUBNET_WINDOW_SEC);
    return;
  } catch (err) {
    console.warn('[CreditsRouter] Promo subnet claim counter degraded to local cache:', err instanceof Error ? err.message : err);
  }
  const now = Date.now();
  const active = (promoSubnetClaims.get(subnet) ?? []).filter((ts) => now - ts < PROMO_SUBNET_WINDOW_SEC * 1000);
  if (!promoSubnetClaims.has(subnet) && promoSubnetClaims.size >= PROMO_SUBNET_FALLBACK_MAX_KEYS) {
    const oldest = promoSubnetClaims.keys().next().value;
    if (oldest !== undefined) promoSubnetClaims.delete(oldest);
  }
  promoSubnetClaims.set(subnet, [...active, now]);
}

function body<T extends z.ZodType>(schema: T, raw: unknown): z.infer<T> {
  const parsed = schema.safeParse(raw);
  if (!parsed.success) throw Object.assign(new Error('Invalid payment request'), { statusCode: 400 });
  return parsed.data;
}

function publicMeta(store: CreditStore) {
  return {
    packs,
    ...swapMeta(),
    environment: store.environment,
  };
}

export const creditsRouter: FastifyPluginAsync = async (app) => {
  app.setErrorHandler((err, request, reply) => {
    const status = resolveErrorStatus(err, 500);
    if (status >= 500) {
      request.log.error(err, '[CreditsRouter] Unhandled credit route error');
    } else {
      request.log.warn({ err, status }, '[CreditsRouter] Credit client error');
    }
    return reply.status(status).send({
      error: sanitizeClientError(err, 'Payment request failed. Please try again.'),
    });
  });

  const key = (headers: Record<string, unknown>) => body(z.string().min(8).max(128), headers['x-idempotency-key']);

  app.get('/credits/promo', async () => {
    const store = creditStore();
    const promo = await store.publicPromoStatus();
    return { promo, ...publicMeta(store) };
  });

  app.get('/credits/balance', async (req) => {
    const store = creditStore();
    const identity = await resolveCreditOwner(req);
    const bal = await store.balance(identity.owner);
    return { userAddress: identity.userAddress, ...bal, ...publicMeta(store) };
  });

  app.post('/credits/promo/claim', async (req) => {
    const store = creditStore();
    const identity = await authenticate(req);
    const subnet = clientSubnetKey(req);
    await checkPromoSubnetLimit(subnet);
    const bal = await store.claimPromo(identity.owner, identity.promoIdentityHash, key(req.headers));
    await recordPromoSubnetClaim(subnet);
    return { userAddress: identity.userAddress, ...bal, ...publicMeta(store) };
  });

  if (isSwapProvider()) {
    await app.register(swapRouter);
  }
};
