import type { FastifyInstance } from 'fastify';
import { createSessionToken } from '../../auth/token.js';
import { parseAddress } from '../../databases/address.js';

export const TEST_SESSION_SECRET = 'test-session-secret-0123456789abcdef';

export function ensureTestSessionSecret(): void {
  process.env.THIRDWEB_WEBHOOK_SECRET ||= TEST_SESSION_SECRET;
}

export function tokenForAddress(rawAddress: string, options?: { embedded?: boolean }): string {
  ensureTestSessionSecret();
  const parsed = parseAddress(rawAddress);
  return createSessionToken(
    parsed.kind === 'evm'
      ? { evmAddress: parsed.value, svmAddress: '' }
      : { evmAddress: '', svmAddress: parsed.value },
    options,
  );
}

/**
 * Automatically attaches a valid HMAC `x-session-token` whenever a unit test passes
 * `x-session-user-address` without an explicit token, keeping unauthenticated requests unauthenticated.
 */
export function attachTestSessionHook(
  app: FastifyInstance,
  options?: { embedded?: boolean },
): void {
  ensureTestSessionSecret();
  app.addHook('onRequest', async (request) => {
    if (request.headers['x-session-token']) return;
    const raw = request.headers['x-session-user-address'];
    if (typeof raw !== 'string' || !raw.trim()) return;
    try {
      request.headers['x-session-token'] = tokenForAddress(raw, options);
    } catch {
      // Leave malformed address headers unauthenticated so validation tests assert 400/401
    }
  });
}
