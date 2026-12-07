import { timingSafeEqual } from 'node:crypto';
import type { FastifyInstance, FastifyReply, FastifyRequest } from 'fastify';
import { getOAuthConfig, isProvider } from './config.js';
import { renderPopupResultHtml, renderTelegramCallbackHtml } from './popup.js';
import { buildAuthorizationUrl, exchangeGoogleCode, exchangeProviderCode, verifyTelegramAuthData } from './providers.js';
import { finalizeOAuthSession, verifyOAuthState } from './session.js';

function isAllowedClientId(clientId: string): boolean {
  const expected = (process.env.THIRDWEB_CLIENT_ID || '').trim();
  if (!expected || !clientId) return false;
  const a = Buffer.from(clientId, 'utf8');
  const b = Buffer.from(expected, 'utf8');
  return a.length === b.length && timingSafeEqual(a, b);
}

function sendPopupError(reply: FastifyReply, errorString: string, targetOrigin?: string | null, statusCode = 400) {
  return reply
    .code(statusCode)
    .type('text/html; charset=utf-8')
    .send(renderPopupResultHtml({ success: false, errorString, targetOrigin }));
}

export async function oauthRouter(app: FastifyInstance) {
  app.get('/:provider/start', async (req: FastifyRequest, reply: FastifyReply) => {
    const { provider } = req.params as { provider: string };
    const query = (req.query || {}) as { clientId?: string; origin?: string };
    const normalized = provider.toLowerCase();
    const config = getOAuthConfig();
    const clientId = (query.clientId ?? '').trim();
    if (!clientId) {
      return sendPopupError(reply, 'Missing clientId');
    }
    if (!isAllowedClientId(clientId)) {
      return sendPopupError(reply, 'Invalid clientId', query.origin, 403);
    }
    if (!isProvider(normalized)) {
      return sendPopupError(reply, `Unsupported OAuth provider: ${provider}`);
    }
    return reply.redirect(buildAuthorizationUrl(normalized, config, { clientId, origin: query.origin }));
  });

  app.get('/:provider/callback', async (req: FastifyRequest, reply: FastifyReply) => {
    const { provider } = req.params as { provider: string };
    const query = (req.query || {}) as Record<string, string | undefined>;
    const normalized = provider.toLowerCase();
    const config = getOAuthConfig();

    if (query.error) {
      return sendPopupError(reply, query.error_description || query.error, undefined, 200);
    }

    const statePayload = isProvider(normalized) && query.state ? verifyOAuthState(query.state, normalized) : null;
    if (!statePayload || !isProvider(normalized)) {
      return sendPopupError(reply, 'Invalid or expired OAuth state');
    }

    if (normalized === 'telegram') {
      if (query.id && query.hash) {
        try {
          const profile = verifyTelegramAuthData(query, config.telegram.accessToken);
          const { authResult, socialProfile } = await finalizeOAuthSession(profile, statePayload.clientId);
          return reply
            .type('text/html; charset=utf-8')
            .send(renderPopupResultHtml({ success: true, authResult, socialProfile, targetOrigin: statePayload.origin }));
        } catch (err: any) {
          return sendPopupError(
            reply,
            err instanceof Error ? err.message : 'Telegram authentication failed',
            statePayload.origin,
          );
        }
      }
      return reply.type('text/html; charset=utf-8').send(renderTelegramCallbackHtml(query.state!, statePayload.origin));
    }

    const code = (query.code || '').trim();
    if (!code) {
      return sendPopupError(reply, 'Missing authorization code');
    }

    try {
      const redirectUri = `${config.apiBaseUrl}/api/oauth/${normalized}/callback`;
      const profile = await exchangeProviderCode(normalized, config, {
        code,
        redirectUri,
        codeVerifier: statePayload.codeVerifier,
      });
      const { authResult, socialProfile } = await finalizeOAuthSession(profile, statePayload.clientId);
      return reply
        .type('text/html; charset=utf-8')
        .send(renderPopupResultHtml({ success: true, authResult, socialProfile, targetOrigin: statePayload.origin }));
    } catch (err: any) {
      return sendPopupError(
        reply,
        err instanceof Error ? err.message : 'OAuth exchange failed',
        statePayload.origin,
      );
    }
  });

  app.post('/google/exchange', async (req: FastifyRequest, reply: FastifyReply) => {
    const body = (req.body || {}) as { code?: string; redirectUri?: string; clientId?: string };
    const config = getOAuthConfig();
    const code = (body.code || '').trim();
    if (!code) {
      return reply.code(400).send({ error: 'Missing Google authorization code' });
    }
    const redirectUri = (body.redirectUri || '').trim();
    if (!redirectUri) {
      return reply.code(400).send({ error: 'Missing redirectUri' });
    }
    const clientId = (body.clientId ?? '').trim();
    if (!clientId) {
      return reply.code(400).send({ error: 'Missing clientId' });
    }
    if (!isAllowedClientId(clientId)) {
      return reply.code(403).send({ error: 'Invalid clientId' });
    }
    try {
      const profile = await exchangeGoogleCode({
        code,
        redirectUri,
        clientId: config.google.clientId,
        clientSecret: config.google.clientSecret,
      });
      return await finalizeOAuthSession(profile, clientId);
    } catch (err: any) {
      return reply
        .code(400)
        .send({ error: err instanceof Error ? err.message : 'Google OAuth exchange failed' });
    }
  });

  app.post('/telegram/verify', async (req: FastifyRequest, reply: FastifyReply) => {
    const body = (req.body || {}) as {
      state?: string;
      tgAuthResult?: string | Record<string, any>;
      clientId?: string;
    };
    const config = getOAuthConfig();

    const suppliedClientId = (body.clientId ?? '').trim();
    if (suppliedClientId && !isAllowedClientId(suppliedClientId)) {
      return reply.code(403).send({ error: 'Invalid clientId' });
    }
    let resolvedClientId = suppliedClientId;
    if (body.state) {
      const statePayload = verifyOAuthState(body.state, 'telegram');
      if (!statePayload) {
        return reply.code(400).send({ error: 'Invalid or expired Telegram OAuth state' });
      }
      resolvedClientId = statePayload.clientId;
    }
    if (!resolvedClientId) {
      return reply.code(400).send({ error: 'Missing clientId' });
    }
    if (!isAllowedClientId(resolvedClientId)) {
      return reply.code(403).send({ error: 'Invalid clientId' });
    }

    let authData: Record<string, any> | null = null;
    if (typeof body.tgAuthResult === 'string' && body.tgAuthResult.trim()) {
      try {
        const parsed = JSON.parse(Buffer.from(body.tgAuthResult.trim(), 'base64url').toString('utf8'));
        if (parsed && typeof parsed === 'object') authData = parsed;
      } catch {
        return reply.code(400).send({ error: 'Malformed tgAuthResult payload' });
      }
    } else if (body.tgAuthResult && typeof body.tgAuthResult === 'object') {
      authData = body.tgAuthResult;
    }

    if (!authData) {
      return reply.code(400).send({ error: 'Missing Telegram authorization data' });
    }

    try {
      const profile = verifyTelegramAuthData(authData, config.telegram.accessToken);
      return await finalizeOAuthSession(profile, resolvedClientId);
    } catch (err: any) {
      return reply
        .code(400)
        .send({ error: err instanceof Error ? err.message : 'Telegram verification failed' });
    }
  });
}
