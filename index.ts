import { getFacilitatorChains, getNetworkMode, installPaymentLifecycle, recoverPayments } from './broker/payment.js';
import Fastify from 'fastify';
import cors from '@fastify/cors';
import multipart from '@fastify/multipart';
import fastifySwagger from '@fastify/swagger';
import fastifySwaggerUi from '@fastify/swagger-ui';
import * as dotenv from 'dotenv';
import { resolve } from 'path';
import { databaseRouter } from './databases/router.js';
import { showcaseRouter } from './databases/showcase.js';
import { generationRouter } from './generation/router.js';
import { editingRouter } from './editing/router.js';
import { scribeRouter } from './scribe/router.js';
import { scribeQueue } from './scribe/service.js';
import { vibeRouter } from './agents/vibe/router.js';
import { strudelRouter } from './agents/composer/router.js';
import { directorRouter } from './agents/director/router.js';
import { stopDirectorWorkers } from './agents/director/clips.js';
import voiceRoutes from './voice/index.js';
import { voiceService } from './voice/service.js';
import { checksRouter } from './checks/router.js';
import { checksService } from './checks/service.js';
import { runMigrations } from './databases/migrate.js';
import { optionsRouter } from './options.js';
import { valkey, closeSubscriptions } from './broker/valkey.js';
import { creditsRouter } from './credits/router.js';
import { creditStore } from './credits/store.js';
import { PayPal } from './credits/paypal.js';
import { Thirdweb } from './credits/thirdweb.js';
import { installCreditBilling, recoverCreditServices } from './credits/billing.js';
import { oauthRouter } from './oauth/router.js';
import { authRouter, blogRouter } from './blog/router.js';
import { hydrateVerifiedSession } from './blog/session.js';
import { snippetRouter } from './snippets/router.js';
import { snippetQueue } from './snippets/service.js';

dotenv.config({ path: resolve(process.cwd(), '.env') });

const PORT = parseInt(process.env.PORT || '3005', 10);
const HOST = process.env.HOST || '0.0.0.0';

const app = Fastify({
  bodyLimit: 20 * 1024 * 1024,
  requestTimeout: 0,
  logger: {
    level: process.env.LOG_LEVEL || 'info',
  },
});

let databaseReady = false;

async function main() {
  const mode = getNetworkMode();
  void getFacilitatorChains().catch((err) => {
    app.log.warn(err, 'Failed to warm Compose facilitator chain cache at startup');
  });
  installPaymentLifecycle(app);
  if (process.env.CREDITS_ENABLED === 'true') installCreditBilling(app);
  // Ensure database tables exist
  try {
    await runMigrations();
    databaseReady = true;
  } catch (err) {
    app.log.error(err, 'Failed to run database migrations at startup');
  }

  // Register CORS: exact first-party allowlist gets credentialed reflection; public/SDK origins get wildcard without credentials
  const ALLOWED_CREDENTIAL_ORIGINS = new Set([
    'https://rawchunks.space',
    'https://www.rawchunks.space',
    'https://app.rawchunks.space',
    'https://docs.rawchunks.space',
  ]);
  const isTrustedCredentialOrigin = (origin?: string): boolean => {
    if (!origin) return false;
    if (ALLOWED_CREDENTIAL_ORIGINS.has(origin)) return true;
    return /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(origin);
  };
  await app.register(cors, {
    delegator: (req, callback) => {
      const origin = typeof req.headers.origin === 'string' ? req.headers.origin : undefined;
      const trusted = isTrustedCredentialOrigin(origin);
      callback(null, {
        origin: trusted ? true : '*',
        credentials: trusted,
        methods: ['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'],
        exposedHeaders: [
          'PAYMENT-REQUIRED',
          'PAYMENT-RESPONSE',
          'X-Receipt',
          'X-Transaction-Hash',
          'x-session-budget-limit',
          'x-session-budget-used',
          'x-session-budget-locked',
          'x-session-budget-remaining',
          'x-credit-hold-id',
          'x-credit-charged-atomics',
          'x-creator-exempt',
          'x-session-invalid',
        ],
        maxAge: 86400,
      });
    },
  });

  // Register Multipart for Audio & File Uploads (up to 250MB)
  await app.register(multipart, {
    limits: {
      fileSize: 250 * 1024 * 1024,
    },
  });

  // Hydrate verified session identity once per request (~0.01ms local HMAC fast path; cached Thirdweb/Compose fallback)
  app.addHook('preHandler', hydrateVerifiedSession);

  // Register Swagger Documentation
  await app.register(fastifySwagger, {
    openapi: {
      info: {
        title: 'RawChunks API',
        description: 'Production AI-Native Music Generation & DAW Editing Protocol (ACE-Step XL 1.5)',
        version: '1.0.0',
      },
      servers: [
        { url: 'https://api.rawchunks.space', description: 'Production API' },
        { url: 'http://localhost:3005', description: 'Local Development' },
      ],
    },
  });

  await app.register(fastifySwaggerUi, {
    routePrefix: '/docs',
    uiConfig: {
      docExpansion: 'list',
      deepLinking: true,
    },
  });

  // Root & Health checks for GCP Load Balancer NEG and monitoring
  app.get('/', async () => ({
    status: 'healthy',
    timestamp: new Date().toISOString(),
    service: 'rawchunks-api',
  }));

  app.get('/health', async (_request, reply) => {
    if (!databaseReady) reply.code(503);
    return {
      status: databaseReady ? 'healthy' : 'unavailable',
      timestamp: new Date().toISOString(),
      services: {
        databases: databaseReady ? 'connected' : 'unavailable',
        generation: 'ready',
        editing: 'ready',
        storage: 'r2-isolated',
      },
    };
  });

  // Register Namespaced Service Routes
  await app.register(optionsRouter, { prefix: '/api' });
  if (process.env.CREDITS_ENABLED === 'true') {
    if (!process.env.THIRDWEB_CLIENT_ID || !process.env.CREDITS_IDENTITY_FACTORY_ADDRESS) {
      throw new Error('Credit ownership verification is not configured');
    }
    if (mode === 'testnet' && (!process.env.PAYPAL_CLIENT_ID || !process.env.PAYPAL_CLIENT_SECRET || !process.env.COINFLOW_SANDBOX_API_KEY)) {
      throw new Error('Testnet credit payment configuration is incomplete');
    }
    if (mode === 'mainnet' && !process.env.THIRDWEB_WEBHOOK_SECRET) {
      throw new Error('Mainnet Thirdweb webhook secret is not configured');
    }
    const credits = creditStore();
    await credits.migrate();
    await app.register(creditsRouter, { prefix: '/api' });
    const provider = mode === 'mainnet' ? new Thirdweb(credits) : new PayPal(credits);
    let recovering = false;
    const recover = async () => {
      if (recovering) return;
      recovering = true;
      try {
        const pending = await credits.tx(c => c.query("SELECT id FROM credit_operations WHERE environment=$1 AND kind='purchase' AND status='pending' AND created_at>now()-interval '3 days' ORDER BY updated_at ASC, created_at ASC LIMIT 20", [credits.environment]));
        for (const row of pending.rows) {
          try { await provider.reconcile(row.id); }
          catch { app.log.warn({ operationId: row.id }, 'Payment reconciliation will retry'); }
          finally {
            await credits.tx(c => c.query("UPDATE credit_operations SET updated_at=now() WHERE environment=$1 AND id=$2 AND status='pending'", [credits.environment, row.id])).catch(() => {});
          }
        }
        await recoverCreditServices();
      } catch { app.log.error('Credit recovery unavailable'); }
      finally { recovering = false; }
    };
    const timer = setInterval(() => void recover(), 30000);
    timer.unref();
    app.addHook('onClose', async () => { clearInterval(timer); await credits.pool.end?.(); });
  }
  let paymentRecoveryRunning = false;
  const paymentRecovery = setInterval(() => {
    if (paymentRecoveryRunning) return;
    paymentRecoveryRunning = true;
    void recoverPayments().catch(() => app.log.warn('Payment recovery will retry')).finally(() => { paymentRecoveryRunning = false; });
  }, 30000);
  paymentRecovery.unref();
  app.addHook('onClose', async () => { clearInterval(paymentRecovery); });
  await app.register(databaseRouter, { prefix: '/api' });
  await app.register(showcaseRouter, { prefix: '/api' });
  await app.register(generationRouter, { prefix: '/api/generation' });
  await app.register(editingRouter, { prefix: '/api/editing' });
  await app.register(vibeRouter, { prefix: '/api/vibe' });
  await app.register(vibeRouter, { prefix: '/vibe' });
  await app.register(strudelRouter, { prefix: '/api/strudel' });
  await app.register(strudelRouter, { prefix: '/strudel' });
  await app.register(directorRouter, { prefix: '/api/video' });
  await app.register(directorRouter, { prefix: '/video' });
  await app.register(scribeRouter, { prefix: '/api/lyrics' });
  await app.register(scribeRouter, { prefix: '/lyrics' });
  await app.register(voiceRoutes, { prefix: '/api/voices' });
  await app.register(voiceRoutes, { prefix: '/voices' });
  await app.register(checksRouter, { prefix: '/api/checks' });
  await app.register(checksRouter, { prefix: '/checks' });
  await app.register(oauthRouter, { prefix: '/api/oauth' });
  await app.register(oauthRouter, { prefix: '/oauth' });
  await app.register(authRouter, { prefix: '/api/auth' });
  await app.register(blogRouter, { prefix: '/api/blog' });
  await app.register(snippetRouter);

  // Top-level clean one-word developer endpoints for external integrations & SDK
  const forward = (url: string) => async (req: any, reply: any) => {
    const res = await app.inject({
      method: req.method,
      url,
      query: req.query,
      payload: req.body,
      headers: req.headers,
    });
    return reply.code(res.statusCode).headers(res.headers).send(res.body);
  };

  app.post('/generate', forward('/api/generation/generate'));
  app.get('/status/:taskId', async (req: any, reply) => forward(`/api/generation/status/${encodeURIComponent(req.params.taskId)}`)(req, reply));
  app.get('/songs', forward('/api/songs'));
  app.get('/earnings', forward('/api/earnings'));
  app.get('/songs/:id', async (req: any, reply: any) => forward(`/api/songs/${encodeURIComponent(req.params.id)}`)(req, reply));
  app.get('/songs/:id/stream', async (req: any, reply: any) => forward(`/api/songs/${encodeURIComponent(req.params.id)}/stream`)(req, reply));
  app.get('/stream/:id', async (req: any, reply: any) => forward(`/api/songs/${encodeURIComponent(req.params.id)}/stream`)(req, reply));
  app.post('/sample', forward('/api/generation/sample'));
  app.post('/format', forward('/api/generation/format'));
  app.post('/edit', forward('/api/editing/edit'));
  app.post('/layer', forward('/api/editing/layer'));
  app.post('/extend', forward('/api/editing/extend'));
  app.post('/remix', forward('/api/editing/remix'));
  app.post('/isolate', forward('/api/editing/isolate'));
  app.post('/reset', forward('/api/editing/reset'));
  app.post('/voice', forward('/voices'));
  app.put('/user', forward('/api/user'));
  app.patch('/user/profile', forward('/api/user/profile'));
  app.put('/user/profile', forward('/api/user/profile'));
  app.post('/user/profile', forward('/api/user/profile'));
  app.get('/user/:address', async (req: any, reply: any) => {
    return forward(`/api/user/${encodeURIComponent(req.params.address)}`)(req, reply);
  });
  app.post('/user/consent', forward('/api/user/consent'));
  app.put('/user/consent', forward('/api/user/consent'));
  app.get('/user/consent/:address', async (req: any, reply: any) => {
    return forward(`/api/user/consent/${encodeURIComponent(req.params.address)}`)(req, reply);
  });
  app.post('/user/guides', forward('/api/user/guides'));
  app.put('/user/guides', forward('/api/user/guides'));
  app.get('/user/guides/:address', async (req: any, reply: any) => {
    return forward(`/api/user/guides/${encodeURIComponent(req.params.address)}`)(req, reply);
  });

  app.addHook('onClose', async () => { await stopDirectorWorkers(); await checksService.stop(); await snippetQueue.stop(); await scribeQueue.stop(); await voiceService.stop(); await closeSubscriptions(); await valkey.quit(); });
  const shutdown = () => {
    void app.close().catch(error => {
      app.log.error(error, 'Failed to drain API connections');
      process.exitCode = 1;
    });
  };
  process.once('SIGTERM', shutdown);
  process.once('SIGINT', shutdown);
  app.addHook('onClose', async () => {
    process.removeListener('SIGTERM', shutdown);
    process.removeListener('SIGINT', shutdown);
  });

  try {
    await app.listen({ port: PORT, host: HOST });
    if (databaseReady) {
      voiceService.start();
      checksService.start();
      scribeQueue.start();
      snippetQueue.start();
    }
    app.log.info(`RawChunks Backend running at http://${HOST}:${PORT}`);
  } catch (err) {
    app.log.error(err);
    process.exit(1);
  }
}

main();
