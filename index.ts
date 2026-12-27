import { resolve } from 'path';
import * as dotenv from 'dotenv';
import Fastify from 'fastify';
import cors from '@fastify/cors';
import multipart from '@fastify/multipart';
import rateLimit from '@fastify/rate-limit';
import fastifySwagger from '@fastify/swagger';
import fastifySwaggerUi from '@fastify/swagger-ui';
import { runtime } from './config.js';
import { getFacilitatorChains, getNetworkMode } from './broker/chains.js';
import { applyExposedHeaders, PaymentError } from './broker/compose.js';
import { resolveErrorStatus, sanitizeClientError } from './broker/errors.js';
import { installPaymentLifecycle } from './broker/payment.js';
import { recoverPayments } from './broker/recovery.js';
import { closeSubscriptions, createLeaderLease, valkey, type LeaderLease } from './broker/valkey.js';
import { authRouter } from './auth/router.js';
import { hydrateVerifiedSession } from './auth/session.js';
import { isTrustedOrigin } from './auth/token.js';
import { blogRouter } from './blog/router.js';
import { oauthRouter } from './oauth/router.js';
import { databaseRouter } from './databases/router.js';
import { showcaseRouter } from './databases/showcase.js';
import { runMigrations } from './databases/migrate.js';
import { flushBufferedSongPlays } from './databases/social.js';
import { generationRouter } from './generation/router.js';
import { editingRouter, frontierEditingRouter } from './editing/router.js';
import { provenanceRoutes } from './editing/verify.js';
import { storageRouter, ipfsRouter } from './storage/router.js';
import { canonicalizePrivateR2UrlsDeep, presignPrivateR2UrlsDeep } from './storage/bucket.js';
import { drainInFlightUploads, serveInternalMedia } from './storage/r2.js';
import { roomsRouter } from './broker/rooms.js';
import { scribeRouter } from './scribe/router.js';
import { scribeQueue } from './scribe/queue.js';
import { vibeRouter } from './agents/vibe/router.js';
import { strudelRouter } from './agents/editor/composer/router.js';
import { editorRouter } from './agents/editor/router.js';
import { directorRouter } from './agents/director/router.js';
import { abortAllDirectorJobs } from './agents/director/jobs.js';
import { voiceRouter } from './voice/router.js';
import { voiceService } from './voice/service.js';
import { purgeExpiredVerifications, verifyVoiceRoutes } from './voice/verify.js';
import { takedownRoutes } from './voice/takedown.js';
import { getRootCertPem } from './generation/provenance.js';
import { checksRouter } from './checks/router.js';
import { checksService } from './checks/service.js';
import { reconcileSampleScans } from './checks/samples.js';
import { optionsRouter } from './options/router.js';
import { creditsRouter } from './credits/router.js';
import { creditStore, setPlatformRevenueListener } from './credits/store.js';
import { installCreditBilling, startCreditRecovery } from './credits/billing.js';
import { checkoutRouter } from './checkout/router.js';
import { checkoutStore } from './checkout/store.js';
import { assertStripeConfig, resolveMode as resolveStripeMode } from './checkout/stripe.js';
import {
  executePlatformPayout,
  platformPayoutStore,
  scheduleImmediatePlatformPayout,
} from './payouts/platform.js';
import { payoutsRouter } from './payouts/router.js';
import { payoutsStore } from './payouts/store.js';
import { licensesRouter } from './licenses/router.js';
import { licensesStore } from './licenses/store.js';
import { snippetRouter } from './snippets/router.js';
import { snippetQueue } from './snippets/service.js';

dotenv.config({ path: resolve(process.cwd(), '.env') });

const PORT = parseInt(process.env.PORT || '3005', 10);
const HOST = process.env.HOST || '0.0.0.0';

const ALIAS_READ_METHODS = new Set(['GET', 'HEAD', 'OPTIONS']);
const ALIAS_POST_METHODS = new Set(['POST', 'OPTIONS']);
const ALIAS_EXACT = new Map<string, { target: string; methods: ReadonlySet<string> }>([
  ['/generate', { target: '/api/generation/generate', methods: ALIAS_POST_METHODS }],
  ['/songs', { target: '/api/songs', methods: ALIAS_READ_METHODS }],
  ['/earnings', { target: '/api/earnings', methods: ALIAS_READ_METHODS }],
  ['/sample', { target: '/api/generation/sample', methods: ALIAS_POST_METHODS }],
  ['/format', { target: '/api/generation/format', methods: ALIAS_POST_METHODS }],
  ['/edit', { target: '/api/editing/edit', methods: ALIAS_POST_METHODS }],
  ['/layer', { target: '/api/editing/layer', methods: ALIAS_POST_METHODS }],
  ['/extend', { target: '/api/editing/extend', methods: ALIAS_POST_METHODS }],
  ['/accompany', { target: '/api/editing/accompany', methods: ALIAS_POST_METHODS }],
  ['/remix', { target: '/api/editing/remix', methods: ALIAS_POST_METHODS }],
  ['/isolate', { target: '/api/editing/isolate', methods: ALIAS_POST_METHODS }],
  ['/reset', { target: '/api/editing/reset', methods: ALIAS_POST_METHODS }],
  ['/voice', { target: '/voices', methods: ALIAS_POST_METHODS }],
  ['/user', { target: '/api/user', methods: new Set(['PUT', 'OPTIONS']) }],
  ['/user/profile', { target: '/api/user/profile', methods: new Set(['PATCH', 'PUT', 'POST', 'OPTIONS']) }],
  ['/user/consent', { target: '/api/user/consent', methods: new Set(['POST', 'PUT', 'OPTIONS']) }],
  ['/user/guides', { target: '/api/user/guides', methods: new Set(['POST', 'PUT', 'OPTIONS']) }],
]);

function rewriteAliasUrl(req: { method?: string; url?: string }): string {
  const rawUrl = req.url || '/';
  const qIdx = rawUrl.indexOf('?');
  const pathname = qIdx === -1 ? rawUrl : rawUrl.slice(0, qIdx);
  const search = qIdx === -1 ? '' : rawUrl.slice(qIdx);
  const method = (req.method || 'GET').toUpperCase();

  const exact = ALIAS_EXACT.get(pathname);
  if (exact && exact.methods.has(method)) {
    return `${exact.target}${search}`;
  }

  if (ALIAS_READ_METHODS.has(method)) {
    const segments = pathname.split('/');
    if (segments.length === 3 && segments[2].length > 0) {
      if (segments[1] === 'status') return `/api/generation/status/${segments[2]}${search}`;
      if (segments[1] === 'songs') return `/api/songs/${segments[2]}${search}`;
      if (segments[1] === 'stream') return `/api/songs/${segments[2]}/stream${search}`;
      if (segments[1] === 'user') return `/api/user/${segments[2]}${search}`;
    } else if (segments.length === 4 && segments[2].length > 0 && segments[3].length > 0) {
      if (segments[1] === 'songs' && segments[3] === 'stream') {
        return `/api/songs/${segments[2]}/stream${search}`;
      }
      if (segments[1] === 'user' && (segments[2] === 'consent' || segments[2] === 'guides')) {
        return `/api/user/${segments[2]}/${segments[3]}${search}`;
      }
    }
  }

  return rawUrl;
}

const app = Fastify({
  trustProxy: true,
  bodyLimit: 20 * 1024 * 1024,
  requestTimeout: 0,
  rewriteUrl: (req) => rewriteAliasUrl(req),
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

  // Ensure database tables exist — fail fast on migration errors so K8s restarts the pod cleanly instead of serving 503 forever
  try {
    await runMigrations();
    databaseReady = true;
  } catch (err) {
    app.log.error(err, 'Failed to run database migrations at startup');
    process.exit(1);
    return;
  }

  // Register CORS: exact first-party allowlist gets credentialed reflection; public/SDK origins get wildcard without credentials
  await app.register(cors, {
    delegator: (req, callback) => {
      const origin = typeof req.headers.origin === 'string' ? req.headers.origin : undefined;
      const trusted = isTrustedOrigin(origin);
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
          'Server-Timing',
          'Accept-Ranges',
          'Content-Range',
          'Content-Length',
          'ETag',
          'X-Provenance-Signed',
          'X-Provenance-Mode',
          'X-Provenance-SHA256',
          'X-Provenance-Manifest-Bytes',
          'X-Provenance-Digital-Source-Type',
          'X-Provenance-Sidecar-Filename',
          'X-Provenance-Extension',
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

  // Strip ephemeral SigV4 presigned query params back to canonical private bucket URLs before persistence/lookup
  app.addHook('preValidation', async (request) => {
    if (request.body && typeof request.body === 'object') {
      request.body = canonicalizePrivateR2UrlsDeep(request.body);
    }
    if (request.query && typeof request.query === 'object') {
      const q = request.query as Record<string, unknown>;
      if (typeof q.url === 'string' && q.url.includes('.r2.cloudflarestorage.com/')) {
        q.url = canonicalizePrivateR2UrlsDeep(q.url);
      }
    }
  });

  // Sign private versions/loras R2 URLs on authorized JSON responses with short-lived (15m) SigV4 GET URLs
  app.addHook('preSerialization', async (request, reply, payload) => {
    if (reply.statusCode >= 400 || !payload || typeof payload !== 'object') return payload;
    const isAuthed = Boolean(
      (request as any).verifiedSession?.sub ||
        request.headers['x-session-token'] ||
        request.headers['x-wallet-auth-token'] ||
        request.headers.authorization,
    );
    if (!isAuthed) return payload;
    return presignPrivateR2UrlsDeep(payload);
  });

  // Enforce HSTS across all API responses behind HTTPS ingress
  app.addHook('onSend', async (_request, reply, payload) => {
    if (!reply.getHeader('Strict-Transport-Security')) {
      reply.header('Strict-Transport-Security', 'max-age=31536000; includeSubDomains');
    }
    return payload;
  });

  // Global fail-closed error sanitizer: log full diagnostics server-side, never leak paths/URLs/vendors/infra
  app.setErrorHandler((err, request, reply) => {
    if (err instanceof PaymentError) {
      applyExposedHeaders(reply, err.headers);
      return reply.status(err.statusCode).send(err.body);
    }
    const status = resolveErrorStatus(err, 500);
    if (status >= 500) {
      request.log.error(err, 'Unhandled API request error');
    } else {
      request.log.warn({ err, status }, 'API client request error');
    }
    return reply.status(status).send({
      error: sanitizeClientError(err, 'Request failed. Please try again.'),
    });
  });

  // Zero-I/O in-memory anti-bot rate limiter keyed by verified user (or real client IP behind GCE Ingress)
  await app.register(rateLimit, {
    global: true,
    hook: 'preHandler',
    max: runtime.defaultRateLimitMax,
    timeWindow: '1 minute',
    allowList: (req) => {
      const rawUrl = req.url || '';
      const qIdx = rawUrl.indexOf('?');
      const path = qIdx === -1 ? rawUrl : rawUrl.slice(0, qIdx);
      return (
        req.method === 'OPTIONS' ||
        path === '/' ||
        path === '/health' ||
        path === '/internal/media' ||
        path === '/api/webhooks/stripe'
      );
    },
    keyGenerator: (req) => (req as any).verifiedSession?.sub || req.ip,
  });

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

  app.get('/internal/media', { config: { rateLimit: false } }, (request, reply) => serveInternalMedia(request, reply));

  app.get('/.well-known/c2pa.pem', async (_request, reply) => {
    const pem = getRootCertPem();
    if (!pem) {
      return reply.code(404).send({ error: 'Content provenance certificate is not configured' });
    }
    reply.header('Content-Type', 'application/x-pem-file; charset=utf-8');
    reply.header('Cache-Control', 'public, max-age=3600');
    return reply.send(pem);
  });

  // Register Namespaced Service Routes
  await app.register(optionsRouter, { prefix: '/api' });
  let creditsInstance: ReturnType<typeof creditStore> | undefined;
  if (process.env.CREDITS_ENABLED === 'true') {
    if (!process.env.THIRDWEB_CLIENT_ID || !process.env.CREDITS_IDENTITY_FACTORY_ADDRESS) {
      throw new Error('Credit ownership verification is not configured');
    }
    creditsInstance = creditStore();
    await creditsInstance.migrate();
    await app.register(creditsRouter, { prefix: '/api' });
    app.addHook('onClose', async () => {
      await creditsInstance?.pool.end?.();
    });
  }

  assertStripeConfig(mode);
  const checkoutInstance = checkoutStore();
  await checkoutInstance.migrate();
  await app.register(checkoutRouter, { prefix: '/api' });

  const payoutsInstance = payoutsStore();
  await payoutsInstance.migrate();
  const platformPayoutInstance = platformPayoutStore();
  await platformPayoutInstance.migrate();
  setPlatformRevenueListener((env) => scheduleImmediatePlatformPayout(env));
  await app.register(payoutsRouter, { prefix: '/api' });

  const licensesInstance = licensesStore();
  await licensesInstance.migrate();
  await app.register(licensesRouter, { prefix: '/api' });

  app.addHook('onClose', async () => {
    setPlatformRevenueListener(null);
    await Promise.allSettled([
      checkoutInstance.close(),
      payoutsInstance.close(),
      platformPayoutInstance.close(),
      licensesInstance.close(),
    ]);
  });

  await app.register(databaseRouter, { prefix: '/api' });
  await app.register(showcaseRouter, { prefix: '/api' });
  await app.register(generationRouter, { prefix: '/api/generation' });
  await app.register(editingRouter, { prefix: '/api/editing' });
  await app.register(frontierEditingRouter, { prefix: '/api/editing' });
  await app.register(provenanceRoutes, { prefix: '/api/provenance' });
  await app.register(storageRouter, { prefix: '/api/storage' });
  await app.register(ipfsRouter, { prefix: '/api/ipfs' });
  await app.register(roomsRouter, { prefix: '/api/rooms' });
  await app.register(editorRouter, { prefix: '/api/editor' });
  await app.register(vibeRouter, { prefix: '/api/vibe' });
  await app.register(vibeRouter, { prefix: '/vibe' });
  await app.register(strudelRouter, { prefix: '/api/strudel' });
  await app.register(strudelRouter, { prefix: '/strudel' });
  await app.register(directorRouter, { prefix: '/api/video' });
  await app.register(directorRouter, { prefix: '/video' });
  await app.register(scribeRouter, { prefix: '/api/lyrics' });
  await app.register(scribeRouter, { prefix: '/lyrics' });
  await app.register(voiceRouter, { prefix: '/api/voices' });
  await app.register(voiceRouter, { prefix: '/voices' });
  await app.register(verifyVoiceRoutes, { prefix: '/api/voices' });
  await app.register(verifyVoiceRoutes, { prefix: '/voices' });
  await app.register(takedownRoutes, { prefix: '/api' });
  await app.register(checksRouter, { prefix: '/api/checks' });
  await app.register(checksRouter, { prefix: '/checks' });
  await app.register(oauthRouter, { prefix: '/api/oauth' });
  await app.register(oauthRouter, { prefix: '/oauth' });
  await app.register(authRouter, { prefix: '/api/auth' });
  await app.register(blogRouter, { prefix: '/api/blog' });
  await app.register(snippetRouter);

  let sampleSweepTimer: ReturnType<typeof setInterval> | undefined;
  let sampleSweepRunning = false;
  let verifyExpiryTimer: ReturnType<typeof setInterval> | undefined;
  let verifyExpiryRunning = false;
  let paymentRecoveryTimer: ReturnType<typeof setInterval> | undefined;
  let paymentRecoveryRunning = false;
  let stopCreditRecovery: (() => void) | undefined;
  let playFlushTimer: ReturnType<typeof setInterval> | undefined;
  let playFlushRunning = false;
  let platformPayoutTimer: ReturnType<typeof setInterval> | undefined;
  let platformPayoutRunning = false;
  let maintenanceLeader: LeaderLease | undefined;

  const startMaintenanceWorkers = () => {
    voiceService.start();
    checksService.start();
    scribeQueue.start();
    snippetQueue.start();
    if (creditsInstance && !stopCreditRecovery) {
      stopCreditRecovery = startCreditRecovery(app);
    }
    if (!paymentRecoveryTimer) {
      paymentRecoveryTimer = setInterval(() => {
        if (paymentRecoveryRunning) return;
        paymentRecoveryRunning = true;
        void recoverPayments()
          .catch(() => app.log.warn('Payment recovery will retry'))
          .finally(() => {
            paymentRecoveryRunning = false;
          });
      }, 30_000);
      paymentRecoveryTimer.unref();
    }
    if (!playFlushTimer) {
      playFlushTimer = setInterval(() => {
        if (playFlushRunning) return;
        playFlushRunning = true;
        void flushBufferedSongPlays()
          .catch(() => app.log.warn('Play count flush will retry'))
          .finally(() => {
            playFlushRunning = false;
          });
      }, 60_000);
      playFlushTimer.unref();
    }
    if (!sampleSweepTimer) {
      sampleSweepTimer = setInterval(() => {
        if (sampleSweepRunning) return;
        sampleSweepRunning = true;
        void reconcileSampleScans()
          .catch(() => app.log.warn('Sample scan reconciliation will retry'))
          .finally(() => {
            sampleSweepRunning = false;
          });
      }, 15_000);
      sampleSweepTimer.unref();
    }
    if (!verifyExpiryTimer) {
      verifyExpiryTimer = setInterval(() => {
        if (verifyExpiryRunning) return;
        verifyExpiryRunning = true;
        void purgeExpiredVerifications()
          .catch(() => app.log.warn('Verification staging cleanup will retry'))
          .finally(() => {
            verifyExpiryRunning = false;
          });
      }, 300_000);
      verifyExpiryTimer.unref();
    }
    if (!platformPayoutTimer) {
      platformPayoutTimer = setInterval(() => {
        if (platformPayoutRunning) return;
        platformPayoutRunning = true;
        void executePlatformPayout({ mode: resolveStripeMode(), trigger: 'reconcile' })
          .catch(() => app.log.warn('Platform payout reconciliation will retry'))
          .finally(() => {
            platformPayoutRunning = false;
          });
      }, 60_000);
      platformPayoutTimer.unref();
    }
  };

  const stopMaintenanceWorkers = async () => {
    if (stopCreditRecovery) {
      stopCreditRecovery();
      stopCreditRecovery = undefined;
    }
    if (paymentRecoveryTimer) {
      clearInterval(paymentRecoveryTimer);
      paymentRecoveryTimer = undefined;
    }
    if (playFlushTimer) {
      clearInterval(playFlushTimer);
      playFlushTimer = undefined;
    }
    if (sampleSweepTimer) {
      clearInterval(sampleSweepTimer);
      sampleSweepTimer = undefined;
    }
    if (verifyExpiryTimer) {
      clearInterval(verifyExpiryTimer);
      verifyExpiryTimer = undefined;
    }
    if (platformPayoutTimer) {
      clearInterval(platformPayoutTimer);
      platformPayoutTimer = undefined;
    }
    await checksService.stop();
    await snippetQueue.stop();
    await scribeQueue.stop();
    await voiceService.stop();
  };

  app.addHook('onClose', async () => {
    await maintenanceLeader?.stop();
    await abortAllDirectorJobs(5_000);
    await stopMaintenanceWorkers();
    await closeSubscriptions();
    await valkey.quit();
  });
  let shuttingDown = false;
  const shutdown = () => {
    if (shuttingDown) return;
    shuttingDown = true;
    void (async () => {
      await Promise.all([
        abortAllDirectorJobs(15_000).catch((err) => {
          app.log.warn(err, 'Failed to abort director jobs during shutdown');
        }),
        drainInFlightUploads(25_000).catch((err) => {
          app.log.warn(err, 'Failed to drain in-flight uploads during shutdown');
        }),
      ]);
      await app.close();
    })().catch((error) => {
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
      maintenanceLeader = createLeaderLease({
        name: 'api-maintenance',
        ttlMs: 30_000,
        renewMs: 10_000,
        onPromote: () => {
          app.log.info('Acquired API maintenance leader lease');
          startMaintenanceWorkers();
        },
        onDemote: async () => {
          app.log.info('Released API maintenance leader lease');
          await stopMaintenanceWorkers();
        },
        onError: (err) => {
          app.log.warn(err, 'API maintenance leader lease error');
        },
      });
      maintenanceLeader.start();
    }
    app.log.info(`RawChunks Backend running at http://${HOST}:${PORT}`);
  } catch (err) {
    app.log.error(err);
    process.exit(1);
  }
}

main();
