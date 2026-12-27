import { vi } from 'vitest';
import type { FastifyInstance } from 'fastify';

const apiState = vi.hoisted(() => ({ app: null as FastifyInstance | null, listen: vi.fn(), migrations: vi.fn(), valkeyQuit: vi.fn() }));
export { apiState };

vi.mock('fastify', async (original) => {
  const actual = await original<typeof import('fastify')>();
  return {
    ...actual, default: (...args: any[]) => {
      const app = actual.default(...args);
      apiState.app = app;
      app.listen = apiState.listen as any;
      return app;
    }
  };
});
vi.mock('../../databases/migrate.js', () => ({ runMigrations: apiState.migrations }));
vi.mock('../../broker/valkey.js', () => ({
  valkey: { quit: apiState.valkeyQuit, get: vi.fn(), set: vi.fn(), del: vi.fn(), publish: vi.fn() },
  valkeyWips: { quit: vi.fn() },
  valkeyWipsReader: { quit: vi.fn() },
  valkeyCache: { quit: vi.fn(), get: vi.fn(), set: vi.fn(), del: vi.fn() },
  closeWips: vi.fn(async () => {}),
  assertId: (id: string) => {
    if (typeof id !== 'string' || !id.trim()) throw new Error('Invalid job identifier');
  },
  registerTaskContextHook: vi.fn(() => () => {}),
  setTaskContext: vi.fn(async () => {}),
  getTaskContext: vi.fn(async () => null),
  withJobLock: vi.fn(async (_resource: string, fn: any) =>
    fn(Object.assign(async () => {}, { save: async () => {} })),
  ),
  createLeaderLease: vi.fn((opts: { onPromote?: () => void; onDemote?: () => void | Promise<void> }) => {
    let active = false;
    return {
      start: () => {
        active = true;
        opts.onPromote?.();
      },
      stop: async () => {
        if (active) {
          active = false;
          await opts.onDemote?.();
        }
      },
      isLeader: () => active,
    };
  }),
  subscribeChannel: vi.fn(async () => async () => {}),
  subscribeTask: vi.fn(async () => async () => {}),
  subscribeVoice: vi.fn(async () => async () => {}),
  publishVoice: vi.fn(async () => {}),
  subscribeCheck: vi.fn(async () => async () => {}),
  publishCheck: vi.fn(async () => {}),
  subscribeCacheInvalidation: vi.fn(async () => async () => {}),
  publishCacheInvalidation: vi.fn(async () => {}),
  closeSubscriptions: async () => {},
}));
vi.mock('../../databases/router.js', () => ({
  databaseRouter: async (app: FastifyInstance) => {
    app.get('/songs', async req => ({ query: req.query }));
    app.get('/songs/:id', async req => ({ params: req.params }));
    app.get('/songs/:id/stream', async req => ({ params: req.params, streamed: true }));
    app.get('/earnings', async req => ({ query: req.query }));
    app.put('/user', async req => ({ body: req.body }));
    app.patch('/user/profile', async req => ({ body: req.body }));
    app.put('/user/profile', async req => ({ body: req.body }));
    app.post('/user/profile', async req => ({ body: req.body }));
    app.post('/user/consent', async req => ({ body: req.body }));
    app.put('/user/consent', async req => ({ body: req.body }));
    app.get('/user/:address', async req => ({ params: req.params }));
    app.get('/user/consent/:address', async req => ({ params: req.params }));
    app.post('/user/guides', async req => ({ body: req.body }));
    app.put('/user/guides', async req => ({ body: req.body }));
    app.get('/user/guides/:address', async req => ({ params: req.params }));
  }
}));
vi.mock('../../generation/router.js', () => ({
  generationRouter: async (app: FastifyInstance) => {
    for (const route of ['generate', 'sample', 'format']) app.post(`/${route}`, async req => ({ body: req.body, query: req.query }));
    app.get('/status/:taskId', async req => ({ params: req.params, query: req.query }));
  }
}));
vi.mock('../../editing/router.js', () => ({
  editingRouter: async (app: FastifyInstance) => {
    for (const route of ['edit', 'layer', 'extend', 'accompany', 'remix', 'isolate', 'reset']) app.post(`/${route}`, async req => ({ body: req.body }));
  },
  frontierEditingRouter: async () => {},
}));
vi.mock('../../storage/router.js', () => ({
  storageRouter: async () => {},
  ipfsRouter: async () => {},
}));
vi.mock('../../broker/rooms.js', () => ({
  roomsRouter: async () => {},
}));
vi.mock('../../agents/editor/router.js', () => ({
  editorRouter: async () => {},
}));
vi.mock('../../checkout/stripe.js', () => ({
  assertStripeConfig: vi.fn(),
  resolveMode: vi.fn(() => 'sandbox'),
}));
vi.mock('../../checkout/store.js', () => ({
  checkoutStore: () => ({
    migrate: vi.fn(async () => {}),
    close: vi.fn(async () => {}),
  }),
}));
vi.mock('../../checkout/router.js', () => ({
  checkoutRouter: async () => {},
}));
vi.mock('../../payouts/store.js', () => ({
  payoutsStore: () => ({
    migrate: vi.fn(async () => {}),
    close: vi.fn(async () => {}),
  }),
}));
vi.mock('../../payouts/platform.js', () => ({
  platformPayoutStore: () => ({
    migrate: vi.fn(async () => {}),
    close: vi.fn(async () => {}),
  }),
  executePlatformPayout: vi.fn(async () => ({ executed: false, payouts: [], summary: null })),
  scheduleImmediatePlatformPayout: vi.fn(),
}));
vi.mock('../../payouts/router.js', () => ({
  payoutsRouter: async () => {},
}));
vi.mock('../../licenses/store.js', () => ({
  licensesStore: () => ({
    migrate: vi.fn(async () => {}),
    close: vi.fn(async () => {}),
  }),
}));
vi.mock('../../licenses/router.js', () => ({
  licensesRouter: async () => {},
}));
vi.mock('../../editing/verify.js', () => ({
  provenanceRoutes: async () => {},
  exportSignRoutes: async () => {},
}));
vi.mock('../../voice/service.js', () => ({
  voiceService: { start: vi.fn(), stop: vi.fn(async () => {}) },
  deriveWatermarkCode: vi.fn(() => 0xa001),
}));
vi.mock('../../voice/router.js', () => ({
  voiceRouter: async (app: FastifyInstance) => {
    app.post('/', async req => ({ body: req.body }));
  }
}));
vi.mock('../../checks/service.js', () => ({ checksService: { start: vi.fn(), stop: vi.fn(async () => { }) } }));
vi.mock('../../checks/router.js', () => ({
  checksRouter: async (app: FastifyInstance) => {
    app.post('/', async req => ({ body: req.body }));
  }
}));

export async function boot(migrationError?: Error, listenError?: Error) {
  vi.resetModules();
  process.env.CREDITS_ENABLED = 'false';
  if (listenError) apiState.listen.mockRejectedValue(listenError);
  else apiState.listen.mockResolvedValue('http://127.0.0.1:3005');
  apiState.migrations.mockReset();
  apiState.valkeyQuit.mockReset().mockResolvedValue('OK');
  if (migrationError) apiState.migrations.mockRejectedValue(migrationError);
  else apiState.migrations.mockResolvedValue(undefined);
  await import('../../index.js');
  await vi.waitFor(() => { if (!apiState.listen.mock.calls.length) throw Error('boot pending'); });
  await apiState.app!.ready();
  return apiState.app!;
}
