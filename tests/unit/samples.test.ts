import { createHash, createHmac, generateKeyPairSync, sign as cryptoSign } from 'node:crypto';
import Fastify, { type FastifyInstance } from 'fastify';
import multipart from '@fastify/multipart';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

const valkeyState = vi.hoisted(() => ({
  kv: new Map<string, string>(),
  published: [] as Array<{ channel: string; payload: any }>,
  listeners: new Map<string, Set<(raw: string) => void>>(),
}));

const r2Store = vi.hoisted(() => ({
  objects: new Map<string, { buffer: Buffer; contentType: string }>(),
}));

const verifyMocks = vi.hoisted(() => ({
  isVerifyConfigured: vi.fn(() => false),
  detectWatermark: vi.fn(),
}));

const processMocks = vi.hoisted(() => ({
  runProcess: vi.fn(),
  runFfmpeg: vi.fn(),
}));

const workerMocks = vi.hoisted(() => ({
  releaseTask: vi.fn(),
  queryResult: vi.fn(),
  separate: vi.fn(),
}));

vi.mock('../../databases/client.js', async () => {
  const { drizzle } = await import('drizzle-orm/neon-http');
  const pg = await import('../support/database-postgres.js');
  return {
    songDb: drizzle(pg.neonTransport as any),
    userSql: pg.sqlTag('user'),
    songSql: pg.sqlTag('song'),
  };
});

vi.mock('../../broker/valkey.js', () => ({
  valkey: {
    get: vi.fn(async (k: string) => valkeyState.kv.get(k) ?? null),
    set: vi.fn(async (k: string, v: string) => {
      valkeyState.kv.set(k, v);
      return 'OK';
    }),
    del: vi.fn(async (k: string) => (valkeyState.kv.delete(k) ? 1 : 0)),
    publish: vi.fn(async (channel: string, raw: string) => {
      valkeyState.published.push({ channel, payload: JSON.parse(raw) });
      const subs = valkeyState.listeners.get(channel);
      if (subs) {
        for (const fn of [...subs]) fn(raw);
      }
      return subs?.size ?? 1;
    }),
  },
  assertId: vi.fn(),
  getTaskContext: vi.fn(async (id: string) => {
    const raw = valkeyState.kv.get(`context:${id}`);
    return raw ? JSON.parse(raw) : null;
  }),
  setTaskContext: vi.fn(async (id: string, value: unknown) => {
    valkeyState.kv.set(`context:${id}`, JSON.stringify(value));
  }),
  withJobLock: vi.fn(async (_key: string, fn: (lease: any) => Promise<any>) =>
    fn(
      Object.assign(async () => {}, {
        save: async (id: string, value: unknown) => {
          valkeyState.kv.set(`context:${id}`, JSON.stringify(value));
        },
      }),
    ),
  ),
  subscribeChannel: vi.fn(async (channel: string, message: (raw: string) => void) => {
    let subs = valkeyState.listeners.get(channel);
    if (!subs) {
      subs = new Set();
      valkeyState.listeners.set(channel, subs);
    }
    subs.add(message);
    return async () => {
      subs?.delete(message);
    };
  }),
  subscribeCheck: vi.fn(async () => async () => {}),
  publishCheck: vi.fn(async () => {}),
  subscribeTask: vi.fn(async () => async () => {}),
  publishCacheInvalidation: vi.fn(async () => {}),
  subscribeCacheInvalidation: vi.fn(async () => async () => {}),
}));

vi.mock('../../voice/client.js', () => ({
  isVerifyConfigured: () => verifyMocks.isVerifyConfigured(),
  detectWatermark: (...args: any[]) => verifyMocks.detectWatermark(...args),
}));

vi.mock('../../editing/process.js', () => ({
  runProcess: (...args: any[]) => processMocks.runProcess(...args),
  runFfmpeg: (...args: any[]) => processMocks.runFfmpeg(...args),
}));

vi.mock('../../generation/client.js', async () => ({
  ...(await vi.importActual<any>('../../generation/client.js')),
  client: workerMocks,
}));

vi.mock('../../storage/bucket.js', async () => {
  const actual = await vi.importActual<typeof import('../../storage/bucket.js')>('../../storage/bucket.js');
  return {
    ...actual,
    putR2Object: vi.fn(async (bucket: string, key: string, data: Buffer | Uint8Array, contentType = 'audio/wav') => {
      const clean = actual.objectKey(key);
      const buf = Buffer.isBuffer(data) ? Buffer.from(data) : Buffer.from(data);
      r2Store.objects.set(`${bucket}:${clean}`, { buffer: buf, contentType });
      return actual.getR2Url(bucket as any, clean);
    }),
    getR2Object: vi.fn(async (bucket: string, key: string) => {
      const clean = actual.objectKey(key);
      const item = r2Store.objects.get(`${bucket}:${clean}`);
      if (!item) throw new Error(`404 Not Found: ${bucket}/${clean}`);
      return item;
    }),
    headR2Object: vi.fn(async (bucket: string, key: string) => {
      const clean = actual.objectKey(key);
      const item = r2Store.objects.get(`${bucket}:${clean}`);
      if (!item) return null;
      return { key: clean, size: item.buffer.byteLength, lastModified: new Date().toISOString(), etag: '"mock"' };
    }),
    hasR2Object: vi.fn(async (bucket: string, key: string) => r2Store.objects.has(`${bucket}:${actual.objectKey(key)}`)),
    deleteFromR2: vi.fn(async (bucket: string, key: string) => r2Store.objects.delete(`${bucket}:${actual.objectKey(key)}`)),
  };
});

vi.mock('../../storage/r2.js', async () => {
  const actualBucket = await vi.importActual<typeof import('../../storage/bucket.js')>('../../storage/bucket.js');
  return {
    uploadToR2: vi.fn(async (bucket: string, key: string, data: Buffer | Uint8Array, contentType = 'audio/wav') => {
      const clean = actualBucket.objectKey(key);
      const buf = Buffer.isBuffer(data) ? Buffer.from(data) : Buffer.from(data);
      r2Store.objects.set(`${bucket}:${clean}`, { buffer: buf, contentType });
      return actualBucket.getR2Url(bucket as any, clean);
    }),
    stageToR2: vi.fn(async (bucket: string, key: string, data: Buffer | Uint8Array, contentType = 'audio/wav') => {
      const clean = actualBucket.objectKey(key);
      const buf = Buffer.isBuffer(data) ? Buffer.from(data) : Buffer.from(data);
      r2Store.objects.set(`${bucket}:${clean}`, { buffer: buf, contentType });
      return actualBucket.getR2Url(bucket as any, clean);
    }),
    readFromR2: vi.fn(async (bucket: string, key: string) => {
      const clean = actualBucket.objectKey(key);
      const item = r2Store.objects.get(`${bucket}:${clean}`);
      if (!item) throw new Error(`404 Not Found: ${bucket}/${clean}`);
      return item;
    }),
    readAudio: vi.fn(async (url: string) => {
      const parsed = actualBucket.parseR2Url(url);
      if (parsed) {
        const item = r2Store.objects.get(`${parsed.bucket}:${parsed.key}`);
        if (item) return item;
      }
      return { buffer: createTestWav(4), contentType: 'audio/wav' };
    }),
    persistAudioToR2: vi.fn(async (bucket: string, key: string) => actualBucket.getR2Url(bucket as any, key)),
    waitForInFlightAudio: vi.fn(async () => {}),
    playableUrl: (url: string) => url,
    filterInFlightUrls: async () => new Set<string>(),
    serveMedia: vi.fn(),
  };
});

vi.mock('../../broker/payment.js', () => ({
  requireSessionPayment: () => async () => {},
  ensurePaymentPrepared: vi.fn(async () => {}),
  abortPreparedPayment: vi.fn(async () => {}),
  deferPayment: vi.fn(),
  bindTaskPayment: vi.fn(async () => {}),
  finalizePayment: vi.fn(async () => {}),
  settleTaskPayment: vi.fn(async () => {}),
  schedulePostCloseSettlement: vi.fn(),
}));

vi.mock('../../scribe/queue.js', () => ({
  scribeQueue: { enqueue: vi.fn(async () => {}) },
}));

import { writeFile } from 'node:fs/promises';
import { clearPostgres, closePostgres, fixtures, initializePostgres } from '../support/database-postgres.js';
import { attachTestSessionHook } from '../support/session.js';
import { runMigrations } from '../../databases/migrate.js';
import { createSong } from '../../databases/songs.js';
import { createStem } from '../../databases/stems.js';
import { createTake } from '../../databases/takes.js';
import { getBlob } from '../../databases/dag.js';
import { songDb } from '../../databases/client.js';
import { blobs } from '../../databases/schema/blobs.js';
import { createScan, getScan } from '../../databases/scans.js';
import { getR2Url } from '../../storage/bucket.js';
import { blake3Hex, clearChunkCache } from '../../storage/chunks.js';
import { storageRouter } from '../../storage/router.js';
import * as parse from '../../checks/parse.js';
import * as provider from '../../checks/provider.js';
import { checksRouter } from '../../checks/router.js';
import {
  computeSampleTileDuration,
  getSampleScanStatus,
  handleSampleWebhook,
  indexAllowlistAudio,
  prepareSampleMp3,
  reconcileSampleScans,
  startSampleScan,
} from '../../checks/samples.js';
import { deriveWebhookSecret } from '../../checks/webhook.js';
import { editingRouter, frontierEditingRouter } from '../../editing/router.js';
import { service as editingService } from '../../editing/service.js';

const TEST_PAT = 'test-acrcloud-pat-samples-999';
const OWNER_EVM = `0x${'a'.repeat(40)}`;
const OTHER_EVM = `0x${'b'.repeat(40)}`;

const BASE58_ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
function encodeBase58(bytes: Uint8Array): string {
  let num = 0n;
  for (const byte of bytes) num = (num << 8n) + BigInt(byte);
  let out = '';
  while (num > 0n) {
    out = BASE58_ALPHABET[Number(num % 58n)] + out;
    num /= 58n;
  }
  for (const byte of bytes) {
    if (byte === 0) out = '1' + out;
    else break;
  }
  return out || '1';
}

function createSolanaSigner() {
  const { publicKey, privateKey } = generateKeyPairSync('ed25519');
  const spki = publicKey.export({ type: 'spki', format: 'der' }) as Buffer;
  const rawPub = spki.subarray(spki.length - 32);
  const address = encodeBase58(rawPub);
  const sign = (message: string) =>
    `0x${cryptoSign(null, Buffer.from(message, 'utf8'), privateKey).toString('hex')}`;
  return { address, sign };
}

function createTestWav(durationSec: number, sampleRate = 8000, freq = 440): Buffer {
  const frames = Math.max(8, Math.round(durationSec * sampleRate));
  const dataSize = frames * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(dataSize, 40);
  for (let i = 0; i < frames; i++) {
    const s = Math.round(Math.sin((2 * Math.PI * freq * i) / sampleRate) * 8000);
    buf.writeInt16LE(s, 44 + i * 2);
  }
  return buf;
}

function buildMultipart(parts: Array<{ name: string; value?: string; filename?: string; contentType?: string; buffer?: Buffer }>) {
  const boundary = 'sample-test-boundary';
  const chunks: Buffer[] = [];
  for (const part of parts) {
    if (part.buffer !== undefined) {
      chunks.push(
        Buffer.from(
          `--${boundary}\r\nContent-Disposition: form-data; name="${part.name}"; filename="${part.filename || 'file.bin'}"\r\nContent-Type: ${part.contentType || 'application/octet-stream'}\r\n\r\n`,
        ),
        part.buffer,
        Buffer.from('\r\n'),
      );
    } else {
      chunks.push(
        Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="${part.name}"\r\n\r\n${part.value ?? ''}\r\n`),
      );
    }
  }
  chunks.push(Buffer.from(`--${boundary}--\r\n`));
  return {
    headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
    payload: Buffer.concat(chunks),
  };
}

function signWebhook(rawBody: string, pat = TEST_PAT): string {
  return createHmac('sha256', deriveWebhookSecret(pat)).update(rawBody, 'utf8').digest('hex');
}

let app: FastifyInstance;

beforeAll(async () => {
  await initializePostgres();
  await runMigrations();
});

afterAll(async () => {
  await closePostgres();
});

beforeEach(async () => {
  await clearPostgres();
  valkeyState.kv.clear();
  valkeyState.published.length = 0;
  valkeyState.listeners.clear();
  r2Store.objects.clear();
  clearChunkCache();
  provider.resetProviderCache();

  process.env.ACRCLOUD_PAT = TEST_PAT;
  process.env.NETWORK_MODE = 'testnet';

  verifyMocks.isVerifyConfigured.mockReset().mockReturnValue(false);
  verifyMocks.detectWatermark.mockReset().mockResolvedValue({ detected: false, probability: 0.05, bits: [], code: null });
  workerMocks.releaseTask.mockReset().mockResolvedValue({ task_id: 'edit-job-1', status: 'pending' });
  workerMocks.separate.mockReset().mockResolvedValue({ task_id: 'sep-job-1', status: 'pending' });

  // Default ffprobe / ffmpeg mock reading duration from test WAV header or 4.0s
  processMocks.runProcess.mockReset().mockImplementation(async (cmd: string, args: string[]) => {
    if (cmd === 'ffprobe') {
      const targetPath = args[args.length - 1];
      const { readFile } = await import('node:fs/promises');
      const data = await readFile(targetPath);
      const dataSize = data.length >= 44 && data.toString('ascii', 0, 4) === 'RIFF' ? data.readUInt32LE(40) : 64000;
      const rate = data.length >= 44 && data.toString('ascii', 0, 4) === 'RIFF' ? data.readUInt32LE(24) : 8000;
      const dur = dataSize / (rate * 2);
      return { stdout: Buffer.from(JSON.stringify({ format: { duration: String(dur) } })), stderr: '' };
    }
    return { stdout: Buffer.alloc(0), stderr: '' };
  });
  processMocks.runFfmpeg.mockReset().mockImplementation(async (args: string[]) => {
    const outPath = args[args.length - 1];
    await writeFile(outPath, Buffer.concat([Buffer.from('ID3'), Buffer.alloc(128, 0x11)]));
    return { stdout: Buffer.alloc(0), stderr: '' };
  });

  app = Fastify({ logger: false });
  attachTestSessionHook(app);
  await app.register(multipart, { limits: { fileSize: 50 * 1024 * 1024 } });
  await app.register(checksRouter, { prefix: '/api/checks' });
  await app.register(editingRouter, { prefix: '/api/editing' });
  await app.register(frontierEditingRouter, { prefix: '/api/editing' });
  await app.register(storageRouter, { prefix: '/api/storage' });
  await app.ready();
});

afterEach(async () => {
  vi.restoreAllMocks();
  await app.close();
});

describe('ACRCloud allowlist bucket & samples container provisioning + config-drift reconciliation', () => {
  it('auto-provisions allowlist bucket and samples container using ACRCLOUD_PAT only and reconciles config drift', async () => {
    const calls: Array<{ method: string; url: string; body?: any }> = [];
    const fetchMock = vi.fn(async (input: string | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method || 'GET';
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
      calls.push({ method, url, body });

      if (url.includes('/api/buckets') && method === 'GET') {
        return new Response(JSON.stringify({ data: [] }), { status: 200 });
      }
      if (url.endsWith('/api/buckets') && method === 'POST') {
        expect(body).toEqual({
          name: 'allowlist',
          type: 'File',
          region: 'us-west-2',
          net_type: 1,
          labels: ['Music'],
        });
        return new Response(JSON.stringify({ data: { id: 8881, name: 'allowlist', region: 'us-west-2' } }), { status: 201 });
      }
      if (url.endsWith('/api/fs-containers') && method === 'GET') {
        // Return an existing drifted 'samples' container (deepright: 0, missing allowlist bucket, wrong rec_length)
        return new Response(
          JSON.stringify({
            data: [
              {
                id: 50001,
                name: 'samples',
                region: 'us-west-2',
                buckets: ['ACRCloud Music'],
                audio_type: 'linein',
                engine: 3,
                policy: { type: 'traverse', interval: 0, rec_length: 20 },
                callback_url: 'https://api.rawchunks.space/api/checks/webhook',
                deepright: 0,
              },
              {
                id: 40558,
                name: 'checks',
                region: 'us-west-2',
                engine: 3,
                callback_url: 'https://api.rawchunks.space/api/checks/webhook',
                deepright: 0,
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith('/api/fs-containers/50001') && method === 'PUT') {
        expect(body).toEqual({
          name: 'samples',
          buckets: [8881, 'ACRCloud Music'],
          audio_type: 'linein',
          engine: 3,
          policy: { type: 'traverse', interval: 0, rec_length: 10 },
          callback_url: 'https://api.rawchunks.space/api/checks/webhook',
          callback_sign_secret: { kid: 'checks', secret: deriveWebhookSecret(TEST_PAT) },
          deepright: 1,
        });
        return new Response(JSON.stringify({ data: { id: 50001 } }), { status: 200 });
      }
      throw new Error(`Unexpected fetch ${method} ${url}`);
    });

    const samplesContainer = await provider.resolveSamplesContainer(fetchMock as any);
    expect(samplesContainer).toEqual({
      id: 50001,
      region: 'us-west-2',
      callbackSecret: deriveWebhookSecret(TEST_PAT),
      allowlistBucketId: 8881,
    });
    expect(calls.some((c) => c.method === 'POST' && c.url.endsWith('/api/buckets'))).toBe(true);
    expect(calls.some((c) => c.method === 'PUT' && c.url.endsWith('/api/fs-containers/50001'))).toBe(true);

    // Existing full-song 'checks' container still resolves cleanly without colliding with 'samples'
    const checksContainer = await provider.resolveContainer(fetchMock as any);
    expect(checksContainer.id).toBe(40558);
  });

  it('recognizes live ACRCloud policy.deepright + policy.callback_sign_secret without drift and retries 404 on post-create PUT', async () => {
    const liveHealthy = {
      id: 50002,
      name: 'samples',
      region: 'us-west-2',
      buckets: [8881, 'ACRCloud Music'],
      audio_type: 'linein',
      engine: 3,
      policy: {
        type: 'traverse',
        interval: 0,
        rec_length: 10,
        deepright: true,
        callback_sign_secret: { kid: 'checks' },
      },
      callback_url: 'https://api.rawchunks.space/api/checks/webhook',
    };
    expect(provider.samplesContainerDrifted(liveHealthy, 8881)).toBe(false);
    expect(
      provider.samplesContainerDrifted(
        { ...liveHealthy, policy: { ...liveHealthy.policy, callback_sign_secret: { kid: 'other' } } },
        8881,
      ),
    ).toBe(true);
    expect(
      provider.samplesContainerDrifted(
        { ...liveHealthy, policy: { ...liveHealthy.policy, deepright: false } },
        8881,
      ),
    ).toBe(true);

    // Newly created samples container retries 404 on immediate PUT (eventual consistency)
    vi.useFakeTimers();
    try {
      let putAttempts = 0;
      const retryFetch = vi.fn(async (input: string | URL, init?: RequestInit) => {
        const url = String(input);
        const method = init?.method || 'GET';
        if (url.includes('/api/buckets?') && method === 'GET') {
          return new Response(JSON.stringify({ data: [{ id: 8881, name: 'allowlist', region: 'us-west-2' }] }), { status: 200 });
        }
        if (url.endsWith('/api/fs-containers') && method === 'GET') {
          return new Response(JSON.stringify({ data: [] }), { status: 200 });
        }
        if (url.endsWith('/api/fs-containers') && method === 'POST') {
          return new Response(JSON.stringify({ data: { id: 60001, name: 'samples', region: 'us-west-2' } }), { status: 201 });
        }
        if (url.endsWith('/api/fs-containers/60001') && method === 'PUT') {
          putAttempts += 1;
          if (putAttempts <= 2) {
            return new Response(JSON.stringify({ message: 'Not found yet' }), { status: 404 });
          }
          return new Response(JSON.stringify({ data: { id: 60001 } }), { status: 200 });
        }
        throw new Error(`Unexpected fetch ${method} ${url}`);
      });

      const pending = provider.resolveSamplesContainer(retryFetch as any);
      await vi.advanceTimersByTimeAsync(1600);
      const resolved = await pending;
      expect(resolved.id).toBe(60001);
      expect(putAttempts).toBe(3);
    } finally {
      vi.useRealTimers();
    }
  });

  it('uploads audio to the regional allowlist bucket with data_type=audio, title, and JSON user_defined metadata', async () => {
    let capturedForm: FormData | null = null;
    let capturedUrl = '';
    const fetchMock = vi.fn(async (input: string | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/api/buckets?') && init?.method === 'GET') {
        return new Response(JSON.stringify({ data: [{ id: 8881, name: 'allowlist', region: 'us-west-2' }] }), { status: 200 });
      }
      if (url === 'https://api-us-west-2.acrcloud.com/api/buckets/8881/files' && init?.method === 'POST') {
        capturedUrl = url;
        capturedForm = init.body as FormData;
        return new Response(JSON.stringify({ data: { acrid: 'acr-1', audio_id: 'aud-1' } }), { status: 201 });
      }
      throw new Error(`Unexpected fetch ${init?.method} ${url}`);
    });

    const res = await provider.uploadToAllowlistBucket(
      {
        buffer: Buffer.from('ID3-fake-mp3'),
        title: 'RawChunks Track #1',
        metadata: { songId: 'song-1', origin: 'generated' },
      },
      { fetch: fetchMock as any },
    );
    expect(capturedUrl).toBe('https://api-us-west-2.acrcloud.com/api/buckets/8881/files');
    expect(capturedForm?.get('data_type')).toBe('audio');
    expect(capturedForm?.get('title')).toBe('RawChunks Track #1');
    expect(JSON.parse(String(capturedForm?.get('user_defined')))).toEqual({ songId: 'song-1', origin: 'generated' });
    expect(res).toEqual({ acrid: 'acr-1', audioId: 'aud-1' });
  });
});

describe('Sample parser: custom_files allowlist & Multi-ISRC shared-loop collision detection', () => {
  it('classifies custom_files allowlist hits as allowlisted=true and risk=clear even alongside commercial matches', () => {
    const parsed = parse.parseSampleResults(
      {
        custom_files: [
          {
            result: { bucket_id: 8881, acrid: 'allow-1', audio_id: 'sng-1', title: 'Platform Song', score: 98 },
          },
        ],
        music: [
          {
            offset: 0,
            played_duration: 10,
            result: {
              title: 'Commercial Song',
              artists: [{ name: 'Someone' }],
              label: 'Major Label',
              score: 91,
              external_ids: { isrc: 'USRC12600001' },
            },
          },
        ],
      },
      { allowlistBucketId: 8881 },
    );
    expect(parsed.allowlisted).toBe(true);
    expect(parsed.risk).toBe('clear');
    expect(parsed.customHits).toHaveLength(1);
    expect(parsed.customHits[0]).toMatchObject({ bucketId: 8881, acrid: 'allow-1', title: 'Platform Song' });

    // Unrelated bucket_id does NOT count as allowlisted
    const otherBucket = parse.parseSampleResults(
      {
        custom_files: [{ bucket_id: 9999, acrid: 'other', title: 'Other' }],
        music: [
          {
            offset: 0,
            played_duration: 10,
            result: { title: 'Hit', artists: [{ name: 'Star' }], label: 'Big', score: 92, external_ids: { isrc: 'USAA00000001' } },
          },
        ],
      },
      { allowlistBucketId: 8881 },
    );
    expect(otherBucket.allowlisted).toBe(false);
    expect(otherBucket.risk).toBe('match');
  });

  it('detects Multi-ISRC shared-loop collisions (distinct ISRC + primary artist + label on overlapping segment) as caution', () => {
    const shared = parse.parseSampleResults({
      music: [
        {
          offset: 0,
          played_duration: 10,
          result: {
            title: 'Night Drive',
            artists: [{ name: 'Producer One' }],
            label: 'Alpha Records',
            score: 94,
            external_ids: { isrc: 'USAAA2600001' },
          },
        },
        {
          offset: 2,
          played_duration: 8,
          result: {
            title: 'City Lights',
            artists: [{ name: 'Singer Two' }],
            label: 'Beta Music',
            score: 89,
            external_ids: { isrc: 'GBBBB2600002' },
          },
        },
      ],
    });
    expect(shared.sharedLoop).toBe(true);
    expect(shared.risk).toBe('caution');
    expect(shared.score).toBe(94);

    // Same primary artist (e.g. deluxe/radio edit) is NOT a shared loop -> remains hard match
    const sameArtist = parse.parseSampleResults({
      music: [
        {
          offset: 0,
          played_duration: 10,
          result: {
            title: 'Track (Original)',
            artists: [{ name: 'Same Star' }],
            label: 'Label A',
            score: 95,
            external_ids: { isrc: 'USAAA2600001' },
          },
        },
        {
          offset: 0,
          played_duration: 10,
          result: {
            title: 'Track (Club Edit)',
            artists: [{ name: 'Same Star' }],
            label: 'Label B',
            score: 91,
            external_ids: { isrc: 'GBBBB2600002' },
          },
        },
      ],
    });
    expect(sameArtist.sharedLoop).toBe(false);
    expect(sameArtist.risk).toBe('match');

    // Non-overlapping segments -> remains hard match
    const nonOverlapping = parse.parseSampleResults({
      music: [
        {
          offset: 0,
          played_duration: 4,
          result: {
            title: 'Song A',
            artists: [{ name: 'Artist A' }],
            label: 'Label A',
            score: 90,
            external_ids: { isrc: 'USAAA2600001' },
          },
        },
        {
          offset: 8,
          played_duration: 4,
          result: {
            title: 'Song B',
            artists: [{ name: 'Artist B' }],
            label: 'Label B',
            score: 88,
            external_ids: { isrc: 'GBBBB2600002' },
          },
        },
      ],
    });
    expect(nonOverlapping.sharedLoop).toBe(false);
    expect(nonOverlapping.risk).toBe('match');
  });

  it('calibrates low-score melody noise to clear, commercial compilations to match, and unrelated score>=50 audio loops to caution', () => {
    expect(parse.normalizeCoreTitle('Around the World (Mixed)')).toBe('around the world');
    expect(parse.normalizeCoreTitle('Around the World [Club Edit] - Radio Edit')).toBe('around the world');
    expect(parse.normalizeCoreTitle('  Around the World!  ')).toBe('around the world');

    // (a) 2 low-score (<50) melody matches (e.g. synthesized sine wave) -> clear, NOT sharedLoop
    const melodyNoise = parse.interpretSampleScan({
      state: 1,
      duration: 12,
      results: {
        cover_songs: [
          {
            offset: 0,
            played_duration: 10,
            result: {
              title: 'Tone Study One',
              artists: [{ name: 'Composer Alpha' }],
              label: 'Label Alpha',
              score: 35,
              external_ids: { isrc: 'USMEL2600001' },
            },
          },
          {
            offset: 0,
            played_duration: 10,
            result: {
              title: 'Tone Study Two',
              artists: [{ name: 'Composer Beta' }],
              label: 'Label Beta',
              score: 35,
              external_ids: { isrc: 'GBMEL2600002' },
            },
          },
        ],
      },
    });
    expect(melodyNoise.risk).toBe('clear');
    expect(melodyNoise.sharedLoop).toBe(false);
    expect(melodyNoise.score).toBe(35);

    // (b) Commercial hit spanning DJ mix compilations/remixes -> match, NOT sharedLoop
    const commercialHit = parse.interpretSampleScan({
      state: 1,
      duration: 12,
      results: {
        music: [
          {
            offset: 0,
            played_duration: 12,
            result: {
              title: 'Around the World (Mixed)',
              artists: [{ name: 'Daft Punk' }],
              label: 'Apple Music DJ Mixes',
              score: 100,
              external_ids: { isrc: 'USDMX2600001' },
            },
          },
          {
            offset: 0,
            played_duration: 12,
            result: {
              title: 'Around the World',
              artists: [{ name: 'Daft Punk' }],
              label: 'Daft Life Limited / WMG',
              score: 100,
              external_ids: { isrc: 'GBDUW0000059' },
            },
          },
          {
            offset: 0,
            played_duration: 12,
            result: {
              title: 'Club Anthems Megamix',
              artists: [{ name: 'Various DJs' }],
              label: 'Compilation House',
              score: 88,
              external_ids: { isrc: 'DECMP2600003' },
            },
          },
        ],
      },
    });
    expect(commercialHit.risk).toBe('match');
    expect(commercialHit.sharedLoop).toBe(false);
    expect(commercialHit.score).toBe(100);

    // (c) Genuine 2-song unrelated royalty-free loop at score 76 -> caution + sharedLoop
    const genuineLoop = parse.interpretSampleScan({
      state: 1,
      duration: 12,
      results: {
        music: [
          {
            offset: 0,
            played_duration: 10,
            result: {
              title: 'Neon Drift',
              artists: [{ name: 'Artist A' }],
              label: 'Label X',
              score: 76,
              external_ids: { isrc: 'USLOP2600001' },
            },
          },
          {
            offset: 1,
            played_duration: 9,
            result: {
              title: 'Midnight Run',
              artists: [{ name: 'Artist B' }],
              label: 'Label Y',
              score: 76,
              external_ids: { isrc: 'GBLOP2600002' },
            },
          },
        ],
      },
    });
    expect(genuineLoop.risk).toBe('caution');
    expect(genuineLoop.sharedLoop).toBe(true);
    expect(genuineLoop.score).toBe(76);
  });
});

describe('Pure-MIT 12s tiling, <1.5s one-shot exemption, SHA-256 dedup, and webhook delegation', () => {
  it('tiles 1.5s..9.9s clips to 12s PCM and encodes directly for >=10s using zero-LGPL MP3 encoder', async () => {
    expect(computeSampleTileDuration(2.0)).toBe(12);
    expect(computeSampleTileDuration(3.5)).toBe(12);
    expect(computeSampleTileDuration(10.0)).toBeNull();

    const shortWav = createTestWav(2.0);
    const tiledMp3 = await prepareSampleMp3(shortWav, 2.0, 'audio/wav', 'scn-tile-2s');
    expect(tiledMp3.byteLength).toBeGreaterThan(100_000);

    const longWav = createTestWav(10.0);
    const directMp3 = await prepareSampleMp3(longWav, 10.0, 'audio/wav', 'scn-direct-10s');
    expect(directMp3.byteLength).toBeGreaterThan(80_000);
  });

  it('exempts <1.5s DAW sample one-shots immediately at 0 provider cost while still scanning voices', async () => {
    const oneShot = createTestWav(0.8);
    const submitSpy = vi.fn();

    const sampleRes = await startSampleScan(
      { kind: 'sample', creator: OWNER_EVM, buffer: oneShot, filename: 'kick.wav', contentType: 'audio/wav' },
      { submitAudio: submitSpy },
    );
    expect(sampleRes.cached).toBe(false);
    expect(sampleRes.scan).toMatchObject({
      kind: 'sample',
      status: 'ready',
      risk: 'exempt',
      ai_allowed: true,
    });
    expect(submitSpy).not.toHaveBeenCalled();

    // Same owner + song reuses own scan row directly
    const sameOwnerRes = await startSampleScan(
      { kind: 'sample', creator: OWNER_EVM, buffer: oneShot, filename: 'kick-repeat.wav', contentType: 'audio/wav' },
      { submitAudio: submitSpy },
    );
    expect(sameOwnerRes.cached).toBe(true);
    expect(sameOwnerRes.scan.id).toBe(sampleRes.scan.id);

    // Identical hash from another user reuses global verdict at 0 provider cost WITHOUT sharing scan row/creator
    const cachedRes = await startSampleScan(
      { kind: 'sample', creator: OTHER_EVM, buffer: oneShot, filename: 'kick-copy.wav', contentType: 'audio/wav' },
      { submitAudio: submitSpy },
    );
    expect(cachedRes.cached).toBe(true);
    expect(cachedRes.scan.id).not.toBe(sampleRes.scan.id);
    expect(cachedRes.scan.creator).toBe(OTHER_EVM);
    expect(cachedRes.scan.risk).toBe('exempt');
    expect(submitSpy).not.toHaveBeenCalled();

    // kind='voice' is NEVER exempt even when < 1.5s
    submitSpy.mockResolvedValueOnce({ providerJobId: 'acr-voice-short' });
    const voiceRes = await startSampleScan(
      { kind: 'voice', creator: OWNER_EVM, buffer: oneShot, filename: 'vox.wav', contentType: 'audio/wav' },
      { submitAudio: submitSpy },
    );
    expect(voiceRes.scan.status).toBe('processing');
    expect(voiceRes.scan.provider_job_id).toBe('acr-voice-short');
    expect(submitSpy).toHaveBeenCalledTimes(1);
  });

  it('tiles 3.0s loop to 12s MP3 without FFmpeg, delegates signed /api/checks/webhook to scans, and reconciles pending scans', async () => {
    const loopWav = createTestWav(3.0);
    const submitSpy = vi.fn(async (_scanId: string, _mp3: Buffer) => ({ providerJobId: 'acr-sample-loop-1' }));

    const started = await startSampleScan(
      { kind: 'sample', creator: OWNER_EVM, buffer: loopWav, filename: 'loop.wav', contentType: 'audio/wav' },
      { submitAudio: submitSpy },
    );
    expect(started.scan.status).toBe('processing');
    expect(started.scan.provider_job_id).toBe('acr-sample-loop-1');
    expect(processMocks.runFfmpeg).not.toHaveBeenCalled();
    expect(submitSpy).toHaveBeenCalledTimes(1);
    const submittedMp3 = submitSpy.mock.calls[0][1] as Buffer;
    expect(submittedMp3.byteLength).toBeGreaterThan(150_000);

    // Forged webhook rejected 401
    const rawHook = JSON.stringify({ file_id: 'acr-sample-loop-1', state: -1, duration: 12 });
    const forged = await app.inject({
      method: 'POST',
      url: '/api/checks/webhook',
      headers: { 'content-type': 'application/json', 'x-acr-signature': 'forged' },
      payload: rawHook,
    });
    expect(forged.statusCode).toBe(401);

    // Valid signed webhook delegates to handleSampleWebhook() when not found in checks table
    const ok = await app.inject({
      method: 'POST',
      url: '/api/checks/webhook',
      headers: { 'content-type': 'application/json', 'x-acr-signature': signWebhook(rawHook) },
      payload: rawHook,
    });
    expect(ok.statusCode).toBe(200);

    const updated = await getSampleScanStatus(started.scan.id);
    expect(updated).toMatchObject({
      status: 'ready',
      risk: 'clear',
      ai_allowed: true,
    });
    expect(valkeyState.published.some((p) => p.channel === `scan:events:${started.scan.id}` && p.payload.type === 'complete')).toBe(true);

    // Unmatched providerJobId returns false
    expect(await handleSampleWebhook('nonexistent-job', { state: -1 })).toBe(false);

    // reconcileSampleScans resolves an aged processing scan cleanly
    const aged = await createScan({
      kind: 'sample',
      creator: OWNER_EVM,
      audio_hash: createHash('sha256').update('aged-sample').digest('hex'),
      status: 'processing',
      provider_job_id: 'acr-aged-1',
      matches: [],
      created_at: new Date(Date.now() - 60_000),
    });
    await reconcileSampleScans({
      fetchJobResult: async () => ({
        state: 1,
        matches: [
          {
            kind: 'audio',
            title: 'Protected Hit',
            artists: ['Pop Icon'],
            album: null,
            label: 'Major',
            owner: 'Major',
            released: '2026-01-01',
            duration: 180,
            isrc: 'USMAJ2600001',
            score: 93,
            start: 0,
            end: 10,
            segments: [{ start: 0, end: 10 }],
          },
        ],
        score: 93,
        risk: 'match',
        customHits: [],
        allowlisted: false,
        sharedLoop: false,
      }),
      enrich: async (m) => m,
    });
    const reconciled = await getScan(aged.id);
    expect(reconciled).toMatchObject({ status: 'ready', risk: 'match', score: 93, ai_allowed: false });

    // indexAllowlistAudio transcodes and uploads cleanly
    const uploadSpy = vi.fn(async () => ({ acrid: 'acr-ok' }));
    await indexAllowlistAudio(
      { buffer: createTestWav(2), title: 'Generated Song', metadata: { songId: 'song-1' } },
      { transcodeAllowlist: async () => Buffer.from('ID3-mp3'), uploadAllowlist: uploadSpy },
    );
    expect(uploadSpy).toHaveBeenCalledWith(
      expect.objectContaining({ title: 'Generated Song', metadata: { songId: 'song-1' }, contentType: 'audio/mpeg' }),
    );
  });
});

describe('POST /api/editing/sample lifecycle, NDJSON promotion, license attestation, and Splice AI block', () => {
  it('handles immediate one-shot exemption, async staging + NDJSON clear promotion, and owner-only stream guard', async () => {
    const songUrl = getR2Url('songs', 'generated/song-1.wav');
    await createSong({ ...fixtures.song, id: 'song-1', creator: OWNER_EVM, url: songUrl });

    // 1. One-shot < 1.5s returns 201 immediately with usable R2 samples URL
    const oneShot = createTestWav(0.6);
    const oneShotHash = createHash('sha256').update(oneShot).digest('hex');
    const mp1 = buildMultipart([{ name: 'file', filename: 'snare.wav', contentType: 'audio/wav', buffer: oneShot }]);
    const exemptRes = await app.inject({
      method: 'POST',
      url: '/api/editing/sample?songId=song-1',
      headers: { ...mp1.headers, 'x-session-user-address': OWNER_EVM },
      payload: mp1.payload,
    });
    expect(exemptRes.statusCode).toBe(201);
    expect(exemptRes.json()).toMatchObject({
      url: getR2Url('versions', `samples/song-1/${oneShotHash}.wav`),
      exempt: true,
      aiAllowed: true,
      scan: { status: 'ready', risk: 'exempt' },
    });

    // 2. Async 4s loop stages to staging/samples/<scanId>.wav and returns 202
    const loopWav = createTestWav(4.0, 8000, 330);
    const loopHash = createHash('sha256').update(loopWav).digest('hex');
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/buckets?')) {
        return new Response(JSON.stringify({ data: [{ id: 8881, name: 'allowlist', region: 'us-west-2' }] }), { status: 200 });
      }
      if (url.endsWith('/api/fs-containers') && init?.method === 'GET') {
        return new Response(
          JSON.stringify({
            data: [
              {
                id: 50001,
                name: 'samples',
                region: 'us-west-2',
                buckets: [8881, 'ACRCloud Music'],
                audio_type: 'linein',
                engine: 3,
                policy: {
                  type: 'traverse',
                  interval: 0,
                  rec_length: 10,
                  deepright: true,
                  callback_sign_secret: { kid: 'checks' },
                },
                callback_url: 'https://api.rawchunks.space/api/checks/webhook',
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.includes('/fs-containers/50001/files') && init?.method === 'POST') {
        return new Response(JSON.stringify({ data: { id: 'acr-async-sample-1', duration: 12 } }), { status: 201 });
      }
      throw new Error(`Unexpected fetch ${init?.method} ${url}`);
    });

    const mp2 = buildMultipart([{ name: 'file', filename: 'synth-loop.wav', contentType: 'audio/wav', buffer: loopWav }]);
    const asyncRes = await app.inject({
      method: 'POST',
      url: '/api/editing/sample?songId=song-1',
      headers: { ...mp2.headers, 'x-session-user-address': OWNER_EVM },
      payload: mp2.payload,
    });
    expect(asyncRes.statusCode).toBe(202);
    const { scanId } = asyncRes.json();
    expect(r2Store.objects.has(`versions:staging/samples/${scanId}.wav`)).toBe(true);
    expect(r2Store.objects.has(`versions:samples/song-1/${loopHash}.wav`)).toBe(false);

    // Non-owner blocked on events stream
    const nonOwnerStream = await app.inject({
      method: 'GET',
      url: `/api/editing/sample/events/${scanId}`,
      headers: { 'x-session-user-address': OTHER_EVM },
    });
    expect(nonOwnerStream.statusCode).toBe(403);

    // Webhook marks scan clear -> events stream promotes staging WAV to samples/song-1/<hash>.wav
    const rawClear = JSON.stringify({ file_id: 'acr-async-sample-1', state: -1, duration: 12 });
    const hookRes = await app.inject({
      method: 'POST',
      url: '/api/checks/webhook',
      headers: { 'content-type': 'application/json', 'x-acr-signature': signWebhook(rawClear) },
      payload: rawClear,
    });
    expect(hookRes.statusCode).toBe(200);

    const streamRes = await app.inject({
      method: 'GET',
      url: `/api/editing/sample/events/${scanId}`,
      headers: { 'x-session-user-address': OWNER_EVM },
    });
    expect(streamRes.statusCode).toBe(200);
    expect(streamRes.headers['content-type']).toContain('application/x-ndjson');
    const event = JSON.parse(streamRes.body.trim());
    expect(event).toMatchObject({
      type: 'complete',
      url: getR2Url('versions', `samples/song-1/${loopHash}.wav`),
      aiAllowed: true,
      scan: { id: scanId, status: 'ready', risk: 'clear' },
    });
    expect(r2Store.objects.has(`versions:samples/song-1/${loopHash}.wav`)).toBe(true);
  });

  it('verifies wallet-signed license proof for shared-loop caution, sets ai_allowed=false, allows DAW merge, and blocks AI conditioning', async () => {
    const signer = createSolanaSigner();
    const songUrl = getR2Url('songs', 'generated/song-license.wav');
    await createSong({ ...fixtures.song, id: 'song-lic', creator: signer.address, url: songUrl });
    await createStem({ id: 'stm-master-lic', song_id: 'song-lic', name: 'Master', url: songUrl, volume: 1, pan: 0, is_muted: false, is_solo: false });
    await createTake({ id: 'take-root-lic', song_id: 'song-lic', stem_id: 'stm-master-lic', take_number: 1, model: 'acestep-v15-xl-turbo', task: 'text2music', url: songUrl, is_active: true });

    const loopWav = createTestWav(4.0, 8000, 520);
    const loopHash = createHash('sha256').update(loopWav).digest('hex');
    const cautionScan = await createScan({
      kind: 'sample',
      creator: signer.address,
      song_id: 'song-lic',
      audio_hash: loopHash,
      duration_sec: 4.0,
      status: 'ready',
      risk: 'caution',
      shared_loop: true,
      score: 91,
      matches: [],
      ai_allowed: false,
      completed_at: new Date(),
    });

    // Re-uploading the cached caution loop returns 200 with NO usable URL and stages audio for license promotion
    const mpUpload = buildMultipart([{ name: 'file', filename: 'shared.wav', contentType: 'audio/wav', buffer: loopWav }]);
    const uploadRes = await app.inject({
      method: 'POST',
      url: '/api/editing/sample?songId=song-lic',
      headers: { ...mpUpload.headers, 'x-session-user-address': signer.address },
      payload: mpUpload.payload,
    });
    expect(uploadRes.statusCode).toBe(200);
    expect(uploadRes.json().url).toBeUndefined();
    expect(uploadRes.json().scan.risk).toBe('caution');

    // Message not binding scanId + audio_hash -> 400
    const badMsg = 'Unbound message';
    const mpBadMsg = buildMultipart([
      { name: 'file', filename: 'receipt.pdf', contentType: 'application/pdf', buffer: Buffer.from('%PDF-1.4 license') },
      { name: 'source', value: 'splice' },
      { name: 'address', value: signer.address },
      { name: 'message', value: badMsg },
      { name: 'signature', value: signer.sign(badMsg) },
    ]);
    const badMsgRes = await app.inject({
      method: 'POST',
      url: `/api/editing/sample/${cautionScan.id}/license`,
      headers: { ...mpBadMsg.headers, 'x-session-user-address': signer.address },
      payload: mpBadMsg.payload,
    });
    expect(badMsgRes.statusCode).toBe(400);

    // Forged signature -> 401
    const validMsg = `Sample Clearance\nScan: ${cautionScan.id}\nHash: ${loopHash}\nSource: splice`;
    const mpBadSig = buildMultipart([
      { name: 'file', filename: 'receipt.pdf', contentType: 'application/pdf', buffer: Buffer.from('%PDF-1.4 license') },
      { name: 'source', value: 'splice' },
      { name: 'address', value: signer.address },
      { name: 'message', value: validMsg },
      { name: 'signature', value: `0x${'00'.repeat(64)}` },
    ]);
    const badSigRes = await app.inject({
      method: 'POST',
      url: `/api/editing/sample/${cautionScan.id}/license`,
      headers: { ...mpBadSig.headers, 'x-session-user-address': signer.address },
      payload: mpBadSig.payload,
    });
    expect(badSigRes.statusCode).toBe(401);

    // Valid Ed25519 signature -> 201 { url, scan, aiAllowed: false }
    const mpGood = buildMultipart([
      { name: 'file', filename: 'receipt.pdf', contentType: 'application/pdf', buffer: Buffer.from('%PDF-1.4 license') },
      { name: 'source', value: 'splice' },
      { name: 'address', value: signer.address },
      { name: 'message', value: validMsg },
      { name: 'signature', value: signer.sign(validMsg) },
    ]);
    const goodRes = await app.inject({
      method: 'POST',
      url: `/api/editing/sample/${cautionScan.id}/license`,
      headers: { ...mpGood.headers, 'x-session-user-address': signer.address },
      payload: mpGood.payload,
    });
    expect(goodRes.statusCode).toBe(201);
    const { url: licensedSampleUrl } = goodRes.json();
    expect(licensedSampleUrl).toBe(getR2Url('versions', `samples/song-lic/${loopHash}.wav`));
    expect(goodRes.json()).toMatchObject({
      aiAllowed: false,
      scan: { license_source: 'splice', ai_allowed: false },
    });
    expect(goodRes.json().scan.license_proof_url).toContain(`/licenses/${cautionScan.id}/`);

    // AI generative conditioning MUST REJECT licensed third-party sample (ai_allowed === false -> 403)
    await expect(
      editingService.dispatchEditTask({
        songId: 'song-lic',
        userAddress: signer.address,
        task: 'remix',
        prompt: 'cyberpunk',
        remixStrength: 0.5,
        srcAudioUrl: licensedSampleUrl,
      }),
    ).rejects.toMatchObject({ statusCode: 403 });

    // DAW audio mixdown (merge) ALLOWS the licensed sample cleanly!
    const mergeRes = await editingService.switchActiveTake('song-lic', null, 'sampler-1', signer.address, 'merge', {
      takeIds: [],
      layerNames: ['sampler'],
      placements: [],
      region: { start: 0, end: 2 },
      audioOffset: 0,
      original: true,
      commitId: null,
      srcAudioUrl: licensedSampleUrl,
    });
    expect(mergeRes.success).toBe(true);
  });
});

describe('Hardened POST /api/editing/source, checks-staging isolation, align URL guard, and storage chunks gate', () => {
  it('routes purpose=check to checks-staging and rejects checks-staging, external URLs, and cross-song URLs in editing/align', async () => {
    const songUrl = getR2Url('songs', 'generated/song-sec.wav');
    await createSong({ ...fixtures.song, id: 'song-sec', creator: OWNER_EVM, url: songUrl });

    // 1. purpose=check stores under checks-staging/song-sec/
    const wav = createTestWav(2.0);
    const mpCheck = buildMultipart([{ name: 'file', filename: 'arrangement-check.wav', contentType: 'audio/wav', buffer: wav }]);
    const checkUpload = await app.inject({
      method: 'POST',
      url: '/api/editing/source?songId=song-sec&purpose=check',
      headers: { ...mpCheck.headers, 'x-session-user-address': OWNER_EVM },
      payload: mpCheck.payload,
    });
    expect(checkUpload.statusCode).toBe(201);
    const checkStagingUrl = checkUpload.json().url as string;
    expect(checkStagingUrl).toContain('/checks-staging/song-sec/');

    // checks-staging URL is REJECTED by dispatch, latent, and align!
    await expect(
      editingService.dispatchEditTask({
        songId: 'song-sec',
        userAddress: OWNER_EVM,
        task: 'remix',
        prompt: 'rock',
        remixStrength: 0.5,
        srcAudioUrl: checkStagingUrl,
      }),
    ).rejects.toMatchObject({ statusCode: 400 });

    const crossSongUrl = getR2Url('versions', 'sources/other-song/x.wav');
    await expect(
      editingService.dispatchEditTask({
        songId: 'song-sec',
        userAddress: OWNER_EVM,
        task: 'remix',
        prompt: 'rock',
        remixStrength: 0.5,
        srcAudioUrl: crossSongUrl,
      }),
    ).rejects.toMatchObject({ statusCode: 403 });

    // align/lag preserves referenceAudioUrl for owned R2 assets but rejects external URLs and checks-staging URLs
    const alignExt = await app.inject({
      method: 'POST',
      url: '/api/editing/align/lag',
      headers: { 'x-session-user-address': OWNER_EVM },
      payload: {
        songId: 'song-sec',
        referenceAudioUrl: 'https://evil.example/external.wav',
        targetAudioUrl: songUrl,
      },
    });
    expect(alignExt.statusCode).toBe(400);

    const alignStaging = await app.inject({
      method: 'POST',
      url: '/api/editing/align/lag',
      headers: { 'x-session-user-address': OWNER_EVM },
      payload: {
        songId: 'song-sec',
        referenceAudioUrl: checkStagingUrl,
        targetAudioUrl: songUrl,
      },
    });
    expect(alignStaging.statusCode).toBe(400);

    // 2. DAW render with verify configured: watermarked fast-paths (0 ACR calls), unwatermarked gates through scan!
    verifyMocks.isVerifyConfigured.mockReturnValue(true);
    verifyMocks.detectWatermark.mockResolvedValueOnce({ detected: true, probability: 0.99, bits: [], code: 0xa001 });
    const mpWm = buildMultipart([{ name: 'file', filename: 'master.wav', contentType: 'audio/wav', buffer: wav }]);
    const wmRes = await app.inject({
      method: 'POST',
      url: '/api/editing/source?songId=song-sec',
      headers: { ...mpWm.headers, 'x-session-user-address': OWNER_EVM },
      payload: mpWm.payload,
    });
    expect(wmRes.statusCode).toBe(200);
    expect(wmRes.json().url).toContain('/sources/song-sec/');
    expect(processMocks.runProcess).not.toHaveBeenCalled();

    // Unwatermarked render matching a blocked commercial scan -> 422 (no usable URL!)
    const blockedWav = createTestWav(3.0, 8000, 660);
    const blockedHash = createHash('sha256').update(blockedWav).digest('hex');
    await createScan({
      kind: 'sample',
      creator: OWNER_EVM,
      song_id: 'song-sec',
      audio_hash: blockedHash,
      status: 'ready',
      risk: 'match',
      score: 96,
      matches: [],
      ai_allowed: false,
      completed_at: new Date(),
    });
    verifyMocks.detectWatermark.mockResolvedValueOnce({ detected: false, probability: 0.02, bits: [], code: null });
    const mpBlocked = buildMultipart([{ name: 'file', filename: 'master.wav', contentType: 'audio/wav', buffer: blockedWav }]);
    const blockedRes = await app.inject({
      method: 'POST',
      url: '/api/editing/source?songId=song-sec',
      headers: { ...mpBlocked.headers, 'x-session-user-address': OWNER_EVM },
      payload: mpBlocked.payload,
    });
    expect(blockedRes.statusCode).toBe(422);
    expect(blockedRes.json().error).toBe('Audio contains copyrighted material and cannot be saved.');
    expect(blockedRes.json().url).toBeUndefined();
  });

  it('isolates cross-user and cross-song sample scans, licenses, promotion paths, and in-flight webhook fan-out', async () => {
    const userA = createSolanaSigner();
    const userB = createSolanaSigner();
    const songAUrl = getR2Url('songs', 'generated/song-a.wav');
    const songA2Url = getR2Url('songs', 'generated/song-a2.wav');
    const songBUrl = getR2Url('songs', 'generated/song-b.wav');

    await createSong({ ...fixtures.song, id: 'song-a', creator: userA.address, url: songAUrl });
    await createStem({ id: 'stm-a', song_id: 'song-a', name: 'Master', url: songAUrl, volume: 1, pan: 0, is_muted: false, is_solo: false });
    await createTake({ id: 'take-a', song_id: 'song-a', stem_id: 'stm-a', take_number: 1, model: 'acestep-v15-xl-turbo', task: 'text2music', url: songAUrl, is_active: true });

    await createSong({ ...fixtures.song, id: 'song-a2', creator: userA.address, url: songA2Url });
    await createSong({ ...fixtures.song, id: 'song-b', creator: userB.address, url: songBUrl });
    await createStem({ id: 'stm-b', song_id: 'song-b', name: 'Master', url: songBUrl, volume: 1, pan: 0, is_muted: false, is_solo: false });
    await createTake({ id: 'take-b', song_id: 'song-b', stem_id: 'stm-b', take_number: 1, model: 'acestep-v15-xl-turbo', task: 'text2music', url: songBUrl, is_active: true });

    // --- (a) Cross-user isolation on copyrighted/caution sample + license proof isolation ---
    const cautionWav = createTestWav(4.0, 8000, 587);
    const cautionHash = createHash('sha256').update(cautionWav).digest('hex');
    const scanA = await createScan({
      kind: 'sample',
      creator: userA.address,
      song_id: 'song-a',
      audio_hash: cautionHash,
      duration_sec: 4.0,
      status: 'ready',
      risk: 'caution',
      shared_loop: true,
      score: 90,
      matches: [],
      provider_job_id: 'acr-caution-shared',
      ai_allowed: false,
      completed_at: new Date(),
    });

    // User A uploads and attaches license on song-a
    const mpA = buildMultipart([{ name: 'file', filename: 'loop.wav', contentType: 'audio/wav', buffer: cautionWav }]);
    const upA = await app.inject({
      method: 'POST',
      url: '/api/editing/sample?songId=song-a',
      headers: { ...mpA.headers, 'x-session-user-address': userA.address },
      payload: mpA.payload,
    });
    expect(upA.statusCode).toBe(200);
    expect(upA.json().scanId).toBe(scanA.id);

    const msgA = `Sample Clearance\nScan: ${scanA.id}\nHash: ${cautionHash}`;
    const mpLicA = buildMultipart([
      { name: 'file', filename: 'receipt-a.pdf', contentType: 'application/pdf', buffer: Buffer.from('%PDF-1.4 A') },
      { name: 'source', value: 'splice' },
      { name: 'address', value: userA.address },
      { name: 'message', value: msgA },
      { name: 'signature', value: userA.sign(msgA) },
    ]);
    const licA = await app.inject({
      method: 'POST',
      url: `/api/editing/sample/${scanA.id}/license`,
      headers: { ...mpLicA.headers, 'x-session-user-address': userA.address },
      payload: mpLicA.payload,
    });
    expect(licA.statusCode).toBe(201);
    expect(licA.json().url).toBe(getR2Url('versions', `samples/song-a/${cautionHash}.wav`));

    // User B uploads the SAME sample to song-b: gets their OWN scan.id, NO creator/proof leak from User A!
    const mpB = buildMultipart([{ name: 'file', filename: 'loop.wav', contentType: 'audio/wav', buffer: cautionWav }]);
    const upB = await app.inject({
      method: 'POST',
      url: '/api/editing/sample?songId=song-b',
      headers: { ...mpB.headers, 'x-session-user-address': userB.address },
      payload: mpB.payload,
    });
    expect(upB.statusCode).toBe(200);
    const bodyB = upB.json();
    expect(bodyB.cached).toBe(true);
    expect(bodyB.scanId).not.toBe(scanA.id);
    expect(bodyB.scan.creator).toBe(userB.address);
    expect(bodyB.scan.song_id).toBe('song-b');
    expect(bodyB.scan.license_proof_url).toBeNull();
    expect(bodyB.scan.license_source).toBeNull();
    expect(bodyB.scan.risk).toBe('caution');
    expect(bodyB.url).toBeUndefined();

    // User B can stream their own scan events (no 403!)
    const eventsB = await app.inject({
      method: 'GET',
      url: `/api/editing/sample/events/${bodyB.scanId}`,
      headers: { 'x-session-user-address': userB.address },
    });
    expect(eventsB.statusCode).toBe(200);

    // User A's license on song-a MUST NOT authorize User B on song-b before User B licenses it!
    const unlicensedSongBUrl = getR2Url('versions', `samples/song-b/${cautionHash}.wav`);
    await expect(
      editingService.switchActiveTake('song-b', null, 'sampler-b', userB.address, 'merge', {
        takeIds: [],
        layerNames: ['sampler'],
        placements: [],
        region: { start: 0, end: 2 },
        audioOffset: 0,
        original: true,
        commitId: null,
        srcAudioUrl: unlicensedSongBUrl,
      }),
    ).rejects.toMatchObject({ statusCode: 403 });

    // User B can attach THEIR OWN license on their own scan.id (no 403!) -> promotes to samples/song-b/...
    const msgB = `Sample Clearance\nScan: ${bodyB.scanId}\nHash: ${cautionHash}`;
    const mpLicB = buildMultipart([
      { name: 'file', filename: 'receipt-b.pdf', contentType: 'application/pdf', buffer: Buffer.from('%PDF-1.4 B') },
      { name: 'source', value: 'tracklib' },
      { name: 'address', value: userB.address },
      { name: 'message', value: msgB },
      { name: 'signature', value: userB.sign(msgB) },
    ]);
    const licB = await app.inject({
      method: 'POST',
      url: `/api/editing/sample/${bodyB.scanId}/license`,
      headers: { ...mpLicB.headers, 'x-session-user-address': userB.address },
      payload: mpLicB.payload,
    });
    expect(licB.statusCode).toBe(201);
    expect(licB.json().url).toBe(unlicensedSongBUrl);
    expect(r2Store.objects.has(`versions:samples/song-b/${cautionHash}.wav`)).toBe(true);

    // Cross-song songIdOverride mismatch is rejected with 403
    const mpMismatch = buildMultipart([
      { name: 'file', filename: 'receipt-b.pdf', contentType: 'application/pdf', buffer: Buffer.from('%PDF-1.4 B') },
      { name: 'source', value: 'tracklib' },
      { name: 'address', value: userB.address },
      { name: 'message', value: msgB },
      { name: 'signature', value: userB.sign(msgB) },
      { name: 'songId', value: 'song-a' },
    ]);
    const mismatchRes = await app.inject({
      method: 'POST',
      url: `/api/editing/sample/${bodyB.scanId}/license`,
      headers: { ...mpMismatch.headers, 'x-session-user-address': userB.address },
      payload: mpMismatch.payload,
    });
    expect(mismatchRes.statusCode).toBe(403);

    // --- (b) Same user uploading the SAME in-flight sample to Song 2 gets Song 2 scan & promotes to samples/song-a2/... ---
    const inflightWav = createTestWav(4.0, 8000, 740);
    const inflightHash = createHash('sha256').update(inflightWav).digest('hex');
    let submitCount = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/buckets?')) {
        return new Response(JSON.stringify({ data: [{ id: 8881, name: 'allowlist', region: 'us-west-2' }] }), { status: 200 });
      }
      if (url.endsWith('/api/fs-containers') && init?.method === 'GET') {
        return new Response(
          JSON.stringify({
            data: [
              {
                id: 50001,
                name: 'samples',
                region: 'us-west-2',
                buckets: [8881, 'ACRCloud Music'],
                audio_type: 'linein',
                engine: 3,
                policy: {
                  type: 'traverse',
                  interval: 0,
                  rec_length: 10,
                  deepright: true,
                  callback_sign_secret: { kid: 'checks' },
                },
                callback_url: 'https://api.rawchunks.space/api/checks/webhook',
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.includes('/fs-containers/50001/files') && init?.method === 'POST') {
        submitCount += 1;
        return new Response(JSON.stringify({ data: { id: 'acr-shared-inflight-1', duration: 12 } }), { status: 201 });
      }
      throw new Error(`Unexpected fetch ${init?.method} ${url}`);
    });

    const mpIn1 = buildMultipart([{ name: 'file', filename: 'pad.wav', contentType: 'audio/wav', buffer: inflightWav }]);
    const resSong1 = await app.inject({
      method: 'POST',
      url: '/api/editing/sample?songId=song-a',
      headers: { ...mpIn1.headers, 'x-session-user-address': userA.address },
      payload: mpIn1.payload,
    });
    expect(resSong1.statusCode).toBe(202);
    const scanSong1 = resSong1.json().scanId as string;

    // Upload SAME audio to song-a2 while still processing -> joins provider_job_id with 0 duplicate ACRCloud call!
    const mpIn2 = buildMultipart([{ name: 'file', filename: 'pad.wav', contentType: 'audio/wav', buffer: inflightWav }]);
    const resSong2 = await app.inject({
      method: 'POST',
      url: '/api/editing/sample?songId=song-a2',
      headers: { ...mpIn2.headers, 'x-session-user-address': userA.address },
      payload: mpIn2.payload,
    });
    expect(resSong2.statusCode).toBe(202);
    const scanSong2 = resSong2.json().scanId as string;
    expect(scanSong2).not.toBe(scanSong1);
    expect(resSong2.json().scan.song_id).toBe('song-a2');
    expect(submitCount).toBe(1);

    // One webhook resolves BOTH song-a and song-a2 scans and publishes to BOTH event channels!
    const rawSharedHook = JSON.stringify({ file_id: 'acr-shared-inflight-1', state: -1, duration: 12 });
    const sharedHookRes = await app.inject({
      method: 'POST',
      url: '/api/checks/webhook',
      headers: { 'content-type': 'application/json', 'x-acr-signature': signWebhook(rawSharedHook) },
      payload: rawSharedHook,
    });
    expect(sharedHookRes.statusCode).toBe(200);
    expect(valkeyState.published.some((p) => p.channel === `scan:events:${scanSong1}` && p.payload.type === 'complete')).toBe(true);
    expect(valkeyState.published.some((p) => p.channel === `scan:events:${scanSong2}` && p.payload.type === 'complete')).toBe(true);

    // Streaming song-a2 events promotes strictly to samples/song-a2/<hash>.wav!
    const eventsSong2 = await app.inject({
      method: 'GET',
      url: `/api/editing/sample/events/${scanSong2}`,
      headers: { 'x-session-user-address': userA.address },
    });
    expect(eventsSong2.statusCode).toBe(200);
    const ev2 = JSON.parse(eventsSong2.body.trim());
    expect(ev2.url).toBe(getR2Url('versions', `samples/song-a2/${inflightHash}.wav`));
    expect(r2Store.objects.has(`versions:samples/song-a2/${inflightHash}.wav`)).toBe(true);
    expect(r2Store.objects.has(`versions:samples/song-a/${inflightHash}.wav`)).toBe(false);
  });

  it('POST /api/editing/source waits inline for non-watermarked scan and returns synchronous 200 { url } on clear and 422 on match', async () => {
    const songUrl = getR2Url('songs', 'generated/song-inline.wav');
    await createSong({ ...fixtures.song, id: 'song-inline', creator: OWNER_EVM, url: songUrl });
    verifyMocks.isVerifyConfigured.mockReturnValue(true);

    let nextJobIdx = 0;
    const jobIds: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/api/buckets?')) {
        return new Response(JSON.stringify({ data: [{ id: 8881, name: 'allowlist', region: 'us-west-2' }] }), { status: 200 });
      }
      if (url.endsWith('/api/fs-containers') && init?.method === 'GET') {
        return new Response(
          JSON.stringify({
            data: [
              {
                id: 50001,
                name: 'samples',
                region: 'us-west-2',
                buckets: [8881, 'ACRCloud Music'],
                audio_type: 'linein',
                engine: 3,
                policy: {
                  type: 'traverse',
                  interval: 0,
                  rec_length: 10,
                  deepright: true,
                  callback_sign_secret: { kid: 'checks' },
                },
                callback_url: 'https://api.rawchunks.space/api/checks/webhook',
              },
            ],
          }),
          { status: 200 },
        );
      }
      if (url.includes('/fs-containers/50001/files') && init?.method === 'POST') {
        nextJobIdx += 1;
        const id = `acr-inline-${nextJobIdx}`;
        jobIds.push(id);
        // Simulate asynchronous webhook completing shortly after submission while /source waits inline
        setTimeout(() => {
          const payload =
            nextJobIdx === 1
              ? { file_id: id, state: -1, duration: 12 }
              : {
                  file_id: id,
                  state: 1,
                  duration: 12,
                  results: {
                    music: [
                      {
                        offset: 0,
                        played_duration: 10,
                        result: {
                          title: 'Hit Single',
                          artists: [{ name: 'Star' }],
                          label: 'Major Label',
                          score: 95,
                          external_ids: { isrc: 'USMAJ2600099' },
                        },
                      },
                    ],
                  },
                };
          void handleSampleWebhook(id, payload, { allowlistBucketId: 8881, enrich: async (m) => m });
        }, 30);
        return new Response(JSON.stringify({ data: { id, duration: 12 } }), { status: 201 });
      }
      throw new Error(`Unexpected fetch ${init?.method} ${url}`);
    });

    // 1. Non-watermarked clear render waits inline -> synchronous 200 { url }
    verifyMocks.detectWatermark.mockResolvedValueOnce({ detected: false, probability: 0.04, bits: [], code: null });
    const clearWav = createTestWav(3.2, 8000, 392);
    const mpClear = buildMultipart([{ name: 'file', filename: 'master.wav', contentType: 'audio/wav', buffer: clearWav }]);
    const clearRes = await app.inject({
      method: 'POST',
      url: '/api/editing/source?songId=song-inline',
      headers: { ...mpClear.headers, 'x-session-user-address': OWNER_EVM },
      payload: mpClear.payload,
    });
    expect(clearRes.statusCode).toBe(200);
    expect(clearRes.json().url).toContain('/sources/song-inline/');
    expect(clearRes.json().scan).toMatchObject({ status: 'ready', risk: 'clear' });

    // 2. Non-watermarked copyrighted match waits inline -> synchronous 422 with NO url
    verifyMocks.detectWatermark.mockResolvedValueOnce({ detected: false, probability: 0.01, bits: [], code: null });
    const matchWav = createTestWav(3.4, 8000, 622);
    const mpMatch = buildMultipart([{ name: 'file', filename: 'master.wav', contentType: 'audio/wav', buffer: matchWav }]);
    const matchRes = await app.inject({
      method: 'POST',
      url: '/api/editing/source?songId=song-inline',
      headers: { ...mpMatch.headers, 'x-session-user-address': OWNER_EVM },
      payload: mpMatch.payload,
    });
    expect(matchRes.statusCode).toBe(422);
    expect(matchRes.json().error).toBe('Audio contains copyrighted material and cannot be saved.');
    expect(matchRes.json().url).toBeUndefined();
    expect(matchRes.json().scan).toMatchObject({ status: 'ready', risk: 'match' });
    expect(jobIds).toEqual(['acr-inline-1', 'acr-inline-2']);
  });

  it('PUT /api/editing/dag/:songId/lanes enforces blob song ownership and clear/exempt scan_status', async () => {
    const songUrl = getR2Url('songs', 'generated/song-dag1.wav');
    const song2Url = getR2Url('songs', 'generated/song-dag2.wav');
    await createSong({ ...fixtures.song, id: 'song-dag1', creator: OWNER_EVM, url: songUrl });
    await createSong({ ...fixtures.song, id: 'song-dag2', creator: OWNER_EVM, url: song2Url });

    const pendingHash = '1'.repeat(64);
    const matchHash = '2'.repeat(64);
    const foreignHash = '3'.repeat(64);
    const clearHash = '4'.repeat(64);

    await songDb.insert(blobs).values([
      {
        hash: pendingHash,
        song_id: 'song-dag1',
        r2_bucket: 'versions',
        r2_key: `chunks/11/${pendingHash}`,
        content_type: 'audio/wav',
        byte_size: 1024,
        scan_status: 'pending',
        ai_allowed: false,
        created_by: OWNER_EVM,
      },
      {
        hash: matchHash,
        song_id: 'song-dag1',
        r2_bucket: 'versions',
        r2_key: `chunks/22/${matchHash}`,
        content_type: 'audio/wav',
        byte_size: 1024,
        scan_status: 'match',
        ai_allowed: false,
        created_by: OWNER_EVM,
      },
      {
        hash: foreignHash,
        song_id: 'song-dag2',
        r2_bucket: 'versions',
        r2_key: `chunks/33/${foreignHash}`,
        content_type: 'audio/wav',
        byte_size: 1024,
        scan_status: 'clear',
        ai_allowed: true,
        created_by: OWNER_EVM,
      },
      {
        hash: clearHash,
        song_id: 'song-dag1',
        r2_bucket: 'versions',
        r2_key: `chunks/44/${clearHash}`,
        content_type: 'audio/wav',
        byte_size: 1024,
        scan_status: 'clear',
        ai_allowed: true,
        created_by: OWNER_EVM,
      },
    ]);

    const pendingRes = await app.inject({
      method: 'PUT',
      url: '/api/editing/dag/song-dag1/lanes',
      headers: { 'x-session-user-address': OWNER_EVM },
      payload: { lanes: [{ trackId: 'tr-1', name: 'Pending', blobHash: pendingHash }] },
    });
    expect(pendingRes.statusCode).toBe(403);

    const matchRes = await app.inject({
      method: 'PUT',
      url: '/api/editing/dag/song-dag1/lanes',
      headers: { 'x-session-user-address': OWNER_EVM },
      payload: { lanes: [{ trackId: 'tr-2', name: 'Matched', blobHash: matchHash }] },
    });
    expect(matchRes.statusCode).toBe(422);

    const foreignRes = await app.inject({
      method: 'PUT',
      url: '/api/editing/dag/song-dag1/lanes',
      headers: { 'x-session-user-address': OWNER_EVM },
      payload: { lanes: [{ trackId: 'tr-3', name: 'Foreign', blobHash: foreignHash }] },
    });
    expect(foreignRes.statusCode).toBe(403);

    const okRes = await app.inject({
      method: 'PUT',
      url: '/api/editing/dag/song-dag1/lanes',
      headers: { 'x-session-user-address': OWNER_EVM },
      payload: { lanes: [{ trackId: 'tr-4', name: 'Cleared', blobHash: clearHash }] },
    });
    expect(okRes.statusCode).toBe(200);
    expect(okRes.json().lanes).toHaveLength(1);
    expect(okRes.json().lanes[0].blob_hash).toBe(clearHash);
  });

  it('hardens POST/PUT /api/storage/chunks: requires songId ownership for audio magic bytes, blocks unverified audio, and links blobs to scans', async () => {
    const songUrl = getR2Url('songs', 'generated/song-chunks.wav');
    await createSong({ ...fixtures.song, id: 'song-chk', creator: OWNER_EVM, url: songUrl });

    const shortWav = createTestWav(0.7, 8000, 440);
    const shortHash = blake3Hex(shortWav);

    // 1. Audio chunk without songId -> 400 (never written to R2)
    const noSongRes = await app.inject({
      method: 'PUT',
      url: `/api/storage/chunks/${shortHash}`,
      headers: { 'content-type': 'audio/wav', 'x-session-user-address': OWNER_EVM },
      payload: shortWav,
    });
    expect(noSongRes.statusCode).toBe(400);
    expect(r2Store.objects.size).toBe(0);

    // 2. Non-owner songId -> 403 (never written to R2)
    const otherUserRes = await app.inject({
      method: 'PUT',
      url: `/api/storage/chunks/${shortHash}?songId=song-chk`,
      headers: { 'content-type': 'audio/wav', 'x-session-user-address': OTHER_EVM },
      payload: shortWav,
    });
    expect(otherUserRes.statusCode).toBe(403);
    expect(r2Store.objects.size).toBe(0);

    // 3. Blocked copyrighted audio chunk -> 403 (never written to R2 or blobs)
    const copyrightedWav = createTestWav(3.5, 8000, 880);
    const copyrightedSha = createHash('sha256').update(copyrightedWav).digest('hex');
    const copyrightedBlake3 = blake3Hex(copyrightedWav);
    await createScan({
      kind: 'chunk',
      creator: OWNER_EVM,
      song_id: 'song-chk',
      audio_hash: copyrightedSha,
      status: 'ready',
      risk: 'match',
      score: 94,
      matches: [],
      ai_allowed: false,
      completed_at: new Date(),
    });
    const blockedChunkRes = await app.inject({
      method: 'POST',
      url: '/api/storage/chunks?songId=song-chk',
      headers: { 'content-type': 'audio/wav', 'x-session-user-address': OWNER_EVM },
      payload: copyrightedWav,
    });
    expect(blockedChunkRes.statusCode).toBe(403);
    expect(await getBlob(copyrightedBlake3)).toBeNull();
    expect(r2Store.objects.size).toBe(0);

    // 4. Exempt one-shot audio chunk with owned songId -> 201 + persisted blob linked to scan
    const okChunkRes = await app.inject({
      method: 'PUT',
      url: `/api/storage/chunks/${shortHash}?songId=song-chk`,
      headers: { 'content-type': 'audio/wav', 'x-session-user-address': OWNER_EVM },
      payload: shortWav,
    });
    expect(okChunkRes.statusCode).toBe(201);
    const body = okChunkRes.json();
    expect(body).toMatchObject({
      hash: shortHash,
      scanStatus: 'exempt',
      aiAllowed: true,
    });
    const blobRow = await getBlob(shortHash);
    expect(blobRow).toMatchObject({
      hash: shortHash,
      song_id: 'song-chk',
      scan_id: body.scanId,
      scan_status: 'exempt',
      ai_allowed: true,
    });
  });
});
