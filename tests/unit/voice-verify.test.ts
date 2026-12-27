import { createHash } from 'node:crypto';
import Fastify, { type FastifyInstance } from 'fastify';
import multipart from '@fastify/multipart';
import { privateKeyToAccount } from 'viem/accounts';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

const kv = new Map<string, string>();
const channels = new Map<string, Set<(value: string) => void>>();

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
  assertId: (id: string) => {
    if (!id || !id.trim()) throw new Error('Invalid id');
  },
  valkey: {
    get: vi.fn(async (key: string) => kv.get(key) ?? null),
    set: vi.fn(async (key: string, value: string) => {
      kv.set(key, value);
      return 'OK';
    }),
    del: vi.fn(async (...keys: string[]) => {
      let n = 0;
      for (const k of keys) if (kv.delete(k)) n++;
      return n;
    }),
    publish: vi.fn(async (channel: string, msg: string) => {
      for (const fn of channels.get(channel) ?? []) fn(msg);
      return 1;
    }),
  },
  withJobLock: vi.fn(async (_resource: string, fn: (lease: any) => Promise<any>) =>
    fn(Object.assign(async () => { }, { save: async () => { } })),
  ),
  publishVoice: vi.fn(async () => { }),
  subscribeVoice: vi.fn(async () => async () => { }),
  subscribeTask: vi.fn(async () => async () => { }),
  valkeyCache: {
    get: vi.fn(async () => null),
    set: vi.fn(async () => 'OK'),
    del: vi.fn(async () => 0),
  },
  publishCacheInvalidation: vi.fn(async () => { }),
  subscribeCacheInvalidation: vi.fn(async () => async () => { }),
  subscribeChannel: vi.fn(async (channel: string, onMsg: (v: string) => void) => {
    const set = channels.get(channel) ?? new Set();
    set.add(onMsg);
    channels.set(channel, set);
    return async () => {
      set.delete(onMsg);
    };
  }),
}));

const r2Mocks = vi.hoisted(() => ({
  objects: new Map<string, { buffer: Buffer; contentType: string }>(),
  deleted: [] as string[],
}));

vi.mock('../../storage/bucket.js', async (orig) => {
  const actual = await orig<typeof import('../../storage/bucket.js')>();
  return {
    ...actual,
    deleteFromR2: vi.fn(async (bucket: string, key: string) => {
      r2Mocks.deleted.push(`${bucket}:${key}`);
      return r2Mocks.objects.delete(`${bucket}:${key}`);
    }),
  };
});

vi.mock('../../storage/r2.js', async (orig) => {
  const actual = await orig<typeof import('../../storage/r2.js')>();
  const { getR2Url, parseR2Url } = await import('../../storage/bucket.js');
  return {
    ...actual,
    uploadToR2: vi.fn(async (bucket: any, key: string, data: Buffer | Uint8Array, contentType = 'audio/wav') => {
      const buf = Buffer.from(data);
      r2Mocks.objects.set(`${bucket}:${key}`, { buffer: buf, contentType });
      return getR2Url(bucket, key);
    }),
    readAudio: vi.fn(async (url: string) => {
      const parsed = parseR2Url(url);
      if (parsed) {
        const hit = r2Mocks.objects.get(`${parsed.bucket}:${parsed.key}`);
        if (hit) return { buffer: Buffer.from(hit.buffer), contentType: hit.contentType };
      }
      return { buffer: makePcmWav(16000, 1), contentType: 'audio/wav' };
    }),
  };
});

import {
  clearPostgres,
  closePostgres,
  initializePostgres,
} from '../support/database-postgres.js';
import { attachTestSessionHook } from '../support/session.js';
import { runMigrations } from '../../databases/migrate.js';
import { EMBEDDING_DIMENSIONS } from '../../databases/schema/artists.js';
import { replaceCohort } from '../../databases/artists.js';
import { getAttestationById, listRevocationsByVoice } from '../../databases/attestations.js';
import { createScan } from '../../databases/scans.js';
import { createSong, finalizeSong } from '../../databases/songs.js';
import { songRoutes } from '../../databases/routes/songs.js';
import { createVerification, getVerification } from '../../databases/verifications.js';
import { createVoice, createVoiceAdapter, getVoiceById, listVoicesByCreator } from '../../databases/voices.js';
import { getR2Url } from '../../storage/bucket.js';
import { readAudio } from '../../storage/r2.js';
import {
  checkLiveness,
  detectWatermark,
  embedAudio,
  isVerifyConfigured,
} from '../../voice/client.js';
import {
  generateChallengePhrase,
  matchChallengePhrase,
  tokenizeWords,
  transcribeChallenge,
  VOICE_POLICY,
} from '../../voice/stt.js';
import { enrollArtistOptOut, PgvectorMatcher } from '../../voice/artists.js';
import {
  configureProvenance,
  generateSelfSignedChain,
  getRootCertPem,
  isProvenanceConfigured,
  readProvenance,
  signAudioProvenance,
} from '../../generation/provenance.js';
import { createVerifyVoiceRoutes, deriveWatermarkCode } from '../../voice/verify.js';
import { revokeVoice, takedownRoutes } from '../../voice/takedown.js';
import { parseSeedArgs } from '../../voice/seed.js';
import { VoiceService } from '../../voice/service.js';

function makePcmWav(sampleRate = 16000, durationSec = 1): Buffer {
  const numSamples = Math.floor(sampleRate * durationSec);
  const dataSize = numSamples * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);
  for (let i = 0; i < numSamples; i++) {
    const sample = Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 12000);
    buf.writeInt16LE(sample, 44 + i * 2);
  }
  return buf;
}

function unitVec(hot: number, secondary?: number, weight = 0.2): number[] {
  const v = new Array<number>(EMBEDDING_DIMENSIONS).fill(0);
  v[hot % EMBEDDING_DIMENSIONS] = 1;
  if (secondary !== undefined) v[secondary % EMBEDDING_DIMENSIONS] = weight;
  const norm = Math.hypot(...v);
  return v.map((x) => x / norm);
}

function buildMultipart(
  boundary: string,
  parts: Array<{ name: string; value?: string; filename?: string; mime?: string; buffer?: Buffer }>,
): Buffer {
  const chunks: Buffer[] = [];
  for (const part of parts) {
    if (part.buffer) {
      chunks.push(
        Buffer.from(
          `--${boundary}\r\nContent-Disposition: form-data; name="${part.name}"; filename="${part.filename ?? 'audio.wav'}"\r\nContent-Type: ${part.mime ?? 'audio/wav'}\r\n\r\n`,
        ),
      );
      chunks.push(part.buffer);
      chunks.push(Buffer.from('\r\n'));
    } else {
      chunks.push(
        Buffer.from(
          `--${boundary}\r\nContent-Disposition: form-data; name="${part.name}"\r\n\r\n${part.value ?? ''}\r\n`,
        ),
      );
    }
  }
  chunks.push(Buffer.from(`--${boundary}--\r\n`));
  return Buffer.concat(chunks);
}

const TEST_PRIVATE_KEY =
  '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d' as const;
const testAccount = privateKeyToAccount(TEST_PRIVATE_KEY);
const creator = testAccount.address.toLowerCase();

beforeAll(async () => {
  await initializePostgres();
  await runMigrations();
});

beforeEach(async () => {
  await clearPostgres();
  kv.clear();
  channels.clear();
  r2Mocks.objects.clear();
  r2Mocks.deleted.length = 0;
  configureProvenance(null);
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  configureProvenance(null);
});

afterAll(closePostgres);

describe('voice/client.ts HTTP client', () => {
  it('detects VERIFY_API_URL presence and rejects cleanly when unconfigured', async () => {
    vi.stubEnv('VERIFY_API_URL', '');
    expect(isVerifyConfigured()).toBe(false);
    await expect(embedAudio(makePcmWav())).rejects.toMatchObject({ statusCode: 503 });
  });

  it('calls /embed, /liveness, and /watermark/detect with Bearer auth and nulls code when undetected', async () => {
    vi.stubEnv('VERIFY_API_URL', 'http://verify.internal:8003');
    vi.stubEnv('ACESTEP_API_KEY', 'secret-verify-key');

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            active_sec: 8.4,
            total_sec: 10.0,
            needs_isolation: false,
            encoder: 'redimnet2-clean',
            embeddings: [unitVec(1)],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            active_sec: 4.5,
            spoof_score: 0.96,
            bona_fide: true,
            speaker_score: 3.1,
            raw_cosine: 0.78,
            band: 'pass',
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            detected: false,
            probability: 0.08,
            bits: new Array(16).fill(0),
            code: 0,
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
      );
    vi.stubGlobal('fetch', fetchMock);

    expect(isVerifyConfigured()).toBe(true);
    const emb = await embedAudio(makePcmWav(), 'vocal.wav');
    expect(emb.active_sec).toBe(8.4);
    expect(fetchMock.mock.calls[0][0]).toBe('http://verify.internal:8003/embed');
    expect((fetchMock.mock.calls[0][1] as any).headers).toEqual({
      Authorization: 'Bearer secret-verify-key',
    });

    const live = await checkLiveness({
      buffer: makePcmWav(),
      referenceEmbeddings: [unitVec(1)],
      cohortEmbeddings: [unitVec(2), unitVec(3)],
    });
    expect(live.band).toBe('pass');
    expect(live.bona_fide).toBe(true);

    const wm = await detectWatermark(makePcmWav());
    expect(wm.detected).toBe(false);
    expect(wm.code).toBeNull();
  });
});

describe('voice/stt.ts Cartesia ink-whisper & deterministic phrase overlap', () => {
  it('mints 6 distinct challenge words and evaluates >=0.80 token overlap deterministically (5/6 passes, 4/6 fails)', () => {
    expect(VOICE_POLICY.minWordOverlap).toBe(0.8);
    const phrase = generateChallengePhrase(6);
    const words = tokenizeWords(phrase);
    expect(words).toHaveLength(6);
    expect(new Set(words).size).toBe(6);

    const exact = matchChallengePhrase(phrase, `Um, ${phrase.toUpperCase()}!`);
    expect(exact.matched).toBe(true);
    expect(exact.overlap).toBe(1);

    const fiveOfSix = matchChallengePhrase(phrase, words.slice(0, 5).join(' '));
    expect(fiveOfSix.matched).toBe(true);
    expect(fiveOfSix.overlap).toBeCloseTo(5 / 6, 4);

    const fourOfSix = matchChallengePhrase(phrase, words.slice(0, 4).join(' '));
    expect(fourOfSix.matched).toBe(false);
    expect(fourOfSix.overlap).toBeCloseTo(4 / 6, 4);
  });

  it('calls Cartesia /stt directly and throws 503 on upstream failure without swallowing', async () => {
    vi.stubEnv('CARTESIA_API_KEY', 'cartesia-test-key');
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ text: '  amber beacon cedar dolphin ember forest  ' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      )
      .mockResolvedValueOnce(new Response('service down', { status: 502 }));
    vi.stubGlobal('fetch', fetchMock);

    const raw = await transcribeChallenge(makePcmWav());
    expect(raw).toBe('amber beacon cedar dolphin ember forest');
    expect(fetchMock.mock.calls[0][0]).toBe('https://api.cartesia.ai/stt');
    expect((fetchMock.mock.calls[0][1] as any).headers).toEqual({
      'X-API-Key': 'cartesia-test-key',
      'Cartesia-Version': '2025-04-16',
    });

    await expect(transcribeChallenge(makePcmWav())).rejects.toMatchObject({ statusCode: 503 });
  });
});

describe('voice/artists.ts pgvector HNSW matcher & opt-out enrollment', () => {
  it('matches enrolled artist voiceprints across multi-window top-2 mean with UAS-Norm calibration', async () => {
    await enrollArtistOptOut({
      name: 'Protected Singer',
      embeddings: [unitVec(5), unitVec(5, 6, 0.1), unitVec(6, 5, 0.1)],
      source: 'optout',
    });

    await replaceCohort(
      Array.from({ length: 12 }, (_, idx) => ({
        kind: 'singing' as const,
        embedding: unitVec(40 + idx),
      })),
      { kind: 'singing' },
    );

    const matcher = new PgvectorMatcher();
    const hit = await matcher.match([unitVec(5, 7, 0.05), unitVec(5, 8, 0.05)]);
    expect(hit.band).toBe('blocked');
    expect(hit.normalized).toBe(true);
    expect(hit.matchedArtist?.artistName).toBe('Protected Singer');
    expect(hit.score).toBeGreaterThan(0.9);

    const clear = await matcher.match([unitVec(120), unitVec(121)]);
    expect(clear.band).toBe('clear');
    expect(clear.score).toBeLessThan(0.62);
  });
});

describe('generation/provenance.ts $0.00 self-managed 2-cert C2PA signing', () => {
  it('fails closed with 503 when no C2PA cert material is configured', async () => {
    expect(isProvenanceConfigured('/nonexistent/c2pa/dir')).toBe(false);
    const wav = makePcmWav(16000, 0.25);
    await expect(signAudioProvenance(wav, 'audio/wav', { songId: 'sng-1' }, null)).rejects.toMatchObject({
      statusCode: 503,
    });
  });

  it('signs WAV with real 2-cert OpenSSL ES256 chain and reads back space.rawchunks.voice provenance', async () => {
    const chain = await generateSelfSignedChain({
      organization: 'Rawchunks Test',
      commonName: 'Rawchunks Test Signer',
    });
    const wav = makePcmWav(16000, 0.5);
    const signed = await signAudioProvenance(
      wav,
      'audio/wav',
      {
        songId: 'sng-c2pa-1',
        title: 'Provenance Song',
        takeId: 'take-c2pa-1',
        voiceId: 'voi-c2pa-1',
        origin: 'other',
        attestationId: 'att-c2pa-1',
        watermarkCode: 0xa123,
      },
      chain,
    );
    expect(signed.signed).toBe(true);
    expect(signed.buffer.byteLength).toBeGreaterThan(wav.byteLength);

    const parsed = await readProvenance(signed.buffer, 'audio/wav');
    expect(parsed).toMatchObject({
      songId: 'sng-c2pa-1',
      takeId: 'take-c2pa-1',
      voiceId: 'voi-c2pa-1',
      origin: 'other',
      attestationId: 'att-c2pa-1',
      watermarkCode: 0xa123,
      digitalSourceType: 'http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia',
    });
  });
});

describe('Flows 0-3 voice verification routes & takedown on PGlite', () => {
  const boundary = 'rc-verify-boundary';
  let app: FastifyInstance;
  let mocks: {
    startSampleScan: ReturnType<typeof vi.fn>;
    getSampleScanStatus: ReturnType<typeof vi.fn>;
    reconcileSampleScan: ReturnType<typeof vi.fn>;
    embedAudio: ReturnType<typeof vi.fn>;
    checkLiveness: ReturnType<typeof vi.fn>;
    transcribeChallenge: ReturnType<typeof vi.fn>;
    separate: ReturnType<typeof vi.fn>;
    queryResult: ReturnType<typeof vi.fn>;
    requestTimestampToken: ReturnType<typeof vi.fn>;
  };

  beforeEach(async () => {
    mocks = {
      startSampleScan: vi.fn(),
      getSampleScanStatus: vi.fn(),
      reconcileSampleScan: vi.fn(),
      embedAudio: vi.fn(),
      checkLiveness: vi.fn(),
      transcribeChallenge: vi.fn(),
      separate: vi.fn(),
      queryResult: vi.fn(),
      requestTimestampToken: vi.fn(async () => Buffer.from([0x30, 0x05, 0x30, 0x03, 0x02, 0x01, 0x00])),
    };

    app = Fastify({ logger: false });
    attachTestSessionHook(app);
    await app.register(multipart, { limits: { fileSize: 25 * 1024 * 1024 } });
    await app.register(
      createVerifyVoiceRoutes({
        startSampleScan: mocks.startSampleScan,
        getSampleScanStatus: mocks.getSampleScanStatus,
        reconcileSampleScan: mocks.reconcileSampleScan,
        embedAudio: mocks.embedAudio,
        checkLiveness: mocks.checkLiveness,
        transcribeChallenge: mocks.transcribeChallenge,
        requestTimestampToken: mocks.requestTimestampToken,
        worker: { separate: mocks.separate, queryResult: mocks.queryResult },
      }),
      { prefix: '/api/voices' },
    );
    await app.register(takedownRoutes, { prefix: '/api' });
    await app.ready();
  });

  afterEach(async () => {
    await app.close();
  });

  it('rejects Flow 1 self mode when biometricConsent is omitted', async () => {
    const payload = buildMultipart(boundary, [
      { name: 'mode', value: 'self' },
      { name: 'file', filename: 'me.wav', mime: 'audio/wav', buffer: makePcmWav() },
    ]);
    const res = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload,
    });
    expect(res.statusCode).toBe(400);
    expect(mocks.startSampleScan).not.toHaveBeenCalled();
  });

  it('blocks Stage 0 commercial match and purges staging R2 object immediately', async () => {
    const wav = makePcmWav();
    const scan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: createHash('sha256').update(wav).digest('hex'),
      status: 'ready',
      risk: 'match',
      score: 94,
      matches: [],
    });
    mocks.startSampleScan.mockResolvedValueOnce({ scan, cached: true });

    // BIPA: mode=other WITHOUT biometricConsent MUST be rejected with 400 before staging
    const noConsentRes = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'mode', value: 'other' },
        { name: 'name', value: 'Studio Rip' },
        { name: 'file', filename: 'rip.wav', mime: 'audio/wav', buffer: wav },
      ]),
    });
    expect(noConsentRes.statusCode).toBe(400);

    const payload = buildMultipart(boundary, [
      { name: 'mode', value: 'other' },
      { name: 'name', value: 'Studio Rip' },
      { name: 'biometricConsent', value: 'true' },
      { name: 'file', filename: 'rip.wav', mime: 'audio/wav', buffer: wav },
    ]);
    const res = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload,
    });
    expect(res.statusCode).toBe(422);
    const body = res.json();
    expect(body.verification.stage).toBe('blocked');
    expect(r2Mocks.deleted.some((k) => k.startsWith('versions:staging/voices/'))).toBe(true);
    expect(mocks.embedAudio).not.toHaveBeenCalled();
  });

  it('completes Flow 1 self-verification (isolation -> challenge -> borderline retry -> pass -> DELETE self-revoke)', async () => {
    const wav = makePcmWav();
    const scan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: createHash('sha256').update(wav).digest('hex'),
      status: 'ready',
      risk: 'clear',
      score: 0,
      matches: [],
    });
    mocks.startSampleScan.mockResolvedValueOnce({ scan, cached: false });
    mocks.embedAudio
      .mockResolvedValueOnce({
        active_sec: 12,
        total_sec: 15,
        needs_isolation: true,
        encoder: 'redimnet2-clean',
        embeddings: [unitVec(10)],
      })
      .mockResolvedValueOnce({
        active_sec: 11,
        total_sec: 15,
        needs_isolation: false,
        encoder: 'redimnet2-clean',
        embeddings: [unitVec(11)],
      });
    mocks.separate.mockResolvedValueOnce({
      task_id: 'iso-1',
      status: 'ready',
      stems: { vocals: 'https://pub-3a179a8c0e6548aabadd91de1caee2cf.r2.dev/vocals/clean.wav' },
    });

    const stageRes = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'mode', value: 'self' },
        { name: 'name', value: 'My Own Voice' },
        { name: 'biometricConsent', value: 'true' },
        { name: 'file', filename: 'me.wav', mime: 'audio/wav', buffer: wav },
      ]),
    });
    expect(stageRes.statusCode).toBe(200);
    const staged = stageRes.json();
    expect(staged.verification.stage).toBe('challenge');
    expect(staged.challenge.phrase.split(' ')).toHaveLength(6);
    expect(mocks.separate).toHaveBeenCalledOnce();
    expect(mocks.separate).toHaveBeenCalledWith(
      expect.objectContaining({ model: '6stem', stem_type: 'lead', wait: true }),
      expect.anything(),
    );

    // Attempt 1: borderline -> receives sung-note retry prompt
    mocks.transcribeChallenge.mockResolvedValueOnce(staged.challenge.phrase);
    mocks.checkLiveness.mockResolvedValueOnce({
      active_sec: 5,
      spoof_score: 0.92,
      bona_fide: true,
      speaker_score: 0.42,
      raw_cosine: 0.42,
      band: 'borderline',
    });

    const retryRes = await app.inject({
      method: 'POST',
      url: `/api/voices/verify/${staged.verification.id}/live`,
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'file', filename: 'live1.wav', mime: 'audio/wav', buffer: makePcmWav() },
      ]),
    });
    expect(retryRes.statusCode).toBe(200);
    const retryBody = retryRes.json();
    expect(retryBody.band).toBe('borderline');
    expect(retryBody.remainingAttempts).toBe(2);
    expect(retryBody.challenge.instruction).toMatch(/Sing or hum/i);

    // Attempt 2: pass -> promotes voice to voices table with origin='self'
    mocks.transcribeChallenge.mockResolvedValueOnce(retryBody.challenge.phrase);
    mocks.checkLiveness.mockResolvedValueOnce({
      active_sec: 5.5,
      spoof_score: 0.95,
      bona_fide: true,
      speaker_score: 0.81,
      raw_cosine: 0.81,
      band: 'pass',
    });

    const passRes = await app.inject({
      method: 'POST',
      url: `/api/voices/verify/${staged.verification.id}/live`,
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'file', filename: 'live2.wav', mime: 'audio/wav', buffer: makePcmWav() },
      ]),
    });
    expect(passRes.statusCode).toBe(201);
    const passBody = passRes.json();
    expect(passBody.band).toBe('pass');
    expect(passBody.voice.origin).toBe('self');
    expect(passBody.voice.status).toBe('saved');
    expect(passBody.voice.verification_id).toBe(staged.verification.id);
    expect(kv.has(`verify:challenge:${staged.verification.id}`)).toBe(false);
    expect(kv.has(`verify:ref:${staged.verification.id}`)).toBe(false);

    // Attach an HSVC adapter and verify DELETE /api/voices/:id hard-purges R2 vocal + HSVC bundle + voice row
    const voiceRow = (await getVoiceById(passBody.voice.id))!;
    const adapter = await createVoiceAdapter({
      id: 'va-self-1',
      training_group: voiceRow.training_group,
      model: 'hsvc-48k',
      checkpoint_fingerprint: 'a'.repeat(64),
      settings: {},
      settings_digest: 'b'.repeat(64),
      task_id: 'voice-train-1',
      status: 'ready',
      artifact_url: getR2Url('loras', 'voices/va-self-1/model.pth'),
      artifact_digest: 'c'.repeat(64),
      index_key: 'voices/va-self-1/model.index',
    });
    const delRes = await app.inject({
      method: 'DELETE',
      url: `/api/voices/${passBody.voice.id}`,
      headers: { 'x-session-user-address': creator },
    });
    expect(delRes.statusCode).toBe(200);
    expect(delRes.json()).toMatchObject({ ok: true, id: passBody.voice.id });
    expect(await getVoiceById(passBody.voice.id)).toBeNull();
    expect(r2Mocks.deleted).toContain(`loras:voices/${adapter.id}/model.pth`);
    expect(r2Mocks.deleted).toContain(`loras:voices/${adapter.id}/model.index`);
    expect(r2Mocks.deleted).toContain(`loras:voices/${adapter.id}/manifest.json`);
    const revs = await listRevocationsByVoice(passBody.voice.id);
    expect(revs[0]?.status).toBe('purged');
    expect(revs[0]?.reason).toBe('self');
  });

  it('completes Flow 2 + Flow 3 wallet-signed attestation and supports C2PA-traced POST /api/takedown', async () => {
    const wav = makePcmWav();
    const scan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: createHash('sha256').update(wav).digest('hex'),
      status: 'ready',
      risk: 'clear',
      score: 0,
      matches: [],
    });
    mocks.startSampleScan.mockResolvedValueOnce({ scan, cached: false });
    mocks.embedAudio.mockResolvedValueOnce({
      active_sec: 10,
      total_sec: 12,
      needs_isolation: false,
      encoder: 'redimnet2-clean',
      embeddings: [unitVec(77)],
    });

    const stageRes = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'mode', value: 'other' },
        { name: 'name', value: 'Friend Vocal' },
        { name: 'biometricConsent', value: 'true' },
        { name: 'file', filename: 'friend.wav', mime: 'audio/wav', buffer: wav },
      ]),
    });
    expect(stageRes.statusCode).toBe(200);
    const staged = stageRes.json();
    expect(staged.verification.stage).toBe('attesting');
    expect(staged.attestation.message).toContain(staged.verification.id);
    expect(staged.attestation.clauses.length).toBeGreaterThanOrEqual(2);

    // Tampered message rejected before signature acceptance
    const tamperedRes = await app.inject({
      method: 'POST',
      url: `/api/voices/verify/${staged.verification.id}/attest`,
      headers: { 'x-session-user-address': creator },
      payload: {
        address: testAccount.address,
        message: 'Tampered message',
        signature: await testAccount.signMessage({ message: 'Tampered message' }),
      },
    });
    expect(tamperedRes.statusCode).toBe(400);

    // Real EVM wallet signature over canonical attestation message succeeds
    const signature = await testAccount.signMessage({ message: staged.attestation.message });
    const attestRes = await app.inject({
      method: 'POST',
      url: `/api/voices/verify/${staged.verification.id}/attest`,
      headers: { 'x-session-user-address': creator },
      payload: {
        address: testAccount.address,
        message: staged.attestation.message,
        signature,
      },
    });
    expect(attestRes.statusCode).toBe(201);
    const attested = attestRes.json();
    expect(attested.voice.origin).toBe('other');
    expect(attested.voice.attestation_id).toBe(attested.attestationId);

    const attRow = await getAttestationById(attested.attestationId);
    expect(attRow?.voice_id).toBe(attested.voice.id);
    expect(attRow?.signer_address).toBe(creator);
    expect(mocks.requestTimestampToken).toHaveBeenCalledTimes(1);
    expect(attRow?.tsa_token).toBeInstanceOf(Buffer);
    expect(attRow?.tsa_token?.equals(Buffer.from([0x30, 0x05, 0x30, 0x03, 0x02, 0x01, 0x00]))).toBe(true);

    // Replay of consumed single-use attestation nonce is rejected
    const replayRes = await app.inject({
      method: 'POST',
      url: `/api/voices/verify/${staged.verification.id}/attest`,
      headers: { 'x-session-user-address': creator },
      payload: {
        address: testAccount.address,
        message: staged.attestation.message,
        signature,
      },
    });
    expect(replayRes.statusCode).toBe(409);

    // Now simulate a C2PA-signed generated song referencing this voice and run POST /api/takedown!
    const chain = await generateSelfSignedChain();
    configureProvenance(chain);
    try {
      const signedSong = await signAudioProvenance(
        makePcmWav(16000, 0.5),
        'audio/wav',
        {
          songId: 'sng-reported',
          voiceId: attested.voice.id,
          origin: 'other',
          attestationId: attested.attestationId,
          watermarkCode: deriveWatermarkCode(attested.voice.id),
        },
        chain,
      );

      const reporterAddr = `0x${'b'.repeat(40)}`;
      const takedownRes = await app.inject({
        method: 'POST',
        url: '/api/takedown',
        headers: {
          'content-type': `multipart/form-data; boundary=${boundary}`,
          'x-session-user-address': reporterAddr,
        },
        payload: buildMultipart(boundary, [
          { name: 'reason', value: 'dsa' },
          { name: 'statement', value: 'Unauthorized voice clone reported by voice owner.' },
          { name: 'file', filename: 'reported.wav', mime: 'audio/wav', buffer: signedSong.buffer },
        ]),
      });
      expect(takedownRes.statusCode).toBe(200);
      expect(takedownRes.json()).toMatchObject({
        ok: true,
        voiceId: attested.voice.id,
        attestationId: attested.attestationId,
        tracedFrom: 'c2pa',
        status: 'purged',
      });
      // Voice purged, immutable forensic attestation row still preserved!
      expect(await getVoiceById(attested.voice.id)).toBeNull();
      expect(await getAttestationById(attested.attestationId)).not.toBeNull();
    } finally {
      configureProvenance(null);
    }
  });

  it('streams async Stage 0 completion over GET /api/voices/verify/:id/events', async () => {
    const wav = makePcmWav();
    const scan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: createHash('sha256').update(wav).digest('hex'),
      status: 'processing',
      matches: [],
    });
    mocks.startSampleScan.mockResolvedValueOnce({ scan, cached: false });

    const stageRes = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'mode', value: 'self' },
        { name: 'biometricConsent', value: 'true' },
        { name: 'file', filename: 'async.wav', mime: 'audio/wav', buffer: wav },
      ]),
    });
    expect(stageRes.statusCode).toBe(202);
    const id = stageRes.json().verification.id;
    expect((await getVerification(id))?.stage).toBe('scanning');

    const readyScan = { ...scan, status: 'ready' as const, risk: 'clear' as const, score: 0 };
    mocks.getSampleScanStatus.mockResolvedValueOnce(readyScan);
    mocks.embedAudio.mockResolvedValueOnce({
      active_sec: 9,
      total_sec: 10,
      needs_isolation: false,
      encoder: 'redimnet2-clean',
      embeddings: [unitVec(33)],
    });

    const eventsRes = await app.inject({
      method: 'GET',
      url: `/api/voices/verify/${id}/events`,
      headers: { 'x-session-user-address': creator },
    });
    expect(eventsRes.statusCode).toBe(200);
    expect(eventsRes.headers['content-type']).toContain('application/x-ndjson');
    const events = eventsRes.body
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line));
    expect(events.at(-1)).toMatchObject({
      type: 'challenge',
      verification: { id, stage: 'challenge' },
      challenge: { phrase: expect.any(String) },
    });
  });

  it('blocks Flow 2 mode=other when pgvector artist matcher flags a protected opt-out artist', async () => {
    await enrollArtistOptOut({
      name: 'Opted-Out Star',
      embeddings: [unitVec(91), unitVec(91, 92, 0.08)],
      source: 'optout',
    });

    const wav = makePcmWav();
    const scan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: createHash('sha256').update(wav).digest('hex'),
      status: 'ready',
      risk: 'clear',
      score: 0,
      matches: [],
    });
    mocks.startSampleScan.mockResolvedValueOnce({ scan, cached: false });
    mocks.embedAudio.mockResolvedValueOnce({
      active_sec: 10,
      total_sec: 12,
      needs_isolation: false,
      encoder: 'redimnet2-clean',
      embeddings: [unitVec(91, 93, 0.05), unitVec(91, 94, 0.05)],
    });

    const res = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'mode', value: 'other' },
        { name: 'name', value: 'Celebrity Lookalike' },
        { name: 'biometricConsent', value: 'true' },
        { name: 'file', filename: 'celeb.wav', mime: 'audio/wav', buffer: wav },
      ]),
    });
    expect(res.statusCode).toBe(422);
    expect(res.json().verification.stage).toBe('blocked');
    expect(res.json().verification.artist_band).toBe('blocked');
    expect(r2Mocks.deleted.some((k) => k.startsWith('versions:staging/voices/'))).toBe(true);
  });

  it('S2: rejects extra voice clips with caution scan at intake (422) and blocks promotion while extra clip scan is pending (409) or caution (422)', async () => {
    const primaryWav = makePcmWav(16000, 1.0);
    const extraWav = makePcmWav(16000, 1.1);

    // 1. Extra clip returning `caution` at intake is immediately rejected with 422 and purges staged primary
    const cautionScan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: createHash('sha256').update(extraWav).digest('hex'),
      status: 'ready',
      risk: 'caution',
      score: 62,
      matches: [],
    });
    mocks.startSampleScan.mockResolvedValueOnce({ scan: cautionScan, cached: false });

    const cautionRes = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'mode', value: 'other' },
        { name: 'name', value: 'Caution Multi Clip' },
        { name: 'biometricConsent', value: 'true' },
        { name: 'file', filename: 'primary.wav', mime: 'audio/wav', buffer: primaryWav },
        { name: 'file', filename: 'extra.wav', mime: 'audio/wav', buffer: extraWav },
      ]),
    });
    expect(cautionRes.statusCode).toBe(422);
    expect(r2Mocks.deleted.some((k) => k.startsWith('versions:staging/voices/'))).toBe(true);

    // 2. Extra clip returning `pending` at intake MUST block promotion (409) during attestation until cleared,
    //    and MUST reject + purge (422) if it later resolves to `caution`!
    const extraPendingWav = makePcmWav(16000, 1.3);
    const pendingExtraScan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: createHash('sha256').update(extraPendingWav).digest('hex'),
      status: 'pending',
      risk: null,
      score: null,
      matches: [],
    });
    const clearPrimaryScan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: createHash('sha256').update(primaryWav).digest('hex'),
      status: 'ready',
      risk: 'clear',
      score: 0,
      matches: [],
    });
    mocks.startSampleScan
      .mockResolvedValueOnce({ scan: pendingExtraScan, cached: false })
      .mockResolvedValueOnce({ scan: clearPrimaryScan, cached: false });
    const sameSpeakerEmbed = {
      active_sec: 10,
      total_sec: 12,
      needs_isolation: false,
      encoder: 'redimnet2-clean',
      embeddings: [unitVec(77)],
    };
    mocks.embedAudio
      .mockResolvedValueOnce(sameSpeakerEmbed)
      .mockResolvedValueOnce(sameSpeakerEmbed);

    const stageRes = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'mode', value: 'other' },
        { name: 'name', value: 'Pending Extra Clip' },
        { name: 'biometricConsent', value: 'true' },
        { name: 'file', filename: 'primary.wav', mime: 'audio/wav', buffer: primaryWav },
        { name: 'file', filename: 'extra-pending.wav', mime: 'audio/wav', buffer: extraPendingWav },
      ]),
    });
    expect(stageRes.statusCode).toBe(200);
    const staged = stageRes.json();
    const signature = await testAccount.signMessage({ message: staged.attestation.message });

    // While extra clip scan is still pending -> 409 (fail closed, NOT promoted!)
    mocks.getSampleScanStatus.mockResolvedValueOnce(pendingExtraScan);
    mocks.reconcileSampleScan.mockResolvedValueOnce(pendingExtraScan);
    const pendingAttest = await app.inject({
      method: 'POST',
      url: `/api/voices/verify/${staged.verification.id}/attest`,
      headers: { 'x-session-user-address': creator },
      payload: { address: testAccount.address, message: staged.attestation.message, signature },
    });
    expect(pendingAttest.statusCode).toBe(409);

    // When extra clip scan resolves to caution -> 422 and purges staged extra clip
    mocks.getSampleScanStatus.mockResolvedValueOnce({ ...pendingExtraScan, status: 'ready', risk: 'caution', score: 65 });
    const cautionAttest = await app.inject({
      method: 'POST',
      url: `/api/voices/verify/${staged.verification.id}/attest`,
      headers: { 'x-session-user-address': creator },
      payload: { address: testAccount.address, message: staged.attestation.message, signature },
    });
    expect(cautionAttest.statusCode).toBe(422);
    expect(kv.has(`verify:clips:${staged.verification.id}`)).toBe(false);
  });

  it('resolves POST /api/takedown via AudioSeal watermark detection when C2PA metadata is stripped', async () => {
    const wav = makePcmWav();
    const scan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: createHash('sha256').update(wav).digest('hex'),
      status: 'ready',
      risk: 'clear',
      score: 0,
      matches: [],
    });
    mocks.startSampleScan.mockResolvedValueOnce({ scan, cached: false });
    mocks.embedAudio.mockResolvedValueOnce({
      active_sec: 10,
      total_sec: 12,
      needs_isolation: false,
      encoder: 'redimnet2-clean',
      embeddings: [unitVec(60)],
    });

    const stageRes = await app.inject({
      method: 'POST',
      url: '/api/voices/verify',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': creator,
      },
      payload: buildMultipart(boundary, [
        { name: 'mode', value: 'other' },
        { name: 'name', value: 'Watermarked Voice' },
        { name: 'biometricConsent', value: 'true' },
        { name: 'file', filename: 'wm.wav', mime: 'audio/wav', buffer: wav },
      ]),
    });
    const staged = stageRes.json();
    const sig = await testAccount.signMessage({ message: staged.attestation.message });
    const attestRes = await app.inject({
      method: 'POST',
      url: `/api/voices/verify/${staged.verification.id}/attest`,
      headers: { 'x-session-user-address': creator },
      payload: { address: testAccount.address, message: staged.attestation.message, signature: sig },
    });
    expect(attestRes.statusCode).toBe(201);
    const voiceId = attestRes.json().voice.id as string;
    const wmCode = deriveWatermarkCode(voiceId);

    vi.stubEnv('VERIFY_API_URL', 'http://verify.internal:8003');
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            detected: true,
            probability: 0.99,
            bits: Array.from({ length: 16 }, (_, i) => (wmCode >> (15 - i)) & 1),
            code: wmCode,
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
      ),
    );

    const takedownRes = await app.inject({
      method: 'POST',
      url: '/api/takedown',
      headers: {
        'content-type': `multipart/form-data; boundary=${boundary}`,
        'x-session-user-address': `0x${'c'.repeat(40)}`,
      },
      payload: buildMultipart(boundary, [
        { name: 'reason', value: 'gdpr' },
        { name: 'statement', value: 'Stripped C2PA audio reported for unauthorized voice cloning.' },
        { name: 'file', filename: 'stripped.wav', mime: 'audio/wav', buffer: makePcmWav() },
      ]),
    });
    expect(takedownRes.statusCode).toBe(200);
    expect(takedownRes.json()).toMatchObject({
      ok: true,
      voiceId,
      tracedFrom: 'watermark',
      status: 'purged',
    });
    expect(await getVoiceById(voiceId)).toBeNull();
  });

  it('disambiguates colliding watermark codes with bounded concurrency (4) and zero-fills every candidate buffer', async () => {
    const sharedCode = 0xa777;
    const candidateIds = ['voi-wm-0', 'voi-wm-1', 'voi-wm-2', 'voi-wm-3', 'voi-wm-4', 'voi-wm-5'];
    const winnerId = 'voi-wm-4';
    const failId = 'voi-wm-2';

    for (let i = 0; i < candidateIds.length; i++) {
      const id = candidateIds[i];
      const h = createHash('sha256').update(id).digest('hex');
      await createVoice({
        id,
        creator: `0x${String(i + 1).repeat(40)}`,
        name: `Colliding Voice ${i}`,
        sample_url: getR2Url('versions', `vocals/${id}.wav`),
        hash: h,
        canonical_id: null,
        training_group: `vg-${h}`,
        origin: 'other',
        verification_id: null,
        attestation_id: null,
        watermark_code: sharedCode,
        status: 'saved',
        metadata: {},
        error: null,
      });
    }

    const returnedBuffers: Buffer[] = [];
    const readAudioMock = vi.mocked(readAudio);
    const prevReadImpl = readAudioMock.getMockImplementation();
    readAudioMock.mockImplementation(async () => {
      const buf = makePcmWav(16000, 1);
      returnedBuffers.push(buf);
      return { buffer: buf, contentType: 'audio/wav' };
    });

    let inFlight = 0;
    let maxInFlight = 0;
    const embeddedNames: string[] = [];
    vi.stubEnv('VERIFY_API_URL', 'http://verify.internal:8003');
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string | URL, init?: RequestInit) => {
        const path = String(url);
        if (path.endsWith('/watermark/detect')) {
          return new Response(
            JSON.stringify({
              detected: true,
              probability: 0.99,
              bits: Array.from({ length: 16 }, (_, i) => (sharedCode >> (15 - i)) & 1),
              code: sharedCode,
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          );
        }
        if (path.endsWith('/embed')) {
          const form = init?.body as FormData;
          const file = form.get('file') as File;
          const name = file?.name ?? '';
          if (name === 'stripped.wav') {
            return new Response(
              JSON.stringify({
                active_sec: 1,
                total_sec: 1,
                needs_isolation: false,
                encoder: 'redimnet2-clean',
                embeddings: [unitVec(90)],
              }),
              { status: 200, headers: { 'content-type': 'application/json' } },
            );
          }
          embeddedNames.push(name);
          inFlight += 1;
          maxInFlight = Math.max(maxInFlight, inFlight);
          await new Promise((resolve) => setTimeout(resolve, 25));
          inFlight -= 1;
          if (name === `${failId}.wav`) {
            return new Response('boom', { status: 500 });
          }
          const hot = name === `${winnerId}.wav` ? 90 : 10 + candidateIds.findIndex((id) => `${id}.wav` === name);
          return new Response(
            JSON.stringify({
              active_sec: 1,
              total_sec: 1,
              needs_isolation: false,
              encoder: 'redimnet2-clean',
              embeddings: [unitVec(hot)],
            }),
            { status: 200, headers: { 'content-type': 'application/json' } },
          );
        }
        return new Response('not found', { status: 404 });
      }),
    );

    try {
      const takedownRes = await app.inject({
        method: 'POST',
        url: '/api/takedown',
        headers: {
          'content-type': `multipart/form-data; boundary=${boundary}`,
          'x-session-user-address': `0x${'d'.repeat(40)}`,
        },
        payload: buildMultipart(boundary, [
          { name: 'reason', value: 'gdpr' },
          { name: 'statement', value: 'Colliding watermark audio reported for unauthorized voice cloning.' },
          { name: 'file', filename: 'stripped.wav', mime: 'audio/wav', buffer: makePcmWav() },
        ]),
      });
      expect(takedownRes.statusCode).toBe(200);
      expect(takedownRes.json()).toMatchObject({
        ok: true,
        voiceId: winnerId,
        tracedFrom: 'watermark',
        status: 'purged',
      });
      expect(embeddedNames).toHaveLength(candidateIds.length);
      expect(maxInFlight).toBeGreaterThan(1);
      expect(maxInFlight).toBeLessThanOrEqual(4);
      expect(returnedBuffers).toHaveLength(candidateIds.length);
      for (const buf of returnedBuffers) {
        expect(buf.every((b) => b === 0)).toBe(true);
      }
      expect(await getVoiceById(winnerId)).toBeNull();
      expect(await getVoiceById('voi-wm-0')).not.toBeNull();
    } finally {
      if (prevReadImpl) readAudioMock.mockImplementation(prevReadImpl);
    }
  });

  it('exposes Root PEM via getRootCertPem only when configured and parses seed CLI flags strictly', async () => {
    expect(getRootCertPem('/nonexistent/dir')).toBeNull();
    const chain = await generateSelfSignedChain();
    configureProvenance(chain);
    expect(getRootCertPem()?.toString('utf8')).toContain('BEGIN CERTIFICATE');

    expect(parseSeedArgs(['--cohort', '/tmp/cohort.json', '--kind', 'speech'])).toMatchObject({
      cohort: '/tmp/cohort.json',
      kind: 'speech',
      confirmOptIn: false,
    });
    expect(parseSeedArgs(['--roster', '/tmp/roster.json', '--source', 'catalog', '--confirm-opt-in'])).toMatchObject({
      roster: '/tmp/roster.json',
      source: 'catalog',
      confirmOptIn: true,
    });
    expect(() => parseSeedArgs(['--kind', 'invalid'])).toThrow();
  });
});

describe('Flow 4 provenance & resolveVoice hardening', () => {
  it('rejects starter songs, remixes, instrumental songs, and revoked/unverified voices', async () => {
    const rows = new Map<string, any>();
    const svc = new VoiceService({
      store: {
        getVoiceById: vi.fn(async (id: string) => rows.get(id) ?? null),
        getCanonicalVoice: vi.fn(async (id: string) => rows.get(id) ?? null),
        findVoiceBySource: vi.fn(async () => null),
        createVoiceFromSource: vi.fn(async (v: any) => {
          rows.set(v.id, v);
          return v;
        }),
        listAdaptersByGroup: vi.fn(async () => []),
      } as any,
      getSong: vi
        .fn()
        .mockResolvedValueOnce({
          id: 'sng-starter',
          title: 'Starter',
          creator,
          origin: 'starter',
          is_remix: false,
          source: null,
          url: getR2Url('songs', 'generated/starter/1.wav'),
        })
        .mockResolvedValueOnce({
          id: 'sng-remix',
          title: 'Remix',
          creator,
          origin: 'remix',
          is_remix: true,
          source: 'sng-parent',
          url: getR2Url('songs', 'generated/remix/1.wav'),
        })
        .mockResolvedValueOnce({
          id: 'sng-inst',
          title: 'Instrumental',
          creator,
          origin: 'generated',
          is_remix: false,
          source: null,
          url: getR2Url('songs', 'generated/inst/1.wav'),
        }),
      listTakes: vi.fn(async () => [
        {
          id: 'take-inst',
          song_id: 'sng-inst',
          task: 'text2music',
          model: 'acestep-v15-xl-turbo',
          url: getR2Url('songs', 'generated/inst/1.wav'),
          is_active: true,
          provenance: {
            taskId: 'gen-inst',
            parameters: { submitted: { instrumental: true }, lyricsStatus: 'instrumental' },
          },
        } as any,
      ]),
      getActiveRevocation: vi.fn(async (id: string) =>
        id === 'voi-revoked' ? ({ id: 'rev-1', voice_id: id, status: 'purged' } as any) : null,
      ),
      lock: vi.fn(async (_: string, run: any) => run(Object.assign(async () => { }, { save: async () => { } }))),
      publish: vi.fn(async () => { }),
    });

    await expect(svc.cloneVoiceFromSong({ songId: 'sng-starter', creator })).rejects.toMatchObject({
      statusCode: 403,
    });
    await expect(svc.cloneVoiceFromSong({ songId: 'sng-remix', creator })).rejects.toMatchObject({
      statusCode: 403,
    });
    await expect(svc.cloneVoiceFromSong({ songId: 'sng-inst', creator })).rejects.toMatchObject({
      statusCode: 400,
    });

    rows.set('voi-unverified', {
      id: 'voi-unverified',
      creator,
      origin: 'self',
      verification_id: null,
      attestation_id: null,
      status: 'saved',
      sample_url: getR2Url('versions', 'uploads/voi-unverified.wav'),
      training_group: 'vg-1',
      metadata: { source: 'upload' },
    });
    rows.set('voi-revoked', {
      id: 'voi-revoked',
      creator,
      origin: 'self',
      verification_id: 'ver-1',
      attestation_id: null,
      status: 'saved',
      sample_url: getR2Url('versions', 'uploads/voi-revoked.wav'),
      training_group: 'vg-2',
      metadata: { source: 'upload' },
    });
    rows.set('voi-errored', {
      id: 'voi-errored',
      creator,
      origin: 'song',
      status: 'error',
      sample_url: getR2Url('versions', 'vocals/voi-errored.wav'),
      training_group: 'vg-3',
      metadata: { source: 'song' },
    });

    await expect(
      svc.resolveVoice('voi-unverified', 'acestep-v15-xl-turbo', 'instant', 0.7, creator),
    ).rejects.toMatchObject({ statusCode: 403 });
    await expect(
      svc.resolveVoice('voi-revoked', 'acestep-v15-xl-turbo', 'instant', 0.7, creator),
    ).rejects.toMatchObject({ statusCode: 403 });
    await expect(
      svc.resolveVoice('voi-errored', 'acestep-v15-xl-turbo', 'instant', 0.7, creator),
    ).rejects.toMatchObject({ statusCode: 409 });

    // Confirm revokeVoice works cleanly standalone too
    const rev = await revokeVoice('voi-standalone', 'gdpr', creator, 'User erasure request');
    expect(rev.status).toBe('purged');
  });

  it('writes attestations.voice_id === returned voice.id on duplicate voice promotion and preserves nonce/cleans up on insertAttestation failure', async () => {
    const boundary = 'rc-verify-dedup';
    const wav = makePcmWav();
    const sampleHash = createHash('sha256').update(wav).digest('hex');

    // Pre-existing canonical voice with identical (creator, sampleHash)
    const existingVoice = await createVoice({
      id: 'voi-existing-canonical',
      creator,
      name: 'Original Vocal',
      sample_url: getR2Url('versions', 'uploads/voi-existing-canonical.wav'),
      hash: sampleHash,
      canonical_id: null,
      training_group: `vg-${sampleHash}`,
      origin: 'self',
      verification_id: null,
      attestation_id: null,
      watermark_code: deriveWatermarkCode('voi-existing-canonical'),
      status: 'saved',
      metadata: { source: 'upload' },
      error: null,
    });

    const scan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: sampleHash,
      status: 'ready',
      risk: 'clear',
      score: 0,
      matches: [],
    });

    const dupApp = Fastify({ logger: false });
    attachTestSessionHook(dupApp);
    await dupApp.register(multipart, { limits: { fileSize: 25 * 1024 * 1024 } });
    await dupApp.register(
      createVerifyVoiceRoutes({
        startSampleScan: vi.fn(async () => ({ scan, cached: false })),
        embedAudio: vi.fn(async () => ({
          active_sec: 10,
          total_sec: 12,
          needs_isolation: false,
          encoder: 'redimnet2-clean',
          embeddings: [unitVec(71)],
        })),
      }),
      { prefix: '/api/voices' },
    );
    await dupApp.ready();

    try {
      const stageRes = await dupApp.inject({
        method: 'POST',
        url: '/api/voices/verify',
        headers: {
          'content-type': `multipart/form-data; boundary=${boundary}`,
          'x-session-user-address': creator,
        },
        payload: buildMultipart(boundary, [
          { name: 'mode', value: 'other' },
          { name: 'name', value: 'Duplicate Vocal' },
          { name: 'biometricConsent', value: 'true' },
          { name: 'file', filename: 'dup.wav', mime: 'audio/wav', buffer: wav },
        ]),
      });
      expect(stageRes.statusCode).toBe(200);
      const staged = stageRes.json();

      const signature = await testAccount.signMessage({ message: staged.attestation.message });
      const attestRes = await dupApp.inject({
        method: 'POST',
        url: `/api/voices/verify/${staged.verification.id}/attest`,
        headers: { 'x-session-user-address': creator },
        payload: {
          address: testAccount.address,
          message: staged.attestation.message,
          signature,
        },
      });
      expect(attestRes.statusCode).toBe(201);
      const body = attestRes.json();
      expect(body.voice.id).toBe(existingVoice.id);
      expect(body.voice.attestation_id).toBe(body.attestationId);

      const attRow = await getAttestationById(body.attestationId);
      expect(attRow?.voice_id).toBe(body.voice.id);
      expect(attRow?.voice_id).toBe(existingVoice.id);

      const persistedVoice = await getVoiceById(existingVoice.id);
      expect(persistedVoice?.attestation_id).toBe(body.attestationId);
      expect(kv.has(`verify:attest:${staged.verification.id}`)).toBe(false);
    } finally {
      await dupApp.close();
    }

    // Failure path on a brand-new voice: if insertAttestation fails, clean up new voice and retain nonce for retry
    const freshWav = makePcmWav(16000, 1.25);
    const freshHash = createHash('sha256').update(freshWav).digest('hex');
    const freshScan = await createScan({
      kind: 'voice',
      creator,
      audio_hash: freshHash,
      status: 'ready',
      risk: 'clear',
      score: 0,
      matches: [],
    });
    const failingInsert = vi.fn().mockRejectedValueOnce(new Error('attestation DB write failed'));

    const failApp = Fastify({ logger: false });
    attachTestSessionHook(failApp);
    await failApp.register(multipart, { limits: { fileSize: 25 * 1024 * 1024 } });
    await failApp.register(
      createVerifyVoiceRoutes({
        startSampleScan: vi.fn(async () => ({ scan: freshScan, cached: false })),
        embedAudio: vi.fn(async () => ({
          active_sec: 10,
          total_sec: 12,
          needs_isolation: false,
          encoder: 'redimnet2-clean',
          embeddings: [unitVec(72)],
        })),
        insertAttestation: failingInsert,
      }),
      { prefix: '/api/voices' },
    );
    await failApp.ready();

    try {
      const stageRes = await failApp.inject({
        method: 'POST',
        url: '/api/voices/verify',
        headers: {
          'content-type': `multipart/form-data; boundary=${boundary}`,
          'x-session-user-address': creator,
        },
        payload: buildMultipart(boundary, [
          { name: 'mode', value: 'other' },
          { name: 'name', value: 'Rollback Vocal' },
          { name: 'biometricConsent', value: 'true' },
          { name: 'file', filename: 'rollback.wav', mime: 'audio/wav', buffer: freshWav },
        ]),
      });
      expect(stageRes.statusCode).toBe(200);
      const staged = stageRes.json();

      const signature = await testAccount.signMessage({ message: staged.attestation.message });
      const failedAttest = await failApp.inject({
        method: 'POST',
        url: `/api/voices/verify/${staged.verification.id}/attest`,
        headers: { 'x-session-user-address': creator },
        payload: {
          address: testAccount.address,
          message: staged.attestation.message,
          signature,
        },
      });
      expect(failedAttest.statusCode).toBe(500);
      expect(kv.has(`verify:attest:${staged.verification.id}`)).toBe(true);
      const voicesAfterFailure = await listVoicesByCreator(creator);
      expect(voicesAfterFailure.map((v) => v.id)).toEqual([existingVoice.id]);
    } finally {
      await failApp.close();
    }
  });

  it('returns 409 with expired verification on POST /verify/:id/live and emits type=status on GET /verify/:id/events', async () => {
    const boundary = 'rc-verify-expired';
    const wav = makePcmWav();
    const sampleHash = createHash('sha256').update(wav).digest('hex');

    const expiredVer = await createVerification({
      id: 'ver-expired-live',
      creator,
      name: 'Expired Self Voice',
      mode: 'self',
      stage: 'challenge',
      staging_url: getR2Url('versions', 'staging/voices/ver-expired-live.wav'),
      sample_hash: sampleHash,
      biometric_consent_at: new Date(),
      expires_at: new Date(Date.now() - 10_000),
    });

    const expApp = Fastify({ logger: false });
    attachTestSessionHook(expApp);
    await expApp.register(multipart, { limits: { fileSize: 25 * 1024 * 1024 } });
    await expApp.register(createVerifyVoiceRoutes(), { prefix: '/api/voices' });
    await expApp.ready();

    try {
      const liveRes = await expApp.inject({
        method: 'POST',
        url: `/api/voices/verify/${expiredVer.id}/live`,
        headers: {
          'content-type': `multipart/form-data; boundary=${boundary}`,
          'x-session-user-address': creator,
        },
        payload: buildMultipart(boundary, [
          { name: 'file', filename: 'live.wav', mime: 'audio/wav', buffer: wav },
        ]),
      });
      expect(liveRes.statusCode).toBe(409);
      const liveBody = liveRes.json();
      expect(liveBody.error).toMatch(/expired/i);
      expect(liveBody.verification).toMatchObject({
        id: expiredVer.id,
        stage: 'expired',
      });

      const eventsRes = await expApp.inject({
        method: 'GET',
        url: `/api/voices/verify/${expiredVer.id}/events`,
        headers: { 'x-session-user-address': creator },
      });
      expect(eventsRes.statusCode).toBe(200);
      const events = eventsRes.body
        .trim()
        .split('\n')
        .map((line) => JSON.parse(line));
      expect(events.at(-1)).toMatchObject({
        type: 'status',
        verification: { id: expiredVer.id, stage: 'expired' },
      });
      expect(events.at(-1).type).not.toBe('blocked');
    } finally {
      await expApp.close();
    }
  });

  it('serializes accurate voice_eligible across GET /api/songs and GET /api/songs/:id for vocal, instrumental, starter, and remix songs', async () => {
    const vocalUrl = getR2Url('songs', 'generated/vocal/1.wav');
    const instUrl = getR2Url('songs', 'generated/inst/1.wav');
    const starterUrl = getR2Url('songs', 'generated/starter/1.wav');
    const remixUrl = getR2Url('songs', 'generated/remix/1.wav');

    const vocalSong = await createSong({
      id: 'sng-vocal-elig',
      title: 'Vocal Generated',
      origin: 'generated',
      is_remix: false,
      source: null,
      creator,
      url: vocalUrl,
      duration: 60,
    });
    await finalizeSong(
      vocalSong.id,
      [{ ...vocalSong, url: vocalUrl, duration: 60 }],
      {
        id: 'stm-master-vocal-elig',
        song_id: vocalSong.id,
        name: 'master',
        url: vocalUrl,
        volume: 1,
        pan: 0,
        is_muted: false,
        is_solo: false,
      },
      [
        {
          id: 'take-vocal-elig-1',
          song_id: vocalSong.id,
          stem_id: 'stm-master-vocal-elig',
          take_number: 1,
          model: 'acestep-v15-xl-turbo',
          task: 'text2music',
          url: vocalUrl,
          is_active: true,
          provenance: {
            taskId: 'gen-vocal-elig',
            sourceUrl: vocalUrl,
            sourceTakeId: null,
            sourceDuration: 60,
            target: 'master',
            targetStemId: 'stm-master-vocal-elig',
            region: null,
            outputDuration: 60,
            parameters: { submitted: { instrumental: false }, resolved: {} },
          },
        },
      ],
    );

    const instSong = await createSong({
      id: 'sng-inst-elig',
      title: 'Instrumental Generated',
      origin: 'generated',
      is_remix: false,
      source: null,
      creator,
      url: instUrl,
      duration: 60,
    });
    await finalizeSong(
      instSong.id,
      [{ ...instSong, url: instUrl, duration: 60 }],
      {
        id: 'stm-master-inst-elig',
        song_id: instSong.id,
        name: 'master',
        url: instUrl,
        volume: 1,
        pan: 0,
        is_muted: false,
        is_solo: false,
      },
      [
        {
          id: 'take-inst-elig-1',
          song_id: instSong.id,
          stem_id: 'stm-master-inst-elig',
          take_number: 1,
          model: 'acestep-v15-xl-sft',
          task: 'text2music',
          url: instUrl,
          is_active: true,
          provenance: {
            taskId: 'gen-inst-elig',
            sourceUrl: instUrl,
            sourceTakeId: null,
            sourceDuration: 60,
            target: 'master',
            targetStemId: 'stm-master-inst-elig',
            region: null,
            outputDuration: 60,
            parameters: {
              submitted: { instrumental: true },
              resolved: {},
              lyricsStatus: 'instrumental',
            },
          },
        },
      ],
    );

    const starterSong = await createSong({
      id: 'sng-starter-elig',
      title: 'Starter Track',
      origin: 'starter',
      is_remix: false,
      source: null,
      creator,
      url: starterUrl,
      duration: 60,
    });

    const remixSong = await createSong({
      id: 'sng-remix-elig',
      title: 'Remix Track',
      origin: 'remix',
      is_remix: true,
      source: vocalSong.id,
      creator,
      url: remixUrl,
      duration: 60,
    });

    const songsApp = Fastify({ logger: false });
    attachTestSessionHook(songsApp);
    await songsApp.register(songRoutes, { prefix: '/api' });
    await songsApp.ready();

    try {
      const listRes = await songsApp.inject({
        method: 'GET',
        url: `/api/songs?creator=${creator}`,
        headers: { 'x-session-user-address': creator },
      });
      expect(listRes.statusCode).toBe(200);
      const list = listRes.json() as Array<{ id: string; voice_eligible: boolean }>;
      const byId = new Map(list.map((s) => [s.id, s.voice_eligible]));
      expect(byId.get(vocalSong.id)).toBe(true);
      expect(byId.get(instSong.id)).toBe(false);
      expect(byId.get(starterSong.id)).toBe(false);
      expect(byId.get(remixSong.id)).toBe(false);

      for (const [id, expected] of [
        [vocalSong.id, true],
        [instSong.id, false],
        [starterSong.id, false],
        [remixSong.id, false],
      ] as const) {
        const detailRes = await songsApp.inject({
          method: 'GET',
          url: `/api/songs/${id}`,
          headers: { 'x-session-user-address': creator },
        });
        expect(detailRes.statusCode).toBe(200);
        expect(detailRes.json().song.voice_eligible).toBe(expected);
      }
    } finally {
      await songsApp.close();
    }
  });
});
