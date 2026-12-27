import { generateKeyPairSync, sign as cryptoSign } from 'node:crypto';
import multipart from '@fastify/multipart';
import Fastify from 'fastify';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { privateKeyToAccount } from 'viem/accounts';
import { PGlite } from '@electric-sql/pglite';

const state = vi.hoisted(() => ({
  userSql: vi.fn(),
  songSql: vi.fn(),
  resolveCreditAddresses: vi.fn(),
  uploadToR2: vi.fn(),
}));

vi.mock('../../databases/client.js', () => ({
  userSql: state.userSql,
  songSql: state.songSql,
}));
vi.mock('../../credits/identity.js', () => ({
  resolveCreditAddresses: state.resolveCreditAddresses,
}));
vi.mock('../../storage/r2.js', () => ({
  uploadToR2: state.uploadToR2,
}));

import { setChallengeStore } from '../../auth/challenge.js';
import { authRouter } from '../../auth/router.js';
import { resolveEmbeddedWalletToken } from '../../auth/session.js';
import { blogRouter } from '../../blog/router.js';
import {
  cleanTags,
  createPost,
  deletePost,
  getAdminPost,
  getAuthorArchive,
  getPublishedPost,
  listAdminPosts,
  listPublishedPosts,
  updatePost,
  validateCategory,
  validateScheduledAt,
  validateSlug,
  validateVideo,
} from '../../blog/store.js';

const BASE58_ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
function encodeBase58(bytes: Uint8Array): string {
  let num = 0n;
  for (const b of bytes) num = (num << 8n) | BigInt(b);
  let out = '';
  while (num > 0n) {
    out = BASE58_ALPHABET[Number(num % 58n)] + out;
    num /= 58n;
  }
  for (const b of bytes) {
    if (b === 0) out = '1' + out;
    else break;
  }
  return out;
}

const TEST_EVM_PK = '0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d' as const;
const evmAccount = privateKeyToAccount(TEST_EVM_PK);
const evmAddr = evmAccount.address.toLowerCase();

function makePairRow(overrides: Record<string, unknown> = {}) {
  return {
    evm_address: evmAddr,
    svm_address: null,
    nickname: 'jabyl',
    avatar: 'https://cdn.rawchunks.space/covers/avatar.png',
    bio: 'Reality - is yet to be invented.',
    banner: null,
    socials: [],
    guides_seen: [],
    is_admin: true,
    is_writer: false,
    ...overrides,
  };
}

function makePostRow(overrides: Record<string, unknown> = {}) {
  return {
    id: 'pst-1',
    slug: 'multitrack-stem-loops',
    title: 'Multitrack Stem Loops',
    description: 'How to split and edit stems.',
    tldr: 'Split stems cleanly.',
    body: '## Mixing\n\nSeparate drums and vocals.',
    cover: null,
    cover_alt: null,
    tags: ['Stems', 'Production'],
    featured: true,
    track: null,
    faqs: [],
    canonical: null,
    category: 'devlog',
    scheduled_at: null,
    video: null,
    status: 'published',
    author_address: evmAddr,
    author_evm: evmAddr,
    author_svm: null,
    author_nickname: 'jabyl',
    author_avatar: null,
    author_bio: 'Reality - is yet to be invented.',
    author_banner: null,
    author_socials: [],
    published_at: '2026-11-29T10:00:00.000Z',
    updated_at: '2026-11-29T10:00:00.000Z',
    created_at: '2026-11-29T10:00:00.000Z',
    ...overrides,
  };
}

beforeEach(() => {
  const challenges = new Map<string, string>();
  setChallengeStore({
    store: async (nonce, address) => {
      challenges.set(nonce, address);
    },
    consume: async (nonce, expectedAddress) => {
      const stored = challenges.get(nonce);
      challenges.delete(nonce);
      if (!stored || stored !== expectedAddress) {
        throw Object.assign(new Error('Challenge expired or already used'), { statusCode: 401 });
      }
    },
  });
  process.env.THIRDWEB_WEBHOOK_SECRET = 'test-signing-secret-for-blog-sessions';
  process.env.THIRDWEB_CLIENT_ID = 'test-thirdweb-client-id';
  state.userSql.mockReset().mockResolvedValue([]);
  state.songSql.mockReset().mockResolvedValue([]);
  state.resolveCreditAddresses.mockReset();
  state.uploadToR2.mockReset();
});

afterEach(() => {
  setChallengeStore(null);
  vi.unstubAllGlobals();
});

describe('blog slug and tag helpers', () => {
  it('validates and normalizes slugs while blocking reserved routes', () => {
    expect(validateSlug('  Hello World 2026! ')).toBe('hello-world-2026');
    expect(() => validateSlug('admin')).toThrow('reserved');
    expect(() => validateSlug('topic')).toThrow('reserved');
    expect(() => validateSlug('author')).toThrow('reserved');
    expect(() => validateSlug('a')).toThrow('at least 2');
  });

  it('deduplicates and caps dynamic writer tags cleanly', () => {
    expect(cleanTags(['#Stems', 'stems', ' Live Coding ', 'API'])).toEqual(['Stems', 'Live Coding', 'API']);
    expect(cleanTags(Array.from({ length: 12 }, (_, i) => `tag-${i}`))).toHaveLength(8);
  });

  it('validates blog category enum, ISO scheduledAt, and video URLs strictly without regex', () => {
    expect(validateCategory('devlog')).toBe('devlog');
    expect(validateCategory(' OpEd ')).toBe('oped');
    expect(validateCategory(null)).toBeNull();
    expect(() => validateCategory('press-release')).toThrow('Invalid article category');

    expect(validateScheduledAt('2026-12-20T14:30:00Z')).toBe('2026-12-20T14:30:00.000Z');
    expect(validateScheduledAt('')).toBeNull();
    expect(() => validateScheduledAt('2026-12-20')).toThrow('ISO-8601');
    expect(() => validateScheduledAt('not-a-date')).toThrow('ISO-8601');

    expect(validateVideo('https://pub.example.com/blog/demo.mp4')).toBe('https://pub.example.com/blog/demo.mp4');
    expect(validateVideo(null)).toBeNull();
    expect(() => validateVideo('javascript:alert(1)')).toThrow('valid http(s) URL');
    expect(() => validateVideo(`https://example.com/${'a'.repeat(2050)}`)).toThrow('2048');
  });
});

describe('cross-subdomain auth & blog RBAC', () => {
  async function buildApp() {
    const app = Fastify();
    await app.register(multipart, { limits: { fileSize: 250 * 1024 * 1024 } });
    await app.register(authRouter, { prefix: '/api/auth' });
    await app.register(blogRouter, { prefix: '/api/blog' });
    return app;
  }

  it('establishes HttpOnly rc_session, rc_identity, and Bearer token via EIP-191 challenge signature', async () => {
    const app = await buildApp();
    const challengeRes = await app.inject({
      method: 'POST',
      url: '/api/auth/challenge',
      payload: { address: evmAddr },
    });
    expect(challengeRes.statusCode).toBe(200);
    const { message, challengeToken } = challengeRes.json();
    const signature = await evmAccount.signMessage({ message });

    state.userSql.mockResolvedValueOnce([makePairRow()]);
    const sessionRes = await app.inject({
      method: 'POST',
      url: '/api/auth/session',
      headers: { host: 'api.rawchunks.space' },
      payload: { address: evmAddr, message, signature, challengeToken },
    });
    expect(sessionRes.statusCode).toBe(200);
    const body = sessionRes.json();
    expect(body).toMatchObject({
      authenticated: true,
      authorized: true,
      user: { evmAddress: evmAddr, nickname: 'jabyl', isAdmin: true },
    });
    expect(typeof body.token).toBe('string');

    const cookies = sessionRes.headers['set-cookie'] as string[];
    expect(
      cookies.some(
        (c) => c.startsWith('rc_session=') && c.includes('HttpOnly') && c.includes('Domain=.rawchunks.space'),
      ),
    ).toBe(true);
    expect(
      cookies.some(
        (c) => c.startsWith('rc_identity=') && !c.includes('HttpOnly') && c.includes('Domain=.rawchunks.space'),
      ),
    ).toBe(true);

    // Works via Cookie
    const cookieHeader = cookies.map((c) => c.split(';')[0]).join('; ');
    state.userSql.mockResolvedValueOnce([makePairRow()]);
    const meCookie = await app.inject({
      method: 'GET',
      url: '/api/blog/admin/me',
      headers: { cookie: cookieHeader },
    });
    expect(meCookie.statusCode).toBe(200);
    expect(meCookie.json().authorized).toBe(true);

    // Works via Bearer header (localhost -> api.rawchunks.space)
    state.userSql.mockResolvedValueOnce([makePairRow()]);
    const meBearer = await app.inject({
      method: 'GET',
      url: '/api/blog/admin/me',
      headers: { authorization: `Bearer ${body.token}` },
    });
    expect(meBearer.statusCode).toBe(200);
    expect(meBearer.json().authorized).toBe(true);

    // Works via GET /api/auth/session cookie probe & x-session-token header
    state.userSql.mockResolvedValueOnce([makePairRow()]);
    const sessionProbe = await app.inject({
      method: 'GET',
      url: '/api/auth/session',
      headers: { cookie: cookieHeader },
    });
    expect(sessionProbe.statusCode).toBe(200);
    expect(sessionProbe.json().authenticated).toBe(true);
    expect(typeof sessionProbe.json().token).toBe('string');

    state.userSql.mockResolvedValueOnce([makePairRow()]);
    const meSessionHeader = await app.inject({
      method: 'GET',
      url: '/api/blog/admin/me',
      headers: { 'x-session-token': body.token },
    });
    expect(meSessionHeader.statusCode).toBe(200);
    expect(meSessionHeader.json().authorized).toBe(true);
    await app.close();
  });

  it('resolves Thirdweb embedded wallet admin EOA to canonical smart account & authorizes admin', async () => {
    const app = await buildApp();
    const adminEoa = '0xfbea06a72eb383869e0b5720c88f565379015dd9';
    const smartEvm = '0xfafe4721cd793c6acc377ea9596e0a940fd9173c';
    const swigSvm = 'J62vBhiY1skwoXLmh3VG7jpgu6nrwczXh7NAfZgZn2tz';

    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            id: 'tw-acc-1',
            wallets: [{ address: adminEoa }],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
      ),
    );

    state.resolveCreditAddresses.mockResolvedValueOnce([smartEvm, swigSvm]);
    state.userSql.mockResolvedValueOnce([makePairRow({ evm_address: smartEvm, svm_address: swigSvm, is_admin: true })]);

    const res = await app.inject({
      method: 'POST',
      url: '/api/auth/session',
      headers: {
        'x-wallet-auth-token': 'valid-embedded-jwt-123',
        'x-session-user-address': adminEoa,
      },
      payload: {},
    });
    expect(res.statusCode).toBe(200);
    expect(res.json()).toMatchObject({
      authenticated: true,
      authorized: true,
      user: { evmAddress: smartEvm, isAdmin: true },
    });
    await app.close();
  });

  it('verifies Solana Ed25519 signed challenges for external Solana wallets', async () => {
    const app = await buildApp();
    const { publicKey, privateKey } = generateKeyPairSync('ed25519');
    const der = publicKey.export({ format: 'der', type: 'spki' });
    const rawPub = der.subarray(der.length - 32);
    const solAddress = encodeBase58(rawPub);

    const challengeRes = await app.inject({
      method: 'POST',
      url: '/api/auth/challenge',
      payload: { address: solAddress },
    });
    expect(challengeRes.statusCode).toBe(200);
    const { message, challengeToken } = challengeRes.json();
    const sig = cryptoSign(null, Buffer.from(message, 'utf8'), privateKey).toString('base64');

    state.userSql.mockResolvedValueOnce([
      makePairRow({ evm_address: null, svm_address: solAddress, is_admin: false, is_writer: true }),
    ]);
    const sessionRes = await app.inject({
      method: 'POST',
      url: '/api/auth/session',
      payload: { address: solAddress, message, signature: sig, challengeToken },
    });
    expect(sessionRes.statusCode).toBe(200);
    expect(sessionRes.json()).toMatchObject({ authenticated: true, authorized: true });
    await app.close();
  });

  it('rejects unauthenticated protected requests with 401 and non-editorial wallets with 403', async () => {
    const app = await buildApp();
    const unauth = await app.inject({ method: 'GET', url: '/api/blog/admin/posts' });
    expect(unauth.statusCode).toBe(401);

    const meUnauth = await app.inject({ method: 'GET', url: '/api/blog/admin/me' });
    expect(meUnauth.statusCode).toBe(200);
    expect(meUnauth.json()).toMatchObject({
      authenticated: false,
      authorized: false,
      walletClientId: 'test-thirdweb-client-id',
    });

    const regularAdmin = '0x2222222222222222222222222222222222222222';
    const regularSmart = '0x1111111111111111111111111111111111111111';
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            id: 'tw-acc-2',
            wallets: [{ address: regularAdmin }],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        ),
      ),
    );
    state.resolveCreditAddresses.mockResolvedValueOnce([
      regularSmart,
      'So11111111111111111111111111111111111111112',
    ]);
    state.userSql.mockResolvedValueOnce([
      makePairRow({ evm_address: regularSmart, is_admin: false, is_writer: false }),
    ]);

    const forbidden = await app.inject({
      method: 'GET',
      url: '/api/blog/admin/posts',
      headers: {
        'x-wallet-auth-token': 'valid-tw-token-regular',
        'x-session-user-address': regularSmart,
      },
    });
    expect(forbidden.statusCode).toBe(403);
    await app.close();
  });

  it('lists published posts with dynamic topics and author metadata without runtime DDL', async () => {
    const app = await buildApp();
    const queries: string[] = [];
    state.userSql.mockImplementation((strings: TemplateStringsArray) => {
      const q = strings.join(' ');
      queries.push(q);
      if (q.includes('FROM public.blog_posts')) return Promise.resolve([makePostRow()]);
      return Promise.resolve([]);
    });
    const res = await app.inject({ method: 'GET', url: '/api/blog/posts' });
    expect(res.statusCode).toBe(200);
    const body = res.json();
    expect(body.posts).toHaveLength(1);
    expect(body.posts[0].slug).toBe('multitrack-stem-loops');
    expect(body.posts[0].author.name).toBe('jabyl');
    expect(body.tags).toEqual([
      { slug: 'production', label: 'Production', count: 1 },
      { slug: 'stems', label: 'Stems', count: 1 },
    ]);
    expect(queries.some((q) => q.includes('CREATE TABLE'))).toBe(false);
    await app.close();
  });

  it('resolves minimal Thirdweb payloads with omitted requestedAddress', async () => {
    const adminEoa = '0x3333333333333333333333333333333333333333';
    const smartEvm = '0x4444444444444444444444444444444444444444';
    const swigSvm = '7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU';

    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        new Response(JSON.stringify({ id: 'tw-min', wallets: [{ address: adminEoa }] }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
      ),
    );
    state.resolveCreditAddresses.mockResolvedValueOnce([smartEvm, swigSvm]);

    const identity = await resolveEmbeddedWalletToken('minimal-embedded-jwt-no-req-addr');
    expect(identity).toEqual({
      owner: smartEvm,
      addresses: [smartEvm, swigSvm],
      admins: [adminEoa],
    });
  });

  it('uploads editorial image, audio, and video assets to R2 blog/ with per-kind size caps and MIME allowlist', async () => {
    const app = await buildApp();
    const challengeRes = await app.inject({
      method: 'POST',
      url: '/api/auth/challenge',
      payload: { address: evmAddr },
    });
    const { message, challengeToken } = challengeRes.json();
    const signature = await evmAccount.signMessage({ message });
    state.userSql.mockResolvedValueOnce([makePairRow()]);
    const sessionRes = await app.inject({
      method: 'POST',
      url: '/api/auth/session',
      payload: { address: evmAddr, message, signature, challengeToken },
    });
    const token = sessionRes.json().token as string;

    const buildMultipart = (filename: string, contentType: string, payload: Buffer) => {
      const boundary = '----RawchunksBlogBoundary';
      const head = Buffer.from(
        `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${filename}"\r\nContent-Type: ${contentType}\r\n\r\n`,
        'utf8',
      );
      const tail = Buffer.from(`\r\n--${boundary}--\r\n`, 'utf8');
      return {
        boundary,
        body: Buffer.concat([head, payload, tail]),
      };
    };

    const cases: Array<[string, string, string, string]> = [
      ['hero.png', 'image/png', 'image', 'png'],
      ['stem.wav', 'audio/wav', 'audio', 'wav'],
      ['hook.mp3', 'audio/mpeg', 'audio', 'mp3'],
      ['voice.m4a', 'audio/mp4', 'audio', 'm4a'],
      ['clip.ogg', 'audio/ogg', 'audio', 'ogg'],
      ['demo.mp4', 'video/mp4', 'video', 'mp4'],
      ['loop.webm', 'video/webm', 'video', 'webm'],
    ];

    for (const [filename, mime, kind, ext] of cases) {
      state.userSql.mockResolvedValueOnce([makePairRow()]);
      state.uploadToR2.mockResolvedValueOnce(`https://cdn.rawchunks.space/blog/test.${ext}`);
      const mp = buildMultipart(filename, mime, Buffer.from(`bytes-${filename}`));
      const res = await app.inject({
        method: 'POST',
        url: '/api/blog/admin/media',
        headers: {
          authorization: `Bearer ${token}`,
          'content-type': `multipart/form-data; boundary=${mp.boundary}`,
        },
        payload: mp.body,
      });
      expect(res.statusCode).toBe(201);
      const json = res.json();
      expect(json.url).toBe(`https://cdn.rawchunks.space/blog/test.${ext}`);
      expect(json.kind).toBe(kind);
      expect(json.mime).toBe(mime);
      if (kind === 'image') expect(json.imageUrl).toBe(json.url);
      else expect(json.imageUrl).toBeUndefined();
      const [bucket, key, , contentType] = state.uploadToR2.mock.calls.at(-1)!;
      expect(bucket).toBe('songs');
      expect(key.startsWith('blog/')).toBe(true);
      expect(key.endsWith(`.${ext}`)).toBe(true);
      expect(contentType).toBe(mime);
    }

    // Reject unsupported MIME type
    state.userSql.mockResolvedValueOnce([makePairRow()]);
    const badMime = buildMultipart('script.exe', 'application/octet-stream', Buffer.from('MZ'));
    const badMimeRes = await app.inject({
      method: 'POST',
      url: '/api/blog/admin/media',
      headers: {
        authorization: `Bearer ${token}`,
        'content-type': `multipart/form-data; boundary=${badMime.boundary}`,
      },
      payload: badMime.body,
    });
    expect(badMimeRes.statusCode).toBe(400);

    // Reject >10 MB image while audio/video allow up to 50 MB
    state.userSql.mockResolvedValueOnce([makePairRow()]);
    const bigImg = buildMultipart('huge.png', 'image/png', Buffer.alloc(10 * 1024 * 1024 + 16));
    const bigImgRes = await app.inject({
      method: 'POST',
      url: '/api/blog/admin/media',
      headers: {
        authorization: `Bearer ${token}`,
        'content-type': `multipart/form-data; boundary=${bigImg.boundary}`,
      },
      payload: bigImg.body,
    });
    expect(bigImgRes.statusCode).toBe(413);

    // Reject invalid category on GET /posts
    const badCatRes = await app.inject({ method: 'GET', url: '/api/blog/posts?category=invalid' });
    expect(badCatRes.statusCode).toBe(400);

    await app.close();
  });
});

describe('blog store SQL queries on real PostgreSQL (PGlite)', () => {
  let db: PGlite;

  beforeAll(async () => {
    db = new PGlite();
    await db.waitReady;
    await db.exec(`
      CREATE TABLE public.wallet_pairs (
        id TEXT PRIMARY KEY,
        evm_address TEXT UNIQUE,
        svm_address TEXT UNIQUE,
        nickname TEXT,
        avatar TEXT,
        bio TEXT,
        banner TEXT,
        socials JSONB DEFAULT '[]'::jsonb NOT NULL,
        guides_seen JSONB DEFAULT '[]'::jsonb NOT NULL,
        is_admin BOOLEAN DEFAULT FALSE NOT NULL,
        is_writer BOOLEAN DEFAULT FALSE NOT NULL,
        created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
        updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
      );
      CREATE TABLE public.blog_posts (
        id TEXT PRIMARY KEY,
        slug TEXT UNIQUE NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        tldr TEXT DEFAULT '' NOT NULL,
        body TEXT DEFAULT '' NOT NULL,
        cover TEXT,
        cover_alt TEXT,
        tags JSONB DEFAULT '[]'::jsonb NOT NULL,
        featured BOOLEAN DEFAULT FALSE NOT NULL,
        track TEXT,
        faqs JSONB DEFAULT '[]'::jsonb NOT NULL,
        canonical TEXT,
        category TEXT CHECK (category IS NULL OR category IN ('oped', 'research', 'devlog', 'feature', 'community', 'release')),
        scheduled_at TIMESTAMPTZ,
        video TEXT,
        status TEXT DEFAULT 'draft' NOT NULL CHECK (status IN ('draft', 'published')),
        author_address TEXT NOT NULL,
        published_at TIMESTAMPTZ,
        updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
        created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
      );
    `);
  });

  afterAll(async () => {
    await db.close();
  });

  beforeEach(async () => {
    await db.exec('TRUNCATE public.blog_posts, public.wallet_pairs CASCADE');
    state.userSql.mockImplementation(async (chunks: TemplateStringsArray, ...values: unknown[]) => {
      const text = chunks.reduce(
        (query, chunk, index) => query + chunk + (index < values.length ? `$${index + 1}` : ''),
        '',
      );
      return (await db.query(text, values)).rows;
    });
  });

  it('executes create, list, slug lookup, archive, admin list, update, and delete cleanly in PostgreSQL', async () => {
    await db.query(
      `INSERT INTO public.wallet_pairs (id, evm_address, nickname, is_admin, is_writer) VALUES ($1, $2, $3, true, true)`,
      ['pair-1', evmAddr, 'jabyl'],
    );
    const actor = { evmAddress: evmAddr, svmAddress: '', isAdmin: true, isWriter: true };

    const pub = await createPost(
      {
        title: 'Acid Bass Design',
        description: 'Sculpting resonant 303 basslines.',
        tags: ['Acid', 'Synthesis'],
        faqs: [{ q: '  What filter?  ', a: '  Low-pass resonant.  ' }, { q: '', a: 'ignored' }],
        featured: true,
        status: 'published',
      },
      evmAddr,
    );
    const draft = await createPost(
      {
        title: 'Draft Notes',
        description: 'Unpublished draft.',
        tags: ['Draft'],
        status: 'draft',
      },
      evmAddr,
    );

    expect(pub.faqs).toEqual([{ q: 'What filter?', a: 'Low-pass resonant.' }]);
    expect(pub.author.name).toBe('jabyl');

    const listed = await listPublishedPosts({ tag: 'acid' });
    expect(listed.posts.map((p) => p.id)).toEqual([pub.id]);
    expect(listed.tags).toHaveLength(2);

    expect((await getPublishedPost('acid-bass-design'))?.id).toBe(pub.id);
    expect(await getPublishedPost('draft-notes')).toBeNull();

    const archive = await getAuthorArchive('jabyl');
    expect(archive?.author.name).toBe('jabyl');
    expect(archive?.posts.map((p) => p.id)).toEqual([pub.id]);

    expect((await listAdminPosts()).map((p) => p.id).sort()).toEqual([draft.id, pub.id].sort());
    expect((await getAdminPost(draft.id))?.status).toBe('draft');

    const updated = await updatePost(draft.id, { status: 'published', tags: ['Release'] }, actor);
    expect(updated.status).toBe('published');
    expect((await listPublishedPosts()).posts).toHaveLength(2);

    expect(await deletePost(draft.id, actor)).toBe(true);
    expect(await getAdminPost(draft.id)).toBeNull();
  });

  it('enforces category filtering, video URLs, and scheduled_at publication visibility in PostgreSQL', async () => {
    await db.query(
      `INSERT INTO public.wallet_pairs (id, evm_address, nickname, is_admin, is_writer) VALUES ($1, $2, $3, true, true)`,
      ['pair-sched', evmAddr, 'jabyl'],
    );
    const actor = { evmAddress: evmAddr, svmAddress: '', isAdmin: true, isWriter: true };

    const pastIso = new Date(Date.now() - 60 * 60 * 1000).toISOString();
    const futureIso = new Date(Date.now() + 24 * 60 * 60 * 1000).toISOString();

    const liveDevlog = await createPost(
      {
        title: 'Zero GPL Media Pipeline',
        description: 'Pure Rust OpenH264 muxing.',
        tags: ['Engineering'],
        category: 'devlog',
        scheduledAt: pastIso,
        video: 'https://cdn.rawchunks.space/blog/demo.mp4',
        status: 'published',
      },
      evmAddr,
    );
    const liveOped = await createPost(
      {
        title: 'Own Your Stems',
        description: 'Why musicians need stem-level ownership.',
        tags: ['Culture'],
        category: 'oped',
        status: 'published',
      },
      evmAddr,
    );
    const futureRelease = await createPost(
      {
        title: 'Scheduled Release Drop',
        description: 'Goes live tomorrow.',
        tags: ['Release'],
        category: 'release',
        scheduledAt: futureIso,
        status: 'published',
      },
      evmAddr,
    );

    expect(liveDevlog.category).toBe('devlog');
    expect(liveDevlog.video).toBe('https://cdn.rawchunks.space/blog/demo.mp4');
    expect(liveDevlog.scheduledAt).toBe(pastIso);

    // Public endpoints return live posts only — future scheduled post is hidden
    const allPublic = await listPublishedPosts();
    expect(allPublic.posts.map((p) => p.id).sort()).toEqual([liveDevlog.id, liveOped.id].sort());
    expect(await getPublishedPost(futureRelease.slug)).toBeNull();
    expect(await getPublishedPost(liveDevlog.slug)).not.toBeNull();

    const archive = await getAuthorArchive('jabyl');
    expect(archive?.posts.map((p) => p.id).sort()).toEqual([liveDevlog.id, liveOped.id].sort());

    // Category filter returns only matching category
    const devlogs = await listPublishedPosts({ category: 'devlog' });
    expect(devlogs.posts.map((p) => p.id)).toEqual([liveDevlog.id]);

    // Admin endpoints still see future scheduled posts
    expect((await listAdminPosts()).map((p) => p.id)).toContain(futureRelease.id);
    expect((await getAdminPost(futureRelease.id))?.scheduledAt).toBe(futureIso);

    // Moving scheduledAt into the past makes it immediately public
    const nowLive = await updatePost(futureRelease.id, { scheduledAt: pastIso }, actor);
    expect(nowLive.scheduledAt).toBe(pastIso);
    expect((await getPublishedPost(futureRelease.slug))?.id).toBe(futureRelease.id);
  });
});
