import { generateKeyPairSync, sign as cryptoSign } from 'node:crypto';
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
  validateSlug,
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
    avatar: 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/covers/avatar.png',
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
  process.env.THIRDWEB_WEBHOOK_SECRET = 'test-signing-secret-for-blog-sessions';
  process.env.THIRDWEB_CLIENT_ID = 'test-thirdweb-client-id';
  state.userSql.mockReset().mockResolvedValue([]);
  state.songSql.mockReset().mockResolvedValue([]);
  state.resolveCreditAddresses.mockReset();
  state.uploadToR2.mockReset();
});

afterEach(() => {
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
});

describe('cross-subdomain auth & blog RBAC', () => {
  async function buildApp() {
    const app = Fastify();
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
      thirdwebClientId: 'test-thirdweb-client-id',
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
});
