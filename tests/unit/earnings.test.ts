import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

const valkeyState = vi.hoisted(() => {
  const store = new Map<string, string>();
  return {
    store,
    cacheGet: vi.fn(async (key: string) => store.get(key) ?? null),
    cacheMGet: vi.fn(async (...keys: string[]) => keys.map((key) => store.get(key) ?? null)),
    cacheSet: vi.fn(async (key: string, value: string) => {
      store.set(key, value);
      return 'OK';
    }),
    cacheDel: vi.fn(async (...keys: string[]) => {
      let removed = 0;
      for (const key of keys) {
        if (store.delete(key)) removed += 1;
      }
      return removed;
    }),
    publishCacheInvalidation: vi.fn(async () => undefined),
    subscribeCacheInvalidation: vi.fn(async () => () => undefined),
  };
});

vi.mock('../../databases/client.js', async () => {
  const { drizzle } = await import('drizzle-orm/neon-http');
  const pg = await import('../support/database-postgres.js');
  return { songDb: drizzle(pg.neonTransport as any), userSql: pg.sqlTag('user'), songSql: pg.sqlTag('song') };
});

vi.mock('../../broker/valkey.js', () => ({
  valkey: {
    get: vi.fn(async () => null),
    set: vi.fn(async () => 'OK'),
    del: vi.fn(async () => 0),
    smembers: vi.fn(async () => []),
    keys: vi.fn(async () => []),
  },
  valkeyCache: {
    get: valkeyState.cacheGet,
    mget: valkeyState.cacheMGet,
    set: valkeyState.cacheSet,
    del: valkeyState.cacheDel,
  },
  publishCacheInvalidation: valkeyState.publishCacheInvalidation,
  subscribeCacheInvalidation: valkeyState.subscribeCacheInvalidation,
  enqueueScribe: vi.fn(async () => undefined),
  enqueueSnippet: vi.fn(async () => undefined),
}));

vi.mock('../../broker/queues.js', () => ({
  enqueueScribe: vi.fn(async () => undefined),
  enqueueSnippet: vi.fn(async () => undefined),
}));

vi.mock('../../broker/playback.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../broker/playback.js')>();
  return {
    ...actual,
    listPlaybackStates: vi.fn(async () => []),
  };
});

vi.mock('../../broker/chains.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../broker/chains.js')>();
  return {
    ...actual,
    getFacilitatorChains: vi.fn(async () => []),
  };
});

import { clearPostgres, closePostgres, initializePostgres, postgres } from '../support/database-postgres.js';
import { runMigrations } from '../../databases/migrate.js';
import { createSong } from '../../databases/songs.js';
import { getCreatorEarnings } from '../../databases/earnings/report.js';
import { recordSongEarning } from '../../databases/earnings/ledger.js';
import { l1Del } from '../../databases/cache.js';

const creator = `0x${'a'.repeat(40)}`;
const remixer = `0x${'c'.repeat(40)}`;
const listener = `0x${'d'.repeat(40)}`;

beforeAll(async () => {
  await initializePostgres();
  await runMigrations();
});

beforeEach(async () => {
  process.env.NETWORK_MODE = 'testnet';
  delete process.env.TEST_CACHE_ENABLED;
  delete process.env.CREDITS_ENABLED;
  valkeyState.store.clear();
  vi.clearAllMocks();
  await clearPostgres();
});

afterEach(() => {
  delete process.env.TEST_CACHE_ENABLED;
  l1Del(
    `earnings:testnet:creator:${creator}`,
    `earnings:mainnet:creator:${creator}`,
    `earnings:creator:${creator}`,
  );
});

afterAll(closePostgres);

describe('zero-fabrication creator earnings', () => {
  it('returns honest zero stream metrics and zero synthetic events when plays exist without stream settlements', async () => {
    await createSong({
      id: 'sng-unsettled',
      title: 'Played But Unsettled',
      creator,
      url: 'https://r2.test/unsettled.wav',
      duration: 180,
      stream_price: 0.05,
      license_price: 25,
      licenses: 10,
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '1' },
      plays: 12,
    });

    const earnings = await getCreatorEarnings(creator, { refresh: true });
    const item = earnings.songs['sng-unsettled'];

    expect(item).toBeDefined();
    expect(item.plays).toBe(12);
    expect(item.streamSettlements).toBe(0);
    expect(item.streamedMs).toBe(0);
    expect(item.avgStreamedMs).toBe(0);
    expect(item.ratioPct).toBe(0);
    expect(item.streamProfitUsd).toBe(0);
    expect(item.licenseProfitUsd).toBe(0);
    expect(item.totalProfitUsd).toBe(0);
    expect(item.platformFeeUsd).toBe(0);
    expect(item.grossUsd).toBe(0);

    expect(earnings.events).toEqual([]);
    expect(earnings.summary).toMatchObject({
      totalProfitUsd: 0,
      licenseProfitUsd: 0,
      streamProfitUsd: 0,
      platformFeeUsd: 0,
      grossUsd: 0,
      totalPlays: 12,
      totalStreamedMs: 0,
      avgStreamedMs: 0,
      avgRatioPct: 0,
      peakRatioPct: 0,
    });
  });

  it('computes stream metrics strictly from recorded song_earnings settlements without inventing extra play events', async () => {
    await createSong({
      id: 'sng-settled',
      title: 'Partially Settled',
      creator,
      url: 'https://r2.test/settled.wav',
      duration: 180,
      stream_price: 0.05,
      license_price: 25,
      licenses: 10,
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '2' },
      plays: 10,
    });

    await recordSongEarning({
      id: 'x402:sess-1',
      songId: 'sng-settled',
      creator,
      network: 'eip155:84532',
      kind: 'stream',
      grossAtomics: 25_000n, // $0.025
      creatorAtomics: 20_000n, // $0.020
      streamedMs: 30_000n,
      txHash: '0xtx1',
      payer: listener,
      createdAt: '2026-06-01T10:00:00.000Z',
    });
    await recordSongEarning({
      id: 'crd:hold-2',
      songId: 'sng-settled',
      creator,
      network: 'eip155:84532',
      kind: 'stream',
      grossAtomics: 50_000n, // $0.050
      creatorAtomics: 40_000n, // $0.040
      streamedMs: 60_000n,
      txHash: '0xtx2',
      payer: listener,
      createdAt: '2026-06-01T10:05:00.000Z',
    });

    const earnings = await getCreatorEarnings(creator, { refresh: true });
    const item = earnings.songs['sng-settled'];

    expect(item.plays).toBe(10);
    expect(item.streamSettlements).toBe(2);
    expect(item.streamedMs).toBe(90_000);
    expect(item.avgStreamedMs).toBe(45_000);
    expect(item.ratioPct).toBe(25);
    expect(item.streamProfitUsd).toBeCloseTo(0.06, 6);
    expect(item.grossUsd).toBeCloseTo(0.075, 6);
    expect(item.platformFeeUsd).toBeCloseTo(0.015, 6);
    expect(item.totalProfitUsd).toBeCloseTo(0.06, 6);

    expect(earnings.events).toHaveLength(2);
    expect(earnings.events.map((e) => e.id)).toEqual(['crd:hold-2', 'x402:sess-1']);
    expect(earnings.events.some((e) => e.id.startsWith('play:'))).toBe(false);
    expect(earnings.summary).toMatchObject({
      totalPlays: 10,
      totalStreamedMs: 90_000,
      avgStreamedMs: 45_000,
      avgRatioPct: 25,
      peakRatioPct: 25,
    });
  });

  it.each([
    ['testnet', 'eip155:84532'],
    ['mainnet', 'eip155:8453'],
  ] as const)('executes mode-parameterized remix license reconciliation cleanly in %s mode', async (mode, network) => {
    process.env.NETWORK_MODE = mode;
    await createSong({
      id: `sng-parent-${mode}`,
      title: 'Licensed Master',
      creator,
      url: 'https://r2.test/master.wav',
      duration: 120,
      stream_price: 0.02,
      license_price: 25,
      licenses: 5,
      public: true,
      [mode]: network,
      chain_song_id: { [mode]: '10' },
      plays: 3,
    });
    await createSong({
      id: `sng-remix-${mode}`,
      title: 'Licensed Remix',
      creator: remixer,
      source: `sng-parent-${mode}`,
      is_remix: true,
      url: 'https://r2.test/remix.wav',
      duration: 120,
      licenses: 0,
      stream_price: 0.02,
      license_price: 0,
      public: true,
      [mode]: network,
      chain_song_id: { [mode]: '11' },
    });

    const earnings = await getCreatorEarnings(creator, { refresh: true });
    const item = earnings.songs[`sng-parent-${mode}`];

    expect(item.licensesSold).toBe(1);
    expect(item.licenseProfitUsd).toBe(20);
    expect(item.streamProfitUsd).toBe(0);
    expect(item.streamedMs).toBe(0);
    expect(item.totalProfitUsd).toBe(20);
    expect(item.platformFeeUsd).toBe(5);
    expect(item.grossUsd).toBe(25);
    expect(earnings.events).toHaveLength(1);
    expect(earnings.events[0]).toMatchObject({
      kind: 'license',
      songId: `sng-parent-${mode}`,
      royaltiesUsd: 20,
      platformFeeUsd: 5,
      totalUsd: 25,
    });
  });

  it('uses unversioned earnings:{mode}:creator cache keys without any v4 prefix', async () => {
    process.env.TEST_CACHE_ENABLED = 'true';
    await createSong({
      id: 'sng-cache-test',
      title: 'Cache Track',
      creator,
      url: 'https://r2.test/cache.wav',
      duration: 120,
      licenses: 0,
      stream_price: 0.02,
      license_price: 0,
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '3' },
    });

    await getCreatorEarnings(creator);
    const setKeys = valkeyState.cacheSet.mock.calls.map(([key]) => String(key));
    expect(setKeys).toContain(`earnings:testnet:creator:${creator}`);
    expect(setKeys.some((key) => key.includes(':v4:'))).toBe(false);

    await recordSongEarning({
      id: 'x402:cache-inval',
      songId: 'sng-cache-test',
      creator,
      network: 'eip155:84532',
      kind: 'stream',
      grossAtomics: 10_000n,
      creatorAtomics: 8_000n,
      streamedMs: 12_000n,
    });

    const delKeys = valkeyState.cacheDel.mock.calls.flatMap((args) => args.map(String));
    expect(delKeys).toContain(`earnings:testnet:creator:${creator}`);
    expect(delKeys).toContain(`earnings:mainnet:creator:${creator}`);
    expect(delKeys.some((key) => key.includes(':v4:'))).toBe(false);

    // Ensure persisted row really exists in song_earnings.
    const rows = await postgres.song.query('SELECT id FROM song_earnings WHERE id = $1', ['x402:cache-inval']);
    expect(rows.rows).toHaveLength(1);
  });

  it('keys license earnings idempotently per (mode, sourceId, licensee) so multiple remixes from one licensee never N-count and self-remixes count 0', async () => {
    await createSong({
      id: 'sng-parent-idem',
      title: 'Reusable License Master',
      creator,
      url: 'https://r2.test/master.wav',
      duration: 120,
      stream_price: 0.02,
      license_price: 25,
      licenses: 5,
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '42' },
      tx_hash: { testnet: '0xoriginal-mint-hash' },
    });
    // Same licensee creates 3 remixes using their single reusable on-chain license
    for (let i = 1; i <= 3; i++) {
      await createSong({
        id: `sng-remix-multi-${i}`,
        title: `Remix Take ${i}`,
        creator: remixer,
        source: 'sng-parent-idem',
        is_remix: true,
        url: `https://r2.test/remix-${i}.wav`,
        duration: 120,
        public: false,
        testnet: 'eip155:84532',
      });
    }
    // Creator also creates a self-remix (must not count as a paid license)
    await createSong({
      id: 'sng-self-remix',
      title: 'Self Remix',
      creator,
      source: 'sng-parent-idem',
      is_remix: true,
      url: 'https://r2.test/self.wav',
      duration: 120,
      public: false,
      testnet: 'eip155:84532',
    });

    const earnings = await getCreatorEarnings(creator, { refresh: true });
    const item = earnings.songs['sng-parent-idem'];
    expect(item.licensesSold).toBe(1);
    expect(item.licenseProfitUsd).toBe(20);
    expect(item.grossUsd).toBe(25);
    expect(earnings.events).toHaveLength(1);
    expect(earnings.events[0].id).toBe(`lic:testnet:sng-parent-idem:${remixer}`);

    const dbRows = await postgres.song.query(
      "SELECT id, tx_hash, payer FROM song_earnings WHERE song_id = 'sng-parent-idem' AND kind = 'license'",
    );
    expect(dbRows.rows).toHaveLength(1);
    expect(dbRows.rows[0]).toMatchObject({
      id: `lic:testnet:sng-parent-idem:${remixer}`,
      tx_hash: null,
      payer: remixer,
    });
  });

  it('includes network=credits stream and license rows in /api/earnings without fabricating synthetic onc:lic: rows', async () => {
    await createSong({
      id: 'sng-credits-earn',
      title: 'Credits Royalty Track',
      creator,
      url: 'https://r2.test/credits.wav',
      duration: 180,
      stream_price: 0.03,
      license_price: 25,
      licenses: 5,
      public: true,
      testnet: 'eip155:84532',
      chain_song_id: { testnet: '99' },
      plays: 4,
    });

    await recordSongEarning({
      id: 'crd:hold-stream-credits',
      songId: 'sng-credits-earn',
      creator,
      network: 'credits',
      kind: 'stream',
      grossAtomics: 30_000n,
      creatorAtomics: 24_000n,
      streamedMs: 60_000n,
      payer: listener,
      createdAt: '2026-06-02T10:00:00.000Z',
    });
    await recordSongEarning({
      id: `lic:crd:testnet:sng-credits-earn:${remixer}`,
      songId: 'sng-credits-earn',
      creator,
      network: 'credits',
      kind: 'license',
      grossAtomics: 25_000_000n,
      creatorAtomics: 20_000_000n,
      streamedMs: 0n,
      payer: remixer,
      createdAt: '2026-06-02T10:05:00.000Z',
    });

    const earnings = await getCreatorEarnings(creator, { refresh: true });
    const item = earnings.songs['sng-credits-earn'];
    expect(item.licensesSold).toBe(1);
    expect(item.licensesRemaining).toBe(4);
    expect(item.licenseProfitUsd).toBe(20);
    expect(item.streamProfitUsd).toBeCloseTo(0.024, 6);
    expect(item.totalProfitUsd).toBeCloseTo(20.024, 6);

    expect(earnings.events).toHaveLength(2);
    expect(earnings.events.map((e) => ({ id: e.id, network: e.network, label: e.networkLabel }))).toEqual([
      { id: `lic:crd:testnet:sng-credits-earn:${remixer}`, network: 'credits', label: 'Credits' },
      { id: 'crd:hold-stream-credits', network: 'credits', label: 'Credits' },
    ]);

    const syntheticRows = await postgres.song.query("SELECT id FROM song_earnings WHERE id LIKE 'onc:lic:%'");
    expect(syntheticRows.rows).toHaveLength(0);
  });
});
