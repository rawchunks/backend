import { PGlite } from '@electric-sql/pglite';
import { beforeEach, afterEach, describe, expect, it } from 'vitest';
import {
  ABANDONED_STREAM_HOLD_MS,
  AUTO_BURN_ORDER,
  CREDIT_SOURCES,
  CreditStore,
  DAILY_CARD_CAP_ATOMICS,
  setPlatformRevenueListener,
  type Pool,
} from '../../credits/store.js';

const owner = '0x1111111111111111111111111111111111111111';
const creator = '0x2222222222222222222222222222222222222222';
let db: PGlite;
let store: CreditStore;

function makePool(pglite: PGlite): Pool {
  let previous = Promise.resolve();
  return {
    connect: async () => {
      const wait = previous;
      let release!: () => void;
      previous = new Promise<void>((done) => {
        release = done;
      });
      await wait;
      return { query: (sql, values) => pglite.query(sql, values), release };
    },
  };
}

beforeEach(async () => {
  db = new PGlite();
  await db.waitReady;
  store = new CreditStore(makePool(db), 'sandbox');
  await store.migrate();
});

afterEach(async () => {
  await db.close();
});

describe('3-Source Credits Store (promo, card, royalties)', () => {
  it('exports exact source constants and daily card cap', () => {
    expect(CREDIT_SOURCES).toEqual(['promo', 'card', 'royalties']);
    expect(AUTO_BURN_ORDER).toEqual(['promo', 'card', 'royalties']);
    expect(DAILY_CARD_CAP_ATOMICS).toBe(2_000_000_000n);
  });

  it('creates clean 3-source schema idempotently with zero legacy columns', async () => {
    await store.migrate(); // Second run MUST be 100% idempotent
    const holdCols = (
      await db.query("SELECT column_name FROM information_schema.columns WHERE table_name = 'credit_holds'")
    ).rows.map((r: any) => r.column_name);
    expect(holdCols).not.toContain('session_id');
    const lotCols = (
      await db.query("SELECT column_name FROM information_schema.columns WHERE table_name = 'credit_lots'")
    ).rows.map((r: any) => r.column_name);
    expect(lotCols).not.toContain('allocated');
    expect(lotCols).not.toContain('refund_pending');
    expect(lotCols).not.toContain('refunded');
  });

  it('claims Welcome Credits once per user/identity and returns full 3-source balance breakdown', async () => {
    const claimed = await store.claimPromo(owner, 'identity-hash-1', 'claim-1');
    expect(claimed.availableAtomics).toBe('1000000');
    expect(claimed.totalAvailableAtomics).toBe('1000000');
    expect(claimed.sources).toEqual({
      promo: { availableAtomics: '1000000', reservedAtomics: '0', spentAtomics: '0', suspendedAtomics: '0', canRedeem: false },
      card: { availableAtomics: '0', reservedAtomics: '0', spentAtomics: '0', suspendedAtomics: '0', canRedeem: false },
      royalties: { availableAtomics: '0', reservedAtomics: '0', spentAtomics: '0', suspendedAtomics: '0', canRedeem: true },
    });
    expect(claimed.promo).toMatchObject({
      claimed: true,
      availableAtomics: '1000000',
      reservedAtomics: '0',
      spentAtomics: '0',
    });
    await expect(store.claimPromo(owner, 'identity-hash-1', 'claim-2')).rejects.toMatchObject({ statusCode: 409 });
    await expect(store.claimPromo(creator, 'identity-hash-1', 'claim-3')).rejects.toMatchObject({ statusCode: 409 });
  });

  it('mints card & royalties lots idempotently, tracks 24h card cap, and enforces strict royalties-only payout debits & refunds', async () => {
    const cardMint = await store.mintLot({
      env: 'sandbox',
      id: 'cs_1',
      owner,
      captureId: 'cs_1',
      amount: 25_000_000n,
      source: 'card',
      stripeSessionId: 'cs_test_1',
      stripeChargeId: 'ch_test_1',
    });
    expect(cardMint).toEqual({ minted: true, available: 25_000_000n });

    // Idempotent replay does not double-mint
    const replay = await store.mintLot({
      env: 'sandbox',
      id: 'cs_1',
      owner,
      captureId: 'cs_1',
      amount: 25_000_000n,
      source: 'card',
      stripeSessionId: 'cs_test_1',
      stripeChargeId: 'ch_test_1',
    });
    expect(replay).toEqual({ minted: false, available: 25_000_000n });

    const cap = await store.getDailyCardCapUsage('sandbox', owner);
    expect(cap).toEqual({ cardAvailable: 25_000_000n, recent24hCardMinted: 25_000_000n });

    // Even with $25 card + $1 promo, royalties payout debit MUST fail with 402
    await store.claimPromo(owner, 'id-cap', 'claim-cap');
    await expect(store.debitRoyaltiesForPayout('sandbox', owner, 10_000_000n, 'po-1')).rejects.toMatchObject({
      statusCode: 402,
    });

    // Mint $15 royalties, debit $10 idempotently, then refund $10 idempotently
    await store.mintLot({
      env: 'sandbox',
      id: 'roy-1',
      owner,
      captureId: 'roy-1',
      amount: 15_000_000n,
      source: 'royalties',
    });
    const debited = await store.debitRoyaltiesForPayout('sandbox', owner, 10_000_000n, 'po-2');
    expect(debited).toEqual({ available: 5_000_000n });
    expect(await store.debitRoyaltiesForPayout('sandbox', owner, 10_000_000n, 'po-2')).toEqual({
      available: 5_000_000n,
    });

    // Card and promo accounts remain completely untouched
    expect((await store.getAccountBalance('sandbox', owner, 'card')).available).toBe(25_000_000n);
    expect((await store.getAccountBalance('sandbox', owner, 'promo')).available).toBe(1_000_000n);

    const refunded = await store.refundRoyaltiesPayout('sandbox', owner, 10_000_000n, 'po-2');
    expect(refunded).toEqual({ available: 15_000_000n });
    expect(await store.refundRoyaltiesPayout('sandbox', owner, 10_000_000n, 'po-2')).toEqual({
      available: 15_000_000n,
    });
  });

  it('freezes disputed card charges idempotently and supports suspended -> reversed transitions', async () => {
    await store.mintLot({
      env: 'sandbox',
      id: 'lot-disp',
      owner,
      captureId: 'cap-disp',
      amount: 10_000_000n,
      source: 'card',
      stripeChargeId: 'ch_dispute_1',
    });
    const frozen = await store.freezeDisputedCharge('sandbox', 'ch_dispute_1', 'suspended');
    expect(frozen).toEqual({ frozen: true, amount: 10_000_000n, owner });
    expect(await store.getAccountBalance('sandbox', owner, 'card')).toEqual({
      available: 0n,
      spent: 0n,
      suspended: 10_000_000n,
    });
    const bal = await store.balance(owner);
    expect(bal.sources.card.availableAtomics).toBe('0');
    expect(bal.sources.card.suspendedAtomics).toBe('10000000');

    // Replay with same state is a no-op
    expect(await store.freezeDisputedCharge('sandbox', 'ch_dispute_1', 'suspended')).toEqual({
      frozen: false,
      amount: 0n,
      owner,
    });

    // Transition suspended -> reversed
    expect(await store.freezeDisputedCharge('sandbox', 'ch_dispute_1', 'reversed')).toEqual({
      frozen: true,
      amount: 10_000_000n,
      owner,
    });
    expect(await store.getAccountBalance('sandbox', owner, 'card')).toEqual({
      available: 0n,
      spent: 0n,
      suspended: 0n,
    });
  });

  it('burns strictly promo -> card -> royalties in reserveAuto and releases untouched higher-priority buckets back on partial commit', async () => {
    await store.claimPromo(owner, 'id-burn', 'claim-burn'); // 1_000_000 promo
    await store.mintLot({ env: 'sandbox', id: 'c1', owner, captureId: 'c1', amount: 2_000_000n, source: 'card' });
    await store.mintLot({ env: 'sandbox', id: 'r1', owner, captureId: 'r1', amount: 5_000_000n, source: 'royalties' });

    // Reserve 4_000_000 across all 3 (1M promo + 2M card + 1M royalties)
    await store.reserveAuto(owner, 'auto-op-1', 4_000_000n, '/api/generate');
    // Settle only 1_500_000 -> should spend 1M promo + 500k card, releasing 1.5M card + full 1M royalties!
    await store.settleHoldAtomic(owner, 'auto-op-1', 1_500_000n);

    const bal = await store.balance(owner);
    expect(bal.sources.promo).toMatchObject({ availableAtomics: '0', spentAtomics: '1000000', reservedAtomics: '0' });
    expect(bal.sources.card).toMatchObject({ availableAtomics: '1500000', spentAtomics: '500000', reservedAtomics: '0' });
    expect(bal.sources.royalties).toMatchObject({ availableAtomics: '5000000', spentAtomics: '0', reservedAtomics: '0' });
    expect(bal.totalAvailableAtomics).toBe('6500000');
  });

  it('settles metered credit stream checkpoints with locked 80:20 cumulative floor, atomic creator royalties, and >4h abandoned recovery', async () => {
    await store.claimPromo(owner, 'id-stream', 'claim-stream'); // 1_000_000 promo
    // Rate: 30_000 atomics / 60s = 500 atomics/sec, 180s song -> 90_000 max
    await store.reserveAuto(owner, 'crd:stream-1', 90_000n, '/api/songs/s1/stream', creator);
    await store.tx((c) =>
      c.query('UPDATE credit_holds SET context=$3 WHERE environment=$1 AND id=$2', [
        'sandbox',
        'crd:stream-1',
        JSON.stringify({
          kind: 'stream',
          songId: 's1',
          creator,
          rate: '30000',
          durationMs: 180_000,
          acceptedMs: 0,
          network: 'credits',
          startedAt: Date.now(),
        }),
      ]),
    );

    // 10 tiny 0.002s increments = 1 atomic each -> cumulative floor guarantees exact 8 atomics (80%) for creator!
    let creatorDeltaSum = 0n;
    for (let i = 1; i <= 10; i++) {
      const res = await store.settleCreditStreamCheckpoint({
        holdId: 'crd:stream-1',
        owner,
        songId: 's1',
        listenedSeconds: i * 0.002,
      });
      creatorDeltaSum += BigInt(res.creatorDeltaWei);
    }
    expect(creatorDeltaSum).toBe(8n);

    // Terminal at 60s -> total 30_000 billed, 24_000 creator royalties, 60_000 released back to buyer
    const finalRes = await store.settleCreditStreamCheckpoint({
      holdId: 'crd:stream-1',
      owner,
      songId: 's1',
      listenedSeconds: 60,
      terminal: true,
    });
    expect(finalRes).toMatchObject({
      status: 'confirmed',
      acceptedListenedSeconds: 60,
      billedWei: '30000',
      creatorRoyaltiesWei: '24000',
      closed: true,
    });

    expect((await store.getAccountBalance('sandbox', creator, 'royalties')).available).toBe(24_000n);
    expect((await store.getAccountBalance('sandbox', owner, 'promo')).available).toBe(970_000n);

    // Post-close higher checkpoint rejects with 409
    await expect(
      store.settleCreditStreamCheckpoint({ holdId: 'crd:stream-1', owner, songId: 's1', listenedSeconds: 80 }),
    ).rejects.toMatchObject({ statusCode: 409 });

    // Abandoned >4h hold recovery releases unused remainder
    await store.reserveAuto(owner, 'crd:stream-old', 50_000n, '/api/songs/s2/stream', creator);
    await store.tx((c) =>
      c.query('UPDATE credit_holds SET context=$3 WHERE environment=$1 AND id=$2', [
        'sandbox',
        'crd:stream-old',
        JSON.stringify({
          kind: 'stream',
          songId: 's2',
          creator,
          rate: '30000',
          durationMs: 100_000,
          acceptedMs: 0,
          startedAt: Date.now() - ABANDONED_STREAM_HOLD_MS - 60_000,
        }),
      ]),
    );
    expect(await store.recoverAbandonedStreamHolds()).toBe(1);
    expect((await store.getAccountBalance('sandbox', owner, 'promo')).available).toBe(970_000n);
  });

  it('settleAtomic debits buyer in promo -> card -> royalties order and mints creator royalties atomically in same tx', async () => {
    await store.claimPromo(owner, 'id-atomic', 'claim-atomic'); // 1M promo
    await store.mintLot({ env: 'sandbox', id: 'card-a', owner, captureId: 'card-a', amount: 24_000_000n, source: 'card' });

    const settled = await store.settleAtomic({
      id: 'lic:testnet:song-1:' + owner,
      buyerOwner: owner,
      creatorOwner: creator,
      grossAtomics: 25_000_000n,
      creatorAtomics: 20_000_000n,
      kind: 'license-purchase',
    });
    expect(settled).toMatchObject({
      settled: true,
      primarySource: 'promo',
      sourcesUsed: { promo: '1000000', card: '24000000' },
      grossAtomics: '25000000',
      creatorAtomics: '20000000',
      platformAtomics: '5000000',
      buyerAvailableAtomics: '0',
      creatorRoyaltiesAtomics: '20000000',
    });

    // Idempotent replay does not double-debit or double-mint
    const replay = await store.settleAtomic({
      id: 'lic:testnet:song-1:' + owner,
      buyerOwner: owner,
      creatorOwner: creator,
      grossAtomics: 25_000_000n,
      creatorAtomics: 20_000_000n,
      kind: 'license-purchase',
    });
    expect(replay.settled).toBe(false);
    expect((await store.getAccountBalance('sandbox', creator, 'royalties')).available).toBe(20_000_000n);

    // Self-settlement rejected with 409
    await expect(
      store.settleAtomic({
        id: 'self-op',
        buyerOwner: creator,
        creatorOwner: creator,
        grossAtomics: 1_000_000n,
        creatorAtomics: 800_000n,
      }),
    ).rejects.toMatchObject({ statusCode: 409 });
  });

  it('prevents concurrent reservations from overspending and isolates sandbox from live', async () => {
    await store.claimPromo(owner, 'identity-hash-1', 'claim-1');
    const results = await Promise.allSettled([
      store.reserveAuto(owner, 'op-a', 700000n, 'generate'),
      store.reserveAuto(owner, 'op-b', 700000n, 'generate'),
    ]);
    expect(results.filter((r) => r.status === 'fulfilled')).toHaveLength(1);
    expect((await store.balance(owner, 'identity-hash-1')).promo).toMatchObject({
      availableAtomics: '300000',
      reservedAtomics: '700000',
    });
    expect((await new CreditStore(store.pool, 'live').balance(owner, 'identity-hash-1')).promo.availableAtomics).toBe('0');
  });

  it('tracks platform_ledger (100% service ops, 20% streams & licenses, 0% promo) and platform_fees accurately for payout sweeps', async () => {
    const notified: string[] = [];
    setPlatformRevenueListener((env) => notified.push(env));
    try {
      await store.claimPromo(owner, 'id-plat', 'claim-plat'); // 1_000_000 promo (free)
      await store.mintLot({ env: 'sandbox', id: 'card-p', owner, captureId: 'card-p', amount: 20_000_000n, source: 'card' });

      // 1. Reserve 2_000_000 (1M promo + 1M card) and settleHoldAtomic -> only 1M fiat card accrues 100% as 'service'
      await store.reserveAuto(owner, 'op-svc-1', 2_000_000n, '/api/vibe');
      await store.settleHoldAtomic(owner, 'op-svc-1', 2_000_000n);

      // 2. Reserve 3_000_000 card and commit full hold -> 3M accrues 100% as 'service'
      await store.reserveAuto(owner, 'op-svc-2', 3_000_000n, '/api/generate');
      await store.commit(owner, 'op-svc-2', 3_000_000n);

      // 3. Stream checkpoint billed from card (100_000 card): 80k creator royalty + 20k platform 'stream_fee'
      await store.reserveAuto(owner, 'crd:plat-stream', 100_000n, '/api/songs/s1/stream', creator);
      await store.tx((c) =>
        c.query('UPDATE credit_holds SET context=$3 WHERE environment=$1 AND id=$2', [
          'sandbox',
          'crd:plat-stream',
          JSON.stringify({
            kind: 'stream',
            songId: 's1',
            creator,
            rate: '60000',
            durationMs: 120_000,
            acceptedMs: 0,
            network: 'credits',
            startedAt: Date.now(),
          }),
        ]),
      );
      await store.settleCreditStreamCheckpoint({
        holdId: 'crd:plat-stream',
        owner,
        songId: 's1',
        listenedSeconds: 100,
        terminal: true,
      });

      // 4. Atomic credit license from card (10_000_000 card): 8M creator royalty + 2M platform 'license_fee'
      await store.settleAtomic({
        id: 'lic:plat:song-1',
        buyerOwner: owner,
        creatorOwner: creator,
        grossAtomics: 10_000_000n,
        creatorAtomics: 8_000_000n,
        kind: 'license-purchase',
      });

      // 5. Direct card license 20% fee via recordPlatformRevenue (idempotent) + Managed Payments non-tax fee
      expect(await store.recordPlatformRevenue('sandbox', 'license_fee:direct-1', 'license_fee', 500_000n)).toBe(true);
      expect(await store.recordPlatformRevenue('sandbox', 'license_fee:direct-1', 'license_fee', 500_000n)).toBe(false);
      expect(await store.recordPlatformFee('sandbox', 'fee:cs_1', 142)).toBe(true);
      expect(await store.recordPlatformFee('sandbox', 'fee:cs_1', 142)).toBe(false);

      const metrics = await store.getPlatformTreasuryMetrics('sandbox');
      // earnedAtomics = 1_000_000 (svc1) + 3_000_000 (svc2) + 20_000 (stream) + 2_000_000 (lic) + 500_000 (direct lic) = 6_520_000
      expect(metrics.earnedAtomics).toBe(6_520_000n);
      expect(metrics.feesEurCents).toBe(142);
      // creatorLiabilityAtomics = 80_000 (stream) + 8_000_000 (lic) = 8_080_000
      expect(metrics.creatorLiabilityAtomics).toBe(8_080_000n);
      expect(notified.length).toBeGreaterThanOrEqual(5);
    } finally {
      setPlatformRevenueListener(null);
    }
  });
});
