import { PGlite } from '@electric-sql/pglite';
import { beforeEach, afterEach, describe, expect, it } from 'vitest';
import { CreditStore, type CreditPool } from '../../credits/store.js';

const owner = '0x1111111111111111111111111111111111111111';
const other = '0x2222222222222222222222222222222222222222';
let db: PGlite, store: CreditStore;

beforeEach(async () => {
  db = new PGlite();
  await db.waitReady;
  let previous = Promise.resolve();
  const pool: CreditPool = {
    connect: async () => {
      const wait = previous;
      let release!: () => void;
      previous = new Promise<void>((done) => { release = done; });
      await wait;
      return { query: (sql, values) => db.query(sql, values), release };
    },
  };
  store = new CreditStore(pool, 'sandbox');
  await store.migrate();
});

afterEach(async () => { await db.close(); });

describe('Welcome Promo Credits Store (Studio-only)', () => {
  it('claims Welcome Credits once per user/identity and keeps card pool at zero', async () => {
    const claimed = await store.claimPromo(owner, 'identity-hash-1', 'claim-1');
    expect(claimed.availableAtomics).toBe('0');
    expect(claimed.promo).toMatchObject({
      claimed: true,
      availableAtomics: '1000000',
      reservedAtomics: '0',
      spentAtomics: '0',
    });
    await expect(store.claimPromo(owner, 'identity-hash-1', 'claim-2')).rejects.toMatchObject({ statusCode: 409 });
    await expect(store.claimPromo(other, 'identity-hash-1', 'claim-3')).rejects.toMatchObject({ statusCode: 409 });
  });

  it('reserves from promo balance and returns unused amount on release', async () => {
    await store.claimPromo(owner, 'identity-hash-1', 'claim-1');
    await store.reserve(owner, 'promo', 'generation-a', 50000n, 'generate');
    await store.reserve(owner, 'promo', 'generation-a', 50000n, 'generate');
    expect((await store.balance(owner, 'identity-hash-1')).promo).toMatchObject({
      availableAtomics: '950000',
      reservedAtomics: '50000',
    });
    await store.commit(owner, 'generation-a', 30000n);
    await store.release(owner, 'generation-a');
    await store.release(owner, 'generation-a');
    expect((await store.balance(owner, 'identity-hash-1')).promo).toMatchObject({
      availableAtomics: '970000',
      reservedAtomics: '0',
      spentAtomics: '30000',
    });
  });

  it('prevents concurrent reservations from overspending promo balance', async () => {
    await store.claimPromo(owner, 'identity-hash-1', 'claim-1');
    const results = await Promise.allSettled([
      store.reserve(owner, 'promo', 'op-a', 700000n, 'generate'),
      store.reserve(owner, 'promo', 'op-b', 700000n, 'generate'),
    ]);
    expect(results.filter((r) => r.status === 'fulfilled')).toHaveLength(1);
    expect((await store.balance(owner, 'identity-hash-1')).promo).toMatchObject({
      availableAtomics: '300000',
      reservedAtomics: '700000',
    });
  });

  it('rejects non-promo sources and rejects promo for streaming/licenses', async () => {
    await store.claimPromo(owner, 'identity-hash-1', 'claim-1');
    await expect(store.reserve(owner, 'card' as any, 'card-attempt', 50000n, 'generate')).rejects.toMatchObject({ statusCode: 400 });
    await expect(store.reserve(owner, 'promo', 'stream-attempt', 30000n, 'stream:song-a', other)).rejects.toMatchObject({ statusCode: 402 });
  });

  it('records completed card top-up operations idempotently without minting Postgres credits', async () => {
    await db.query("INSERT INTO credit_accounts(environment,owner) VALUES('sandbox',$1) ON CONFLICT DO NOTHING", [owner]);
    await db.query("INSERT INTO credit_operations(environment,id,owner,kind,amount) VALUES('sandbox','buy-1',$1,'purchase','10000000')", [owner]);
    await Promise.all([
      store.completeOperation(owner, 'buy-1', 'capture-1', { txHash: '0xabc' }),
      store.completeOperation(owner, 'buy-1', 'capture-1', { txHash: '0xabc' }),
    ]);
    const op = (await db.query("SELECT * FROM credit_operations WHERE id='buy-1'")).rows[0] as any;
    expect(op.status).toBe('completed');
    expect(op.capture_id).toBe('capture-1');
    expect((await store.balance(owner)).availableAtomics).toBe('0');
    await expect(store.completeOperation(other, 'buy-1', 'capture-1')).rejects.toMatchObject({ statusCode: 404 });
  });

  it('isolates sandbox promo balances from live', async () => {
    await store.claimPromo(owner, 'identity-hash-1', 'claim-1');
    expect((await new CreditStore(store.pool, 'live').balance(owner, 'identity-hash-1')).promo.availableAtomics).toBe('0');
  });

  it('reclaims legacy allocated promo credit_lots back into available during migrate()', async () => {
    await store.claimPromo(owner, 'identity-hash-1', 'claim-1');
    await db.query("UPDATE credit_lots SET available = 300000, allocated = 700000 WHERE owner = $1 AND id LIKE 'promo:%'", [owner]);
    await store.migrate();
    expect((await store.balance(owner, 'identity-hash-1')).promo.availableAtomics).toBe('1000000');
  });
});
