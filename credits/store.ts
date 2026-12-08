import { Pool as NeonPool, neonConfig } from '@neondatabase/serverless';
import ws from 'ws';
import { cacheDel, cacheGet, cacheSet, singleFlight } from '../databases/cache.js';
import { getNetworkMode } from '../broker/chains.js';
import { valkey } from '../broker/valkey.js';

const schema = `
CREATE TABLE IF NOT EXISTS credit_accounts (environment text NOT NULL,owner text NOT NULL,available bigint NOT NULL DEFAULT 0 CHECK(available>=0),spent bigint NOT NULL DEFAULT 0 CHECK(spent>=0),suspended bigint NOT NULL DEFAULT 0 CHECK(suspended>=0),PRIMARY KEY(environment,owner));
CREATE TABLE IF NOT EXISTS credit_holds (environment text NOT NULL,id text NOT NULL,session_id text NOT NULL DEFAULT 'pool',owner text,credit_source text NOT NULL DEFAULT 'card',maximum bigint NOT NULL CHECK(maximum>0),charged bigint NOT NULL DEFAULT 0 CHECK(charged>=0),closed boolean NOT NULL DEFAULT false,resource text NOT NULL,creator text,context jsonb,created_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(environment,id),CHECK(charged<=maximum));
CREATE TABLE IF NOT EXISTS credit_postings (environment text NOT NULL,id text NOT NULL,owner text NOT NULL,amount bigint NOT NULL,kind text NOT NULL,created_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(environment,id));
CREATE TABLE IF NOT EXISTS credit_operations (environment text NOT NULL,id text NOT NULL,owner text NOT NULL,kind text NOT NULL,amount bigint NOT NULL,status text NOT NULL DEFAULT 'pending',order_id text,capture_id text,context jsonb NOT NULL DEFAULT '{}',created_at timestamptz NOT NULL DEFAULT now(),updated_at timestamptz NOT NULL DEFAULT now(),attempts integer NOT NULL DEFAULT 0,last_error text,PRIMARY KEY(environment,id),UNIQUE(environment,capture_id),UNIQUE(environment,order_id));
CREATE TABLE IF NOT EXISTS credit_lots (environment text NOT NULL,id text NOT NULL,owner text NOT NULL,capture_id text NOT NULL,amount bigint NOT NULL CHECK(amount>0),available bigint NOT NULL DEFAULT 0 CHECK(available>=0),allocated bigint NOT NULL DEFAULT 0 CHECK(allocated>=0),reserved bigint NOT NULL DEFAULT 0 CHECK(reserved>=0),spent bigint NOT NULL DEFAULT 0 CHECK(spent>=0),refund_pending bigint NOT NULL DEFAULT 0 CHECK(refund_pending>=0),refunded bigint NOT NULL DEFAULT 0 CHECK(refunded>=0),suspended bigint NOT NULL DEFAULT 0 CHECK(suspended>=0),reversed bigint NOT NULL DEFAULT 0 CHECK(reversed>=0),disputed boolean NOT NULL DEFAULT false,created_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(environment,id),UNIQUE(environment,capture_id),CHECK(amount=available+allocated+reserved+spent+refund_pending+refunded+suspended+reversed));
CREATE TABLE IF NOT EXISTS credit_hold_lots (environment text NOT NULL,hold_id text NOT NULL,lot_id text NOT NULL,remaining bigint NOT NULL CHECK(remaining>=0),PRIMARY KEY(environment,hold_id,lot_id));
CREATE TABLE IF NOT EXISTS credit_events (environment text NOT NULL,id text NOT NULL,payload jsonb NOT NULL,processed boolean NOT NULL DEFAULT false,created_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(environment,id));
`;

const fail = (message: string, statusCode = 409) => Object.assign(new Error(message), { statusCode });
const identifier = (value: string) => {
  if (!value || value.length > 128) throw fail('Invalid operation identifier', 400);
};
const positive = (value: bigint) => {
  if (value <= 0n || value > 999999999999999999n) throw fail('Invalid atomic amount', 400);
};

export interface Connection {
  query(sql: string, values?: unknown[]): Promise<{ rows: any[]; rowCount?: number | null }>;
  release(): void;
}
export interface Pool {
  connect(): Promise<Connection>;
  end?(): Promise<void>;
}
export type Source = 'promo';
export const PROMO_CAMPAIGN_ID = 'promo:welcome-100';
export const PROMO_MAX_CLAIMS = 1000;
export const PROMO_AMOUNT_ATOMICS = 1_000_000n;

export interface Promo {
  eligible: boolean;
  claimed: boolean;
  remaining: number;
  maxClaims: number;
  amountAtomics: string;
  availableAtomics: string;
  reservedAtomics: string;
  spentAtomics: string;
  reason?: 'claimed' | 'identity_required' | 'exhausted';
}

export interface Balance {
  availableAtomics: string;
  reservedAtomics: string;
  spentAtomics: string;
  suspendedAtomics: string;
  promo: Promo;
}

const SNAPSHOT_L2_TTL_SEC = 120;
const SNAPSHOT_L1_TTL_MS = 15_000;
const PROMO_COUNT_L2_TTL_SEC = 60;
const PROMO_COUNT_L1_TTL_MS = 15_000;

export class CreditStore {
  constructor(public readonly pool: Pool, public readonly environment: 'sandbox' | 'live') {}

  private promoCountKey(): string {
    return `cr:promo:${this.environment}`;
  }

  private ownerSnapKey(owner: string): string {
    return `cr:snap:${this.environment}:${owner.toLowerCase()}`;
  }

  hotAvailKey(owner: string): string {
    return `credits:avail:${this.environment}:${owner.toLowerCase()}`;
  }

  async invalidateOwner(owner: string, invalidatePromoCount = false): Promise<void> {
    const keys = [this.ownerSnapKey(owner)];
    if (invalidatePromoCount) keys.push(this.promoCountKey());
    await cacheDel(...keys);
    if (!process.env.VITEST && typeof valkey?.del === 'function') {
      void valkey.del(this.hotAvailKey(owner)).catch((err) => {
        console.warn('[CreditStore] Failed to invalidate hot Valkey balance key:', err instanceof Error ? err.message : String(err));
      });
    }
  }

  async tx<T>(run: (connection: Connection) => Promise<T>): Promise<T> {
    const connection = await this.pool.connect();
    try {
      await connection.query('BEGIN');
      const result = await run(connection);
      await connection.query('COMMIT');
      return result;
    } catch (error) {
      await connection.query('ROLLBACK');
      throw error;
    } finally {
      connection.release();
    }
  }

  async migrate(): Promise<void> {
    await this.tx(async (c) => {
      await c.query('SELECT pg_advisory_xact_lock($1)', [20261001]);
      for (const statement of schema.split(';').filter((part) => part.trim())) {
        await c.query(statement);
      }
      await c.query('ALTER TABLE credit_holds ADD COLUMN IF NOT EXISTS owner text');
      await c.query("ALTER TABLE credit_holds ADD COLUMN IF NOT EXISTS credit_source text NOT NULL DEFAULT 'card'");
      await c.query("ALTER TABLE credit_holds ALTER COLUMN session_id SET DEFAULT 'pool'");
      await c.query('ALTER TABLE credit_holds DROP CONSTRAINT IF EXISTS credit_holds_environment_session_id_fkey');
      await c.query(
        "CREATE INDEX IF NOT EXISTS credit_holds_open_task_idx ON credit_holds (environment, (context->>'taskId')) WHERE NOT closed AND credit_source = 'promo'",
      );
      await c.query(
        "CREATE INDEX IF NOT EXISTS credit_holds_open_recovery_idx ON credit_holds (environment, created_at) WHERE NOT closed AND credit_source = 'promo' AND owner IS NOT NULL",
      );
      await c.query(
        'CREATE INDEX IF NOT EXISTS credit_lots_owner_avail_idx ON credit_lots (environment, owner, created_at, id) WHERE available > 0',
      );
      await c.query(
        'CREATE INDEX IF NOT EXISTS credit_hold_lots_hold_idx ON credit_hold_lots (environment, hold_id)',
      );
      await c.query(
        "CREATE INDEX IF NOT EXISTS credit_ops_pending_idx ON credit_operations (environment, updated_at, created_at) WHERE kind = 'purchase' AND status = 'pending'",
      );
    });
  }

  private async account(c: Connection, owner: string) {
    await c.query('INSERT INTO credit_accounts(environment,owner) VALUES($1,$2) ON CONFLICT DO NOTHING', [
      this.environment,
      owner,
    ]);
    return (
      await c.query('SELECT * FROM credit_accounts WHERE environment=$1 AND owner=$2 FOR UPDATE', [
        this.environment,
        owner,
      ])
    ).rows[0];
  }

  private async posting(c: Connection, owner: string, id: string, amount: bigint, kind: string) {
    const result = await c.query(
      'INSERT INTO credit_postings(environment,id,owner,amount,kind) VALUES($1,$2,$3,$4,$5) ON CONFLICT DO NOTHING RETURNING id',
      [this.environment, id, owner, String(amount), kind],
    );
    if (result.rows.length) return true;
    const previous = (
      await c.query('SELECT * FROM credit_postings WHERE environment=$1 AND id=$2', [this.environment, id])
    ).rows[0];
    if (previous.owner !== owner || String(previous.amount) !== String(amount) || previous.kind !== kind) {
      throw fail('Operation replay mismatch');
    }
    return false;
  }

  private async getPromoRemaining(c: Connection): Promise<number> {
    const key = this.promoCountKey();
    const hit = await cacheGet<number>(key, PROMO_COUNT_L1_TTL_MS);
    if (hit !== undefined) return hit;
    const countRow = (
      await c.query('SELECT count(*)::int AS count FROM credit_lots WHERE environment=$1 AND id LIKE $2', [
        this.environment,
        `${PROMO_CAMPAIGN_ID}:%`,
      ])
    ).rows[0];
    const remaining = Math.max(0, PROMO_MAX_CLAIMS - Number(countRow?.count ?? 0));
    await cacheSet(key, remaining, PROMO_COUNT_L2_TTL_SEC, PROMO_COUNT_L1_TTL_MS);
    return remaining;
  }

  async publicPromoRemaining(): Promise<number> {
    const key = this.promoCountKey();
    const hit = await cacheGet<number>(key, PROMO_COUNT_L1_TTL_MS);
    if (hit !== undefined) return hit;
    return singleFlight(`sf:${key}`, async () => {
      const conn = await this.pool.connect();
      try {
        return await this.getPromoRemaining(conn);
      } finally {
        conn.release();
      }
    });
  }

  async publicPromoStatus(): Promise<Promo> {
    const remaining = await this.publicPromoRemaining();
    return {
      eligible: remaining > 0,
      claimed: false,
      remaining,
      maxClaims: PROMO_MAX_CLAIMS,
      amountAtomics: String(PROMO_AMOUNT_ATOMICS),
      availableAtomics: '0',
      reservedAtomics: '0',
      spentAtomics: '0',
      ...(remaining <= 0 ? { reason: 'exhausted' } : {}),
    };
  }

  private async promoStatus(c: Connection, owner: string, identityHash?: string | null): Promise<Promo> {
    const remaining = await this.getPromoRemaining(c);
    const maxClaims = PROMO_MAX_CLAIMS;
    const lotId = `${PROMO_CAMPAIGN_ID}:${owner}`;
    const claimedRow = identityHash
      ? (
          await c.query('SELECT id FROM credit_lots WHERE environment=$1 AND (id=$2 OR capture_id=$3) LIMIT 1', [
            this.environment,
            lotId,
            `${PROMO_CAMPAIGN_ID}:${identityHash}`,
          ])
        ).rows[0]
      : (
          await c.query('SELECT id FROM credit_lots WHERE environment=$1 AND id=$2 LIMIT 1', [
            this.environment,
            lotId,
          ])
        ).rows[0];
    const claimed = Boolean(claimedRow);
    const amountAtomics = String(PROMO_AMOUNT_ATOMICS);
    const totals = (
      await c.query(
        "SELECT coalesce(sum(available),0)::text AS available,coalesce(sum(reserved),0)::text AS reserved,coalesce(sum(spent),0)::text AS spent FROM credit_lots WHERE environment=$1 AND owner=$2 AND id LIKE 'promo:%' AND NOT disputed",
        [this.environment, owner],
      )
    ).rows[0];
    const balances = {
      availableAtomics: totals?.available ?? '0',
      reservedAtomics: totals?.reserved ?? '0',
      spentAtomics: totals?.spent ?? '0',
    };
    if (claimed) return { eligible: false, claimed: true, remaining, maxClaims, amountAtomics, ...balances, reason: 'claimed' };
    if (remaining <= 0) return { eligible: false, claimed: false, remaining: 0, maxClaims, amountAtomics, ...balances, reason: 'exhausted' };
    return { eligible: true, claimed: false, remaining, maxClaims, amountAtomics, ...balances };
  }

  private async balanceInConnection(c: Connection, owner: string, identityHash?: string | null): Promise<Balance> {
    const promo = await this.promoStatus(c, owner, identityHash);
    return {
      availableAtomics: '0',
      reservedAtomics: '0',
      spentAtomics: '0',
      suspendedAtomics: '0',
      promo,
    };
  }

  async balance(owner: string, identityHash?: string | null): Promise<Balance> {
    const key = this.ownerSnapKey(owner);
    const hit = await cacheGet<Balance>(key, SNAPSHOT_L1_TTL_MS);
    if (hit) return hit;
    return singleFlight(`sf:${key}`, async () => {
      const balance = await this.tx((c) => this.balanceInConnection(c, owner, identityHash));
      await cacheSet(key, balance, SNAPSHOT_L2_TTL_SEC, SNAPSHOT_L1_TTL_MS);
      return balance;
    });
  }

  async claimPromo(owner: string, identityHash: string | null | undefined, key: string): Promise<Balance> {
    identifier(key);
    if (!identityHash) throw fail('A verified email or social account is required to claim Campaign Credits', 403);
    const balance = await this.tx(async (c) => {
      await c.query('SELECT pg_advisory_xact_lock($1)', [20261000]);
      await this.account(c, owner);
      const lotId = `${PROMO_CAMPAIGN_ID}:${owner}`;
      const captureId = `${PROMO_CAMPAIGN_ID}:${identityHash}`;
      const existing = (
        await c.query('SELECT * FROM credit_lots WHERE environment=$1 AND (id=$2 OR capture_id=$3) LIMIT 1', [
          this.environment,
          lotId,
          captureId,
        ])
      ).rows[0];
      if (existing) throw fail('Campaign Credits already claimed', 409);
      const countRow = (
        await c.query('SELECT count(*)::int AS count FROM credit_lots WHERE environment=$1 AND id LIKE $2', [
          this.environment,
          `${PROMO_CAMPAIGN_ID}:%`,
        ])
      ).rows[0];
      if (Number(countRow?.count ?? 0) >= PROMO_MAX_CLAIMS) {
        throw fail('Campaign Credits exhausted (first 1,000 users reached)', 409);
      }
      if (await this.posting(c, owner, `capture:${captureId}`, PROMO_AMOUNT_ATOMICS, 'promo')) {
        await c.query(
          'INSERT INTO credit_lots(environment,id,owner,capture_id,amount,available) VALUES($1,$2,$3,$4,$5,$5)',
          [this.environment, lotId, owner, captureId, String(PROMO_AMOUNT_ATOMICS)],
        );
        await c.query('UPDATE credit_accounts SET available=available+$3 WHERE environment=$1 AND owner=$2', [
          this.environment,
          owner,
          String(PROMO_AMOUNT_ATOMICS),
        ]);
      } else {
        throw fail('Campaign Credits already claimed', 409);
      }
      return this.balanceInConnection(c, owner, identityHash);
    });
    await this.invalidateOwner(owner, true);
    return balance;
  }

  async reserve(owner: string, source: Source, id: string, maximum: bigint, resource: string, creator?: string) {
    positive(maximum);
    identifier(id);
    if (source !== 'promo') {
      throw fail('Only Welcome Credits (promo) are supported in the credits store', 400);
    }
    if (creator) {
      throw fail("Promo credits can't be used for Streaming and Licenses. Use your free credits to generate and edit your songs!", 402);
    }
    const hold = await this.tx(async (c) => {
      await this.account(c, owner);
      const existing = (
        await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2', [this.environment, id])
      ).rows[0];
      if (existing) {
        if (
          existing.owner !== owner ||
          existing.credit_source !== source ||
          String(existing.maximum) !== String(maximum) ||
          existing.resource !== resource ||
          (existing.creator || undefined) !== creator
        ) {
          throw fail('Operation reservation replay mismatch');
        }
        if (existing.closed) {
          if (BigInt(existing.charged) > 0n || existing.context) {
            throw fail('Operation reservation replay mismatch');
          }
          await c.query('DELETE FROM credit_hold_lots WHERE environment=$1 AND hold_id=$2', [this.environment, id]);
          await c.query('DELETE FROM credit_postings WHERE environment=$1 AND id=$2', [
            this.environment,
            `release:${id}`,
          ]);
          await c.query('DELETE FROM credit_holds WHERE environment=$1 AND id=$2', [this.environment, id]);
        } else {
          return { ...existing, created: false };
        }
      }

      const lots = (
        await c.query(
          "SELECT * FROM credit_lots WHERE environment=$1 AND owner=$2 AND available>0 AND NOT disputed AND id LIKE 'promo:%' ORDER BY created_at,id FOR UPDATE",
          [this.environment, owner],
        )
      ).rows;

      const holdRow = (
        await c.query(
          'INSERT INTO credit_holds(environment,id,session_id,owner,credit_source,maximum,resource,creator) VALUES($1,$2,$3,$4,$3,$5,$6,$7) RETURNING *',
          [this.environment, id, source, owner, String(maximum), resource, null],
        )
      ).rows[0];

      let remaining = maximum;
      for (const lot of lots) {
        const take = BigInt(lot.available) < remaining ? BigInt(lot.available) : remaining;
        if (!take) break;
        await c.query(
          'UPDATE credit_lots SET available=available-$3,reserved=reserved+$3 WHERE environment=$1 AND id=$2',
          [this.environment, lot.id, String(take)],
        );
        await c.query(
          'INSERT INTO credit_hold_lots(environment,hold_id,lot_id,remaining) VALUES($1,$2,$3,$4)',
          [this.environment, id, lot.id, String(take)],
        );
        remaining -= take;
      }

      if (remaining > 0n) {
        throw fail('Insufficient available Welcome Credits', 402);
      }

      await c.query('UPDATE credit_accounts SET available=available-$3 WHERE environment=$1 AND owner=$2', [
        this.environment,
        owner,
        String(maximum),
      ]);
      return { ...holdRow, created: true };
    });
    await this.invalidateOwner(owner);
    return hold;
  }

  private async hold(c: Connection, owner: string, id: string) {
    await this.account(c, owner);
    const hold = (
      await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2 AND owner=$3 FOR UPDATE', [
        this.environment,
        id,
        owner,
      ])
    ).rows[0];
    if (!hold) throw fail('Unknown operation reservation', 404);
    return hold;
  }

  async commit(owner: string, id: string, amount: bigint) {
    if (amount < 0n) throw fail('Invalid charge', 400);
    const result = await this.tx(async (c) => {
      const hold = await this.hold(c, owner, id);
      const previous = BigInt(hold.charged);
      if (amount <= previous) return { billedWei: String(previous), deltaWei: '0' };
      if (hold.closed || amount > BigInt(hold.maximum)) throw fail('Charge exceeds reservation');
      const delta = amount - previous;
      if (!(await this.posting(c, owner, `charge:${id}:${amount}`, delta, 'service-charge'))) {
        throw fail('Charge posting mismatch');
      }
      const lots = (
        await c.query(
          'SELECT * FROM credit_hold_lots WHERE environment=$1 AND hold_id=$2 AND remaining>0 ORDER BY lot_id FOR UPDATE',
          [this.environment, id],
        )
      ).rows;
      let remaining = delta;
      for (const lot of lots) {
        const take = BigInt(lot.remaining) < remaining ? BigInt(lot.remaining) : remaining;
        if (!take) break;
        await c.query(
          'UPDATE credit_lots SET reserved=reserved-$3,spent=spent+$3 WHERE environment=$1 AND id=$2',
          [this.environment, lot.lot_id, String(take)],
        );
        await c.query(
          'UPDATE credit_hold_lots SET remaining=remaining-$4 WHERE environment=$1 AND hold_id=$2 AND lot_id=$3',
          [this.environment, id, lot.lot_id, String(take)],
        );
        remaining -= take;
      }
      if (remaining > 0n) throw fail('Charge attribution missing');
      await c.query('UPDATE credit_accounts SET spent=spent+$3 WHERE environment=$1 AND owner=$2', [
        this.environment,
        owner,
        String(delta),
      ]);
      await c.query('UPDATE credit_holds SET charged=$3 WHERE environment=$1 AND id=$2', [
        this.environment,
        id,
        String(amount),
      ]);
      return { billedWei: String(amount), deltaWei: String(delta) };
    });
    await this.invalidateOwner(owner);
    return result;
  }

  async release(owner: string, id: string) {
    await this.tx(async (c) => {
      const hold = await this.hold(c, owner, id);
      if (hold.closed) return;
      const amount = BigInt(hold.maximum) - BigInt(hold.charged);
      if (!(await this.posting(c, owner, `release:${id}`, amount, 'service-release'))) return;
      const lots = (
        await c.query(
          'SELECT * FROM credit_hold_lots WHERE environment=$1 AND hold_id=$2 AND remaining>0 FOR UPDATE',
          [this.environment, id],
        )
      ).rows;
      for (const lot of lots) {
        await c.query(
          'UPDATE credit_lots SET reserved=reserved-$3,available=available+$3 WHERE environment=$1 AND id=$2',
          [this.environment, lot.lot_id, String(lot.remaining)],
        );
      }
      await c.query('UPDATE credit_hold_lots SET remaining=0 WHERE environment=$1 AND hold_id=$2', [
        this.environment,
        id,
      ]);
      if (amount > 0n) {
        await c.query('UPDATE credit_accounts SET available=available+$3 WHERE environment=$1 AND owner=$2', [
          this.environment,
          owner,
          String(amount),
        ]);
      }
      await c.query('UPDATE credit_holds SET closed=true WHERE environment=$1 AND id=$2', [this.environment, id]);
    });
    await this.invalidateOwner(owner);
  }

  /**
   * Single-transaction atomic settlement (commit + release remaining + close hold)
   * collapsing 4 sequential NeonPool round-trips into 1 atomic TX.
   */
  async settleHoldAtomic(owner: string, id: string, finalAmountWei?: bigint): Promise<void> {
    await this.tx(async (c) => {
      await this.account(c, owner);
      const hold = (
        await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2 AND owner=$3 FOR UPDATE', [
          this.environment,
          id,
          owner,
        ])
      ).rows[0];
      if (!hold || hold.closed) return;

      const maximum = BigInt(hold.maximum);
      const previous = BigInt(hold.charged);
      const target =
        finalAmountWei === undefined
          ? maximum
          : finalAmountWei < 0n
            ? 0n
            : finalAmountWei > maximum
              ? maximum
              : finalAmountWei;

      const delta = target > previous ? target - previous : 0n;
      const lots = (
        await c.query(
          'SELECT * FROM credit_hold_lots WHERE environment=$1 AND hold_id=$2 AND remaining>0 ORDER BY lot_id FOR UPDATE',
          [this.environment, id],
        )
      ).rows;

      if (delta > 0n) {
        if (await this.posting(c, owner, `charge:${id}:${target}`, delta, 'service-charge')) {
          let toSpend = delta;
          for (const lot of lots) {
            const lotRem = BigInt(lot.remaining);
            const take = lotRem < toSpend ? lotRem : toSpend;
            if (!take) break;
            lot.remaining = String(lotRem - take);
            await c.query(
              'UPDATE credit_lots SET reserved=reserved-$3,spent=spent+$3 WHERE environment=$1 AND id=$2',
              [this.environment, lot.lot_id, String(take)],
            );
            toSpend -= take;
          }
          await c.query('UPDATE credit_accounts SET spent=spent+$3 WHERE environment=$1 AND owner=$2', [
            this.environment,
            owner,
            String(delta),
          ]);
          await c.query('UPDATE credit_holds SET charged=$3 WHERE environment=$1 AND id=$2', [
            this.environment,
            id,
            String(target),
          ]);
        }
      }

      const finalCharged = target > previous ? target : previous;
      const toRelease = maximum - finalCharged;
      if (await this.posting(c, owner, `release:${id}`, toRelease, 'service-release')) {
        for (const lot of lots) {
          const lotRem = BigInt(lot.remaining);
          if (lotRem <= 0n) continue;
          await c.query(
            'UPDATE credit_lots SET reserved=reserved-$3,available=available+$3 WHERE environment=$1 AND id=$2',
            [this.environment, lot.lot_id, String(lotRem)],
          );
        }
        await c.query('UPDATE credit_hold_lots SET remaining=0 WHERE environment=$1 AND hold_id=$2', [
          this.environment,
          id,
        ]);
        if (toRelease > 0n) {
          await c.query('UPDATE credit_accounts SET available=available+$3 WHERE environment=$1 AND owner=$2', [
            this.environment,
            owner,
            String(toRelease),
          ]);
        }
        await c.query('UPDATE credit_holds SET closed=true WHERE environment=$1 AND id=$2', [this.environment, id]);
      }
    });
    await this.invalidateOwner(owner);
  }

  async completeOperation(owner: string, id: string, captureId: string, contextPatch?: Record<string, unknown>) {
    await this.tx(async (c) => {
      await this.account(c, owner);
      const op = (
        await c.query('SELECT * FROM credit_operations WHERE environment=$1 AND id=$2 AND owner=$3 FOR UPDATE', [
          this.environment,
          id,
          owner,
        ])
      ).rows[0];
      if (!op) throw fail('Unknown payment operation', 404);
      if (op.status === 'completed') {
        if (op.capture_id !== captureId) throw fail('Capture replay mismatch');
        return;
      }
      await c.query(
        "UPDATE credit_operations SET status='completed',capture_id=$3,context=context||$4::jsonb,updated_at=now() WHERE environment=$1 AND id=$2",
        [this.environment, id, captureId, JSON.stringify(contextPatch ?? {})],
      );
    });
  }
}

let store: CreditStore | undefined;
export function creditStore(): CreditStore {
  const mode = getNetworkMode();
  const environment = mode === 'mainnet' ? 'live' : 'sandbox';
  if (mode === 'testnet' && process.env.PAYPAL_ENV && process.env.PAYPAL_ENV !== 'sandbox') {
    throw new Error("PAYPAL_ENV conflicts with NETWORK_MODE='testnet'");
  }
  if (store && store.environment === environment) return store;
  const url = process.env.USER_DATABASE_URL;
  if (!url) throw new Error('Credits database unavailable');
  neonConfig.webSocketConstructor = ws;
  store = new CreditStore(new NeonPool({ connectionString: url, max: 8 }) as Pool, environment);
  return store;
}
