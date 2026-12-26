import { Pool as NeonPool, neonConfig } from '@neondatabase/serverless';
import ws from 'ws';
import { cacheDel, cacheGet, cacheSet, singleFlight } from '../databases/cache.js';
import { getNetworkMode } from '../broker/chains.js';
import { computeCreatorShare } from '../broker/pricing.js';
import { valkey } from '../broker/valkey.js';
import { runtime } from '../config.js';

export type Environment = 'sandbox' | 'live';
export type Source = 'promo' | 'card' | 'royalties';
export type PlatformKind = 'service' | 'stream_fee' | 'license_fee';

export interface PlatformMetrics {
  earnedAtomics: bigint;
  feesEurCents: number;
  creatorLiabilityAtomics: bigint;
}

type PlatformRevenueListener = (env: Environment) => void;
let platformRevenueListener: PlatformRevenueListener | null = null;

export function setPlatformRevenueListener(listener: PlatformRevenueListener | null): void {
  platformRevenueListener = listener;
}

function notifyPlatformRevenue(env: Environment): void {
  if (!platformRevenueListener) return;
  try {
    platformRevenueListener(env);
  } catch {
    // Non-blocking notification; reconciliation sweep recovers any skipped trigger
  }
}

export const CREDIT_SOURCES: readonly Source[] = ['promo', 'card', 'royalties'] as const;
export const AUTO_BURN_ORDER: readonly Source[] = ['promo', 'card', 'royalties'] as const;
export const DAILY_CARD_CAP_ATOMICS = 2_000_000_000n;
export const ABANDONED_STREAM_HOLD_MS = 4 * 60 * 60 * 1000;

export const PROMO_CAMPAIGN_ID = 'promo:welcome-100';
export const PROMO_MAX_CLAIMS = 1000;
export const PROMO_AMOUNT_ATOMICS = 1_000_000n;

const SOURCE_SET = new Set<string>(CREDIT_SOURCES);

const schema = `
CREATE TABLE IF NOT EXISTS credit_accounts (environment text NOT NULL,owner text NOT NULL,source text NOT NULL DEFAULT 'card' CHECK(source IN ('promo','card','royalties')),available bigint NOT NULL DEFAULT 0 CHECK(available>=0),spent bigint NOT NULL DEFAULT 0 CHECK(spent>=0),suspended bigint NOT NULL DEFAULT 0 CHECK(suspended>=0),PRIMARY KEY(environment,owner,source));
CREATE TABLE IF NOT EXISTS credit_holds (environment text NOT NULL,id text NOT NULL,owner text,credit_source text NOT NULL DEFAULT 'card' CHECK(credit_source IN ('promo','card','royalties')),maximum bigint NOT NULL CHECK(maximum>0),charged bigint NOT NULL DEFAULT 0 CHECK(charged>=0),closed boolean NOT NULL DEFAULT false,resource text NOT NULL,creator text,context jsonb,created_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(environment,id),CHECK(charged<=maximum));
CREATE TABLE IF NOT EXISTS credit_postings (environment text NOT NULL,id text NOT NULL,owner text NOT NULL,amount bigint NOT NULL,kind text NOT NULL,created_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(environment,id));
CREATE TABLE IF NOT EXISTS credit_lots (environment text NOT NULL,id text NOT NULL,owner text NOT NULL,capture_id text NOT NULL,source text NOT NULL DEFAULT 'card' CHECK(source IN ('promo','card','royalties')),amount bigint NOT NULL CHECK(amount>0),available bigint NOT NULL DEFAULT 0 CHECK(available>=0),reserved bigint NOT NULL DEFAULT 0 CHECK(reserved>=0),spent bigint NOT NULL DEFAULT 0 CHECK(spent>=0),suspended bigint NOT NULL DEFAULT 0 CHECK(suspended>=0),reversed bigint NOT NULL DEFAULT 0 CHECK(reversed>=0),disputed boolean NOT NULL DEFAULT false,dispute_state text NOT NULL DEFAULT 'active' CHECK(dispute_state IN ('active','suspended','reversed')),stripe_session_id text,stripe_charge_id text,created_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(environment,id),UNIQUE(environment,capture_id),CHECK(amount=available+reserved+spent+suspended+reversed));
CREATE TABLE IF NOT EXISTS credit_hold_lots (environment text NOT NULL,hold_id text NOT NULL,lot_id text NOT NULL,remaining bigint NOT NULL CHECK(remaining>=0),PRIMARY KEY(environment,hold_id,lot_id));
CREATE TABLE IF NOT EXISTS platform_ledger (environment text NOT NULL,id text NOT NULL,kind text NOT NULL CHECK(kind IN ('service','stream_fee','license_fee')),amount_atomics bigint NOT NULL CHECK(amount_atomics>0),created_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(environment,id));
CREATE TABLE IF NOT EXISTS platform_fees (environment text NOT NULL,id text NOT NULL,fee_eur_cents bigint NOT NULL CHECK(fee_eur_cents>=0),created_at timestamptz NOT NULL DEFAULT now(),PRIMARY KEY(environment,id));
`;

const fail = (message: string, statusCode = 409) => Object.assign(new Error(message), { statusCode });
const identifier = (value: string) => {
  if (!value || value.length > 128) throw fail('Invalid operation identifier', 400);
};
const positive = (value: bigint) => {
  if (value <= 0n || value > 999999999999999999n) throw fail('Invalid atomic amount', 400);
};
const assertSource = (value: string): Source => {
  if (!SOURCE_SET.has(value)) throw fail('Invalid credit source', 400);
  return value as Source;
};
const normalizeOwner = (owner: string): string => {
  const trimmed = owner.trim();
  return trimmed.startsWith('0x') || trimmed.startsWith('0X') ? trimmed.toLowerCase() : trimmed;
};

export interface Connection {
  query(sql: string, values?: unknown[]): Promise<{ rows: any[]; rowCount?: number | null }>;
  release(): void;
}
export interface Pool {
  connect(): Promise<Connection>;
  end?(): Promise<void>;
}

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

export interface Bucket {
  availableAtomics: string;
  reservedAtomics: string;
  spentAtomics: string;
  suspendedAtomics: string;
  canRedeem: boolean;
}

export interface Balance {
  availableAtomics: string;
  reservedAtomics: string;
  spentAtomics: string;
  suspendedAtomics: string;
  totalAvailableAtomics: string;
  sources: Record<Source, Bucket>;
  promo: Promo;
}

export interface MintInput {
  env: Environment;
  id: string;
  owner: string;
  captureId: string;
  amount: bigint;
  source: Source;
  stripeSessionId?: string | null;
  stripeChargeId?: string | null;
}

export interface StreamCheckpoint {
  env?: Environment;
  holdId: string;
  owner: string;
  songId: string;
  listenedSeconds: number;
  terminal?: boolean;
}

export interface StreamResult {
  status: 'confirmed' | 'skipped';
  acceptedListenedSeconds: number;
  billedWei: string;
  deltaWei: string;
  creatorRoyaltiesWei: string;
  creatorDeltaWei: string;
  closed: boolean;
}

export interface AtomicInput {
  env?: Environment;
  id: string;
  buyerOwner: string;
  creatorOwner: string;
  grossAtomics: bigint;
  creatorAtomics: bigint;
  kind?: string;
}

export interface AtomicResult {
  settled: boolean;
  primarySource: Source;
  sourcesUsed: Partial<Record<Source, string>>;
  grossAtomics: string;
  creatorAtomics: string;
  platformAtomics: string;
  buyerAvailableAtomics: string;
  creatorRoyaltiesAtomics: string;
}

const SNAPSHOT_L2_TTL_SEC = 120;
const SNAPSHOT_L1_TTL_MS = 15_000;
const PROMO_COUNT_L2_TTL_SEC = 60;
const PROMO_COUNT_L1_TTL_MS = 15_000;

export function setHotBalanceInvalidation(enabled: boolean): void {
  runtime.hotBalanceInvalidationEnabled = enabled;
}

export class CreditStore {
  constructor(public readonly pool: Pool, public readonly environment: Environment) {}

  private promoCountKey(env: Environment = this.environment): string {
    return `cr:promo:${env}`;
  }

  private ownerSnapKey(owner: string, env: Environment = this.environment): string {
    return `cr:snap:${env}:${owner.toLowerCase()}`;
  }

  hotAvailKey(owner: string, env: Environment = this.environment): string {
    return `credits:avail:${env}:${owner.toLowerCase()}`;
  }

  async invalidateOwner(
    owner: string,
    invalidatePromoCount = false,
    env: Environment = this.environment,
  ): Promise<void> {
    const keys = [this.ownerSnapKey(owner, env)];
    if (invalidatePromoCount) keys.push(this.promoCountKey(env));
    await cacheDel(...keys);
    if (runtime.hotBalanceInvalidationEnabled && typeof valkey?.del === 'function') {
      void valkey.del(this.hotAvailKey(owner, env)).catch((err) => {
        console.warn(
          '[CreditStore] Failed to invalidate hot Valkey balance key:',
          err instanceof Error ? err.message : String(err),
        );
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

      await c.query(
        "CREATE INDEX IF NOT EXISTS credit_holds_open_task_idx ON credit_holds (environment, (context->>'taskId')) WHERE NOT closed AND credit_source IN ('promo','card','royalties')",
      );
      await c.query(
        "CREATE INDEX IF NOT EXISTS credit_holds_open_recovery_idx ON credit_holds (environment, created_at) WHERE NOT closed AND credit_source IN ('promo','card','royalties') AND owner IS NOT NULL",
      );
      await c.query(
        'CREATE INDEX IF NOT EXISTS credit_lots_owner_avail_idx ON credit_lots (environment, owner, created_at, id) WHERE available > 0',
      );
      await c.query(
        'CREATE INDEX IF NOT EXISTS credit_lots_owner_source_avail_idx ON credit_lots (environment, owner, source, created_at, id) WHERE available > 0 AND NOT disputed',
      );
      await c.query(
        'CREATE INDEX IF NOT EXISTS credit_lots_owner_24h_idx ON credit_lots (environment, owner, source, created_at DESC)',
      );
      await c.query(
        'CREATE INDEX IF NOT EXISTS credit_lots_stripe_charge_idx ON credit_lots (environment, stripe_charge_id) WHERE stripe_charge_id IS NOT NULL',
      );
      await c.query(
        'CREATE INDEX IF NOT EXISTS credit_hold_lots_hold_idx ON credit_hold_lots (environment, hold_id)',
      );
    });
  }

  private async account(c: Connection, owner: string, source: Source, env: Environment = this.environment) {
    await c.query(
      'INSERT INTO credit_accounts(environment,owner,source) VALUES($1,$2,$3) ON CONFLICT DO NOTHING',
      [env, owner, source],
    );
    return (
      await c.query(
        'SELECT * FROM credit_accounts WHERE environment=$1 AND owner=$2 AND source=$3 FOR UPDATE',
        [env, owner, source],
      )
    ).rows[0];
  }

  private async lockAccountsOrdered(
    c: Connection,
    targets: ReadonlyArray<{ owner: string; source: Source }>,
    env: Environment = this.environment,
  ): Promise<Map<string, any>> {
    const seen = new Set<string>();
    const unique: Array<{ owner: string; source: Source }> = [];
    for (const item of targets) {
      const key = `${item.owner}:${item.source}`;
      if (!seen.has(key)) {
        seen.add(key);
        unique.push(item);
      }
    }
    unique.sort((a, b) => (a.owner === b.owner ? a.source.localeCompare(b.source) : a.owner.localeCompare(b.owner)));
    const out = new Map<string, any>();
    for (const item of unique) {
      const row = await this.account(c, item.owner, item.source, env);
      out.set(`${item.owner}:${item.source}`, row);
    }
    return out;
  }

  private async accruePlatform(
    c: Connection,
    env: Environment,
    id: string,
    kind: PlatformKind,
    amount: bigint,
  ): Promise<boolean> {
    if (amount <= 0n) return false;
    const res = await c.query(
      `INSERT INTO platform_ledger (environment, id, kind, amount_atomics)
       VALUES ($1, $2, $3, $4)
       ON CONFLICT (environment, id) DO NOTHING
       RETURNING id`,
      [env, id, kind, String(amount)],
    );
    return res.rows.length > 0;
  }

  async recordPlatformRevenue(
    env: Environment,
    id: string,
    kind: PlatformKind,
    amountAtomics: bigint,
  ): Promise<boolean> {
    identifier(id);
    if (amountAtomics <= 0n) return false;
    const inserted = await this.tx((c) => this.accruePlatform(c, env, id, kind, amountAtomics));
    if (inserted) notifyPlatformRevenue(env);
    return inserted;
  }

  async recordPlatformFee(env: Environment, id: string, feeEurCents: number): Promise<boolean> {
    identifier(id);
    if (!Number.isSafeInteger(feeEurCents) || feeEurCents < 0) return false;
    const res = await this.tx((c) =>
      c.query(
        `INSERT INTO platform_fees (environment, id, fee_eur_cents)
         VALUES ($1, $2, $3)
         ON CONFLICT (environment, id) DO NOTHING
         RETURNING id`,
        [env, id, String(feeEurCents)],
      ),
    );
    return res.rows.length > 0;
  }

  async getPlatformTreasuryMetrics(env: Environment = this.environment): Promise<PlatformMetrics> {
    return this.tx(async (c) => {
      const [earnedRow, feeRow, liabilityRow] = await Promise.all([
        c.query(
          'SELECT COALESCE(SUM(amount_atomics), 0)::text AS total FROM platform_ledger WHERE environment = $1',
          [env],
        ),
        c.query(
          'SELECT COALESCE(SUM(fee_eur_cents), 0)::text AS total FROM platform_fees WHERE environment = $1',
          [env],
        ),
        c.query(
          `SELECT COALESCE(SUM(available + reserved), 0)::text AS total
           FROM credit_lots
           WHERE environment = $1 AND source = 'royalties' AND NOT disputed`,
          [env],
        ),
      ]);
      return {
        earnedAtomics: BigInt(String(earnedRow.rows[0]?.total ?? '0')),
        feesEurCents: Number(BigInt(String(feeRow.rows[0]?.total ?? '0'))),
        creatorLiabilityAtomics: BigInt(String(liabilityRow.rows[0]?.total ?? '0')),
      };
    });
  }

  private async posting(
    c: Connection,
    owner: string,
    id: string,
    amount: bigint,
    kind: string,
    env: Environment = this.environment,
  ) {
    const result = await c.query(
      'INSERT INTO credit_postings(environment,id,owner,amount,kind) VALUES($1,$2,$3,$4,$5) ON CONFLICT DO NOTHING RETURNING id',
      [env, id, owner, String(amount), kind],
    );
    if (result.rows.length) return true;
    const previous = (
      await c.query('SELECT * FROM credit_postings WHERE environment=$1 AND id=$2', [env, id])
    ).rows[0];
    if (previous.owner !== owner || String(previous.amount) !== String(amount) || previous.kind !== kind) {
      throw fail('Operation replay mismatch');
    }
    return false;
  }

  private async getPromoRemaining(c: Connection, env: Environment = this.environment): Promise<number> {
    const key = this.promoCountKey(env);
    const hit = await cacheGet<number>(key, PROMO_COUNT_L1_TTL_MS);
    if (hit !== undefined) return hit;
    const countRow = (
      await c.query('SELECT count(*)::int AS count FROM credit_lots WHERE environment=$1 AND id LIKE $2', [
        env,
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

  private async promoStatus(
    c: Connection,
    owner: string,
    promoBucket: Bucket,
    identityHash?: string | null,
  ): Promise<Promo> {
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
    const balances = {
      availableAtomics: promoBucket.availableAtomics,
      reservedAtomics: promoBucket.reservedAtomics,
      spentAtomics: promoBucket.spentAtomics,
    };
    if (claimed) return { eligible: false, claimed: true, remaining, maxClaims, amountAtomics, ...balances, reason: 'claimed' };
    if (remaining <= 0) return { eligible: false, claimed: false, remaining: 0, maxClaims, amountAtomics, ...balances, reason: 'exhausted' };
    return { eligible: true, claimed: false, remaining, maxClaims, amountAtomics, ...balances };
  }

  private async balanceInConnection(c: Connection, rawOwner: string, identityHash?: string | null): Promise<Balance> {
    const owner = normalizeOwner(rawOwner);
    const rows = (
      await c.query(
        `SELECT
           source,
           coalesce(sum(available) FILTER (WHERE NOT disputed), 0)::text AS available,
           coalesce(sum(reserved) FILTER (WHERE NOT disputed), 0)::text AS reserved,
           coalesce(sum(spent), 0)::text AS spent,
           coalesce(sum(suspended), 0)::text AS suspended
         FROM credit_lots
         WHERE environment = $1 AND owner = $2
         GROUP BY source`,
        [this.environment, owner],
      )
    ).rows;

    const bySource = new Map<Source, { available: bigint; reserved: bigint; spent: bigint; suspended: bigint }>();
    for (const src of CREDIT_SOURCES) {
      bySource.set(src, { available: 0n, reserved: 0n, spent: 0n, suspended: 0n });
    }
    for (const row of rows) {
      const src = SOURCE_SET.has(row.source) ? (row.source as Source) : 'card';
      const entry = bySource.get(src)!;
      entry.available += BigInt(row.available ?? '0');
      entry.reserved += BigInt(row.reserved ?? '0');
      entry.spent += BigInt(row.spent ?? '0');
      entry.suspended += BigInt(row.suspended ?? '0');
    }

    const toBucket = (src: Source): Bucket => {
      const v = bySource.get(src)!;
      return {
        availableAtomics: String(v.available),
        reservedAtomics: String(v.reserved),
        spentAtomics: String(v.spent),
        suspendedAtomics: String(v.suspended),
        canRedeem: src === 'royalties',
      };
    };

    const sources: Record<Source, Bucket> = {
      promo: toBucket('promo'),
      card: toBucket('card'),
      royalties: toBucket('royalties'),
    };

    let totalAvailable = 0n;
    let totalReserved = 0n;
    let totalSpent = 0n;
    let totalSuspended = 0n;
    for (const v of bySource.values()) {
      totalAvailable += v.available;
      totalReserved += v.reserved;
      totalSpent += v.spent;
      totalSuspended += v.suspended;
    }

    const promo = await this.promoStatus(c, owner, sources.promo, identityHash);
    const totalAvailableAtomics = String(totalAvailable);

    return {
      availableAtomics: totalAvailableAtomics,
      reservedAtomics: String(totalReserved),
      spentAtomics: String(totalSpent),
      suspendedAtomics: String(totalSuspended),
      totalAvailableAtomics,
      sources,
      promo,
    };
  }

  async balance(owner: string, identityHash?: string | null): Promise<Balance> {
    const normalized = normalizeOwner(owner);
    const key = this.ownerSnapKey(normalized);
    const hit = await cacheGet<Balance>(key, SNAPSHOT_L1_TTL_MS);
    if (hit) return hit;
    return singleFlight(`sf:${key}`, async () => {
      const balance = await this.tx((c) => this.balanceInConnection(c, normalized, identityHash));
      await cacheSet(key, balance, SNAPSHOT_L2_TTL_SEC, SNAPSHOT_L1_TTL_MS);
      return balance;
    });
  }

  async getAccountBalance(
    env: Environment,
    owner: string,
    source: Source,
  ): Promise<{ available: bigint; spent: bigint; suspended: bigint }> {
    assertSource(source);
    const normalized = normalizeOwner(owner);
    const conn = await this.pool.connect();
    try {
      const row = (
        await conn.query(
          'SELECT available, spent, suspended FROM credit_accounts WHERE environment=$1 AND owner=$2 AND source=$3',
          [env, normalized, source],
        )
      ).rows[0];
      if (!row) return { available: 0n, spent: 0n, suspended: 0n };
      return {
        available: BigInt(row.available ?? '0'),
        spent: BigInt(row.spent ?? '0'),
        suspended: BigInt(row.suspended ?? '0'),
      };
    } finally {
      conn.release();
    }
  }

  async mintLot(input: MintInput): Promise<{ minted: boolean; available: bigint }> {
    const source = assertSource(input.source);
    identifier(input.id);
    identifier(input.captureId);
    positive(input.amount);
    const owner = normalizeOwner(input.owner);
    const env = input.env;

    const result = await this.tx(async (c) => {
      const acct = await this.account(c, owner, source, env);
      const inserted = (
        await c.query(
          `INSERT INTO credit_lots (
             environment, id, owner, capture_id, source, amount, available, stripe_session_id, stripe_charge_id
           ) VALUES ($1, $2, $3, $4, $5, $6, $6, $7, $8)
           ON CONFLICT DO NOTHING
           RETURNING id`,
          [
            env,
            input.id,
            owner,
            input.captureId,
            source,
            String(input.amount),
            input.stripeSessionId ?? null,
            input.stripeChargeId ?? null,
          ],
        )
      ).rows[0];

      if (!inserted) {
        const existing = (
          await c.query(
            'SELECT * FROM credit_lots WHERE environment=$1 AND (id=$2 OR capture_id=$3) LIMIT 1 FOR UPDATE',
            [env, input.id, input.captureId],
          )
        ).rows[0];
        if (
          !existing ||
          existing.owner !== owner ||
          existing.source !== source ||
          String(existing.amount) !== String(input.amount)
        ) {
          throw fail('Operation replay mismatch', 409);
        }
        if (
          (input.stripeChargeId && !existing.stripe_charge_id) ||
          (input.stripeSessionId && !existing.stripe_session_id)
        ) {
          await c.query(
            `UPDATE credit_lots
             SET stripe_session_id = COALESCE(stripe_session_id, $3),
                 stripe_charge_id = COALESCE(stripe_charge_id, $4)
             WHERE environment=$1 AND id=$2`,
            [env, existing.id, input.stripeSessionId ?? null, input.stripeChargeId ?? null],
          );
        }
        return { minted: false, available: BigInt(acct.available) };
      }

      await this.posting(c, owner, `mint:${input.captureId}`, input.amount, `mint:${source}`, env);
      const updated = (
        await c.query(
          'UPDATE credit_accounts SET available = available + $4 WHERE environment=$1 AND owner=$2 AND source=$3 RETURNING available',
          [env, owner, source, String(input.amount)],
        )
      ).rows[0];
      return { minted: true, available: BigInt(updated.available) };
    });

    await this.invalidateOwner(owner, source === 'promo', env);
    return result;
  }

  async getDailyCardCapUsage(
    env: Environment,
    owner: string,
  ): Promise<{ cardAvailable: bigint; recent24hCardMinted: bigint }> {
    const normalized = normalizeOwner(owner);
    const conn = await this.pool.connect();
    try {
      const [acctRes, recentRes] = await Promise.all([
        conn.query(
          "SELECT coalesce(available, 0)::text AS available FROM credit_accounts WHERE environment=$1 AND owner=$2 AND source='card'",
          [env, normalized],
        ),
        conn.query(
          `SELECT coalesce(sum(amount), 0)::text AS minted
           FROM credit_lots
           WHERE environment = $1
             AND owner = $2
             AND source = 'card'
             AND created_at >= now() - interval '24 hours'`,
          [env, normalized],
        ),
      ]);
      return {
        cardAvailable: BigInt(acctRes.rows[0]?.available ?? '0'),
        recent24hCardMinted: BigInt(recentRes.rows[0]?.minted ?? '0'),
      };
    } finally {
      conn.release();
    }
  }

  async debitRoyaltiesForPayout(
    env: Environment,
    owner: string,
    amount: bigint,
    payoutId: string,
  ): Promise<{ available: bigint }> {
    positive(amount);
    identifier(payoutId);
    const normalized = normalizeOwner(owner);

    const result = await this.tx(async (c) => {
      const acct = await this.account(c, normalized, 'royalties', env);
      if (!(await this.posting(c, normalized, `payout:${payoutId}`, amount, 'royalty-payout', env))) {
        return { available: BigInt(acct.available) };
      }
      if (BigInt(acct.available) < amount) {
        throw fail('Insufficient available royalty credits', 402);
      }

      const lots = (
        await c.query(
          `SELECT * FROM credit_lots
           WHERE environment = $1
             AND owner = $2
             AND source = 'royalties'
             AND available > 0
             AND NOT disputed
           ORDER BY created_at, id
           FOR UPDATE`,
          [env, normalized],
        )
      ).rows;

      let remaining = amount;
      for (const lot of lots) {
        const take = BigInt(lot.available) < remaining ? BigInt(lot.available) : remaining;
        if (!take) break;
        await c.query(
          'UPDATE credit_lots SET available = available - $3, spent = spent + $3 WHERE environment=$1 AND id=$2',
          [env, lot.id, String(take)],
        );
        remaining -= take;
      }
      if (remaining > 0n) {
        throw fail('Insufficient available royalty credits', 402);
      }

      const updated = (
        await c.query(
          `UPDATE credit_accounts
           SET available = available - $4, spent = spent + $4
           WHERE environment=$1 AND owner=$2 AND source=$3
           RETURNING available`,
          [env, normalized, 'royalties', String(amount)],
        )
      ).rows[0];
      return { available: BigInt(updated.available) };
    });

    await this.invalidateOwner(normalized, false, env);
    return result;
  }

  async refundRoyaltiesPayout(
    env: Environment,
    owner: string,
    amount: bigint,
    payoutId: string,
  ): Promise<{ available: bigint }> {
    positive(amount);
    identifier(payoutId);
    const normalized = normalizeOwner(owner);
    const refundId = `payout-refund:${payoutId}`;

    const result = await this.tx(async (c) => {
      const acct = await this.account(c, normalized, 'royalties', env);
      if (!(await this.posting(c, normalized, refundId, amount, 'royalty-payout-refund', env))) {
        return { available: BigInt(acct.available) };
      }

      await c.query(
        `INSERT INTO credit_lots (environment, id, owner, capture_id, source, amount, available)
         VALUES ($1, $2, $3, $4, 'royalties', $5, $5)
         ON CONFLICT DO NOTHING`,
        [env, refundId, normalized, refundId, String(amount)],
      );
      const updated = (
        await c.query(
          `UPDATE credit_accounts
           SET available = available + $4
           WHERE environment=$1 AND owner=$2 AND source=$3
           RETURNING available`,
          [env, normalized, 'royalties', String(amount)],
        )
      ).rows[0];
      return { available: BigInt(updated.available) };
    });

    await this.invalidateOwner(normalized, false, env);
    return result;
  }

  async freezeDisputedCharge(
    env: Environment,
    stripeChargeId: string,
    disputeState?: string,
  ): Promise<{ frozen: boolean; amount: bigint; owner?: string }> {
    identifier(stripeChargeId);
    const targetState: 'suspended' | 'reversed' = disputeState === 'reversed' ? 'reversed' : 'suspended';

    const outcome = await this.tx(async (c) => {
      const peek = (
        await c.query(
          'SELECT owner, source FROM credit_lots WHERE environment=$1 AND stripe_charge_id=$2 ORDER BY id',
          [env, stripeChargeId],
        )
      ).rows;
      if (!peek.length) return { frozen: false, amount: 0n, affectedOwners: [] as string[] };

      await this.lockAccountsOrdered(
        c,
        peek.map((row) => ({ owner: String(row.owner), source: assertSource(row.source) })),
        env,
      );

      const lots = (
        await c.query(
          'SELECT * FROM credit_lots WHERE environment=$1 AND stripe_charge_id=$2 ORDER BY id FOR UPDATE',
          [env, stripeChargeId],
        )
      ).rows;

      let totalAffected = 0n;
      let anyUpdated = false;
      let firstOwner: string | undefined;
      const affectedOwners = new Set<string>();

      for (const lot of lots) {
        const lotOwner = String(lot.owner);
        const lotSource = assertSource(lot.source);
        if (!firstOwner) firstOwner = lotOwner;

        if (lot.disputed && lot.dispute_state === targetState) {
          continue;
        }

        const avail = BigInt(lot.available ?? '0');
        const prevSuspended = BigInt(lot.suspended ?? '0');

        if (targetState === 'suspended') {
          await c.query(
            `UPDATE credit_lots
             SET available = 0,
                 suspended = suspended + $3,
                 disputed = true,
                 dispute_state = 'suspended'
             WHERE environment=$1 AND id=$2`,
            [env, lot.id, String(avail)],
          );
          if (avail > 0n) {
            await c.query(
              `UPDATE credit_accounts
               SET available = GREATEST(0, available - $4),
                   suspended = suspended + $4
               WHERE environment=$1 AND owner=$2 AND source=$3`,
              [env, lotOwner, lotSource, String(avail)],
            );
          }
          await this.posting(c, lotOwner, `dispute:${stripeChargeId}:${lot.id}`, avail, 'dispute-suspend', env);
          totalAffected += avail;
          anyUpdated = true;
          affectedOwners.add(lotOwner);
        } else {
          // targetState === 'reversed'
          const toReverse = avail + prevSuspended;
          await c.query(
            `UPDATE credit_lots
             SET available = 0,
                 suspended = 0,
                 reversed = reversed + $3,
                 disputed = true,
                 dispute_state = 'reversed'
             WHERE environment=$1 AND id=$2`,
            [env, lot.id, String(toReverse)],
          );
          if (avail > 0n || prevSuspended > 0n) {
            await c.query(
              `UPDATE credit_accounts
               SET available = GREATEST(0, available - $4),
                   suspended = GREATEST(0, suspended - $5)
               WHERE environment=$1 AND owner=$2 AND source=$3`,
              [env, lotOwner, lotSource, String(avail), String(prevSuspended)],
            );
          }
          await this.posting(c, lotOwner, `dispute-reverse:${stripeChargeId}:${lot.id}`, toReverse, 'dispute-reverse', env);
          totalAffected += toReverse;
          anyUpdated = true;
          affectedOwners.add(lotOwner);
        }
      }

      return {
        frozen: anyUpdated,
        amount: totalAffected,
        owner: firstOwner,
        affectedOwners: Array.from(affectedOwners),
      };
    });

    for (const owner of outcome.affectedOwners) {
      await this.invalidateOwner(owner, false, env);
    }
    return {
      frozen: outcome.frozen,
      amount: outcome.amount,
      ...(outcome.owner ? { owner: outcome.owner } : {}),
    };
  }

  async claimPromo(rawOwner: string, identityHash: string | null | undefined, key: string): Promise<Balance> {
    identifier(key);
    if (!identityHash) throw fail('A verified email or social account is required to claim Campaign Credits', 403);
    const owner = normalizeOwner(rawOwner);
    const balance = await this.tx(async (c) => {
      await c.query('SELECT pg_advisory_xact_lock($1)', [20261000]);
      await this.account(c, owner, 'promo');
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
          "INSERT INTO credit_lots(environment,id,owner,capture_id,source,amount,available) VALUES($1,$2,$3,$4,'promo',$5,$5)",
          [this.environment, lotId, owner, captureId, String(PROMO_AMOUNT_ATOMICS)],
        );
        await c.query(
          "UPDATE credit_accounts SET available=available+$3 WHERE environment=$1 AND owner=$2 AND source='promo'",
          [this.environment, owner, String(PROMO_AMOUNT_ATOMICS)],
        );
      } else {
        throw fail('Campaign Credits already claimed', 409);
      }
      return this.balanceInConnection(c, owner, identityHash);
    });
    await this.invalidateOwner(owner, true);
    return balance;
  }

  async reserveAuto(
    rawOwner: string,
    id: string,
    maximum: bigint,
    resource: string,
    creator?: string,
  ) {
    positive(maximum);
    identifier(id);
    const owner = normalizeOwner(rawOwner);
    const normalizedCreator = creator ? normalizeOwner(creator) : undefined;

    const hold = await this.tx(async (c) => {
      await this.lockAccountsOrdered(
        c,
        AUTO_BURN_ORDER.map((source) => ({ owner, source })),
      );
      const existing = (
        await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2', [this.environment, id])
      ).rows[0];
      if (existing) {
        if (
          existing.owner !== owner ||
          String(existing.maximum) !== String(maximum) ||
          existing.resource !== resource ||
          (existing.creator || undefined) !== normalizedCreator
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
          `SELECT * FROM credit_lots
           WHERE environment = $1 AND owner = $2 AND available > 0 AND NOT disputed
           ORDER BY CASE source WHEN 'promo' THEN 0 WHEN 'card' THEN 1 WHEN 'royalties' THEN 2 ELSE 3 END, created_at, id
           FOR UPDATE`,
          [this.environment, owner],
        )
      ).rows;

      let remaining = maximum;
      const allocations: Array<{ lotId: string; source: Source; take: bigint }> = [];
      const debitBySource = new Map<Source, bigint>();
      let primarySource: Source = 'card';

      for (const lot of lots) {
        const take = BigInt(lot.available) < remaining ? BigInt(lot.available) : remaining;
        if (!take) break;
        const lotSource = assertSource(lot.source);
        if (allocations.length === 0) primarySource = lotSource;
        allocations.push({ lotId: lot.id, source: lotSource, take });
        debitBySource.set(lotSource, (debitBySource.get(lotSource) ?? 0n) + take);
        remaining -= take;
      }

      if (remaining > 0n) {
        throw fail('Insufficient available credits', 402);
      }

      const holdRow = (
        await c.query(
          'INSERT INTO credit_holds(environment,id,owner,credit_source,maximum,resource,creator) VALUES($1,$2,$3,$4,$5,$6,$7) RETURNING *',
          [this.environment, id, owner, primarySource, String(maximum), resource, normalizedCreator ?? null],
        )
      ).rows[0];

      for (const alloc of allocations) {
        await c.query(
          'UPDATE credit_lots SET available=available-$3,reserved=reserved+$3 WHERE environment=$1 AND id=$2',
          [this.environment, alloc.lotId, String(alloc.take)],
        );
        await c.query(
          'INSERT INTO credit_hold_lots(environment,hold_id,lot_id,remaining) VALUES($1,$2,$3,$4)',
          [this.environment, id, alloc.lotId, String(alloc.take)],
        );
      }

      for (const [src, amt] of debitBySource.entries()) {
        await c.query(
          'UPDATE credit_accounts SET available=available-$4 WHERE environment=$1 AND owner=$2 AND source=$3',
          [this.environment, owner, src, String(amt)],
        );
      }

      return { ...holdRow, created: true };
    });

    await this.invalidateOwner(owner);
    return hold;
  }

  private async hold(c: Connection, owner: string, id: string, env: Environment = this.environment) {
    await this.lockAccountsOrdered(
      c,
      CREDIT_SOURCES.map((source) => ({ owner, source })),
      env,
    );
    const hold = (
      await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2 AND owner=$3 FOR UPDATE', [
        env,
        id,
        owner,
      ])
    ).rows[0];
    if (!hold) throw fail('Unknown operation reservation', 404);
    return hold;
  }

  private async loadHoldLotsOrdered(c: Connection, holdId: string, env: Environment = this.environment) {
    return (
      await c.query(
        `SELECT hl.lot_id, hl.remaining, l.source
         FROM credit_hold_lots hl
         JOIN credit_lots l ON l.environment = hl.environment AND l.id = hl.lot_id
         WHERE hl.environment = $1 AND hl.hold_id = $2 AND hl.remaining > 0
         ORDER BY CASE l.source WHEN 'promo' THEN 0 WHEN 'card' THEN 1 WHEN 'royalties' THEN 2 ELSE 3 END, l.created_at, l.id
         FOR UPDATE OF hl, l`,
        [env, holdId],
      )
    ).rows as Array<{ lot_id: string; remaining: string; source: Source }>;
  }

  async commit(rawOwner: string, id: string, amount: bigint) {
    if (amount < 0n) throw fail('Invalid charge', 400);
    const owner = normalizeOwner(rawOwner);
    const result = await this.tx(async (c) => {
      const hold = await this.hold(c, owner, id);
      const previous = BigInt(hold.charged);
      if (amount <= previous) return { billedWei: String(previous), deltaWei: '0' };
      if (hold.closed || amount > BigInt(hold.maximum)) throw fail('Charge exceeds reservation');
      const delta = amount - previous;
      if (!(await this.posting(c, owner, `charge:${id}:${amount}`, delta, 'service-charge'))) {
        throw fail('Charge posting mismatch');
      }
      const lots = await this.loadHoldLotsOrdered(c, id);
      let remaining = delta;
      const spentBySource = new Map<Source, bigint>();
      for (const lot of lots) {
        const take = BigInt(lot.remaining) < remaining ? BigInt(lot.remaining) : remaining;
        if (!take) break;
        const src = assertSource(lot.source);
        await c.query(
          'UPDATE credit_lots SET reserved=reserved-$3,spent=spent+$3 WHERE environment=$1 AND id=$2',
          [this.environment, lot.lot_id, String(take)],
        );
        await c.query(
          'UPDATE credit_hold_lots SET remaining=remaining-$4 WHERE environment=$1 AND hold_id=$2 AND lot_id=$3',
          [this.environment, id, lot.lot_id, String(take)],
        );
        spentBySource.set(src, (spentBySource.get(src) ?? 0n) + take);
        remaining -= take;
      }
      if (remaining > 0n) throw fail('Charge attribution missing');
      for (const [src, amt] of spentBySource.entries()) {
        await c.query(
          'UPDATE credit_accounts SET spent=spent+$4 WHERE environment=$1 AND owner=$2 AND source=$3',
          [this.environment, owner, src, String(amt)],
        );
      }
      const fiatSpent = (spentBySource.get('card') ?? 0n) + (spentBySource.get('royalties') ?? 0n);
      const accrued = fiatSpent > 0n
        ? await this.accruePlatform(c, this.environment, `service:${id}:${amount}`, 'service', fiatSpent)
        : false;
      await c.query('UPDATE credit_holds SET charged=$3 WHERE environment=$1 AND id=$2', [
        this.environment,
        id,
        String(amount),
      ]);
      return { billedWei: String(amount), deltaWei: String(delta), accrued };
    });
    await this.invalidateOwner(owner);
    if (result.accrued) notifyPlatformRevenue(this.environment);
    return { billedWei: result.billedWei, deltaWei: result.deltaWei };
  }

  async release(rawOwner: string, id: string) {
    const owner = normalizeOwner(rawOwner);
    await this.tx(async (c) => {
      const hold = await this.hold(c, owner, id);
      if (hold.closed) return;
      const amount = BigInt(hold.maximum) - BigInt(hold.charged);
      if (!(await this.posting(c, owner, `release:${id}`, amount, 'service-release'))) return;
      const lots = await this.loadHoldLotsOrdered(c, id);
      const releasedBySource = new Map<Source, bigint>();
      for (const lot of lots) {
        const rem = BigInt(lot.remaining);
        if (rem <= 0n) continue;
        const src = assertSource(lot.source);
        await c.query(
          'UPDATE credit_lots SET reserved=reserved-$3,available=available+$3 WHERE environment=$1 AND id=$2',
          [this.environment, lot.lot_id, String(rem)],
        );
        releasedBySource.set(src, (releasedBySource.get(src) ?? 0n) + rem);
      }
      await c.query('UPDATE credit_hold_lots SET remaining=0 WHERE environment=$1 AND hold_id=$2', [
        this.environment,
        id,
      ]);
      for (const [src, amt] of releasedBySource.entries()) {
        await c.query(
          'UPDATE credit_accounts SET available=available+$4 WHERE environment=$1 AND owner=$2 AND source=$3',
          [this.environment, owner, src, String(amt)],
        );
      }
      await c.query('UPDATE credit_holds SET closed=true WHERE environment=$1 AND id=$2', [this.environment, id]);
    });
    await this.invalidateOwner(owner);
  }

  /**
   * Single-transaction atomic settlement (commit + release remaining + close hold)
   * collapsing sequential NeonPool round-trips into 1 atomic TX.
   */
  async settleHoldAtomic(rawOwner: string, id: string, finalAmountWei?: bigint): Promise<void> {
    const owner = normalizeOwner(rawOwner);
    const accrued = await this.tx(async (c) => {
      await this.lockAccountsOrdered(
        c,
        CREDIT_SOURCES.map((source) => ({ owner, source })),
      );
      const hold = (
        await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2 AND owner=$3 FOR UPDATE', [
          this.environment,
          id,
          owner,
        ])
      ).rows[0];
      if (!hold || hold.closed) return false;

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
      const lots = await this.loadHoldLotsOrdered(c, id);
      let didAccrue = false;

      if (delta > 0n) {
        if (await this.posting(c, owner, `charge:${id}:${target}`, delta, 'service-charge')) {
          let toSpend = delta;
          const spentBySource = new Map<Source, bigint>();
          for (const lot of lots) {
            const lotRem = BigInt(lot.remaining);
            const take = lotRem < toSpend ? lotRem : toSpend;
            if (!take) break;
            const src = assertSource(lot.source);
            lot.remaining = String(lotRem - take);
            await c.query(
              'UPDATE credit_lots SET reserved=reserved-$3,spent=spent+$3 WHERE environment=$1 AND id=$2',
              [this.environment, lot.lot_id, String(take)],
            );
            spentBySource.set(src, (spentBySource.get(src) ?? 0n) + take);
            toSpend -= take;
          }
          for (const [src, amt] of spentBySource.entries()) {
            await c.query(
              'UPDATE credit_accounts SET spent=spent+$4 WHERE environment=$1 AND owner=$2 AND source=$3',
              [this.environment, owner, src, String(amt)],
            );
          }
          const fiatSpent = (spentBySource.get('card') ?? 0n) + (spentBySource.get('royalties') ?? 0n);
          if (fiatSpent > 0n) {
            didAccrue = await this.accruePlatform(c, this.environment, `service:${id}:${target}`, 'service', fiatSpent);
          }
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
        const releasedBySource = new Map<Source, bigint>();
        for (const lot of lots) {
          const lotRem = BigInt(lot.remaining);
          if (lotRem <= 0n) continue;
          const src = assertSource(lot.source);
          await c.query(
            'UPDATE credit_lots SET reserved=reserved-$3,available=available+$3 WHERE environment=$1 AND id=$2',
            [this.environment, lot.lot_id, String(lotRem)],
          );
          releasedBySource.set(src, (releasedBySource.get(src) ?? 0n) + lotRem);
        }
        await c.query('UPDATE credit_hold_lots SET remaining=0 WHERE environment=$1 AND hold_id=$2', [
          this.environment,
          id,
        ]);
        for (const [src, amt] of releasedBySource.entries()) {
          await c.query(
            'UPDATE credit_accounts SET available=available+$4 WHERE environment=$1 AND owner=$2 AND source=$3',
            [this.environment, owner, src, String(amt)],
          );
        }
        await c.query('UPDATE credit_holds SET closed=true WHERE environment=$1 AND id=$2', [this.environment, id]);
      }
      return didAccrue;
    });
    await this.invalidateOwner(owner);
    if (accrued) notifyPlatformRevenue(this.environment);
  }

  /**
   * Atomically settles an incremental metered stream checkpoint against an open credit hold
   * using locked 80:20 cumulative floor math, minting creator 'royalties' in the same PG tx.
   */
  async settleCreditStreamCheckpoint(input: StreamCheckpoint): Promise<StreamResult> {
    identifier(input.holdId);
    if (!Number.isFinite(input.listenedSeconds) || input.listenedSeconds < 0) {
      throw fail('Invalid playback checkpoint', 400);
    }
    const env = input.env ?? this.environment;
    const buyerOwner = normalizeOwner(input.owner);

    const outcome = await this.tx(async (c) => {
      const peek = (
        await c.query('SELECT owner, creator, context FROM credit_holds WHERE environment=$1 AND id=$2', [
          env,
          input.holdId,
        ])
      ).rows[0];
      if (!peek) throw fail('Unknown playback identifier; restart playback', 404);
      if (peek.owner !== buyerOwner) {
        throw fail('Playback credential or song does not match', 403);
      }

      const rawCreator = typeof peek.creator === 'string' && peek.creator ? peek.creator : peek.context?.creator;
      const creatorOwner = typeof rawCreator === 'string' && rawCreator ? normalizeOwner(rawCreator) : null;
      const lockTargets: Array<{ owner: string; source: Source }> = CREDIT_SOURCES.map((source) => ({
        owner: buyerOwner,
        source,
      }));
      if (creatorOwner && creatorOwner !== buyerOwner) {
        lockTargets.push({ owner: creatorOwner, source: 'royalties' });
      }
      await this.lockAccountsOrdered(c, lockTargets, env);

      const hold = (
        await c.query('SELECT * FROM credit_holds WHERE environment=$1 AND id=$2 FOR UPDATE', [env, input.holdId])
      ).rows[0];
      if (!hold) throw fail('Unknown playback identifier; restart playback', 404);
      const ctx = (hold.context && typeof hold.context === 'object' ? hold.context : {}) as Record<string, any>;
      if (hold.owner !== buyerOwner || ctx.kind !== 'stream' || ctx.songId !== input.songId) {
        throw fail('Playback credential or song does not match', 403);
      }

      const durationMs = Math.max(1, Number(ctx.durationMs || 60_000));
      const rate = BigInt(String(ctx.rate || '0'));
      const maximum = BigInt(hold.maximum);
      const prevCharged = BigInt(hold.charged);
      const prevAcceptedMs = Math.max(0, Number(ctx.acceptedMs || 0));
      const millis = Math.min(durationMs, Math.round(input.listenedSeconds * 1000));

      if (hold.closed) {
        if (millis > prevAcceptedMs) {
          throw fail('Playback has already closed', 409);
        }
        const totalCreator = computeCreatorShare(prevCharged);
        return {
          result: {
            status: (prevCharged > 0n ? 'confirmed' : 'skipped') as 'confirmed' | 'skipped',
            acceptedListenedSeconds: prevAcceptedMs / 1000,
            billedWei: String(prevCharged),
            deltaWei: '0',
            creatorRoyaltiesWei: String(totalCreator),
            creatorDeltaWei: '0',
            closed: true,
          },
          creatorToInvalidate: null as string | null,
        };
      }

      const nextAcceptedMs = Math.max(prevAcceptedMs, millis);
      const rawCumulative = (BigInt(nextAcceptedMs) * rate) / 60_000n;
      const clampedCumulative = rawCumulative > maximum ? maximum : rawCumulative;
      const effectiveCharged = clampedCumulative > prevCharged ? clampedCumulative : prevCharged;
      const delta = effectiveCharged - prevCharged;

      const prevCreatorCum = computeCreatorShare(prevCharged);
      const nextCreatorCum = computeCreatorShare(effectiveCharged);
      const creatorDelta = nextCreatorCum - prevCreatorCum;

      const lots = await this.loadHoldLotsOrdered(c, input.holdId, env);
      let accruedPlatform = false;

      if (delta > 0n) {
        if (await this.posting(c, buyerOwner, `charge:${input.holdId}:${effectiveCharged}`, delta, 'stream-charge', env)) {
          let toSpend = delta;
          const spentBySource = new Map<Source, bigint>();
          for (const lot of lots) {
            const lotRem = BigInt(lot.remaining);
            const take = lotRem < toSpend ? lotRem : toSpend;
            if (!take) break;
            const src = assertSource(lot.source);
            lot.remaining = String(lotRem - take);
            await c.query(
              'UPDATE credit_lots SET reserved=reserved-$3,spent=spent+$3 WHERE environment=$1 AND id=$2',
              [env, lot.lot_id, String(take)],
            );
            await c.query(
              'UPDATE credit_hold_lots SET remaining=remaining-$4 WHERE environment=$1 AND hold_id=$2 AND lot_id=$3',
              [env, input.holdId, lot.lot_id, String(take)],
            );
            spentBySource.set(src, (spentBySource.get(src) ?? 0n) + take);
            toSpend -= take;
          }
          if (toSpend > 0n) throw fail('Charge attribution missing');
          for (const [src, amt] of spentBySource.entries()) {
            await c.query(
              'UPDATE credit_accounts SET spent=spent+$4 WHERE environment=$1 AND owner=$2 AND source=$3',
              [env, buyerOwner, src, String(amt)],
            );
          }

          const hasThirdPartyCreator = Boolean(creatorOwner && creatorOwner !== buyerOwner);
          if (creatorDelta > 0n && hasThirdPartyCreator && creatorOwner) {
            const royaltyId = `royalty:stream:${input.holdId}:${effectiveCharged}`;
            if (await this.posting(c, creatorOwner, royaltyId, creatorDelta, 'royalty-mint', env)) {
              await c.query(
                `INSERT INTO credit_lots (environment, id, owner, capture_id, source, amount, available)
                 VALUES ($1, $2, $3, $4, 'royalties', $5, $5)
                 ON CONFLICT DO NOTHING`,
                [env, royaltyId, creatorOwner, royaltyId, String(creatorDelta)],
              );
              await c.query(
                `UPDATE credit_accounts
                 SET available = available + $4
                 WHERE environment=$1 AND owner=$2 AND source=$3`,
                [env, creatorOwner, 'royalties', String(creatorDelta)],
              );
            }
          }

          const fiatSpent = (spentBySource.get('card') ?? 0n) + (spentBySource.get('royalties') ?? 0n);
          if (fiatSpent > 0n) {
            const platformShare = hasThirdPartyCreator ? fiatSpent - computeCreatorShare(fiatSpent) : fiatSpent;
            if (platformShare > 0n) {
              accruedPlatform = await this.accruePlatform(
                c,
                env,
                `${hasThirdPartyCreator ? 'stream_fee' : 'service'}:${input.holdId}:${effectiveCharged}`,
                hasThirdPartyCreator ? 'stream_fee' : 'service',
                platformShare,
              );
            }
          }
        }
      }

      const terminal = input.terminal === true;
      if (terminal) {
        const toRelease = maximum - effectiveCharged;
        if (await this.posting(c, buyerOwner, `release:${input.holdId}`, toRelease, 'stream-release', env)) {
          const releasedBySource = new Map<Source, bigint>();
          for (const lot of lots) {
            const lotRem = BigInt(lot.remaining);
            if (lotRem <= 0n) continue;
            const src = assertSource(lot.source);
            await c.query(
              'UPDATE credit_lots SET reserved=reserved-$3,available=available+$3 WHERE environment=$1 AND id=$2',
              [env, lot.lot_id, String(lotRem)],
            );
            releasedBySource.set(src, (releasedBySource.get(src) ?? 0n) + lotRem);
          }
          await c.query('UPDATE credit_hold_lots SET remaining=0 WHERE environment=$1 AND hold_id=$2', [
            env,
            input.holdId,
          ]);
          for (const [src, amt] of releasedBySource.entries()) {
            await c.query(
              'UPDATE credit_accounts SET available=available+$4 WHERE environment=$1 AND owner=$2 AND source=$3',
              [env, buyerOwner, src, String(amt)],
            );
          }
        }
      }

      const nextCtx = {
        ...ctx,
        acceptedMs: nextAcceptedMs,
        billedWei: String(effectiveCharged),
        creatorRoyaltiesPaidWei: String(nextCreatorCum),
        lastCheckpointAt: Date.now(),
      };
      await c.query(
        'UPDATE credit_holds SET charged=$3, closed=$4, context=$5 WHERE environment=$1 AND id=$2',
        [env, input.holdId, String(effectiveCharged), terminal, JSON.stringify(nextCtx)],
      );

      return {
        result: {
          status: (effectiveCharged > 0n ? 'confirmed' : 'skipped') as 'confirmed' | 'skipped',
          acceptedListenedSeconds: nextAcceptedMs / 1000,
          billedWei: String(effectiveCharged),
          deltaWei: String(delta),
          creatorRoyaltiesWei: String(nextCreatorCum),
          creatorDeltaWei: String(creatorDelta),
          closed: terminal,
        },
        creatorToInvalidate: creatorDelta > 0n && creatorOwner ? creatorOwner : null,
        accruedPlatform,
      };
    });

    await this.invalidateOwner(buyerOwner, false, env);
    if (outcome.creatorToInvalidate) {
      await this.invalidateOwner(outcome.creatorToInvalidate, false, env);
    }
    if (outcome.accruedPlatform) notifyPlatformRevenue(env);
    return outcome.result;
  }

  /**
   * Atomically debits buyer credits (promo -> card -> royalties)
   * AND mints creator 'royalties' in the same Postgres transaction.
   */
  async settleAtomic(input: AtomicInput): Promise<AtomicResult> {
    identifier(input.id);
    positive(input.grossAtomics);
    if (input.creatorAtomics < 0n || input.creatorAtomics > input.grossAtomics) {
      throw fail('Invalid creator royalty share', 400);
    }
    const env = input.env ?? this.environment;
    const buyerOwner = normalizeOwner(input.buyerOwner);
    const creatorOwner = normalizeOwner(input.creatorOwner);
    if (buyerOwner === creatorOwner) {
      throw fail('Cannot settle payment to yourself', 409);
    }

    const allowedSources: readonly Source[] = AUTO_BURN_ORDER;

    const platformAtomics = input.grossAtomics - input.creatorAtomics;

    const outcome = await this.tx(async (c) => {
      const lockTargets: Array<{ owner: string; source: Source }> = allowedSources.map((source) => ({
        owner: buyerOwner,
        source,
      }));
      lockTargets.push({ owner: creatorOwner, source: 'royalties' });
      const locked = await this.lockAccountsOrdered(c, lockTargets, env);

      const postingKind = input.kind || 'atomic-settlement';
      const newlyPosted = await this.posting(c, buyerOwner, `atomic:${input.id}`, input.grossAtomics, postingKind, env);
      if (!newlyPosted) {
        let buyerAvail = 0n;
        for (const src of allowedSources) {
          buyerAvail += BigInt(locked.get(`${buyerOwner}:${src}`)?.available ?? '0');
        }
        const creatorAvail = BigInt(locked.get(`${creatorOwner}:royalties`)?.available ?? '0');
        return {
          result: {
            settled: false,
            primarySource: allowedSources[0],
            sourcesUsed: {} as Partial<Record<Source, string>>,
            grossAtomics: String(input.grossAtomics),
            creatorAtomics: String(input.creatorAtomics),
            platformAtomics: String(platformAtomics),
            buyerAvailableAtomics: String(buyerAvail),
            creatorRoyaltiesAtomics: String(creatorAvail),
          },
          accruedPlatform: false,
        };
      }

      const lots = (
        await c.query(
          `SELECT * FROM credit_lots
           WHERE environment = $1
             AND owner = $2
             AND source = ANY($3::text[])
             AND available > 0
             AND NOT disputed
           ORDER BY CASE source WHEN 'promo' THEN 0 WHEN 'card' THEN 1 WHEN 'royalties' THEN 2 ELSE 3 END, created_at, id
           FOR UPDATE`,
          [env, buyerOwner, [...allowedSources]],
        )
      ).rows;

      let remaining = input.grossAtomics;
      const debitBySource = new Map<Source, bigint>();
      let primarySource: Source = allowedSources[0];
      let first = true;

      for (const lot of lots) {
        const take = BigInt(lot.available) < remaining ? BigInt(lot.available) : remaining;
        if (!take) break;
        const src = assertSource(lot.source);
        if (first) {
          primarySource = src;
          first = false;
        }
        await c.query(
          'UPDATE credit_lots SET available = available - $3, spent = spent + $3 WHERE environment=$1 AND id=$2',
          [env, lot.id, String(take)],
        );
        debitBySource.set(src, (debitBySource.get(src) ?? 0n) + take);
        remaining -= take;
      }

      if (remaining > 0n) {
        throw fail('Insufficient available credits', 402);
      }

      for (const [src, amt] of debitBySource.entries()) {
        await c.query(
          'UPDATE credit_accounts SET available = available - $4, spent = spent + $4 WHERE environment=$1 AND owner=$2 AND source=$3',
          [env, buyerOwner, src, String(amt)],
        );
      }

      let creatorRoyaltiesAvail = BigInt(locked.get(`${creatorOwner}:royalties`)?.available ?? '0');
      if (input.creatorAtomics > 0n) {
        const royaltyId = `royalty:${input.id}`;
        if (await this.posting(c, creatorOwner, royaltyId, input.creatorAtomics, 'royalty-mint', env)) {
          await c.query(
            `INSERT INTO credit_lots (environment, id, owner, capture_id, source, amount, available)
             VALUES ($1, $2, $3, $4, 'royalties', $5, $5)
             ON CONFLICT DO NOTHING`,
            [env, royaltyId, creatorOwner, royaltyId, String(input.creatorAtomics)],
          );
          const updatedCreator = (
            await c.query(
              `UPDATE credit_accounts
               SET available = available + $4
               WHERE environment=$1 AND owner=$2 AND source=$3
               RETURNING available`,
              [env, creatorOwner, 'royalties', String(input.creatorAtomics)],
            )
          ).rows[0];
          creatorRoyaltiesAvail = BigInt(updatedCreator.available);
        }
      }

      const fiatSpent = (debitBySource.get('card') ?? 0n) + (debitBySource.get('royalties') ?? 0n);
      let accruedPlatform = false;
      if (fiatSpent > 0n) {
        const fiatCreator = (fiatSpent * input.creatorAtomics) / input.grossAtomics;
        const fiatPlatform = fiatSpent - fiatCreator;
        if (fiatPlatform > 0n) {
          accruedPlatform = await this.accruePlatform(
            c,
            env,
            `license_fee:${input.id}`,
            'license_fee',
            fiatPlatform,
          );
        }
      }

      const buyerTotalRes = (
        await c.query(
          'SELECT coalesce(sum(available), 0)::text AS avail FROM credit_accounts WHERE environment=$1 AND owner=$2',
          [env, buyerOwner],
        )
      ).rows[0];

      const sourcesUsed: Partial<Record<Source, string>> = {};
      for (const [src, amt] of debitBySource.entries()) {
        sourcesUsed[src] = String(amt);
      }

      return {
        result: {
          settled: true,
          primarySource,
          sourcesUsed,
          grossAtomics: String(input.grossAtomics),
          creatorAtomics: String(input.creatorAtomics),
          platformAtomics: String(platformAtomics),
          buyerAvailableAtomics: String(buyerTotalRes?.avail ?? '0'),
          creatorRoyaltiesAtomics: String(creatorRoyaltiesAvail),
        },
        accruedPlatform,
      };
    });

    await this.invalidateOwner(buyerOwner, false, env);
    await this.invalidateOwner(creatorOwner, false, env);
    if (outcome.accruedPlatform) notifyPlatformRevenue(env);
    return outcome.result;
  }

  /**
   * Captures a previously reserved buyer credit hold and atomically splits settlement
   * between creator royalties and platform revenue in a single transaction.
   * Ensures license supply checks can run between reserveAuto() and settlement with
   * clean hold release (zero irreversible credit burn) on 409/error.
   */
  async settleHoldSplit(input: AtomicInput & { holdId: string }): Promise<AtomicResult> {
    identifier(input.id);
    identifier(input.holdId);
    positive(input.grossAtomics);
    if (input.creatorAtomics < 0n || input.creatorAtomics > input.grossAtomics) {
      throw fail('Invalid creator royalty share', 400);
    }
    const env = input.env ?? this.environment;
    const buyerOwner = normalizeOwner(input.buyerOwner);
    const creatorOwner = normalizeOwner(input.creatorOwner);
    if (buyerOwner === creatorOwner) {
      throw fail('Cannot settle payment to yourself', 409);
    }

    const allowedSources: readonly Source[] = AUTO_BURN_ORDER;
    const platformAtomics = input.grossAtomics - input.creatorAtomics;

    const outcome = await this.tx(async (c) => {
      const lockTargets: Array<{ owner: string; source: Source }> = allowedSources.map((source) => ({
        owner: buyerOwner,
        source,
      }));
      lockTargets.push({ owner: creatorOwner, source: 'royalties' });
      const locked = await this.lockAccountsOrdered(c, lockTargets, env);

      const hold = (
        await c.query(
          'SELECT * FROM credit_holds WHERE environment=$1 AND id=$2 AND owner=$3 FOR UPDATE',
          [env, input.holdId, buyerOwner],
        )
      ).rows[0];
      if (!hold) {
        throw fail('Credit hold not found', 404);
      }

      const postingKind = input.kind || 'atomic-settlement';
      const newlyPosted = await this.posting(c, buyerOwner, `atomic:${input.id}`, input.grossAtomics, postingKind, env);
      if (!newlyPosted || hold.closed) {
        let buyerAvail = 0n;
        for (const src of allowedSources) {
          buyerAvail += BigInt(locked.get(`${buyerOwner}:${src}`)?.available ?? '0');
        }
        const creatorAvail = BigInt(locked.get(`${creatorOwner}:royalties`)?.available ?? '0');
        return {
          result: {
            settled: false,
            primarySource: allowedSources[0],
            sourcesUsed: {} as Partial<Record<Source, string>>,
            grossAtomics: String(input.grossAtomics),
            creatorAtomics: String(input.creatorAtomics),
            platformAtomics: String(platformAtomics),
            buyerAvailableAtomics: String(buyerAvail),
            creatorRoyaltiesAtomics: String(creatorAvail),
          },
          accruedPlatform: false,
        };
      }

      const holdLots = await this.loadHoldLotsOrdered(c, input.holdId, env);
      let remaining = input.grossAtomics;
      const debitBySource = new Map<Source, bigint>();
      const releaseBySource = new Map<Source, bigint>();
      let primarySource: Source = allowedSources[0];
      let first = true;

      for (const lot of holdLots) {
        const lotRem = BigInt(lot.remaining);
        if (lotRem <= 0n) continue;
        const src = assertSource(lot.source);
        const take = lotRem < remaining ? lotRem : remaining;
        const excess = lotRem - take;
        if (take > 0n) {
          if (first) {
            primarySource = src;
            first = false;
          }
          await c.query(
            'UPDATE credit_lots SET reserved = reserved - $3, spent = spent + $3 WHERE environment=$1 AND id=$2',
            [env, lot.lot_id, String(take)],
          );
          debitBySource.set(src, (debitBySource.get(src) ?? 0n) + take);
          remaining -= take;
        }
        if (excess > 0n) {
          await c.query(
            'UPDATE credit_lots SET reserved = reserved - $3, available = available + $3 WHERE environment=$1 AND id=$2',
            [env, lot.lot_id, String(excess)],
          );
          releaseBySource.set(src, (releaseBySource.get(src) ?? 0n) + excess);
        }
      }

      if (remaining > 0n) {
        throw fail('Insufficient reserved credits in hold', 402);
      }

      await c.query('UPDATE credit_hold_lots SET remaining = 0 WHERE environment=$1 AND hold_id=$2', [
        env,
        input.holdId,
      ]);
      for (const [src, amt] of debitBySource.entries()) {
        await c.query(
          'UPDATE credit_accounts SET spent = spent + $4 WHERE environment=$1 AND owner=$2 AND source=$3',
          [env, buyerOwner, src, String(amt)],
        );
      }
      for (const [src, amt] of releaseBySource.entries()) {
        await c.query(
          'UPDATE credit_accounts SET available = available + $4 WHERE environment=$1 AND owner=$2 AND source=$3',
          [env, buyerOwner, src, String(amt)],
        );
      }
      await c.query('UPDATE credit_holds SET charged = $3, closed = true WHERE environment=$1 AND id=$2', [
        env,
        input.holdId,
        String(input.grossAtomics),
      ]);

      let creatorRoyaltiesAvail = BigInt(locked.get(`${creatorOwner}:royalties`)?.available ?? '0');
      if (input.creatorAtomics > 0n) {
        const royaltyId = `royalty:${input.id}`;
        if (await this.posting(c, creatorOwner, royaltyId, input.creatorAtomics, 'royalty-mint', env)) {
          await c.query(
            `INSERT INTO credit_lots (environment, id, owner, capture_id, source, amount, available)
             VALUES ($1, $2, $3, $4, 'royalties', $5, $5)
             ON CONFLICT DO NOTHING`,
            [env, royaltyId, creatorOwner, royaltyId, String(input.creatorAtomics)],
          );
          const updatedCreator = (
            await c.query(
              `UPDATE credit_accounts
               SET available = available + $4
               WHERE environment=$1 AND owner=$2 AND source=$3
               RETURNING available`,
              [env, creatorOwner, 'royalties', String(input.creatorAtomics)],
            )
          ).rows[0];
          creatorRoyaltiesAvail = BigInt(updatedCreator.available);
        }
      }

      const fiatSpent = (debitBySource.get('card') ?? 0n) + (debitBySource.get('royalties') ?? 0n);
      let accruedPlatform = false;
      if (fiatSpent > 0n) {
        const fiatCreator = (fiatSpent * input.creatorAtomics) / input.grossAtomics;
        const fiatPlatform = fiatSpent - fiatCreator;
        if (fiatPlatform > 0n) {
          accruedPlatform = await this.accruePlatform(
            c,
            env,
            `license_fee:${input.id}`,
            'license_fee',
            fiatPlatform,
          );
        }
      }

      const buyerTotalRes = (
        await c.query(
          'SELECT coalesce(sum(available), 0)::text AS avail FROM credit_accounts WHERE environment=$1 AND owner=$2',
          [env, buyerOwner],
        )
      ).rows[0];

      const sourcesUsed: Partial<Record<Source, string>> = {};
      for (const [src, amt] of debitBySource.entries()) {
        sourcesUsed[src] = String(amt);
      }

      return {
        result: {
          settled: true,
          primarySource,
          sourcesUsed,
          grossAtomics: String(input.grossAtomics),
          creatorAtomics: String(input.creatorAtomics),
          platformAtomics: String(platformAtomics),
          buyerAvailableAtomics: String(buyerTotalRes?.avail ?? '0'),
          creatorRoyaltiesAtomics: String(creatorRoyaltiesAvail),
        },
        accruedPlatform,
      };
    });

    await this.invalidateOwner(buyerOwner, false, env);
    await this.invalidateOwner(creatorOwner, false, env);
    if (outcome.accruedPlatform) notifyPlatformRevenue(env);
    return outcome.result;
  }

  /**
   * Releases abandoned open metered stream holds idle for more than maxAgeMs (default >4h).
   */
  async recoverAbandonedStreamHolds(maxAgeMs = ABANDONED_STREAM_HOLD_MS): Promise<number> {
    const rows = (
      await this.tx((c) =>
        c.query(
          `SELECT id, owner, created_at, context
           FROM credit_holds
           WHERE environment = $1
             AND NOT closed
             AND owner IS NOT NULL
             AND context->>'kind' = 'stream'
           ORDER BY created_at
           LIMIT 50`,
          [this.environment],
        ),
      )
    ).rows;

    const now = Date.now();
    let recovered = 0;
    for (const row of rows) {
      const ctx = row.context && typeof row.context === 'object' ? row.context : {};
      const lastActivity = Number(ctx.lastCheckpointAt || ctx.startedAt || new Date(row.created_at).getTime());
      if (Number.isFinite(lastActivity) && now - lastActivity > maxAgeMs) {
        await this.release(row.owner, row.id);
        recovered += 1;
      }
    }
    return recovered;
  }
}

let store: CreditStore | undefined;
export function creditStore(): CreditStore {
  const mode = getNetworkMode();
  const environment: Environment = mode === 'mainnet' ? 'live' : 'sandbox';
  if (store && store.environment === environment) return store;
  const url = process.env.USER_DATABASE_URL;
  if (!url) throw new Error('Credits database unavailable');
  neonConfig.webSocketConstructor = ws;
  store = new CreditStore(new NeonPool({ connectionString: url, max: 8 }) as Pool, environment);
  return store;
}
