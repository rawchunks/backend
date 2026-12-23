import { randomUUID } from 'node:crypto';
import { Pool as NeonPool, neonConfig } from '@neondatabase/serverless';
import type Stripe from 'stripe';
import ws from 'ws';
import { valkey } from '../broker/valkey.js';
import {
  ATOMICS_PER_DOLLAR,
  Failure,
  getStripeClient,
  getUsdToEurUnitCents,
  mapStripeError,
  resolveMode,
  type Mode,
} from '../checkout/stripe.js';
import { creditStore, type Environment, type PlatformMetrics } from '../credits/store.js';
import { payoutsStore } from './store.js';

export type PayoutMethod = 'instant' | 'standard';
export type PayoutStatus = 'submitted' | 'paid' | 'failed';
export type Trigger = 'spend' | 'webhook' | 'reconcile' | 'admin';

export const MIN_EUR_PAYOUT_CENTS = 100;
const LOCK_TTL_MS = 30_000;
const COALESCE_DELAY_MS = 1_000;
const MIGRATION_LOCK_ID = 20261225;
const STATEMENT_DESCRIPTOR = 'RAWCHUNKS REV';

const RELEASE_LOCK_LUA = `
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
`;

export interface Connection {
  query(sql: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
  release(): void;
}

export interface Pool {
  query(sql: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
  connect(): Promise<Connection>;
  end?(): Promise<void>;
}

export interface PlatformPayout {
  environment: Environment;
  id: string;
  amountCents: number;
  currency: string;
  method: PayoutMethod;
  stripePayoutId: string | null;
  status: PayoutStatus;
  error: string | null;
  createdAt: Date;
  settledAt: Date | null;
}

export interface PlatformSummary {
  mode: Mode;
  currency: 'eur';
  eurUnitCents: number;
  earnedAtomics: string;
  earnedEurCents: number;
  feesEurCents: number;
  paidOutEurCents: number;
  earnedNetEurCents: number;
  creatorReserveAtomics: string;
  creatorReserveEurCents: number;
  stripeAvailableEurCents: number;
  stripePendingEurCents: number;
  stripeInstantAvailableEurCents: number;
  instantEligible: boolean;
  instantWithdrawableEurCents: number;
  standardWithdrawableEurCents: number;
  withdrawableEurCents: number;
  minPayoutEurCents: number;
  payouts: Array<{
    id: string;
    amountCents: number;
    currency: string;
    method: PayoutMethod;
    stripePayoutId: string | null;
    status: PayoutStatus;
    error: string | null;
    createdAt: string;
    settledAt: string | null;
  }>;
}

export interface PlatformDeps {
  store?: PlatformStore;
  stripe?: Stripe;
  getMetrics?: (env: Environment) => Promise<PlatformMetrics>;
  sumActiveCreatorPayouts?: () => Promise<bigint>;
  getEurUnitCents?: (mode: Mode) => Promise<number | null>;
  now?: () => number;
}

const SCHEMA = `
CREATE TABLE IF NOT EXISTS platform_payouts (
  environment text NOT NULL,
  id text NOT NULL,
  amount_cents bigint NOT NULL CHECK (amount_cents > 0),
  currency text NOT NULL DEFAULT 'eur',
  method text NOT NULL CHECK (method IN ('instant', 'standard')),
  stripe_payout_id text UNIQUE,
  status text NOT NULL DEFAULT 'submitted' CHECK (status IN ('submitted', 'paid', 'failed')),
  error text,
  created_at timestamptz NOT NULL DEFAULT now(),
  settled_at timestamptz,
  PRIMARY KEY (environment, id)
);
`;

function toDate(value: unknown): Date {
  if (value instanceof Date) return value;
  if (typeof value === 'string' || typeof value === 'number') {
    const parsed = new Date(value);
    if (!Number.isNaN(parsed.getTime())) return parsed;
  }
  throw new Failure('Stored platform payout timestamp is corrupted.', 500, 'corrupted_state', false);
}

function toOptionalDate(value: unknown): Date | null {
  if (value === null || value === undefined) return null;
  return toDate(value);
}

function mapRow(row: Record<string, unknown>): PlatformPayout {
  return {
    environment: row.environment as Environment,
    id: String(row.id),
    amountCents: Number(BigInt(String(row.amount_cents))),
    currency: String(row.currency),
    method: row.method as PayoutMethod,
    stripePayoutId:
      row.stripe_payout_id !== null && row.stripe_payout_id !== undefined
        ? String(row.stripe_payout_id)
        : null,
    status: row.status as PayoutStatus,
    error: row.error !== null && row.error !== undefined ? String(row.error) : null,
    createdAt: toDate(row.created_at),
    settledAt: toOptionalDate(row.settled_at),
  };
}

export function projectPlatformPayout(row: PlatformPayout) {
  return {
    id: row.id,
    amountCents: row.amountCents,
    currency: row.currency,
    method: row.method,
    stripePayoutId: row.stripePayoutId,
    status: row.status,
    error: row.error,
    createdAt: row.createdAt.toISOString(),
    settledAt: row.settledAt ? row.settledAt.toISOString() : null,
  };
}

export function usdAtomicsToEurCentsFloor(atomics: bigint, eurUnitCents: number): number {
  if (atomics <= 0n || eurUnitCents <= 0) return 0;
  return Number((atomics * BigInt(eurUnitCents)) / ATOMICS_PER_DOLLAR);
}

export function usdAtomicsToEurCentsCeil(atomics: bigint, eurUnitCents: number): number {
  if (atomics <= 0n || eurUnitCents <= 0) return 0;
  return Number((atomics * BigInt(eurUnitCents) + ATOMICS_PER_DOLLAR - 1n) / ATOMICS_PER_DOLLAR);
}

function sumCurrencyCents(buckets: ReadonlyArray<{ amount: number; currency: string }> | undefined, currency: string): number {
  if (!Array.isArray(buckets)) return 0;
  let total = 0;
  for (const item of buckets) {
    if (item && typeof item.currency === 'string' && item.currency.toLowerCase() === currency) {
      if (typeof item.amount === 'number' && Number.isFinite(item.amount)) {
        total += Math.trunc(item.amount);
      }
    }
  }
  return total;
}

export class PlatformStore {
  private readonly nowFn: () => number;

  constructor(
    public readonly pool: Pool,
    public readonly environment: Environment,
    options: { now?: () => number } = {},
  ) {
    this.nowFn = options.now ?? (() => Date.now());
  }

  async tx<T>(run: (connection: Connection) => Promise<T>): Promise<T> {
    const connection = await this.pool.connect();
    try {
      await connection.query('BEGIN');
      const result = await run(connection);
      await connection.query('COMMIT');
      return result;
    } catch (error) {
      try {
        await connection.query('ROLLBACK');
      } catch {
        // Ignore rollback failure
      }
      throw error;
    } finally {
      connection.release();
    }
  }

  async migrate(): Promise<void> {
    await this.tx(async (c) => {
      await c.query('SELECT pg_advisory_xact_lock($1)', [MIGRATION_LOCK_ID]);
      for (const statement of SCHEMA.split(';').filter((part) => part.trim().length > 0)) {
        await c.query(statement);
      }
      await c.query(
        'CREATE INDEX IF NOT EXISTS platform_payouts_env_created_idx ON platform_payouts (environment, created_at DESC)',
      );
    });
  }

  async close(): Promise<void> {
    await this.pool.end?.();
  }

  async createPayout(input: {
    id: string;
    amountCents: number;
    currency: string;
    method: PayoutMethod;
  }): Promise<PlatformPayout> {
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `INSERT INTO platform_payouts (
         environment, id, amount_cents, currency, method, status, created_at
       ) VALUES ($1, $2, $3, $4, $5, 'submitted', $6)
       RETURNING *`,
      [this.environment, input.id, String(input.amountCents), input.currency.toLowerCase(), input.method, now],
    );
    return mapRow(res.rows[0]);
  }

  async markSubmitted(
    id: string,
    stripePayoutId: string,
    status: PayoutStatus = 'submitted',
  ): Promise<PlatformPayout | null> {
    const now = status === 'paid' ? new Date(this.nowFn()) : null;
    const res = await this.pool.query(
      `UPDATE platform_payouts
       SET stripe_payout_id = $3,
           status = $4,
           error = NULL,
           settled_at = COALESCE($5::timestamptz, settled_at)
       WHERE environment = $1 AND id = $2
       RETURNING *`,
      [this.environment, id, stripePayoutId, status, now],
    );
    return res.rows[0] ? mapRow(res.rows[0]) : null;
  }

  async markFailedById(id: string, errorMessage: string): Promise<PlatformPayout | null> {
    const res = await this.pool.query(
      `UPDATE platform_payouts
       SET status = 'failed',
           error = $3
       WHERE environment = $1 AND id = $2 AND status <> 'paid'
       RETURNING *`,
      [this.environment, id, errorMessage.slice(0, 500)],
    );
    return res.rows[0] ? mapRow(res.rows[0]) : null;
  }

  async markPaidByStripeId(stripePayoutId: string): Promise<PlatformPayout | null> {
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `UPDATE platform_payouts
       SET status = 'paid',
           error = NULL,
           settled_at = COALESCE(settled_at, $3)
       WHERE environment = $1 AND stripe_payout_id = $2
       RETURNING *`,
      [this.environment, stripePayoutId, now],
    );
    return res.rows[0] ? mapRow(res.rows[0]) : null;
  }

  async markFailedByStripeId(stripePayoutId: string, errorMessage: string): Promise<PlatformPayout | null> {
    const res = await this.pool.query(
      `UPDATE platform_payouts
       SET status = 'failed',
           error = $3
       WHERE environment = $1 AND stripe_payout_id = $2 AND status <> 'paid'
       RETURNING *`,
      [this.environment, stripePayoutId, errorMessage.slice(0, 500)],
    );
    return res.rows[0] ? mapRow(res.rows[0]) : null;
  }

  async sumCommittedEurCents(): Promise<number> {
    const res = await this.pool.query(
      `SELECT COALESCE(SUM(amount_cents), 0)::text AS total
       FROM platform_payouts
       WHERE environment = $1 AND status IN ('submitted', 'paid')`,
      [this.environment],
    );
    return Number(BigInt(String(res.rows[0]?.total ?? '0')));
  }

  async listPayouts(limit = 25): Promise<PlatformPayout[]> {
    const safeLimit = Math.max(1, Math.min(100, Math.floor(limit)));
    const res = await this.pool.query(
      `SELECT * FROM platform_payouts
       WHERE environment = $1
       ORDER BY created_at DESC
       LIMIT $2`,
      [this.environment, safeLimit],
    );
    return res.rows.map(mapRow);
  }
}

let cachedPlatformStore: PlatformStore | undefined;

export function platformPayoutStore(): PlatformStore {
  const environment = resolveMode();
  if (cachedPlatformStore && cachedPlatformStore.environment === environment) return cachedPlatformStore;
  const url = process.env.USER_DATABASE_URL;
  if (!url) throw new Failure('Platform payouts database unavailable.', 503, 'payouts_unavailable', true);
  neonConfig.webSocketConstructor = ws;
  cachedPlatformStore = new PlatformStore(
    new NeonPool({ connectionString: url, max: 4 }) as unknown as Pool,
    environment,
  );
  return cachedPlatformStore;
}

