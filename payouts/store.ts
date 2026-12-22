import { Pool as NeonPool, neonConfig } from '@neondatabase/serverless';
import ws from 'ws';
import { Failure, normalizeOwner, resolveMode, type Mode } from '../checkout/stripe.js';
import type { AccountStatus } from './stripe.js';

export type Environment = Mode;
export type PayoutStatus = 'queued' | 'submitted' | 'paid' | 'failed';

export interface Connection {
  query(sql: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
  release(): void;
}

export interface Pool {
  query(sql: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
  connect(): Promise<Connection>;
  end?(): Promise<void>;
}

export interface Account {
  environment: Environment;
  owner: string;
  stripeAccountId: string;
  country: string;
  status: AccountStatus;
  createdAt: Date;
  updatedAt: Date;
}

export interface Payout {
  environment: Environment;
  id: string;
  owner: string;
  amountAtomics: bigint;
  currency: string;
  stripeTransferId: string | null;
  status: PayoutStatus;
  error: string | null;
  createdAt: Date;
  settledAt: Date | null;
}

export interface Options {
  now?: () => number;
}

const MIGRATION_LOCK_ID = 20261221;

const SCHEMA = `
CREATE TABLE IF NOT EXISTS payout_accounts (
  environment text NOT NULL,
  owner text NOT NULL,
  stripe_account_id text NOT NULL UNIQUE,
  country text NOT NULL,
  status text NOT NULL DEFAULT 'pending' CHECK (status IN ('unstarted', 'pending', 'restricted', 'active')),
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (environment, owner)
);
CREATE TABLE IF NOT EXISTS payouts (
  environment text NOT NULL,
  id text NOT NULL,
  owner text NOT NULL,
  amount_atomics bigint NOT NULL CHECK (amount_atomics > 0),
  currency text NOT NULL,
  stripe_transfer_id text,
  status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'submitted', 'paid', 'failed')),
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
  throw new Failure('Stored payout timestamp is corrupted.', 500, 'corrupted_state', false);
}

function toOptionalDate(value: unknown): Date | null {
  if (value === null || value === undefined) return null;
  return toDate(value);
}

function mapAccountRow(row: Record<string, unknown>): Account {
  return {
    environment: row.environment as Environment,
    owner: String(row.owner),
    stripeAccountId: String(row.stripe_account_id),
    country: String(row.country),
    status: row.status as AccountStatus,
    createdAt: toDate(row.created_at),
    updatedAt: toDate(row.updated_at),
  };
}

function mapPayoutRow(row: Record<string, unknown>): Payout {
  return {
    environment: row.environment as Environment,
    id: String(row.id),
    owner: String(row.owner),
    amountAtomics: BigInt(String(row.amount_atomics)),
    currency: String(row.currency),
    stripeTransferId:
      row.stripe_transfer_id !== null && row.stripe_transfer_id !== undefined
        ? String(row.stripe_transfer_id)
        : null,
    status: row.status as PayoutStatus,
    error: row.error !== null && row.error !== undefined ? String(row.error) : null,
    createdAt: toDate(row.created_at),
    settledAt: toOptionalDate(row.settled_at),
  };
}

export class Store {
  private readonly nowFn: () => number;

  constructor(
    public readonly pool: Pool,
    public readonly environment: Environment,
    options: Options = {},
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
        'CREATE INDEX IF NOT EXISTS payouts_owner_idx ON payouts (environment, owner, created_at DESC)',
      );
    });
  }

  async close(): Promise<void> {
    await this.pool.end?.();
  }

  async getAccount(rawOwner: string): Promise<Account | null> {
    const owner = normalizeOwner(rawOwner);
    const res = await this.pool.query(
      'SELECT * FROM payout_accounts WHERE environment=$1 AND owner=$2',
      [this.environment, owner],
    );
    return res.rows[0] ? mapAccountRow(res.rows[0]) : null;
  }

  async getAccountByStripeId(stripeAccountId: string): Promise<Account | null> {
    const res = await this.pool.query(
      'SELECT * FROM payout_accounts WHERE environment=$1 AND stripe_account_id=$2',
      [this.environment, stripeAccountId],
    );
    return res.rows[0] ? mapAccountRow(res.rows[0]) : null;
  }

  async insertAccountIfAbsent(input: {
    owner: string;
    stripeAccountId: string;
    country: string;
    status: AccountStatus;
  }): Promise<{ account: Account; inserted: boolean }> {
    const owner = normalizeOwner(input.owner);
    const now = new Date(this.nowFn());
    const inserted = await this.pool.query(
      `INSERT INTO payout_accounts(
         environment, owner, stripe_account_id, country, status, created_at, updated_at
       ) VALUES($1, $2, $3, $4, $5, $6, $6)
       ON CONFLICT (environment, owner) DO NOTHING
       RETURNING *`,
      [this.environment, owner, input.stripeAccountId, input.country.toUpperCase(), input.status, now],
    );
    if (inserted.rows[0]) {
      return { account: mapAccountRow(inserted.rows[0]), inserted: true };
    }
    const existing = await this.getAccount(owner);
    if (!existing) {
      throw new Failure('Failed to persist creator payout account.', 500, 'corrupted_state', false);
    }
    return { account: existing, inserted: false };
  }

  async updateAccountStatus(
    rawOwner: string,
    status: AccountStatus,
    country?: string | null,
  ): Promise<Account | null> {
    const owner = normalizeOwner(rawOwner);
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `UPDATE payout_accounts
       SET status = $3,
           country = COALESCE($4::text, country),
           updated_at = $5
       WHERE environment=$1 AND owner=$2
       RETURNING *`,
      [this.environment, owner, status, country ? country.toUpperCase() : null, now],
    );
    return res.rows[0] ? mapAccountRow(res.rows[0]) : null;
  }

  async createPayout(input: {
    id: string;
    owner: string;
    amountAtomics: bigint;
    currency: string;
  }): Promise<Payout> {
    const owner = normalizeOwner(input.owner);
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `INSERT INTO payouts(
         environment, id, owner, amount_atomics, currency, status, created_at
       ) VALUES($1, $2, $3, $4, $5, 'queued', $6)
       RETURNING *`,
      [
        this.environment,
        input.id,
        owner,
        String(input.amountAtomics),
        input.currency.toLowerCase(),
        now,
      ],
    );
    return mapPayoutRow(res.rows[0]);
  }

  async getPayout(id: string): Promise<Payout | null> {
    const res = await this.pool.query(
      'SELECT * FROM payouts WHERE environment=$1 AND id=$2',
      [this.environment, id],
    );
    return res.rows[0] ? mapPayoutRow(res.rows[0]) : null;
  }

  async listPayouts(rawOwner: string, limit = 20): Promise<Payout[]> {
    const owner = normalizeOwner(rawOwner);
    const safeLimit = Math.max(1, Math.min(50, Math.floor(limit)));
    const res = await this.pool.query(
      `SELECT * FROM payouts
       WHERE environment=$1 AND owner=$2
       ORDER BY created_at DESC
       LIMIT $3`,
      [this.environment, owner, safeLimit],
    );
    return res.rows.map(mapPayoutRow);
  }

  async markPayoutPaid(
    id: string,
    input: { stripeTransferId: string; currency?: string },
  ): Promise<Payout | null> {
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `UPDATE payouts
       SET status = 'paid',
           stripe_transfer_id = $3,
           currency = COALESCE($4::text, currency),
           error = NULL,
           settled_at = $5
       WHERE environment=$1 AND id=$2
       RETURNING *`,
      [
        this.environment,
        id,
        input.stripeTransferId,
        input.currency ? input.currency.toLowerCase() : null,
        now,
      ],
    );
    return res.rows[0] ? mapPayoutRow(res.rows[0]) : null;
  }

  async markPayoutFailed(id: string, errorMessage: string): Promise<Payout | null> {
    const res = await this.pool.query(
      `UPDATE payouts
       SET status = 'failed',
           error = $3
       WHERE environment=$1 AND id=$2 AND status <> 'paid'
       RETURNING *`,
      [this.environment, id, errorMessage.slice(0, 500)],
    );
    return res.rows[0] ? mapPayoutRow(res.rows[0]) : null;
  }

  async sumActiveCreatorPayoutsAtomics(): Promise<bigint> {
    const res = await this.pool.query(
      `SELECT COALESCE(SUM(amount_atomics), 0)::text AS total
       FROM payouts
       WHERE environment=$1 AND status IN ('queued', 'submitted')`,
      [this.environment],
    );
    return BigInt(String(res.rows[0]?.total ?? '0'));
  }
}

let cachedStore: Store | undefined;

export function payoutsStore(): Store {
  const environment = resolveMode();
  if (cachedStore && cachedStore.environment === environment) return cachedStore;
  const url = process.env.USER_DATABASE_URL;
  if (!url) throw new Failure('Payouts database unavailable.', 503, 'payouts_unavailable', true);
  neonConfig.webSocketConstructor = ws;
  cachedStore = new Store(new NeonPool({ connectionString: url, max: 6 }) as unknown as Pool, environment);
  return cachedStore;
}
