import { Pool as NeonPool, neonConfig } from '@neondatabase/serverless';
import ws from 'ws';
import { Failure, normalizeOwner, resolveMode, type Mode } from './stripe.js';

export type Environment = Mode;
export type Purpose = 'topup' | 'license';
export type Status = 'reserving' | 'open' | 'fulfilled' | 'expired';
export type Claim = 'claimed' | 'duplicate' | 'in_progress';

export interface Connection {
  query(sql: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
  release(): void;
}

export interface Pool {
  query(sql: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
  connect(): Promise<Connection>;
  end?(): Promise<void>;
}

export interface Customer {
  environment: Environment;
  owner: string;
  stripeCustomerId: string;
  createdAt: Date;
}

export interface Session {
  environment: Environment;
  id: string;
  stripeSessionId: string;
  owner: string;
  purpose: Purpose;
  packId: string | null;
  songId: string | null;
  creditAtomics: bigint;
  status: Status;
  stripePaymentIntentId: string | null;
  stripeChargeId: string | null;
  createdAt: Date;
  updatedAt: Date;
}

export interface Options {
  now?: () => number;
}

const MIGRATION_LOCK_ID = 20261220;
const DEFAULT_EVENT_STALE_MS = 120_000;
export const DEFAULT_REUSE_WINDOW_MS = 20 * 60 * 1_000;

const SCHEMA = `
CREATE TABLE IF NOT EXISTS checkout_customers (
  environment text NOT NULL CHECK (environment IN ('sandbox', 'live')),
  owner text NOT NULL,
  stripe_customer_id text NOT NULL UNIQUE,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (environment, owner)
);
CREATE TABLE IF NOT EXISTS checkout_sessions (
  environment text NOT NULL,
  id text NOT NULL,
  stripe_session_id text NOT NULL UNIQUE,
  owner text NOT NULL,
  purpose text NOT NULL CHECK (purpose IN ('topup', 'license')),
  pack_id text,
  song_id text,
  credit_atomics bigint NOT NULL CHECK (credit_atomics > 0),
  status text NOT NULL DEFAULT 'open' CHECK (status IN ('reserving', 'open', 'fulfilled', 'expired')),
  stripe_payment_intent_id text,
  stripe_charge_id text,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (environment, id)
);
CREATE TABLE IF NOT EXISTS checkout_events (
  environment text NOT NULL,
  event_id text NOT NULL,
  event_type text NOT NULL,
  object_id text,
  processed boolean NOT NULL DEFAULT false,
  claimed_at timestamptz NOT NULL DEFAULT now(),
  processed_at timestamptz,
  PRIMARY KEY (environment, event_id)
);
`;

function toDate(value: unknown): Date {
  if (value instanceof Date) return value;
  if (typeof value === 'string' || typeof value === 'number') {
    const parsed = new Date(value);
    if (!Number.isNaN(parsed.getTime())) return parsed;
  }
  throw new Failure('Stored checkout timestamp is corrupted.', 500, 'corrupted_state', false);
}

function mapCustomerRow(row: Record<string, unknown>): Customer {
  return {
    environment: row.environment as Environment,
    owner: String(row.owner),
    stripeCustomerId: String(row.stripe_customer_id),
    createdAt: toDate(row.created_at),
  };
}

function mapSessionRow(row: Record<string, unknown>): Session {
  return {
    environment: row.environment as Environment,
    id: String(row.id),
    stripeSessionId: String(row.stripe_session_id),
    owner: String(row.owner),
    purpose: row.purpose as Purpose,
    packId: row.pack_id !== null && row.pack_id !== undefined ? String(row.pack_id) : null,
    songId: row.song_id !== null && row.song_id !== undefined ? String(row.song_id) : null,
    creditAtomics: BigInt(String(row.credit_atomics)),
    status: row.status as Status,
    stripePaymentIntentId:
      row.stripe_payment_intent_id !== null && row.stripe_payment_intent_id !== undefined
        ? String(row.stripe_payment_intent_id)
        : null,
    stripeChargeId:
      row.stripe_charge_id !== null && row.stripe_charge_id !== undefined
        ? String(row.stripe_charge_id)
        : null,
    createdAt: toDate(row.created_at),
    updatedAt: toDate(row.updated_at),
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
        'CREATE INDEX IF NOT EXISTS checkout_sessions_owner_idx ON checkout_sessions (environment, owner, created_at DESC)',
      );
      await c.query(
        "CREATE INDEX IF NOT EXISTS checkout_sessions_open_idx ON checkout_sessions (environment, updated_at) WHERE status IN ('open', 'reserving')",
      );
      await c.query(
        "CREATE INDEX IF NOT EXISTS checkout_sessions_open_topup_idx ON checkout_sessions (environment, owner) WHERE purpose = 'topup' AND status = 'open'",
      );
      await c.query(
        "CREATE INDEX IF NOT EXISTS checkout_sessions_open_license_idx ON checkout_sessions (environment, song_id) WHERE purpose = 'license' AND status IN ('open', 'reserving')",
      );
    });
  }

  async close(): Promise<void> {
    await this.pool.end?.();
  }

  async getCustomer(rawOwner: string): Promise<Customer | null> {
    const owner = normalizeOwner(rawOwner);
    const res = await this.pool.query(
      'SELECT * FROM checkout_customers WHERE environment=$1 AND owner=$2',
      [this.environment, owner],
    );
    return res.rows[0] ? mapCustomerRow(res.rows[0]) : null;
  }

  async upsertCustomer(rawOwner: string, stripeCustomerId: string): Promise<Customer> {
    const owner = normalizeOwner(rawOwner);
    const now = new Date(this.nowFn());
    const inserted = await this.pool.query(
      `INSERT INTO checkout_customers(environment, owner, stripe_customer_id, created_at)
       VALUES($1, $2, $3, $4)
       ON CONFLICT (environment, owner) DO NOTHING
       RETURNING *`,
      [this.environment, owner, stripeCustomerId, now],
    );
    if (inserted.rows[0]) return mapCustomerRow(inserted.rows[0]);
    const existing = await this.getCustomer(owner);
    if (!existing) {
      throw new Failure('Failed to store checkout customer record.', 500, 'corrupted_state', false);
    }
    return existing;
  }

  /**
   * Serializes concurrent license checkout reservations for a song without holding
   * Postgres locks across external Stripe HTTP calls:
   * 1. Short PG tx: lock supply, expire stale reservations, verify capacity, insert `'reserving'` slot, commit.
   * 2. Outside tx: invoke `createStripeSession` over HTTP.
   * 3. Short PG update: finalize slot to `'open'` with real Stripe session ID, or expire slot on failure.
   */
  async reserveLicenseSession(input: {
    songId: string;
    owner: string;
    maxSupply: number;
    issuedCount: number;
    staleAfterMs?: number;
    reservingTimeoutMs?: number;
    createStripeSession: (sessionId: string) => Promise<string>;
    sessionId: string;
    creditAtomics: bigint;
  }): Promise<Session> {
    const owner = normalizeOwner(input.owner);
    const staleMs = input.staleAfterMs ?? DEFAULT_REUSE_WINDOW_MS;
    const reservingTimeoutMs = input.reservingTimeoutMs ?? 120_000;
    const placeholderStripeId = `reserving:${input.sessionId}`;

    // Phase 1: Acquire short advisory lock + row lock, reserve capacity slot, and release PG lock immediately
    await this.tx(async (c) => {
      const now = new Date(this.nowFn());
      const openCutoff = new Date(this.nowFn() - staleMs);
      const reservingCutoff = new Date(this.nowFn() - reservingTimeoutMs);

      await c.query('SELECT pg_advisory_xact_lock(hashtext($1))', [`lic-supply:${this.environment}:${input.songId}`]);
      await c.query(
        `UPDATE checkout_sessions
         SET status = 'expired', updated_at = $5
         WHERE environment=$1 AND purpose='license' AND song_id=$2
           AND ((status='open' AND created_at <= $3) OR (status='reserving' AND created_at <= $4))`,
        [this.environment, input.songId, openCutoff, reservingCutoff, now],
      );
      const locked = await c.query(
        `SELECT id, owner
         FROM checkout_sessions
         WHERE environment=$1 AND purpose='license' AND song_id=$2 AND status IN ('open', 'reserving')
         FOR UPDATE`,
        [this.environment, input.songId],
      );

      const activeByOther = locked.rows.filter((r) => String(r.owner) !== owner).length;
      if (input.issuedCount + activeByOther >= input.maxSupply) {
        throw new Failure('All licenses for this track have been claimed.', 409, 'sold_out', false);
      }

      await c.query(
        `INSERT INTO checkout_sessions(
           environment, id, stripe_session_id, owner, purpose, pack_id, song_id,
           credit_atomics, status, created_at, updated_at
         ) VALUES($1,$2,$3,$4,'license',NULL,$5,$6,'reserving',$7,$7)
         RETURNING *`,
        [
          this.environment,
          input.sessionId,
          placeholderStripeId,
          owner,
          input.songId,
          String(input.creditAtomics),
          now,
        ],
      );
    });

    // Phase 2: External Stripe HTTP call strictly outside any Postgres transaction/lock
    let stripeSessionId: string;
    try {
      stripeSessionId = await input.createStripeSession(input.sessionId);
    } catch (err) {
      const failTime = new Date(this.nowFn());
      await this.pool.query(
        `UPDATE checkout_sessions
         SET status = 'expired', updated_at = $3
         WHERE environment=$1 AND id=$2 AND status='reserving'`,
        [this.environment, input.sessionId, failTime],
      ).catch(() => {});
      throw err;
    }

    // Phase 3: Finalize reserved slot with real Stripe session ID
    const doneTime = new Date(this.nowFn());
    const finalized = await this.pool.query(
      `UPDATE checkout_sessions
       SET stripe_session_id = $3, status = 'open', updated_at = $4
       WHERE environment=$1 AND id=$2 AND status='reserving'
       RETURNING *`,
      [this.environment, input.sessionId, stripeSessionId, doneTime],
    );
    if (!finalized.rows[0]) {
      throw new Failure('License checkout reservation expired before completion.', 409, 'reservation_expired', true);
    }
    return mapSessionRow(finalized.rows[0]);
  }

  async createSession(input: {
    id: string;
    stripeSessionId: string;
    owner: string;
    purpose: Purpose;
    packId?: string | null;
    songId?: string | null;
    creditAtomics: bigint;
  }): Promise<Session> {
    const owner = normalizeOwner(input.owner);
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `INSERT INTO checkout_sessions(
         environment, id, stripe_session_id, owner, purpose, pack_id, song_id,
         credit_atomics, status, created_at, updated_at
       ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,'open',$9,$9)
       RETURNING *`,
      [
        this.environment,
        input.id,
        input.stripeSessionId,
        owner,
        input.purpose,
        input.packId ?? null,
        input.songId ?? null,
        String(input.creditAtomics),
        now,
      ],
    );
    return mapSessionRow(res.rows[0]);
  }

  async getSession(id: string): Promise<Session | null> {
    const res = await this.pool.query(
      'SELECT * FROM checkout_sessions WHERE environment=$1 AND id=$2',
      [this.environment, id],
    );
    return res.rows[0] ? mapSessionRow(res.rows[0]) : null;
  }

  async getSessionByStripeId(stripeSessionId: string): Promise<Session | null> {
    const res = await this.pool.query(
      'SELECT * FROM checkout_sessions WHERE environment=$1 AND stripe_session_id=$2',
      [this.environment, stripeSessionId],
    );
    return res.rows[0] ? mapSessionRow(res.rows[0]) : null;
  }

  async getLatestOpenTopupSession(
    rawOwner: string,
    maxAgeMs = DEFAULT_REUSE_WINDOW_MS,
    packId?: string,
  ): Promise<Session | null> {
    const owner = normalizeOwner(rawOwner);
    const cutoff = new Date(this.nowFn() - maxAgeMs);
    const res = packId
      ? await this.pool.query(
          `SELECT * FROM checkout_sessions
           WHERE environment=$1 AND owner=$2 AND purpose='topup' AND status='open' AND created_at > $3 AND pack_id=$4
           ORDER BY created_at DESC
           LIMIT 1`,
          [this.environment, owner, cutoff, packId],
        )
      : await this.pool.query(
          `SELECT * FROM checkout_sessions
           WHERE environment=$1 AND owner=$2 AND purpose='topup' AND status='open' AND created_at > $3
           ORDER BY created_at DESC
           LIMIT 1`,
          [this.environment, owner, cutoff],
        );
    return res.rows[0] ? mapSessionRow(res.rows[0]) : null;
  }

  async expireStaleOpenSessions(
    rawOwner: string,
    staleAfterMs = DEFAULT_REUSE_WINDOW_MS,
  ): Promise<Session[]> {
    const owner = normalizeOwner(rawOwner);
    const now = new Date(this.nowFn());
    const cutoff = new Date(this.nowFn() - staleAfterMs);
    const res = await this.pool.query(
      `UPDATE checkout_sessions
       SET status = 'expired', updated_at = $4
       WHERE environment=$1 AND owner=$2 AND status='open' AND created_at <= $3
       RETURNING *`,
      [this.environment, owner, cutoff, now],
    );
    return res.rows.map(mapSessionRow);
  }

  async supersedeOpenSessions(
    rawOwner: string,
    purpose: Purpose,
    keepId?: string,
  ): Promise<Session[]> {
    const owner = normalizeOwner(rawOwner);
    const now = new Date(this.nowFn());
    const res = keepId
      ? await this.pool.query(
          `UPDATE checkout_sessions
           SET status = 'expired', updated_at = $5
           WHERE environment=$1 AND owner=$2 AND purpose=$3 AND status='open' AND id <> $4
           RETURNING *`,
          [this.environment, owner, purpose, keepId, now],
        )
      : await this.pool.query(
          `UPDATE checkout_sessions
           SET status = 'expired', updated_at = $4
           WHERE environment=$1 AND owner=$2 AND purpose=$3 AND status='open'
           RETURNING *`,
          [this.environment, owner, purpose, now],
        );
    return res.rows.map(mapSessionRow);
  }

  async sumOpenTopupAtomics(rawOwner: string, excludeSessionId?: string): Promise<bigint> {
    const owner = normalizeOwner(rawOwner);
    const res = excludeSessionId
      ? await this.pool.query(
          `SELECT COALESCE(SUM(credit_atomics), 0)::text AS total
           FROM checkout_sessions
           WHERE environment=$1 AND owner=$2 AND purpose='topup' AND status='open' AND id <> $3`,
          [this.environment, owner, excludeSessionId],
        )
      : await this.pool.query(
          `SELECT COALESCE(SUM(credit_atomics), 0)::text AS total
           FROM checkout_sessions
           WHERE environment=$1 AND owner=$2 AND purpose='topup' AND status='open'`,
          [this.environment, owner],
        );
    return BigInt(String(res.rows[0]?.total ?? '0'));
  }

  async markSessionExpired(id: string): Promise<Session | null> {
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `UPDATE checkout_sessions
       SET status = 'expired', updated_at = $3
       WHERE environment=$1 AND id=$2 AND status='open'
       RETURNING *`,
      [this.environment, id, now],
    );
    if (res.rows[0]) return mapSessionRow(res.rows[0]);
    return this.getSession(id);
  }

  async markSessionFulfilled(
    id: string,
    input: {
      creditAtomics?: bigint;
      packId?: string | null;
      stripePaymentIntentId?: string | null;
      stripeChargeId?: string | null;
    } = {},
  ): Promise<Session | null> {
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `UPDATE checkout_sessions
       SET status = 'fulfilled',
           credit_atomics = COALESCE($3::bigint, credit_atomics),
           pack_id = COALESCE($4::text, pack_id),
           stripe_payment_intent_id = COALESCE($5::text, stripe_payment_intent_id),
           stripe_charge_id = COALESCE($6::text, stripe_charge_id),
           updated_at = $7
       WHERE environment=$1 AND id=$2 AND status <> 'fulfilled'
       RETURNING *`,
      [
        this.environment,
        id,
        input.creditAtomics !== undefined ? String(input.creditAtomics) : null,
        input.packId ?? null,
        input.stripePaymentIntentId ?? null,
        input.stripeChargeId ?? null,
        now,
      ],
    );
    if (res.rows[0]) return mapSessionRow(res.rows[0]);
    return this.getSession(id);
  }

  async claimEvent(
    eventId: string,
    eventType: string,
    objectId?: string | null,
    staleMs = DEFAULT_EVENT_STALE_MS,
  ): Promise<Claim> {
    const now = new Date(this.nowFn());
    const inserted = await this.pool.query(
      `INSERT INTO checkout_events(environment, event_id, event_type, object_id, processed, claimed_at)
       VALUES($1, $2, $3, $4, false, $5)
       ON CONFLICT (environment, event_id) DO NOTHING
       RETURNING event_id`,
      [this.environment, eventId, eventType, objectId ?? null, now],
    );
    if (inserted.rows.length > 0) return 'claimed';

    const existing = await this.pool.query(
      'SELECT processed, claimed_at FROM checkout_events WHERE environment=$1 AND event_id=$2',
      [this.environment, eventId],
    );
    const row = existing.rows[0];
    if (!row) return 'in_progress';
    if (row.processed === true) return 'duplicate';

    const staleCutoff = new Date(this.nowFn() - staleMs);
    const reclaimed = await this.pool.query(
      `UPDATE checkout_events
       SET claimed_at = $3
       WHERE environment=$1 AND event_id=$2 AND NOT processed AND claimed_at <= $4
       RETURNING event_id`,
      [this.environment, eventId, now, staleCutoff],
    );
    return reclaimed.rows.length > 0 ? 'claimed' : 'in_progress';
  }

  async completeEvent(eventId: string): Promise<void> {
    const now = new Date(this.nowFn());
    await this.pool.query(
      `UPDATE checkout_events
       SET processed = true, processed_at = $3
       WHERE environment=$1 AND event_id=$2`,
      [this.environment, eventId, now],
    );
  }

  async releaseEvent(eventId: string): Promise<void> {
    await this.pool.query(
      'DELETE FROM checkout_events WHERE environment=$1 AND event_id=$2 AND NOT processed',
      [this.environment, eventId],
    );
  }
}

let cachedStore: Store | undefined;

export function checkoutStore(): Store {
  const environment = resolveMode();
  if (cachedStore && cachedStore.environment === environment) return cachedStore;
  const url = process.env.USER_DATABASE_URL;
  if (!url) throw new Failure('Checkout database unavailable.', 503, 'checkout_unavailable', true);
  neonConfig.webSocketConstructor = ws;
  cachedStore = new Store(new NeonPool({ connectionString: url, max: 6 }) as unknown as Pool, environment);
  return cachedStore;
}
