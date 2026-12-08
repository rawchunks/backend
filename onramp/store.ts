import { createCipheriv, createDecipheriv, createHash, randomBytes, randomUUID } from 'node:crypto';
import { Pool as NeonPool, neonConfig } from '@neondatabase/serverless';
import ws from 'ws';
import { getNetworkMode } from '../broker/chains.js';
import { deriveEncryptionKey, Failure, type Mode } from './stripe.js';

export interface Connection {
  query(sql: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
  release(): void;
}

export interface Pool {
  query(sql: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[]; rowCount?: number | null }>;
  connect(): Promise<Connection>;
  end?(): Promise<void>;
}

export type Environment = 'sandbox' | 'live';
export type Purpose = 'topup' | 'license';
export type Deposit = 'eip3009' | 'svm-delegate' | 'none';
export type Status =
  | 'created'
  | 'authorized'
  | 'checkout_started'
  | 'processing'
  | 'retry_deposit'
  | 'funded'
  | 'fulfilled'
  | 'failed';
export type Claim = 'claimed' | 'duplicate' | 'in_progress';

export interface Account {
  environment: Environment;
  userId: string;
  stripeCustomerId: string;
  email: string | null;
  accessToken: string;
  refreshToken: string | null;
  accessExpiresAt: Date;
  refreshExpiresAt: Date | null;
  createdAt: Date;
  updatedAt: Date;
}

export interface Credit {
  keyId: string;
  channelId: string;
  network: string;
  token: string;
  budgetLimit: string;
  budgetUsed: string;
  budgetReserved: string;
  budgetRemaining: string;
  fundingMode?: 'evm-batch' | 'svm-batch';
}

export interface Entry {
  environment: Environment;
  id: string;
  stripeSessionId: string;
  userId: string;
  purpose: Purpose;
  network: string;
  asset: string;
  walletAddress: string;
  destinationAmount: string;
  destinationAmountAtomics: string;
  sourceCurrency: string;
  sourceAmount: string | null;
  sourceTotalAmount: string | null;
  networkFee: string | null;
  transactionFee: string | null;
  depositMode: Deposit;
  channelId: string | null;
  status: Status;
  stripeStatus: string;
  depositPayload: unknown | null;
  depositTxHash: string | null;
  credit: Credit | null;
  stripeTxId: string | null;
  metadata: { [key: string]: unknown };
  attempts: number;
  nextRetryAt: Date | null;
  lastError: string | null;
  createdAt: Date;
  updatedAt: Date;
}

export interface Options {
  now?: () => number;
  encryptionKey?: Buffer;
}

const MIGRATION_LOCK_ID = 20261210;
const DEFAULT_LOCK_TTL_MS = 30_000;
const DEFAULT_EVENT_STALE_MS = 120_000;

const SCHEMA = `
CREATE TABLE IF NOT EXISTS onramp_customers (
  environment text NOT NULL,
  user_id text NOT NULL,
  stripe_customer_id text NOT NULL,
  email text,
  access_token_enc text NOT NULL,
  refresh_token_enc text,
  access_expires_at timestamptz NOT NULL,
  refresh_expires_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (environment, user_id)
);
CREATE TABLE IF NOT EXISTS onramp_sessions (
  environment text NOT NULL,
  id text NOT NULL,
  stripe_session_id text NOT NULL,
  user_id text NOT NULL,
  purpose text NOT NULL,
  network text NOT NULL,
  asset text NOT NULL,
  wallet_address text NOT NULL,
  destination_amount text NOT NULL,
  destination_amount_atomics text NOT NULL,
  source_currency text NOT NULL,
  source_amount text,
  source_total_amount text,
  network_fee text,
  transaction_fee text,
  deposit_mode text NOT NULL,
  channel_id text,
  status text NOT NULL DEFAULT 'created',
  stripe_status text NOT NULL DEFAULT 'initialized',
  deposit_payload_enc text,
  deposit_tx_hash text,
  session_key_enc text,
  stripe_tx_id text,
  metadata jsonb NOT NULL DEFAULT '{}',
  attempts integer NOT NULL DEFAULT 0,
  next_retry_at timestamptz,
  last_error text,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (environment, id),
  UNIQUE (environment, stripe_session_id)
);
CREATE TABLE IF NOT EXISTS onramp_events (
  environment text NOT NULL,
  event_id text NOT NULL,
  event_type text NOT NULL,
  stripe_session_id text,
  processed boolean NOT NULL DEFAULT false,
  claimed_at timestamptz NOT NULL DEFAULT now(),
  processed_at timestamptz,
  PRIMARY KEY (environment, event_id)
);
CREATE TABLE IF NOT EXISTS onramp_locks (
  environment text NOT NULL,
  lock_key text NOT NULL,
  owner text NOT NULL,
  expires_at timestamptz NOT NULL,
  PRIMARY KEY (environment, lock_key)
);
`;

const STATUS_RANK_SQL = `CASE status
  WHEN 'created' THEN 10
  WHEN 'authorized' THEN 20
  WHEN 'checkout_started' THEN 30
  WHEN 'processing' THEN 40
  WHEN 'retry_deposit' THEN 60
  WHEN 'funded' THEN 100
  WHEN 'fulfilled' THEN 100
  WHEN 'failed' THEN 100
  ELSE 0
END`;

const STRIPE_RANK_SQL = `CASE stripe_status
  WHEN 'initialized' THEN 10
  WHEN 'quote_ready' THEN 20
  WHEN 'requires_payment' THEN 30
  WHEN 'fulfillment_processing' THEN 40
  WHEN 'fulfillment_complete' THEN 100
  WHEN 'rejected' THEN 100
  ELSE 0
END`;

const STATUS_RANKS = new Map<string, number>([
  ['created', 10],
  ['authorized', 20],
  ['checkout_started', 30],
  ['processing', 40],
  ['retry_deposit', 60],
  ['funded', 100],
  ['fulfilled', 100],
  ['failed', 100],
]);

const STRIPE_STATUS_RANKS = new Map<string, number>([
  ['initialized', 10],
  ['quote_ready', 20],
  ['requires_payment', 30],
  ['fulfillment_processing', 40],
  ['fulfillment_complete', 100],
  ['rejected', 100],
]);

function statusRank(value: string): number {
  return STATUS_RANKS.get(value) ?? 0;
}

function stripeStatusRank(value: string): number {
  return STRIPE_STATUS_RANKS.get(value) ?? 0;
}

function advisoryLockKey(namespace: string, key: string): number {
  return createHash('sha256').update(`${namespace}:${key}`).digest().readInt32BE(0);
}

function isHexString(value: string, expectedLen?: number): boolean {
  if (expectedLen !== undefined && value.length !== expectedLen) return false;
  if (value.length % 2 !== 0) return false;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    const valid = (code >= 48 && code <= 57) || (code >= 97 && code <= 102) || (code >= 65 && code <= 70);
    if (!valid) return false;
  }
  return true;
}

function toDate(value: unknown): Date {
  if (value instanceof Date) return value;
  if (typeof value === 'string' || typeof value === 'number') {
    const parsed = new Date(value);
    if (!Number.isNaN(parsed.getTime())) return parsed;
  }
  throw new Failure('Stored payment timestamp is corrupted.', 500, 'corrupted_state', false);
}

function toOptionalDate(value: unknown): Date | null {
  if (value === null || value === undefined) return null;
  return toDate(value);
}

function toPlainObject(value: unknown): { [key: string]: unknown } {
  if (typeof value === 'object' && value !== null && !Array.isArray(value)) {
    return value as { [key: string]: unknown };
  }
  if (typeof value === 'string') {
    const parsed = JSON.parse(value) as unknown;
    if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
      return parsed as { [key: string]: unknown };
    }
  }
  throw new Failure('Stored payment metadata is corrupted.', 500, 'corrupted_state', false);
}

function parseStoredCredit(raw: unknown): Credit {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new Failure('Stored credit details are corrupted.', 500, 'corrupted_state', false);
  }
  const obj = raw as { [key: string]: unknown };
  if (
    typeof obj.keyId !== 'string' ||
    !obj.keyId ||
    typeof obj.channelId !== 'string' ||
    !obj.channelId ||
    typeof obj.network !== 'string' ||
    !obj.network ||
    typeof obj.token !== 'string' ||
    !obj.token ||
    typeof obj.budgetLimit !== 'string' ||
    !obj.budgetLimit ||
    typeof obj.budgetUsed !== 'string' ||
    !obj.budgetUsed ||
    typeof obj.budgetReserved !== 'string' ||
    !obj.budgetReserved ||
    typeof obj.budgetRemaining !== 'string' ||
    !obj.budgetRemaining
  ) {
    throw new Failure('Stored credit details are corrupted.', 500, 'corrupted_state', false);
  }
  return {
    keyId: obj.keyId,
    channelId: obj.channelId,
    network: obj.network,
    token: obj.token,
    budgetLimit: obj.budgetLimit,
    budgetUsed: obj.budgetUsed,
    budgetReserved: obj.budgetReserved,
    budgetRemaining: obj.budgetRemaining,
    ...(obj.fundingMode === 'evm-batch' || obj.fundingMode === 'svm-batch' ? { fundingMode: obj.fundingMode } : {}),
  };
}

export class Store {
  readonly mode: Mode;
  private readonly nowFn: () => number;
  private readonly overrideKey?: Buffer;

  constructor(
    public readonly pool: Pool,
    public readonly environment: Environment,
    options: Options = {},
  ) {
    this.mode = environment === 'live' ? 'mainnet' : 'testnet';
    this.nowFn = options.now ?? (() => Date.now());
    this.overrideKey = options.encryptionKey;
  }

  private key(): Buffer {
    return this.overrideKey ?? deriveEncryptionKey(this.mode);
  }

  encrypt(plaintext: string): string {
    const iv = randomBytes(12);
    const cipher = createCipheriv('aes-256-gcm', this.key(), iv);
    const ciphertext = Buffer.concat([cipher.update(plaintext, 'utf8'), cipher.final()]);
    const tag = cipher.getAuthTag();
    return `gcm:${iv.toString('hex')}:${tag.toString('hex')}:${ciphertext.toString('hex')}`;
  }

  decrypt(encoded: string): string {
    if (typeof encoded !== 'string' || encoded.length === 0) {
      throw new Failure('Encrypted payment payload is missing.', 500, 'corrupted_state', false);
    }
    const parts = encoded.split(':');
    if (parts.length !== 4 || parts[0] !== 'gcm') {
      throw new Failure('Encrypted payment payload format is invalid.', 500, 'corrupted_state', false);
    }
    const [, ivHex, tagHex, dataHex] = parts;
    if (!isHexString(ivHex, 24) || !isHexString(tagHex, 32) || !isHexString(dataHex)) {
      throw new Failure('Encrypted payment payload format is invalid.', 500, 'corrupted_state', false);
    }
    try {
      const decipher = createDecipheriv('aes-256-gcm', this.key(), Buffer.from(ivHex, 'hex'));
      decipher.setAuthTag(Buffer.from(tagHex, 'hex'));
      const decrypted = Buffer.concat([decipher.update(Buffer.from(dataHex, 'hex')), decipher.final()]);
      return decrypted.toString('utf8');
    } catch (error) {
      console.error('[onramp/store] Failed to decrypt stored payment state:', error instanceof Error ? error.message : String(error));
      throw new Failure('Stored payment state could not be decrypted.', 500, 'corrupted_state', false);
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
      try {
        await connection.query('ROLLBACK');
      } catch (rollbackError) {
        console.warn('[onramp/store] Rollback failed:', rollbackError instanceof Error ? rollbackError.message : String(rollbackError));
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
        'CREATE INDEX IF NOT EXISTS onramp_sessions_user_idx ON onramp_sessions (environment, user_id, created_at DESC)',
      );
      await c.query(
        "CREATE INDEX IF NOT EXISTS onramp_sessions_retry_idx ON onramp_sessions (environment, next_retry_at) WHERE status = 'retry_deposit'",
      );
      await c.query(
        "CREATE INDEX IF NOT EXISTS onramp_sessions_pending_idx ON onramp_sessions (environment, updated_at ASC) WHERE status IN ('created', 'authorized', 'checkout_started', 'processing')",
      );
    });
  }

  async close(): Promise<void> {
    await this.pool.end?.();
  }

  private mapCustomerRow(row: { [key: string]: unknown }): Account {
    try {
      const accessToken = this.decrypt(String(row.access_token_enc ?? ''));
      const refreshToken =
        row.refresh_token_enc !== null && row.refresh_token_enc !== undefined
          ? this.decrypt(String(row.refresh_token_enc))
          : null;
      return {
        environment: row.environment as Environment,
        userId: String(row.user_id),
        stripeCustomerId: String(row.stripe_customer_id),
        email: row.email !== null && row.email !== undefined ? String(row.email) : null,
        accessToken,
        refreshToken,
        accessExpiresAt: toDate(row.access_expires_at),
        refreshExpiresAt: toOptionalDate(row.refresh_expires_at),
        createdAt: toDate(row.created_at),
        updatedAt: toDate(row.updated_at),
      };
    } catch (error) {
      console.error('[onramp/store] Corrupted customer row:', error instanceof Error ? error.message : String(error));
      if (error instanceof Failure) throw error;
      throw new Failure('Stored account record is corrupted.', 500, 'corrupted_state', false);
    }
  }

  private mapSessionRow(row: { [key: string]: unknown }): Entry {
    try {
      let depositPayload: unknown | null = null;
      if (row.deposit_payload_enc !== null && row.deposit_payload_enc !== undefined) {
        depositPayload = JSON.parse(this.decrypt(String(row.deposit_payload_enc)));
      }
      let credit: Credit | null = null;
      if (row.session_key_enc !== null && row.session_key_enc !== undefined) {
        credit = parseStoredCredit(JSON.parse(this.decrypt(String(row.session_key_enc))));
      }
      return {
        environment: row.environment as Environment,
        id: String(row.id),
        stripeSessionId: String(row.stripe_session_id),
        userId: String(row.user_id),
        purpose: row.purpose as Purpose,
        network: String(row.network),
        asset: String(row.asset),
        walletAddress: String(row.wallet_address),
        destinationAmount: String(row.destination_amount),
        destinationAmountAtomics: String(row.destination_amount_atomics),
        sourceCurrency: String(row.source_currency),
        sourceAmount: row.source_amount !== null && row.source_amount !== undefined ? String(row.source_amount) : null,
        sourceTotalAmount:
          row.source_total_amount !== null && row.source_total_amount !== undefined
            ? String(row.source_total_amount)
            : null,
        networkFee: row.network_fee !== null && row.network_fee !== undefined ? String(row.network_fee) : null,
        transactionFee:
          row.transaction_fee !== null && row.transaction_fee !== undefined ? String(row.transaction_fee) : null,
        depositMode: row.deposit_mode as Deposit,
        channelId: row.channel_id !== null && row.channel_id !== undefined ? String(row.channel_id) : null,
        status: row.status as Status,
        stripeStatus: String(row.stripe_status),
        depositPayload,
        depositTxHash:
          row.deposit_tx_hash !== null && row.deposit_tx_hash !== undefined ? String(row.deposit_tx_hash) : null,
        credit,
        stripeTxId: row.stripe_tx_id !== null && row.stripe_tx_id !== undefined ? String(row.stripe_tx_id) : null,
        metadata: toPlainObject(row.metadata),
        attempts: Number(row.attempts ?? 0),
        nextRetryAt: toOptionalDate(row.next_retry_at),
        lastError: row.last_error !== null && row.last_error !== undefined ? String(row.last_error) : null,
        createdAt: toDate(row.created_at),
        updatedAt: toDate(row.updated_at),
      };
    } catch (error) {
      console.error('[onramp/store] Corrupted payment row:', error instanceof Error ? error.message : String(error));
      if (error instanceof Failure) throw error;
      throw new Failure('Stored payment record is corrupted.', 500, 'corrupted_state', false);
    }
  }

  async withLock<T>(lockKey: string, fn: () => Promise<T>, ttlMs = DEFAULT_LOCK_TTL_MS): Promise<T> {
    const owner = randomUUID();
    const now = new Date(this.nowFn());
    const expiresAt = new Date(this.nowFn() + ttlMs);
    const lockId = advisoryLockKey(`onramp-lock:${this.environment}`, lockKey);

    const acquired = await this.tx(async (c) => {
      await c.query('SELECT pg_advisory_xact_lock($1)', [lockId]);
      await c.query('DELETE FROM onramp_locks WHERE environment=$1 AND lock_key=$2 AND expires_at <= $3', [
        this.environment,
        lockKey,
        now,
      ]);
      const inserted = await c.query(
        'INSERT INTO onramp_locks(environment, lock_key, owner, expires_at) VALUES($1,$2,$3,$4) ON CONFLICT DO NOTHING RETURNING owner',
        [this.environment, lockKey, owner, expiresAt],
      );
      return inserted.rows.length > 0;
    });

    if (!acquired) {
      throw new Failure('Payment is currently being processed. Please retry shortly.', 409, 'session_busy', true);
    }

    try {
      return await fn();
    } finally {
      try {
        await this.pool.query('DELETE FROM onramp_locks WHERE environment=$1 AND lock_key=$2 AND owner=$3', [
          this.environment,
          lockKey,
          owner,
        ]);
      } catch (releaseError) {
        console.warn(
          '[onramp/store] Failed to release distributed lock:',
          releaseError instanceof Error ? releaseError.message : String(releaseError),
        );
      }
    }
  }

  async upsertCustomer(input: {
    userId: string;
    stripeCustomerId: string;
    email?: string | null;
    accessToken: string;
    refreshToken?: string | null;
    accessExpiresAt: Date;
    refreshExpiresAt?: Date | null;
  }): Promise<Account> {
    const accessEnc = this.encrypt(input.accessToken);
    const refreshEnc = input.refreshToken ? this.encrypt(input.refreshToken) : null;
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `INSERT INTO onramp_customers(
        environment, user_id, stripe_customer_id, email,
        access_token_enc, refresh_token_enc, access_expires_at, refresh_expires_at,
        created_at, updated_at
      ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$9)
      ON CONFLICT (environment, user_id) DO UPDATE SET
        stripe_customer_id = EXCLUDED.stripe_customer_id,
        email = COALESCE(EXCLUDED.email, onramp_customers.email),
        access_token_enc = EXCLUDED.access_token_enc,
        refresh_token_enc = COALESCE(EXCLUDED.refresh_token_enc, onramp_customers.refresh_token_enc),
        access_expires_at = EXCLUDED.access_expires_at,
        refresh_expires_at = COALESCE(EXCLUDED.refresh_expires_at, onramp_customers.refresh_expires_at),
        updated_at = EXCLUDED.updated_at
      RETURNING *`,
      [
        this.environment,
        input.userId,
        input.stripeCustomerId,
        input.email ?? null,
        accessEnc,
        refreshEnc,
        input.accessExpiresAt,
        input.refreshExpiresAt ?? null,
        now,
      ],
    );
    return this.mapCustomerRow(res.rows[0]);
  }

  async getCustomer(userId: string): Promise<Account | null> {
    const res = await this.pool.query('SELECT * FROM onramp_customers WHERE environment=$1 AND user_id=$2', [
      this.environment,
      userId,
    ]);
    return res.rows[0] ? this.mapCustomerRow(res.rows[0]) : null;
  }

  async deleteCustomer(userId: string): Promise<void> {
    await this.pool.query('DELETE FROM onramp_customers WHERE environment=$1 AND user_id=$2', [
      this.environment,
      userId,
    ]);
  }

  async createSession(input: {
    id: string;
    stripeSessionId: string;
    userId: string;
    purpose: Purpose;
    network: string;
    asset: string;
    walletAddress: string;
    destinationAmount: string;
    destinationAmountAtomics: string;
    sourceCurrency: string;
    sourceAmount: string | null;
    sourceTotalAmount: string | null;
    networkFee: string | null;
    transactionFee: string | null;
    depositMode: Deposit;
    channelId: string | null;
    stripeStatus: string;
    metadata?: { [key: string]: unknown };
  }): Promise<Entry> {
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `INSERT INTO onramp_sessions(
        environment, id, stripe_session_id, user_id, purpose,
        network, asset, wallet_address, destination_amount, destination_amount_atomics,
        source_currency, source_amount, source_total_amount, network_fee, transaction_fee,
        deposit_mode, channel_id, status, stripe_status, metadata, created_at, updated_at
      ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,'created',$18,$19::jsonb,$20,$20)
      RETURNING *`,
      [
        this.environment,
        input.id,
        input.stripeSessionId,
        input.userId,
        input.purpose,
        input.network,
        input.asset,
        input.walletAddress,
        input.destinationAmount,
        input.destinationAmountAtomics,
        input.sourceCurrency,
        input.sourceAmount,
        input.sourceTotalAmount,
        input.networkFee,
        input.transactionFee,
        input.depositMode,
        input.channelId,
        input.stripeStatus,
        JSON.stringify(input.metadata ?? {}),
        now,
      ],
    );
    return this.mapSessionRow(res.rows[0]);
  }

  async getSession(id: string): Promise<Entry | null> {
    const res = await this.pool.query('SELECT * FROM onramp_sessions WHERE environment=$1 AND id=$2', [
      this.environment,
      id,
    ]);
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async getSessionByStripeId(stripeSessionId: string): Promise<Entry | null> {
    const res = await this.pool.query('SELECT * FROM onramp_sessions WHERE environment=$1 AND stripe_session_id=$2', [
      this.environment,
      stripeSessionId,
    ]);
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async saveAuthorization(
    id: string,
    input: {
      depositPayload: unknown;
      depositMode?: Deposit;
      channelId?: string | null;
      metadataPatch?: { [key: string]: unknown };
    },
  ): Promise<Entry | null> {
    const enc = this.encrypt(JSON.stringify(input.depositPayload));
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `UPDATE onramp_sessions
       SET status = 'authorized',
           deposit_payload_enc = $3,
           deposit_mode = COALESCE($4, deposit_mode),
           channel_id = COALESCE($5, channel_id),
           metadata = metadata || $6::jsonb,
           updated_at = $7
       WHERE environment = $1
         AND id = $2
         AND status IN ('created', 'authorized')
       RETURNING *`,
      [
        this.environment,
        id,
        enc,
        input.depositMode ?? null,
        input.channelId ?? null,
        JSON.stringify(input.metadataPatch ?? {}),
        now,
      ],
    );
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async markCheckoutStarted(
    id: string,
    stripeStatus: string,
    metadataPatch?: { [key: string]: unknown },
  ): Promise<Entry | null> {
    const now = new Date(this.nowFn());
    const nextStripeRank = stripeStatusRank(stripeStatus);
    const res = await this.pool.query(
      `UPDATE onramp_sessions
       SET status = CASE WHEN status IN ('created', 'authorized') THEN 'checkout_started' ELSE status END,
           stripe_status = CASE
             WHEN stripe_status NOT IN ('fulfillment_complete', 'rejected') AND $4 >= (${STRIPE_RANK_SQL})
             THEN $3
             ELSE stripe_status
           END,
           metadata = metadata || $5::jsonb,
           updated_at = $6
       WHERE environment = $1 AND id = $2
       RETURNING *`,
      [this.environment, id, stripeStatus, nextStripeRank, JSON.stringify(metadataPatch ?? {}), now],
    );
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async updateStripeStatus(
    id: string,
    input: {
      stripeStatus: string;
      status?: Status;
      stripeTxId?: string | null;
      metadataPatch?: { [key: string]: unknown };
    },
  ): Promise<Entry | null> {
    const now = new Date(this.nowFn());
    const nextStripeRank = stripeStatusRank(input.stripeStatus);
    const nextStatus = input.status ?? null;
    const nextStatusRank = nextStatus ? statusRank(nextStatus) : -1;

    const res = await this.pool.query(
      `UPDATE onramp_sessions
       SET status = CASE
             WHEN $5::text IS NOT NULL
              AND status NOT IN ('funded', 'fulfilled', 'failed')
              AND $6 >= (${STATUS_RANK_SQL})
             THEN $5::text
             ELSE status
           END,
           stripe_status = CASE
             WHEN stripe_status NOT IN ('fulfillment_complete', 'rejected') AND $4 >= (${STRIPE_RANK_SQL})
             THEN $3
             ELSE stripe_status
           END,
           stripe_tx_id = COALESCE($7, stripe_tx_id),
           metadata = metadata || $8::jsonb,
           updated_at = $9
       WHERE environment = $1 AND id = $2
       RETURNING *`,
      [
        this.environment,
        id,
        input.stripeStatus,
        nextStripeRank,
        nextStatus,
        nextStatusRank,
        input.stripeTxId ?? null,
        JSON.stringify(input.metadataPatch ?? {}),
        now,
      ],
    );
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async recordDepositTx(
    id: string,
    txHash: string,
    metadataPatch?: { [key: string]: unknown },
  ): Promise<Entry | null> {
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `UPDATE onramp_sessions
       SET deposit_tx_hash = $3,
           metadata = metadata || $4::jsonb,
           updated_at = $5
       WHERE environment = $1
         AND id = $2
         AND status NOT IN ('funded', 'fulfilled', 'failed')
       RETURNING *`,
      [this.environment, id, txHash, JSON.stringify(metadataPatch ?? {}), now],
    );
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async patchMetadata(id: string, patch: { [key: string]: unknown }): Promise<Entry | null> {
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `UPDATE onramp_sessions
       SET metadata = metadata || $3::jsonb,
           updated_at = $4
       WHERE environment = $1 AND id = $2
       RETURNING *`,
      [this.environment, id, JSON.stringify(patch), now],
    );
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async scheduleRetry(
    id: string,
    input: {
      attempts: number;
      nextRetryAt: Date;
      lastError: string;
      stripeStatus?: string;
      stripeTxId?: string | null;
      depositTxHash?: string | null;
      metadataPatch?: { [key: string]: unknown };
    },
  ): Promise<Entry | null> {
    const now = new Date(this.nowFn());
    const nextStripe = input.stripeStatus ?? null;
    const nextStripeRank = nextStripe ? stripeStatusRank(nextStripe) : -1;

    const res = await this.pool.query(
      `UPDATE onramp_sessions
       SET status = 'retry_deposit',
           attempts = $3,
           next_retry_at = $4,
           last_error = $5,
           stripe_status = CASE
             WHEN $6::text IS NOT NULL
              AND stripe_status NOT IN ('fulfillment_complete', 'rejected')
              AND $7 >= (${STRIPE_RANK_SQL})
             THEN $6::text
             ELSE stripe_status
           END,
           stripe_tx_id = COALESCE($8, stripe_tx_id),
           deposit_tx_hash = COALESCE($9, deposit_tx_hash),
           metadata = metadata || $10::jsonb,
           updated_at = $11
       WHERE environment = $1
         AND id = $2
         AND status NOT IN ('funded', 'fulfilled', 'failed')
       RETURNING *`,
      [
        this.environment,
        id,
        input.attempts,
        input.nextRetryAt,
        input.lastError,
        nextStripe,
        nextStripeRank,
        input.stripeTxId ?? null,
        input.depositTxHash ?? null,
        JSON.stringify(input.metadataPatch ?? {}),
        now,
      ],
    );
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async markFunded(
    id: string,
    input: {
      credit: Credit;
      depositTxHash?: string | null;
      stripeStatus?: string;
      stripeTxId?: string | null;
      metadataPatch?: { [key: string]: unknown };
    },
  ): Promise<Entry | null> {
    const creditEnc = this.encrypt(JSON.stringify(input.credit));
    const now = new Date(this.nowFn());
    const nextStripe = input.stripeStatus ?? null;
    const nextStripeRank = nextStripe ? stripeStatusRank(nextStripe) : -1;

    const res = await this.pool.query(
      `UPDATE onramp_sessions
       SET status = 'funded',
           session_key_enc = $3,
           deposit_payload_enc = NULL,
           deposit_tx_hash = COALESCE($4, deposit_tx_hash),
           stripe_status = CASE
             WHEN $5::text IS NOT NULL
              AND stripe_status NOT IN ('fulfillment_complete', 'rejected')
              AND $6 >= (${STRIPE_RANK_SQL})
             THEN $5::text
             ELSE stripe_status
           END,
           stripe_tx_id = COALESCE($7, stripe_tx_id),
           next_retry_at = NULL,
           last_error = NULL,
           metadata = metadata || $8::jsonb,
           updated_at = $9
       WHERE environment = $1
         AND id = $2
         AND status NOT IN ('funded', 'fulfilled', 'failed')
       RETURNING *`,
      [
        this.environment,
        id,
        creditEnc,
        input.depositTxHash ?? null,
        nextStripe,
        nextStripeRank,
        input.stripeTxId ?? null,
        JSON.stringify(input.metadataPatch ?? {}),
        now,
      ],
    );
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async markFulfilled(
    id: string,
    input: {
      stripeStatus?: string;
      stripeTxId?: string | null;
      metadataPatch?: { [key: string]: unknown };
    } = {},
  ): Promise<Entry | null> {
    const now = new Date(this.nowFn());
    const nextStripe = input.stripeStatus ?? null;
    const nextStripeRank = nextStripe ? stripeStatusRank(nextStripe) : -1;

    const res = await this.pool.query(
      `UPDATE onramp_sessions
       SET status = 'fulfilled',
           deposit_payload_enc = NULL,
           stripe_status = CASE
             WHEN $3::text IS NOT NULL
              AND stripe_status NOT IN ('fulfillment_complete', 'rejected')
              AND $4 >= (${STRIPE_RANK_SQL})
             THEN $3::text
             ELSE stripe_status
           END,
           stripe_tx_id = COALESCE($5, stripe_tx_id),
           next_retry_at = NULL,
           last_error = NULL,
           metadata = metadata || $6::jsonb,
           updated_at = $7
       WHERE environment = $1
         AND id = $2
         AND status NOT IN ('funded', 'fulfilled', 'failed')
       RETURNING *`,
      [
        this.environment,
        id,
        nextStripe,
        nextStripeRank,
        input.stripeTxId ?? null,
        JSON.stringify(input.metadataPatch ?? {}),
        now,
      ],
    );
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async markFailed(
    id: string,
    input: {
      lastError: string;
      stripeStatus?: string;
      stripeTxId?: string | null;
      metadataPatch?: { [key: string]: unknown };
    },
  ): Promise<Entry | null> {
    const now = new Date(this.nowFn());
    const nextStripe = input.stripeStatus ?? null;
    const nextStripeRank = nextStripe ? stripeStatusRank(nextStripe) : -1;

    const res = await this.pool.query(
      `UPDATE onramp_sessions
       SET status = 'failed',
           deposit_payload_enc = NULL,
           last_error = $3,
           stripe_status = CASE
             WHEN $4::text IS NOT NULL
              AND stripe_status NOT IN ('fulfillment_complete', 'rejected')
              AND $5 >= (${STRIPE_RANK_SQL})
             THEN $4::text
             ELSE stripe_status
           END,
           stripe_tx_id = COALESCE($6, stripe_tx_id),
           next_retry_at = NULL,
           metadata = metadata || $7::jsonb,
           updated_at = $8
       WHERE environment = $1
         AND id = $2
         AND status NOT IN ('funded', 'fulfilled', 'failed')
       RETURNING *`,
      [
        this.environment,
        id,
        input.lastError,
        nextStripe,
        nextStripeRank,
        input.stripeTxId ?? null,
        JSON.stringify(input.metadataPatch ?? {}),
        now,
      ],
    );
    return res.rows[0] ? this.mapSessionRow(res.rows[0]) : null;
  }

  async touchSession(id: string): Promise<void> {
    const now = new Date(this.nowFn());
    await this.pool.query(
      `UPDATE onramp_sessions
       SET updated_at = GREATEST(updated_at + interval '1 millisecond', $3::timestamptz)
       WHERE environment = $1
         AND id = $2
         AND status NOT IN ('funded', 'fulfilled', 'failed')`,
      [this.environment, id, now],
    );
  }

  async dueRetries(limit = 20): Promise<Entry[]> {
    const now = new Date(this.nowFn());
    const res = await this.pool.query(
      `SELECT * FROM onramp_sessions
       WHERE environment = $1
         AND status = 'retry_deposit'
         AND (next_retry_at IS NULL OR next_retry_at <= $2)
       ORDER BY next_retry_at ASC NULLS FIRST, updated_at ASC
       LIMIT $3`,
      [this.environment, now, limit],
    );
    return res.rows.map((row) => this.mapSessionRow(row));
  }

  async stalePending(limit = 20, maxAgeHours = 24): Promise<Entry[]> {
    const cutoff = new Date(this.nowFn() - maxAgeHours * 3600 * 1000);
    const res = await this.pool.query(
      `SELECT * FROM onramp_sessions
       WHERE environment = $1
         AND status IN ('created', 'authorized', 'checkout_started', 'processing')
         AND stripe_status NOT IN ('fulfillment_complete', 'rejected')
         AND created_at >= $2
       ORDER BY updated_at ASC, created_at ASC
       LIMIT $3`,
      [this.environment, cutoff, limit],
    );
    return res.rows.map((row) => this.mapSessionRow(row));
  }

  async claimEvent(
    eventId: string,
    eventType: string,
    stripeSessionId: string | null,
    staleMs = DEFAULT_EVENT_STALE_MS,
  ): Promise<Claim> {
    const now = new Date(this.nowFn());
    const lockId = advisoryLockKey(`onramp-event:${this.environment}`, eventId);
    return this.tx(async (c) => {
      await c.query('SELECT pg_advisory_xact_lock($1)', [lockId]);
      const inserted = await c.query(
        `INSERT INTO onramp_events(environment, event_id, event_type, stripe_session_id, processed, claimed_at)
         VALUES($1,$2,$3,$4,false,$5)
         ON CONFLICT DO NOTHING
         RETURNING event_id`,
        [this.environment, eventId, eventType, stripeSessionId, now],
      );
      if (inserted.rows.length > 0) return 'claimed';

      const existing = (
        await c.query('SELECT processed, claimed_at FROM onramp_events WHERE environment=$1 AND event_id=$2 FOR UPDATE', [
          this.environment,
          eventId,
        ])
      ).rows[0];
      if (!existing) return 'claimed';
      if (existing.processed === true) return 'duplicate';
      const claimedAt = toDate(existing.claimed_at);
      if (this.nowFn() - claimedAt.getTime() >= staleMs) {
        await c.query('UPDATE onramp_events SET claimed_at=$3 WHERE environment=$1 AND event_id=$2 AND processed=false', [
          this.environment,
          eventId,
          now,
        ]);
        return 'claimed';
      }
      return 'in_progress';
    });
  }

  async completeEvent(eventId: string): Promise<void> {
    const now = new Date(this.nowFn());
    await this.pool.query(
      'UPDATE onramp_events SET processed = true, processed_at = $3 WHERE environment = $1 AND event_id = $2',
      [this.environment, eventId, now],
    );
  }

  async releaseEvent(eventId: string): Promise<void> {
    await this.pool.query('DELETE FROM onramp_events WHERE environment = $1 AND event_id = $2 AND processed = false', [
      this.environment,
      eventId,
    ]);
  }
}

let cachedStore: Store | undefined;

export function onrampStore(): Store {
  const mode = getNetworkMode();
  const environment: Environment = mode === 'mainnet' ? 'live' : 'sandbox';
  if (cachedStore && cachedStore.environment === environment) {
    return cachedStore;
  }
  const url = process.env.USER_DATABASE_URL?.trim();
  if (!url) {
    throw new Failure('Payment database is unavailable.', 503, 'store_unavailable', true);
  }
  neonConfig.webSocketConstructor = ws;
  cachedStore = new Store(new NeonPool({ connectionString: url, max: 8 }) as unknown as Pool, environment);
  return cachedStore;
}
