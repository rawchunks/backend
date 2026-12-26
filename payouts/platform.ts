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
  withLock?: <T>(key: string, ttlMs: number, fn: () => Promise<T>) => Promise<{ acquired: boolean; value?: T }>;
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

export type LockProvider = <T>(
  key: string,
  ttlMs: number,
  fn: () => Promise<T>,
) => Promise<{ acquired: boolean; value?: T }>;

let customPlatformLockProvider: LockProvider | null = null;
let autoScheduleEnabled = true;

/** Clean DI hook for tests to supply a lock provider without process-local fallbacks. */
export function setPlatformPayoutLockProvider(provider: LockProvider | null): void {
  customPlatformLockProvider = provider;
}

/** Clean DI hook for tests to disable background coalesced payout timers when no deps are injected. */
export function setPlatformPayoutAutoSchedule(enabled: boolean): void {
  autoScheduleEnabled = enabled;
}

async function withPayoutLock<T>(
  mode: Mode,
  fn: () => Promise<T>,
  deps?: PlatformDeps,
): Promise<{ acquired: boolean; value?: T }> {
  const key = `lock:platform-payout:${mode}`;
  const provider = deps?.withLock ?? customPlatformLockProvider;
  if (provider) {
    return provider(key, LOCK_TTL_MS, fn);
  }
  if (typeof valkey?.set !== 'function') {
    throw new Failure('Distributed payout lock store is unavailable.', 503, 'lock_unavailable', true);
  }

  const token = randomUUID();
  const acquired = await valkey.set(key, token, 'PX', LOCK_TTL_MS, 'NX');
  if (acquired !== 'OK') return { acquired: false };
  try {
    return { acquired: true, value: await fn() };
  } finally {
    await valkey.eval(RELEASE_LOCK_LUA, 1, key, token).catch(() => {});
  }
}

async function computeState(mode: Mode, deps: PlatformDeps = {}) {
  const store = deps.store ?? platformPayoutStore();
  const stripe = deps.stripe ?? getStripeClient(mode);
  const getMetrics = deps.getMetrics ?? ((env: Environment) => creditStore().getPlatformTreasuryMetrics(env));
  const sumActiveCreators =
    deps.sumActiveCreatorPayouts ?? (() => payoutsStore().sumActiveCreatorPayoutsAtomics());
  const resolveEurRate =
    deps.getEurUnitCents ??
    ((m: Mode) => getUsdToEurUnitCents(m, { stripe: deps.stripe, now: deps.now }));

  const [balance, metrics, activeCreatorPayoutsAtomics, paidOutEurCents, eurUnitCents, recentPayouts] =
    await Promise.all([
      stripe.balance.retrieve(),
      getMetrics(mode),
      sumActiveCreators(),
      store.sumCommittedEurCents(),
      resolveEurRate(mode),
      store.listPayouts(25),
    ]);

  if (!eurUnitCents || eurUnitCents <= 0) {
    throw new Failure(
      'Unable to obtain EUR conversion rate for platform payout.',
      503,
      'fx_rate_unavailable',
      true,
    );
  }

  const stripeAvailableEurCents = Math.max(0, sumCurrencyCents(balance.available, 'eur'));
  const stripePendingEurCents = Math.max(0, sumCurrencyCents(balance.pending, 'eur'));
  const hasInstantBucket = Array.isArray(balance.instant_available);
  const stripeInstantAvailableEurCents = hasInstantBucket
    ? Math.max(0, sumCurrencyCents(balance.instant_available, 'eur'))
    : 0;

  const creatorReserveAtomics = metrics.creatorLiabilityAtomics + activeCreatorPayoutsAtomics;
  const creatorReserveEurCents = usdAtomicsToEurCentsCeil(creatorReserveAtomics, eurUnitCents);

  const earnedEurCents = usdAtomicsToEurCentsFloor(metrics.earnedAtomics, eurUnitCents);
  const earnedNetEurCents = Math.max(0, earnedEurCents - metrics.feesEurCents - paidOutEurCents);

  const instantHeadroomEurCents = Math.max(0, stripeInstantAvailableEurCents - creatorReserveEurCents);
  const standardHeadroomEurCents = Math.max(0, stripeAvailableEurCents - creatorReserveEurCents);

  const instantWithdrawableEurCents = Math.min(earnedNetEurCents, instantHeadroomEurCents);
  const standardWithdrawableEurCents = Math.min(earnedNetEurCents, standardHeadroomEurCents);
  const withdrawableEurCents = Math.max(instantWithdrawableEurCents, standardWithdrawableEurCents);

  return {
    store,
    stripe,
    summary: {
      mode,
      currency: 'eur' as const,
      eurUnitCents,
      earnedAtomics: String(metrics.earnedAtomics),
      earnedEurCents,
      feesEurCents: metrics.feesEurCents,
      paidOutEurCents,
      earnedNetEurCents,
      creatorReserveAtomics: String(creatorReserveAtomics),
      creatorReserveEurCents,
      stripeAvailableEurCents,
      stripePendingEurCents,
      stripeInstantAvailableEurCents,
      instantEligible: hasInstantBucket,
      instantWithdrawableEurCents,
      standardWithdrawableEurCents,
      withdrawableEurCents,
      minPayoutEurCents: MIN_EUR_PAYOUT_CENTS,
      payouts: recentPayouts.map(projectPlatformPayout),
    } satisfies PlatformSummary,
  };
}

export async function getPlatformPayoutSummary(
  mode: Mode = resolveMode(),
  deps: PlatformDeps = {},
): Promise<PlatformSummary> {
  const { summary } = await computeState(mode, deps);
  return summary;
}

export interface ExecutePlatformPayoutInput {
  mode?: Mode;
  trigger: Trigger;
  amountCents?: number;
  method?: PayoutMethod;
  deps?: PlatformDeps;
}

export interface ExecutePlatformPayoutResult {
  executed: boolean;
  skippedReason?: 'locked' | 'below_minimum' | 'insufficient_headroom';
  payouts: PlatformPayout[];
  summary: PlatformSummary | null;
}

export async function executePlatformPayout(
  input: ExecutePlatformPayoutInput,
): Promise<ExecutePlatformPayoutResult> {
  const mode = input.mode ?? resolveMode();
  const deps = input.deps ?? {};

  const lockResult = await withPayoutLock(mode, async (): Promise<ExecutePlatformPayoutResult> => {
    const { store, stripe, summary } = await computeState(mode, deps);

    const requestedAmount = input.amountCents;
    if (requestedAmount !== undefined) {
      if (!Number.isSafeInteger(requestedAmount) || requestedAmount < MIN_EUR_PAYOUT_CENTS) {
        throw new Failure('Minimum platform payout amount is €1.00.', 400, 'amount_below_minimum', false);
      }
    }

    const plans: Array<{ method: PayoutMethod; amountCents: number }> = [];
    let remainingBudget = requestedAmount ?? summary.earnedNetEurCents;

    if (input.method === 'instant') {
      const amt = Math.min(remainingBudget, summary.instantWithdrawableEurCents);
      if (amt >= MIN_EUR_PAYOUT_CENTS) plans.push({ method: 'instant', amountCents: amt });
    } else if (input.method === 'standard') {
      const amt = Math.min(remainingBudget, summary.standardWithdrawableEurCents);
      if (amt >= MIN_EUR_PAYOUT_CENTS) plans.push({ method: 'standard', amountCents: amt });
    } else {
      // Automatic mode: instant first when Stripe unlocks instant_available, then standard SEPA on cleared funds
      const instantAmt = Math.min(remainingBudget, summary.instantWithdrawableEurCents);
      if (instantAmt >= MIN_EUR_PAYOUT_CENTS) {
        plans.push({ method: 'instant', amountCents: instantAmt });
        remainingBudget -= instantAmt;
      }
      const remainingStandardCap = Math.max(
        0,
        summary.standardWithdrawableEurCents - (plans[0]?.amountCents ?? 0),
      );
      const standardAmt = Math.min(remainingBudget, remainingStandardCap);
      if (standardAmt >= MIN_EUR_PAYOUT_CENTS) {
        plans.push({ method: 'standard', amountCents: standardAmt });
      }
    }

    if (plans.length === 0) {
      return {
        executed: false,
        skippedReason: summary.withdrawableEurCents > 0 ? 'below_minimum' : 'insufficient_headroom',
        payouts: [],
        summary,
      };
    }

    const createdPayouts: PlatformPayout[] = [];
    for (const plan of plans) {
      const payoutId = randomUUID();
      await store.createPayout({
        id: payoutId,
        amountCents: plan.amountCents,
        currency: 'eur',
        method: plan.method,
      });

      try {
        const remote = await stripe.payouts.create(
          {
            amount: plan.amountCents,
            currency: 'eur',
            method: plan.method,
            statement_descriptor: STATEMENT_DESCRIPTOR,
            metadata: {
              platform: 'rawchunks',
              environment: mode,
              payoutId,
              trigger: input.trigger,
            },
          },
          { idempotencyKey: `platform-payout:${mode}:${payoutId}` },
        );
        const mappedStatus: PayoutStatus =
          remote.status === 'paid' ? 'paid' : remote.status === 'failed' || remote.status === 'canceled' ? 'failed' : 'submitted';
        const saved =
          (await store.markSubmitted(payoutId, remote.id, mappedStatus)) ??
          (await store.listPayouts(1))[0];
        if (saved) createdPayouts.push(saved);
      } catch (err) {
        const mapped = mapStripeError(err, 'Unable to execute platform payout.');
        await store.markFailedById(payoutId, mapped.message);
        if (input.trigger === 'admin') throw mapped;
      }
    }

    const refreshed = await getPlatformPayoutSummary(mode, deps);
    return {
      executed: createdPayouts.length > 0,
      payouts: createdPayouts,
      summary: refreshed,
    };
  }, deps);

  if (!lockResult.acquired || !lockResult.value) {
    return {
      executed: false,
      skippedReason: 'locked',
      payouts: [],
      summary: null,
    };
  }
  return lockResult.value;
}

const coalescedTimers = new Map<Mode, ReturnType<typeof setTimeout>>();

export function scheduleImmediatePlatformPayout(mode: Mode = resolveMode(), deps?: PlatformDeps): void {
  if (!autoScheduleEnabled && !deps) return;
  if (coalescedTimers.has(mode)) return;
  const timer = setTimeout(() => {
    coalescedTimers.delete(mode);
    void executePlatformPayout({ mode, trigger: 'spend', deps }).catch((err) => {
      console.warn(
        '[PlatformPayout] Immediate payout trigger skipped/will retry:',
        err instanceof Error ? err.message : String(err),
      );
    });
  }, COALESCE_DELAY_MS);
  timer.unref?.();
  coalescedTimers.set(mode, timer);
}

export async function handlePlatformPayoutWebhook(
  mode: Mode,
  event: Stripe.Event,
  deps: PlatformDeps = {},
): Promise<boolean> {
  const store = deps.store ?? platformPayoutStore();
  if (event.type === 'balance.available') {
    await executePlatformPayout({ mode, trigger: 'webhook', deps }).catch((err) => {
      console.warn(
        '[PlatformPayout] balance.available sweep failed (will retry):',
        err instanceof Error ? err.message : String(err),
      );
    });
    return true;
  }

  if (event.type === 'payout.paid') {
    const payout = event.data.object as Stripe.Payout;
    if (typeof payout?.id === 'string' && payout.id) {
      await store.markPaidByStripeId(payout.id);
    }
    return true;
  }

  if (event.type === 'payout.failed' || event.type === 'payout.canceled') {
    const payout = event.data.object as Stripe.Payout;
    if (typeof payout?.id === 'string' && payout.id) {
      const reason =
        (typeof payout.failure_message === 'string' && payout.failure_message.trim()) ||
        (typeof payout.failure_code === 'string' && payout.failure_code.trim()) ||
        event.type;
      await store.markFailedByStripeId(payout.id, reason);
    }
    return true;
  }

  return false;
}
