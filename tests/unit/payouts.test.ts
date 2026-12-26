import Fastify, { type FastifyInstance } from 'fastify';
import type Stripe from 'stripe';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const CREATOR_EVM = '0x4f5062acf4009fa24e94bd518a11b9e9becd2e0e';
const CREATOR_SVM = '37JroxVmoush852hx51BVpsLYPwy9taxCmKLuQHgTXco';

const authState = vi.hoisted(() => ({
  identity: {
    owner: '',
    userAddress: '',
    addresses: [] as string[],
    email: null as string | null,
  },
}));

vi.mock('../../credits/auth.js', () => ({
  resolveCreditOwner: vi.fn(async () => ({ ...authState.identity })),
}));

vi.mock('../../credits/store.js', () => ({
  creditStore: vi.fn(),
}));

vi.mock('../../databases/users.js', () => ({
  getWalletPair: vi.fn(async () => ({ nickname: 'malysh' })),
  setCreatorVerified: vi.fn(async () => {}),
}));

import { Failure } from '../../checkout/stripe.js';
import { Store as CheckoutStore, type Pool as CheckoutPool } from '../../checkout/store.js';
import {
  createFinancialConnectionsSession,
  createTransfer,
  DEBIT_CARD_PAYOUT_COUNTRIES,
  deriveV1AccountStatus,
  FINANCIAL_CONNECTIONS_COUNTRIES,
  MIN_PAYOUT_ATOMICS,
  onboardConnectAccount,
  replaceExternalAccount,
  SUPPORTED_PAYOUT_COUNTRIES,
  uploadVerificationDocument,
  type Rail,
} from '../../payouts/stripe.js';
import {
  executePlatformPayout,
  getPlatformPayoutSummary,
  handlePlatformPayoutWebhook,
  PlatformStore,
  type Pool as PlatformPool,
} from '../../payouts/platform.js';
import { Store as PayoutStore, type Pool as PayoutPool } from '../../payouts/store.js';
import {
  cleanIban,
  payoutsRouter,
  validateIbanChecksum,
  type CreditClient,
} from '../../payouts/router.js';

function createMemoryPayoutPool(): PayoutPool {
  const accounts = new Map<string, Record<string, unknown>>();
  const payouts = new Map<string, Record<string, unknown>>();

  const exec = async (sql: string, values: unknown[] = []) => {
    const q = sql.replace(/\s+/g, ' ').trim();

    if (
      q === 'BEGIN' ||
      q === 'COMMIT' ||
      q === 'ROLLBACK' ||
      q.startsWith('SELECT pg_advisory_xact_lock') ||
      q.startsWith('CREATE TABLE') ||
      q.startsWith('CREATE INDEX')
    ) {
      return { rows: [], rowCount: 0 };
    }

    if (q.startsWith('SELECT * FROM payout_accounts WHERE environment=$1 AND owner=$2')) {
      const row = accounts.get(`${values[0]}:${values[1]}`);
      return { rows: row ? [{ ...row }] : [], rowCount: row ? 1 : 0 };
    }

    if (q.startsWith('SELECT * FROM payout_accounts WHERE environment=$1 AND stripe_account_id=$2')) {
      for (const row of accounts.values()) {
        if (row.environment === values[0] && row.stripe_account_id === values[1]) {
          return { rows: [{ ...row }], rowCount: 1 };
        }
      }
      return { rows: [], rowCount: 0 };
    }

    if (q.startsWith('INSERT INTO payout_accounts')) {
      const key = `${values[0]}:${values[1]}`;
      if (accounts.has(key)) return { rows: [], rowCount: 0 };
      const row = {
        environment: values[0],
        owner: values[1],
        stripe_account_id: values[2],
        country: values[3],
        status: values[4],
        created_at: values[5],
        updated_at: values[5],
      };
      accounts.set(key, row);
      return { rows: [{ ...row }], rowCount: 1 };
    }

    if (q.startsWith('UPDATE payout_accounts SET status = $3')) {
      const row = accounts.get(`${values[0]}:${values[1]}`);
      if (!row) return { rows: [], rowCount: 0 };
      row.status = values[2];
      if (values[3] !== null) row.country = values[3];
      row.updated_at = values[4];
      return { rows: [{ ...row }], rowCount: 1 };
    }

    if (q.startsWith('INSERT INTO payouts')) {
      const key = `${values[0]}:${values[1]}`;
      const row = {
        environment: values[0],
        id: values[1],
        owner: values[2],
        amount_atomics: values[3],
        currency: values[4],
        stripe_transfer_id: null,
        status: 'queued',
        error: null,
        created_at: values[5],
        settled_at: null,
      };
      payouts.set(key, row);
      return { rows: [{ ...row }], rowCount: 1 };
    }

    if (q.startsWith('SELECT * FROM payouts WHERE environment=$1 AND id=$2')) {
      const row = payouts.get(`${values[0]}:${values[1]}`);
      return { rows: row ? [{ ...row }] : [], rowCount: row ? 1 : 0 };
    }

    if (q.startsWith('SELECT * FROM payouts WHERE environment=$1 AND owner=$2 ORDER BY created_at DESC LIMIT $3')) {
      const limit = Number(values[2]);
      const rows = [...payouts.values()]
        .filter((row) => row.environment === values[0] && row.owner === values[1])
        .sort((a, b) => (b.created_at as Date).getTime() - (a.created_at as Date).getTime())
        .slice(0, limit)
        .map((row) => ({ ...row }));
      return { rows, rowCount: rows.length };
    }

    if (q.startsWith("UPDATE payouts SET status = 'paid'")) {
      const row = payouts.get(`${values[0]}:${values[1]}`);
      if (!row) return { rows: [], rowCount: 0 };
      row.status = 'paid';
      row.stripe_transfer_id = values[2];
      if (values[3] !== null) row.currency = values[3];
      row.error = null;
      row.settled_at = values[4];
      return { rows: [{ ...row }], rowCount: 1 };
    }

    if (q.startsWith("UPDATE payouts SET status = 'failed'")) {
      const row = payouts.get(`${values[0]}:${values[1]}`);
      if (!row || row.status === 'paid') return { rows: [], rowCount: 0 };
      row.status = 'failed';
      row.error = values[2];
      return { rows: [{ ...row }], rowCount: 1 };
    }

    throw new Error(`Unhandled payout SQL in test pool: ${q}`);
  };

  return {
    query: exec,
    connect: async () => ({
      query: exec,
      release: () => {},
    }),
  };
}

function createMemoryCheckoutPool(): CheckoutPool {
  const customers = new Map<string, Record<string, unknown>>();

  const exec = async (sql: string, values: unknown[] = []) => {
    const q = sql.replace(/\s+/g, ' ').trim();
    if (
      q === 'BEGIN' ||
      q === 'COMMIT' ||
      q === 'ROLLBACK' ||
      q.startsWith('SELECT pg_advisory_xact_lock') ||
      q.startsWith('CREATE TABLE') ||
      q.startsWith('CREATE INDEX')
    ) {
      return { rows: [], rowCount: 0 };
    }
    if (q.startsWith('SELECT * FROM checkout_customers WHERE environment=$1 AND owner=$2')) {
      const row = customers.get(`${values[0]}:${values[1]}`);
      return { rows: row ? [{ ...row }] : [], rowCount: row ? 1 : 0 };
    }
    if (q.startsWith('INSERT INTO checkout_customers')) {
      const key = `${values[0]}:${values[1]}`;
      if (customers.has(key)) return { rows: [], rowCount: 0 };
      const row = {
        environment: values[0],
        owner: values[1],
        stripe_customer_id: values[2],
        created_at: values[3],
      };
      customers.set(key, row);
      return { rows: [{ ...row }], rowCount: 1 };
    }
    throw new Error(`Unhandled checkout SQL in test pool: ${q}`);
  };

  return {
    query: exec,
    connect: async () => ({
      query: exec,
      release: () => {},
    }),
  };
}

describe('payouts/stripe.ts — application-collected Connect v1 onboarding, FC, external accounts, docs, Two-Layer EUR/USD FX Transfer', () => {
  it('defines all 35 supported countries, 31 debit card countries, US/CA Financial Connections, and $10.00 min payout', () => {
    expect(SUPPORTED_PAYOUT_COUNTRIES).toHaveLength(35);
    expect(DEBIT_CARD_PAYOUT_COUNTRIES).toHaveLength(31);
    expect(FINANCIAL_CONNECTIONS_COUNTRIES).toEqual(['US', 'CA']);
    expect(SUPPORTED_PAYOUT_COUNTRIES).not.toContain('IS');
    expect(MIN_PAYOUT_ATOMICS).toBe(10_000_000n);
  });

  it('deriveV1AccountStatus accurately derives active, restricted, and pending states', () => {
    expect(
      deriveV1AccountStatus({
        payouts_enabled: false,
        capabilities: { transfers: 'active' },
        requirements: { disabled_reason: null, past_due: [], currently_due: [] },
      } as unknown as Stripe.Account),
    ).toBe('active');

    expect(
      deriveV1AccountStatus({
        payouts_enabled: true,
        details_submitted: true,
        requirements: {
          disabled_reason: null,
          past_due: [],
          currently_due: ['individual.verification.document'],
        },
      } as unknown as Stripe.Account),
    ).toBe('restricted');

    expect(
      deriveV1AccountStatus(
        {
          payouts_enabled: false,
          details_submitted: false,
          requirements: {
            disabled_reason: 'requirements.past_due',
            past_due: ['individual.id_number'],
            currently_due: [],
          },
        } as unknown as Stripe.Account,
        true,
      ),
    ).toBe('restricted');

    expect(
      deriveV1AccountStatus({
        payouts_enabled: false,
        details_submitted: false,
        requirements: { disabled_reason: null, past_due: [], currently_due: ['external_account'] },
      } as unknown as Stripe.Account),
    ).toBe('pending');
  });

  it('onboardConnectAccount creates single-call application-collected accounts for EEA, CA, US, and SG (with Person nationality)', async () => {
    const accountsCreate = vi.fn(async (params: Stripe.AccountCreateParams) => ({
      id: `acct_${params.country?.toLowerCase()}_1`,
      country: params.country,
      payouts_enabled: true,
      details_submitted: true,
      capabilities: { transfers: 'active' },
      requirements: { disabled_reason: null, past_due: [], currently_due: [] },
      individual: { id: `person_${params.country?.toLowerCase()}_1` },
      external_accounts: {
        data: [
          {
            object: 'bank_account',
            bank_name: 'Intesa Sanpaolo',
            last4: '3456',
            currency: 'eur',
            default_for_currency: true,
          },
        ],
      },
    }));
    const accountsUpdate = vi.fn(async (id: string) => ({
      id,
      country: 'IT',
      payouts_enabled: true,
      details_submitted: true,
      capabilities: { transfers: 'active' },
      requirements: { disabled_reason: null, past_due: [], currently_due: [] },
      external_accounts: { data: [] },
    }));
    const accountsUpdatePerson = vi.fn(async () => ({ id: 'person_sg_1', nationality: 'SG' }));
    const accountsRetrieve = vi.fn(async (id: string) => ({
      id,
      country: 'SG',
      payouts_enabled: true,
      details_submitted: true,
      capabilities: { transfers: 'active' },
      requirements: { disabled_reason: null, past_due: [], currently_due: [] },
      external_accounts: { data: [] },
    }));

    const stripeMock = {
      accounts: {
        create: accountsCreate,
        update: accountsUpdate,
        updatePerson: accountsUpdatePerson,
        retrieve: accountsRetrieve,
      },
    } as unknown as Stripe;

    // 1. IT (EEA): transfers only (no card_payments), controller application/none, profile URL with handle
    const itRes = await onboardConnectAccount({
      mode: 'sandbox',
      owner: CREATOR_EVM,
      handle: '@malysh',
      identity: {
        firstName: 'Mario',
        lastName: 'Rossi',
        email: 'mario@rawchunks.space',
        country: 'IT',
        dob: { day: 15, month: 5, year: 1994 },
        address: { line1: 'Via Roma 1', city: 'Milano', postalCode: '20121', country: 'IT' },
      },
      externalAccountToken: 'btok_it_1234',
      clientIp: '203.0.113.5',
      userAgent: 'Mozilla/5.0',
      stripe: stripeMock,
    });
    expect(itRes.id).toBe('acct_it_1');
    expect(itRes.snapshot.status).toBe('active');
    expect(itRes.snapshot.currentlyDue).toEqual([]);
    expect(itRes.snapshot.payoutMethod?.last4).toBe('3456');

    const itParams = accountsCreate.mock.calls[0][0];
    expect(itParams).toMatchObject({
      country: 'IT',
      business_type: 'individual',
      controller: {
        fees: { payer: 'application' },
        losses: { payments: 'application' },
        stripe_dashboard: { type: 'none' },
        requirement_collection: 'application',
      },
      capabilities: { transfers: { requested: true } },
      business_profile: {
        mcc: '5815',
        url: 'https://rawchunks.space/@malysh',
        product_description: 'Original music royalties and licensing on Rawchunks',
      },
      external_account: 'btok_it_1234',
      tos_acceptance: { ip: '203.0.113.5', user_agent: 'Mozilla/5.0' },
    });
    expect(itParams.capabilities.card_payments).toBeUndefined();

    // 2. CA: includes card_payments + relationship.title = 'Creator'
    await onboardConnectAccount({
      mode: 'sandbox',
      owner: CREATOR_EVM,
      identity: {
        firstName: 'Alex',
        lastName: 'Tremblay',
        email: 'alex@rawchunks.space',
        country: 'CA',
        dob: { day: 3, month: 9, year: 1992 },
        address: { line1: '100 King St', city: 'Toronto', state: 'ON', postalCode: 'M5X 1A9' },
      },
      externalAccountToken: 'btok_ca_1234',
      clientIp: '198.51.100.2',
      stripe: stripeMock,
    });
    const caParams = accountsCreate.mock.calls[1][0];
    expect(caParams.capabilities).toEqual({
      transfers: { requested: true },
      card_payments: { requested: true },
    });
    expect(caParams.individual.relationship).toEqual({ title: 'Creator' });

    // 3. SG: includes card_payments, id_number, full_name_aliases, and updates Person nationality
    await onboardConnectAccount({
      mode: 'sandbox',
      owner: CREATOR_EVM,
      identity: {
        firstName: 'Wei',
        lastName: 'Tan',
        email: 'wei@rawchunks.space',
        country: 'SG',
        dob: { day: 11, month: 2, year: 1990 },
        address: { line1: '10 Collyer Quay', city: 'Singapore', postalCode: '049315' },
        idNumber: 'S1234567D',
        nationality: 'SG',
      },
      externalAccountToken: 'btok_sg_1234',
      clientIp: '198.51.100.3',
      stripe: stripeMock,
    });
    const sgParams = accountsCreate.mock.calls[2][0];
    expect(sgParams.individual.id_number).toBe('S1234567D');
    expect(sgParams.individual.full_name_aliases).toEqual(['Wei Tan']);
    expect(accountsUpdatePerson).toHaveBeenCalledWith(
      'acct_sg_1',
      'person_sg_1',
      { nationality: 'SG' },
      expect.objectContaining({ idempotencyKey: expect.any(String) }),
    );

    // 4. BE-4: accounts.create idempotencyKey includes identityDigest so fixing a DOB typo never collides
    const itKey1 = accountsCreate.mock.calls[0][1]?.idempotencyKey as string;
    await onboardConnectAccount({
      mode: 'sandbox',
      owner: CREATOR_EVM,
      identity: {
        firstName: 'Mario',
        lastName: 'Rossi',
        email: 'mario@rawchunks.space',
        country: 'IT',
        dob: { day: 16, month: 5, year: 1994 },
        address: { line1: 'Via Roma 1', city: 'Milano', postalCode: '20121' },
        phone: '+390212345678',
      },
      externalAccountToken: 'btok_it_1234',
      clientIp: '203.0.113.5',
      stripe: stripeMock,
    });
    const itKey2 = accountsCreate.mock.calls[3][1]?.idempotencyKey as string;
    expect(itKey1).toMatch(/^connect:create:sandbox:/);
    expect(itKey2).toMatch(/^connect:create:sandbox:/);
    expect(itKey2).not.toBe(itKey1);

    // 5. Existing account update calls accounts.update (no country/controller)
    await onboardConnectAccount({
      mode: 'sandbox',
      owner: CREATOR_EVM,
      existingAccountId: 'acct_it_1',
      identity: {
        firstName: 'Mario',
        lastName: 'Rossi',
        email: 'mario@rawchunks.space',
        country: 'IT',
        dob: { day: 15, month: 5, year: 1994 },
        address: { line1: 'Via Roma 1', city: 'Milano', postalCode: '20121' },
        phone: '+390212345678',
      },
      clientIp: '203.0.113.5',
      stripe: stripeMock,
    });
    expect(accountsUpdate).toHaveBeenCalledTimes(1);
    expect(accountsUpdate.mock.calls[0][0]).toBe('acct_it_1');
    expect(accountsUpdate.mock.calls[0][1].country).toBeUndefined();
    expect(accountsUpdate.mock.calls[0][1].controller).toBeUndefined();
  });

  it('supports Financial Connections sessions, external account swaps, and verification document uploads', async () => {
    const fcCreate = vi.fn(async () => ({
      id: 'fcsess_test_1',
      client_secret: 'fcsess_client_secret_1',
    }));
    const extCreate = vi.fn(async () => ({ id: 'ba_new_1' }));
    const filesCreate = vi
      .fn()
      .mockResolvedValueOnce({ id: 'file_front_1' })
      .mockResolvedValueOnce({ id: 'file_back_1' });
    const accountsUpdate = vi.fn(async () => ({ id: 'acct_1' }));
    const accountsRetrieve = vi.fn(async () => ({
      id: 'acct_1',
      country: 'US',
      payouts_enabled: true,
      details_submitted: true,
      capabilities: { transfers: 'active' },
      requirements: { disabled_reason: null, past_due: [], currently_due: [] },
      external_accounts: {
        data: [
          {
            object: 'card',
            brand: 'Visa',
            funding: 'debit',
            last4: '4242',
            currency: 'usd',
            default_for_currency: true,
          },
        ],
      },
    }));

    const stripeMock = {
      financialConnections: { sessions: { create: fcCreate } },
      accounts: {
        createExternalAccount: extCreate,
        update: accountsUpdate,
        retrieve: accountsRetrieve,
      },
      files: { create: filesCreate },
    } as unknown as Stripe;

    const fc = await createFinancialConnectionsSession({
      mode: 'sandbox',
      stripeCustomerId: 'cus_1',
      country: 'US',
      stripe: stripeMock,
    });
    expect(fc).toEqual({ sessionId: 'fcsess_test_1', clientSecret: 'fcsess_client_secret_1' });
    expect(fcCreate).toHaveBeenCalledWith(
      {
        account_holder: { type: 'customer', customer: 'cus_1' },
        permissions: ['payment_method'],
        filters: { country: 'US' },
      },
      expect.objectContaining({ idempotencyKey: expect.any(String) }),
    );

    const swapped = await replaceExternalAccount({
      mode: 'sandbox',
      stripeAccountId: 'acct_1',
      externalAccountToken: 'tok_debit_4242',
      stripe: stripeMock,
    });
    expect(extCreate).toHaveBeenCalledWith(
      'acct_1',
      { external_account: 'tok_debit_4242', default_for_currency: true },
      expect.objectContaining({ idempotencyKey: expect.any(String) }),
    );
    expect(swapped.payoutMethod).toMatchObject({
      type: 'card',
      label: 'Visa Debit •••• 4242',
      last4: '4242',
    });

    const docSnap = await uploadVerificationDocument({
      mode: 'sandbox',
      stripeAccountId: 'acct_1',
      front: { data: Buffer.from('front-bytes'), name: 'identity-front.jpg', type: 'image/jpeg' },
      back: { data: Buffer.from('back-bytes'), name: 'identity-back.jpg', type: 'image/jpeg' },
      stripe: stripeMock,
    });
    expect(filesCreate).toHaveBeenCalledTimes(2);
    expect(accountsUpdate).toHaveBeenCalledWith(
      'acct_1',
      {
        individual: {
          verification: {
            document: { front: 'file_front_1', back: 'file_back_1' },
          },
        },
      },
      expect.objectContaining({ idempotencyKey: expect.any(String) }),
    );
    expect(docSnap.status).toBe('active');
  });

  it('createTransfer executes EUR FX conversion via /v1/fx_quotes when platform only holds EUR, and uses direct USD when USD balance covers payout', async () => {
    const balanceRetrieve = vi
      .fn()
      .mockResolvedValueOnce({ available: [{ currency: 'eur', amount: 4408 }] })
      .mockResolvedValueOnce({ available: [{ currency: 'usd', amount: 5000 }, { currency: 'eur', amount: 4408 }] });

    const rawRequest = vi.fn(async () => ({
      id: 'fxq_1',
      rates: {
        usd: {
          exchange_rate: 0.916668,
          rate_details: { base_rate: 0.935376 },
        },
      },
    }));

    const transfersCreate = vi.fn(async (params: Stripe.TransferCreateParams) => ({
      id: `tr_${params.currency}_1`,
      amount: params.amount,
      currency: params.currency,
    }));

    const stripeMock = {
      balance: { retrieve: balanceRetrieve },
      rawRequest,
      transfers: { create: transfersCreate },
    } as unknown as Stripe;

    const eurRes = await createTransfer({
      mode: 'sandbox',
      stripeAccountId: 'acct_creator_1',
      amountCents: 1000,
      payoutId: 'pay-eur-1',
      owner: CREATOR_EVM,
      stripe: stripeMock,
    });
    expect(eurRes).toEqual({
      id: 'tr_eur_1',
      amount: 935,
      currency: 'eur',
      usdCents: 1000,
      fxRate: 0.935376,
    });

    const usdRes = await createTransfer({
      mode: 'sandbox',
      stripeAccountId: 'acct_creator_1',
      amountCents: 1000,
      payoutId: 'pay-usd-2',
      owner: CREATOR_EVM,
      stripe: stripeMock,
    });
    expect(usdRes).toEqual({
      id: 'tr_usd_1',
      amount: 1000,
      currency: 'usd',
      usdCents: 1000,
      fxRate: null,
    });
    expect(rawRequest).toHaveBeenCalledTimes(1);
  });
});

describe('payouts/router.ts — IBAN Mod-97 + OpenIBAN cache, bank-session, onboard, method, document, withdraw isolation', () => {
  let app: FastifyInstance;
  let store: PayoutStore;
  let checkoutStoreInstance: CheckoutStore;
  let clockMs: number;
  let fetchIbanSpy: ReturnType<typeof vi.fn>;
  let railMock: Rail & {
    onboardAccount: ReturnType<typeof vi.fn>;
    getAccountSnapshot: ReturnType<typeof vi.fn>;
    createCustomer: ReturnType<typeof vi.fn>;
    createFinancialConnectionsSession: ReturnType<typeof vi.fn>;
    replaceExternalAccount: ReturnType<typeof vi.fn>;
    uploadVerificationDocument: ReturnType<typeof vi.fn>;
    transfer: ReturnType<typeof vi.fn>;
  };
  let creditsMock: CreditClient & {
    getAccountBalance: ReturnType<typeof vi.fn>;
    debitRoyaltiesForPayout: ReturnType<typeof vi.fn>;
    refundRoyaltiesPayout: ReturnType<typeof vi.fn>;
  };
  let setCreatorVerifiedSpy: ReturnType<typeof vi.fn>;
  let networkBackup: string | undefined;

  beforeEach(async () => {
    networkBackup = process.env.NETWORK_MODE;
    process.env.NETWORK_MODE = 'testnet';
    clockMs = 1_790_000_000_000;

    authState.identity = {
      owner: CREATOR_EVM,
      userAddress: CREATOR_EVM,
      addresses: [CREATOR_EVM, CREATOR_SVM],
      email: 'malysh@rawchunks.space',
    };

    store = new PayoutStore(createMemoryPayoutPool(), 'sandbox', { now: () => clockMs });
    await store.migrate();

    checkoutStoreInstance = new CheckoutStore(createMemoryCheckoutPool(), 'sandbox', { now: () => clockMs });
    await checkoutStoreInstance.migrate();

    fetchIbanSpy = vi.fn();

    railMock = {
      onboardAccount: vi.fn(async ({ identity }) => ({
        id: 'acct_onboarded_1',
        snapshot: {
          status: 'active' as const,
          country: identity.country,
          currentlyDue: [],
          payoutMethod: {
            type: 'bank_account' as const,
            label: 'Intesa Sanpaolo •••• 3456',
            last4: '3456',
            currency: 'eur',
            bankName: 'Intesa Sanpaolo',
          },
        },
      })),
      getAccountSnapshot: vi.fn(async () => ({
        status: 'active' as const,
        country: 'IT',
        currentlyDue: [],
        payoutMethod: {
          type: 'bank_account' as const,
          label: 'Intesa Sanpaolo •••• 6789',
          last4: '6789',
          currency: 'eur',
          bankName: 'Intesa Sanpaolo',
        },
      })),
      createCustomer: vi.fn(async () => 'cus_payout_1'),
      createFinancialConnectionsSession: vi.fn(async () => ({
        clientSecret: 'fcsess_client_secret_xyz',
        sessionId: 'fcsess_xyz',
      })),
      replaceExternalAccount: vi.fn(async () => ({
        status: 'active' as const,
        country: 'IT',
        currentlyDue: [],
        payoutMethod: {
          type: 'card' as const,
          label: 'Visa Debit •••• 4242',
          last4: '4242',
          currency: 'eur',
          brand: 'Visa',
        },
      })),
      uploadVerificationDocument: vi.fn(async () => ({
        status: 'active' as const,
        country: 'IT',
        currentlyDue: [],
        payoutMethod: null,
      })),
      transfer: vi.fn(async ({ amountCents }) => ({
        id: 'tr_payout_ok_1',
        amount: Math.round(amountCents * 0.935),
        currency: 'eur',
        usdCents: amountCents,
        fxRate: 0.935,
      })),
    };

    creditsMock = {
      getAccountBalance: vi.fn(async () => ({ available: 25_000_000n, spent: 0n, suspended: 0n })),
      debitRoyaltiesForPayout: vi.fn(async (_env, _owner, amount) => ({ available: 25_000_000n - amount })),
      refundRoyaltiesPayout: vi.fn(async () => ({ available: 25_000_000n })),
    };

    setCreatorVerifiedSpy = vi.fn(async () => {});

    app = Fastify();
    await app.register(payoutsRouter, {
      prefix: '/api',
      store,
      checkout: checkoutStoreInstance,
      rail: railMock,
      credits: creditsMock,
      getWalletPair: async () => ({ nickname: 'malysh' }),
      setCreatorVerified: setCreatorVerifiedSpy,
      withOnboardLock: async (_resource, fn) => fn(),
      now: () => clockMs,
    });
  });

  afterEach(async () => {
    await app.close();
    if (networkBackup === undefined) delete process.env.NETWORK_MODE;
    else process.env.NETWORK_MODE = networkBackup;
  });

  it('removes legacy /payouts/prepare, /payouts/link, and /payouts/dashboard routes', async () => {
    for (const path of ['/api/payouts/prepare', '/api/payouts/link', '/api/payouts/dashboard']) {
      const res = await app.inject({ method: 'POST', url: path, payload: {} });
      expect(res.statusCode).toBe(404);
    }
  });

  it('GET /api/payouts/status enriches response with currentlyDue, debitCardCountries, and financialConnectionsCountries', async () => {
    await store.insertAccountIfAbsent({
      owner: CREATOR_EVM,
      stripeAccountId: 'acct_active_1',
      country: 'IT',
      status: 'pending',
    });

    const statusRes = await app.inject({
      method: 'GET',
      url: '/api/payouts/status',
      headers: { 'cf-ipcountry': 'IT' },
    });
    expect(statusRes.statusCode).toBe(200);
    const body = statusRes.json();
    expect(body).toMatchObject({
      status: 'active',
      isCreator: true,
      country: 'IT',
      detectedCountry: 'IT',
      detectedEmail: 'malysh@rawchunks.space',
      currentlyDue: [],
      payoutMethod: {
        type: 'bank_account',
        label: 'Intesa Sanpaolo •••• 6789',
        last4: '6789',
        currency: 'eur',
      },
      royaltiesAvailableAtomics: '25000000',
      minPayoutAtomics: '10000000',
      financialConnectionsCountries: ['US', 'CA'],
      payouts: [],
    });
    expect(body.supportedCountries).toHaveLength(35);
    expect(body.debitCardCountries).toHaveLength(31);
    expect(setCreatorVerifiedSpy).toHaveBeenCalledWith(CREATOR_EVM, true);
  });

  it('POST /api/payouts/bank-session creates/reuses Stripe Customer via checkoutStore with zero orphan Connect accounts', async () => {
    const first = await app.inject({
      method: 'POST',
      url: '/api/payouts/bank-session',
      payload: { country: 'US' },
    });
    expect(first.statusCode).toBe(200);
    expect(first.json()).toEqual({
      clientSecret: 'fcsess_client_secret_xyz',
      sessionId: 'fcsess_xyz',
    });
    expect(railMock.createCustomer).toHaveBeenCalledTimes(1);
    expect(railMock.onboardAccount).not.toHaveBeenCalled();
    expect(await store.getAccount(CREATOR_EVM)).toBeNull();

    // Second call reuses persisted Stripe Customer in checkoutStore
    const second = await app.inject({
      method: 'POST',
      url: '/api/payouts/bank-session',
      payload: { country: 'CA' },
    });
    expect(second.statusCode).toBe(200);
    expect(railMock.createCustomer).toHaveBeenCalledTimes(1);
    expect(railMock.createFinancialConnectionsSession).toHaveBeenLastCalledWith({
      mode: 'sandbox',
      stripeCustomerId: 'cus_payout_1',
      country: 'CA',
    });

    // Non-US/CA country rejected 400
    const badCountry = await app.inject({
      method: 'POST',
      url: '/api/payouts/bank-session',
      payload: { country: 'IT' },
    });
    expect(badCountry.statusCode).toBe(400);
    expect(badCountry.json().code).toBe('unsupported_bank_session_country');
  });

  it('GET /api/payouts/iban/:iban validates ISO-13616 Mod-97 checksum locally with zero outbound HTTP / PII exfiltration', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    expect(validateIbanChecksum(cleanIban('IT60 X054 2811 1010 0000 0123 456')).valid).toBe(true);
    expect(validateIbanChecksum(cleanIban('DE89 3704 0044 0532 0130 00')).valid).toBe(true);
    expect(validateIbanChecksum(cleanIban('IT61 X054 2811 1010 0000 0123 456')).valid).toBe(false);

    // Invalid checksum -> 200 { valid: false } with zero outbound HTTP calls
    const badRes = await app.inject({
      method: 'GET',
      url: '/api/payouts/iban/IT61X0542811101000000123456',
    });
    expect(badRes.statusCode).toBe(200);
    expect(badRes.json()).toEqual({
      valid: false,
      country: 'IT',
      currency: 'eur',
      bankName: null,
      bic: null,
    });
    expect(fetchSpy).not.toHaveBeenCalled();

    // Valid IBAN -> validated purely locally without calling openiban.com
    const okRes = await app.inject({
      method: 'GET',
      url: '/api/payouts/iban/IT60%20X054%202811%201010%200000%200123%20456',
    });
    expect(okRes.statusCode).toBe(200);
    expect(okRes.json()).toEqual({
      valid: true,
      country: 'IT',
      currency: 'eur',
      bankName: null,
      bic: null,
    });

    const deRes = await app.inject({
      method: 'GET',
      url: '/api/payouts/iban/DE89370400440532013000',
    });
    expect(deRes.statusCode).toBe(200);
    expect(deRes.json()).toEqual({
      valid: true,
      country: 'DE',
      currency: 'eur',
      bankName: null,
      bic: null,
    });
    expect(fetchSpy).not.toHaveBeenCalled();
    fetchSpy.mockRestore();
  });

  it('POST /api/payouts/onboard validates ToS/token/DOB, forwards XFF client IP, persists account, and syncs creator verification', async () => {
    const validPayload = {
      email: 'mario@rawchunks.space',
      firstName: 'Mario',
      lastName: 'Rossi',
      dob: { day: 15, month: 5, year: 1994 },
      country: 'IT',
      address: {
        line1: 'Via Roma 1',
        city: 'Milano',
        postalCode: '20121',
      },
      externalAccountToken: 'btok_it_valid_123',
      tosAccepted: true,
    };

    // Missing tosAccepted -> 400
    const noTos = await app.inject({
      method: 'POST',
      url: '/api/payouts/onboard',
      payload: { ...validPayload, tosAccepted: false },
    });
    expect(noTos.statusCode).toBe(400);

    // Invalid token prefix -> 400
    const badTok = await app.inject({
      method: 'POST',
      url: '/api/payouts/onboard',
      payload: { ...validPayload, externalAccountToken: 'pm_not_a_token' },
    });
    expect(badTok.statusCode).toBe(400);

    // Missing externalAccountToken on initial onboard -> 400 payout_method_required
    const missingTok = await app.inject({
      method: 'POST',
      url: '/api/payouts/onboard',
      payload: { ...validPayload, externalAccountToken: undefined },
    });
    expect(missingTok.statusCode).toBe(400);
    expect(missingTok.json().code).toBe('payout_method_required');

    // Valid initial onboard -> 200 full status response, persists DB row, sets isCreator = true
    const ok = await app.inject({
      method: 'POST',
      url: '/api/payouts/onboard',
      headers: {
        'x-forwarded-for': '203.0.113.42, 10.0.0.1',
        'user-agent': 'RawchunksTest/2.0',
        'cf-ipcountry': 'IT',
      },
      payload: validPayload,
    });
    expect(ok.statusCode).toBe(200);
    expect(ok.json()).toMatchObject({
      ok: true,
      status: 'active',
      isCreator: true,
      country: 'IT',
      currentlyDue: [],
      payoutMethod: { last4: '3456' },
      financialConnectionsCountries: ['US', 'CA'],
    });
    expect(railMock.onboardAccount).toHaveBeenCalledWith(
      expect.objectContaining({
        mode: 'sandbox',
        owner: CREATOR_EVM,
        existingAccountId: null,
        handle: 'malysh',
        externalAccountToken: 'btok_it_valid_123',
        clientIp: '203.0.113.42',
        userAgent: 'RawchunksTest/2.0',
      }),
    );
    expect((await store.getAccount(CREATOR_EVM))?.stripeAccountId).toBe('acct_onboarded_1');
    expect(setCreatorVerifiedSpy).toHaveBeenCalledWith(CREATOR_EVM, true);
  });

  it('POST /api/payouts/method swaps payout method and POST /api/payouts/document validates size/MIME and uploads to Files API', async () => {
    // Without an existing account -> 404
    const noAcctMethod = await app.inject({
      method: 'POST',
      url: '/api/payouts/method',
      payload: { externalAccountToken: 'tok_debit_4242' },
    });
    expect(noAcctMethod.statusCode).toBe(404);

    await store.insertAccountIfAbsent({
      owner: CREATOR_EVM,
      stripeAccountId: 'acct_active_1',
      country: 'IT',
      status: 'restricted',
    });

    // Method swap succeeds
    const swapped = await app.inject({
      method: 'POST',
      url: '/api/payouts/method',
      payload: { externalAccountToken: 'tok_debit_4242' },
    });
    expect(swapped.statusCode).toBe(200);
    expect(swapped.json()).toEqual({
      ok: true,
      payoutMethod: {
        type: 'card',
        label: 'Visa Debit •••• 4242',
        last4: '4242',
        currency: 'eur',
        brand: 'Visa',
      },
      status: 'active',
      currentlyDue: [],
    });

    // Document upload: rejects oversized > 8MB payload
    const oversized = Buffer.alloc(8 * 1024 * 1024 + 32, 0x61).toString('base64');
    const tooBig = await app.inject({
      method: 'POST',
      url: '/api/payouts/document',
      payload: { frontBase64: oversized, frontMime: 'image/jpeg' },
    });
    expect(tooBig.statusCode).toBe(400);
    expect(tooBig.json().code).toBe('document_too_large');

    // Document upload: accepts data URL + raw base64 front & back
    const frontDataUrl = `data:image/png;base64,${Buffer.from('fake-front-png').toString('base64')}`;
    const backRaw = Buffer.from('fake-back-png').toString('base64');
    const docOk = await app.inject({
      method: 'POST',
      url: '/api/payouts/document',
      payload: {
        frontBase64: frontDataUrl,
        frontMime: 'image/png',
        backBase64: backRaw,
        backMime: 'image/png',
      },
    });
    expect(docOk.statusCode).toBe(200);
    expect(docOk.json()).toEqual({
      ok: true,
      status: 'active',
      currentlyDue: [],
    });
    expect(railMock.uploadVerificationDocument).toHaveBeenCalledWith(
      expect.objectContaining({
        mode: 'sandbox',
        stripeAccountId: 'acct_active_1',
        front: expect.objectContaining({ name: 'identity-front.png', type: 'image/png' }),
        back: expect.objectContaining({ name: 'identity-back.png', type: 'image/png' }),
      }),
    );
  });

  it('POST /api/payouts/withdraw validates >= $10 & whole cents, settles paid EUR payouts, and strictly isolates rail.transfer vs markPayoutPaid failures', async () => {
    await store.insertAccountIfAbsent({
      owner: CREATOR_EVM,
      stripeAccountId: 'acct_active_1',
      country: 'IT',
      status: 'active',
    });

    const tooSmall = await app.inject({
      method: 'POST',
      url: '/api/payouts/withdraw',
      payload: { amountAtomics: '9990000' },
    });
    expect(tooSmall.statusCode).toBe(400);
    expect(tooSmall.json().code).toBe('amount_below_minimum');

    const subCent = await app.inject({
      method: 'POST',
      url: '/api/payouts/withdraw',
      payload: { amountAtomics: '10000001' },
    });
    expect(subCent.statusCode).toBe(400);
    expect(subCent.json().code).toBe('invalid_amount');

    const okRes = await app.inject({
      method: 'POST',
      url: '/api/payouts/withdraw',
      payload: { amountAtomics: '10000000' },
    });
    expect(okRes.statusCode).toBe(200);
    expect(okRes.json()).toMatchObject({
      ok: true,
      payout: {
        amountAtomics: '10000000',
        currency: 'eur',
        status: 'paid',
      },
    });
    expect(creditsMock.debitRoyaltiesForPayout).toHaveBeenCalledTimes(1);
    expect(creditsMock.refundRoyaltiesPayout).not.toHaveBeenCalled();

    railMock.transfer.mockRejectedValueOnce(
      new Failure('Payouts are temporarily delayed.', 503, 'payout_funds_unavailable', true),
    );
    const failedRes = await app.inject({
      method: 'POST',
      url: '/api/payouts/withdraw',
      payload: { amountAtomics: '10000000' },
    });
    expect(failedRes.statusCode).toBe(503);
    expect(creditsMock.refundRoyaltiesPayout).toHaveBeenCalledTimes(1);
    const historyAfterFail = await store.listPayouts(CREATOR_EVM);
    expect(historyAfterFail.some((p) => p.status === 'failed')).toBe(true);

    creditsMock.refundRoyaltiesPayout.mockClear();
    const markPaidSpy = vi.spyOn(store, 'markPayoutPaid').mockRejectedValueOnce(new Error('DB connection reset'));
    const markFailedSpy = vi.spyOn(store, 'markPayoutFailed');

    const dbErrRes = await app.inject({
      method: 'POST',
      url: '/api/payouts/withdraw',
      payload: { amountAtomics: '10000000' },
    });
    expect(dbErrRes.statusCode).toBe(500);
    expect(dbErrRes.json().code).toBe('payout_record_error');
    expect(creditsMock.refundRoyaltiesPayout).not.toHaveBeenCalled();
    expect(markFailedSpy).not.toHaveBeenCalled();
    markPaidSpy.mockRestore();
  });

  it('enforces isAdmin on GET /api/payouts/platform and POST /api/payouts/platform/withdraw', async () => {
    const nonAdminRes = await app.inject({ method: 'GET', url: '/api/payouts/platform' });
    expect(nonAdminRes.statusCode).toBe(403);

    const nonAdminWd = await app.inject({ method: 'POST', url: '/api/payouts/platform/withdraw', payload: {} });
    expect(nonAdminWd.statusCode).toBe(403);

    const rows = new Map<string, Record<string, unknown>>();
    const exec = async (sql: string, values: unknown[] = []) => {
      const q = sql.replace(/\s+/g, ' ').trim();
      if (q === 'BEGIN' || q === 'COMMIT' || q === 'ROLLBACK' || q.startsWith('SELECT pg_advisory_xact_lock') || q.startsWith('CREATE TABLE') || q.startsWith('CREATE INDEX')) {
        return { rows: [], rowCount: 0 };
      }
      if (q.startsWith('INSERT INTO platform_payouts')) {
        const row = {
          environment: values[0], id: values[1], amount_cents: values[2], currency: values[3], method: values[4],
          stripe_payout_id: null, status: 'submitted', error: null, created_at: values[5], settled_at: null,
        };
        rows.set(`${values[0]}:${values[1]}`, row);
        return { rows: [{ ...row }], rowCount: 1 };
      }
      if (q.startsWith('UPDATE platform_payouts SET stripe_payout_id = $3')) {
        const row = rows.get(`${values[0]}:${values[1]}`);
        if (!row) return { rows: [], rowCount: 0 };
        row.stripe_payout_id = values[2];
        row.status = values[3];
        if (values[4]) row.settled_at = values[4];
        return { rows: [{ ...row }], rowCount: 1 };
      }
      if (q.startsWith("UPDATE platform_payouts SET status = 'failed'")) {
        for (const row of rows.values()) {
          if (row.environment === values[0] && (row.id === values[1] || row.stripe_payout_id === values[1]) && row.status !== 'paid') {
            row.status = 'failed';
            row.error = values[2];
            return { rows: [{ ...row }], rowCount: 1 };
          }
        }
        return { rows: [], rowCount: 0 };
      }
      if (q.startsWith('SELECT COALESCE(SUM(amount_cents), 0)::text AS total FROM platform_payouts')) {
        let sum = 0n;
        for (const row of rows.values()) {
          if (row.environment === values[0] && (row.status === 'submitted' || row.status === 'paid')) {
            sum += BigInt(String(row.amount_cents));
          }
        }
        return { rows: [{ total: String(sum) }], rowCount: 1 };
      }
      if (q.startsWith('SELECT * FROM platform_payouts WHERE environment = $1')) {
        const list = [...rows.values()].filter((r) => r.environment === values[0]).map((r) => ({ ...r }));
        return { rows: list, rowCount: list.length };
      }
      throw new Error(`Unhandled SQL: ${q}`);
    };
    const pStore = new PlatformStore({ query: exec, connect: async () => ({ query: exec, release: () => {} }) } as PlatformPool, 'sandbox', { now: () => clockMs });
    await pStore.migrate();

    const payoutsCreate = vi.fn(async (params: Stripe.PayoutCreateParams) => ({
      id: `po_${params.method}_1`,
      amount: params.amount,
      currency: params.currency,
      status: params.method === 'instant' ? 'paid' : 'pending',
    }));
    const stripeMock = {
      balance: {
        retrieve: vi.fn(async () => ({
          available: [{ currency: 'eur', amount: 10_000 }],
          instant_available: [{ currency: 'eur', amount: 4_000 }],
          pending: [{ currency: 'eur', amount: 2_500 }],
        })),
      },
      payouts: { create: payoutsCreate },
    } as unknown as Stripe;

    const adminApp = Fastify();
    await adminApp.register(payoutsRouter, {
      prefix: '/api',
      store,
      checkout: checkoutStoreInstance,
      rail: railMock,
      credits: creditsMock,
      platform: {
        store: pStore,
        stripe: stripeMock,
        getMetrics: async () => ({
          earnedAtomics: 60_000_000n, // $60 -> 5640 EUR cents at 94
          feesEurCents: 240,          // net earned = 5400 EUR cents
          creatorLiabilityAtomics: 20_000_000n, // $20 -> 1880 EUR cents reserve
        }),
        sumActiveCreatorPayouts: async () => 5_000_000n, // +$5 -> total reserve $25 = 2350 EUR cents
        getEurUnitCents: async () => 94,
        withLock: async (_k, _t, fn) => ({ acquired: true, value: await fn() }),
        now: () => clockMs,
      },
      getWalletPair: async () => ({ nickname: 'admin', isAdmin: true }),
      setCreatorVerified: setCreatorVerifiedSpy,
      now: () => clockMs,
    });

    const summaryRes = await adminApp.inject({ method: 'GET', url: '/api/payouts/platform' });
    expect(summaryRes.statusCode).toBe(200);
    // creatorReserve = 2350, instantHeadroom = 4000 - 2350 = 1650, standardHeadroom = 10000 - 2350 = 7650, earnedNet = 5400
    expect(summaryRes.json()).toMatchObject({
      earnedEurCents: 5640,
      feesEurCents: 240,
      earnedNetEurCents: 5400,
      creatorReserveEurCents: 2350,
      instantEligible: true,
      instantWithdrawableEurCents: 1650,
      standardWithdrawableEurCents: 5400,
      withdrawableEurCents: 5400,
    });

    // Automatic sweep fires instant (1650) FIRST, then standard SEPA (5400 - 1650 = 3750) while NEVER touching 2350 creator reserve!
    const wdRes = await adminApp.inject({ method: 'POST', url: '/api/payouts/platform/withdraw', payload: {} });
    expect(wdRes.statusCode).toBe(200);
    expect(payoutsCreate).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({ amount: 1650, currency: 'eur', method: 'instant', statement_descriptor: 'RAWCHUNKS REV' }),
      expect.anything(),
    );
    expect(payoutsCreate).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({ amount: 3750, currency: 'eur', method: 'standard', statement_descriptor: 'RAWCHUNKS REV' }),
      expect.anything(),
    );
    expect(wdRes.json().summary.earnedNetEurCents).toBe(0);

    // If standard payout fails via webhook, those 3750 cents re-enter earnedNetEurCents for automatic retry
    await handlePlatformPayoutWebhook(
      'sandbox',
      {
        id: 'evt_po_fail',
        type: 'payout.failed',
        data: { object: { id: 'po_standard_1', failure_code: 'account_closed' } },
      } as unknown as Stripe.Event,
      { store: pStore },
    );
    const afterFail = await getPlatformPayoutSummary('sandbox', {
      store: pStore,
      stripe: stripeMock,
      getMetrics: async () => ({
        earnedAtomics: 60_000_000n,
        feesEurCents: 240,
        creatorLiabilityAtomics: 20_000_000n,
      }),
      sumActiveCreatorPayouts: async () => 5_000_000n,
      getEurUnitCents: async () => 94,
    });
    expect(afterFail.earnedNetEurCents).toBe(3750);

    // Creator reserve clamp: when Stripe available (2000) <= creatorReserve (2350), executePlatformPayout withdraws 0!
    const clamped = await executePlatformPayout({
      mode: 'sandbox',
      trigger: 'spend',
      deps: {
        store: pStore,
        stripe: {
          balance: { retrieve: vi.fn(async () => ({ available: [{ currency: 'eur', amount: 2000 }], pending: [] })) },
          payouts: { create: vi.fn() },
        } as unknown as Stripe,
        getMetrics: async () => ({
          earnedAtomics: 60_000_000n,
          feesEurCents: 240,
          creatorLiabilityAtomics: 20_000_000n,
        }),
        sumActiveCreatorPayouts: async () => 5_000_000n,
        getEurUnitCents: async () => 94,
        withLock: async (_k, _t, fn) => ({ acquired: true, value: await fn() }),
      },
    });
    expect(clamped.executed).toBe(false);
    expect(clamped.skippedReason).toBe('insufficient_headroom');
    await adminApp.close();
  });
});
