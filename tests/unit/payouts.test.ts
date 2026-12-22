import type Stripe from 'stripe';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const CREATOR_EVM = '0x4f5062acf4009fa24e94bd518a11b9e9becd2e0e';
const CREATOR_SVM = '37JroxVmoush852hx51BVpsLYPwy9taxCmKLuQHgTXco';
import { Failure } from '../../checkout/stripe.js';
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

    // 4. Existing account update calls accounts.update (no country/controller)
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
