import { createHash } from 'node:crypto';
import { getAddress } from 'viem';
import { parseAddress } from '../databases/address.js';
import { valkey, withJobLock } from '../broker/valkey.js';
import type { CreditStore } from './store.js';

export const packs = [
  { id: 'usd-10', amountAtomics: '10000000', usd: '10.00' },
  { id: 'usd-25', amountAtomics: '25000000', usd: '25.00' },
  { id: 'usd-100', amountAtomics: '100000000', usd: '100.00' },
] as const;

export type Pack = (typeof packs)[number];
export type PackId = Pack['id'];

export interface Operation {
  environment: string;
  id: string;
  owner: string;
  kind: 'purchase' | 'license' | string;
  amount: string;
  status: string;
  order_id: string | null;
  capture_id: string | null;
  context: Record<string, any>;
  created_at: Date | string;
  updated_at: Date | string;
  attempts: number;
  last_error: string | null;
}

export function fail(message: string, statusCode = 502): Error & { statusCode: number } {
  return Object.assign(new Error(message), { statusCode });
}

export function assertWalletForNetwork(
  network: string,
  rawWallet?: string,
  options?: {
    checksumEvm?: boolean;
    missingMessage?: string;
    invalidEvmMessage?: string;
    invalidSvmMessage?: string;
  },
): string {
  const trimmed = typeof rawWallet === 'string' ? rawWallet.trim() : '';
  if (!trimmed) throw fail(options?.missingMessage ?? 'Wallet address is required', 400);

  if (network.startsWith('eip155:')) {
    let parsed;
    try {
      parsed = parseAddress(trimmed);
    } catch {
      throw fail(options?.invalidEvmMessage ?? `Invalid EVM wallet address for ${network}`, 400);
    }
    if (parsed.kind !== 'evm') {
      throw fail(options?.invalidEvmMessage ?? `Invalid EVM wallet address for ${network}`, 400);
    }
    return options?.checksumEvm ? getAddress(trimmed) : trimmed;
  }

  if (network.startsWith('solana:')) {
    if (trimmed.startsWith('svm:')) {
      throw fail(options?.invalidSvmMessage ?? `Invalid Solana wallet address for ${network}`, 400);
    }
    let parsed;
    try {
      parsed = parseAddress(trimmed);
    } catch {
      throw fail(options?.invalidSvmMessage ?? `Invalid Solana wallet address for ${network}`, 400);
    }
    if (parsed.kind !== 'svm') {
      throw fail(options?.invalidSvmMessage ?? `Invalid Solana wallet address for ${network}`, 400);
    }
    return parsed.value;
  }

  throw fail(`Unsupported network namespace: ${network}`, 400);
}

export function centsAndUsd(atomics: bigint): { cents: number; usd: string } {
  const cents = Math.max(1, Math.round(Number(atomics) / 10000));
  return { cents, usd: (cents / 100).toFixed(2) };
}

export function operationId(
  environment: string,
  owner: string,
  key: string,
  kind: 'purchase' | 'license' = 'purchase',
): string {
  const preimage = kind === 'license' ? `${environment}:${owner}:license:${key}` : `${environment}:${owner}:${key}`;
  return createHash('sha256').update(preimage).digest('hex').slice(0, 36);
}

export async function loadOperation(store: CreditStore, id: string, owner?: string): Promise<Operation> {
  return store.tx(async (c) => {
    const row = (
      await c.query('SELECT * FROM credit_operations WHERE environment=$1 AND id=$2', [store.environment, id])
    ).rows[0];
    if (!row || (owner && row.owner !== owner)) throw fail('Unknown payment operation', 404);
    return row as Operation;
  });
}

export async function upsertOperation(
  store: CreditStore,
  params: {
    id: string;
    owner: string;
    kind: 'purchase' | 'license';
    amountAtomics: string;
    context: Record<string, unknown>;
  },
): Promise<Operation> {
  await store.tx(async (c) => {
    await c.query('INSERT INTO credit_accounts(environment,owner) VALUES($1,$2) ON CONFLICT DO NOTHING', [
      store.environment,
      params.owner,
    ]);
    await c.query(
      'INSERT INTO credit_operations(environment,id,owner,kind,amount,context) VALUES($1,$2,$3,$4,$5,$6) ON CONFLICT DO NOTHING',
      [store.environment, params.id, params.owner, params.kind, params.amountAtomics, JSON.stringify(params.context)],
    );
  });
  return loadOperation(store, params.id, params.owner);
}

export function createOperationLock(store: CreditStore): <T>(id: string, fn: () => Promise<T>) => Promise<T> {
  const queues = new Map<string, Promise<unknown>>();
  return <T>(id: string, fn: () => Promise<T>): Promise<T> => {
    const run = async (): Promise<T> => {
      if (valkey.status === 'ready') {
        return withJobLock(`credit-op:${store.environment}:${id}`, async () => fn());
      }
      return fn();
    };
    const previous = queues.get(id) ?? Promise.resolve();
    const current = previous.catch(() => {}).then(run);
    const tracked = current.then(() => {}, () => {}).finally(() => {
      if (queues.get(id) === tracked) queues.delete(id);
    });
    queues.set(id, tracked);
    return current;
  };
}
