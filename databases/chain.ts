import { createPublicClient, http } from 'viem';
import { address as svmAddress, getAddressDecoder, getAddressEncoder, getProgramDerivedAddress } from '@solana/kit';
import type { FacilitatorChain } from '@compose-market/sdk/chains';
import { getFacilitatorChains, getNetworkMode } from '../broker/chains.js';
import { cached } from './cache.js';

export type Family = 'base' | 'tempo' | 'solana' | 'other';

export interface State {
  licenseAmount: bigint;
  licensePrice: bigint;
  streamPrice: bigint;
}

interface SerializedState {
  licenseAmount: string;
  licensePrice: string;
  streamPrice: string;
}

const CHAIN_STATE_L2_TTL_SEC = 300;
const CHAIN_STATE_L1_TTL_MS = 120_000;
const evmClients = new Map<string, ReturnType<typeof createPublicClient>>();

function getEvmClient(rpcUrl: string) {
  let client = evmClients.get(rpcUrl);
  if (!client) {
    client = createPublicClient({ transport: http(rpcUrl, { timeout: 3500, retryCount: 0 }) });
    evmClients.set(rpcUrl, client);
  }
  return client;
}

function resolveEvmFactoryAddress(network: string): `0x${string}` {
  const defaultAddr = (
    process.env.FACTORY_ADDRESS ||
    process.env.VITE_FACTORY_ADDRESS ||
    '0x4Ac838b970D44AB9056b4201e9ED3c1Ce271545e'
  ).trim();
  if (network === 'eip155:42431') {
    const tempoAddr = process.env.TEMPO_TESTNET_FACTORY_ADDRESS?.trim();
    return (tempoAddr || defaultAddr) as `0x${string}`;
  }
  return defaultAddr as `0x${string}`;
}

function resolveSolanaFactoryProgramId(): string | null {
  const mode = getNetworkMode();
  const raw =
    mode === 'mainnet'
      ? process.env.VITE_FACTORY_PROGRAM_ID || process.env.FACTORY_PROGRAM_ID
      : process.env.VITE_DEVNET_FACTORY_PROGRAM_ID || process.env.FACTORY_PROGRAM_ID;
  return raw?.trim() || null;
}

const FACTORY_GET_SONG_ABI = [
  {
    type: 'function',
    name: 'getSong',
    inputs: [{ name: 'songId', type: 'uint256', internalType: 'uint256' }],
    outputs: [
      {
        name: '',
        type: 'tuple',
        internalType: 'struct IFactory.Song',
        components: [
          { name: 'licenseAmount', type: 'uint256', internalType: 'uint256' },
          { name: 'licensePrice', type: 'uint256', internalType: 'uint256' },
          { name: 'streamPrice', type: 'uint256', internalType: 'uint256' },
          { name: 'creator', type: 'address', internalType: 'address' },
          { name: 'remixable', type: 'bool', internalType: 'bool' },
          { name: 'isRemix', type: 'bool', internalType: 'bool' },
          { name: 'parentSongId', type: 'uint256', internalType: 'uint256' },
          { name: 'metadataUri', type: 'string', internalType: 'string' },
        ],
      },
    ],
    stateMutability: 'view',
  },
  {
    type: 'function',
    name: 'hasLicense',
    inputs: [
      { name: 'songId', type: 'uint256', internalType: 'uint256' },
      { name: 'licensee', type: 'address', internalType: 'address' },
    ],
    outputs: [{ name: '', type: 'bool', internalType: 'bool' }],
    stateMutability: 'view',
  },
] as const;

function encodeU64Le(val: bigint): Uint8Array {
  const buf = new Uint8Array(8);
  new DataView(buf.buffer).setBigUint64(0, val, true);
  return buf;
}

async function fetchSolanaPdaAccount(rpcUrl: string, programId: string, pda: string): Promise<Buffer | null> {
  const res = await fetch(rpcUrl, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      jsonrpc: '2.0',
      id: 1,
      method: 'getAccountInfo',
      params: [pda, { encoding: 'base64' }],
    }),
    signal: AbortSignal.timeout(5000),
  });
  if (!res.ok) return null;
  const payload = (await res.json()) as {
    result?: { value?: { data?: [string, string]; owner?: string } | null };
  };
  const value = payload?.result?.value;
  if (!value || value.owner !== programId || !value.data?.[0]) return null;
  return Buffer.from(value.data[0], 'base64');
}

export async function verifyOnChainRemixLicense(
  network: string,
  chainSongId: string,
  candidateAddresses: string[],
): Promise<boolean> {
  if (!network || !chainSongId || !candidateAddresses.length) return false;
  const chains = await getFacilitatorChains().catch((err) => {
    console.warn('[Chain] Failed to load facilitator chains for license verification:', err instanceof Error ? err.message : String(err));
    return [];
  });
  const rpcUrl = chains.find((c) => c.network === network)?.rpcUrl ?? null;
  if (!rpcUrl) return false;

  if (network.startsWith('solana:')) {
    const rawProgramId = resolveSolanaFactoryProgramId();
    if (!rawProgramId) return false;
    const programId = svmAddress(rawProgramId);
    const enc = getAddressEncoder();
    const songIdBig = BigInt(chainSongId);
    for (const addr of candidateAddresses) {
      if (addr.startsWith('0x')) continue;
      try {
        const userSvm = svmAddress(addr);
        const [pda] = await getProgramDerivedAddress({
          programAddress: programId,
          seeds: [new TextEncoder().encode('license'), encodeU64Le(songIdBig), enc.encode(userSvm)],
        });
        const raw = await fetchSolanaPdaAccount(rpcUrl, rawProgramId, pda);
        if (!raw || raw.byteLength !== 48 || raw[0] !== 4) continue;
        const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
        const acctSongId = view.getBigUint64(8, true);
        const acctUser = getAddressDecoder().decode(raw.subarray(16, 48));
        if (acctSongId === songIdBig && acctUser === addr) return true;
      } catch (err) {
        console.warn('[Chain] Solana remix license PDA lookup failed:', addr, err instanceof Error ? err.message : String(err));
        continue;
      }
    }
    return false;
  }

  const factoryAddress = resolveEvmFactoryAddress(network);
  if (!factoryAddress) return false;
  const client = createPublicClient({ transport: http(rpcUrl, { timeout: 5000 }) });
  const songIdBig = BigInt(chainSongId);
  for (const addr of candidateAddresses) {
    if (!/^0x[a-fA-F0-9]{40}$/.test(addr)) continue;
    try {
      const owned = await client.readContract({
        address: factoryAddress,
        abi: FACTORY_GET_SONG_ABI,
        functionName: 'hasLicense',
        args: [songIdBig, addr as `0x${string}`],
      });
      if (owned) return true;
    } catch (err) {
      console.warn('[Chain] EVM remix license lookup failed:', addr, err instanceof Error ? err.message : String(err));
      continue;
    }
  }
  return false;
}

export async function readEvmSongState(
  rpcUrl: string,
  network: string,
  chainSongId: string,
  bypassCache = false,
): Promise<State | null> {
  try {
    const factoryAddress = resolveEvmFactoryAddress(network);
    if (!factoryAddress) return null;
    const load = async (): Promise<SerializedState | null> => {
      const data = await getEvmClient(rpcUrl).readContract({
        address: factoryAddress,
        abi: FACTORY_GET_SONG_ABI,
        functionName: 'getSong',
        args: [BigInt(chainSongId)],
      });
      return {
        licenseAmount: BigInt(data.licenseAmount).toString(),
        licensePrice: BigInt(data.licensePrice).toString(),
        streamPrice: BigInt(data.streamPrice).toString(),
      };
    };
    const raw = bypassCache
      ? await load()
      : await cached<SerializedState | null>(
          `chain:song:${network}:${factoryAddress.toLowerCase()}:${chainSongId}`,
          CHAIN_STATE_L2_TTL_SEC,
          CHAIN_STATE_L1_TTL_MS,
          load,
        );
    if (!raw) return null;
    return {
      licenseAmount: BigInt(raw.licenseAmount),
      licensePrice: BigInt(raw.licensePrice),
      streamPrice: BigInt(raw.streamPrice),
    };
  } catch (err) {
    console.warn('[Chain] Failed to read EVM song state:', network, chainSongId, err instanceof Error ? err.message : String(err));
    return null;
  }
}

export async function readSolanaSongState(
  rpcUrl: string,
  chainSongId: string,
  bypassCache = false,
): Promise<State | null> {
  try {
    const rawProgramId = resolveSolanaFactoryProgramId();
    if (!rawProgramId) return null;
    const load = async (): Promise<SerializedState | null> => {
      const programId = svmAddress(rawProgramId);
      const [pda] = await getProgramDerivedAddress({
        programAddress: programId,
        seeds: [new TextEncoder().encode('song'), encodeU64Le(BigInt(chainSongId))],
      });
      const raw = await fetchSolanaPdaAccount(rpcUrl, rawProgramId, pda);
      if (!raw || raw.byteLength < 80 || raw[0] !== 2) return null;
      const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
      const licenseAmount = view.getBigUint64(24, true);
      const licensePrice = view.getBigUint64(32, true);
      const streamPrice = view.getBigUint64(40, true);
      getAddressDecoder().decode(raw.subarray(48, 80));
      return {
        licenseAmount: licenseAmount.toString(),
        licensePrice: licensePrice.toString(),
        streamPrice: streamPrice.toString(),
      };
    };
    const raw = bypassCache
      ? await load()
      : await cached<SerializedState | null>(
          `chain:song:solana:${rawProgramId}:${chainSongId}`,
          CHAIN_STATE_L2_TTL_SEC,
          CHAIN_STATE_L1_TTL_MS,
          load,
        );
    if (!raw) return null;
    return {
      licenseAmount: BigInt(raw.licenseAmount),
      licensePrice: BigInt(raw.licensePrice),
      streamPrice: BigInt(raw.streamPrice),
    };
  } catch (err) {
    console.warn('[Chain] Failed to read Solana song state:', chainSongId, err instanceof Error ? err.message : String(err));
    return null;
  }
}

export function classifyNetwork(
  network?: string | null,
  chain?: FacilitatorChain,
): { family: Family; label: string } {
  if (!network) return { family: 'other', label: 'Unassigned' };
  if (chain) {
    const nameLower = chain.name.toLowerCase();
    const family: Family =
      chain.namespace === 'solana'
        ? 'solana'
        : nameLower.startsWith('base')
          ? 'base'
          : nameLower.startsWith('tempo')
            ? 'tempo'
            : 'other';
    return { family, label: chain.name };
  }
  const lower = network.toLowerCase();
  if (lower.startsWith('solana:')) {
    return {
      family: 'solana',
      label: lower.includes('etwtrab') ? 'Solana Devnet' : 'Solana',
    };
  }
  if (lower === 'eip155:84532') return { family: 'base', label: 'Base Sepolia' };
  if (lower === 'eip155:8453') return { family: 'base', label: 'Base' };
  if (lower === 'eip155:42431') return { family: 'tempo', label: 'Tempo Moderato' };
  return { family: 'other', label: network };
}

export function matchesNetworkFilter(network: string | null | undefined, filter?: string): boolean {
  if (!filter || filter === 'all') return true;
  if (!network) return false;
  const f = filter.trim().toLowerCase();
  const n = network.trim().toLowerCase();
  if (f === n) return true;
  const { family } = classifyNetwork(network);
  return family === f;
}

export async function getActiveChainMap(): Promise<Map<string, FacilitatorChain>> {
  const map = new Map<string, FacilitatorChain>();
  try {
    const chains = await getFacilitatorChains();
    for (const chain of chains) {
      map.set(chain.network, chain);
    }
  } catch (err) {
    console.warn('[Chain] Facilitator chain map unavailable:', err instanceof Error ? err.message : String(err));
  }
  return map;
}

export function resolveExplorerTxUrl(
  network: string | null,
  txHash: string | null,
  chains: Map<string, FacilitatorChain>,
): string | null {
  if (!network || !txHash) return null;
  const chain = chains.get(network);
  if (!chain?.explorer) return null;
  const query = chain.explorerQuery ? `?${chain.explorerQuery.replace(/^\?/, '')}` : '';
  return `${chain.explorer.replace(/\/+$/, '')}/tx/${txHash}${query}`;
}
