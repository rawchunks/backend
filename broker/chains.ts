import { fetchChains, type FacilitatorChain, type NetworkId } from '@compose-market/sdk/chains';

export type NetworkMode = 'testnet' | 'mainnet';

export const TESTNET_NETWORKS: readonly NetworkId[] = [
  'eip155:84532',
  'solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1',
  'eip155:42431',
];

export const MAINNET_NETWORKS: readonly NetworkId[] = [
  'eip155:8453',
];

const TESTNET_NETWORK_SET: ReadonlySet<string> = new Set(TESTNET_NETWORKS);
const MAINNET_NETWORK_SET: ReadonlySet<string> = new Set(MAINNET_NETWORKS);

export function getNetworkMode(): NetworkMode {
  const raw = process.env.NETWORK_MODE?.trim().toLowerCase();
  if (raw === 'testnet' || raw === 'mainnet') return raw;
  throw new Error("NETWORK_MODE must be explicitly set to 'testnet' or 'mainnet'");
}

export function getActiveNetworks(): readonly NetworkId[] {
  return getNetworkMode() === 'mainnet' ? MAINNET_NETWORKS : TESTNET_NETWORKS;
}

export function getActiveNetworkSet(): ReadonlySet<string> {
  return getNetworkMode() === 'mainnet' ? MAINNET_NETWORK_SET : TESTNET_NETWORK_SET;
}

export function getComposeApiUrl(): string {
  const url = process.env.COMPOSE_API_URL;
  if (!url) {
    throw new Error('COMPOSE_API_URL is required and must be configured');
  }
  return url.replace(/\/+$/, '');
}

export function getPlatformTreasury(network: string): string {
  if (!network || typeof network !== 'string') {
    throw new Error('Network ID is required to resolve platform treasury');
  }
  const isSolana = network.startsWith('solana:');
  const address = isSolana
    ? process.env.RAWCHUNKS_SOLANA_TREASURY_ADDRESS
    : (process.env.RAWCHUNKS_TREASURY_ADDRESS || process.env.PAY_TO_ADDRESS);
  if (!address) {
    throw new Error(`Platform treasury address not configured for network: ${network}`);
  }
  return address;
}

let facilitatorChainsCache: { baseUrl: string; expiresAt: number; chains: FacilitatorChain[] } | null = null;

export function getCachedChainAsset(network: string): string | undefined {
  return facilitatorChainsCache?.chains.find((chain) => chain.network === network)?.asset;
}

export async function getFacilitatorChains(forceRefresh = false): Promise<FacilitatorChain[]> {
  const baseUrl = getComposeApiUrl();
  const now = Date.now();
  if (
    !forceRefresh &&
    facilitatorChainsCache &&
    facilitatorChainsCache.baseUrl === baseUrl &&
    facilitatorChainsCache.expiresAt > now
  ) {
    const active = getActiveNetworkSet();
    return facilitatorChainsCache.chains.filter((chain) => active.has(chain.network));
  }
  const response = await fetchChains({ baseUrl, fetch: (input, init) => globalThis.fetch(input, init) });
  facilitatorChainsCache = { baseUrl, expiresAt: now + 5 * 60 * 1000, chains: response.chains };
  const active = getActiveNetworkSet();
  return response.chains.filter((chain) => active.has(chain.network));
}

export async function getFacilitatorChain(network: string): Promise<FacilitatorChain> {
  if (!getActiveNetworkSet().has(network)) {
    throw Object.assign(new Error(`Network is not active in current mode: ${network}`), { statusCode: 409 });
  }
  const chains = await getFacilitatorChains();
  const match = chains.find((chain) => chain.network === network);
  if (!match) {
    throw Object.assign(new Error(`Compose facilitator does not advertise network: ${network}`), { statusCode: 502 });
  }
  return match;
}
