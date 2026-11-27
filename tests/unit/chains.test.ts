import { afterEach, describe, expect, it, vi } from 'vitest';
import { getChainByNetwork, getChains, getEvmChainObject, getNetworkRpcUrl, setChainRegistry } from '../../../app/src/lib/chains';
import type { FacilitatorChain } from '@compose-market/sdk/chains';

afterEach(() => { vi.unstubAllEnvs(); vi.resetModules(); });

describe('chain registry', () => {
  it('registers an EVM chain absent from the installed wallet presets', () => {
    const chain: FacilitatorChain = {
      network: 'eip155:42431', namespace: 'eip155', name: 'Tempo Moderato',
      rpcUrl: 'https://rpc.fixture.invalid', explorer: 'https://explorer.fixture.invalid',
      isTestnet: true, asset: 'OUSD', assetAddress: `0x${'1'.repeat(40)}`, decimals: 6, schemes: ['exact'],
    };
    setChainRegistry([chain]);
    expect(getEvmChainObject(chain.network as 'eip155:42431')).toMatchObject({ id: 42431, name: chain.name, rpc: chain.rpcUrl, testnet: true });
    expect(getNetworkRpcUrl(chain.network)).toBe(chain.rpcUrl);
  });

  it('uses the selected Solana registry entry without an EVM preset', () => {
    const chain: FacilitatorChain = {
      network: 'solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1', namespace: 'solana', name: 'Solana Devnet',
      rpcUrl: 'https://solana.fixture.invalid', explorer: 'https://explorer.fixture.invalid', explorerQuery: 'cluster=devnet',
      isTestnet: true, asset: 'USDC', assetAddress: '4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU', decimals: 6, schemes: ['exact'],
    };
    setChainRegistry([chain]);
    expect(getChainByNetwork(chain.network)?.namespace).toBe('solana');
    expect(getChains()).toHaveLength(1);
    expect(getNetworkRpcUrl(chain.network)).toBe(chain.rpcUrl);
  });

  it('rejects empty registry and unavailable RPC instead of inventing a network', () => {
    expect(() => setChainRegistry([])).toThrow('no supported networks');
    expect(() => getNetworkRpcUrl('solana:unconfigured')).toThrow('RPC URL not configured');
  });

  it('aggregates CAIP-2 networkIds into isTestnet and isMainnet via SDK/facilitator and respects NETWORK_MODE', async () => {
    const chains = await import('../../../app/src/lib/chains');
    expect(chains.TESTNET_NETWORKS).toEqual([
      'eip155:84532',
      'solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1',
      'eip155:42431',
    ]);
    expect(chains.MAINNET_NETWORKS).toEqual([
      'eip155:8453',
    ]);
    expect(chains.isTestnet('eip155:84532')).toBe(true);
    expect(chains.isTestnet('solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1')).toBe(true);
    expect(chains.isTestnet('eip155:42431')).toBe(true);
    expect(chains.isTestnet('eip155:8453')).toBe(false);
    expect(chains.isMainnet('eip155:8453')).toBe(true);
    expect(chains.isMainnet('solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp')).toBe(true);
    expect(chains.isMainnet('eip155:84532')).toBe(false);

    vi.stubEnv('NETWORK_MODE', 'mainnet');
    expect(chains.getNetworkMode()).toBe('mainnet');
    expect(chains.isMainnet()).toBe(true);
    expect(chains.isTestnet()).toBe(false);

    vi.stubEnv('NETWORK_MODE', 'testnet');
    expect(chains.getNetworkMode()).toBe('testnet');
    expect(chains.isTestnet()).toBe(true);
    expect(chains.isMainnet()).toBe(false);
  });
});
