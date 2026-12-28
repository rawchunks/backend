import Fastify, { type FastifyInstance } from 'fastify';
import { generateKeyPairSync, sign as cryptoSign } from 'node:crypto';
import { privateKeyToAccount } from 'viem/accounts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { verifyTelegramAuthData } from '../../oauth/providers.js';
import { attachTestSessionHook, tokenForAddress } from '../support/session.js';
const mocks = vi.hoisted(() => ({
  getWalletPair: vi.fn(), putWalletPair: vi.fn(), searchUsers: vi.fn(), getUserConsent: vi.fn(), putUserConsent: vi.fn(), checkUserConsent: vi.fn(),
  getSongById: vi.fn(), listSongsByCreator: vi.fn(), listAllSongs: vi.fn(), getFullSongProject: vi.fn(), updateSong: vi.fn(), deleteSong: vi.fn(), preserveLicensedRemixesBeforeDelete: vi.fn(), incrementSongPlay: vi.fn(),
  listStemsBySong: vi.fn(), listTakesBySong: vi.fn(), deleteTake: vi.fn(),
  getAlbumIdsBySongIds: vi.fn(),
  getMemberRole: vi.fn(),
  optionsFetch: vi.fn(),
  wipsStore: new Map<string, string>(),
  valkeyWips: {
    get: vi.fn(),
    mget: vi.fn(),
    set: vi.fn(),
    del: vi.fn(),
    expire: vi.fn(),
  },
  valkeyWipsReader: {
    get: vi.fn(),
    mget: vi.fn(),
  },
  valkeyCache: {
    get: vi.fn(),
    mget: vi.fn(),
    set: vi.fn(),
    del: vi.fn(),
  },
  subscribeCacheInvalidation: vi.fn(async () => async () => { }),
  publishCacheInvalidation: vi.fn(async () => { }),
}));
vi.mock('../../databases/users.js', async original => ({ ...await original<any>(), ...mocks }));
vi.mock('../../databases/dag.js', async original => ({ ...await original<any>(), getMemberRole: mocks.getMemberRole }));
vi.mock('../../databases/guard.js', async original => ({ ...await original<any>(), readTake: async () => ({ song: { id: 'song-1' } }) }));
vi.mock('../../databases/songs.js', async original => ({ ...await original<any>(), ...mocks }));
vi.mock('../../databases/market.js', async original => ({ ...await original<any>(), listAllSongs: mocks.listAllSongs }));
vi.mock('../../databases/social.js', async original => ({ ...await original<any>(), incrementSongPlay: mocks.incrementSongPlay }));
vi.mock('../../databases/albums.js', async original => ({ ...await original<any>(), getAlbumIdsBySongIds: mocks.getAlbumIdsBySongIds }));
vi.mock('../../databases/stems.js', () => mocks);
vi.mock('../../databases/takes.js', () => mocks);
vi.mock('../../generation/client.js', () => ({ client: { options: mocks.optionsFetch } }));
vi.mock('../../broker/valkey.js', async (original) => ({
  ...(await original<any>()),
  valkeyWips: mocks.valkeyWips,
  valkeyWipsReader: mocks.valkeyWipsReader,
  valkeyCache: mocks.valkeyCache,
  subscribeCacheInvalidation: mocks.subscribeCacheInvalidation,
  publishCacheInvalidation: mocks.publishCacheInvalidation,
}));
import { databaseRouter } from '../../databases/router.js';
import { optionsRouter } from '../../options/router.js';
import {
  deleteWipState,
  getCachedPeaks,
  getCachedPeaksBatch,
  getWipState,
  peaksCacheKey,
  setCachedPeaks,
  setWipState,
} from '../../broker/wip.js';
import { cacheMGet, l1Del, l1Set } from '../../databases/cache.js';
import { peekCachedRhythm, rhythmUrlCacheKey } from '../../editing/analysis.js';
const testEvmAccount = privateKeyToAccount('0x0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef');
const evm = testEvmAccount.address.toLowerCase();
const B58 = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz';
function toBase58(bytes: Uint8Array): string {
  let num = 0n;
  for (const b of bytes) num = (num << 8n) + BigInt(b);
  let out = '';
  while (num > 0n) { out = B58[Number(num % 58n)] + out; num /= 58n; }
  for (const b of bytes) { if (b === 0) out = '1' + out; else break; }
  return out || '1';
}
const svmKeys = generateKeyPairSync('ed25519');
const svm = toBase58(svmKeys.publicKey.export({ format: 'der', type: 'spki' }).subarray(-32));
const signSvm = (msg: string) => toBase58(cryptoSign(null, Buffer.from(msg, 'utf8'), svmKeys.privateKey));
const buildConsentMessage = (signer: string, timestamp = new Date().toISOString()) =>
  [
    '=== Rawchunks GENERATION DISCLAIMER & TERMS ===',
    'Policy Version: 1.0.0 (2026-09-22)',
    `Signer Address: ${signer}`,
    `Timestamp: ${timestamp}`,
    'I accept the Rawchunks generation terms.',
  ].join('\n');
let evmTermsMsg = '';
let evmTermsSig = '';
let app: FastifyInstance;
beforeEach(async () => {
  process.env.NETWORK_MODE = 'testnet';
  evmTermsMsg = buildConsentMessage(evm);
  evmTermsSig = await testEvmAccount.signMessage({ message: evmTermsMsg });
  for (const fn of Object.values(mocks)) {
    if (typeof (fn as any)?.mockReset === 'function') (fn as any).mockReset();
  }
  mocks.wipsStore.clear();
  for (const obj of [mocks.valkeyWips, mocks.valkeyWipsReader, mocks.valkeyCache]) {
    for (const fn of Object.values(obj)) fn.mockReset();
  }
  mocks.valkeyWips.get.mockImplementation(async (key: string) => mocks.wipsStore.get(key) ?? null);
  mocks.valkeyWips.mget.mockImplementation(async (...keys: string[]) => keys.map((k) => mocks.wipsStore.get(k) ?? null));
  mocks.valkeyWips.set.mockImplementation(async (key: string, val: string) => {
    mocks.wipsStore.set(key, val);
    return 'OK';
  });
  mocks.valkeyWips.del.mockImplementation(async (key: string) => (mocks.wipsStore.delete(key) ? 1 : 0));
  mocks.valkeyWips.expire.mockResolvedValue(1);
  mocks.valkeyWipsReader.get.mockImplementation(async (key: string) => mocks.wipsStore.get(key) ?? null);
  mocks.valkeyWipsReader.mget.mockImplementation(async (...keys: string[]) => keys.map((k) => mocks.wipsStore.get(k) ?? null));
  mocks.valkeyCache.get.mockResolvedValue(null);
  mocks.valkeyCache.mget.mockImplementation(async (...keys: string[]) => keys.map(() => null));
  mocks.valkeyCache.set.mockResolvedValue('OK');
  mocks.valkeyCache.del.mockResolvedValue(1);
  mocks.subscribeCacheInvalidation.mockResolvedValue(async () => { });
  mocks.publishCacheInvalidation.mockResolvedValue(undefined);
  mocks.optionsFetch.mockResolvedValue({
    models: [
      { name: 'acestep-v15-xl-turbo', supported_task_types: ['text2music', 'repaint', 'cover'] },
      { name: 'acestep-v15-xl-base', supported_task_types: ['text2music', 'repaint', 'lego', 'complete', 'cover'] },
    ],
    languages: ['en'],
    keys: ['C major'],
  });
  mocks.putWalletPair.mockResolvedValue({ evmAddress: evm, svmAddress: svm });
  mocks.getWalletPair.mockResolvedValue({ evmAddress: evm, svmAddress: svm });
  mocks.searchUsers.mockResolvedValue([]);
  mocks.getUserConsent.mockResolvedValue(null);
  mocks.putUserConsent.mockResolvedValue({ evmAddress: evm, signature: evmTermsSig });
  mocks.listSongsByCreator.mockResolvedValue([]); mocks.listAllSongs.mockResolvedValue([]);
  mocks.getSongById.mockImplementation(async id => ({ id, creator: evm, public: true }));
  mocks.getFullSongProject.mockResolvedValue({ song: { id: 'song-1' }, stems: [], takes: [] });
  mocks.updateSong.mockResolvedValue({ id: 'song-1' }); mocks.deleteSong.mockResolvedValue(true);
  mocks.incrementSongPlay.mockResolvedValue({ id: 'song-1', plays: 1, last_played_at: null });
  mocks.getAlbumIdsBySongIds.mockResolvedValue(new Map());
  mocks.getMemberRole.mockResolvedValue(null);
  mocks.listStemsBySong.mockResolvedValue([]); mocks.listTakesBySong.mockResolvedValue([]); mocks.deleteTake.mockResolvedValue(true);
  app = Fastify({ logger: false });
  app.addHook('onRequest', async request => { request.headers['x-session-user-address'] ??= evm; });
  attachTestSessionHook(app);
  await app.register(databaseRouter, { prefix: '/api' }); await app.ready();
});
afterEach(async () => app.close());

describe('wallet and consent HTTP routes', () => {
  it('registers a wallet pair or single wallet and strips undeclared fields', async () => {
    const response = await app.inject({ method: 'PUT', url: '/api/user', payload: { evmAddress: evm, svmAddress: svm, admin: true } });
    expect(response.statusCode).toBe(200); expect(mocks.putWalletPair).toHaveBeenCalledWith({ evmAddress: evm, svmAddress: svm });
    const evmOnly = await app.inject({ method: 'PUT', url: '/api/user', payload: { evmAddress: evm } });
    expect(evmOnly.statusCode).toBe(200); expect(mocks.putWalletPair).toHaveBeenCalledWith({ evmAddress: evm });
    const svmOnly = await app.inject({ method: 'PUT', url: '/api/user', headers: { 'x-session-user-address': svm }, payload: { svmAddress: svm } });
    expect(svmOnly.statusCode).toBe(200); expect(mocks.putWalletPair).toHaveBeenCalledWith({ svmAddress: svm });
  });
  it.each([{}, { evmAddress: '' }, { svmAddress: '' }, { evmAddress: '', svmAddress: svm }, { evmAddress: 1, svmAddress: svm }, null, []])('rejects malformed wallet-pair body %j before DB writes', async (payload) => {
    const response = await app.inject({ method: 'PUT', url: '/api/user', payload: payload as any });
    expect(response.statusCode).toBe(400); expect(mocks.putWalletPair).not.toHaveBeenCalled();
  });
  it('returns a server error for wallet-pair transport failure', async () => {
    mocks.putWalletPair.mockRejectedValueOnce(new Error('fixture unique conflict'));
    const response = await app.inject({ method: 'PUT', url: '/api/user', payload: { evmAddress: evm, svmAddress: svm } });
    expect(response.statusCode).toBe(500); expect(response.json().error).toBe('Failed to register wallet pair');
  });
  it('uses a wallet-pair write fallback message for errors without message', async () => {
    mocks.putWalletPair.mockRejectedValueOnce({});
    const response = await app.inject({ method: 'PUT', url: '/api/user', payload: { evmAddress: evm, svmAddress: svm } });
    expect(response.json()).toEqual({ error: 'Failed to register wallet pair' });
  });
  it('looks up URL-decoded wallet addresses', async () => {
    const response = await app.inject(`/api/user/${encodeURIComponent(svm)}`);
    expect(response.statusCode).toBe(200); expect(mocks.getWalletPair).toHaveBeenCalledWith(svm);
  });
  it('returns 404 for missing pair', async () => {
    mocks.getWalletPair.mockResolvedValueOnce(null);
    expect((await app.inject(`/api/user/${evm}`)).statusCode).toBe(404);
  });
  it('returns 400 for lookup validation/transport failure', async () => {
    mocks.getWalletPair.mockRejectedValueOnce(new Error('fixture invalid address'));
    expect((await app.inject('/api/user/bad')).statusCode).toBe(400);
  });
  it('uses lookup fallback message for errors without message', async () => {
    mocks.getWalletPair.mockRejectedValueOnce({});
    expect((await app.inject(`/api/user/${evm}`)).json()).toEqual({ error: 'Failed to lookup wallet pair' });
  });
  it('returns consent status and nullable chain addresses', async () => {
    const response = await app.inject(`/api/user/consent/${evm}`);
    expect(response.statusCode).toBe(200);
    expect(response.json()).toEqual({ consented: false, evmAddress: null, svmAddress: null, record: null });
  });
  it('returns an existing consent record', async () => {
    mocks.getUserConsent.mockResolvedValueOnce({ evmAddress: evm, svmAddress: svm, signature: 'fixture' });
    const response = await app.inject(`/api/user/consent/${evm}?version=1.0.0&type=generation`);
    expect(response.json()).toMatchObject({ consented: true, evmAddress: evm, svmAddress: svm });
    expect(mocks.getUserConsent).toHaveBeenCalledWith({ address: evm, policyVersion: '1.0.0', disclaimerType: 'generation' });
  });
  it('returns 500 if consent checker itself throws', async () => {
    mocks.getUserConsent.mockRejectedValueOnce(new Error('fixture unavailable'));
    expect((await app.inject(`/api/user/consent/${evm}`)).statusCode).toBe(500);
  });
  it('uses consent-check fallback message for errors without message', async () => {
    mocks.getUserConsent.mockRejectedValueOnce({});
    expect((await app.inject(`/api/user/consent/${evm}`)).json()).toEqual({ error: 'Failed to check consent' });
  });
  it.each(['POST', 'PUT'] as const)('records consent through %s with defaults and recognized optional fields', async (method) => {
    const response = await app.inject({ method, url: '/api/user/consent', payload: { evmAddress: evm, svmAddress: svm, signature: evmTermsSig, message: evmTermsMsg, metadata: { nonce: 'fixture' }, disclaimerType: 'generation', ignored: true } });
    expect(response.statusCode).toBe(200);
    expect(mocks.putUserConsent).toHaveBeenCalledWith({ address: evm, evmAddress: evm, svmAddress: svm, counterpartVerified: true, signature: evmTermsSig, message: evmTermsMsg, metadata: { nonce: 'fixture' }, disclaimerType: 'generation', policyVersion: '1.0.0', chainId: undefined });
  });
  it.each([{ address: evm }, { evmAddress: evm }, { svmAddress: svm }])('chooses the supported consent address alias %j', async (address) => {
    const targetAddr = address.address ?? address.evmAddress ?? address.svmAddress!;
    const msg = targetAddr === svm ? buildConsentMessage(svm) : evmTermsMsg;
    const sig = targetAddr === svm ? signSvm(msg) : evmTermsSig;
    const response = await app.inject({ method: 'POST', url: '/api/user/consent', headers: { 'x-session-user-address': targetAddr }, payload: { ...address, signature: sig, message: msg } });
    expect(response.statusCode).toBe(200);
    expect(mocks.putUserConsent.mock.calls[0][0].address).toBe(targetAddr);
  });
  it('prefers explicit address when multiple aliases are supplied', async () => {
    const svmMsg = buildConsentMessage(svm);
    await app.inject({ method: 'POST', url: '/api/user/consent', headers: { 'x-session-user-address': svm }, payload: { address: svm, evmAddress: evm, signature: signSvm(svmMsg), message: svmMsg } });
    expect(mocks.putUserConsent.mock.calls[0][0].address).toBe(svm);
  });
  it('rejects forged consent signatures for external wallets', async () => {
    const response = await app.inject({ method: 'POST', url: '/api/user/consent', payload: { address: evm, signature: `0x${'11'.repeat(65)}`, message: evmTermsMsg } });
    expect(response.statusCode).toBe(401);
    expect(mocks.putUserConsent).not.toHaveBeenCalled();
  });
  it('blocks an external Solana wallet from grafting onto an unlinked external EVM account', async () => {
    mocks.getWalletPair.mockResolvedValueOnce({ evmAddress: evm, svmAddress: '' });
    const response = await app.inject({
      method: 'PUT',
      url: '/api/user',
      headers: { 'x-session-user-address': svm, 'x-session-token': tokenForAddress(svm) },
      payload: { evmAddress: evm, svmAddress: svm },
    });
    expect(response.statusCode).toBe(403);
    expect(mocks.putWalletPair).not.toHaveBeenCalled();
  });
  it('rejects expired Telegram OAuth auth_date replays', () => {
    expect(() => verifyTelegramAuthData({ id: '42', auth_date: Math.floor(Date.now() / 1000) - 3600, hash: 'deadbeef' }, 'bot-token')).toThrow(/Expired or invalid Telegram/);
  });
  it.each([{}, { signature: 'fixture' }, { address: evm, signature: '' }, { address: evm, signature: 1 }, { address: evm, signature: 'fixture', metadata: [] }, { address: '', signature: 'fixture' }])('rejects malformed consent body %j before write', async (payload) => {
    expect((await app.inject({ method: 'POST', url: '/api/user/consent', payload })).statusCode).toBe(400);
    expect(mocks.putUserConsent).not.toHaveBeenCalled();
  });
  it('returns 500 for consent transport errors', async () => {
    mocks.putUserConsent.mockRejectedValueOnce(new Error('fixture wallet not paired'));
    expect((await app.inject({ method: 'PUT', url: '/api/user/consent', payload: { address: evm, signature: evmTermsSig, message: evmTermsMsg } })).statusCode).toBe(500);
  });
  it('uses consent-write fallback message for errors without message', async () => {
    mocks.putUserConsent.mockRejectedValueOnce({});
    const response = await app.inject({ method: 'POST', url: '/api/user/consent', payload: { address: evm, signature: evmTermsSig, message: evmTermsMsg } });
    expect(response.json()).toEqual({ error: 'Failed to record consent' });
  });
  it('rejects malformed JSON in Fastify before route execution', async () => {
    const response = await app.inject({ method: 'POST', url: '/api/user/consent', headers: { 'content-type': 'application/json' }, payload: '{"address":' });
    expect(response.statusCode).toBe(400); expect(mocks.putUserConsent).not.toHaveBeenCalled();
  });
});

describe('song/project/take HTTP route coverage', () => {
  it('lists default songs when creator is absent', async () => {
    expect((await app.inject('/api/songs')).json()).toEqual([]);
    expect(mocks.listAllSongs).toHaveBeenCalledWith(); expect(mocks.listSongsByCreator).not.toHaveBeenCalled();
  });
  it('passes creator filter without altering case', async () => {
    await app.inject({ url: `/api/songs?creator=${svm}`, headers: { 'x-session-user-address': svm } });
    expect(mocks.listSongsByCreator).toHaveBeenCalledWith(svm); expect(mocks.listAllSongs).not.toHaveBeenCalled();
  });
  it('treats empty creator query as the default listing', async () => {
    await app.inject('/api/songs?creator='); expect(mocks.listAllSongs).toHaveBeenCalledOnce();
  });
  it('honors pagination on creator catalogs without adding an implicit bound', async () => {
    await app.inject({ url: `/api/songs?creator=${svm}&limit=5&offset=10`, headers: { 'x-session-user-address': svm } });
    expect(mocks.listSongsByCreator).toHaveBeenCalledWith(svm, 5, 10);
  });
  it.each(['limit=-1', 'limit=0', 'limit=1.5', 'limit=Infinity', 'offset=-1', 'limit=5&limit=6', 'offset=1.5'])('rejects malformed pagination %s before listing', async query => {
    expect((await app.inject(`/api/songs?${query}`)).statusCode).toBe(400);
    expect(mocks.listAllSongs).not.toHaveBeenCalled();
  });
  it.each(['/api/songs/song-1', '/api/songs/song-1/takes/take-2', '/api/takes/take-2'])('reports an absent deleted row at %s', async url => {
    mocks.deleteSong.mockResolvedValue(false); mocks.deleteTake.mockResolvedValue(false);
    expect((await app.inject({ method: 'DELETE', url })).statusCode).toBe(404);
  });
  it('gets a project including child stems and takes', async () => {
    expect((await app.inject('/api/songs/song-1')).json()).toEqual({ song: { id: 'song-1', album_ids: [] }, stems: [], takes: [] });
    expect(mocks.getFullSongProject).toHaveBeenCalledWith('song-1');
  });
  it('returns 404 for a missing song project', async () => {
    mocks.getFullSongProject.mockResolvedValueOnce({ song: null, stems: [], takes: [] });
    expect((await app.inject('/api/songs/missing')).statusCode).toBe(404);
  });
  it.each([['/api/songs/song-1/stems', 'listStemsBySong'], ['/api/songs/song-1/takes', 'listTakesBySong']] as const)('lists children at %s', async (url, fn) => {
    expect((await app.inject(url)).json()).toEqual([]); expect(mocks[fn]).toHaveBeenCalledWith('song-1');
  });
  it('patches the requested song with the current raw body', async () => {
    const changes = { title: 'Updated', tags: ['fixture'] };
    expect((await app.inject({ method: 'PATCH', url: '/api/songs/song-1', payload: changes })).statusCode).toBe(200);
    expect(mocks.updateSong).toHaveBeenCalledWith('song-1', changes);
  });
  it.each([{ album_id: 'alb-1' }, { album_id: null }])('rejects deprecated album_id %j on PATCH /api/songs/:id', async (payload) => {
    const response = await app.inject({ method: 'PATCH', url: '/api/songs/song-1', payload });
    expect(response.statusCode).toBe(400);
    expect(mocks.updateSong).not.toHaveBeenCalled();
  });
  it.each(['profile', 'profile-songs', 'dashboard', 'dashboard-albums', 'DASHBOARD'])('skips play increment for private workspace playback context %s', async (context) => {
    const response = await app.inject({ method: 'POST', url: '/api/songs/song-1/play', headers: { 'x-playback-context': context } });
    expect(response.statusCode).toBe(200);
    expect(response.json()).toMatchObject({ id: 'song-1', skipped: true });
    expect(mocks.incrementSongPlay).not.toHaveBeenCalled();
  });
  it('returns 404 when patch returns no matching song', async () => {
    mocks.updateSong.mockResolvedValueOnce(null);
    expect((await app.inject({ method: 'PATCH', url: '/api/songs/missing', payload: { title: 'x' } })).statusCode).toBe(404);
  });
  it.each([
    ['/api/songs/song-1', 'deleteSong', 'song-1'],
    ['/api/songs/song-1/takes/take-2', 'deleteTake', 'take-2'],
    ['/api/takes/take-2', 'deleteTake', 'take-2'],
  ] as const)('deletes through %s and returns its ID', async (url, fn, id) => {
    const response = await app.inject({ method: 'DELETE', url });
    expect(response.json()).toEqual({ success: true, id }); expect(mocks[fn]).toHaveBeenCalledWith(...(fn === 'deleteTake' ? [id, 'song-1'] : [id]));
  });
  it.each([
    ['GET', '/api/songs', 'listAllSongs', undefined],
    ['GET', `/api/songs?creator=${evm}`, 'listSongsByCreator', undefined],
    ['GET', '/api/songs/song-1', 'getFullSongProject', undefined],
    ['GET', '/api/songs/song-1/stems', 'listStemsBySong', undefined],
    ['GET', '/api/songs/song-1/takes', 'listTakesBySong', undefined],
    ['PATCH', '/api/songs/song-1', 'updateSong', { title: 'fixture' }],
    ['DELETE', '/api/songs/song-1', 'deleteSong', undefined],
    ['DELETE', '/api/songs/song-1/takes/take-2', 'deleteTake', undefined],
    ['DELETE', '/api/takes/take-2', 'deleteTake', undefined],
  ] as const)('maps service error for %s %s to 500', async (method, url, fn, payload) => {
    mocks[fn].mockRejectedValueOnce(new Error('fixture internal transport'));
    const response = await app.inject({ method, url, payload });
    expect(response.statusCode).toBe(500); expect(response.json().error).toMatch(/^Failed to /); expect(response.body).not.toContain('fixture internal transport');
  });
  it('handles simultaneous distinct child/list requests without sharing route parameters', async () => {
    const ids = Array.from({ length: 64 }, (_, i) => `song-${i}`);
    const responses = await Promise.all(ids.map((id) => app.inject(`/api/songs/${id}/takes`)));
    expect(responses.every((response) => response.statusCode === 200)).toBe(true);
    expect(mocks.listTakesBySong.mock.calls.map(([id]) => id).sort()).toEqual(ids.sort());
  });
  it('allows invited room collaborators to open private songs while keeping owner-only mutations locked', async () => {
    const editor = `0x${'1'.repeat(40)}`;
    const viewer = `0x${'2'.repeat(40)}`;
    const outsider = `0x${'3'.repeat(40)}`;
    mocks.getSongById.mockResolvedValue({ id: 'priv-1', creator: evm, public: false });
    mocks.getFullSongProject.mockResolvedValue({
      song: { id: 'priv-1', creator: evm, public: false },
      stems: [],
      takes: [],
    });
    mocks.getMemberRole.mockImplementation(async (songId: string, addr: string) => {
      if (songId !== 'priv-1') return null;
      if (addr.toLowerCase() === editor) return 'editor';
      if (addr.toLowerCase() === viewer) return 'viewer';
      return null;
    });

    const editorHeaders = { 'x-session-user-address': editor, authorization: `Bearer ${tokenForAddress(editor)}` };
    const viewerHeaders = { 'x-session-user-address': viewer, authorization: `Bearer ${tokenForAddress(viewer)}` };
    const outsiderHeaders = { 'x-session-user-address': outsider, authorization: `Bearer ${tokenForAddress(outsider)}` };

    // Invited editor & viewer can read private song + stems + takes
    expect((await app.inject({ method: 'GET', url: '/api/songs/priv-1', headers: editorHeaders })).statusCode).toBe(200);
    expect((await app.inject({ method: 'GET', url: '/api/songs/priv-1/stems', headers: editorHeaders })).statusCode).toBe(200);
    expect((await app.inject({ method: 'GET', url: '/api/songs/priv-1/takes', headers: editorHeaders })).statusCode).toBe(200);
    expect((await app.inject({ method: 'GET', url: '/api/songs/priv-1', headers: viewerHeaders })).statusCode).toBe(200);

    // Outsider stays blocked with 403
    expect((await app.inject({ method: 'GET', url: '/api/songs/priv-1', headers: outsiderHeaders })).statusCode).toBe(403);

    // Owner-only mutations remain strictly blocked for invited editors
    expect((await app.inject({ method: 'PATCH', url: '/api/songs/priv-1', headers: editorHeaders, payload: { title: 'Hijack' } })).statusCode).toBe(403);
    expect((await app.inject({ method: 'DELETE', url: '/api/songs/priv-1', headers: editorHeaders })).statusCode).toBe(403);
  });

  it('serves instant ranked user search previews at GET /api/users?q=...&limit=5', async () => {
    mocks.searchUsers.mockResolvedValueOnce([
      { evmAddress: evm, svmAddress: svm, nickname: 'malysh', avatar: 'https://cdn.rawchunks.space/malysh.png' },
    ]);
    const response = await app.inject('/api/users?q=mal&limit=5');
    expect(response.statusCode).toBe(200);
    expect(mocks.searchUsers).toHaveBeenCalledWith('mal', 5);
    expect(response.json()).toEqual([
      { evmAddress: evm, svmAddress: svm, nickname: 'malysh', avatar: 'https://cdn.rawchunks.space/malysh.png' },
    ]);
  });

  it('sets public Cache-Control on non-owner GET /api/songs/:id and passes prefetchedSong to guard on private reads', async () => {
    const other = `0x${'4'.repeat(40)}`;
    const nonOwnerHeaders = {
      'x-session-user-address': other,
      authorization: `Bearer ${tokenForAddress(other)}`,
    };
    mocks.getSongById.mockResolvedValue({ id: 'pub-1', creator: evm, public: true });
    mocks.getFullSongProject.mockResolvedValue({
      song: { id: 'pub-1', creator: evm, public: true },
      stems: [],
      takes: [],
    });

    const publicRes = await app.inject({ method: 'GET', url: '/api/songs/pub-1', headers: nonOwnerHeaders });
    expect(publicRes.statusCode).toBe(200);
    expect(publicRes.headers['cache-control']).toBe('public, max-age=30, stale-while-revalidate=120');

    // Owner read stays private, no-store
    const ownerRes = await app.inject({ method: 'GET', url: '/api/songs/pub-1' });
    expect(ownerRes.statusCode).toBe(200);
    expect(ownerRes.headers['cache-control']).toBe('private, no-store');

    // Private read reuses prefetchedSong inside readSong (only 1 getSongById call!)
    mocks.getSongById.mockClear();
    mocks.getSongById.mockResolvedValue({ id: 'priv-prefetched', creator: evm, public: false });
    mocks.getFullSongProject.mockResolvedValue({
      song: { id: 'priv-prefetched', creator: evm, public: false },
      stems: [],
      takes: [],
    });
    const privRes = await app.inject({ method: 'GET', url: '/api/songs/priv-prefetched' });
    expect(privRes.statusCode).toBe(200);
    expect(privRes.headers['cache-control']).toBe('private, no-store');
    expect(mocks.getSongById).toHaveBeenCalledTimes(1);
  });

  it('serves GET /api/options with public cache headers', async () => {
    const optApp = Fastify({ logger: false });
    await optApp.register(optionsRouter, { prefix: '/api' });
    await optApp.ready();
    try {
      const res = await optApp.inject('/api/options');
      expect(res.statusCode).toBe(200);
      expect(res.headers['cache-control']).toBe('public, max-age=60, stale-while-revalidate=300');
    } finally {
      await optApp.close();
    }
  });

  it('persists full SongWipState under branch-scoped keys and reads normalized peaks via valkeyWipsReader', async () => {
    const saved = await setWipState(
      'song-wip-1',
      {
        bpm: 128,
        sectionEdits: [{ id: 'sec-1', start: 0, end: 8, gain: 1.2 }],
        originals: [{ start: 0, end: 8 }],
        masterEq: { enabled: true, linearPhase: false, bands: [] },
        matchTargetLufs: -12,
        automationLanes: [{ trackId: 'master', param: 'volume', points: [] }],
        modRoutes: [{ source: 'lfo1', target: 'cutoff', amount: 0.4 }],
        synthTracks: [{ id: 'synth-1', type: 'pianoroll' }],
        trackEdits: { master: { trackId: 'master', volume: 0.9, pan: 0 } },
      },
      'br-remix',
    );
    expect(saved.branchId).toBe('br-remix');
    expect(mocks.wipsStore.has('wip:song-wip-1:br-remix')).toBe(true);
    expect(await getWipState('song-wip-1')).toBeNull(); // default 'main' branch isolated

    const loaded = await getWipState('song-wip-1', 'br-remix');
    expect(mocks.valkeyWips.get).toHaveBeenCalledWith('wip:song-wip-1:br-remix');
    expect(loaded).toMatchObject({
      songId: 'song-wip-1',
      branchId: 'br-remix',
      bpm: 128,
      matchTargetLufs: -12,
      sectionEdits: [{ id: 'sec-1', start: 0, end: 8, gain: 1.2 }],
      masterEq: { enabled: true, linearPhase: false, bands: [] },
      automationLanes: [{ trackId: 'master', param: 'volume', points: [] }],
      modRoutes: [{ source: 'lfo1', target: 'cutoff', amount: 0.4 }],
    });

    expect(await deleteWipState('song-wip-1', 'br-remix')).toBe(true);
    expect(await getWipState('song-wip-1', 'br-remix')).toBeNull();

    // Peaks normalize to single key peaks:${url}|${bins ?? 512} via valkeyWipsReader
    const peaksA = { mins: [-0.5, -0.2], maxs: [0.5, 0.2], duration: 12.5 };
    const peaksB = { mins: [-0.8], maxs: [0.8], duration: 8.0 };
    await setCachedPeaks('https://cdn.rawchunks.space/a.wav', peaksA);
    await setCachedPeaks('https://cdn.rawchunks.space/b.wav', peaksB, 256);
    expect(mocks.wipsStore.has('peaks:https://cdn.rawchunks.space/a.wav|512')).toBe(true);
    expect(mocks.wipsStore.has('peaks:https://cdn.rawchunks.space/b.wav|256')).toBe(true);

    expect(await getCachedPeaks('https://cdn.rawchunks.space/a.wav')).toEqual(peaksA);
    expect(mocks.valkeyWipsReader.get).toHaveBeenCalledWith('peaks:https://cdn.rawchunks.space/a.wav|512');

    const batch = await getCachedPeaksBatch([
      { url: 'https://cdn.rawchunks.space/a.wav' },
      { url: 'https://cdn.rawchunks.space/b.wav', bins: 256 },
    ]);
    expect(mocks.valkeyWipsReader.mget).toHaveBeenCalledWith(
      'peaks:https://cdn.rawchunks.space/a.wav|512',
      'peaks:https://cdn.rawchunks.space/b.wav|256',
    );
    expect(batch.get(peaksCacheKey('https://cdn.rawchunks.space/a.wav', 512))).toEqual(peaksA);
    expect(batch.get(peaksCacheKey('https://cdn.rawchunks.space/b.wav', 256))).toEqual(peaksB);
  });

  it('subscribes to cross-pod eviction in cacheMGet and scopes peekCachedRhythm by url, bpm, and meter', async () => {
    const prevFlag = process.env.TEST_CACHE_ENABLED;
    process.env.TEST_CACHE_ENABLED = 'true';
    const key1 = rhythmUrlCacheKey('https://cdn.rawchunks.space/s.wav', { bpm: 120, meter: '3/4' });
    const key2 = rhythmUrlCacheKey('https://cdn.rawchunks.space/s.wav', { bpm: 120, meter: 3 });
    const key3 = rhythmUrlCacheKey('https://cdn.rawchunks.space/s.wav', { bpm: 140, meter: '4/4' });
    expect(key1).toBe(key2);
    expect(key1).not.toBe(key3);

    try {
      mocks.valkeyCache.mget.mockResolvedValueOnce([JSON.stringify({ ok: true })]);
      const res = await cacheMGet<{ ok: boolean }>(['mget-test-key'], 10_000);
      expect(res.get('mget-test-key')).toEqual({ ok: true });
      expect(mocks.subscribeCacheInvalidation).toHaveBeenCalled();

      const rhythmSample = { bpm: 120, pulseBpm: 120, meter: 3, durationSec: 30, beats: [], bars: [], hits: [], segments: [] };
      l1Set(key1, rhythmSample, 10_000);
      expect(await peekCachedRhythm('https://cdn.rawchunks.space/s.wav', { bpm: 120, meter: '3/4' })).toEqual(rhythmSample);
      expect(await peekCachedRhythm('https://cdn.rawchunks.space/s.wav', { bpm: 140, meter: '4/4' })).toBeNull();
    } finally {
      l1Del('mget-test-key', key1);
      if (prevFlag === undefined) delete process.env.TEST_CACHE_ENABLED;
      else process.env.TEST_CACHE_ENABLED = prevFlag;
    }
  });

  it('rewrites in-flight stem, take, and song R2 URLs in GET /api/songs/:id and /stems so loadSongData never clobbers proxy URLs with 404s', async () => {
    const { getR2Url } = await import('../../storage/bucket.js');
    const prevApiBase = process.env.API_BASE_URL;
    const prevValkeyUri = process.env.VALKEY_WIPS_SERVICE_URI;
    process.env.API_BASE_URL = 'https://api.test';
    process.env.VALKEY_WIPS_SERVICE_URI = 'redis://valkey.test:6379';

    const identity = 'a'.repeat(64);
    const songUrl = getR2Url('songs', `generated/${identity}/0.wav`);
    const stemUrl = getR2Url('versions', 'stems/other-3.wav');
    const readyStemUrl = getR2Url('versions', 'stems/vocals-0.wav');
    const takeUrl = getR2Url('versions', 'edits/take-1.wav');

    mocks.wipsStore.set(`r2:uploading:${songUrl}`, '1');
    mocks.wipsStore.set(`r2:uploading:${stemUrl}`, '1');
    mocks.wipsStore.set(`r2:uploading:${takeUrl}`, '1');

    mocks.getSongById.mockResolvedValueOnce({ id: 'song-inflight', creator: evm, public: true, url: songUrl });
    mocks.getFullSongProject.mockResolvedValueOnce({
      song: { id: 'song-inflight', creator: evm, public: true, url: songUrl },
      stems: [
        { id: 'stem-vocals', name: 'vocals', url: readyStemUrl },
        { id: 'stem-other', name: 'other', url: stemUrl },
      ],
      takes: [{ id: 'take-1', url: takeUrl }],
    });
    mocks.listStemsBySong.mockResolvedValueOnce([
      { id: 'stem-vocals', name: 'vocals', url: readyStemUrl },
      { id: 'stem-other', name: 'other', url: stemUrl },
    ]);

    try {
      const res = await app.inject({ method: 'GET', url: '/api/songs/song-inflight' });
      expect(res.statusCode).toBe(200);
      const body = res.json();
      expect(body.song.url).toBe(`https://api.test/api/generation/audio/${identity}/0.wav`);
      expect(body.stems[0].url).toBe(readyStemUrl);
      expect(body.stems[1].url).toBe('https://api.test/api/editing/audio/stems/other-3.wav');
      expect(body.takes[0].url).toBe('https://api.test/api/editing/audio/edits/take-1.wav');

      const stemsRes = await app.inject({ method: 'GET', url: '/api/songs/song-inflight/stems' });
      expect(stemsRes.statusCode).toBe(200);
      const stemsBody = stemsRes.json();
      expect(stemsBody[0].url).toBe(readyStemUrl);
      expect(stemsBody[1].url).toBe('https://api.test/api/editing/audio/stems/other-3.wav');

      // In-flight versions master URL (post-merge) is NOT rewritten to /api/editing/audio/* so <audio crossOrigin="anonymous">
      // receives a presigned R2 URL instead of 401, while stems/takes keep /api/editing/audio/* for authenticated DAW fetches.
      const mergedMasterUrl = getR2Url('versions', 'edits/merged-master.wav');
      mocks.wipsStore.set(`r2:uploading:${mergedMasterUrl}`, '1');
      mocks.getSongById.mockResolvedValueOnce({ id: 'song-merged', creator: evm, public: true, url: mergedMasterUrl });
      mocks.getFullSongProject.mockResolvedValueOnce({
        song: { id: 'song-merged', creator: evm, public: true, url: mergedMasterUrl },
        stems: [{ id: 'stem-other', name: 'other', url: stemUrl }],
        takes: [{ id: 'take-1', url: takeUrl }],
      });
      const mergedRes = await app.inject({ method: 'GET', url: '/api/songs/song-merged' });
      expect(mergedRes.statusCode).toBe(200);
      const mergedBody = mergedRes.json();
      expect(mergedBody.song.url).toBe(mergedMasterUrl);
      expect(mergedBody.stems[0].url).toBe('https://api.test/api/editing/audio/stems/other-3.wav');
      expect(mergedBody.takes[0].url).toBe('https://api.test/api/editing/audio/edits/take-1.wav');
    } finally {
      if (prevApiBase === undefined) delete process.env.API_BASE_URL;
      else process.env.API_BASE_URL = prevApiBase;
      if (prevValkeyUri === undefined) delete process.env.VALKEY_WIPS_SERVICE_URI;
      else process.env.VALKEY_WIPS_SERVICE_URI = prevValkeyUri;
    }
  });

  it('promotes private versions R2 URLs to public songs CDN with collision-proof keyHash12 when publishing and skips non-private or unpublished songs', async () => {
    const { createHash } = await import('node:crypto');
    const actualSongs = await vi.importActual<typeof import('../../databases/songs.js')>('../../databases/songs.js');
    const { getR2Url } = await import('../../storage/bucket.js');
    const privateUrl = getR2Url('versions', 'edits/take-merge-abc.wav');
    const publicCdnUrl = getR2Url('songs', 'generated/abc/0.wav');
    const expectedHash = createHash('sha256').update('versions:edits/take-merge-abc.wav').digest('hex').slice(0, 12);
    const expectedKey = `published/sng-1/${expectedHash}-take-merge-abc.wav`;
    const expectedUrl = `https://cdn.rawchunks.space/${expectedKey}`;

    const hasObject = vi.fn().mockResolvedValue(false);
    const getObject = vi.fn().mockResolvedValue({ buffer: Buffer.from('RIFFdata'), contentType: 'audio/wav' });
    const putObject = vi.fn().mockImplementation(async (bucket: any, key: string) => getR2Url(bucket, key));

    // Unpublished drafts remain untouched
    expect(await actualSongs.promotePrivateSongUrlIfPublic('sng-1', privateUrl, false, { hasObject, getObject, putObject })).toBeNull();
    expect(hasObject).not.toHaveBeenCalled();

    // Already-public CDN URLs remain untouched
    expect(await actualSongs.promotePrivateSongUrlIfPublic('sng-1', publicCdnUrl, true, { hasObject, getObject, putObject })).toBeNull();
    expect(hasObject).not.toHaveBeenCalled();

    // Publishing a private versions master copies it once into public `songs` CDN with keyHash12 prefix
    const promoted = await actualSongs.promotePrivateSongUrlIfPublic('sng-1', privateUrl, true, { hasObject, getObject, putObject });
    expect(promoted).toBe(expectedUrl);
    expect(getObject).toHaveBeenCalledWith('versions', 'edits/take-merge-abc.wav');
    expect(putObject).toHaveBeenCalledWith(
      'songs',
      expectedKey,
      expect.any(Buffer),
      'audio/wav',
      'public, max-age=31536000, immutable',
    );

    // Distinct private paths sharing the same basename (`1.wav`) produce distinct collision-proof keys
    const promotedA = await actualSongs.promotePrivateSongUrlIfPublic(
      'sng-1',
      getR2Url('versions', 'edits/run-a/1.wav'),
      true,
      { hasObject, getObject, putObject },
    );
    const promotedB = await actualSongs.promotePrivateSongUrlIfPublic(
      'sng-1',
      getR2Url('versions', 'edits/run-b/1.wav'),
      true,
      { hasObject, getObject, putObject },
    );
    expect(promotedA).toMatch(/^https:\/\/cdn\.rawchunks\.space\/published\/sng-1\/[0-9a-f]{12}-1\.wav$/);
    expect(promotedB).toMatch(/^https:\/\/cdn\.rawchunks\.space\/published\/sng-1\/[0-9a-f]{12}-1\.wav$/);
    expect(promotedA).not.toBe(promotedB);

    // Idempotent second call when destination already exists skips re-download/re-upload
    hasObject.mockResolvedValueOnce(true);
    getObject.mockClear();
    putObject.mockClear();
    const promotedCached = await actualSongs.promotePrivateSongUrlIfPublic('sng-1', privateUrl, true, { hasObject, getObject, putObject });
    expect(promotedCached).toBe(expectedUrl);
    expect(getObject).not.toHaveBeenCalled();
    expect(putObject).not.toHaveBeenCalled();
  });
});
