import Fastify, { type FastifyInstance } from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
const scope = vi.hoisted(() => ({ readTake: vi.fn() }));
const mocks = vi.hoisted(() => ({
  getWalletPair: vi.fn(), putWalletPair: vi.fn(), getUserConsent: vi.fn(), putUserConsent: vi.fn(), checkUserConsent: vi.fn(), getUserGuides: vi.fn(),
  getSongById: vi.fn(), createSong: vi.fn(), copySong: vi.fn(), listSongsByCreator: vi.fn(), listAllSongs: vi.fn(), getFullSongProject: vi.fn(), updateSong: vi.fn(), deleteSong: vi.fn(),
  listStemsBySong: vi.fn(), listTakesBySong: vi.fn(), deleteTake: vi.fn(),
  getAlbumIdsBySongIds: vi.fn(),
  verifyOnChainRemixLicense: vi.fn(),
  recordSongEarning: vi.fn(async () => undefined),
}));
vi.mock('../../databases/users.js', async importOriginal => ({ ...await importOriginal<any>(), ...mocks }));
vi.mock('../../databases/guard.js', async importOriginal => ({ ...await importOriginal<any>(), readTake: scope.readTake }));
vi.mock('../../databases/songs.js', async importOriginal => ({ ...await importOriginal<any>(), ...mocks }));
vi.mock('../../databases/market.js', async importOriginal => ({ ...await importOriginal<any>(), listAllSongs: mocks.listAllSongs }));
vi.mock('../../databases/albums.js', async importOriginal => ({ ...await importOriginal<any>(), getAlbumIdsBySongIds: mocks.getAlbumIdsBySongIds }));
vi.mock('../../databases/chain.js', async importOriginal => ({ ...await importOriginal<any>(), verifyOnChainRemixLicense: mocks.verifyOnChainRemixLicense }));
vi.mock('../../databases/earnings/ledger.js', async importOriginal => ({ ...await importOriginal<any>(), recordSongEarning: mocks.recordSongEarning }));
vi.mock('../../databases/stems.js', () => mocks);
vi.mock('../../databases/takes.js', () => mocks);
import { databaseRouter } from '../../databases/router.js';
import { createSessionToken } from '../../auth/token.js';
const evm = `0x${'a'.repeat(40)}`;
const svm = 'So11111111111111111111111111111111111111112';
const authHeaders = (addr: string) => ({
  'x-session-user-address': addr,
  'x-session-token': createSessionToken(addr.startsWith('0x') ? { evmAddress: addr, svmAddress: '' } : { evmAddress: '', svmAddress: addr }),
});
let app: FastifyInstance;
beforeEach(async () => {
  process.env.NETWORK_MODE = 'testnet';
  process.env.THIRDWEB_WEBHOOK_SECRET = 'test-session-secret-0123456789abcdef';
  for (const fn of Object.values(mocks)) fn.mockReset();
  const { RequestError } = await import('../../databases/error.js');
  scope.readTake.mockReset().mockRejectedValue(new RequestError('Verified session authentication is required', 401));
  mocks.putWalletPair.mockResolvedValue({ evmAddress: evm, svmAddress: svm }); mocks.putUserConsent.mockResolvedValue({ evmAddress: evm });
  mocks.updateSong.mockResolvedValue({ id: 'victim-song', creator: 'victim' }); mocks.deleteSong.mockResolvedValue(true); mocks.deleteTake.mockResolvedValue(true);
  mocks.getUserConsent.mockResolvedValue(null);
  mocks.getUserGuides.mockResolvedValue([]);
  mocks.getSongById.mockImplementation(async id => ({ id, creator: evm, public: false }));
  mocks.listAllSongs.mockResolvedValue([]); mocks.listSongsByCreator.mockResolvedValue([]);
  mocks.getAlbumIdsBySongIds.mockResolvedValue(new Map());
  mocks.verifyOnChainRemixLicense.mockResolvedValue(true);
  mocks.recordSongEarning.mockResolvedValue(undefined);
  app = Fastify({ logger: false }); await app.register(databaseRouter, { prefix: '/api' }); await app.ready();
});
afterEach(async () => app.close());
describe('userAddress header and resource scope', () => {
  it.each(['/api/songs/song/takes/take', '/api/takes/take'])('rejects deleting a take from a pinned song at %s', async url => {
    scope.readTake.mockResolvedValueOnce({ song: { id: 'song', metadata_cid: 'metadata' } });
    const response = await app.inject({ method: 'DELETE', url });
    expect(response.statusCode).toBe(409);
    expect(mocks.deleteTake).not.toHaveBeenCalled();
  });
  it('creates a private remix without mint linkage from a public source', async () => {
    const source = { id: 'source', public: true, creator: svm, title: 'Song', url: 'audio.wav', chain_song_id: { testnet: '1' }, testnet: 'eip155:84532', licenses: 10, license_price: 25, stream_price: 0.02, tags: [], duration: 60 };
    mocks.getSongById.mockResolvedValueOnce(source);
    mocks.createSong.mockImplementationOnce(async song => ({ ...song, public: false }));
    const response = await app.inject({ method: 'POST', url: '/api/songs/source/remix', headers: authHeaders(evm) });
    expect(response.statusCode).toBe(201);
    expect(response.json()).toMatchObject({ source: 'source', creator: evm, public: false, url: 'audio.wav', licenses: null, license_price: null, stream_price: null, network: 'eip155:84532' });
    expect(response.json().chain_song_id).toBeUndefined();
    expect(response.json().tx_hash).toBeUndefined();
  });
  it('keys license earnings idempotently per (mode, sourceId, licensee) across repeated remix calls without copying parent mint txHash', async () => {
    const source = { id: 'source', public: true, creator: svm, title: 'Song', url: 'audio.wav', chain_song_id: { testnet: '1' }, tx_hash: { testnet: '0xparent-mint-tx' }, testnet: 'eip155:84532', licenses: 10, license_price: 25, stream_price: 0.02, tags: [], duration: 60 };
    mocks.getSongById.mockResolvedValue(source);
    let seq = 0;
    mocks.createSong.mockImplementation(async song => ({ ...song, id: `remix-draft-${++seq}`, public: false }));

    const first = await app.inject({ method: 'POST', url: '/api/songs/source/remix', headers: authHeaders(evm) });
    const second = await app.inject({ method: 'POST', url: '/api/songs/source/remix', headers: authHeaders(evm) });
    expect(first.statusCode).toBe(201);
    expect(second.statusCode).toBe(201);
    expect(first.json().id).not.toBe(second.json().id);
    expect(mocks.recordSongEarning).toHaveBeenCalledTimes(2);
    for (const [entry] of mocks.recordSongEarning.mock.calls) {
      expect(entry).toMatchObject({
        id: `lic:testnet:source:${evm}`,
        songId: 'source',
        kind: 'license',
        txHash: null,
        payer: evm,
      });
    }
  });
  it('binds consent validation error message to Rawchunks casing', async () => {
    const { assertValidConsentMessage } = await import('../../databases/routes/users.js');
    expect(() => assertValidConsentMessage(`Other App\nSigner Address: ${evm}`, evm)).toThrow(
      'Consent message must bind to Rawchunks consent terms',
    );
  });
  it('rejects unlicensed non-owner remix creation with 403', async () => {
    const source = { id: 'source', public: true, creator: svm, title: 'Song', url: 'audio.wav', chain_song_id: { testnet: '1' }, testnet: 'eip155:84532', licenses: 10, license_price: 25, stream_price: 0.02, tags: [], duration: 60 };
    mocks.getSongById.mockResolvedValueOnce(source);
    mocks.verifyOnChainRemixLicense.mockResolvedValueOnce(false);
    const response = await app.inject({ method: 'POST', url: '/api/songs/source/remix', headers: authHeaders(evm) });
    expect(response.statusCode).toBe(403);
    expect(mocks.createSong).not.toHaveBeenCalled();
  });
  it('rejects a minted public remix as a source before creating another song', async () => {
    mocks.getSongById.mockResolvedValueOnce({ id: 'remix', public: true, creator: svm, source: 'original', chain_song_id: { testnet: '2' }, testnet: 'eip155:84532', url: 'audio.wav' });
    const response = await app.inject({ method: 'POST', url: '/api/songs/remix/remix', headers: authHeaders(evm) });
    expect(response.statusCode).toBe(409);
    expect(response.json()).toEqual({ error: 'Remixes cannot be remixed' });
    expect(mocks.createSong).not.toHaveBeenCalled();
  });
  it('rejects remix creation without a verified session or minted source', async () => {
    expect((await app.inject({ method: 'POST', url: '/api/songs/source/remix' })).statusCode).toBe(401);
    expect((await app.inject({ method: 'POST', url: '/api/songs/source/remix', headers: { 'x-session-user-address': evm } })).statusCode).toBe(401);
    expect((await app.inject({ method: 'POST', url: '/api/songs/source/remix', headers: authHeaders(evm) })).statusCode).toBe(409);
    expect(mocks.createSong).not.toHaveBeenCalled();
  });
  it('serves the public catalogue without wallet headers or creator lookups', async () => {
    const songs = [{ id: 'public-a', creator: evm, public: true }, { id: 'public-b', creator: svm, public: true }];
    mocks.listAllSongs.mockResolvedValueOnce(songs);
    const response = await app.inject('/api/songs');
    expect(response.statusCode).toBe(200);
    expect(response.json()).toEqual(songs.map(song => ({ ...song, album_ids: [] })));
    expect(mocks.listAllSongs).toHaveBeenCalledWith();
    expect(mocks.listSongsByCreator).not.toHaveBeenCalled();
    expect(mocks.getWalletPair).not.toHaveBeenCalled();
  });
  it('rejects a wallet pair that does not match the authenticated session', async () => {
    expect((await app.inject({ method: 'PUT', url: '/api/user', headers: authHeaders(evm), payload: { evmAddress: `0x${'b'.repeat(40)}`, svmAddress: svm } })).statusCode).toBe(403);
    expect(mocks.putWalletPair).not.toHaveBeenCalled();
  });
  it('rejects creator catalog requests without matching verified session', async () => {
    expect((await app.inject(`/api/songs?creator=${evm}`)).statusCode).toBe(401); expect(mocks.listSongsByCreator).not.toHaveBeenCalled();
    expect((await app.inject({ url: `/api/songs?creator=${evm}`, headers: authHeaders(`0x${'b'.repeat(40)}`) })).statusCode).toBe(403); expect(mocks.listSongsByCreator).not.toHaveBeenCalled();
  });
  it.each(['/api/songs/private', '/api/songs/private/stems', '/api/songs/private/takes'])('hides private project data at %s before querying children', async url => {
    mocks.getSongById.mockResolvedValueOnce({ id: 'private', creator: evm, public: false });
    expect((await app.inject(url)).statusCode).toBe(401); expect(mocks.getFullSongProject).not.toHaveBeenCalled(); expect(mocks.listStemsBySong).not.toHaveBeenCalled(); expect(mocks.listTakesBySong).not.toHaveBeenCalled();
  });
  it.each([
    ['PUT', '/api/user', { evmAddress: evm, svmAddress: svm }, 'putWalletPair'],
    ['POST', '/api/user/consent', { address: evm, signature: 'fixture', message: 'terms' }, 'putUserConsent'],
    ['PUT', '/api/user/consent', { address: evm, signature: 'fixture', message: 'terms' }, 'putUserConsent'],
    ['PATCH', '/api/songs/victim-song', { title: 'Attacker rename' }, 'updateSong'],
    ['DELETE', '/api/songs/victim-song', undefined, 'deleteSong'],
    ['DELETE', '/api/songs/victim-song/takes/victim-take', undefined, 'deleteTake'],
    ['DELETE', '/api/takes/victim-take', undefined, 'deleteTake'],
  ] as const)('rejects unauthenticated %s %s before persistent mutation', async (method, url, payload, fn) => {
    const response = await app.inject({ method, url, payload });
    expect(response.statusCode).toBe(401); expect(mocks[fn]).not.toHaveBeenCalled();
  });
  it('nested take deletion passes the parent song as part of its ownership scope', async () => {
    scope.readTake.mockResolvedValueOnce({ song: { id: 'song-a' } });
    await app.inject({ method: 'DELETE', url: '/api/songs/song-a/takes/take-in-song-b' });
    expect(scope.readTake).toHaveBeenCalledWith(expect.anything(), 'take-in-song-b', 'song-a', { allowRole: 'editor' });
    expect(mocks.deleteTake).toHaveBeenCalledWith('take-in-song-b', 'song-a');
  });
});
describe('HTTP validation, query semantics and diagnostic hygiene', () => {
  it.each([
    { creator: 'attacker' }, { id: 'replacement-id' }, { created_at: '2000-01-01T00:00:00Z' },
    { url: 'https://evil.invalid/celeb.wav' }, { source: 'stolen-song' }, { is_remix: false }, { origin: 'generated' },
    { album_id: 'alb-1' }, { album_id: null },
    { license_price: -1 }, { stream_price: -1 }, { duration: -1 }, { licenses: -1 }, { version: 0 },
    { instruments: ['Unknown Instrument'] }, { instruments: ['808 Bass', '808 Drums'] }, { instruments: ['808 Bass', '808 Bass'] },
    { tags: 'invalid-array' }, { title: '' }, { unknownColumn: 'fixture' }, {}, ['invalid-array'],
  ])('rejects unsafe song patch %j before update', async (payload) => {
    const response = await app.inject({ method: 'PATCH', url: '/api/songs/victim-song', headers: authHeaders(evm), payload });
    expect(response.statusCode).toBe(400); expect(mocks.updateSong).not.toHaveBeenCalled();
  });
  it('accepts valid canonical instruments on PATCH /api/songs/:id including clearing with []', async () => {
    const ok = await app.inject({
      method: 'PATCH',
      url: '/api/songs/victim-song',
      headers: authHeaders(evm),
      payload: { instruments: ['808 bass', 'rhodes piano', 'violin'] },
    });
    expect(ok.statusCode).toBe(200);
    expect(mocks.updateSong).toHaveBeenCalledWith('victim-song', { instruments: ['808 Bass', 'Rhodes Piano', 'Violin'] });

    const cleared = await app.inject({
      method: 'PATCH',
      url: '/api/songs/victim-song',
      headers: authHeaders(evm),
      payload: { instruments: [] },
    });
    expect(cleared.statusCode).toBe(200);
    expect(mocks.updateSong).toHaveBeenCalledWith('victim-song', { instruments: [] });
  });
  it('applies requested consent version to the returned consent decision', async () => {
    const response = await app.inject({ method: 'GET', url: `/api/user/consent/${evm}?version=2.0.0`, headers: authHeaders(evm) });
    expect(response.json().consented).toBe(false); expect(mocks.getUserConsent).toHaveBeenCalledWith(expect.objectContaining({ policyVersion: '2.0.0' }));
  });
  it('redacts private consent fields for unauthenticated callers and blocks foreign callers on consent and guides', async () => {
    mocks.getUserConsent.mockResolvedValueOnce({
      evmAddress: evm,
      svmAddress: svm,
      policyVersion: '1.0.0',
      signature: '0xsig',
      message: 'signed terms',
      signedAt: '2026-12-27T00:00:00.000Z',
    });
    const anonConsent = await app.inject({ method: 'GET', url: `/api/user/consent/${evm}` });
    expect(anonConsent.statusCode).toBe(200);
    expect(anonConsent.json()).toEqual({ consented: true, evmAddress: null, svmAddress: null, record: null });

    mocks.getUserConsent.mockResolvedValueOnce({
      evmAddress: evm,
      svmAddress: svm,
      policyVersion: '1.0.0',
      signature: '0xsig',
      message: 'signed terms',
      signedAt: '2026-12-27T00:00:00.000Z',
    });
    const ownerConsent = await app.inject({ method: 'GET', url: `/api/user/consent/${evm}`, headers: authHeaders(evm) });
    expect(ownerConsent.statusCode).toBe(200);
    expect(ownerConsent.json()).toMatchObject({ consented: true, evmAddress: evm, svmAddress: svm, record: { signature: '0xsig' } });

    const anonGuides = await app.inject({ method: 'GET', url: `/api/user/guides/${evm}` });
    expect(anonGuides.statusCode).toBe(200);
    expect(anonGuides.json()).toEqual({ guides: [] });

    const foreign = `0x${'cd'.repeat(20)}`;
    expect((await app.inject({ method: 'GET', url: `/api/user/consent/${evm}`, headers: authHeaders(foreign) })).statusCode).toBe(403);
    expect((await app.inject({ method: 'GET', url: `/api/user/guides/${evm}`, headers: authHeaders(foreign) })).statusCode).toBe(403);
  });
  it('applies requested disclaimer type to the returned consent decision', async () => {
    const response = await app.inject({ method: 'GET', url: `/api/user/consent/${evm}?type=voice-cloning`, headers: authHeaders(evm) });
    expect(response.json().consented).toBe(false); expect(mocks.getUserConsent).toHaveBeenCalledWith(expect.objectContaining({ disclaimerType: 'voice-cloning' }));
  });
  it('validates malformed creator addresses before database listing', async () => {
    const response = await app.inject('/api/songs?creator=not-a-wallet');
    expect(response.statusCode).toBe(400); expect(mocks.listSongsByCreator).not.toHaveBeenCalled();
  });
  it('honors requested pagination instead of silently returning the default page', async () => {
    await app.inject('/api/songs?limit=5&offset=10');
    expect(mocks.listAllSongs).toHaveBeenCalledWith(5, 10);
  });
  it('does not expose driver internals to song-list clients', async () => {
    mocks.listAllSongs.mockRejectedValueOnce(new Error('fixture database host=db.internal.invalid table=private_songs constraint=secret_fixture'));
    const response = await app.inject('/api/songs');
    expect(response.statusCode).toBe(500); expect(response.body).not.toMatch(/db\.internal|private_songs|secret_fixture/);
  });
  it('maps duplicate wallet pair constraint failures to conflict status', async () => {
    mocks.putWalletPair.mockRejectedValueOnce(Object.assign(new Error('fixture unique constraint'), { code: '23505' }));
    const bothHeaders = {
      'x-session-user-address': evm,
      'x-session-token': createSessionToken({ evmAddress: evm, svmAddress: svm }),
    };
    const response = await app.inject({ method: 'PUT', url: '/api/user', headers: bothHeaders, payload: { evmAddress: evm, svmAddress: svm } });
    expect(response.statusCode).toBe(409);
  });
});
