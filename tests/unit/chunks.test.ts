import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { response } from '../support/voice-storage-broker.js';

const dbMocks = vi.hoisted(() => ({
  getWalletPair: vi.fn(),
  songDbSelect: vi.fn(),
  songDbInsertValues: vi.fn(),
  onConflictDoNothing: vi.fn(async () => {}),
  readSong: vi.fn(),
  checkUserOrPair: vi.fn(async () => {}),
  getSongById: vi.fn(),
  getMemberRole: vi.fn(),
}));
vi.mock('../../databases/guard.js', () => ({
  readUser: () => '0x1111111111111111111111111111111111111111',
  readSong: (...args: any[]) => dbMocks.readSong(...args),
  checkUserOrPair: (...args: any[]) => dbMocks.checkUserOrPair(...args),
}));
vi.mock('../../databases/users.js', () => ({
  getWalletPair: (...args: any[]) => dbMocks.getWalletPair(...args),
}));
vi.mock('../../databases/songs.js', () => ({
  getSongById: (...args: any[]) => dbMocks.getSongById(...args),
}));
vi.mock('../../databases/dag.js', () => ({
  getMemberRole: (...args: any[]) => dbMocks.getMemberRole(...args),
}));
vi.mock('../../databases/client.js', () => ({
  songDb: {
    select: () => ({
      from: () => ({
        where: () => ({
          limit: () => dbMocks.songDbSelect(),
        }),
      }),
    }),
    insert: () => ({
      values: (vals: any) => {
        dbMocks.songDbInsertValues(vals);
        return { onConflictDoNothing: dbMocks.onConflictDoNothing };
      },
    }),
  },
}));

import { headR2Object, hasR2Object } from '../../storage/bucket.js';
import {
  blake3Hex,
  checkChunks,
  clearChunkCache,
  etagMatches,
  parseByteRange,
  presignChunkUrl,
  putChunk,
} from '../../storage/chunks.js';
import { ipfsRouter, storageRouter } from '../../storage/router.js';

let fetchMock: ReturnType<typeof vi.fn>;

beforeEach(() => {
  clearChunkCache();
  vi.stubEnv('CF_ACCOUNT_ID', 'test-account');
  vi.stubEnv('CF_GLOBAL_TOKEN', 'test-cloudflare-key');
  vi.stubEnv('PINATA_JWT', 'test-pinata-jwt');
  vi.stubEnv('PINATA_GATEWAY_URL', 'https://gateway.test');
  fetchMock = vi.fn();
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const res = await fetchMock(url, init);
    return res instanceof Response ? res.clone() : res;
  });
});

afterEach(() => {
  clearChunkCache();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe('R2 O(1) HEAD fix, BLAKE3 chunk store, Range 206 + ETag & Pinata IPFS', () => {
  it('uses O(1) GET prefix+per_page=1 instead of HTTP HEAD (avoiding Cloudflare 405)', async () => {
    fetchMock.mockResolvedValue(
      response({
        success: true,
        result: [{ key: 'chunks/ab/track.wav', size: 4096, last_modified: '2026-12-07T00:00:00Z', etag: '"e1"' }],
      }),
    );
    const meta = await headR2Object('versions', '/chunks/ab/track.wav');
    expect(meta).toEqual({
      key: 'chunks/ab/track.wav',
      size: 4096,
      lastModified: '2026-12-07T00:00:00Z',
      etag: '"e1"',
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [calledUrl, init] = fetchMock.mock.calls[0];
    expect(init.method).toBe('GET');
    expect(calledUrl).toContain('prefix=chunks%2Fab%2Ftrack.wav');
    expect(calledUrl).toContain('per_page=1');

    // Exact key mismatch returns null / false even if prefix matched a longer key
    fetchMock.mockResolvedValueOnce(
      response({ success: true, result: [{ key: 'chunks/ab/track.wav.bak', size: 12 }] }),
    );
    expect(await hasR2Object('versions', 'chunks/ab/track.wav')).toBe(false);
  });

  it('computes canonical BLAKE3 digests, parses byte ranges, and validates ETags', () => {
    expect(blake3Hex(new Uint8Array())).toBe('af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262');
    expect(parseByteRange('bytes=0-3', 16)).toEqual({ start: 0, end: 3 });
    expect(parseByteRange('bytes=10-', 16)).toEqual({ start: 10, end: 15 });
    expect(parseByteRange('bytes=-4', 16)).toEqual({ start: 12, end: 15 });
    expect(parseByteRange('bytes=50-60', 16)).toBe('unsatisfiable');
    expect(parseByteRange('bytes=invalid', 16)).toBe('unsatisfiable');
    expect(etagMatches('"abc"', '"abc"')).toBe(true);
    expect(etagMatches('W/"abc"', '"abc"')).toBe(true);
    expect(etagMatches('"other", "abc"', '"abc"')).toBe(true);
    expect(etagMatches('*', '"abc"')).toBe(true);
    expect(etagMatches('"xyz"', '"abc"')).toBe(false);
  });

  it('stores, deduplicates, checks, and streams BLAKE3 chunks with songId + auth + blobs membership, 206 Partial Content, 304 ETag, 416, and /chunks/commit verification', async () => {
    const payload = Buffer.from('0123456789abcdefRAWCHUNKS');
    const hash = blake3Hex(payload);
    const key = `chunks/${hash.slice(0, 2)}/${hash}`;
    const storedObjects = new Map<string, { buf: Buffer; contentType: string }>();

    dbMocks.readSong.mockResolvedValue({
      userAddress: '0x1111111111111111111111111111111111111111',
      song: { id: 'song-1', metadata_cid: null, creator: '0x1111111111111111111111111111111111111111', public: false },
      role: 'editor',
    });
    dbMocks.songDbSelect.mockImplementation(async () => [
      {
        hash,
        song_id: 'song-1',
        scan_status: 'exempt',
        ai_allowed: false,
        created_by: '0x1111111111111111111111111111111111111111',
        byte_size: payload.length,
      },
    ]);

    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      const objIdx = url.indexOf('/objects/');
      const objKey =
        objIdx >= 0
          ? decodeURIComponent(url.slice(objIdx + '/objects/'.length).split('?')[0])
          : decodeURIComponent(new URL(url).pathname.replace(/^\/+/, ''));
      if (init?.method === 'PUT') {
        const bodyBuf = Buffer.isBuffer(init.body) ? init.body : Buffer.from(init.body as Uint8Array);
        storedObjects.set(objKey, {
          buf: bodyBuf,
          contentType: (init.headers as Record<string, string>)?.['Content-Type'] || 'application/octet-stream',
        });
        return response({ success: true, result: { key: objKey } });
      }
      if (init?.method === 'DELETE') {
        storedObjects.delete(objKey);
        return response({ success: true, result: { key: objKey } });
      }
      if (url.includes('per_page=1')) return response({ success: true, result: [] });
      const found = storedObjects.get(objKey);
      if (found) return response(found.buf, { headers: { 'content-type': found.contentType } });
      return response(payload, { headers: { 'content-type': 'application/octet-stream' } });
    });

    const app = Fastify();
    await app.register(storageRouter, { prefix: '/api/storage' });
    await app.ready();

    try {
      // Missing songId on PUT fails closed with 400
      const noSongRes = await app.inject({
        method: 'PUT',
        url: `/api/storage/chunks/${hash}`,
        headers: { 'content-type': 'application/octet-stream' },
        payload,
      });
      expect(noSongRes.statusCode).toBe(400);

      // Upload with matching BLAKE3 hash + songId -> 201 Created, inserts blobs with onConflictDoNothing (never overwrites song_id)
      const putRes = await app.inject({
        method: 'PUT',
        url: `/api/storage/chunks/${hash}?songId=song-1`,
        headers: { 'content-type': 'application/octet-stream' },
        payload,
      });
      expect(putRes.statusCode).toBe(201);
      expect(putRes.json()).toMatchObject({ hash, key, size: payload.length, deduplicated: false, etag: `"${hash}"` });
      expect(dbMocks.onConflictDoNothing).toHaveBeenCalled();

      // Digest mismatch -> 400
      const badRes = await app.inject({
        method: 'PUT',
        url: `/api/storage/chunks/${'0'.repeat(64)}?songId=song-1`,
        headers: { 'content-type': 'application/octet-stream' },
        payload,
      });
      expect(badRes.statusCode).toBe(400);

      // Re-upload identical bytes -> 200 deduplicated
      const dupRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks',
        payload: { songId: 'song-1', dataBase64: payload.toString('base64'), contentType: 'application/octet-stream' },
      });
      expect(dupRes.statusCode).toBe(200);
      expect(dupRes.json().deduplicated).toBe(true);

      // Batch check -> existing vs missing
      const missingHash = 'f'.repeat(64);
      const checkRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/check',
        payload: { hashes: [hash, missingHash] },
      });
      expect(checkRes.statusCode).toBe(200);
      expect(checkRes.json().existing[hash].exists).toBe(true);
      expect(checkRes.json().missing).toEqual([missingHash]);

      // Range 206 Partial Content (requires auth + blobs membership)
      const rangeRes = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${hash}?songId=song-1`,
        headers: { range: 'bytes=16-24' },
      });
      expect(rangeRes.statusCode).toBe(206);
      expect(rangeRes.headers['content-range']).toBe(`bytes 16-24/${payload.length}`);
      expect(rangeRes.headers['accept-ranges']).toBe('bytes');
      expect(rangeRes.headers.etag).toBe(`"${hash}"`);
      expect(rangeRes.rawPayload.toString()).toBe('RAWCHUNKS');

      // Cross-song GET for a blob owned by song-1 requested under song-other -> 403
      dbMocks.songDbSelect
        .mockResolvedValueOnce([
          { hash, song_id: 'song-1', scan_status: 'exempt', ai_allowed: false, created_by: '0x2222', byte_size: payload.length },
        ])
        .mockResolvedValueOnce([]);
      const crossSongRes = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${hash}?songId=song-other`,
      });
      expect(crossSongRes.statusCode).toBe(403);

      // If-None-Match -> 304 Not Modified
      const notMod = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${hash}?songId=song-1`,
        headers: { 'if-none-match': `"${hash}"` },
      });
      expect(notMod.statusCode).toBe(304);

      // Unsatisfiable range -> 416
      const badRange = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${hash}?songId=song-1`,
        headers: { range: 'bytes=500-600' },
      });
      expect(badRange.statusCode).toBe(416);
      expect(badRange.headers['content-range']).toBe(`bytes */${payload.length}`);

      // HEAD chunk returns headers cleanly
      const headRes = await app.inject({ method: 'HEAD', url: `/api/storage/chunks/${hash}?songId=song-1` });
      expect(headRes.statusCode).toBe(200);
      expect(headRes.headers.etag).toBe(`"${hash}"`);
      expect(headRes.headers['content-length']).toBe(String(payload.length));

      // POST /chunks/commit rejects digest-poisoned staged object (400) and deletes staging object
      const poisonedStagingKey = 'staging/chunks/song-1/poisoned-upload';
      storedObjects.set(poisonedStagingKey, { buf: Buffer.from('WRONG_BYTES'), contentType: 'application/octet-stream' });
      const badCommitRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/commit',
        payload: { songId: 'song-1', stagingKey: poisonedStagingKey, expectedHash: hash, contentType: 'application/octet-stream' },
      });
      expect(badCommitRes.statusCode).toBe(400);
      expect(storedObjects.has(poisonedStagingKey)).toBe(false);

      // POST /chunks/commit rejects cross-song staging key with 403
      const crossStagingRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/commit',
        payload: { songId: 'song-1', stagingKey: 'staging/chunks/song-2/other-upload', expectedHash: hash },
      });
      expect(crossStagingRes.statusCode).toBe(403);
    } finally {
      await app.close();
    }
  });

  it('pins JSON/files and checks/unpins CIDs via Pinata PINATA_JWT', async () => {
    const cid = 'bafkreihdwdcefgh4dqkjv67uzcmw7ojee6xedzdetojuzjevtenxquvyku';
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      expect((init?.headers as Record<string, string>)?.Authorization).toBe('Bearer test-pinata-jwt');
      if (url.includes('/pinning/pinJSONToIPFS') || url.includes('/pinning/pinFileToIPFS')) {
        return response({ IpfsHash: cid, PinSize: 128, Timestamp: '2026-12-07T00:00:00Z' });
      }
      if (url.includes('/data/pinList')) {
        return response({ rows: [{ ipfs_pin_hash: cid, size: 128, metadata: { name: 'meta.json' } }] });
      }
      if (url.includes('/pinning/unpin/')) {
        return response('OK');
      }
      return response({}, { status: 404 });
    });

    const app = Fastify();
    await app.register(ipfsRouter, { prefix: '/api/ipfs' });
    await app.ready();

    try {
      const jsonRes = await app.inject({
        method: 'POST',
        url: '/api/ipfs/json',
        payload: { content: { title: 'Track 1' }, name: 'meta.json' },
      });
      expect(jsonRes.statusCode).toBe(201);
      expect(jsonRes.json()).toMatchObject({
        cid,
        ipfsUri: `ipfs://${cid}`,
        gatewayUrl: `https://gateway.test/ipfs/${cid}`,
      });

      const fileRes = await app.inject({
        method: 'POST',
        url: '/api/ipfs/file',
        payload: { dataBase64: Buffer.from('wav-bytes').toString('base64'), filename: 'stem.wav', contentType: 'audio/wav' },
      });
      expect(fileRes.statusCode).toBe(201);
      expect(fileRes.json().cid).toBe(cid);

      const statusRes = await app.inject({ method: 'GET', url: `/api/ipfs/${cid}` });
      expect(statusRes.statusCode).toBe(200);
      expect(statusRes.json()).toMatchObject({ cid, pinned: true, size: 128 });

      // Non-owner without admin rights is rejected with 403 on DELETE /api/ipfs/:cid
      dbMocks.getWalletPair.mockResolvedValueOnce({ isAdmin: false });
      dbMocks.songDbSelect.mockResolvedValueOnce([]);
      const forbiddenDel = await app.inject({ method: 'DELETE', url: `/api/ipfs/${cid}` });
      expect(forbiddenDel.statusCode).toBe(403);

      // Owner of the pinned song (or admin) can unpin
      dbMocks.getWalletPair.mockResolvedValueOnce({ isAdmin: true });
      const delRes = await app.inject({ method: 'DELETE', url: `/api/ipfs/${cid}` });
      expect(delRes.statusCode).toBe(200);
      expect(delRes.json()).toEqual({ cid, unpinned: true });

      // Missing PINATA_JWT fails cleanly with 503 (never falls back to invented env vars)
      vi.stubEnv('PINATA_JWT', '');
      const noJwt = await app.inject({ method: 'POST', url: '/api/ipfs/json', payload: { content: { a: 1 } } });
      expect(noJwt.statusCode).toBe(503);
    } finally {
      await app.close();
    }
  });

  it('putChunk and checkChunks work directly without HTTP layer', async () => {
    const bytes = Buffer.from('direct-chunk-audio');
    const hash = blake3Hex(bytes);
    const key = `chunks/${hash.slice(0, 2)}/${hash}`;
    fetchMock.mockImplementation(async (_url: string, init?: RequestInit) =>
      init?.method === 'PUT' ? response({ success: true, result: { key } }) : response({ success: true, result: [] }),
    );
    const rec = await putChunk(bytes, { contentType: 'audio/flac' });
    expect(rec.hash).toBe(hash);
    const checked = await checkChunks([hash]);
    expect(checked.existing[hash].exists).toBe(true);
    expect(checked.missing).toEqual([]);
  });

  it('scopes POST /api/storage/chunks/check strictly to tenant-accessible blobs (closes cross-tenant hash oracle)', async () => {
    const caller = '0x1111111111111111111111111111111111111111';
    const otherTenant = '0x9999999999999999999999999999999999999999';
    const ownHash = blake3Hex(Buffer.from('own-chunk-bytes'));
    const collabHash = blake3Hex(Buffer.from('collab-chunk-bytes'));
    const publicHash = blake3Hex(Buffer.from('public-chunk-bytes'));
    const foreignPrivateHash = blake3Hex(Buffer.from('foreign-private-secret'));
    const unbackedR2Hash = blake3Hex(Buffer.from('unbacked-r2-object'));

    dbMocks.getWalletPair.mockResolvedValue({ isAdmin: false });
    dbMocks.checkUserOrPair.mockImplementation(async (a: string, b: string) => {
      if (a.toLowerCase() !== b.toLowerCase()) {
        throw Object.assign(new Error('Forbidden'), { statusCode: 403 });
      }
    });
    dbMocks.getSongById.mockImplementation(async (id: string) => {
      if (id === 'song-collab') return { id, creator: otherTenant, public: false };
      if (id === 'song-public') return { id, creator: otherTenant, public: true };
      if (id === 'song-foreign-private') return { id, creator: otherTenant, public: false };
      return null;
    });
    dbMocks.getMemberRole.mockImplementation(async (songId: string, addr: string) => {
      if (songId === 'song-collab' && addr.toLowerCase() === caller) return 'viewer';
      return null;
    });

    // R2 pretends ALL 5 hashes exist so only tenant scoping can hide foreignPrivateHash and unbackedR2Hash
    const probedKeys: string[] = [];
    fetchMock.mockImplementation(async (url: string) => {
      const parsed = new URL(url);
      const prefix = parsed.searchParams.get('prefix') || '';
      probedKeys.push(prefix);
      return response({
        success: true,
        result: [{ key: prefix, size: 128, last_modified: '2026-12-10T00:00:00Z', etag: '"e"' }],
      });
    });

    // 1st select: batch blobs lookup; 2nd select: lanes lookup for foreignPrivateHash -> empty
    dbMocks.songDbSelect
      .mockResolvedValueOnce([
        { hash: ownHash, song_id: 'song-own', created_by: caller },
        { hash: collabHash, song_id: 'song-collab', created_by: otherTenant },
        { hash: publicHash, song_id: 'song-public', created_by: otherTenant },
        { hash: foreignPrivateHash, song_id: 'song-foreign-private', created_by: otherTenant },
      ])
      .mockResolvedValueOnce([]);

    const app = Fastify();
    await app.register(storageRouter, { prefix: '/api/storage' });
    await app.ready();

    try {
      const res = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/check',
        payload: {
          hashes: [ownHash, collabHash, publicHash, foreignPrivateHash, unbackedR2Hash],
        },
      });
      expect(res.statusCode).toBe(200);
      const body = res.json();
      expect(Object.keys(body.existing).sort()).toEqual([ownHash, collabHash, publicHash].sort());
      expect(body.existing[foreignPrivateHash]).toBeUndefined();
      expect(body.existing[unbackedR2Hash]).toBeUndefined();
      expect(body.missing.sort()).toEqual([foreignPrivateHash, unbackedR2Hash].sort());
      // Cross-tenant & unbacked hashes must NEVER trigger R2 HEAD probes
      expect(probedKeys.some((k) => k.includes(foreignPrivateHash))).toBe(false);
      expect(probedKeys.some((k) => k.includes(unbackedR2Hash))).toBe(false);

      // Explicit songId scoping: only reports hashes belonging to song-collab (and rejects unauthorized songId)
      clearChunkCache();
      dbMocks.readSong.mockResolvedValueOnce({
        userAddress: caller,
        song: { id: 'song-collab', creator: otherTenant, public: false },
        role: 'viewer',
      });
      dbMocks.songDbSelect
        .mockResolvedValueOnce([
          { hash: ownHash, song_id: 'song-own', created_by: caller },
          { hash: collabHash, song_id: 'song-collab', created_by: otherTenant },
        ])
        .mockResolvedValueOnce([]); // hasLaneReference('song-collab', ownHash) -> false
      const scopedRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/check',
        payload: { hashes: [ownHash, collabHash], songId: 'song-collab' },
      });
      expect(scopedRes.statusCode).toBe(200);
      expect(Object.keys(scopedRes.json().existing)).toEqual([collabHash]);
      expect(scopedRes.json().missing).toEqual([ownHash]);

      // Unauthorized explicit songId -> 403
      dbMocks.readSong.mockRejectedValueOnce(Object.assign(new Error('Unauthorized access to song'), { statusCode: 403 }));
      const deniedRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/check',
        payload: { hashes: [ownHash], songId: 'song-foreign-private' },
      });
      expect(deniedRes.statusCode).toBe(403);
    } finally {
      await app.close();
    }
  });

  it('[PA-03] POST /api/storage/chunks/presign (PUT) blocks cross-tenant deduplication oracle for foreign private blobs', async () => {
    const caller = '0x1111111111111111111111111111111111111111';
    const victim = '0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
    const foreignPrivateHash = blake3Hex(Buffer.from('victim-private-master-stem'));
    const ownHash = blake3Hex(Buffer.from('caller-own-stem'));

    const probedKeys: string[] = [];
    fetchMock.mockImplementation(async (url: string) => {
      if (url.includes('/tokens/verify')) {
        return response({ success: true, result: { id: 'cf-token-access-key' } });
      }
      const parsed = new URL(url);
      const prefix = parsed.searchParams.get('prefix') || '';
      if (prefix) {
        probedKeys.push(prefix);
        return response({
          success: true,
          result: [{ key: prefix, size: 2048, last_modified: '2026-12-10T00:00:00Z', etag: '"etag-cas"' }],
        });
      }
      return new Response(null, { status: 404 });
    });

    dbMocks.readSong.mockResolvedValue({
      userAddress: caller,
      song: { id: 'song-attacker', creator: caller, public: false, metadata_cid: null },
      role: 'owner',
    });
    dbMocks.checkUserOrPair.mockImplementation(async (user: string, target: string) => {
      if (user.toLowerCase() !== target.toLowerCase()) {
        throw Object.assign(new Error('userAddress does not match this resource'), { statusCode: 403 });
      }
    });
    dbMocks.getWalletPair.mockResolvedValue({ isAdmin: false });
    dbMocks.getSongById.mockImplementation(async (id: string) =>
      id === 'song-victim'
        ? { id: 'song-victim', creator: victim, public: false }
        : { id: 'song-attacker', creator: caller, public: false },
    );
    dbMocks.getMemberRole.mockResolvedValue(null);

    const app = Fastify({ logger: false });
    await app.register(storageRouter, { prefix: '/api/storage' });
    await app.ready();

    try {
      // 1. Foreign private blob: MUST NOT return deduplicated:true or publicUrl, and MUST NOT HEAD R2.
      dbMocks.songDbSelect
        .mockResolvedValueOnce([
          {
            hash: foreignPrivateHash,
            song_id: 'song-victim',
            scan_status: 'clear',
            ai_allowed: true,
            created_by: victim,
            byte_size: 2048,
          },
        ])
        .mockResolvedValueOnce([]) // hasLaneReference('song-attacker', foreignPrivateHash) -> false
        .mockResolvedValueOnce([]); // refLanes for foreignPrivateHash -> none accessible

      const oracleRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/presign',
        payload: {
          hash: foreignPrivateHash,
          method: 'PUT',
          songId: 'song-attacker',
          contentType: 'audio/wav',
          contentLength: 2048,
        },
      });
      expect(oracleRes.statusCode).toBe(200);
      const oracleBody = oracleRes.json();
      expect(oracleBody.deduplicated).toBe(false);
      expect(oracleBody.publicUrl).toBe('');
      expect(oracleBody.publicUrl).not.toContain(foreignPrivateHash);
      expect(oracleBody.key).toContain('staging/chunks/song-attacker/');
      expect(probedKeys.some((k) => k.includes(foreignPrivateHash))).toBe(false);

      // 2. Caller's own song blob: deduplicates cleanly via fast-path.
      dbMocks.songDbSelect.mockResolvedValueOnce([
        {
          hash: ownHash,
          song_id: 'song-attacker',
          scan_status: 'clear',
          ai_allowed: true,
          created_by: caller,
          byte_size: 2048,
        },
      ]);

      const ownRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/presign',
        payload: {
          hash: ownHash,
          method: 'PUT',
          songId: 'song-attacker',
          contentType: 'audio/wav',
          contentLength: 2048,
        },
      });
      expect(ownRes.statusCode).toBe(200);
      const ownBody = ownRes.json();
      expect(ownBody.deduplicated).toBe(true);
      expect(ownBody.publicUrl).toContain(ownHash);
    } finally {
      await app.close();
    }
  });

  it('[BE-01] prefers scoped CF_API_TOKEN over CF_GLOBAL_TOKEN when deriving R2 presign credentials', async () => {
    clearChunkCache();
    vi.stubEnv('CF_API_TOKEN', 'scoped-r2-api-token');
    vi.stubEnv('CF_GLOBAL_TOKEN', 'legacy-global-token');
    const authHeaders: string[] = [];
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (url.includes('/tokens/verify')) {
        const hdr = (init?.headers as Record<string, string> | undefined)?.Authorization ?? '';
        authHeaders.push(hdr);
        return response({ success: true, result: { id: 'scoped-access-key-id' } });
      }
      return new Response(null, { status: 404 });
    });

    const hash = blake3Hex(Buffer.from('cf-api-token-priority-test'));
    const signed = await presignChunkUrl({
      hash,
      method: 'GET',
      accountId: 'acct-priority',
    });
    expect(signed.url).toContain('scoped-access-key-id');
    expect(authHeaders).toEqual(['Bearer scoped-r2-api-token']);
  });

  it('[P1-SEC-02] allows >20 MB chunk uploads up to MAX_OBJECT_BYTES on PUT /chunks/:hash and POST /chunks and parses extended audio MIME types', async () => {
    dbMocks.readSong.mockResolvedValue({
      userAddress: '0x1111111111111111111111111111111111111111',
      song: { id: 'song-large', metadata_cid: null, creator: '0x1111111111111111111111111111111111111111', public: false },
      role: 'editor',
    });
    const storedObjects = new Map<string, Buffer>();
    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (init?.method === 'PUT') {
        const objIdx = url.indexOf('/objects/');
        const objKey = decodeURIComponent(url.slice(objIdx + '/objects/'.length).split('?')[0]);
        const bodyBuf = Buffer.isBuffer(init.body) ? init.body : Buffer.from(init.body as Uint8Array);
        storedObjects.set(objKey, bodyBuf);
        return response({ success: true, result: { key: objKey } });
      }
      if (url.includes('per_page=1')) {
        const parsed = new URL(url);
        const prefix = parsed.searchParams.get('prefix') || '';
        const found = storedObjects.get(prefix);
        if (found !== undefined) {
          return response({ success: true, result: [{ key: prefix, size: found.byteLength, etag: '"stored"' }] });
        }
        return response({ success: true, result: [] });
      }
      const objIdx = url.indexOf('/objects/');
      const objKey =
        objIdx >= 0
          ? decodeURIComponent(url.slice(objIdx + '/objects/'.length).split('?')[0])
          : decodeURIComponent(new URL(url).pathname.replace(/^\/+/, ''));
      const found = storedObjects.get(objKey);
      if (found !== undefined) {
        return response(found, { headers: { 'content-type': 'application/octet-stream' } });
      }
      return response(Buffer.alloc(0));
    });

    // Mirror production backend/index.ts global bodyLimit (20 MB) to prove route-level MAX_OBJECT_BYTES override works
    const app = Fastify({ bodyLimit: 20 * 1024 * 1024 });
    await app.register(storageRouter, { prefix: '/api/storage' });
    await app.ready();

    try {
      const largePayload = Buffer.alloc(21 * 1024 * 1024, 0x2a);
      const largeHash = blake3Hex(largePayload);

      const putLargeRes = await app.inject({
        method: 'PUT',
        url: `/api/storage/chunks/${largeHash}?songId=song-large`,
        headers: { 'content-type': 'application/octet-stream' },
        payload: largePayload,
      });
      expect(putLargeRes.statusCode).toBe(201);
      expect(putLargeRes.json()).toMatchObject({
        hash: largeHash,
        size: largePayload.byteLength,
        deduplicated: false,
      });
      expect(typeof putLargeRes.json().url).toBe('string');

      const postLargeRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks?songId=song-large',
        headers: {
          'content-type': 'application/octet-stream',
          'x-chunk-blake3': largeHash,
        },
        payload: largePayload,
      });
      expect(postLargeRes.statusCode).toBe(200);
      expect(postLargeRes.json()).toMatchObject({
        hash: largeHash,
        deduplicated: true,
      });

      // Verify Fastify content-type parser accepts extended audio & Loro MIME types (zero 415 FST_ERR_CTP_INVALID_MEDIA_TYPE)
      const loroBytes = Buffer.from('LORO-CRDT-SNAPSHOT-PAYLOAD');
      const loroHash = blake3Hex(loroBytes);
      const loroRes = await app.inject({
        method: 'PUT',
        url: `/api/storage/chunks/${loroHash}?songId=song-large`,
        headers: { 'content-type': 'application/vnd.rawchunks.loro+octet-stream' },
        payload: loroBytes,
      });
      expect(loroRes.statusCode).toBe(201);
      expect(loroRes.json()).toMatchObject({ hash: loroHash, deduplicated: false });

      // Audio MIME types reach route handler & BLAKE3 check (400 mismatch proves parser accepted the MIME type, not 415)
      for (const mime of ['audio/mp4', 'audio/aac', 'audio/x-flac', 'audio/aiff', 'audio/m4a']) {
        const res = await app.inject({
          method: 'PUT',
          url: `/api/storage/chunks/${'1'.repeat(64)}?songId=song-large`,
          headers: { 'content-type': mime },
          payload: Buffer.from('probe-mime-accepted'),
        });
        expect(res.statusCode, `Content-Type ${mime} should be parsed by Fastify`).toBe(400);
        expect(res.json().error).toContain('BLAKE3 digest mismatch');
      }
    } finally {
      await app.close();
    }
  });
});
