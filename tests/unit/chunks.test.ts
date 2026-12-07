import Fastify from 'fastify';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { response } from '../support/voice-storage-broker.js';

vi.mock('../../databases/guard.js', () => ({
  readUser: () => '0x1111111111111111111111111111111111111111',
}));

import { headR2Object, hasR2Object } from '../../storage/bucket.js';
import {
  blake3Hex,
  checkChunks,
  clearChunkCache,
  etagMatches,
  parseByteRange,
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

  it('stores, deduplicates, checks, and streams BLAKE3 chunks with 206 Partial Content, 304 ETag, and 416', async () => {
    const payload = Buffer.from('0123456789abcdefRAWCHUNKS');
    const hash = blake3Hex(payload);
    const key = `chunks/${hash.slice(0, 2)}/${hash}`;

    fetchMock.mockImplementation(async (url: string, init?: RequestInit) => {
      if (init?.method === 'PUT') return response({ success: true, result: { key } });
      if (url.includes('per_page=1')) return response({ success: true, result: [] });
      return response(payload, { headers: { 'content-type': 'audio/wav' } });
    });

    const app = Fastify();
    await app.register(storageRouter, { prefix: '/api/storage' });
    await app.ready();

    try {
      // Upload with matching BLAKE3 hash -> 201 Created
      const putRes = await app.inject({
        method: 'PUT',
        url: `/api/storage/chunks/${hash}`,
        headers: { 'content-type': 'audio/wav' },
        payload,
      });
      expect(putRes.statusCode).toBe(201);
      expect(putRes.json()).toMatchObject({ hash, key, size: payload.length, deduplicated: false, etag: `"${hash}"` });

      // Digest mismatch -> 400
      const badRes = await app.inject({
        method: 'PUT',
        url: `/api/storage/chunks/${'0'.repeat(64)}`,
        headers: { 'content-type': 'audio/wav' },
        payload,
      });
      expect(badRes.statusCode).toBe(400);

      // Re-upload identical bytes -> 200 deduplicated
      const dupRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks',
        payload: { dataBase64: payload.toString('base64'), contentType: 'audio/wav' },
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

      // Range 206 Partial Content
      const rangeRes = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${hash}`,
        headers: { range: 'bytes=16-24' },
      });
      expect(rangeRes.statusCode).toBe(206);
      expect(rangeRes.headers['content-range']).toBe(`bytes 16-24/${payload.length}`);
      expect(rangeRes.headers['accept-ranges']).toBe('bytes');
      expect(rangeRes.headers.etag).toBe(`"${hash}"`);
      expect(rangeRes.rawPayload.toString()).toBe('RAWCHUNKS');

      // If-None-Match -> 304 Not Modified
      const notMod = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${hash}`,
        headers: { 'if-none-match': `"${hash}"` },
      });
      expect(notMod.statusCode).toBe(304);

      // Unsatisfiable range -> 416
      const badRange = await app.inject({
        method: 'GET',
        url: `/api/storage/chunks/${hash}`,
        headers: { range: 'bytes=500-600' },
      });
      expect(badRange.statusCode).toBe(416);
      expect(badRange.headers['content-range']).toBe(`bytes */${payload.length}`);

      // HEAD chunk returns headers cleanly
      const headRes = await app.inject({ method: 'HEAD', url: `/api/storage/chunks/${hash}` });
      expect(headRes.statusCode).toBe(200);
      expect(headRes.headers.etag).toBe(`"${hash}"`);
      expect(headRes.headers['content-length']).toBe(String(payload.length));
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
});
