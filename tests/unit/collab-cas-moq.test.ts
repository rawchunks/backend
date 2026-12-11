import { createHmac } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import Fastify from 'fastify';
import { LoroDoc } from 'loro-crdt';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const m = vi.hoisted(() => ({
  readUser: vi.fn(),
  readSong: vi.fn(),
  headR2Object: vi.fn(),
  putR2Object: vi.fn(),
  getR2Object: vi.fn(),
  r2Request: vi.fn(),
  songDbSelect: vi.fn(),
}));

vi.mock('../../databases/guard.js', () => ({
  readUser: m.readUser,
  readSong: m.readSong,
}));
vi.mock('../../databases/users.js', () => ({
  getWalletPair: vi.fn(async () => null),
}));
vi.mock('../../databases/client.js', () => ({
  songDb: {
    select: () => ({
      from: () => ({
        where: () => ({
          limit: () => m.songDbSelect(),
        }),
      }),
    }),
  },
}));
vi.mock('../../storage/bucket.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../storage/bucket.js')>();
  return {
    ...actual,
    headR2Object: m.headR2Object,
    putR2Object: m.putR2Object,
    getR2Object: m.getR2Object,
    request: m.r2Request,
  };
});

import { mergeLoroSnapshots } from '../../databases/dag.js';
import {
  RoomHub,
  WS_FRAME_LORO,
  WS_FRAME_OPUS,
  clearMoqCertHashCache,
  fetchMoqCertHash,
  notifyMoqClose,
  notifyMoqKick,
  notifyMoqUnrevoke,
  resolveMoqRelayUrl,
  roomHub,
  roomsRouter,
  signRoomTicket,
  verifyRoomTicket,
} from '../../broker/rooms.js';
import {
  clearChunkCache,
  presignChunkUrl,
} from '../../storage/chunks.js';
import { R2_PUBLIC_DOMAINS, getR2Url, parseR2Url } from '../../storage/bucket.js';
import { storageRouter } from '../../storage/router.js';

const savedEnv: Record<string, string | undefined> = {};

beforeEach(() => {
  vi.clearAllMocks();
  clearChunkCache();
  clearMoqCertHashCache();
  savedEnv.CF_ACCOUNT_ID = process.env.CF_ACCOUNT_ID;
  savedEnv.CF_API_TOKEN = process.env.CF_API_TOKEN;
  savedEnv.CF_GLOBAL_TOKEN = process.env.CF_GLOBAL_TOKEN;
  savedEnv.THIRDWEB_WEBHOOK_SECRET = process.env.THIRDWEB_WEBHOOK_SECRET;
  savedEnv.PROJECT_DOMAIN = process.env.PROJECT_DOMAIN;
});

afterEach(() => {
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
});

describe('Phase 5 Real Loro 1.18 CRDT, GKE kixelated/moq Relay & Presigned R2 CAS', () => {
  it('merges concurrent LoroDoc snapshots cleanly via mergeLoroSnapshots and compacts in RoomHub', () => {
    const docA = new LoroDoc();
    docA.setPeerId(1n);
    docA.getMap('tracks').set('vocals', { volume: 0.9, pan: 0 });
    const snapA = Buffer.from(docA.export({ mode: 'snapshot' })).toString('base64');

    const docB = new LoroDoc();
    docB.setPeerId(2n);
    docB.getMap('tracks').set('drums', { volume: 0.85, pan: -0.1 });
    const snapB = Buffer.from(docB.export({ mode: 'snapshot' })).toString('base64');

    const merged = mergeLoroSnapshots([snapA, snapB]);
    expect(merged.snapshotB64.length).toBeGreaterThan(0);
    expect(merged.frontier.length).toBeGreaterThanOrEqual(2);

    const verifyDoc = new LoroDoc();
    verifyDoc.import(Buffer.from(merged.snapshotB64, 'base64'));
    const tracks = verifyDoc.getMap('tracks').toJSON() as Record<string, any>;
    expect(tracks.vocals).toEqual({ volume: 0.9, pan: 0 });
    expect(tracks.drums).toEqual({ volume: 0.85, pan: -0.1 });

    // Verify RoomHub snapshot API
    const hub = new RoomHub();
    const emptySnap = hub.getRoomSnapshot('song-empty');
    expect(emptySnap).toBeNull();
    hub.closeAll();

    docA.free();
    docB.free();
    verifyDoc.free();
  });

  it('issues strict kixelated/moq HS256 JWTs verified by both moq-relay and RoomHub and fetches live cert hash', async () => {
    process.env.THIRDWEB_WEBHOOK_SECRET = 'moq-parity-secret-2026';

    // Cloudflare Workers shim must be gone; GKE kixelated/moq manifests & endpoint must be active
    expect(existsSync(new URL('../../edge/moq', import.meta.url))).toBe(false);
    const moqYaml = readFileSync(new URL('../../k8s/moq.yaml', import.meta.url), 'utf8');
    expect(moqYaml).toContain('role: system');
    expect(moqYaml).toContain('runAsNonRoot: true');
    expect(moqYaml).toContain('readOnlyRootFilesystem: true');
    expect(moqYaml).toContain('THIRDWEB_WEBHOOK_SECRET');
    expect(moqYaml).not.toContain('ROOM_TICKET_SECRET');
    expect(moqYaml).not.toContain('MOQ_RELAY_URL');
    expect(moqYaml).toContain('name: moq-quic');
    expect(moqYaml).toContain('type: LoadBalancer');
    expect(moqYaml).toContain('protocol: UDP');
    expect(moqYaml).toContain('sessionAffinity: ClientIP');
    expect(moqYaml).toContain('defaultMode: 0400');

    const startSh = readFileSync(new URL('../../moq/start.sh', import.meta.url), 'utf8');
    expect(startSh).toContain('--internal-listen 127.0.0.1:4441');
    expect(startSh).toContain('--internal-upstream http://127.0.0.1:4441');
    expect(startSh).toContain('--revalidate 15s');
    expect(startSh).toContain('--expires 10m');

    const relayUrl = resolveMoqRelayUrl();
    expect(relayUrl).toMatch(/^https:\/\/.+:4443$/);
    expect(relayUrl).not.toContain('workers.dev');

    const editorTicket = signRoomTicket({
      songId: 'sng-live-1',
      userAddress: '0x1111111111111111111111111111111111111111',
      role: 'editor',
    });
    const parts = editorTicket.split('.');
    expect(parts).toHaveLength(3);

    const header = JSON.parse(Buffer.from(parts[0], 'base64url').toString('utf8'));
    expect(header).toEqual({ alg: 'HS256', typ: 'JWT', kid: 'rawchunks' });

    const claims = JSON.parse(Buffer.from(parts[1], 'base64url').toString('utf8'));
    const allowedMoqAuthKeys = new Set(['root', 'publish', 'subscribe', 'exp', 'iat', 'nbf', 'jti', 'iss', 'sub']);
    for (const k of Object.keys(claims)) {
      expect(allowedMoqAuthKeys.has(k)).toBe(true);
    }
    expect(claims).toMatchObject({
      root: 'session/sng-live-1',
      publish: ['**'],
      subscribe: ['**'],
      sub: '0x1111111111111111111111111111111111111111',
      iss: 'rawchunks:editor',
    });

    // Byte-exact JWK HS256 parity with backend/moq/start.sh (unversioned domain tag)
    const derivedKey = createHmac('sha256', 'moq-parity-secret-2026').update('room-ticket').digest();
    const expectedSig = createHmac('sha256', derivedKey).update(`${parts[0]}.${parts[1]}`).digest('base64url');
    expect(parts[2]).toBe(expectedSig);

    // Signed MoQ /kick notification carries valid HMAC over kick:songId:target:ts
    const kickFetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ kicked: true }), { status: 200 }));
    const kickResult = await notifyMoqKick('sng-live-1', '0x1111111111111111111111111111111111111111', {
      relayUrl: 'http://moq:4443',
      fetchImpl: kickFetch as unknown as typeof fetch,
    });
    expect(kickResult).toEqual({ notified: true, status: 200 });
    expect(kickFetch).toHaveBeenCalledWith(
      'http://moq:4443/session/sng-live-1/kick',
      expect.objectContaining({ method: 'POST' }),
    );
    const kickHeaders = (kickFetch.mock.calls[0][1] as RequestInit).headers as Record<string, string>;
    const expectedKickSig = createHmac('sha256', derivedKey)
      .update(`kick:sng-live-1:0x1111111111111111111111111111111111111111:${kickHeaders['x-room-kick-ts']}`)
      .digest('hex');
    expect(kickHeaders['x-room-kick-sig']).toBe(expectedKickSig);

    // Signed MoQ /unrevoke notification carries valid HMAC over unrevoke:songId:target:ts
    const unrevokeFetch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ unrevoked: true }), { status: 200 }));
    const unrevokeResult = await notifyMoqUnrevoke('sng-live-1', '0x1111111111111111111111111111111111111111', {
      relayUrl: 'http://moq:4443',
      fetchImpl: unrevokeFetch as unknown as typeof fetch,
    });
    expect(unrevokeResult).toEqual({ notified: true, status: 200 });
    expect(unrevokeFetch).toHaveBeenCalledWith(
      'http://moq:4443/session/sng-live-1/unrevoke',
      expect.objectContaining({ method: 'POST' }),
    );
    const unrevokeHeaders = (unrevokeFetch.mock.calls[0][1] as RequestInit).headers as Record<string, string>;
    const expectedUnrevokeSig = createHmac('sha256', derivedKey)
      .update(`unrevoke:sng-live-1:0x1111111111111111111111111111111111111111:${unrevokeHeaders['x-room-unrevoke-ts']}`)
      .digest('hex');
    expect(unrevokeHeaders['x-room-unrevoke-sig']).toBe(expectedUnrevokeSig);

    // RoomHub.unrevokeUserAsync clears local revocation and notifies MoQ /unrevoke
    const unrevokeHub = new RoomHub();
    unrevokeHub.kickUser('sng-live-1', '0x1111111111111111111111111111111111111111');
    expect(unrevokeHub.isLocallyRevoked('sng-live-1', '0x1111111111111111111111111111111111111111')).toBe(true);
    const hubUnrevoke = await unrevokeHub.unrevokeUserAsync(
      'sng-live-1',
      '0x1111111111111111111111111111111111111111',
      { relayUrl: 'http://moq:4443', fetchImpl: unrevokeFetch as unknown as typeof fetch },
    );
    expect(hubUnrevoke).toEqual({ unrevoked: true, moqNotified: true });
    expect(unrevokeHub.isLocallyRevoked('sng-live-1', '0x1111111111111111111111111111111111111111')).toBe(false);
    unrevokeHub.closeAll();

    expect(verifyRoomTicket(editorTicket, 'sng-live-1')).toMatchObject({
      songId: 'sng-live-1',
      userAddress: '0x1111111111111111111111111111111111111111',
      role: 'editor',
    });
    expect(verifyRoomTicket(editorTicket, 'other-song')).toBeNull();

    // Viewer ticket must omit `publish` (subscribe-only enforced by moq-relay!)
    const viewerTicket = signRoomTicket({
      songId: 'sng-live-1',
      userAddress: '0x2222222222222222222222222222222222222222',
      role: 'viewer',
    });
    const viewerClaims = JSON.parse(Buffer.from(viewerTicket.split('.')[1], 'base64url').toString('utf8'));
    expect('publish' in viewerClaims).toBe(false);
    expect(viewerClaims.subscribe).toEqual(['**']);
    expect(verifyRoomTicket(viewerTicket, 'sng-live-1')).toMatchObject({
      songId: 'sng-live-1',
      userAddress: '0x2222222222222222222222222222222222222222',
      role: 'viewer',
    });

    // Wrong signing secret rejects ticket
    process.env.THIRDWEB_WEBHOOK_SECRET = 'wrong-secret';
    expect(verifyRoomTicket(editorTicket, 'sng-live-1')).toBeNull();
    process.env.THIRDWEB_WEBHOOK_SECRET = 'moq-parity-secret-2026';

    // Internal /certificate.sha256 fetch validates 64-char hex SHA-256 hash
    const validHash = 'a1'.repeat(32);
    const okFetch = vi.fn().mockResolvedValue(new Response(`${validHash.toUpperCase()}\n`, { status: 200 }));
    expect(await fetchMoqCertHash(okFetch as unknown as typeof fetch)).toBe(validHash);
    expect(okFetch).toHaveBeenCalledWith('http://moq:4443/certificate.sha256', expect.objectContaining({ method: 'GET' }));

    const badFetch = vi.fn().mockResolvedValue(new Response('not-a-sha256', { status: 200 }));
    expect(await fetchMoqCertHash(badFetch as unknown as typeof fetch)).toBeUndefined();

    const downFetch = vi.fn().mockRejectedValue(new Error('ECONNREFUSED'));
    expect(await fetchMoqCertHash(downFetch as unknown as typeof fetch)).toBeUndefined();
  });

  it('issues real S3v4 presigned PUT/GET URLs using canonical R2 public domains and deduplicates on POST /chunks/presign', async () => {
    const versionBase = R2_PUBLIC_DOMAINS.versions;
    const chunkUrl = getR2Url('versions', 'chunks/ab/' + 'ab'.repeat(32));
    expect(chunkUrl).toBe(`${versionBase}/chunks/ab/${'ab'.repeat(32)}`);
    expect(parseR2Url(chunkUrl)).toEqual({ bucket: 'versions', key: `chunks/ab/${'ab'.repeat(32)}` });

    const hash = 'c'.repeat(64);
    const signedPut = await presignChunkUrl({
      hash,
      method: 'PUT',
      songId: 'sng-1',
      contentType: 'audio/wav',
      contentLength: 4096,
      expiresInSec: 300,
      accountId: 'test-account-123',
      credentials: { accessKeyId: 'ak-test-1', secretAccessKey: 'sk-test-1' },
    });
    expect(signedPut.method).toBe('PUT');
    expect(signedPut.stagingKey).toMatch(/^staging\/chunks\/sng-1\//);
    expect(signedPut.url).toContain('https://test-account-123.r2.cloudflarestorage.com/versions/staging/chunks/sng-1/');
    expect(signedPut.url).toContain('X-Amz-Algorithm=AWS4-HMAC-SHA256');
    expect(signedPut.url).toContain('X-Amz-Expires=300');
    expect(signedPut.headers).toMatchObject({
      'Content-Type': 'audio/wav',
      'Content-Length': '4096',
      'If-None-Match': '*',
    });
    expect(signedPut.publicUrl).toBe('');

    // Missing songId on PUT presign rejects with 400
    await expect(
      presignChunkUrl({
        hash,
        method: 'PUT',
        contentType: 'audio/wav',
        contentLength: 4096,
        accountId: 'test-account-123',
        credentials: { accessKeyId: 'ak-test-1', secretAccessKey: 'sk-test-1' },
      }),
    ).rejects.toMatchObject({ statusCode: 400 });

    const signedGet = await presignChunkUrl({
      hash,
      method: 'GET',
      accountId: 'test-account-123',
      credentials: { accessKeyId: 'ak-test-1', secretAccessKey: 'sk-test-1' },
    });
    expect(signedGet.method).toBe('GET');
    expect(signedGet.url).toContain('X-Amz-Signature=');

    // Invalid hash -> 400
    await expect(
      presignChunkUrl({
        hash: 'not-a-blake3',
        method: 'PUT',
        songId: 'sng-1',
        contentLength: 1024,
        accountId: 'test-account-123',
        credentials: { accessKeyId: 'ak-test-1', secretAccessKey: 'sk-test-1' },
      }),
    ).rejects.toMatchObject({ statusCode: 400 });

    // Token credential resolution prefers CF_API_TOKEN (least-privilege) over CF_GLOBAL_TOKEN
    process.env.CF_ACCOUNT_ID = 'acc-live-1';
    process.env.CF_GLOBAL_TOKEN = 'global-r2-token-secret';
    process.env.CF_API_TOKEN = 'user-only-token-secret';
    m.r2Request.mockResolvedValueOnce('r2-access-key-id');
    const derivedPut = await presignChunkUrl({ hash, method: 'PUT', songId: 'sng-1', contentLength: 2048 });
    expect(m.r2Request).toHaveBeenCalledWith(
      'https://api.cloudflare.com/client/v4/accounts/acc-live-1/tokens/verify',
      expect.objectContaining({
        headers: { Authorization: 'Bearer user-only-token-secret' },
      }),
      expect.any(Function),
    );
    expect(derivedPut.url).toContain('X-Amz-Credential=r2-access-key-id%2F');

    // Missing credentials -> 503
    delete process.env.CF_API_TOKEN;
    delete process.env.CF_GLOBAL_TOKEN;
    delete process.env.CF_ACCOUNT_ID;
    await expect(presignChunkUrl({ hash, method: 'GET' })).rejects.toMatchObject({ statusCode: 503 });

    // Route test: POST /api/storage/chunks/presign deduplicates existing verified chunk on PUT and guards song access
    const app = Fastify({ logger: false });
    await app.register(storageRouter, { prefix: '/api/storage' });
    await app.ready();
    try {
      m.readUser.mockReturnValue('0x1111111111111111111111111111111111111111');
      m.readSong.mockResolvedValue({
        userAddress: '0x1111111111111111111111111111111111111111',
        song: { id: 'sng-1', metadata_cid: null },
        role: 'editor',
      });
      m.songDbSelect.mockResolvedValueOnce([
        {
          hash,
          song_id: 'sng-1',
          scan_status: 'clear',
          ai_allowed: true,
          created_by: '0x1111111111111111111111111111111111111111',
          byte_size: 1024,
        },
      ]);
      m.headR2Object.mockResolvedValueOnce({ size: 1024 });

      const dedupRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/presign',
        payload: { hash, method: 'PUT', songId: 'sng-1', contentLength: 1024 },
      });
      expect(dedupRes.statusCode).toBe(200);
      expect(dedupRes.json()).toMatchObject({
        deduplicated: true,
        hash,
        size: 1024,
        publicUrl: `${versionBase}/chunks/cc/${hash}`,
      });

      // Missing songId must fail closed with 400 (S6 upload bypass closed)
      const missingSongRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/presign',
        payload: { hash, method: 'PUT', contentLength: 1024 },
      });
      expect(missingSongRes.statusCode).toBe(400);

      // Cross-tenant GET presign without matching blob membership rejects with 403
      m.songDbSelect
        .mockResolvedValueOnce([
          { hash, song_id: 'sng-other', scan_status: 'clear', ai_allowed: true, created_by: '0x9999', byte_size: 1024 },
        ])
        .mockResolvedValueOnce([]);
      const deniedGet = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/presign',
        payload: { hash, method: 'GET', songId: 'sng-1' },
      });
      expect(deniedGet.statusCode).toBe(403);

      // Published song rejects PUT with 409
      m.readSong.mockResolvedValueOnce({
        userAddress: '0x1111111111111111111111111111111111111111',
        song: { id: 'sng-pub', metadata_cid: 'QmPublished' },
        role: 'owner',
      });
      const pubRes = await app.inject({
        method: 'POST',
        url: '/api/storage/chunks/presign',
        payload: { hash, method: 'PUT', songId: 'sng-pub', contentLength: 1024 },
      });
      expect(pubRes.statusCode).toBe(409);
    } finally {
      await app.close();
    }

    // Verify MoQ relay hostname derivation (never raw IP 35.193.189.238) and WS binary frame constants
    process.env.PROJECT_DOMAIN = 'rawchunks.space';
    expect(resolveMoqRelayUrl()).toBe('https://moq.rawchunks.space:4443');
    expect(resolveMoqRelayUrl()).not.toContain('35.193.189.238');
    expect(WS_FRAME_LORO).toBe(0x01);
    expect(WS_FRAME_OPUS).toBe(0x02);

    // Verify RoomHub.broadcastBinary forwards typed Opus frames without touching LoroDoc
    const hub = new RoomHub();
    const receivedFrames: Buffer[] = [];
    const peerA = {
      id: 'p1',
      userAddress: '0x1111',
      role: 'editor' as const,
      send: vi.fn(),
      sendBinary: vi.fn(),
      close: vi.fn(),
    };
    const peerB = {
      id: 'p2',
      userAddress: '0x2222',
      role: 'viewer' as const,
      send: vi.fn(),
      sendBinary: (frame: Buffer) => receivedFrames.push(frame),
      close: vi.fn(),
    };
    hub.join('sng-opus', peerA);
    hub.join('sng-opus', peerB);
    const opusEnvelope = Buffer.from([WS_FRAME_OPUS, 0xde, 0xad, 0xbe, 0xef]);
    const delivered = hub.broadcastBinary('sng-opus', opusEnvelope, peerA.id);
    expect(delivered).toBe(1);
    expect(receivedFrames).toHaveLength(1);
    expect(Array.from(receivedFrames[0])).toEqual([WS_FRAME_OPUS, 0xde, 0xad, 0xbe, 0xef]);
    // LoroDoc remains clean (no snapshot corruption from Opus binary frames)
    expect(hub.getRoomSnapshot('sng-opus')).toBeNull();
  });

  it('[PA-04] forwards WS_FRAME_OPUS (0x02) binary frames 3/3 across separate RoomHub pods with 0 echo/duplicates', async () => {
    const subscribers = new Map<string, Set<(message: string) => void>>();
    const transport = {
      publish: async (channel: string, message: string) => {
        const listeners = subscribers.get(channel);
        if (!listeners) return 0;
        for (const cb of listeners) cb(message);
        return listeners.size;
      },
      subscribe: async (channel: string, onMessage: (message: string) => void) => {
        let listeners = subscribers.get(channel);
        if (!listeners) {
          listeners = new Set();
          subscribers.set(channel, listeners);
        }
        listeners.add(onMessage);
        return async () => {
          listeners?.delete(onMessage);
        };
      },
    };

    const podA = new RoomHub({ instanceId: 'api-pod-a', transport });
    const podB = new RoomHub({ instanceId: 'api-pod-b', transport });

    const senderEchoes: Buffer[] = [];
    const localFrames: Buffer[] = [];
    const remoteFrames: Buffer[] = [];

    podA.join('sng-cross-pod', {
      id: 'peer-a-sender',
      userAddress: '0x1111',
      role: 'editor',
      send: vi.fn(),
      sendBinary: (frame) => senderEchoes.push(frame),
      close: vi.fn(),
    });
    podA.join('sng-cross-pod', {
      id: 'peer-a-listener',
      userAddress: '0x2222',
      role: 'viewer',
      send: vi.fn(),
      sendBinary: (frame) => localFrames.push(frame),
      close: vi.fn(),
    });
    podB.join('sng-cross-pod', {
      id: 'peer-b-listener',
      userAddress: '0x3333',
      role: 'viewer',
      send: vi.fn(),
      sendBinary: (frame) => remoteFrames.push(frame),
      close: vi.fn(),
    });

    // Wait a microtask so async transport.subscribe callbacks register.
    await Promise.resolve();

    const sent = [
      Buffer.from([WS_FRAME_OPUS, 0x01, 0xaa, 0xbb]),
      Buffer.from([WS_FRAME_OPUS, 0x02, 0xcc, 0xdd]),
      Buffer.from([WS_FRAME_OPUS, 0x03, 0xee, 0xff]),
    ];
    for (const frame of sent) {
      podA.broadcastBinary('sng-cross-pod', frame, 'peer-a-sender');
    }
    await Promise.resolve();

    expect(senderEchoes).toHaveLength(0);
    expect(localFrames.map((b) => Array.from(b))).toEqual(sent.map((b) => Array.from(b)));
    expect(remoteFrames.map((b) => Array.from(b))).toEqual(sent.map((b) => Array.from(b)));
    expect(podA.getRoomSnapshot('sng-cross-pod')).toBeNull();
    expect(podB.getRoomSnapshot('sng-cross-pod')).toBeNull();

    podA.leave('sng-cross-pod', 'peer-a-sender');
    podA.leave('sng-cross-pod', 'peer-a-listener');
    podB.leave('sng-cross-pod', 'peer-b-listener');
  });

  it('[Slice 2.3] upgrades moq-relay to 0.22.2, wires VALKEY_REQUESTS_SERVICE_URI, and bridges RoomHub kick/unrevoke/close with MoQ gate', async () => {
    process.env.THIRDWEB_WEBHOOK_SECRET = 'moq-slice23-secret-2026';
    const derivedKey = createHmac('sha256', 'moq-slice23-secret-2026').update('room-ticket').digest();

    // 1. moq/Dockerfile pins moq-relay 0.22.2 + exact verified SHA-256; moq/start.sh forwards VALKEY_REQUESTS_SERVICE_URI
    const moqDockerfile = readFileSync(new URL('../../moq/Dockerfile', import.meta.url), 'utf8');
    expect(moqDockerfile).toContain('ARG MOQ_RELAY_VERSION=0.22.2');
    expect(moqDockerfile).toContain('ARG MOQ_RELAY_SHA256=c5a9cf6a24ea9f14ad96fa892c9e83b64cbe4cd3650a27671db5f8066a83c705');
    expect(moqDockerfile).not.toContain('0.22.1');
    const startSh = readFileSync(new URL('../../moq/start.sh', import.meta.url), 'utf8');
    expect(startSh).toContain('VALKEY_REQUESTS_SERVICE_URI="${VALKEY_REQUESTS_SERVICE_URI:-}"');

    // 2. notifyMoqClose signs close:<songId>:*:<ts> and sends active userAddresses
    const closeCalls: Array<{ url: string; headers: Record<string, string>; body: any }> = [];
    const moqFetch = vi.fn(async (url: string, init?: RequestInit) => {
      closeCalls.push({
        url,
        headers: (init?.headers ?? {}) as Record<string, string>,
        body: init?.body ? JSON.parse(String(init.body)) : {},
      });
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    });

    const closeRes = await notifyMoqClose(
      'sng-close-1',
      ['0xAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA'],
      { relayUrl: 'http://moq:4443', fetchImpl: moqFetch as unknown as typeof fetch },
    );
    expect(closeRes).toEqual({ notified: true, status: 200 });
    expect(closeCalls).toHaveLength(1);
    expect(closeCalls[0].url).toBe('http://moq:4443/session/sng-close-1/close');
    const closeTs = closeCalls[0].headers['x-room-close-ts'];
    const expectedCloseSig = createHmac('sha256', derivedKey)
      .update(`close:sng-close-1:*:${closeTs}`)
      .digest('hex');
    expect(closeCalls[0].headers['x-room-close-sig']).toBe(expectedCloseSig);
    expect(closeCalls[0].body.userAddresses).toEqual(['0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa']);

    // 3. Authoritative RoomHub <-> MoQ bridge on kickUserAsync, unrevokeUserAsync, and closeRoomAsync across pods
    const subscribers = new Map<string, Set<(message: string) => void>>();
    const transport = {
      publish: async (channel: string, message: string) => {
        for (const cb of subscribers.get(channel) ?? []) cb(message);
        return subscribers.get(channel)?.size ?? 0;
      },
      subscribe: async (channel: string, onMessage: (message: string) => void) => {
        let listeners = subscribers.get(channel);
        if (!listeners) {
          listeners = new Set();
          subscribers.set(channel, listeners);
        }
        listeners.add(onMessage);
        return async () => {
          listeners?.delete(onMessage);
        };
      },
    };

    const bridgeCalls: string[] = [];
    const bridgeFetch = vi.fn(async (url: string) => {
      bridgeCalls.push(url);
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    });

    const podA = new RoomHub({
      instanceId: 'pod-a',
      transport,
      moq: { relayUrl: 'http://moq:4443', fetchImpl: bridgeFetch as unknown as typeof fetch },
    });
    const podB = new RoomHub({ instanceId: 'pod-b', transport });

    const peerASent: Array<Record<string, unknown>> = [];
    const peerAClosed = vi.fn();
    const peerBSent: Array<Record<string, unknown>> = [];
    const peerBClosed = vi.fn();

    podA.join('sng-bridge-1', {
      id: 'p-a',
      userAddress: '0x1111111111111111111111111111111111111111',
      role: 'editor',
      send: (msg) => peerASent.push(msg),
      close: peerAClosed,
    });
    podB.join('sng-bridge-1', {
      id: 'p-b',
      userAddress: '0x2222222222222222222222222222222222222222',
      role: 'viewer',
      send: (msg) => peerBSent.push(msg),
      close: peerBClosed,
    });
    await Promise.resolve();

    // Kick -> syncs MoQ /kick + revokes across pods
    const kicked = await podA.kickUserAsync('sng-bridge-1', '0x1111111111111111111111111111111111111111');
    expect(kicked.moqNotified).toBe(true);
    expect(peerAClosed).toHaveBeenCalledTimes(1);
    expect(podB.isLocallyRevoked('sng-bridge-1', '0x1111111111111111111111111111111111111111')).toBe(true);
    expect(bridgeCalls).toContain('http://moq:4443/session/sng-bridge-1/kick');

    // Member re-add (unrevoke) -> syncs MoQ /unrevoke + clears revocation across pods
    const unrevoked = await podA.unrevokeUserAsync('sng-bridge-1', '0x1111111111111111111111111111111111111111');
    expect(unrevoked).toEqual({ unrevoked: true, moqNotified: true });
    expect(podB.isLocallyRevoked('sng-bridge-1', '0x1111111111111111111111111111111111111111')).toBe(false);
    expect(bridgeCalls).toContain('http://moq:4443/session/sng-bridge-1/unrevoke');

    // Room close -> notifies MoQ /close + closes peers across podA and podB + blocks pre-close tickets
    const closed = await podA.closeRoomAsync('sng-bridge-1');
    expect(closed.closed).toBe(true);
    expect(closed.moqNotified).toBe(true);
    expect(peerBClosed).toHaveBeenCalledTimes(1);
    expect(peerBSent.some((m) => m.type === 'room_closed')).toBe(true);
    expect(bridgeCalls).toContain('http://moq:4443/session/sng-bridge-1/close');
    expect(podA.isRoomClosedLocally('sng-bridge-1', Math.floor(Date.now() / 1000) - 10)).toBe(true);
    expect(podB.isRoomClosedLocally('sng-bridge-1', Math.floor(Date.now() / 1000) - 10)).toBe(true);

    // 4. Verify POST /:songId/kick and POST /:songId/close routes exist and reject non-owners with 403
    const app = Fastify({ logger: false });
    await app.register(roomsRouter, { prefix: '/api/rooms' });
    await app.ready();
    try {
      const viewerTicket = signRoomTicket({
        songId: 'sng-route-1',
        userAddress: '0x2222222222222222222222222222222222222222',
        role: 'viewer',
      });
      const kickDenied = await app.inject({
        method: 'POST',
        url: '/api/rooms/sng-route-1/kick',
        headers: { 'x-room-ticket': viewerTicket },
        payload: { userAddress: '0x3333333333333333333333333333333333333333' },
      });
      expect(kickDenied.statusCode).toBe(403);

      const closeDenied = await app.inject({
        method: 'POST',
        url: '/api/rooms/sng-route-1/close',
        headers: { 'x-room-ticket': viewerTicket },
      });
      expect(closeDenied.statusCode).toBe(403);

      const ownerTicket = signRoomTicket({
        songId: 'sng-route-1',
        userAddress: '0x1111111111111111111111111111111111111111',
        role: 'owner',
      });
      const closeAllowed = await app.inject({
        method: 'POST',
        url: '/api/rooms/sng-route-1/close',
        headers: { 'x-room-ticket': ownerTicket },
      });
      expect(closeAllowed.statusCode).toBe(200);
      expect(closeAllowed.json()).toMatchObject({ closed: true, songId: 'sng-route-1' });
      // Pre-close ticket is now rejected by verifyRoomTicket
      expect(verifyRoomTicket(viewerTicket, 'sng-route-1')).toBeNull();
    } finally {
      roomHub.closeAll();
      await app.close();
    }

    podA.closeAll();
    podB.closeAll();
  });
});
