import { randomBytes } from 'node:crypto';
import Fastify from 'fastify';
import { LoroDoc } from 'loro-crdt';
import WebSocket from 'ws';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { owner, editor, viewer, outsider, malyshAddr, memberRoles, userDirectory, mocks } = vi.hoisted(() => {
  const owner = `0x${'a'.repeat(40)}`;
  const editor = `0x${'b'.repeat(40)}`;
  const viewer = `0x${'c'.repeat(40)}`;
  const outsider = `0x${'d'.repeat(40)}`;
  const malyshAddr = `0x${'e'.repeat(40)}`;
  const memberRoles = new Map<string, 'owner' | 'editor' | 'viewer'>();
  const userDirectory = [
    {
      evmAddress: owner,
      svmAddress: '8bmvfdgPYHEAyZrHQ7Zc3a6zxX2BWAvufUDcRL9jD7t3',
      nickname: 'owneruser',
      avatar: null,
    },
    {
      evmAddress: malyshAddr,
      svmAddress: '5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d',
      nickname: 'malysh',
      avatar: 'https://cdn.rawchunks.space/malysh.png',
    },
  ];
  const mocks = {
    currentUser: owner,
    getMemberRole: vi.fn(async (_songId: string, addr: string) => memberRoles.get(addr.toLowerCase()) ?? null),
    listMembers: vi.fn(async (songId: string) =>
      [...memberRoles.entries()].map(([user_address, role]) => ({ song_id: songId, user_address, role })),
    ),
    upsertMember: vi.fn(async ({ songId, userAddress, role }: any) => {
      memberRoles.set(userAddress.toLowerCase(), role);
      return { song_id: songId, user_address: userAddress.toLowerCase(), role };
    }),
    removeMember: vi.fn(async (_songId: string, userAddress: string) => memberRoles.delete(userAddress.toLowerCase())),
    getWalletPair: vi.fn(async (addr: string) => {
      const clean = addr.toLowerCase();
      return (
        userDirectory.find(
          (u) => u.evmAddress.toLowerCase() === clean || u.svmAddress === addr,
        ) ?? null
      );
    }),
    getWalletPairByAddressOrNickname: vi.fn(async (raw: string) => {
      const clean = raw.trim().replace(/^@+/, '').toLowerCase();
      return (
        userDirectory.find(
          (u) =>
            u.evmAddress.toLowerCase() === clean ||
            u.svmAddress === raw.trim() ||
            u.nickname.toLowerCase() === clean,
        ) ?? null
      );
    }),
    getWalletPairsByAddresses: vi.fn(async (addrs: string[]) => {
      const set = new Set(addrs.map((a) => a.toLowerCase()));
      return userDirectory.filter((u) => set.has(u.evmAddress.toLowerCase()));
    }),
  };
  return { owner, editor, viewer, outsider, malyshAddr, memberRoles, userDirectory, mocks };
});

vi.mock('../../databases/guard.js', () => ({
  readUser: () => mocks.currentUser,
}));
vi.mock('../../databases/dag.js', () => ({
  getMemberRole: mocks.getMemberRole,
  listMembers: mocks.listMembers,
  upsertMember: mocks.upsertMember,
  removeMember: mocks.removeMember,
}));
vi.mock('../../databases/users.js', () => ({
  getWalletPair: mocks.getWalletPair,
  getWalletPairByAddressOrNickname: mocks.getWalletPairByAddressOrNickname,
  getWalletPairsByAddresses: mocks.getWalletPairsByAddresses,
}));

import {
  RoomHub,
  WS_FRAME_LORO_CHUNK,
  roomHub,
  roomsRouter,
  signRoomTicket,
  verifyRoomTicket,
  type PeerLeaseStore,
  type Store,
  type StreamStore,
} from '../../broker/rooms.js';

function encodeLoroChunkFrame(
  transferId: number,
  chunkIndex: number,
  chunkCount: number,
  payload: Uint8Array,
): Buffer {
  const buf = Buffer.allocUnsafe(9 + payload.byteLength);
  buf[0] = WS_FRAME_LORO_CHUNK;
  buf.writeUInt32BE(transferId, 1);
  buf.writeUInt16BE(chunkIndex, 5);
  buf.writeUInt16BE(chunkCount, 7);
  buf.set(payload, 9);
  return buf;
}

function createMemoryLeaseStore(): PeerLeaseStore {
  const leases = new Map<string, { songId: string; userAddress: string; role: 'owner' | 'editor' | 'viewer'; expiresAt: number }>();
  let nextPeer = 100n;
  return {
    async mint({ songId, userAddress, role, ttlMs }) {
      const peerId = String(nextPeer++);
      const expiresAt = Date.now() + ttlMs;
      leases.set(`${songId}:${peerId}`, { songId, userAddress: userAddress.toLowerCase(), role, expiresAt });
      return { songId, peerId, userAddress: userAddress.toLowerCase(), role, expiresAt };
    },
    async verify({ songId, peerId, userAddress, role }) {
      const entry = leases.get(`${songId}:${peerId}`);
      if (!entry || entry.expiresAt < Date.now()) return false;
      return entry.userAddress === userAddress.toLowerCase() && entry.role === role;
    },
    async revokeUser(songId, userAddress) {
      const lower = userAddress.toLowerCase();
      for (const [k, v] of leases.entries()) {
        if (v.songId === songId && v.userAddress === lower) leases.delete(k);
      }
    },
    async revokeRoom(songId) {
      for (const [k, v] of leases.entries()) {
        if (v.songId === songId) leases.delete(k);
      }
    },
  };
}

function makeLoroUpdateB64(peerId: bigint, key: string, value: string): string {
  const doc = new LoroDoc();
  doc.setPeerId(peerId);
  doc.getMap('meta').set(key, value);
  const bytes = doc.export({ mode: 'update' });
  doc.free();
  return Buffer.from(bytes).toString('base64');
}

beforeEach(() => {
  vi.stubEnv('THIRDWEB_WEBHOOK_SECRET', 'test-room-secret-0123456789abcdef');
  memberRoles.clear();
  memberRoles.set(owner, 'owner');
  memberRoles.set(editor, 'editor');
  memberRoles.set(viewer, 'viewer');
  mocks.currentUser = owner;
  roomHub.closeAll();
  roomHub.setLeaseStore(createMemoryLeaseStore());
});

afterEach(() => {
  roomHub.closeAll();
  roomHub.setLeaseStore();
  vi.unstubAllEnvs();
});

describe('Collaboration rooms: tickets, RBAC, Loro CRDT relay, presence & WebSocket', () => {
  it('signs and verifies room tickets and rejects tampered, expired, or wrong-song tickets', () => {
    const ticket = signRoomTicket({ songId: 'song-1', userAddress: editor, role: 'editor' });
    expect(verifyRoomTicket(ticket, 'song-1')).toMatchObject({ songId: 'song-1', userAddress: editor, role: 'editor' });
    expect(verifyRoomTicket(ticket, 'song-2')).toBeNull();
    expect(verifyRoomTicket(`${ticket}tamper`, 'song-1')).toBeNull();

    const expired = signRoomTicket({ songId: 'song-1', userAddress: editor, role: 'editor' }, -1000);
    expect(verifyRoomTicket(expired, 'song-1')).toBeNull();
  });

  it('enforces room RBAC, relays/replays Loro updates, rejects viewer writes, and tracks presence over REST', async () => {
    const app = Fastify();
    await app.register(roomsRouter, { prefix: '/api/rooms' });
    await app.ready();

    try {
      // Owner mints ticket
      const ownerTicketRes = await app.inject({ method: 'POST', url: '/api/rooms/song-1/ticket' });
      expect(ownerTicketRes.statusCode).toBe(201);
      const ownerTicket = ownerTicketRes.json().ticket;

      // Outsider blocked with 403
      mocks.currentUser = outsider;
      const denied = await app.inject({ method: 'POST', url: '/api/rooms/song-1/ticket' });
      expect(denied.statusCode).toBe(403);

      // Viewer ticket cannot write Loro updates (403), but CAN update presence
      mocks.currentUser = viewer;
      const viewerTicket = (await app.inject({ method: 'POST', url: '/api/rooms/song-1/ticket' })).json().ticket;
      const viewerWrite = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/updates',
        headers: { 'x-room-ticket': viewerTicket },
        payload: { updateB64: Buffer.from('delta-1').toString('base64') },
      });
      expect(viewerWrite.statusCode).toBe(403);

      const viewerPresence = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/presence',
        headers: { 'x-room-ticket': viewerTicket },
        payload: { clientId: 'v-1', cursorSec: 12.5, trackId: 'tr-1', playing: true },
      });
      expect(viewerPresence.statusCode).toBe(200);

      // Owner writes two valid Loro CRDT updates and replays since=1 (corrupt payload rejected 400)
      const ownerTicketJson = ownerTicketRes.json();
      const ownerPeerId = BigInt(ownerTicketJson.peerId ?? '100');
      const corruptRes = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/updates',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { updateB64: Buffer.from('loro-op-1').toString('base64'), clientId: 'o-1' },
      });
      expect(corruptRes.statusCode).toBe(400);

      const ownerDoc = new LoroDoc();
      ownerDoc.setPeerId(ownerPeerId);
      ownerDoc.getMap('meta').set('k1', 'v1');
      const u1Bytes = ownerDoc.export({ mode: 'update' });
      const vv1 = ownerDoc.version();
      const u1 = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/updates',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { updateB64: Buffer.from(u1Bytes).toString('base64'), clientId: 'o-1' },
      });
      expect(u1.statusCode).toBe(200);
      expect(u1.json().seq).toBe(1);

      ownerDoc.getMap('meta').set('k2', 'v2');
      const u2Bytes = ownerDoc.export({ mode: 'update', from: vv1 });
      ownerDoc.free();
      const u2 = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/updates',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { updateB64: Buffer.from(u2Bytes).toString('base64'), clientId: 'o-1' },
      });
      expect(u2.statusCode).toBe(200);
      expect(u2.json().seq).toBe(2);

      const replay = await app.inject({
        method: 'GET',
        url: '/api/rooms/song-1/updates?since=1',
        headers: { 'x-room-ticket': viewerTicket },
      });
      expect(replay.statusCode).toBe(200);
      expect(replay.json().updates).toHaveLength(1);
      expect(replay.json().updates[0].seq).toBe(2);

      // Membership management: editor cannot add members (403); owner can add & remove
      const editorTicket = signRoomTicket({ songId: 'song-1', userAddress: editor, role: 'editor' });
      const badAdd = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/members',
        headers: { 'x-room-ticket': editorTicket },
        payload: { userAddress: outsider, role: 'viewer' },
      });
      expect(badAdd.statusCode).toBe(403);

      const goodAdd = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/members',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { userAddress: outsider, role: 'editor' },
      });
      expect(goodAdd.statusCode).toBe(201);
      expect(memberRoles.get(outsider)).toBe('editor');

      const goodDel = await app.inject({
        method: 'DELETE',
        url: `/api/rooms/song-1/members/${outsider}`,
        headers: { 'x-room-ticket': ownerTicket },
      });
      expect(goodDel.statusCode).toBe(200);
      expect(goodDel.json().removed).toBe(true);

      // Add collaborator by short username (users DB lookup) and enrich member list with nickname
      const byUsername = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/members',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { userAddress: 'malysh', role: 'editor' },
      });
      expect(byUsername.statusCode).toBe(201);
      expect(byUsername.json().member).toMatchObject({
        user_address: malyshAddr,
        role: 'editor',
        nickname: 'malysh',
      });

      const listed = await app.inject({
        method: 'GET',
        url: '/api/rooms/song-1/members',
        headers: { 'x-room-ticket': ownerTicket },
      });
      expect(listed.statusCode).toBe(200);
      expect(listed.json().role).toBe('owner');
      expect(listed.json().members).toEqual(
        expect.arrayContaining([
          expect.objectContaining({ user_address: malyshAddr, nickname: 'malysh', role: 'editor' }),
        ]),
      );

      // Unknown username returns clean 404 (not raw Zod JSON)
      const unknownUser = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/members',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { userAddress: 'nope', role: 'editor' },
      });
      expect(unknownUser.statusCode).toBe(404);
      expect(unknownUser.json().error).toBe('User "nope" not found');

      // Blank input returns clean 400 message (not raw Zod JSON array)
      const blankUser = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/members',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { userAddress: '   ', role: 'editor' },
      });
      expect(blankUser.statusCode).toBe(400);
      expect(blankUser.json().error).toBe('Enter a wallet address or username');

      // Owner cannot downgrade themselves via username or wallet
      const selfInvite = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/members',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { userAddress: '@owneruser', role: 'viewer' },
      });
      expect(selfInvite.statusCode).toBe(400);

      // Remove collaborator by username
      const delByUsername = await app.inject({
        method: 'DELETE',
        url: '/api/rooms/song-1/members/malysh',
        headers: { 'x-room-ticket': ownerTicket },
      });
      expect(delByUsername.statusCode).toBe(200);
      expect(delByUsername.json()).toMatchObject({ removed: true, userAddress: malyshAddr });
    } finally {
      await app.close();
    }
  });

  it('relays live Loro CRDT updates and cursor presence between WebSocket peers and blocks viewer WS mutations', async () => {
    const app = Fastify();
    await app.register(roomsRouter, { prefix: '/api/rooms' });
    const address = await app.listen({ port: 0, host: '127.0.0.1' });
    const wsBase = address.replace(/^http/, 'ws');

    mocks.currentUser = editor;
    const editorTicketRes = await app.inject({ method: 'POST', url: '/api/rooms/song-ws/ticket' });
    expect(editorTicketRes.statusCode).toBe(201);
    const { ticket: editorTicket, peerId: editorPeerId } = editorTicketRes.json();

    mocks.currentUser = viewer;
    const viewerTicketRes = await app.inject({ method: 'POST', url: '/api/rooms/song-ws/ticket' });
    expect(viewerTicketRes.statusCode).toBe(201);
    const { ticket: viewerTicket } = viewerTicketRes.json();

    const recv = (ws: WebSocket) =>
      new Promise<any>((resolve, reject) => {
        ws.once('message', (data) => resolve(JSON.parse(String(data))));
        ws.once('error', reject);
      });

    const wsEditor = new WebSocket(`${wsBase}/api/rooms/song-ws/ws?clientId=ed-1`, ['room', `ticket.${editorTicket}`]);
    const wsViewer = new WebSocket(`${wsBase}/api/rooms/song-ws/ws?clientId=vw-1`, ['room', `ticket.${viewerTicket}`]);

    try {
      const helloEditor = await recv(wsEditor);
      expect(helloEditor.type).toBe('hello');
      const helloViewer = await recv(wsViewer);
      expect(helloViewer.type).toBe('hello');

      // Drain member_joined on editor if already arrived
      const viewerNext = recv(wsViewer);
      const editorAck = new Promise<any>((resolve) => {
        const onMsg = (raw: WebSocket.RawData) => {
          const parsed = JSON.parse(String(raw));
          if (parsed.type === 'ack') {
            wsEditor.off('message', onMsg);
            resolve(parsed);
          }
        };
        wsEditor.on('message', onMsg);
      });

      const deltaB64 = makeLoroUpdateB64(BigInt(editorPeerId), 'track', 'lead');
      wsEditor.send(JSON.stringify({ type: 'loro_update', updateB64: deltaB64, version: 'v1' }));

      const [ack, relayed] = await Promise.all([editorAck, viewerNext]);
      expect(ack).toEqual({ type: 'ack', seq: 1 });
      expect(relayed).toMatchObject({ type: 'loro_update', seq: 1, updateB64: deltaB64, clientId: 'ed-1' });

      // Viewer attempting WS loro_update gets 403 error frame
      const viewerErr = recv(wsViewer);
      wsViewer.send(JSON.stringify({ type: 'loro_update', updateB64: deltaB64 }));
      expect(await viewerErr).toMatchObject({ type: 'error', code: 403 });
    } finally {
      wsEditor.close();
      wsViewer.close();
      await app.close();
    }
  });

  it('B-R4: blocks POST /:songId/ticket with 403 for a kicked/revoked member and restores access after unrevoke', async () => {
    const app = Fastify();
    await app.register(roomsRouter, { prefix: '/api/rooms' });
    await app.ready();

    try {
      // 1. Editor mints ticket normally before being kicked
      mocks.currentUser = editor;
      const beforeKick = await app.inject({ method: 'POST', url: '/api/rooms/song-kick/ticket' });
      expect(beforeKick.statusCode).toBe(201);

      // 2. Owner kicks editor (editor still remains in memberRoles DB until removed/unrevoked)
      mocks.currentUser = owner;
      const ownerTicket = (await app.inject({ method: 'POST', url: '/api/rooms/song-kick/ticket' })).json().ticket;
      const kickRes = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-kick/kick',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { userAddress: editor },
      });
      expect(kickRes.statusCode).toBe(200);
      expect(kickRes.json().kicked).toBe(true);

      // 3. Revoked editor is blocked from minting a fresh ticket with HTTP 403
      mocks.currentUser = editor;
      const blockedTicket = await app.inject({ method: 'POST', url: '/api/rooms/song-kick/ticket' });
      expect(blockedTicket.statusCode).toBe(403);
      expect(blockedTicket.json().error).toBe('Your access to this studio room has been revoked');

      // 4. Re-inviting editor unrevokes them so ticket minting succeeds again
      mocks.currentUser = owner;
      const reinvite = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-kick/members',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { userAddress: editor, role: 'editor' },
      });
      expect(reinvite.statusCode).toBe(201);

      mocks.currentUser = editor;
      const afterUnrevoke = await app.inject({ method: 'POST', url: '/api/rooms/song-kick/ticket' });
      expect(afterUnrevoke.statusCode).toBe(201);
    } finally {
      await app.close();
    }
  });

  it('P1-SEC-03: queries Valkey authoritatively before localRevocations/closedRooms across 2 RoomHub pods with 0 WS peers', async () => {
    const kv = new Map<string, string>();
    let failMget = false;
    const sharedStore: Store = {
      mget: async (...keys: string[]) => {
        if (failMget) throw new Error('Valkey transient ECONNRESET');
        return keys.map((k) => kv.get(k) ?? null);
      },
      set: async (key: string, value: string) => {
        kv.set(key, value);
        return 'OK';
      },
      del: async (...keys: string[]) => {
        let removed = 0;
        for (const k of keys) {
          if (kv.delete(k)) removed += 1;
        }
        return removed;
      },
    };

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

    const podA = new RoomHub({ instanceId: 'api-pod-a', transport, store: sharedStore });
    const podB = new RoomHub({ instanceId: 'api-pod-b', transport, store: sharedStore });
    const songId = 'song-moq-unrevoke';

    try {
      // Native MoQ room: 0 WS peers on both pods -> neither pod is subscribed to room:events:${songId}
      expect(podA.peerCount(songId)).toBe(0);
      expect(podB.peerCount(songId)).toBe(0);

      // 1. Kick hits Pod A -> writes Valkey revocation + populates Pod A localRevocations
      await podA.kickUserAsync(songId, editor);
      expect(podA.isLocallyRevoked(songId, editor)).toBe(true);
      expect(kv.has(`room:revoked:${songId}:${editor}`)).toBe(true);
      expect(await podA.isRevokedAsync(songId, editor)).toBe(true);
      expect(await podB.isRevokedAsync(songId, editor)).toBe(true);

      // 2. Re-invite / unrevoke hits Pod B -> clears Valkey + publishes unrevoke (missed by Pod A with 0 WS peers!)
      await podB.unrevokeUserAsync(songId, editor);
      expect(kv.has(`room:revoked:${songId}:${editor}`)).toBe(false);
      expect(podB.isLocallyRevoked(songId, editor)).toBe(false);
      // Confirm Pod A still holds the stale local entry prior to isRevokedAsync
      expect(podA.isLocallyRevoked(songId, editor)).toBe(true);

      // 3. Pod A checks isRevokedAsync -> queries Valkey FIRST, sees unrevoke, returns false AND clears localRevocations!
      expect(await podA.isRevokedAsync(songId, editor)).toBe(false);
      expect(podA.isLocallyRevoked(songId, editor)).toBe(false);

      // 4. Stale local closedRooms entry is also reconciled authoritatively against Valkey
      const preCloseIat = Math.floor(Date.now() / 1000) - 5;
      await podA.closeRoomAsync(songId);
      expect(podA.isRoomClosedLocally(songId, preCloseIat)).toBe(true);
      expect(await podA.isRevokedAsync(songId, editor, preCloseIat)).toBe(true);

      kv.delete(`room:revoked:${songId}:*`);
      expect(await podA.isRevokedAsync(songId, editor, preCloseIat)).toBe(false);
      expect(podA.isRoomClosedLocally(songId, preCloseIat)).toBe(false);

      // 5. On Valkey error, isRevokedAsync safely falls back to localRevocations (fail-closed)
      await podA.kickUserAsync(songId, viewer);
      expect(podA.isLocallyRevoked(songId, viewer)).toBe(true);
      failMget = true;
      expect(await podA.isRevokedAsync(songId, viewer)).toBe(true);
    } finally {
      podA.closeAll();
      podB.closeAll();
    }
  });

  it('Wave 1: cold-join hydrates snapshot + XRANGE before stream consumer and multiplexes rooms on ONE reconnecting stream reader', async () => {
    const kv = new Map<string, string>();
    const seqCounters = new Map<string, number>();
    const streams = new Map<string, Array<[string, string[]]>>();
    const groups = new Map<string, { startId: string; lastDeliveredIndex: number }>();
    let duplicateCalls = 0;
    let transientErrorsLeft = 1;
    let xreadCalls = 0;

    const createStreamStore = (): StreamStore => {
      const store: StreamStore = {
        async get(key) {
          return kv.get(key) ?? null;
        },
        async set(key, value) {
          kv.set(key, value);
          return 'OK';
        },
        async incr(key) {
          const next = (seqCounters.get(key) ?? 0) + 1;
          seqCounters.set(key, next);
          return next;
        },
        async expire() {
          return 1;
        },
        async xadd(key, ...rest) {
          const arr = streams.get(key) ?? [];
          streams.set(key, arr);
          const id = `${arr.length + 1}-0`;
          const starIdx = rest.indexOf('*');
          const fields = starIdx >= 0 ? rest.slice(starIdx + 1) : rest;
          arr.push([id, fields]);
          return id;
        },
        async xrange(key) {
          return [...(streams.get(key) ?? [])];
        },
        async xgroup(...args) {
          const op = String(args[0] || '').toUpperCase();
          if (op === 'CREATE') {
            const [, streamKey, groupName, startId] = args;
            const gKey = `${streamKey}:${groupName}`;
            const entries = streams.get(streamKey) ?? [];
            let lastDeliveredIndex = entries.length - 1;
            if (startId && startId !== '$') {
              const foundIdx = entries.findIndex(([eid]) => eid === startId);
              if (foundIdx >= 0) lastDeliveredIndex = foundIdx;
            }
            if (!groups.has(gKey)) {
              groups.set(gKey, { startId: startId || '$', lastDeliveredIndex });
            }
            return 'OK';
          }
          if (op === 'DESTROY') {
            const [, streamKey, groupName] = args;
            groups.delete(`${streamKey}:${groupName}`);
            return 1;
          }
          return 'OK';
        },
        async xreadgroup(...args) {
          xreadCalls += 1;
          if (transientErrorsLeft > 0) {
            transientErrorsLeft -= 1;
            throw new Error('Transient Valkey stream disconnect');
          }
          const groupName = String(args[1]);
          const streamsIdx = args.indexOf('STREAMS');
          const rest = args.slice(streamsIdx + 1);
          const half = Math.floor(rest.length / 2);
          const keys = rest.slice(0, half).map(String);
          const out: Array<[string, Array<[string, string[]]>]> = [];
          for (const key of keys) {
            const gKey = `${key}:${groupName}`;
            const g = groups.get(gKey);
            const entries = streams.get(key) ?? [];
            if (!g) continue;
            const nextEntries = entries.slice(g.lastDeliveredIndex + 1);
            if (nextEntries.length > 0) {
              g.lastDeliveredIndex = entries.length - 1;
              out.push([key, nextEntries]);
            }
          }
          if (out.length > 0) return out;
          await new Promise((r) => setTimeout(r, 15));
          return null;
        },
        async xack() {
          return 1;
        },
        duplicate() {
          duplicateCalls += 1;
          return {
            ...store,
            async quit() {},
            disconnect() {},
            on() {},
          };
        },
      };
      return store;
    };

    const sharedStream = createStreamStore();
    const sharedLeaseStore = createMemoryLeaseStore();
    const podA = new RoomHub({ instanceId: 'pod-a', streamStore: sharedStream, leaseStore: sharedLeaseStore });
    const podB = new RoomHub({ instanceId: 'pod-b', streamStore: sharedStream, leaseStore: sharedLeaseStore });

    try {
      const songId = 'song-cold-hydrate';
      const ownerLease = await podA.mintPeerLease({ songId, userAddress: owner, role: 'owner', ttlMs: 60_000 });
      const editorLease = await podB.mintPeerLease({ songId, userAddress: editor, role: 'editor', ttlMs: 60_000 });

      // Pod A authors 2 sequential ops + compacts snapshot
      const docA = new LoroDoc();
      docA.setPeerId(BigInt(ownerLease.peerId));
      docA.getMap('meta').set('title', 'From Pod A');
      const u1 = Buffer.from(docA.export({ mode: 'update' })).toString('base64');
      const vv1 = docA.version();
      docA.getMap('meta').set('bpm', 128);
      const u2 = Buffer.from(docA.export({ mode: 'update', from: vv1 })).toString('base64');
      docA.free();

      await podA.applyLoroUpdateAsync({
        songId,
        userAddress: owner,
        role: 'owner',
        clientId: 'a-1',
        peerId: ownerLease.peerId,
        updateB64: u1,
      });
      podA.compactRoom(songId);
      await podA.applyLoroUpdateAsync({
        songId,
        userAddress: owner,
        role: 'owner',
        clientId: 'a-1',
        peerId: ownerLease.peerId,
        updateB64: u2,
      });

      // Cold-join Pod B: MUST hydrate BOTH snapshot ('title') AND post-snapshot XRANGE ('bpm')!
      await podB.ensureRoomHydrated(songId);
      const podBSnap = await podB.getRoomSnapshotAsync(songId);
      expect(podBSnap).not.toBeNull();
      const verifyDoc = new LoroDoc();
      verifyDoc.import(Buffer.from(podBSnap!.snapshotB64, 'base64'));
      expect(verifyDoc.getMap('meta').get('title')).toBe('From Pod A');
      expect(verifyDoc.getMap('meta').get('bpm')).toBe(128);
      verifyDoc.free();

      // Consumer group on Pod B MUST have started at lastStreamId ('2-0'), NOT '$'
      expect(groups.get(`room:ops:${songId}:pod-pod-b`)?.startId).toBe('2-0');

      // Pod B joins 2 MORE rooms -> STILL strictly 1 shared duplicate() connection on Pod B (not 3)!
      const dupsBeforeExtra = duplicateCalls;
      await podB.ensureRoomHydrated('song-mux-2');
      await podB.ensureRoomHydrated('song-mux-3');
      // Allow multiplexed loop to recover from transient error and deliver a live Pod A -> Pod B op
      const receivedOnB: Array<Record<string, unknown>> = [];
      podB.join(songId, {
        id: 'peer-b-1',
        userAddress: editor,
        role: 'editor',
        peerId: editorLease.peerId,
        send: (ev) => receivedOnB.push(ev),
        close: () => {},
      });

      const docA2 = new LoroDoc();
      docA2.import(Buffer.from(podBSnap!.snapshotB64, 'base64'));
      docA2.setPeerId(BigInt(ownerLease.peerId));
      const vvBefore3 = docA2.version();
      docA2.getMap('meta').set('key', 'F minor');
      const u3 = Buffer.from(docA2.export({ mode: 'update', from: vvBefore3 })).toString('base64');
      docA2.free();

      await podA.applyLoroUpdateAsync({
        songId,
        userAddress: owner,
        role: 'owner',
        clientId: 'a-1',
        peerId: ownerLease.peerId,
        updateB64: u3,
      });

      // Wait up to 1.5s for shared reader to reconnect after transient error and fan out u3 to Pod B
      const deadline = Date.now() + 1500;
      while (Date.now() < deadline && !receivedOnB.some((ev) => ev.type === 'loro_update' && ev.seq === 3)) {
        await new Promise((r) => setTimeout(r, 25));
      }
      expect(receivedOnB.some((ev) => ev.type === 'loro_update' && ev.seq === 3)).toBe(true);
      expect(xreadCalls).toBeGreaterThanOrEqual(2);
      // Pod B opened at most 1 duplicate for the reconnect (NOT 3 per-room connections!)
      expect(duplicateCalls - dupsBeforeExtra).toBeLessThanOrEqual(1);
    } finally {
      podA.closeAll();
      podB.closeAll();
    }
  });

  it('Wave 1: blocks PeerID hijacking over session-JWT POST /updates (active, expired, or unminted PeerID)', async () => {
    // Custom lease store where we can manually expire an owner lease
    const leases = new Map<string, { songId: string; userAddress: string; role: 'owner' | 'editor' | 'viewer'; expiresAt: number }>();
    let seqPeer = 500n;
    roomHub.setLeaseStore({
      async mint({ songId, userAddress, role, ttlMs }) {
        const peerId = String(seqPeer++);
        const expiresAt = Date.now() + ttlMs;
        leases.set(`${songId}:${peerId}`, { songId, userAddress: userAddress.toLowerCase(), role, expiresAt });
        return { songId, peerId, userAddress: userAddress.toLowerCase(), role, expiresAt };
      },
      async verify({ songId, peerId, userAddress, role }) {
        const entry = leases.get(`${songId}:${peerId}`);
        if (!entry || entry.expiresAt <= Date.now()) return false;
        return entry.userAddress === userAddress.toLowerCase() && entry.role === role;
      },
      async revokeUser() {},
      async revokeRoom() {},
    });

    const app = Fastify();
    await app.register(roomsRouter, { prefix: '/api/rooms' });
    await app.ready();

    try {
      mocks.currentUser = owner;
      const ownerTicketRes = await app.inject({ method: 'POST', url: '/api/rooms/song-hijack/ticket' });
      expect(ownerTicketRes.statusCode).toBe(201);
      const ownerPeerId = String(ownerTicketRes.json().peerId);

      // Editor uses session auth (NO x-room-ticket -> identity.peerId === undefined) and tries to forge Owner's active PeerID
      mocks.currentUser = editor;
      const forgeActive = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-hijack/updates',
        payload: { updateB64: makeLoroUpdateB64(BigInt(ownerPeerId), 'hijack', 'active') },
      });
      expect(forgeActive.statusCode).toBe(403);

      // Expire Owner's lease -> Editor STILL gets 403 trying to hijack Owner's expired PeerID!
      const ownerEntry = leases.get(`song-hijack:${ownerPeerId}`)!;
      ownerEntry.expiresAt = Date.now() - 5_000;
      const forgeExpired = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-hijack/updates',
        payload: { updateB64: makeLoroUpdateB64(BigInt(ownerPeerId), 'hijack', 'expired') },
      });
      expect(forgeExpired.statusCode).toBe(403);

      // Editor tries an unminted random PeerID -> 403!
      const forgeUnminted = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-hijack/updates',
        payload: { updateB64: makeLoroUpdateB64(99999999n, 'hijack', 'unminted') },
      });
      expect(forgeUnminted.statusCode).toBe(403);

      // Editor mints their OWN lease -> valid update succeeds with 200!
      const editorTicketRes = await app.inject({ method: 'POST', url: '/api/rooms/song-hijack/ticket' });
      const editorPeerId = String(editorTicketRes.json().peerId);
      const legit = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-hijack/updates',
        payload: { updateB64: makeLoroUpdateB64(BigInt(editorPeerId), 'legit', 'ok') },
      });
      expect(legit.statusCode).toBe(200);
    } finally {
      await app.close();
    }
  });

  it('Wave 1: enforces WS_FRAME_LORO_CHUNK (0x03) wire contract, >2 MiB reassembly, concurrency/TTL/size caps, and WS hardening (heartbeat, expiry, rate limit)', async () => {
    const app = Fastify();
    await app.register(roomsRouter, {
      prefix: '/api/rooms',
      wsHeartbeatMs: 80,
      wsRateLimitMax: 4,
      wsRateLimitWindowMs: 5_000,
      wsChunkTtlMs: 90,
    });
    const address = await app.listen({ port: 0, host: '127.0.0.1' });
    const wsBase = address.replace(/^http/, 'ws');

    mocks.currentUser = editor;
    const editorTicketRes = await app.inject({ method: 'POST', url: '/api/rooms/song-chunk/ticket' });
    const { ticket: editorTicket, peerId: editorPeerId } = editorTicketRes.json();

    mocks.currentUser = viewer;
    const viewerTicketRes = await app.inject({ method: 'POST', url: '/api/rooms/song-chunk/ticket' });
    const { ticket: viewerTicket } = viewerTicketRes.json();

    const waitMsg = (ws: WebSocket, pred: (m: any) => boolean, timeoutMs = 3_000) =>
      new Promise<any>((resolve, reject) => {
        const timer = setTimeout(() => {
          ws.off('message', onMsg);
          reject(new Error('Timed out waiting for WS message'));
        }, timeoutMs);
        const onMsg = (raw: WebSocket.RawData) => {
          const parsed = JSON.parse(String(raw));
          if (pred(parsed)) {
            clearTimeout(timer);
            ws.off('message', onMsg);
            resolve(parsed);
          }
        };
        ws.on('message', onMsg);
      });

    const wsEditor = new WebSocket(`${wsBase}/api/rooms/song-chunk/ws?clientId=ed-c`, ['room', `ticket.${editorTicket}`]);
    const wsViewer = new WebSocket(`${wsBase}/api/rooms/song-chunk/ws?clientId=vw-c`, ['room', `ticket.${viewerTicket}`]);

    try {
      await Promise.all([
        waitMsg(wsEditor, (m) => m.type === 'hello'),
        waitMsg(wsViewer, (m) => m.type === 'hello'),
      ]);

      // 1. Out-of-order 0x03 multi-chunk Loro update reassembles & relays through 6-step gate
      const doc = new LoroDoc();
      doc.setPeerId(BigInt(editorPeerId));
      doc.getMap('meta').set('section', 'chorus');
      const rawLoro1 = doc.export({ mode: 'update' });
      const mid = Math.floor(rawLoro1.byteLength / 2);
      const ack1P = waitMsg(wsEditor, (m) => m.type === 'ack' && m.transferId === 42);
      const rel1P = waitMsg(wsViewer, (m) => m.type === 'loro_update' && m.seq === 1);
      // Send chunk 1 BEFORE chunk 0
      wsEditor.send(encodeLoroChunkFrame(42, 1, 2, rawLoro1.subarray(mid)));
      wsEditor.send(encodeLoroChunkFrame(42, 0, 2, rawLoro1.subarray(0, mid)));
      const [ack1, rel1] = await Promise.all([ack1P, rel1P]);
      expect(ack1).toEqual({ type: 'ack', seq: 1, transferId: 42 });
      expect(rel1.seq).toBe(1);

      // 2. Corrupt reassembled 0x03 payload rejected with 400 (never advances seq)
      const corruptBytes = Buffer.from('not-a-valid-loro-payload-at-all');
      const corruptErrP = waitMsg(wsEditor, (m) => m.type === 'error' && m.code === 400);
      wsEditor.send(encodeLoroChunkFrame(43, 0, 2, corruptBytes.subarray(0, 12)));
      wsEditor.send(encodeLoroChunkFrame(43, 1, 2, corruptBytes.subarray(12)));
      expect((await corruptErrP).code).toBe(400);

      // 3. Viewer 0x03 frame rejected immediately with 403
      const viewerErrP = waitMsg(wsViewer, (m) => m.type === 'error' && m.code === 403);
      wsViewer.send(encodeLoroChunkFrame(44, 0, 1, rawLoro1));
      expect((await viewerErrP).code).toBe(403);

      // 4. Max 4 concurrent transfers/socket -> 5th returns 429; after 90ms TTL eviction, 5th succeeds!
      for (let tid = 100; tid < 104; tid++) {
        wsEditor.send(encodeLoroChunkFrame(tid, 0, 2, Buffer.from([1, 2, 3, 4])));
      }
      const tooManyP = waitMsg(wsEditor, (m) => m.type === 'error' && m.code === 429);
      wsEditor.send(encodeLoroChunkFrame(104, 0, 2, Buffer.from([1, 2, 3, 4])));
      expect((await tooManyP).code).toBe(429);

      // Wait > wsChunkTtlMs (90ms) so stale transfers 100..103 evict
      await new Promise((r) => setTimeout(r, 140));
      const vv1 = doc.version();
      doc.getMap('meta').set('section2', 'bridge');
      const rawLoro2 = doc.export({ mode: 'update', from: vv1 });
      const ackAfterEvictP = waitMsg(wsEditor, (m) => m.type === 'ack' && m.transferId === 105);
      wsEditor.send(encodeLoroChunkFrame(105, 0, 1, rawLoro2));
      expect(await ackAfterEvictP).toEqual({ type: 'ack', seq: 2, transferId: 105 });

      // 4b. Real > 2 MiB incompressible Loro update split across 3 <=1 MiB 0x03 chunks reassembles & passes all 6 admission checks
      const vv2 = doc.version();
      const blobsMap = doc.getMap('blobs');
      for (let i = 0; i < 40; i++) {
        blobsMap.set(`chunk_${i}`, randomBytes(32_000).toString('hex'));
      }
      const largeLoro = doc.export({ mode: 'update', from: vv2 });
      doc.free();
      expect(largeLoro.byteLength).toBeGreaterThan(2 * 1024 * 1024);
      const sliceSize = 1024 * 1024;
      const largeCount = Math.ceil(largeLoro.byteLength / sliceSize);
      const ackLargeP = waitMsg(wsEditor, (m) => m.type === 'ack' && m.transferId === 106, 5_000);
      const relLargeP = waitMsg(wsViewer, (m) => m.type === 'loro_update' && m.seq === 3, 5_000);
      for (let i = 0; i < largeCount; i++) {
        const part = largeLoro.subarray(i * sliceSize, Math.min(largeLoro.byteLength, (i + 1) * sliceSize));
        wsEditor.send(encodeLoroChunkFrame(106, i, largeCount, part));
      }
      const [ackLarge, relLarge] = await Promise.all([ackLargeP, relLargeP]);
      expect(ackLarge).toEqual({ type: 'ack', seq: 3, transferId: 106 });
      expect(relLarge.seq).toBe(3);

      // 5. > 16 MiB total chunk transfer rejected with 413
      const bigChunk = Buffer.alloc(1024 * 1024, 0x41);
      const bigErrP = waitMsg(wsEditor, (m) => m.type === 'error' && m.code === 413);
      for (let i = 0; i < 17; i++) {
        wsEditor.send(encodeLoroChunkFrame(200, i, 17, bigChunk));
      }
      expect((await bigErrP).code).toBe(413);

      // 6. Per-WS message rate limit returns 429
      const rlP = waitMsg(wsViewer, (m) => m.type === 'error' && m.code === 429);
      for (let i = 0; i < 6; i++) {
        wsViewer.send(JSON.stringify({ type: 'ping' }));
      }
      expect((await rlP).code).toBe(429);

      // 7. Server ws.ping() heartbeat reaper terminates silent/dead socket (autoPong: false)
      const wsSilent = new WebSocket(`${wsBase}/api/rooms/song-chunk/ws?clientId=dead-1`, ['room', `ticket.${viewerTicket}`], {
        autoPong: false,
      });
      await waitMsg(wsSilent, (m) => m.type === 'hello');
      const closedSilent = await new Promise<boolean>((resolve) => {
        const t = setTimeout(() => resolve(false), 1_500);
        wsSilent.once('close', () => {
          clearTimeout(t);
          resolve(true);
        });
      });
      expect(closedSilent).toBe(true);

      // 8. Active-WS ticket expiry closes socket cleanly with 4001
      const shortTicket = signRoomTicket({ songId: 'song-chunk', userAddress: viewer, role: 'viewer' }, 1_000);
      const wsExpiring = new WebSocket(`${wsBase}/api/rooms/song-chunk/ws?clientId=exp-1`, ['room', `ticket.${shortTicket}`]);
      await waitMsg(wsExpiring, (m) => m.type === 'hello');
      const closeCode = await new Promise<number>((resolve) => {
        const t = setTimeout(() => resolve(-1), 2_500);
        wsExpiring.once('close', (code) => {
          clearTimeout(t);
          resolve(code);
        });
      });
      expect(closeCode).toBe(4001);
    } finally {
      wsEditor.close();
      wsViewer.close();
      await app.close();
    }
  });

  it('Wave 1: transient hydration failure preserves Valkey snapshot, empty streams start at 0-0, reconnect drains PEL (0), and viewer 0x03 floods hit 429', async () => {
    // Part A: Transient hydration failure keeps hydrated=false (does NOT overwrite Valkey snapshot) + retries cleanly + empty stream starts at '0-0' + PEL drained on reconnect
    const kv = new Map<string, string>();
    const streams = new Map<string, Array<[string, string[]]>>();
    const groupStartIds = new Map<string, string>();
    const pelIdsRead: string[] = [];
    let failGetOnce = true;
    let throwXreadOnce = true;
    let pelPending: Array<[string, string[]]> = [];

    const docSeed = new LoroDoc();
    docSeed.setPeerId(777n);
    docSeed.getMap('meta').set('preserved', 'original-valkey-state');
    const seedSnapB64 = Buffer.from(docSeed.export({ mode: 'snapshot' })).toString('base64');
    const seedVv = docSeed.version();
    docSeed.getMap('meta').set('pelOp', 'recovered-from-pel');
    const pelUpdateB64 = Buffer.from(docSeed.export({ mode: 'update', from: seedVv })).toString('base64');
    docSeed.free();

    const originalSnapJson = JSON.stringify({ snapshotB64: seedSnapB64, frontier: [], seq: 5 });
    kv.set('room:snapshot:song-hyd-fail', originalSnapJson);
    pelPending = [
      [
        '6-0',
        [
          'originPod',
          'remote-pod',
          'payload',
          JSON.stringify({
            seq: 6,
            songId: 'song-hyd-fail',
            userAddress: owner,
            clientId: 'remote-1',
            peerId: '777',
            updateB64: pelUpdateB64,
            ts: Date.now(),
          }),
        ],
      ],
    ];

    const store: StreamStore = {
      async get(key) {
        if (key === 'room:snapshot:song-hyd-fail' && failGetOnce) {
          failGetOnce = false;
          throw new Error('Valkey ETIMEDOUT during snapshot read');
        }
        return kv.get(key) ?? null;
      },
      async set(key, value) {
        kv.set(key, value);
        return 'OK';
      },
      async incr() {
        return 1;
      },
      async expire() {
        return 1;
      },
      async xadd() {
        return '1-0';
      },
      async xrange(key) {
        return [...(streams.get(key) ?? [])];
      },
      async xgroup(...args) {
        if (String(args[0]).toUpperCase() === 'CREATE') {
          groupStartIds.set(String(args[1]), String(args[3]));
        }
        return 'OK';
      },
      async xreadgroup(...args) {
        const lastArg = String(args[args.length - 1]);
        if (lastArg === '0') {
          const streamKey = String(args[args.length - 2]);
          pelIdsRead.push(streamKey);
          if (streamKey === 'room:ops:song-hyd-fail' && pelPending.length > 0) {
            const batch = pelPending;
            pelPending = [];
            return [[streamKey, batch]];
          }
          return null;
        }
        if (throwXreadOnce) {
          throwXreadOnce = false;
          throw new Error('Transient stream drop triggering PEL drain');
        }
        await new Promise((r) => setTimeout(r, 15));
        return null;
      },
      async xack() {
        return 1;
      },
      duplicate() {
        return { ...store, async quit() {}, disconnect() {}, on() {} };
      },
    };

    const pod = new RoomHub({ instanceId: 'pod-pel', streamStore: store, leaseStore: createMemoryLeaseStore() });
    try {
      // 1. First hydration fails transiently -> compactRoom MUST NOT overwrite originalSnapJson in Valkey
      await pod.ensureRoomHydrated('song-hyd-fail');
      pod.applyLoroUpdate({
        songId: 'song-hyd-fail',
        userAddress: editor,
        role: 'editor',
        clientId: 'local-1',
        updateB64: makeLoroUpdateB64(888n, 'local', 'draft'),
      });
      pod.compactRoom('song-hyd-fail');
      expect(kv.get('room:snapshot:song-hyd-fail')).toBe(originalSnapJson);

      // 2. Retry hydration after Valkey recovers -> merges original Valkey snapshot cleanly AND registers empty stream at '0-0'
      await pod.ensureRoomHydrated('song-hyd-fail');
      expect(groupStartIds.get('room:ops:song-hyd-fail')).toBe('0-0');

      // 3. Reconnect drains PEL ('0') and ingests un-ACKed seq 6 before resuming '>'
      const deadline = Date.now() + 1500;
      while (Date.now() < deadline && !pod.replayUpdates('song-hyd-fail', 5).some((op) => op.seq === 6)) {
        await new Promise((r) => setTimeout(r, 25));
      }
      expect(pelIdsRead).toContain('room:ops:song-hyd-fail');
      expect(pod.replayUpdates('song-hyd-fail', 5).some((op) => op.seq === 6)).toBe(true);
      const snapAfter = await pod.getRoomSnapshotAsync('song-hyd-fail');
      const checkDoc = new LoroDoc();
      checkDoc.import(Buffer.from(snapAfter!.snapshotB64, 'base64'));
      expect(checkDoc.getMap('meta').get('preserved')).toBe('original-valkey-state');
      expect(checkDoc.getMap('meta').get('pelOp')).toBe('recovered-from-pel');
      checkDoc.free();
    } finally {
      pod.closeAll();
    }

    // Part B: Viewer 0x03 binary chunk flood hits 429 rate limit BEFORE viewer 403 early-return
    const app = Fastify();
    await app.register(roomsRouter, {
      prefix: '/api/rooms',
      wsChunkRateLimitMax: 2,
      wsRateLimitWindowMs: 5_000,
    });
    const address = await app.listen({ port: 0, host: '127.0.0.1' });
    const wsBase = address.replace(/^http/, 'ws');
    mocks.currentUser = viewer;
    const viewerTicket = (await app.inject({ method: 'POST', url: '/api/rooms/song-vflood/ticket' })).json().ticket;
    const wsV = new WebSocket(`${wsBase}/api/rooms/song-vflood/ws?clientId=vf-1`, ['room', `ticket.${viewerTicket}`]);
    try {
      const codes: number[] = [];
      await new Promise<void>((resolve, reject) => {
        const t = setTimeout(() => reject(new Error('Timed out waiting for viewer 429')), 2_500);
        wsV.on('message', (raw) => {
          const parsed = JSON.parse(String(raw));
          if (parsed.type === 'hello') {
            const frame = encodeLoroChunkFrame(1, 0, 1, Buffer.from('x'));
            wsV.send(frame);
            wsV.send(frame);
            wsV.send(frame);
          } else if (parsed.type === 'error') {
            codes.push(parsed.code);
            if (codes.length >= 3) {
              clearTimeout(t);
              resolve();
            }
          }
        });
      });
      expect(codes).toEqual([403, 403, 429]);
    } finally {
      wsV.close();
      await app.close();
    }
  });
});
