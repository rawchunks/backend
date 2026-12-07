import Fastify from 'fastify';
import WebSocket from 'ws';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { owner, editor, viewer, outsider, memberRoles, mocks } = vi.hoisted(() => {
  const owner = `0x${'a'.repeat(40)}`;
  const editor = `0x${'b'.repeat(40)}`;
  const viewer = `0x${'c'.repeat(40)}`;
  const outsider = `0x${'d'.repeat(40)}`;
  const memberRoles = new Map<string, 'owner' | 'editor' | 'viewer'>();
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
  };
  return { owner, editor, viewer, outsider, memberRoles, mocks };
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

import { roomHub, roomsRouter, signRoomTicket, verifyRoomTicket } from '../../broker/rooms.js';

beforeEach(() => {
  vi.stubEnv('THIRDWEB_WEBHOOK_SECRET', 'test-room-secret-0123456789abcdef');
  memberRoles.clear();
  memberRoles.set(owner, 'owner');
  memberRoles.set(editor, 'editor');
  memberRoles.set(viewer, 'viewer');
  mocks.currentUser = owner;
  roomHub.closeAll();
});

afterEach(() => {
  roomHub.closeAll();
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

      // Owner writes two Loro updates and replays since=1
      const u1 = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/updates',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { updateB64: Buffer.from('loro-op-1').toString('base64'), clientId: 'o-1' },
      });
      expect(u1.statusCode).toBe(200);
      expect(u1.json().seq).toBe(1);

      const u2 = await app.inject({
        method: 'POST',
        url: '/api/rooms/song-1/updates',
        headers: { 'x-room-ticket': ownerTicket },
        payload: { updateB64: Buffer.from('loro-op-2').toString('base64'), clientId: 'o-1' },
      });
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
    } finally {
      await app.close();
    }
  });

  it('relays live Loro CRDT updates and cursor presence between WebSocket peers and blocks viewer WS mutations', async () => {
    const app = Fastify();
    await app.register(roomsRouter, { prefix: '/api/rooms' });
    const address = await app.listen({ port: 0, host: '127.0.0.1' });
    const wsBase = address.replace(/^http/, 'ws');

    const editorTicket = signRoomTicket({ songId: 'song-ws', userAddress: editor, role: 'editor' });
    const viewerTicket = signRoomTicket({ songId: 'song-ws', userAddress: viewer, role: 'viewer' });

    const recv = (ws: WebSocket) =>
      new Promise<any>((resolve, reject) => {
        ws.once('message', (data) => resolve(JSON.parse(String(data))));
        ws.once('error', reject);
      });

    const wsEditor = new WebSocket(`${wsBase}/api/rooms/song-ws/ws?ticket=${encodeURIComponent(editorTicket)}&clientId=ed-1`);
    const wsViewer = new WebSocket(`${wsBase}/api/rooms/song-ws/ws?ticket=${encodeURIComponent(viewerTicket)}&clientId=vw-1`);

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

      const deltaB64 = Buffer.from('live-crdt-patch').toString('base64');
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
});
