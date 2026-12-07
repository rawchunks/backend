import { createHmac, randomUUID, timingSafeEqual } from 'node:crypto';
import type { IncomingMessage } from 'node:http';
import type { Duplex } from 'node:stream';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { WebSocketServer, type WebSocket } from 'ws';
import { z } from 'zod';
import { readUser } from '../databases/guard.js';
import { normalizeAddress } from '../databases/address.js';
import {
  getMemberRole,
  listMembers,
  removeMember,
  upsertMember,
} from '../databases/dag.js';
import type { MemberRole } from '../databases/schema/members.js';
import { subscribeChannel, valkey } from './valkey.js';

export interface RoomTicketPayload {
  songId: string;
  userAddress: string;
  role: MemberRole;
  exp: number;
  jti: string;
}

export interface CursorPresence {
  userAddress: string;
  clientId: string;
  role: MemberRole;
  displayName?: string;
  color?: string;
  cursorSec?: number;
  trackId?: string | null;
  selection?: { start: number; end: number } | null;
  playing?: boolean;
  bpm?: number;
  updatedAt: number;
}

export interface LoroUpdateEnvelope {
  seq: number;
  songId: string;
  userAddress: string;
  clientId: string;
  updateB64: string;
  version?: string;
  origin?: string;
  ts: number;
}

interface RoomPeer {
  id: string;
  userAddress: string;
  role: MemberRole;
  send: (payload: Record<string, unknown>) => void;
  close: () => void;
}

interface RoomState {
  songId: string;
  seq: number;
  ops: LoroUpdateEnvelope[];
  peers: Map<string, RoomPeer>;
  presence: Map<string, CursorPresence>;
  stopValkeySub?: () => Promise<void>;
}

const MAX_ROOM_OPS = 500;
const MAX_UPDATE_BYTES = 2 * 1024 * 1024;
const TICKET_TTL_MS = 10 * 60_000;
const ROOM_INSTANCE_ID = randomUUID();

const addMemberSchema = z.object({
  userAddress: z.string().min(10),
  role: z.enum(['editor', 'viewer']),
});

const loroUpdateSchema = z.object({
  updateB64: z.string().min(1),
  version: z.string().max(256).optional(),
  clientId: z.string().min(1).max(128).optional(),
  origin: z.string().max(128).optional(),
});

const presenceSchema = z.object({
  clientId: z.string().min(1).max(128).optional(),
  displayName: z.string().max(64).optional(),
  color: z.string().max(32).optional(),
  cursorSec: z.number().finite().min(0).optional(),
  trackId: z.string().max(128).nullable().optional(),
  selection: z
    .object({
      start: z.number().finite().min(0),
      end: z.number().finite().min(0),
    })
    .nullable()
    .optional(),
  playing: z.boolean().optional(),
  bpm: z.number().finite().min(30).max(300).optional(),
});

function ticketSecret(): string {
  const secret =
    process.env.THIRDWEB_WEBHOOK_SECRET ||
    process.env.ACESTEP_API_KEY ||
    process.env.VALKEY_REQUESTS_PASSWORD ||
    '';
  if (!secret) {
    throw Object.assign(new Error('Session signing secret is not configured'), { statusCode: 503 });
  }
  return secret;
}

export function signRoomTicket(payload: Omit<RoomTicketPayload, 'exp' | 'jti'>, ttlMs = TICKET_TTL_MS): string {
  const full: RoomTicketPayload = {
    ...payload,
    userAddress: normalizeAddress(payload.userAddress),
    exp: Date.now() + ttlMs,
    jti: randomUUID(),
  };
  const body = Buffer.from(JSON.stringify(full), 'utf8').toString('base64url');
  const sig = createHmac('sha256', ticketSecret()).update(body).digest('base64url');
  return `${body}.${sig}`;
}

export function verifyRoomTicket(token: string, expectedSongId?: string): RoomTicketPayload | null {
  if (typeof token !== 'string' || !token.includes('.')) return null;
  const parts = token.split('.');
  if (parts.length !== 2) return null;
  const [body, sig] = parts;
  if (!body || !sig) return null;
  let expectedSig: string;
  try {
    expectedSig = createHmac('sha256', ticketSecret()).update(body).digest('base64url');
  } catch {
    return null;
  }
  const actualBuf = Buffer.from(sig, 'utf8');
  const expectedBuf = Buffer.from(expectedSig, 'utf8');
  if (actualBuf.length !== expectedBuf.length || !timingSafeEqual(actualBuf, expectedBuf)) {
    return null;
  }
  try {
    const parsed = JSON.parse(Buffer.from(body, 'base64url').toString('utf8')) as RoomTicketPayload;
    if (!parsed || typeof parsed.songId !== 'string' || typeof parsed.userAddress !== 'string') return null;
    if (typeof parsed.exp !== 'number' || parsed.exp <= Date.now()) return null;
    if (parsed.role !== 'owner' && parsed.role !== 'editor' && parsed.role !== 'viewer') return null;
    if (expectedSongId && parsed.songId !== expectedSongId) return null;
    return parsed;
  } catch {
    return null;
  }
}

function hasLiveValkey(): boolean {
  if (process.env.VITEST) return false;
  const uri = process.env.VALKEY_URI || process.env.VALKEY_REQUESTS_SERVICE_URI || process.env.VALKEY_REQUESTS_HOST || '';
  return Boolean(uri && !uri.includes('127.0.0.1:1'));
}

export class RoomHub {
  private rooms = new Map<string, RoomState>();

  private getOrCreate(songId: string): RoomState {
    let room = this.rooms.get(songId);
    if (!room) {
      room = {
        songId,
        seq: 0,
        ops: [],
        peers: new Map(),
        presence: new Map(),
      };
      this.rooms.set(songId, room);
      if (hasLiveValkey()) {
        void subscribeChannel(
          `room:events:${songId}`,
          (raw) => {
            if (raw === 'reconnected') return;
            try {
              const msg = JSON.parse(raw) as { originPod?: string; event?: Record<string, unknown> };
              if (msg.originPod === ROOM_INSTANCE_ID || !msg.event) return;
              this.broadcastLocal(songId, msg.event);
            } catch {
              // ignore malformed pubsub frame
            }
          },
          () => {},
        )
          .then((stop) => {
            if (room) room.stopValkeySub = stop;
          })
          .catch(() => {});
      }
    }
    return room;
  }

  private broadcastLocal(songId: string, event: Record<string, unknown>, excludePeerId?: string): void {
    const room = this.rooms.get(songId);
    if (!room) return;
    for (const peer of room.peers.values()) {
      if (excludePeerId && peer.id === excludePeerId) continue;
      try {
        peer.send(event);
      } catch {
        // peer socket teardown happens via close handler
      }
    }
  }

  private publishCrossPod(songId: string, event: Record<string, unknown>): void {
    if (!hasLiveValkey()) return;
    void valkey
      .publish(`room:events:${songId}`, JSON.stringify({ originPod: ROOM_INSTANCE_ID, event }))
      .catch(() => {});
  }

  join(songId: string, peer: RoomPeer): { latestSeq: number; presence: CursorPresence[] } {
    const room = this.getOrCreate(songId);
    room.peers.set(peer.id, peer);
    this.broadcastLocal(
      songId,
      {
        type: 'member_joined',
        songId,
        clientId: peer.id,
        userAddress: peer.userAddress,
        role: peer.role,
        ts: Date.now(),
      },
      peer.id,
    );
    return {
      latestSeq: room.seq,
      presence: [...room.presence.values()],
    };
  }

  leave(songId: string, peerId: string): void {
    const room = this.rooms.get(songId);
    if (!room) return;
    const peer = room.peers.get(peerId);
    room.peers.delete(peerId);
    room.presence.delete(peerId);
    if (peer) {
      this.broadcastLocal(songId, {
        type: 'member_left',
        songId,
        clientId: peer.id,
        userAddress: peer.userAddress,
        ts: Date.now(),
      });
    }
    if (room.peers.size === 0 && room.ops.length === 0) {
      void room.stopValkeySub?.().catch(() => {});
      this.rooms.delete(songId);
    }
  }

  kickUser(songId: string, userAddress: string): void {
    const room = this.rooms.get(songId);
    if (!room) return;
    const target = normalizeAddress(userAddress);
    for (const peer of [...room.peers.values()]) {
      if (normalizeAddress(peer.userAddress) === target) {
        try {
          peer.send({ type: 'kicked', songId, reason: 'Membership revoked' });
        } catch {}
        peer.close();
        this.leave(songId, peer.id);
      }
    }
  }

  applyLoroUpdate(params: {
    songId: string;
    userAddress: string;
    role: MemberRole;
    clientId: string;
    updateB64: string;
    version?: string;
    origin?: string;
    excludePeerId?: string;
  }): LoroUpdateEnvelope {
    if (params.role === 'viewer') {
      throw Object.assign(new Error('Viewers cannot broadcast CRDT document mutations'), { statusCode: 403 });
    }
    const decoded = Buffer.from(params.updateB64, 'base64');
    if (decoded.byteLength === 0 || decoded.byteLength > MAX_UPDATE_BYTES) {
      throw Object.assign(new Error('Invalid or oversized Loro CRDT update payload'), { statusCode: 400 });
    }
    const room = this.getOrCreate(params.songId);
    const envelope: LoroUpdateEnvelope = {
      seq: ++room.seq,
      songId: params.songId,
      userAddress: normalizeAddress(params.userAddress),
      clientId: params.clientId,
      updateB64: params.updateB64,
      ...(params.version ? { version: params.version } : {}),
      ...(params.origin ? { origin: params.origin } : {}),
      ts: Date.now(),
    };
    room.ops.push(envelope);
    if (room.ops.length > MAX_ROOM_OPS) {
      room.ops.splice(0, room.ops.length - MAX_ROOM_OPS);
    }
    if (hasLiveValkey()) {
      void valkey
        .xadd(
          `room:ops:${params.songId}`,
          'MAXLEN',
          '~',
          String(MAX_ROOM_OPS),
          '*',
          'payload',
          JSON.stringify(envelope),
        )
        .catch(() => {});
    }
    const event = { type: 'loro_update', ...envelope };
    this.broadcastLocal(params.songId, event, params.excludePeerId);
    this.publishCrossPod(params.songId, event);
    return envelope;
  }

  replayUpdates(songId: string, sinceSeq = 0): LoroUpdateEnvelope[] {
    const room = this.rooms.get(songId);
    if (!room) return [];
    return room.ops.filter((op) => op.seq > sinceSeq);
  }

  updatePresence(params: {
    songId: string;
    userAddress: string;
    role: MemberRole;
    clientId: string;
    data: Omit<CursorPresence, 'userAddress' | 'role' | 'clientId' | 'updatedAt'>;
    excludePeerId?: string;
  }): CursorPresence {
    const room = this.getOrCreate(params.songId);
    const entry: CursorPresence = {
      userAddress: normalizeAddress(params.userAddress),
      clientId: params.clientId,
      role: params.role,
      ...params.data,
      updatedAt: Date.now(),
    };
    room.presence.set(params.clientId, entry);
    const event = { type: 'presence', songId: params.songId, presence: entry };
    this.broadcastLocal(params.songId, event, params.excludePeerId);
    this.publishCrossPod(params.songId, event);
    return entry;
  }

  getPresence(songId: string): CursorPresence[] {
    const room = this.rooms.get(songId);
    if (!room) return [];
    return [...room.presence.values()];
  }

  peerCount(songId: string): number {
    return this.rooms.get(songId)?.peers.size ?? 0;
  }

  closeAll(): void {
    for (const room of this.rooms.values()) {
      for (const peer of room.peers.values()) {
        try {
          peer.close();
        } catch {}
      }
      void room.stopValkeySub?.().catch(() => {});
    }
    this.rooms.clear();
  }
}

export const roomHub = new RoomHub();

async function resolveRoomIdentity(
  request: FastifyRequest,
  songId: string,
): Promise<{ userAddress: string; role: MemberRole }> {
  const query = (request.query ?? {}) as Record<string, unknown>;
  const headerTicket = typeof request.headers['x-room-ticket'] === 'string' ? request.headers['x-room-ticket'] : undefined;
  const queryTicket = typeof query.ticket === 'string' ? query.ticket : undefined;
  const rawTicket = headerTicket || queryTicket;

  if (rawTicket) {
    const verified = verifyRoomTicket(rawTicket, songId);
    if (!verified) throw Object.assign(new Error('Invalid or expired room ticket'), { statusCode: 401 });
    return { userAddress: verified.userAddress, role: verified.role };
  }

  const userAddress = readUser(request);
  const role = await getMemberRole(songId, userAddress);
  if (!role) throw Object.assign(new Error('You do not have access to this studio room'), { statusCode: 403 });
  return { userAddress, role };
}

export const roomsRouter: FastifyPluginAsync = async (fastify) => {
  const wss = new WebSocketServer({ noServer: true });
  const prefix = (fastify.prefix || '/api/rooms').replace(/\/+$/, '');
  const wsPathPattern = new RegExp(`^${prefix.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}/([^/]+)/ws$`);

  const handleUpgrade = (req: IncomingMessage, socket: Duplex, head: Buffer) => {
    let url: URL;
    try {
      url = new URL(req.url || '/', 'http://localhost');
    } catch {
      return;
    }
    const match = wsPathPattern.exec(url.pathname);
    if (!match) return;
    const songId = decodeURIComponent(match[1]);
    const ticket = url.searchParams.get('ticket') || '';
    const verified = verifyRoomTicket(ticket, songId);
    if (!verified) {
      socket.write('HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\n');
      socket.destroy();
      return;
    }
    const sinceSeq = Math.max(0, Number(url.searchParams.get('since') || '0') || 0);
    const clientId = url.searchParams.get('clientId') || randomUUID();

    wss.handleUpgrade(req, socket, head, (ws: WebSocket) => {
      const sendJson = (payload: Record<string, unknown>) => {
        if (ws.readyState === ws.OPEN) {
          ws.send(JSON.stringify(payload));
        }
      };
      const peer: RoomPeer = {
        id: clientId,
        userAddress: verified.userAddress,
        role: verified.role,
        send: sendJson,
        close: () => {
          try {
            ws.close();
          } catch {}
        },
      };
      const joined = roomHub.join(songId, peer);
      sendJson({
        type: 'hello',
        songId,
        clientId,
        userAddress: verified.userAddress,
        role: verified.role,
        latestSeq: joined.latestSeq,
        presence: joined.presence,
      });
      for (const missed of roomHub.replayUpdates(songId, sinceSeq)) {
        sendJson({ type: 'loro_update', ...missed });
      }

      ws.on('message', (raw) => {
        try {
          const msg = JSON.parse(String(raw)) as Record<string, unknown>;
          if (msg.type === 'ping') {
            sendJson({ type: 'pong', ts: Date.now() });
            return;
          }
          if (msg.type === 'loro_update') {
            const parsed = loroUpdateSchema.parse(msg);
            const env = roomHub.applyLoroUpdate({
              songId,
              userAddress: verified.userAddress,
              role: verified.role,
              clientId,
              updateB64: parsed.updateB64,
              version: parsed.version,
              origin: parsed.origin,
              excludePeerId: clientId,
            });
            sendJson({ type: 'ack', seq: env.seq });
            return;
          }
          if (msg.type === 'presence') {
            const parsed = presenceSchema.parse(msg);
            roomHub.updatePresence({
              songId,
              userAddress: verified.userAddress,
              role: verified.role,
              clientId,
              data: {
                displayName: parsed.displayName,
                color: parsed.color,
                cursorSec: parsed.cursorSec,
                trackId: parsed.trackId,
                selection: parsed.selection,
                playing: parsed.playing,
                bpm: parsed.bpm,
              },
              excludePeerId: clientId,
            });
          }
        } catch (err: any) {
          sendJson({
            type: 'error',
            code: err?.statusCode || 400,
            error: err?.message || 'Invalid room message',
          });
        }
      });

      ws.on('close', () => roomHub.leave(songId, clientId));
      ws.on('error', () => roomHub.leave(songId, clientId));
    });
  };

  if (fastify.server && typeof fastify.server.on === 'function') {
    fastify.server.on('upgrade', handleUpgrade);
  }
  fastify.addHook('onClose', async () => {
    if (fastify.server && typeof fastify.server.off === 'function') {
      fastify.server.off('upgrade', handleUpgrade);
    }
    roomHub.closeAll();
    await new Promise<void>((resolve) => wss.close(() => resolve()));
  });

  fastify.post('/:songId/ticket', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const userAddress = readUser(request);
      const role = await getMemberRole(songId, userAddress);
      if (!role) return reply.status(403).send({ error: 'You do not have access to this studio room' });
      const expiresAt = Date.now() + TICKET_TTL_MS;
      const ticket = signRoomTicket({ songId, userAddress, role }, TICKET_TTL_MS);
      return reply.status(201).send({
        ticket,
        songId,
        userAddress,
        role,
        expiresAt,
        endpoints: {
          sse: `${prefix}/${encodeURIComponent(songId)}/events?ticket=${encodeURIComponent(ticket)}`,
          ws: `${prefix}/${encodeURIComponent(songId)}/ws?ticket=${encodeURIComponent(ticket)}`,
          updates: `${prefix}/${encodeURIComponent(songId)}/updates`,
          presence: `${prefix}/${encodeURIComponent(songId)}/presence`,
        },
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to mint room ticket',
      });
    }
  });

  fastify.get('/:songId/members', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await resolveRoomIdentity(request, songId);
      const members = await listMembers(songId);
      return reply.send({
        songId,
        members,
        activePresence: roomHub.getPresence(songId),
        connectedPeers: roomHub.peerCount(songId),
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to list room members',
      });
    }
  });

  fastify.post('/:songId/members', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const actor = await resolveRoomIdentity(request, songId);
      if (actor.role !== 'owner') {
        return reply.status(403).send({ error: 'Only the song owner can manage room collaborators' });
      }
      const parsed = addMemberSchema.parse(request.body);
      const member = await upsertMember({
        songId,
        userAddress: parsed.userAddress,
        role: parsed.role,
        invitedBy: actor.userAddress,
      });
      return reply.status(201).send({ member });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to add room collaborator',
      });
    }
  });

  fastify.delete('/:songId/members/:address', async (request, reply) => {
    try {
      const { songId, address } = z
        .object({ songId: z.string().min(1), address: z.string().min(10) })
        .parse(request.params);
      const actor = await resolveRoomIdentity(request, songId);
      if (actor.role !== 'owner') {
        return reply.status(403).send({ error: 'Only the song owner can remove room collaborators' });
      }
      const removed = await removeMember(songId, address);
      roomHub.kickUser(songId, address);
      return reply.send({ removed, userAddress: normalizeAddress(address) });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to remove room collaborator',
      });
    }
  });

  fastify.post('/:songId/updates', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const identity = await resolveRoomIdentity(request, songId);
      const parsed = loroUpdateSchema.parse(request.body);
      const envelope = roomHub.applyLoroUpdate({
        songId,
        userAddress: identity.userAddress,
        role: identity.role,
        clientId: parsed.clientId || randomUUID(),
        updateB64: parsed.updateB64,
        version: parsed.version,
        origin: parsed.origin,
      });
      return reply.status(200).send({
        accepted: true,
        seq: envelope.seq,
        ts: envelope.ts,
        peers: roomHub.peerCount(songId),
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to relay Loro CRDT update',
      });
    }
  });

  fastify.get('/:songId/updates', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await resolveRoomIdentity(request, songId);
      const { since } = z.object({ since: z.coerce.number().int().min(0).default(0) }).parse(request.query);
      const updates = roomHub.replayUpdates(songId, since);
      return reply.send({ songId, since, updates });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to replay Loro CRDT updates',
      });
    }
  });

  fastify.post('/:songId/presence', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const identity = await resolveRoomIdentity(request, songId);
      const parsed = presenceSchema.parse(request.body);
      const presence = roomHub.updatePresence({
        songId,
        userAddress: identity.userAddress,
        role: identity.role,
        clientId: parsed.clientId || identity.userAddress,
        data: {
          displayName: parsed.displayName,
          color: parsed.color,
          cursorSec: parsed.cursorSec,
          trackId: parsed.trackId,
          selection: parsed.selection,
          playing: parsed.playing,
          bpm: parsed.bpm,
        },
      });
      return reply.send({ presence, peers: roomHub.peerCount(songId) });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to update cursor presence',
      });
    }
  });

  fastify.get('/:songId/presence', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await resolveRoomIdentity(request, songId);
      return reply.send({
        songId,
        presence: roomHub.getPresence(songId),
        connectedPeers: roomHub.peerCount(songId),
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Failed to read room presence',
      });
    }
  });

  fastify.get('/:songId/events', async (request, reply: FastifyReply) => {
    let songId: string;
    let identity: { userAddress: string; role: MemberRole };
    let since: number;
    let clientId: string;
    try {
      ({ songId } = z.object({ songId: z.string().min(1) }).parse(request.params));
      identity = await resolveRoomIdentity(request, songId);
      const q = z
        .object({
          since: z.coerce.number().int().min(0).default(0),
          clientId: z.string().min(1).max(128).optional(),
        })
        .parse(request.query);
      since = q.since;
      clientId = q.clientId || randomUUID();
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 401).send({
        error: err.message || 'Unauthorized room stream',
      });
    }

    reply.hijack();
    reply.raw.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    });

    const writeEvent = (payload: Record<string, unknown>) => {
      if (!reply.raw.destroyed && !reply.raw.writableEnded) {
        reply.raw.write(`data: ${JSON.stringify(payload)}\n\n`);
      }
    };

    const peer: RoomPeer = {
      id: clientId,
      userAddress: identity.userAddress,
      role: identity.role,
      send: writeEvent,
      close: () => {
        if (!reply.raw.destroyed && !reply.raw.writableEnded) {
          reply.raw.end();
        }
      },
    };

    const joined = roomHub.join(songId, peer);
    writeEvent({
      type: 'hello',
      songId,
      clientId,
      userAddress: identity.userAddress,
      role: identity.role,
      latestSeq: joined.latestSeq,
      presence: joined.presence,
    });
    for (const missed of roomHub.replayUpdates(songId, since)) {
      writeEvent({ type: 'loro_update', ...missed });
    }

    const heartbeat = setInterval(() => {
      if (!reply.raw.destroyed && !reply.raw.writableEnded) {
        reply.raw.write(': ping\n\n');
      }
    }, 15_000);
    heartbeat.unref?.();

    const cleanup = () => {
      clearInterval(heartbeat);
      roomHub.leave(songId, clientId);
    };
    request.raw.once('close', cleanup);
    reply.raw.once('close', cleanup);
    return reply;
  });
};
