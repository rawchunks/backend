import { createHmac, randomUUID, timingSafeEqual } from 'node:crypto';
import type { IncomingMessage } from 'node:http';
import { PassThrough, type Duplex } from 'node:stream';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { WebSocketServer, type WebSocket } from 'ws';
import { z } from 'zod';
import { readSignedSessionToken, type Payload } from '../auth/token.js';
import { readUser } from '../databases/guard.js';
import { normalizeAddress, parseAddress } from '../databases/address.js';
import {
  getMemberRole,
  listMembers,
  removeMember,
  upsertMember,
} from '../databases/dag.js';
import {
  getWalletPair,
  getWalletPairByAddressOrNickname,
  getWalletPairsByAddresses,
  type WalletPair,
} from '../databases/users.js';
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
  userAddress: z
    .string()
    .trim()
    .min(1, 'Enter a wallet address or username')
    .max(128, 'Collaborator identifier is too long'),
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
    if (hasLiveValkey()) {
      void valkey.hdel(`room:presence:${songId}`, peerId).catch(() => {});
    }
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
    seqOverride?: number;
  }): LoroUpdateEnvelope {
    if (params.role === 'viewer') {
      throw Object.assign(new Error('Viewers cannot broadcast CRDT document mutations'), { statusCode: 403 });
    }
    const decoded = Buffer.from(params.updateB64, 'base64');
    if (decoded.byteLength === 0 || decoded.byteLength > MAX_UPDATE_BYTES) {
      throw Object.assign(new Error('Invalid or oversized Loro CRDT update payload'), { statusCode: 400 });
    }
    const room = this.getOrCreate(params.songId);
    const seq = params.seqOverride !== undefined ? Math.max(room.seq + 1, params.seqOverride) : ++room.seq;
    room.seq = seq;
    const envelope: LoroUpdateEnvelope = {
      seq,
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

  async applyLoroUpdateAsync(params: {
    songId: string;
    userAddress: string;
    role: MemberRole;
    clientId: string;
    updateB64: string;
    version?: string;
    origin?: string;
    excludePeerId?: string;
  }): Promise<LoroUpdateEnvelope> {
    let seqOverride: number | undefined;
    if (hasLiveValkey()) {
      try {
        seqOverride = await valkey.incr(`room:seq:${params.songId}`);
        void valkey.expire(`room:seq:${params.songId}`, 86_400).catch(() => {});
      } catch {}
    }
    return this.applyLoroUpdate({ ...params, seqOverride });
  }

  replayUpdates(songId: string, sinceSeq = 0): LoroUpdateEnvelope[] {
    const room = this.rooms.get(songId);
    if (!room) return [];
    return room.ops.filter((op) => op.seq > sinceSeq);
  }

  async replayUpdatesAsync(songId: string, sinceSeq = 0): Promise<LoroUpdateEnvelope[]> {
    const bySeq = new Map<number, LoroUpdateEnvelope>();
    for (const op of this.replayUpdates(songId, sinceSeq)) {
      bySeq.set(op.seq, op);
    }
    if (hasLiveValkey()) {
      try {
        const entries = await valkey.xrange(`room:ops:${songId}`, '-', '+');
        for (const [, fields] of entries) {
          for (let i = 0; i < fields.length - 1; i += 2) {
            if (fields[i] !== 'payload') continue;
            try {
              const parsed = JSON.parse(fields[i + 1]) as LoroUpdateEnvelope;
              if (parsed && typeof parsed.seq === 'number' && parsed.seq > sinceSeq) {
                bySeq.set(parsed.seq, parsed);
              }
            } catch {}
          }
        }
      } catch {}
    }
    return [...bySeq.values()].sort((a, b) => a.seq - b.seq);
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
    if (hasLiveValkey()) {
      void valkey
        .hset(`room:presence:${params.songId}`, params.clientId, JSON.stringify(entry))
        .then(() => valkey.expire(`room:presence:${params.songId}`, 60))
        .catch(() => {});
    }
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

  async getPresenceAsync(songId: string): Promise<CursorPresence[]> {
    const merged = new Map<string, CursorPresence>();
    const cutoff = Date.now() - 60_000;
    for (const item of this.getPresence(songId)) {
      if (item.updatedAt >= cutoff) merged.set(item.clientId, item);
    }
    if (hasLiveValkey()) {
      try {
        const raw = await valkey.hgetall(`room:presence:${songId}`);
        for (const [clientId, value] of Object.entries(raw ?? {})) {
          try {
            const parsed = JSON.parse(value) as CursorPresence;
            if (parsed && typeof parsed.updatedAt === 'number' && parsed.updatedAt >= cutoff) {
              const prev = merged.get(clientId);
              if (!prev || parsed.updatedAt > prev.updatedAt) {
                merged.set(clientId, parsed);
              }
            }
          } catch {}
        }
      } catch {}
    }
    return [...merged.values()];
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

function formatRoomError(err: any, fallback: string): string {
  if (err instanceof z.ZodError) {
    return err.issues[0]?.message || fallback;
  }
  return err?.message || fallback;
}

function buildPairLookup(pairs: WalletPair[]): Map<string, WalletPair> {
  const map = new Map<string, WalletPair>();
  for (const pair of pairs) {
    if (pair.evmAddress) map.set(normalizeAddress(pair.evmAddress), pair);
    if (pair.svmAddress) map.set(normalizeAddress(pair.svmAddress), pair);
  }
  return map;
}

async function resolveCollaboratorTarget(rawInput: string): Promise<{
  userAddress: string;
  pair: WalletPair | null;
}> {
  const trimmed = rawInput.trim();
  try {
    const parsed = parseAddress(trimmed);
    const pair = await getWalletPair(parsed.value).catch(() => null);
    return { userAddress: parsed.value, pair };
  } catch {
    const pair = await getWalletPairByAddressOrNickname(trimmed).catch(() => null);
    const resolved = pair?.evmAddress || pair?.svmAddress;
    if (!pair || !resolved) {
      throw Object.assign(new Error(`User "${trimmed}" not found`), { statusCode: 404 });
    }
    return { userAddress: normalizeAddress(resolved), pair };
  }
}

function readSessionPairedAddresses(request: FastifyRequest): string[] {
  const req = request as FastifyRequest & { verifiedSession?: Payload };
  const verified = req.verifiedSession ?? readSignedSessionToken(request);
  if (!verified) return [];
  return [verified.sub, verified.evm, verified.svm].filter(
    (addr): addr is string => typeof addr === 'string' && addr.length > 0,
  );
}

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
  const role = await getMemberRole(songId, userAddress, readSessionPairedAddresses(request));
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
      void Promise.all([
        roomHub.getPresenceAsync(songId),
        roomHub.replayUpdatesAsync(songId, sinceSeq),
      ]).then(([presence, missed]) => {
        const latestSeq =
          missed.length > 0 ? Math.max(joined.latestSeq, missed[missed.length - 1].seq) : joined.latestSeq;
        sendJson({
          type: 'hello',
          songId,
          clientId,
          userAddress: verified.userAddress,
          role: verified.role,
          latestSeq,
          presence,
        });
        for (const item of missed) {
          sendJson({ type: 'loro_update', ...item });
        }
      });

      ws.on('message', (raw) => {
        void (async () => {
          try {
            const msg = JSON.parse(String(raw)) as Record<string, unknown>;
            if (msg.type === 'ping') {
              sendJson({ type: 'pong', ts: Date.now() });
              return;
            }
            if (msg.type === 'loro_update') {
              const parsed = loroUpdateSchema.parse(msg);
              const env = await roomHub.applyLoroUpdateAsync({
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
        })();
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
      const role = await getMemberRole(songId, userAddress, readSessionPairedAddresses(request));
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
        error: formatRoomError(err, 'Failed to mint room ticket'),
      });
    }
  });

  fastify.get('/:songId/members', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const identity = await resolveRoomIdentity(request, songId);
      const [rawMembers, activePresence] = await Promise.all([
        listMembers(songId),
        roomHub.getPresenceAsync(songId),
      ]);
      const pairs =
        rawMembers.length > 0
          ? await getWalletPairsByAddresses(rawMembers.map((m) => m.user_address)).catch(() => [])
          : [];
      const pairByAddr = buildPairLookup(pairs);
      const members = rawMembers.map((m) => {
        const pair = pairByAddr.get(normalizeAddress(m.user_address));
        return {
          ...m,
          nickname: pair?.nickname ?? null,
          avatar: pair?.avatar ?? null,
        };
      });
      return reply.send({
        songId,
        role: identity.role,
        members,
        activePresence,
        connectedPeers: Math.max(roomHub.peerCount(songId), activePresence.length),
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: formatRoomError(err, 'Failed to list room members'),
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
      const target = await resolveCollaboratorTarget(parsed.userAddress);
      const existingRole = await getMemberRole(songId, target.userAddress);
      if (existingRole === 'owner') {
        return reply.status(400).send({ error: 'Song owner already has full access' });
      }
      const member = await upsertMember({
        songId,
        userAddress: target.userAddress,
        role: parsed.role,
        invitedBy: actor.userAddress,
      });
      return reply.status(201).send({
        member: {
          ...member,
          nickname: target.pair?.nickname ?? null,
          avatar: target.pair?.avatar ?? null,
        },
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: formatRoomError(err, 'Failed to add room collaborator'),
      });
    }
  });

  fastify.delete('/:songId/members/:address', async (request, reply) => {
    try {
      const { songId, address } = z
        .object({ songId: z.string().min(1), address: z.string().trim().min(1).max(128) })
        .parse(request.params);
      const actor = await resolveRoomIdentity(request, songId);
      if (actor.role !== 'owner') {
        return reply.status(403).send({ error: 'Only the song owner can remove room collaborators' });
      }
      let targetAddress = normalizeAddress(address);
      try {
        targetAddress = parseAddress(address).value;
      } catch {
        const pair = await getWalletPairByAddressOrNickname(address).catch(() => null);
        const resolved = pair?.evmAddress || pair?.svmAddress;
        if (resolved) targetAddress = normalizeAddress(resolved);
      }
      const removed = await removeMember(songId, targetAddress);
      roomHub.kickUser(songId, targetAddress);
      return reply.send({ removed, userAddress: targetAddress });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: formatRoomError(err, 'Failed to remove room collaborator'),
      });
    }
  });

  fastify.post('/:songId/updates', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const identity = await resolveRoomIdentity(request, songId);
      const parsed = loroUpdateSchema.parse(request.body);
      const envelope = await roomHub.applyLoroUpdateAsync({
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
        error: formatRoomError(err, 'Failed to relay Loro CRDT update'),
      });
    }
  });

  fastify.get('/:songId/updates', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await resolveRoomIdentity(request, songId);
      const { since } = z.object({ since: z.coerce.number().int().min(0).default(0) }).parse(request.query);
      const updates = await roomHub.replayUpdatesAsync(songId, since);
      return reply.send({ songId, since, updates });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: formatRoomError(err, 'Failed to replay Loro CRDT updates'),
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
        error: formatRoomError(err, 'Failed to update cursor presence'),
      });
    }
  });

  fastify.get('/:songId/presence', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await resolveRoomIdentity(request, songId);
      const presence = await roomHub.getPresenceAsync(songId);
      return reply.send({
        songId,
        presence,
        connectedPeers: Math.max(roomHub.peerCount(songId), presence.length),
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: formatRoomError(err, 'Failed to read room presence'),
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
        error: formatRoomError(err, 'Unauthorized room stream'),
      });
    }

    const stream = new PassThrough();
    reply.header('Content-Type', 'text/event-stream; charset=utf-8');
    reply.header('Cache-Control', 'no-cache, no-transform');
    reply.header('Connection', 'keep-alive');
    reply.header('X-Accel-Buffering', 'no');

    const writeEvent = (payload: Record<string, unknown>) => {
      if (!stream.destroyed && !stream.writableEnded) {
        stream.write(`data: ${JSON.stringify(payload)}\n\n`);
      }
    };

    const peer: RoomPeer = {
      id: clientId,
      userAddress: identity.userAddress,
      role: identity.role,
      send: writeEvent,
      close: () => {
        if (!stream.destroyed && !stream.writableEnded) {
          stream.end();
        }
      },
    };

    const joined = roomHub.join(songId, peer);
    const [presence, missed] = await Promise.all([
      roomHub.getPresenceAsync(songId),
      roomHub.replayUpdatesAsync(songId, since),
    ]);
    const latestSeq = missed.length > 0 ? Math.max(joined.latestSeq, missed[missed.length - 1].seq) : joined.latestSeq;
    writeEvent({
      type: 'hello',
      songId,
      clientId,
      userAddress: identity.userAddress,
      role: identity.role,
      latestSeq,
      presence,
    });
    for (const item of missed) {
      writeEvent({ type: 'loro_update', ...item });
    }

    const heartbeat = setInterval(() => {
      if (!stream.destroyed && !stream.writableEnded) {
        stream.write(': ping\n\n');
      }
    }, 15_000);
    heartbeat.unref?.();

    let cleaned = false;
    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      clearInterval(heartbeat);
      roomHub.leave(songId, clientId);
      if (!stream.destroyed && !stream.writableEnded) {
        stream.end();
      }
    };
    request.raw.once('close', cleanup);
    reply.raw.once('close', cleanup);
    stream.once('close', cleanup);
    return reply.send(stream);
  });
};
