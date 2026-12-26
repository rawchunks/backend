import { createHmac, randomBytes, randomUUID, timingSafeEqual } from 'node:crypto';
import type { IncomingMessage } from 'node:http';
import { PassThrough, type Duplex } from 'node:stream';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import type { Redis } from 'ioredis';
import { LoroDoc, decodeImportBlobMeta } from 'loro-crdt';
import { WebSocketServer, type WebSocket } from 'ws';
import { z } from 'zod';
import { readSignedSessionToken, type Payload } from '../auth/token.js';
import { normalizeAddress, parseAddress } from '../databases/address.js';
import { songSql } from '../databases/client.js';
import {
  getMemberRole,
  listMembers,
  removeMember,
  upsertMember,
} from '../databases/dag.js';
import { readUser } from '../databases/guard.js';
import type { MemberRole } from '../databases/schema/members.js';
import {
  getWalletPair,
  getWalletPairByAddressOrNickname,
  getWalletPairsByAddresses,
  type WalletPair,
} from '../databases/users.js';
import { subscribeChannel, valkey } from './valkey.js';

export interface RoomTicketPayload {
  songId: string;
  userAddress: string;
  role: MemberRole;
  peerId?: string;
  exp: number;
  iat?: number;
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
  peerId?: string;
  updateB64: string;
  version?: string;
  origin?: string;
  ts: number;
}

interface RoomPeer {
  id: string;
  userAddress: string;
  role: MemberRole;
  peerId?: string;
  send: (payload: Record<string, unknown>) => void;
  sendBinary?: (payload: Buffer) => void;
  close: () => void;
}

export interface RoomSnapshotState {
  snapshotB64: string;
  frontier: unknown[];
  seq: number;
}

export interface PeerLease {
  songId: string;
  peerId: string;
  userAddress: string;
  role: MemberRole;
  expiresAt: number;
}

export interface PeerLeaseStore {
  mint(params: {
    songId: string;
    userAddress: string;
    role: MemberRole;
    clientId?: string;
    ttlMs: number;
  }): Promise<PeerLease>;
  verify(params: {
    songId: string;
    peerId: string;
    userAddress: string;
    role: MemberRole;
    ttlMs?: number;
  }): Promise<boolean>;
  revokeUser(songId: string, userAddress: string): Promise<void>;
  revokeRoom(songId: string): Promise<void>;
}

interface RoomState {
  songId: string;
  seq: number;
  ops: LoroUpdateEnvelope[];
  doc: LoroDoc;
  hasLoroState: boolean;
  hydrated: boolean;
  hydrationPromise?: Promise<void>;
  opsSinceCompact: number;
  peers: Map<string, RoomPeer>;
  presence: Map<string, CursorPresence>;
  peerOwners: Map<string, string>;
  stopValkeySub?: () => Promise<void>;
  idleTimer?: ReturnType<typeof setTimeout>;
}

interface ActiveStreamEntry {
  songId: string;
  room: RoomState;
  streamKey: string;
  groupName: string;
  startId: string;
  groupReady: boolean;
  drainPending: boolean;
}

export interface StreamStore {
  get: (key: string) => Promise<string | null>;
  set: (key: string, value: string, expiryMode: 'EX', ttlSec: number) => Promise<unknown>;
  incr: (key: string) => Promise<number>;
  expire: (key: string, ttlSec: number) => Promise<unknown>;
  xadd: (...args: string[]) => Promise<string | null>;
  xrange: (key: string, start: string, end: string) => Promise<Array<[string, string[]]>>;
  xgroup: (...args: string[]) => Promise<unknown>;
  xreadgroup: (...args: Array<string | number>) => Promise<Array<[string, Array<[string, string[]]>]> | null>;
  xack: (key: string, group: string, ...ids: string[]) => Promise<unknown>;
  duplicate?: (options?: Record<string, unknown>) => StreamStore & {
    quit?: () => Promise<unknown>;
    disconnect?: () => void;
    on?: (event: string, listener: (err: unknown) => void) => void;
  };
}

const MAX_ROOM_OPS = 500;
const ROOM_COMPACT_INTERVAL = 64;
const MAX_UPDATE_BYTES = 2 * 1024 * 1024;
const MAX_OPS_PER_UPDATE = 10_000;
const MAX_CHANGES_PER_UPDATE = 512;
const MAX_ROOM_TOTAL_OPS = 500_000;
const MAX_SCHEMA_VERSION = 2;
const MAX_ROOM_TRACKS = 256;
const MAX_TEXT_CHARS = 256_000;
const MAX_ROOM_JSON_BYTES = 16 * 1024 * 1024;
const MAX_CONTAINER_ITEMS = 8_192;
const LORO_MAGIC_0 = 0x6c; // 'l'
const LORO_MAGIC_1 = 0x6f; // 'o'
const LORO_MAGIC_2 = 0x72; // 'r'
const LORO_MAGIC_3 = 0x6f; // 'o'

export const WS_FRAME_LORO = 0x01;
export const WS_FRAME_OPUS = 0x02;
export const WS_FRAME_LORO_CHUNK = 0x03;
export const WS_LORO_CHUNK_HEADER_BYTES = 9;
export const WS_LORO_CHUNK_MAX_COUNT = 256;
export const WS_LORO_CHUNK_MAX_TOTAL_BYTES = 16 * 1024 * 1024;
export const WS_LORO_CHUNK_MAX_CONCURRENT = 4;
export const WS_LORO_CHUNK_TTL_MS = 30_000;
const WS_HEARTBEAT_INTERVAL_MS = 30_000;
const WS_RATE_LIMIT_WINDOW_MS = 10_000;
const WS_RATE_LIMIT_MAX_MESSAGES = 120;
const WS_RATE_LIMIT_MAX_CHUNKS = 300;
const WS_OPUS_RATE_LIMIT_WINDOW_MS = 1_000;
const WS_OPUS_RATE_LIMIT_MAX_FRAMES = 100;
const WS_RATE_LIMIT_MAX_VIOLATIONS = 10;
const STREAM_RECONNECT_BASE_MS = 200;
const STREAM_RECONNECT_MAX_MS = 5_000;
const STREAM_READ_BLOCK_MS = 500;
export const ROOM_WS_SUBPROTOCOL = 'room';
export const ROOM_TICKET_COOKIE = 'room_ticket';
const WS_TICKET_PROTOCOL_PREFIX = 'ticket.';
const MAX_WS_OPUS_BYTES = 16 * 1024;
const TICKET_TTL_MS = 10 * 60_000;
const REVOCATION_TTL_SEC = 600;
const REVOCATION_TTL_MS = REVOCATION_TTL_SEC * 1000;
const ROOM_STATE_TTL_SEC = 604_800;
const ROOM_IDLE_EVICT_MS = 300_000;
const ROOM_INSTANCE_ID = randomUUID();
const ROOM_JWT_KID = 'rawchunks';
const TICKET_DOMAIN = 'room-ticket';

const addMemberSchema = z.object({
  userAddress: z
    .string()
    .trim()
    .min(1, 'Enter a wallet address or username')
    .max(128, 'Collaborator identifier is too long'),
  role: z.enum(['editor', 'viewer']),
});

const kickMemberSchema = z.object({
  userAddress: z
    .string()
    .trim()
    .min(1, 'Enter a wallet address or username')
    .max(128, 'Collaborator identifier is too long'),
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

function warnRooms(context: string, err: unknown): void {
  console.warn(`[Rooms] ${context}:`, err instanceof Error ? err.message : String(err));
}

interface RoomJwtHeader {
  alg: 'HS256';
  typ: 'JWT';
  kid: string;
}

interface RoomJwtClaims {
  root: string;
  publish?: string[];
  subscribe: string[];
  exp: number;
  iat: number;
  jti: string;
  sub: string;
  iss: string;
  pid?: string;
}

function ticketKey(): Buffer {
  const secret = (process.env.THIRDWEB_WEBHOOK_SECRET || '').trim();
  if (!secret) {
    throw Object.assign(new Error('Session signing secret is not configured'), { statusCode: 503 });
  }
  return createHmac('sha256', secret).update(TICKET_DOMAIN).digest();
}

function isValidPeerIdString(raw: string): boolean {
  if (typeof raw !== 'string' || raw.length === 0 || raw.length > 20) return false;
  for (let i = 0; i < raw.length; i++) {
    const code = raw.charCodeAt(i);
    if (code < 48 || code > 57) return false;
  }
  try {
    return BigInt(raw) > 0n;
  } catch {
    return false;
  }
}

function generatePeerId(): string {
  // 48-bit random positive integer (1 .. 2^48) — safe in Postgres BIGINT, JS Number, and Loro u64 PeerID.
  const n = randomBytes(6).readUIntBE(0, 6) + 1;
  return String(n);
}

export function createPostgresPeerLeaseStore(): PeerLeaseStore {
  return {
    async mint(params) {
      const userAddress = normalizeAddress(params.userAddress);
      const expiresAt = Date.now() + Math.max(10_000, params.ttlMs);
      const expiresDate = new Date(expiresAt);
      for (let attempt = 0; attempt < 5; attempt++) {
        const peerId = generatePeerId();
        const rows = await songSql`
          INSERT INTO peer_leases (song_id, peer_id, user_address, role, client_id, expires_at, updated_at)
          VALUES (${params.songId}, ${peerId}::bigint, ${userAddress}, ${params.role}, ${params.clientId ?? null}, ${expiresDate}, NOW())
          ON CONFLICT (song_id, peer_id) DO NOTHING
          RETURNING peer_id;
        `;
        if (Array.isArray(rows) && rows.length > 0) {
          return {
            songId: params.songId,
            peerId,
            userAddress,
            role: params.role,
            expiresAt,
          };
        }
      }
      throw Object.assign(new Error('Failed to allocate unique PeerID lease'), { statusCode: 503 });
    },

    async verify(params) {
      if (!isValidPeerIdString(params.peerId)) return false;
      const userAddress = normalizeAddress(params.userAddress);
      const existing = await songSql`
        SELECT user_address, role, expires_at
        FROM peer_leases
        WHERE song_id = ${params.songId} AND peer_id = ${params.peerId}::bigint
        LIMIT 1;
      `;
      if (!Array.isArray(existing) || existing.length === 0) {
        return false;
      }
      const row = existing[0] as { user_address?: string; role?: string; expires_at?: string | Date };
      const ownerAddr = typeof row.user_address === 'string' ? normalizeAddress(row.user_address) : '';
      const expMs = row.expires_at ? new Date(row.expires_at).getTime() : 0;
      // Never reassign an existing or expired peer_id to a different user_address.
      if (ownerAddr !== userAddress) {
        return false;
      }
      if (expMs <= Date.now()) {
        return false;
      }
      if (row.role && row.role !== params.role) {
        return false;
      }
      return true;
    },

    async revokeUser(songId, userAddress) {
      const target = normalizeAddress(userAddress);
      await songSql`
        DELETE FROM peer_leases
        WHERE song_id = ${songId} AND user_address = ${target};
      `;
    },

    async revokeRoom(songId) {
      await songSql`
        DELETE FROM peer_leases
        WHERE song_id = ${songId};
      `;
    },
  };
}

export function signRoomTicket(payload: Omit<RoomTicketPayload, 'exp' | 'jti'>, ttlMs = TICKET_TTL_MS): string {
  const nowMs = Date.now();
  const nowSec = Math.floor(nowMs / 1000);
  const expSec =
    ttlMs <= 0
      ? Math.floor((nowMs + ttlMs) / 1000)
      : Math.max(nowSec + 1, Math.floor((nowMs + ttlMs) / 1000));
  const cleanSongId = payload.songId.trim().replace(/^\/+|\/+$/g, '');
  const userAddress = normalizeAddress(payload.userAddress);
  const header: RoomJwtHeader = { alg: 'HS256', typ: 'JWT', kid: ROOM_JWT_KID };
  const claims: RoomJwtClaims = {
    root: `session/${cleanSongId}`,
    ...(payload.role !== 'viewer' ? { publish: ['**'] } : {}),
    subscribe: ['**'],
    exp: expSec,
    iat: nowSec,
    jti: randomUUID(),
    sub: userAddress,
    iss: `rawchunks:${payload.role}`,
    ...(payload.peerId && isValidPeerIdString(payload.peerId) ? { pid: payload.peerId } : {}),
  };
  const headerB64 = Buffer.from(JSON.stringify(header), 'utf8').toString('base64url');
  const claimsB64 = Buffer.from(JSON.stringify(claims), 'utf8').toString('base64url');
  const signingInput = `${headerB64}.${claimsB64}`;
  const sigB64 = createHmac('sha256', ticketKey()).update(signingInput).digest('base64url');
  return `${signingInput}.${sigB64}`;
}

function parseVerifiedRoomTicket(token: string, expectedSongId?: string): RoomTicketPayload | null {
  if (typeof token !== 'string') return null;
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  const [headerB64, claimsB64, sigB64] = parts;
  if (!headerB64 || !claimsB64 || !sigB64) return null;
  let expectedSig: string;
  try {
    expectedSig = createHmac('sha256', ticketKey()).update(`${headerB64}.${claimsB64}`).digest('base64url');
  } catch (err) {
    warnRooms('verifyRoomTicket.sign', err);
    return null;
  }
  const actualBuf = Buffer.from(sigB64, 'utf8');
  const expectedBuf = Buffer.from(expectedSig, 'utf8');
  if (actualBuf.length !== expectedBuf.length || !timingSafeEqual(actualBuf, expectedBuf)) {
    return null;
  }
  try {
    const header = JSON.parse(Buffer.from(headerB64, 'base64url').toString('utf8')) as Partial<RoomJwtHeader>;
    if (!header || header.alg !== 'HS256' || header.kid !== ROOM_JWT_KID) return null;

    const claims = JSON.parse(Buffer.from(claimsB64, 'base64url').toString('utf8')) as Partial<RoomJwtClaims>;
    if (!claims || typeof claims.root !== 'string' || !claims.root.startsWith('session/')) return null;
    const songId = claims.root.slice('session/'.length);
    if (!songId || songId.includes('/')) return null;
    if (typeof claims.sub !== 'string' || !claims.sub) return null;
    if (typeof claims.jti !== 'string' || !claims.jti) return null;
    if (typeof claims.exp !== 'number' || !Number.isFinite(claims.exp) || claims.exp <= Math.floor(Date.now() / 1000)) {
      return null;
    }
    if (claims.iss !== 'rawchunks:owner' && claims.iss !== 'rawchunks:editor' && claims.iss !== 'rawchunks:viewer') {
      return null;
    }
    const role = claims.iss.slice('rawchunks:'.length) as MemberRole;
    if (!Array.isArray(claims.subscribe) || claims.subscribe.length === 0) return null;
    if (role === 'viewer' && claims.publish !== undefined) return null;
    if (role !== 'viewer' && (!Array.isArray(claims.publish) || claims.publish.length === 0)) return null;
    if (claims.pid !== undefined && (typeof claims.pid !== 'string' || !isValidPeerIdString(claims.pid))) return null;
    if (expectedSongId && songId !== expectedSongId) return null;
    const userAddress = normalizeAddress(claims.sub);
    const tokenIat = typeof claims.iat === 'number' && Number.isFinite(claims.iat) ? claims.iat : undefined;
    return {
      songId,
      userAddress,
      role,
      ...(claims.pid ? { peerId: claims.pid } : {}),
      exp: claims.exp * 1000,
      ...(tokenIat !== undefined ? { iat: tokenIat } : {}),
      jti: claims.jti,
    };
  } catch (err) {
    warnRooms('verifyRoomTicket.parse', err);
    return null;
  }
}

export function verifyRoomTicket(token: string, expectedSongId?: string): RoomTicketPayload | null {
  const payload = parseVerifiedRoomTicket(token, expectedSongId);
  if (!payload) return null;
  if (roomHub.isLocallyRevoked(payload.songId, payload.userAddress)) return null;
  if (roomHub.isRoomClosedLocally(payload.songId, payload.iat)) return null;
  return payload;
}

function hasLiveValkey(): boolean {
  const uri = process.env.VALKEY_REQUESTS_SERVICE_URI || process.env.VALKEY_REQUESTS_HOST || '';
  return Boolean(uri && !uri.includes('127.0.0.1:1'));
}

function hasLoroMagic(bytes: Uint8Array): boolean {
  return (
    bytes.byteLength >= 8 &&
    bytes[0] === LORO_MAGIC_0 &&
    bytes[1] === LORO_MAGIC_1 &&
    bytes[2] === LORO_MAGIC_2 &&
    bytes[3] === LORO_MAGIC_3
  );
}

function parseSchemaVersionTag(raw: string): number | null {
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed) return null;
  const digits = trimmed.startsWith('v') ? trimmed.slice(1) : trimmed;
  if (!digits) return null;
  for (let i = 0; i < digits.length; i++) {
    const code = digits.charCodeAt(i);
    if (code < 48 || code > 57) return null;
  }
  const num = Number(digits);
  return Number.isSafeInteger(num) ? num : null;
}

function assertSchemaAndStateBounds(probe: LoroDoc, declaredVersion?: string): void {
  if (declaredVersion !== undefined) {
    const parsed = parseSchemaVersionTag(declaredVersion);
    if (parsed !== null && (parsed < 1 || parsed > MAX_SCHEMA_VERSION)) {
      throw Object.assign(new Error(`Unsupported Loro schema version: ${declaredVersion}`), { statusCode: 422 });
    }
  }
  if (probe.opCount() > MAX_ROOM_TOTAL_OPS) {
    throw Object.assign(new Error('Loro document exceeds maximum operation count'), { statusCode: 413 });
  }
  const state = probe.toJSON() as Record<string, unknown>;
  if (!state || typeof state !== 'object') return;

  const meta = state.meta as Record<string, unknown> | undefined;
  const schemaVer =
    meta && typeof meta === 'object' && 'schemaVersion' in meta
      ? meta.schemaVersion
      : 'schemaVersion' in state
        ? state.schemaVersion
        : undefined;
  if (schemaVer !== undefined && schemaVer !== null) {
    if (typeof schemaVer !== 'number' || !Number.isInteger(schemaVer) || schemaVer < 1 || schemaVer > MAX_SCHEMA_VERSION) {
      throw Object.assign(new Error('Unsupported Loro document schema version'), { statusCode: 422 });
    }
  }

  const tracks = state.tracks;
  if (Array.isArray(tracks) && tracks.length > MAX_ROOM_TRACKS) {
    throw Object.assign(new Error('Loro document exceeds maximum track count'), { statusCode: 413 });
  }
  if (tracks && typeof tracks === 'object' && !Array.isArray(tracks) && Object.keys(tracks).length > MAX_ROOM_TRACKS) {
    throw Object.assign(new Error('Loro document exceeds maximum track count'), { statusCode: 413 });
  }

  for (const textKey of ['strudelCode', 'lyrics']) {
    const val = state[textKey];
    if (typeof val === 'string' && val.length > MAX_TEXT_CHARS) {
      throw Object.assign(new Error(`Loro ${textKey} exceeds maximum length`), { statusCode: 413 });
    }
  }

  // Bounded structural walk over materialized state: check per-track text & total serialized size budget.
  let estimatedBytes = 0;
  const stack: unknown[] = [state];
  while (stack.length > 0) {
    const current = stack.pop();
    if (current === null || current === undefined) continue;
    if (typeof current === 'string') {
      if (current.length > MAX_TEXT_CHARS) {
        throw Object.assign(new Error('Loro text container exceeds maximum length'), { statusCode: 413 });
      }
      estimatedBytes += current.length + 2;
    } else if (typeof current === 'number' || typeof current === 'boolean') {
      estimatedBytes += 8;
    } else if (Array.isArray(current)) {
      if (current.length > MAX_CONTAINER_ITEMS) {
        throw Object.assign(new Error('Loro list container exceeds maximum item count'), { statusCode: 413 });
      }
      estimatedBytes += 2;
      for (let i = 0; i < current.length; i++) stack.push(current[i]);
    } else if (typeof current === 'object') {
      const entries = Object.entries(current as Record<string, unknown>);
      if (entries.length > MAX_CONTAINER_ITEMS) {
        throw Object.assign(new Error('Loro map container exceeds maximum key count'), { statusCode: 413 });
      }
      estimatedBytes += 2;
      for (const [k, v] of entries) {
        estimatedBytes += k.length + 4;
        if ((k === 'strudelCode' || k === 'lyrics') && typeof v === 'string' && v.length > MAX_TEXT_CHARS) {
          throw Object.assign(new Error(`Loro ${k} exceeds maximum length`), { statusCode: 413 });
        }
        stack.push(v);
      }
    }
    if (estimatedBytes > MAX_ROOM_JSON_BYTES) {
      throw Object.assign(new Error('Loro document state exceeds maximum room bounds'), { statusCode: 413 });
    }
  }
}

interface ParsedUpdateInspection {
  authorPeers: string[];
  deltaOps: number;
  changeNum: number;
}

function inspectLoroUpdate(
  room: RoomState,
  bytes: Uint8Array,
  maxBytes = MAX_UPDATE_BYTES,
): ParsedUpdateInspection {
  if (bytes.byteLength === 0 || bytes.byteLength > maxBytes) {
    throw Object.assign(new Error('Invalid or oversized Loro CRDT update payload'), {
      statusCode: bytes.byteLength > maxBytes ? 413 : 400,
    });
  }
  if (!hasLoroMagic(bytes)) {
    throw Object.assign(new Error('Invalid Loro CRDT binary header'), { statusCode: 400 });
  }
  let meta: ReturnType<typeof decodeImportBlobMeta>;
  try {
    meta = decodeImportBlobMeta(bytes, true);
  } catch {
    throw Object.assign(new Error('Corrupt Loro CRDT update payload'), { statusCode: 400 });
  }

  const changeNum = typeof meta.changeNum === 'number' && Number.isFinite(meta.changeNum) ? meta.changeNum : 0;
  if (changeNum > MAX_CHANGES_PER_UPDATE) {
    throw Object.assign(new Error('Loro update exceeds change count cap'), { statusCode: 413 });
  }

  const currentVV = room.doc.version().toJSON();
  const startVV = meta.partialStartVersionVector.toJSON();
  const endVV = meta.partialEndVersionVector.toJSON();

  const authorPeers: string[] = [];
  let deltaOps = 0;

  for (const [peerId, endCounter] of endVV.entries()) {
    const existingCounter = currentVV.get(peerId) ?? 0;
    if (endCounter > existingCounter) {
      authorPeers.push(peerId);
      const startCounter = Math.max(existingCounter, startVV.get(peerId) ?? 0);
      deltaOps += Math.max(0, endCounter - startCounter);
    }
  }

  if (deltaOps > MAX_OPS_PER_UPDATE) {
    throw Object.assign(new Error('Loro update exceeds operation count cap'), { statusCode: 413 });
  }

  return { authorPeers, deltaOps, changeNum };
}

function validateLoroStateSandbox(room: RoomState, bytes: Uint8Array, declaredVersion?: string): void {
  const probe = room.doc.fork();
  try {
    try {
      probe.import(bytes);
    } catch {
      throw Object.assign(new Error('Corrupt Loro CRDT update payload'), { statusCode: 400 });
    }
    assertSchemaAndStateBounds(probe, declaredVersion);
  } finally {
    try {
      probe.free();
    } catch (err) {
      warnRooms(`validateLoroStateSandbox.free(${room.songId})`, err);
    }
  }
}

function parseCookieHeader(rawHeader: string | undefined, name: string): string | null {
  if (!rawHeader || typeof rawHeader !== 'string') return null;
  const parts = rawHeader.split(';');
  const prefix = `${name}=`;
  for (const part of parts) {
    const trimmed = part.trim();
    if (trimmed.startsWith(prefix)) {
      const value = trimmed.slice(prefix.length).trim();
      if (!value) return null;
      try {
        return decodeURIComponent(value);
      } catch {
        return value;
      }
    }
  }
  return null;
}

function parseWsSubprotocolTicket(header: string | string[] | undefined): {
  hasRoomProtocol: boolean;
  ticket: string | null;
} {
  const raw = Array.isArray(header) ? header.join(',') : header;
  if (!raw || typeof raw !== 'string') {
    return { hasRoomProtocol: false, ticket: null };
  }
  let hasRoomProtocol = false;
  let ticket: string | null = null;
  for (const entry of raw.split(',')) {
    const token = entry.trim();
    if (!token) continue;
    if (token === ROOM_WS_SUBPROTOCOL) {
      hasRoomProtocol = true;
    } else if (token.startsWith(WS_TICKET_PROTOCOL_PREFIX) && !ticket) {
      const candidate = token.slice(WS_TICKET_PROTOCOL_PREFIX.length).trim();
      if (candidate) ticket = candidate;
    }
  }
  return { hasRoomProtocol, ticket };
}

export interface RoomTransport {
  publish: (channel: string, message: string) => Promise<unknown>;
  subscribe: (
    channel: string,
    onMessage: (message: string) => void,
    onError?: (err: unknown) => void,
  ) => Promise<() => Promise<void>>;
}

export interface Store {
  mget: (...keys: string[]) => Promise<Array<string | null>>;
  set: (key: string, value: string, expiryMode: 'EX', ttlSec: number) => Promise<unknown>;
  del: (...keys: string[]) => Promise<unknown>;
}

export class RoomHub {
  private readonly instanceId: string;
  private readonly transport?: RoomTransport;
  private readonly store?: Store;
  private readonly streamStore?: StreamStore;
  private leaseStore: PeerLeaseStore;
  private rooms = new Map<string, RoomState>();
  private localRevocations = new Map<string, number>();
  private closedRooms = new Map<string, { closedAtSec: number; expiresAtMs: number }>();
  private activeStreams = new Map<string, ActiveStreamEntry>();
  private sharedStreamReader: (StreamStore & {
    quit?: () => Promise<unknown>;
    disconnect?: () => void;
    on?: (event: string, listener: (err: unknown) => void) => void;
  }) | null = null;
  private sharedStreamLoop: Promise<void> | null = null;
  private sharedStreamStopping = false;

  constructor(options?: {
    instanceId?: string;
    transport?: RoomTransport;
    store?: Store;
    streamStore?: StreamStore;
    leaseStore?: PeerLeaseStore;
  }) {
    this.instanceId = options?.instanceId || ROOM_INSTANCE_ID;
    this.transport = options?.transport;
    this.store = options?.store;
    this.streamStore = options?.streamStore;
    this.leaseStore = options?.leaseStore ?? createPostgresPeerLeaseStore();
  }

  private getStreamStore(): StreamStore | null {
    if (this.streamStore) return this.streamStore;
    return hasLiveValkey() ? (valkey as unknown as StreamStore) : null;
  }

  setLeaseStore(leaseStore?: PeerLeaseStore): void {
    this.leaseStore = leaseStore ?? createPostgresPeerLeaseStore();
  }

  async mintPeerLease(params: {
    songId: string;
    userAddress: string;
    role: MemberRole;
    clientId?: string;
    ttlMs?: number;
  }): Promise<PeerLease> {
    const lease = await this.leaseStore.mint({
      songId: params.songId,
      userAddress: params.userAddress,
      role: params.role,
      clientId: params.clientId,
      ttlMs: params.ttlMs ?? TICKET_TTL_MS,
    });
    const room = this.rooms.get(params.songId);
    if (room) {
      room.peerOwners.set(lease.peerId, normalizeAddress(lease.userAddress));
    }
    return lease;
  }

  private getRevocationStore(): Store | null {
    if (this.store) return this.store;
    return hasLiveValkey() ? valkey : null;
  }

  private hasPubSub(): boolean {
    return Boolean(this.transport || hasLiveValkey());
  }

  private revocationKey(songId: string, userAddress: string): string {
    return `${songId}:${normalizeAddress(userAddress)}`;
  }

  private recordLocalRevocation(songId: string, userAddress: string): void {
    const now = Date.now();
    if (this.localRevocations.size > 1000) {
      for (const [k, exp] of this.localRevocations.entries()) {
        if (exp <= now) this.localRevocations.delete(k);
      }
    }
    this.localRevocations.set(this.revocationKey(songId, userAddress), now + REVOCATION_TTL_MS);
  }

  private clearLocalRevocation(songId: string, userAddress: string): void {
    this.localRevocations.delete(this.revocationKey(songId, userAddress));
  }

  private recordLocalRoomClose(songId: string, closedAtSec: number): void {
    const now = Date.now();
    if (this.closedRooms.size > 1000) {
      for (const [k, entry] of this.closedRooms.entries()) {
        if (entry.expiresAtMs <= now) this.closedRooms.delete(k);
      }
    }
    this.closedRooms.set(songId, { closedAtSec, expiresAtMs: now + REVOCATION_TTL_MS });
  }

  private clearLocalRoomClose(songId: string): void {
    this.closedRooms.delete(songId);
  }

  isRoomClosedLocally(songId: string, tokenIatSec?: number): boolean {
    const entry = this.closedRooms.get(songId);
    if (!entry) return false;
    if (entry.expiresAtMs <= Date.now()) {
      this.closedRooms.delete(songId);
      return false;
    }
    return tokenIatSec === undefined || tokenIatSec <= entry.closedAtSec;
  }

  isLocallyRevoked(songId: string, userAddress: string): boolean {
    const key = this.revocationKey(songId, userAddress);
    const exp = this.localRevocations.get(key);
    if (exp === undefined) return false;
    if (exp <= Date.now()) {
      this.localRevocations.delete(key);
      return false;
    }
    return true;
  }

  async isRevokedAsync(songId: string, userAddress: string, tokenIatSec?: number): Promise<boolean> {
    const target = normalizeAddress(userAddress);
    const store = this.getRevocationStore();
    if (store) {
      try {
        const keys =
          tokenIatSec !== undefined
            ? [`room:revoked:${songId}:${target}`, `room:revoked:${songId}:*`]
            : [`room:revoked:${songId}:${target}`];
        const values = await store.mget(...keys);
        if (values[0]) {
          this.recordLocalRevocation(songId, target);
          return true;
        }
        this.clearLocalRevocation(songId, target);
        if (tokenIatSec !== undefined) {
          const closedRaw = values[1];
          if (closedRaw) {
            const closedAt = Number.parseInt(closedRaw, 10);
            if (Number.isFinite(closedAt)) {
              this.recordLocalRoomClose(songId, closedAt);
              if (tokenIatSec <= closedAt) return true;
            }
          } else {
            this.clearLocalRoomClose(songId);
          }
        }
        return false;
      } catch (err) {
        warnRooms(`isRevokedAsync(${songId})`, err);
      }
    }
    if (this.isLocallyRevoked(songId, target)) return true;
    if (tokenIatSec !== undefined && this.isRoomClosedLocally(songId, tokenIatSec)) return true;
    return false;
  }

  unrevokeUser(songId: string, userAddress: string): void {
    const target = normalizeAddress(userAddress);
    this.clearLocalRevocation(songId, target);
    const store = this.getRevocationStore();
    if (store) {
      void store
        .del(`room:revoked:${songId}:${target}`)
        .catch((err) => warnRooms(`unrevokeUser(${songId})`, err));
    }
    this.publishCrossPod(songId, {
      type: 'unrevoke',
      songId,
      userAddress: target,
      ts: Date.now(),
    });
  }

  async unrevokeUserAsync(
    songId: string,
    userAddress: string,
  ): Promise<{ unrevoked: boolean }> {
    const target = normalizeAddress(userAddress);
    this.clearLocalRevocation(songId, target);
    const event = {
      type: 'unrevoke',
      songId,
      userAddress: target,
      ts: Date.now(),
    };
    const tasks: Array<Promise<unknown>> = [];
    const store = this.getRevocationStore();
    if (store) {
      tasks.push(
        store
          .del(`room:revoked:${songId}:${target}`)
          .catch((err) => warnRooms(`unrevokeUserAsync.del(${songId})`, err)),
      );
    }
    if (this.hasPubSub()) {
      const channel = `room:events:${songId}`;
      const body = JSON.stringify({ originPod: this.instanceId, event });
      const pub = this.transport ? this.transport.publish(channel, body) : valkey.publish(channel, body);
      tasks.push(pub.catch((err) => warnRooms(`unrevokeUserAsync.pub(${songId})`, err)));
    }
    await Promise.all(tasks);
    return { unrevoked: true };
  }

  private cancelIdleEviction(room: RoomState): void {
    if (room.idleTimer) {
      clearTimeout(room.idleTimer);
      room.idleTimer = undefined;
    }
  }

  private disposeRoom(room: RoomState): void {
    this.cancelIdleEviction(room);
    this.unregisterRoomStream(room.songId, room);
    void room.stopValkeySub?.().catch((err) => warnRooms(`disposeRoom.stopSub(${room.songId})`, err));
    try {
      room.doc.free();
    } catch (err) {
      warnRooms(`disposeRoom.free(${room.songId})`, err);
    }
  }

  private compactRoomDoc(room: RoomState): RoomSnapshotState | null {
    if (!room.hasLoroState) return null;
    const compacted = room.doc.export({ mode: 'snapshot' });
    const frontier = room.doc.frontiers() as unknown[];
    const snapshotB64 = Buffer.from(compacted).toString('base64');
    const fresh = new LoroDoc();
    fresh.import(compacted);
    try {
      room.doc.free();
    } catch (err) {
      warnRooms(`compactRoomDoc.free(${room.songId})`, err);
    }
    room.doc = fresh;
    room.opsSinceCompact = 0;
    const stream = this.getStreamStore();
    if (stream && room.hydrated) {
      void stream
        .set(
          `room:snapshot:${room.songId}`,
          JSON.stringify({ snapshotB64, frontier, seq: room.seq }),
          'EX',
          ROOM_STATE_TTL_SEC,
        )
        .catch((err) => warnRooms(`compactRoomDoc.persist(${room.songId})`, err));
    }
    return { snapshotB64, frontier, seq: room.seq };
  }

  private ingestLoroBytes(room: RoomState, bytes: Uint8Array): boolean {
    if (bytes.byteLength === 0 || !hasLoroMagic(bytes)) return false;
    try {
      room.doc.import(bytes);
      room.hasLoroState = true;
      room.opsSinceCompact += 1;
      if (room.opsSinceCompact >= ROOM_COMPACT_INTERVAL) {
        this.compactRoomDoc(room);
      }
      return true;
    } catch (err) {
      warnRooms(`ingestLoroBytes(${room.songId})`, err);
      return false;
    }
  }

  private scheduleIdleEviction(room: RoomState): void {
    this.cancelIdleEviction(room);
    if (room.peers.size > 0) return;
    room.idleTimer = setTimeout(() => {
      room.idleTimer = undefined;
      const current = this.rooms.get(room.songId);
      if (!current || current !== room || current.peers.size > 0) return;
      this.disposeRoom(current);
      this.rooms.delete(room.songId);
    }, ROOM_IDLE_EVICT_MS);
    room.idleTimer.unref?.();
  }

  private ingestCrossPodUpdate(songId: string, event: Record<string, unknown>): boolean {
    const room = this.rooms.get(songId);
    if (!room) return false;
    if (
      typeof event.seq !== 'number' ||
      !Number.isFinite(event.seq) ||
      typeof event.updateB64 !== 'string' ||
      typeof event.userAddress !== 'string' ||
      typeof event.clientId !== 'string'
    ) {
      return false;
    }
    if (room.ops.some((op) => op.seq === event.seq)) {
      return false;
    }
    const decoded = Buffer.from(event.updateB64, 'base64');
    const bytes = new Uint8Array(decoded.buffer, decoded.byteOffset, decoded.byteLength);
    try {
      inspectLoroUpdate(room, bytes, WS_LORO_CHUNK_MAX_TOTAL_BYTES);
      validateLoroStateSandbox(room, bytes, typeof event.version === 'string' ? event.version : undefined);
    } catch (err) {
      warnRooms(`ingestCrossPodUpdate.reject(${songId})`, err);
      return false;
    }
    if (!this.ingestLoroBytes(room, bytes)) {
      return false;
    }
    if (event.seq > room.seq) {
      room.seq = event.seq;
    }
    if (typeof event.peerId === 'string' && event.peerId) {
      room.peerOwners.set(event.peerId, normalizeAddress(event.userAddress));
    }
    const envelope: LoroUpdateEnvelope = {
      seq: event.seq,
      songId,
      userAddress: normalizeAddress(event.userAddress),
      clientId: event.clientId,
      ...(typeof event.peerId === 'string' && event.peerId ? { peerId: event.peerId } : {}),
      updateB64: event.updateB64,
      ...(typeof event.version === 'string' && event.version ? { version: event.version } : {}),
      ...(typeof event.origin === 'string' && event.origin ? { origin: event.origin } : {}),
      ts: typeof event.ts === 'number' && Number.isFinite(event.ts) ? event.ts : Date.now(),
    };
    room.ops.push(envelope);
    if (room.ops.length > 1 && room.ops[room.ops.length - 2].seq > envelope.seq) {
      room.ops.sort((a, b) => a.seq - b.seq);
    }
    if (room.ops.length > MAX_ROOM_OPS) {
      room.ops.splice(0, room.ops.length - MAX_ROOM_OPS);
    }
    return true;
  }

  private registerRoomStream(songId: string, room: RoomState, startId = '0-0'): void {
    const stream = this.getStreamStore();
    if (!stream || this.transport) return;
    if (this.rooms.get(songId) !== room) return;
    const streamKey = `room:ops:${songId}`;
    const groupName = `pod-${this.instanceId}`;
    this.activeStreams.set(streamKey, {
      songId,
      room,
      streamKey,
      groupName,
      startId: startId || '0-0',
      groupReady: false,
      drainPending: false,
    });
    this.sharedStreamStopping = false;
    this.ensureSharedStreamLoop();
  }

  private unregisterRoomStream(songId: string, room: RoomState): void {
    const streamKey = `room:ops:${songId}`;
    const existing = this.activeStreams.get(streamKey);
    if (!existing || existing.room !== room) return;
    this.activeStreams.delete(streamKey);
    const stream = this.getStreamStore();
    if (stream) {
      void stream.xgroup('DESTROY', streamKey, existing.groupName).catch((err) => {
        warnRooms(`streamConsumer.destroyGroup(${songId})`, err);
      });
    }
    if (this.activeStreams.size === 0) {
      this.stopSharedStreamReader();
    }
  }

  private stopSharedStreamReader(): void {
    this.sharedStreamStopping = true;
    const reader = this.sharedStreamReader;
    this.sharedStreamReader = null;
    if (reader) {
      try {
        reader.disconnect?.();
      } catch {
        // ignore disconnect errors during teardown
      }
    }
  }

  private ensureSharedStreamLoop(): void {
    if (this.sharedStreamLoop) return;
    const baseStream = this.getStreamStore();
    if (!baseStream) return;

    this.sharedStreamLoop = (async () => {
      let backoffMs = STREAM_RECONNECT_BASE_MS;
      const consumerName = this.instanceId;
      const groupName = `pod-${this.instanceId}`;

      try {
        while (!this.sharedStreamStopping && this.activeStreams.size > 0) {
          try {
            if (!this.sharedStreamReader) {
              if (typeof baseStream.duplicate === 'function') {
                const dup = baseStream.duplicate({
                  maxRetriesPerRequest: null,
                  commandTimeout: undefined,
                  socketTimeout: undefined,
                  enableOfflineQueue: true,
                  keepAlive: 10000,
                });
                dup.on?.('error', (err) => warnRooms('sharedStreamReader', err));
                this.sharedStreamReader = dup;
              } else {
                this.sharedStreamReader = baseStream;
              }
            }
            const reader = this.sharedStreamReader;
            const entries = [...this.activeStreams.values()].filter((e) => this.rooms.get(e.songId) === e.room);
            if (entries.length === 0) break;

            for (const entry of entries) {
              if (entry.groupReady) continue;
              try {
                await reader.xgroup('CREATE', entry.streamKey, entry.groupName, entry.startId, 'MKSTREAM');
              } catch (err: any) {
                if (!String(err?.message || '').includes('BUSYGROUP')) {
                  throw err;
                }
              }
              entry.groupReady = true;
            }

            const processStreamMessages = async (
              reply: Array<[string, Array<[string, string[]]>]> | null,
            ): Promise<number> => {
              if (!reply || this.sharedStreamStopping) return 0;
              let processed = 0;
              for (const [streamKey, messages] of reply) {
                const target = this.activeStreams.get(streamKey);
                if (!target || this.rooms.get(target.songId) !== target.room) continue;
                for (const [entryId, fields] of messages) {
                  processed += 1;
                  let originPod = '';
                  let payloadRaw = '';
                  for (let i = 0; i < fields.length - 1; i += 2) {
                    if (fields[i] === 'originPod') originPod = fields[i + 1];
                    else if (fields[i] === 'payload') payloadRaw = fields[i + 1];
                  }
                  target.startId = entryId;
                  if (originPod !== this.instanceId && payloadRaw) {
                    try {
                      const envelope = JSON.parse(payloadRaw) as Record<string, unknown>;
                      const event = { type: 'loro_update', ...envelope };
                      if (this.ingestCrossPodUpdate(target.songId, event)) {
                        this.broadcastLocal(target.songId, event);
                      }
                    } catch (err) {
                      warnRooms(`streamConsumer.parse(${target.songId})`, err);
                    }
                  }
                  await reader.xack(streamKey, target.groupName, entryId).catch((ackErr) => {
                    warnRooms(`streamConsumer.xack(${target.songId})`, ackErr);
                  });
                }
              }
              return processed;
            };

            // On reconnect, drain un-ACKed PEL messages ('0') before resuming live '>' reads.
            for (const entry of entries) {
              if (!entry.drainPending || this.sharedStreamStopping) continue;
              while (!this.sharedStreamStopping && this.rooms.get(entry.songId) === entry.room) {
                const pelReply = await reader.xreadgroup(
                  'GROUP',
                  entry.groupName,
                  consumerName,
                  'COUNT',
                  64,
                  'STREAMS',
                  entry.streamKey,
                  '0',
                );
                const count = await processStreamMessages(pelReply);
                if (count === 0) {
                  entry.drainPending = false;
                  break;
                }
              }
            }

            const streamKeys = entries.map((e) => e.streamKey);
            const streamIds = entries.map(() => '>');
            const reply = await reader.xreadgroup(
              'GROUP',
              groupName,
              consumerName,
              'COUNT',
              64,
              'BLOCK',
              STREAM_READ_BLOCK_MS,
              'STREAMS',
              ...streamKeys,
              ...streamIds,
            );

            backoffMs = STREAM_RECONNECT_BASE_MS;
            await processStreamMessages(reply);
          } catch (err) {
            if (this.sharedStreamStopping || this.activeStreams.size === 0) break;
            warnRooms('sharedStreamConsumer.reconnect', err);
            for (const entry of this.activeStreams.values()) {
              entry.groupReady = false;
              entry.drainPending = true;
            }
            if (this.sharedStreamReader && this.sharedStreamReader !== baseStream) {
              const failed = this.sharedStreamReader;
              this.sharedStreamReader = null;
              try {
                failed.disconnect?.();
              } catch {
                // ignore disconnect errors during reconnect
              }
            }
            await new Promise((resolve) => setTimeout(resolve, backoffMs));
            backoffMs = Math.min(STREAM_RECONNECT_MAX_MS, backoffMs * 2);
          }
        }
      } finally {
        const reader = this.sharedStreamReader;
        this.sharedStreamReader = null;
        if (reader && reader !== baseStream) {
          await reader.quit?.().catch(() => {
            reader.disconnect?.();
          });
        }
        this.sharedStreamLoop = null;
        if (!this.sharedStreamStopping && this.activeStreams.size > 0) {
          this.ensureSharedStreamLoop();
        }
      }
    })();
  }

  private async hydrateRoomAsync(room: RoomState): Promise<void> {
    if (room.hydrated) return;
    if (room.hydrationPromise) return room.hydrationPromise;

    const stream = this.getStreamStore();
    if (!stream) {
      room.hydrated = true;
      return;
    }

    const songId = room.songId;
    const promise = (async () => {
      let lastStreamId = '0-0';
      let succeeded = false;
      try {
        const rawSnap = await stream.get(`room:snapshot:${songId}`);
        if (rawSnap) {
          try {
            const parsed = JSON.parse(rawSnap) as RoomSnapshotState;
            if (parsed && typeof parsed.snapshotB64 === 'string' && parsed.snapshotB64.length > 0) {
              const snapBuf = Buffer.from(parsed.snapshotB64, 'base64');
              const snapBytes = new Uint8Array(snapBuf.buffer, snapBuf.byteOffset, snapBuf.byteLength);
              if (snapBytes.byteLength > 0 && hasLoroMagic(snapBytes)) {
                room.doc.import(snapBytes);
                room.hasLoroState = true;
                if (typeof parsed.seq === 'number' && Number.isFinite(parsed.seq) && parsed.seq > room.seq) {
                  room.seq = parsed.seq;
                }
              }
            }
          } catch (snapErr) {
            warnRooms(`hydrateRoom.snapshot(${songId})`, snapErr);
          }
        }

        const entries = await stream.xrange(`room:ops:${songId}`, '-', '+');
        if (Array.isArray(entries) && entries.length > 0) {
          const seenSeqs = new Set(room.ops.map((op) => op.seq));
          for (const [entryId, fields] of entries) {
            lastStreamId = entryId;
            let payloadRaw = '';
            for (let i = 0; i < fields.length - 1; i += 2) {
              if (fields[i] === 'payload') {
                payloadRaw = fields[i + 1];
                break;
              }
            }
            if (!payloadRaw) continue;
            try {
              const envelope = JSON.parse(payloadRaw) as LoroUpdateEnvelope;
              if (
                !envelope ||
                typeof envelope.seq !== 'number' ||
                !Number.isFinite(envelope.seq) ||
                typeof envelope.updateB64 !== 'string'
              ) {
                continue;
              }
              const buf = Buffer.from(envelope.updateB64, 'base64');
              const bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
              if (bytes.byteLength > 0 && hasLoroMagic(bytes)) {
                try {
                  room.doc.import(bytes);
                  room.hasLoroState = true;
                } catch (impErr) {
                  warnRooms(`hydrateRoom.import(${songId}:${envelope.seq})`, impErr);
                  continue;
                }
              }
              if (envelope.seq > room.seq) {
                room.seq = envelope.seq;
              }
              if (envelope.peerId && envelope.userAddress) {
                room.peerOwners.set(envelope.peerId, normalizeAddress(envelope.userAddress));
              }
              if (!seenSeqs.has(envelope.seq)) {
                seenSeqs.add(envelope.seq);
                room.ops.push(envelope);
              }
            } catch (parseErr) {
              warnRooms(`hydrateRoom.parse(${songId})`, parseErr);
            }
          }
          if (room.ops.length > 1) {
            room.ops.sort((a, b) => a.seq - b.seq);
          }
          if (room.ops.length > MAX_ROOM_OPS) {
            room.ops.splice(0, room.ops.length - MAX_ROOM_OPS);
          }
        }
        succeeded = true;
      } catch (err) {
        warnRooms(`hydrateRoom(${songId})`, err);
      } finally {
        room.hydrationPromise = undefined;
        if (succeeded) {
          room.hydrated = true;
          if (this.rooms.get(songId) === room) {
            this.registerRoomStream(songId, room, lastStreamId);
          }
        }
      }
    })();

    room.hydrationPromise = promise;
    return promise;
  }

  async ensureRoomHydrated(songId: string): Promise<void> {
    const room = this.getOrCreate(songId);
    await this.hydrateRoomAsync(room);
  }

  private getOrCreate(songId: string): RoomState {
    let room = this.rooms.get(songId);
    if (!room) {
      const hasBackingStream = Boolean(this.getStreamStore());
      room = {
        songId,
        seq: 0,
        ops: [],
        doc: new LoroDoc(),
        hasLoroState: false,
        hydrated: !hasBackingStream,
        opsSinceCompact: 0,
        peers: new Map(),
        presence: new Map(),
        peerOwners: new Map(),
      };
      this.rooms.set(songId, room);
      if (hasBackingStream && !this.transport) {
        void this.hydrateRoomAsync(room);
      }
      if (this.hasPubSub()) {
        const createdRoom = room;
        const onMessage = (raw: string) => {
          if (raw === 'reconnected') return;
          try {
            const msg = JSON.parse(raw) as { originPod?: string; event?: Record<string, unknown> };
            if (msg.originPod === this.instanceId || !msg.event) return;
            const event = msg.event;
            if (event.type === 'kick' && typeof event.userAddress === 'string') {
              this.recordLocalRevocation(songId, event.userAddress);
              this.kickLocalPeers(songId, event.userAddress);
              return;
            }
            if (event.type === 'unrevoke' && typeof event.userAddress === 'string') {
              this.clearLocalRevocation(songId, event.userAddress);
              return;
            }
            if (event.type === 'room_closed') {
              const closedAt =
                typeof event.closedAt === 'number' && Number.isFinite(event.closedAt)
                  ? Math.floor(event.closedAt)
                  : Math.floor(Date.now() / 1000);
              this.recordLocalRoomClose(songId, closedAt);
              this.closeLocalRoom(songId);
              return;
            }
            if (event.type === 'opus_frame' && typeof event.frameB64 === 'string') {
              const payload = Buffer.from(event.frameB64, 'base64');
              if (
                payload.byteLength >= 2 &&
                payload.byteLength <= MAX_WS_OPUS_BYTES &&
                payload[0] === WS_FRAME_OPUS
              ) {
                this.broadcastBinaryLocal(songId, payload);
              }
              return;
            }
            if (event.type === 'loro_update') {
              if (!this.ingestCrossPodUpdate(songId, event)) {
                return;
              }
            } else if (event.type === 'presence' && event.presence && typeof event.presence === 'object') {
              const currentRoom = this.rooms.get(songId);
              const p = event.presence as CursorPresence;
              if (currentRoom && typeof p.clientId === 'string') {
                currentRoom.presence.set(p.clientId, p);
              }
            }
            this.broadcastLocal(songId, event);
          } catch (err) {
            warnRooms(`pubsub.parse(${songId})`, err);
          }
        };
        const subPromise = this.transport
          ? this.transport.subscribe(`room:events:${songId}`, onMessage, (subErr) =>
              warnRooms(`pubsub.stream(${songId})`, subErr),
            )
          : subscribeChannel(`room:events:${songId}`, onMessage, (subErr) =>
              warnRooms(`pubsub.stream(${songId})`, subErr),
            );
        void subPromise
          .then((stop) => {
            if (this.rooms.get(songId) === createdRoom) {
              createdRoom.stopValkeySub = stop;
            } else {
              void stop().catch((err) => warnRooms(`pubsub.stopStale(${songId})`, err));
            }
          })
          .catch((err) => warnRooms(`pubsub.subscribe(${songId})`, err));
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
      } catch (err) {
        console.warn(`[Rooms] Failed to send JSON frame to peer ${peer.id}:`, err);
      }
    }
  }

  private broadcastBinaryLocal(songId: string, payload: Buffer, excludePeerId?: string): number {
    const room = this.rooms.get(songId);
    if (!room) return 0;
    let delivered = 0;
    for (const peer of room.peers.values()) {
      if (excludePeerId && peer.id === excludePeerId) continue;
      if (typeof peer.sendBinary !== 'function') continue;
      try {
        peer.sendBinary(payload);
        delivered += 1;
      } catch (err) {
        console.warn(`[Rooms] Failed to send binary frame to peer ${peer.id}:`, err);
      }
    }
    return delivered;
  }

  broadcastBinary(songId: string, payload: Buffer, excludePeerId?: string): number {
    const delivered = this.broadcastBinaryLocal(songId, payload, excludePeerId);
    if (
      payload.byteLength >= 2 &&
      payload.byteLength <= MAX_WS_OPUS_BYTES &&
      payload[0] === WS_FRAME_OPUS
    ) {
      this.publishCrossPod(songId, {
        type: 'opus_frame',
        songId,
        frameB64: payload.toString('base64'),
        ts: Date.now(),
      });
    }
    return delivered;
  }

  private publishCrossPod(songId: string, event: Record<string, unknown>): void {
    if (!this.hasPubSub()) return;
    const channel = `room:events:${songId}`;
    const body = JSON.stringify({ originPod: this.instanceId, event });
    const pub = this.transport ? this.transport.publish(channel, body) : valkey.publish(channel, body);
    void pub.catch((err) => warnRooms(`publishCrossPod(${songId})`, err));
  }

  join(songId: string, peer: RoomPeer): { latestSeq: number; presence: CursorPresence[] } {
    const room = this.getOrCreate(songId);
    this.cancelIdleEviction(room);
    room.peers.set(peer.id, peer);
    if (peer.peerId && isValidPeerIdString(peer.peerId)) {
      room.peerOwners.set(peer.peerId, normalizeAddress(peer.userAddress));
    }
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
      void valkey.hdel(`room:presence:${songId}`, peerId).catch((err) => warnRooms(`leave.hdel(${songId})`, err));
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
    if (room.peers.size === 0) {
      this.scheduleIdleEviction(room);
    }
  }

  private kickLocalPeers(songId: string, userAddress: string): number {
    const room = this.rooms.get(songId);
    if (!room) return 0;
    const target = normalizeAddress(userAddress);
    for (const [peerId, owner] of room.peerOwners.entries()) {
      if (owner === target) room.peerOwners.delete(peerId);
    }
    let kicked = 0;
    for (const peer of [...room.peers.values()]) {
      if (normalizeAddress(peer.userAddress) === target) {
        try {
          peer.send({ type: 'kicked', songId, reason: 'Membership revoked' });
        } catch (err) {
          console.warn(`[Rooms] Failed to notify kicked peer ${peer.id}:`, err);
        }
        peer.close();
        this.leave(songId, peer.id);
        kicked += 1;
      }
    }
    return kicked;
  }

  private closeLocalRoom(songId: string, reason = 'Room closed'): { closedPeers: number; activeAddresses: string[] } {
    const room = this.rooms.get(songId);
    if (!room) return { closedPeers: 0, activeAddresses: [] };
    const addresses = new Set<string>();
    let closedPeers = 0;
    for (const peer of [...room.peers.values()]) {
      addresses.add(normalizeAddress(peer.userAddress));
      try {
        peer.send({ type: 'room_closed', songId, reason });
      } catch (err) {
        console.warn(`[Rooms] Failed to notify peer ${peer.id} of room close:`, err);
      }
      try {
        peer.close();
      } catch (err) {
        warnRooms(`closeLocalRoom.close(${peer.id})`, err);
      }
      closedPeers += 1;
    }
    for (const p of room.presence.values()) {
      if (p.userAddress) addresses.add(normalizeAddress(p.userAddress));
    }
    this.disposeRoom(room);
    this.rooms.delete(songId);
    return { closedPeers, activeAddresses: [...addresses].sort() };
  }

  kickUser(songId: string, userAddress: string): void {
    const target = normalizeAddress(userAddress);
    this.recordLocalRevocation(songId, target);
    const store = this.getRevocationStore();
    if (store) {
      void store
        .set(`room:revoked:${songId}:${target}`, '1', 'EX', REVOCATION_TTL_SEC)
        .catch((err) => {
          console.warn(`[Rooms] Failed to persist revocation for ${songId}:${target}:`, err);
        });
    }
    void this.leaseStore.revokeUser(songId, target).catch((err) => warnRooms(`kickUser.revokeLease(${songId})`, err));
    this.publishCrossPod(songId, {
      type: 'kick',
      songId,
      userAddress: target,
      ts: Date.now(),
    });
    this.kickLocalPeers(songId, target);
  }

  async kickUserAsync(
    songId: string,
    userAddress: string,
  ): Promise<{ revoked: boolean; kickedPeers: number }> {
    const target = normalizeAddress(userAddress);
    this.recordLocalRevocation(songId, target);
    const localKicked = this.kickLocalPeers(songId, target);
    const event = {
      type: 'kick',
      songId,
      userAddress: target,
      ts: Date.now(),
    };
    const tasks: Array<Promise<unknown>> = [
      this.leaseStore.revokeUser(songId, target).catch((err) => warnRooms(`kickUserAsync.revokeLease(${songId})`, err)),
    ];
    const store = this.getRevocationStore();
    if (store) {
      tasks.push(
        store.set(`room:revoked:${songId}:${target}`, '1', 'EX', REVOCATION_TTL_SEC).catch((err) => {
          console.warn(`[Rooms] Failed to persist async revocation for ${songId}:${target}:`, err);
        }),
      );
    }
    if (this.hasPubSub()) {
      const channel = `room:events:${songId}`;
      const body = JSON.stringify({ originPod: this.instanceId, event });
      const pub = this.transport ? this.transport.publish(channel, body) : valkey.publish(channel, body);
      tasks.push(
        pub.catch((err) => {
          console.warn(`[Rooms] Failed to publish kick event for ${songId}:${target}:`, err);
        }),
      );
    }
    await Promise.all(tasks);
    return { revoked: true, kickedPeers: localKicked > 0 ? localKicked : 1 };
  }

  async closeRoomAsync(songId: string): Promise<{
    closed: boolean;
    songId: string;
    closedPeers: number;
    revokedUsers: string[];
  }> {
    const closedAtSec = Math.floor(Date.now() / 1000);
    this.recordLocalRoomClose(songId, closedAtSec);
    const { closedPeers, activeAddresses } = this.closeLocalRoom(songId);
    for (const addr of activeAddresses) {
      this.recordLocalRevocation(songId, addr);
    }
    const event = {
      type: 'room_closed',
      songId,
      closedAt: closedAtSec,
      ts: Date.now(),
    };
    const tasks: Array<Promise<unknown>> = [
      this.leaseStore.revokeRoom(songId).catch((err) => warnRooms(`closeRoomAsync.revokeLease(${songId})`, err)),
    ];
    const store = this.getRevocationStore();
    if (store) {
      const closedVal = String(closedAtSec);
      tasks.push(
        store.set(`room:revoked:${songId}:*`, closedVal, 'EX', REVOCATION_TTL_SEC).catch((err) => {
          warnRooms(`closeRoomAsync.roomMarker(${songId})`, err);
        }),
        store.del(`room:presence:${songId}`).catch((err) => {
          warnRooms(`closeRoomAsync.delPresence(${songId})`, err);
        }),
      );
      for (const addr of activeAddresses) {
        tasks.push(
          store.set(`room:revoked:${songId}:${addr}`, '1', 'EX', REVOCATION_TTL_SEC).catch((err) => {
            warnRooms(`closeRoomAsync.roomUser(${songId})`, err);
          }),
        );
      }
    }
    if (this.hasPubSub()) {
      const channel = `room:events:${songId}`;
      const body = JSON.stringify({ originPod: this.instanceId, event });
      const pub = this.transport ? this.transport.publish(channel, body) : valkey.publish(channel, body);
      tasks.push(pub.catch((err) => warnRooms(`closeRoomAsync.pub(${songId})`, err)));
    }
    await Promise.all(tasks);
    return {
      closed: true,
      songId,
      closedPeers,
      revokedUsers: activeAddresses,
    };
  }

  private verifySyncPeerOwnership(
    room: RoomState,
    userAddress: string,
    authorPeers: string[],
    ticketPeerId?: string,
  ): void {
    const cleanUser = normalizeAddress(userAddress);
    if (authorPeers.length > 1) {
      throw Object.assign(new Error('Loro update cannot author operations for multiple PeerIDs'), { statusCode: 403 });
    }
    if (ticketPeerId) {
      if (authorPeers.length === 1 && authorPeers[0] !== ticketPeerId) {
        throw Object.assign(new Error('Update PeerID does not match authenticated peer lease'), { statusCode: 403 });
      }
      const existingOwner = room.peerOwners.get(ticketPeerId);
      if (existingOwner && existingOwner !== cleanUser) {
        throw Object.assign(new Error('PeerID lease belongs to another collaborator'), { statusCode: 403 });
      }
      room.peerOwners.set(ticketPeerId, cleanUser);
      return;
    }
    if (authorPeers.length === 1) {
      const peerId = authorPeers[0];
      const existingOwner = room.peerOwners.get(peerId);
      if (existingOwner && existingOwner !== cleanUser) {
        throw Object.assign(new Error('PeerID lease belongs to another collaborator'), { statusCode: 403 });
      }
      room.peerOwners.set(peerId, cleanUser);
    }
  }

  private commitAdmittedLoroUpdate(params: {
    room: RoomState;
    bytes: Uint8Array;
    songId: string;
    userAddress: string;
    clientId: string;
    peerId?: string;
    updateB64: string;
    version?: string;
    origin?: string;
    excludePeerId?: string;
    seqOverride?: number;
  }): LoroUpdateEnvelope {
    const { room, bytes } = params;
    // Step 6: ingest into canonical RoomDoc FIRST; drop completely (NEVER seq/ops/XADD/broadcast) if ingest fails!
    if (!this.ingestLoroBytes(room, bytes)) {
      throw Object.assign(new Error('Corrupt Loro CRDT update rejected'), { statusCode: 400 });
    }
    const seq = params.seqOverride !== undefined ? Math.max(room.seq + 1, params.seqOverride) : ++room.seq;
    room.seq = seq;
    const envelope: LoroUpdateEnvelope = {
      seq,
      songId: params.songId,
      userAddress: normalizeAddress(params.userAddress),
      clientId: params.clientId,
      ...(params.peerId ? { peerId: params.peerId } : {}),
      updateB64: params.updateB64,
      ...(params.version ? { version: params.version } : {}),
      ...(params.origin ? { origin: params.origin } : {}),
      ts: Date.now(),
    };
    room.ops.push(envelope);
    if (room.ops.length > MAX_ROOM_OPS) {
      room.ops.splice(0, room.ops.length - MAX_ROOM_OPS);
    }
    const stream = this.getStreamStore();
    if (stream) {
      void stream
        .xadd(
          `room:ops:${params.songId}`,
          'MAXLEN',
          '~',
          String(MAX_ROOM_OPS),
          '*',
          'originPod',
          this.instanceId,
          'payload',
          JSON.stringify(envelope),
        )
        .then(() =>
          Promise.all([
            stream.expire(`room:ops:${params.songId}`, ROOM_STATE_TTL_SEC),
            stream.expire(`room:seq:${params.songId}`, ROOM_STATE_TTL_SEC),
          ]),
        )
        .catch((err) => warnRooms(`applyLoroUpdate.persist(${params.songId})`, err));
    }
    const event = { type: 'loro_update', ...envelope };
    this.broadcastLocal(params.songId, event, params.excludePeerId);
    if (this.transport) {
      this.publishCrossPod(params.songId, event);
    }
    if (room.peers.size === 0) {
      this.scheduleIdleEviction(room);
    }
    return envelope;
  }

  applyLoroUpdate(params: {
    songId: string;
    userAddress: string;
    role: MemberRole;
    clientId: string;
    peerId?: string;
    updateB64: string;
    version?: string;
    origin?: string;
    excludePeerId?: string;
    seqOverride?: number;
  }): LoroUpdateEnvelope {
    // Step 1: Role RBAC
    if (params.role === 'viewer') {
      throw Object.assign(new Error('Viewers cannot broadcast CRDT document mutations'), { statusCode: 403 });
    }
    const decoded = Buffer.from(params.updateB64, 'base64');
    const bytes = new Uint8Array(decoded.buffer, decoded.byteOffset, decoded.byteLength);
    const room = this.getOrCreate(params.songId);

    // Steps 2 & 3: Binary header validation & op-count cap
    const inspection = inspectLoroUpdate(room, bytes);

    // Step 4: Authenticated PeerID lease ownership (in-room check for sync path)
    this.verifySyncPeerOwnership(room, params.userAddress, inspection.authorPeers, params.peerId);

    // Step 5: Sandbox schema version & state bounds validation
    validateLoroStateSandbox(room, bytes, params.version);

    // Step 6: Atomic ingest + fan-out
    return this.commitAdmittedLoroUpdate({
      room,
      bytes,
      songId: params.songId,
      userAddress: params.userAddress,
      clientId: params.clientId,
      peerId: params.peerId ?? inspection.authorPeers[0],
      updateB64: params.updateB64,
      version: params.version,
      origin: params.origin,
      excludePeerId: params.excludePeerId,
      seqOverride: params.seqOverride,
    });
  }

  async applyLoroUpdateAsync(params: {
    songId: string;
    userAddress: string;
    role: MemberRole;
    clientId: string;
    peerId?: string;
    updateB64: string;
    version?: string;
    origin?: string;
    excludePeerId?: string;
    maxBytes?: number;
  }): Promise<LoroUpdateEnvelope> {
    // Step 1: Role RBAC
    if (params.role === 'viewer') {
      throw Object.assign(new Error('Viewers cannot broadcast CRDT document mutations'), { statusCode: 403 });
    }
    const decoded = Buffer.from(params.updateB64, 'base64');
    const bytes = new Uint8Array(decoded.buffer, decoded.byteOffset, decoded.byteLength);
    const room = this.getOrCreate(params.songId);
    await this.hydrateRoomAsync(room);

    // Steps 2 & 3: Binary header validation & op-count cap
    const maxBytes = params.maxBytes ?? MAX_UPDATE_BYTES;
    const inspection = inspectLoroUpdate(room, bytes, maxBytes);

    // Step 4: Authenticated PeerID lease ownership (verified against peer_leases store)
    const cleanUser = normalizeAddress(params.userAddress);
    if (inspection.authorPeers.length > 1) {
      throw Object.assign(new Error('Loro update cannot author operations for multiple PeerIDs'), { statusCode: 403 });
    }
    const effectivePeerId = params.peerId ?? inspection.authorPeers[0];
    if (!effectivePeerId) {
      throw Object.assign(new Error('Authenticated PeerID lease is required for CRDT mutations'), { statusCode: 403 });
    }
    if (params.peerId && inspection.authorPeers.length === 1 && inspection.authorPeers[0] !== params.peerId) {
      throw Object.assign(new Error('Update PeerID does not match authenticated peer lease'), { statusCode: 403 });
    }
    const owned = await this.leaseStore.verify({
      songId: params.songId,
      peerId: effectivePeerId,
      userAddress: cleanUser,
      role: params.role,
      ttlMs: TICKET_TTL_MS,
    });
    if (!owned) {
      throw Object.assign(new Error('PeerID lease is invalid, expired, or belongs to another collaborator'), {
        statusCode: 403,
      });
    }
    const knownOwner = room.peerOwners.get(effectivePeerId);
    if (knownOwner && knownOwner !== cleanUser) {
      throw Object.assign(new Error('PeerID lease belongs to another collaborator'), { statusCode: 403 });
    }
    room.peerOwners.set(effectivePeerId, cleanUser);

    // Step 5: Sandbox schema version & state bounds validation
    validateLoroStateSandbox(room, bytes, params.version);

    let seqOverride: number | undefined;
    const stream = this.getStreamStore();
    if (stream) {
      try {
        seqOverride = await stream.incr(`room:seq:${params.songId}`);
        void stream
          .expire(`room:seq:${params.songId}`, ROOM_STATE_TTL_SEC)
          .catch((err) => warnRooms(`applyLoroUpdateAsync.expire(${params.songId})`, err));
      } catch (err) {
        warnRooms(`applyLoroUpdateAsync.incr(${params.songId})`, err);
      }
    }

    // Step 6: Atomic ingest + XADD + fan-out
    return this.commitAdmittedLoroUpdate({
      room,
      bytes,
      songId: params.songId,
      userAddress: cleanUser,
      clientId: params.clientId,
      peerId: effectivePeerId,
      updateB64: params.updateB64,
      version: params.version,
      origin: params.origin,
      excludePeerId: params.excludePeerId,
      seqOverride,
    });
  }

  replayUpdates(songId: string, sinceSeq = 0): LoroUpdateEnvelope[] {
    const room = this.rooms.get(songId);
    if (!room) return [];
    return room.ops.filter((op) => op.seq > sinceSeq);
  }

  async replayUpdatesAsync(songId: string, sinceSeq = 0): Promise<LoroUpdateEnvelope[]> {
    const existingRoom = this.rooms.get(songId);
    if (existingRoom) {
      await this.hydrateRoomAsync(existingRoom);
    }
    const bySeq = new Map<number, LoroUpdateEnvelope>();
    for (const op of this.replayUpdates(songId, sinceSeq)) {
      bySeq.set(op.seq, op);
    }
    const stream = this.getStreamStore();
    if (stream) {
      try {
        const entries = await stream.xrange(`room:ops:${songId}`, '-', '+');
        for (const [, fields] of entries) {
          for (let i = 0; i < fields.length - 1; i += 2) {
            if (fields[i] !== 'payload') continue;
            try {
              const parsed = JSON.parse(fields[i + 1]) as LoroUpdateEnvelope;
              if (parsed && typeof parsed.seq === 'number' && parsed.seq > sinceSeq) {
                bySeq.set(parsed.seq, parsed);
              }
            } catch (err) {
              warnRooms(`replayUpdatesAsync.parse(${songId})`, err);
            }
          }
        }
      } catch (err) {
        warnRooms(`replayUpdatesAsync.xrange(${songId})`, err);
      }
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
        .catch((err) => warnRooms(`updatePresence.persist(${params.songId})`, err));
    }
    const event = { type: 'presence', songId: params.songId, presence: entry };
    this.broadcastLocal(params.songId, event, params.excludePeerId);
    this.publishCrossPod(params.songId, event);
    if (room.peers.size === 0) {
      this.scheduleIdleEviction(room);
    }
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
          } catch (err) {
            warnRooms(`getPresenceAsync.parse(${songId})`, err);
          }
        }
      } catch (err) {
        warnRooms(`getPresenceAsync.hgetall(${songId})`, err);
      }
    }
    return [...merged.values()];
  }

  getRoomSnapshot(songId: string): RoomSnapshotState | null {
    const room = this.rooms.get(songId);
    if (!room || !room.hasLoroState) return null;
    const compacted = room.doc.export({ mode: 'snapshot' });
    return {
      snapshotB64: Buffer.from(compacted).toString('base64'),
      frontier: room.doc.frontiers() as unknown[],
      seq: room.seq,
    };
  }

  compactRoom(songId: string): RoomSnapshotState | null {
    const room = this.rooms.get(songId);
    if (!room || !room.hasLoroState) return null;
    return this.compactRoomDoc(room);
  }

  async getRoomSnapshotAsync(songId: string): Promise<RoomSnapshotState | null> {
    const existingRoom = this.rooms.get(songId);
    if (existingRoom) {
      await this.hydrateRoomAsync(existingRoom);
    }
    const local = this.getRoomSnapshot(songId);
    if (local) return local;
    const stream = this.getStreamStore();
    if (stream) {
      try {
        const raw = await stream.get(`room:snapshot:${songId}`);
        if (raw) {
          const parsed = JSON.parse(raw) as RoomSnapshotState;
          if (parsed && typeof parsed.snapshotB64 === 'string' && parsed.snapshotB64.length > 0) {
            return {
              snapshotB64: parsed.snapshotB64,
              frontier: Array.isArray(parsed.frontier) ? parsed.frontier : [],
              seq: typeof parsed.seq === 'number' && Number.isFinite(parsed.seq) ? parsed.seq : 0,
            };
          }
        }
        const replayed = await this.replayUpdatesAsync(songId, 0);
        if (replayed.length > 0) {
          const doc = new LoroDoc();
          let imported = false;
          try {
            for (const op of replayed) {
              const bytes = Buffer.from(op.updateB64, 'base64');
              if (bytes.byteLength === 0 || !hasLoroMagic(bytes)) continue;
              try {
                doc.import(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
                imported = true;
              } catch (err) {
                warnRooms(`getRoomSnapshotAsync.import(${songId})`, err);
              }
            }
            if (imported) {
              const compacted = doc.export({ mode: 'snapshot' });
              return {
                snapshotB64: Buffer.from(compacted).toString('base64'),
                frontier: doc.frontiers() as unknown[],
                seq: replayed[replayed.length - 1].seq,
              };
            }
          } finally {
            try {
              doc.free();
            } catch (err) {
              warnRooms(`getRoomSnapshotAsync.free(${songId})`, err);
            }
          }
        }
      } catch (err) {
        warnRooms(`getRoomSnapshotAsync(${songId})`, err);
      }
    }
    return null;
  }

  peerCount(songId: string): number {
    return this.rooms.get(songId)?.peers.size ?? 0;
  }

  closeAll(): void {
    this.stopSharedStreamReader();
    for (const room of this.rooms.values()) {
      for (const peer of room.peers.values()) {
        try {
          peer.close();
        } catch (err) {
          warnRooms(`closeAll.peer(${peer.id})`, err);
        }
      }
      this.disposeRoom(room);
    }
    this.activeStreams.clear();
    this.rooms.clear();
    this.localRevocations.clear();
    this.closedRooms.clear();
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
    const pair = await getWalletPair(parsed.value).catch((err) => {
      warnRooms('resolveCollaboratorTarget.getWalletPair', err);
      return null;
    });
    return { userAddress: parsed.value, pair };
  } catch (err) {
    warnRooms('resolveCollaboratorTarget.parseAddress', err);
    const pair = await getWalletPairByAddressOrNickname(trimmed).catch((lookupErr) => {
      warnRooms('resolveCollaboratorTarget.byNickname', lookupErr);
      return null;
    });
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
): Promise<{ userAddress: string; role: MemberRole; peerId?: string }> {
  const query = (request.query ?? {}) as Record<string, unknown>;
  if (typeof query.ticket === 'string' && query.ticket.trim().length > 0) {
    throw Object.assign(new Error('Room ticket must not be passed in URL query parameters'), { statusCode: 401 });
  }

  const headerTicket = typeof request.headers['x-room-ticket'] === 'string' ? request.headers['x-room-ticket'].trim() : '';
  const authHeader = typeof request.headers.authorization === 'string' ? request.headers.authorization.trim() : '';
  const bearerToken = authHeader.startsWith('Bearer ') ? authHeader.slice(7).trim() : '';
  const bearerRoomTicket = bearerToken && bearerToken.split('.').length === 3 ? bearerToken : '';
  const cookieTicket = parseCookieHeader(
    typeof request.headers.cookie === 'string' ? request.headers.cookie : undefined,
    ROOM_TICKET_COOKIE,
  );

  const rawTicket = headerTicket || bearerRoomTicket || cookieTicket || '';

  if (rawTicket) {
    const verified = parseVerifiedRoomTicket(rawTicket, songId);
    if (!verified || (await roomHub.isRevokedAsync(songId, verified.userAddress, verified.iat))) {
      if (headerTicket || cookieTicket) {
        throw Object.assign(new Error('Invalid or expired room ticket'), { statusCode: 401 });
      }
      // If Authorization Bearer was a normal session JWT rather than a room ticket, fall through to session auth.
    } else {
      return { userAddress: verified.userAddress, role: verified.role, peerId: verified.peerId };
    }
  }

  const userAddress = readUser(request);
  if (await roomHub.isRevokedAsync(songId, userAddress)) {
    throw Object.assign(new Error('You do not have access to this studio room'), { statusCode: 403 });
  }
  const role = await getMemberRole(songId, userAddress, readSessionPairedAddresses(request));
  if (!role) throw Object.assign(new Error('You do not have access to this studio room'), { statusCode: 403 });
  return { userAddress, role };
}

export interface RoomsRouterOptions {
  wsHeartbeatMs?: number;
  wsRateLimitMax?: number;
  wsRateLimitWindowMs?: number;
  wsChunkRateLimitMax?: number;
  wsChunkTtlMs?: number;
}

interface PendingChunkTransfer {
  transferId: number;
  chunkCount: number;
  chunks: Array<Buffer | undefined>;
  receivedCount: number;
  totalBytes: number;
  startedAt: number;
}

function extractWsSongId(pathname: string, prefix: string): string | null {
  const start = `${prefix}/`;
  const end = '/ws';
  if (!pathname.startsWith(start) || !pathname.endsWith(end)) return null;
  const rawSegment = pathname.slice(start.length, pathname.length - end.length);
  if (!rawSegment || rawSegment.includes('/')) return null;
  try {
    return decodeURIComponent(rawSegment);
  } catch {
    return null;
  }
}

export const roomsRouter: FastifyPluginAsync<RoomsRouterOptions> = async (fastify, opts) => {
  const wsHeartbeatMs = opts?.wsHeartbeatMs ?? WS_HEARTBEAT_INTERVAL_MS;
  const wsRateLimitMax = opts?.wsRateLimitMax ?? WS_RATE_LIMIT_MAX_MESSAGES;
  const wsRateLimitWindowMs = opts?.wsRateLimitWindowMs ?? WS_RATE_LIMIT_WINDOW_MS;
  const wsChunkRateLimitMax = opts?.wsChunkRateLimitMax ?? WS_RATE_LIMIT_MAX_CHUNKS;
  const wsChunkTtlMs = opts?.wsChunkTtlMs ?? WS_LORO_CHUNK_TTL_MS;

  const wss = new WebSocketServer({
    noServer: true,
    maxPayload: MAX_UPDATE_BYTES + 64 * 1024,
    handleProtocols: (protocols) => (protocols.has(ROOM_WS_SUBPROTOCOL) ? ROOM_WS_SUBPROTOCOL : false),
  });
  const prefix = (fastify.prefix || '/api/rooms').replace(/\/+$/, '');

  const handleUpgrade = (req: IncomingMessage, socket: Duplex, head: Buffer) => {
    let url: URL;
    try {
      url = new URL(req.url || '/', 'http://localhost');
    } catch (err) {
      warnRooms('handleUpgrade.parseUrl', err);
      return;
    }
    const songId = extractWsSongId(url.pathname, prefix);
    if (!songId) return;

    // Never accept tickets in URL query parameters (prevents credential leakage into proxy/CDN/browser logs).
    if (url.searchParams.has('ticket')) {
      socket.write('HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\n');
      socket.destroy();
      return;
    }

    const { hasRoomProtocol, ticket } = parseWsSubprotocolTicket(req.headers['sec-websocket-protocol']);
    if (!hasRoomProtocol || !ticket) {
      socket.write('HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\n');
      socket.destroy();
      return;
    }

    const verified = hasLiveValkey()
      ? parseVerifiedRoomTicket(ticket, songId)
      : verifyRoomTicket(ticket, songId);
    if (!verified) {
      socket.write('HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\n');
      socket.destroy();
      return;
    }
    const sinceSeq = Math.max(0, Number(url.searchParams.get('since') || '0') || 0);
    const clientId = url.searchParams.get('clientId') || randomUUID();

    const finishUpgrade = () => {
      if (socket.destroyed) return;
      wss.handleUpgrade(req, socket, head, (ws: WebSocket) => {
        const sendJson = (payload: Record<string, unknown>) => {
          if (ws.readyState === ws.OPEN) {
            ws.send(JSON.stringify(payload));
          }
        };
        const sendBinary = (payload: Buffer) => {
          if (ws.readyState === ws.OPEN) {
            ws.send(payload, { binary: true });
          }
        };

        const pendingChunks = new Map<number, PendingChunkTransfer>();
        const evictStaleChunks = (now: number) => {
          for (const [tid, transfer] of pendingChunks.entries()) {
            if (now - transfer.startedAt >= wsChunkTtlMs) {
              pendingChunks.delete(tid);
            }
          }
        };

        // Per-socket sliding-window rate limiters (general JSON/Loro, 0x03 chunks, 0x02 Opus).
        const generalTimestamps: number[] = [];
        const chunkTimestamps: number[] = [];
        const opusTimestamps: number[] = [];
        let rateViolations = 0;

        const consumeRateSlot = (timestamps: number[], maxCount: number, windowMs: number, now: number): boolean => {
          const cutoff = now - windowMs;
          while (timestamps.length > 0 && timestamps[0] <= cutoff) {
            timestamps.shift();
          }
          if (timestamps.length >= maxCount) {
            rateViolations += 1;
            sendJson({ type: 'error', code: 429, error: 'WebSocket rate limit exceeded' });
            if (rateViolations >= WS_RATE_LIMIT_MAX_VIOLATIONS) {
              ws.close(1008, 'Rate limit exceeded');
            }
            return false;
          }
          timestamps.push(now);
          rateViolations = 0;
          return true;
        };

        const enforceTicketExpiry = (now: number): boolean => {
          if (now >= verified.exp) {
            sendJson({ type: 'error', code: 401, error: 'Room ticket expired' });
            ws.close(4001, 'Ticket expired');
            return false;
          }
          return true;
        };

        let isAlive = true;
        let cleanedUp = false;
        let heartbeatTimer: ReturnType<typeof setInterval> | undefined;
        let expiryTimer: ReturnType<typeof setTimeout> | undefined;

        const cleanupSocket = () => {
          if (cleanedUp) return;
          cleanedUp = true;
          if (heartbeatTimer) {
            clearInterval(heartbeatTimer);
            heartbeatTimer = undefined;
          }
          if (expiryTimer) {
            clearTimeout(expiryTimer);
            expiryTimer = undefined;
          }
          pendingChunks.clear();
          roomHub.leave(songId, clientId);
        };

        ws.on('pong', () => {
          isAlive = true;
        });

        if (wsHeartbeatMs > 0) {
          heartbeatTimer = setInterval(() => {
            if (ws.readyState !== ws.OPEN) {
              cleanupSocket();
              return;
            }
            const now = Date.now();
            evictStaleChunks(now);
            if (!enforceTicketExpiry(now)) {
              return;
            }
            if (!isAlive) {
              ws.terminate();
              cleanupSocket();
              return;
            }
            isAlive = false;
            try {
              ws.ping();
            } catch {
              ws.terminate();
              cleanupSocket();
            }
          }, wsHeartbeatMs);
          heartbeatTimer.unref?.();
        }

        const remainingMs = Math.max(0, verified.exp - Date.now());
        expiryTimer = setTimeout(() => {
          if (ws.readyState === ws.OPEN) {
            enforceTicketExpiry(Date.now());
          }
        }, Math.min(remainingMs, 0x7fff_ffff));
        expiryTimer.unref?.();

        const peer: RoomPeer = {
          id: clientId,
          userAddress: verified.userAddress,
          role: verified.role,
          peerId: verified.peerId,
          send: sendJson,
          sendBinary,
          close: () => {
            try {
              ws.close();
            } catch (closeErr) {
              console.warn(`[Rooms] Error closing peer socket ${clientId}:`, closeErr);
            }
          },
        };
        const joined = roomHub.join(songId, peer);
        void roomHub
          .ensureRoomHydrated(songId)
          .then(() => Promise.all([roomHub.getPresenceAsync(songId), roomHub.replayUpdatesAsync(songId, sinceSeq)]))
          .then(([presence, missed]) => {
            const latestSeq =
              missed.length > 0 ? Math.max(joined.latestSeq, missed[missed.length - 1].seq) : joined.latestSeq;
            sendJson({
              type: 'hello',
              songId,
              clientId,
              userAddress: verified.userAddress,
              role: verified.role,
              ...(verified.peerId ? { peerId: verified.peerId } : {}),
              latestSeq,
              presence,
            });
            for (const item of missed) {
              sendJson({ type: 'loro_update', ...item });
            }
          })
          .catch((initErr) => {
            console.error(`[Rooms] Failed to initialize WS session for ${songId}:`, initErr);
            sendJson({ type: 'error', code: 500, error: 'Failed to load room state' });
          });

        ws.on('message', (raw, isBinary) => {
          void (async () => {
            try {
              const now = Date.now();
              isAlive = true;
              if (!enforceTicketExpiry(now)) {
                return;
              }
              if (isBinary) {
                const bytes = Buffer.isBuffer(raw)
                  ? raw
                  : Array.isArray(raw)
                    ? Buffer.concat(raw)
                    : Buffer.from(raw as ArrayBuffer);
                if (bytes.byteLength < 2) {
                  sendJson({ type: 'error', code: 400, error: 'Empty binary frame' });
                  ws.close(1003, 'Empty binary frame');
                  return;
                }
                const frameType = bytes[0];
                if (frameType === WS_FRAME_LORO) {
                  if (!consumeRateSlot(generalTimestamps, wsRateLimitMax, wsRateLimitWindowMs, now)) {
                    return;
                  }
                  const env = await roomHub.applyLoroUpdateAsync({
                    songId,
                    userAddress: verified.userAddress,
                    role: verified.role,
                    clientId,
                    peerId: verified.peerId,
                    updateB64: bytes.subarray(1).toString('base64'),
                    excludePeerId: clientId,
                  });
                  sendJson({ type: 'ack', seq: env.seq });
                  return;
                }
                if (frameType === WS_FRAME_LORO_CHUNK) {
                  if (!consumeRateSlot(chunkTimestamps, wsChunkRateLimitMax, wsRateLimitWindowMs, now)) {
                    return;
                  }
                  if (verified.role === 'viewer') {
                    sendJson({ type: 'error', code: 403, error: 'Viewers cannot broadcast CRDT document mutations' });
                    return;
                  }
                  evictStaleChunks(now);
                  if (bytes.byteLength <= WS_LORO_CHUNK_HEADER_BYTES) {
                    sendJson({ type: 'error', code: 400, error: 'Malformed chunked Loro frame header' });
                    return;
                  }
                  const transferId = bytes.readUInt32BE(1);
                  const chunkIndex = bytes.readUInt16BE(5);
                  const chunkCount = bytes.readUInt16BE(7);
                  if (chunkCount < 1 || chunkCount > WS_LORO_CHUNK_MAX_COUNT || chunkIndex >= chunkCount) {
                    sendJson({ type: 'error', code: 400, error: 'Invalid chunked Loro frame bounds' });
                    return;
                  }
                  const chunkPayload = bytes.subarray(WS_LORO_CHUNK_HEADER_BYTES);
                  let transfer = pendingChunks.get(transferId);
                  if (!transfer) {
                    if (pendingChunks.size >= WS_LORO_CHUNK_MAX_CONCURRENT) {
                      sendJson({ type: 'error', code: 429, error: 'Too many concurrent chunked Loro transfers' });
                      return;
                    }
                    transfer = {
                      transferId,
                      chunkCount,
                      chunks: new Array<Buffer | undefined>(chunkCount),
                      receivedCount: 0,
                      totalBytes: 0,
                      startedAt: now,
                    };
                    pendingChunks.set(transferId, transfer);
                  } else if (transfer.chunkCount !== chunkCount) {
                    pendingChunks.delete(transferId);
                    sendJson({ type: 'error', code: 400, error: 'Mismatched chunk count for transfer' });
                    return;
                  } else if (transfer.chunks[chunkIndex] !== undefined) {
                    pendingChunks.delete(transferId);
                    sendJson({ type: 'error', code: 400, error: 'Duplicate chunk index in transfer' });
                    return;
                  }
                  if (transfer.totalBytes + chunkPayload.byteLength > WS_LORO_CHUNK_MAX_TOTAL_BYTES) {
                    pendingChunks.delete(transferId);
                    sendJson({ type: 'error', code: 413, error: 'Chunked Loro update exceeds 16 MiB limit' });
                    return;
                  }
                  transfer.chunks[chunkIndex] = Buffer.from(chunkPayload);
                  transfer.receivedCount += 1;
                  transfer.totalBytes += chunkPayload.byteLength;

                  if (transfer.receivedCount === transfer.chunkCount) {
                    pendingChunks.delete(transferId);
                    const full = Buffer.concat(transfer.chunks as Buffer[], transfer.totalBytes);
                    const env = await roomHub.applyLoroUpdateAsync({
                      songId,
                      userAddress: verified.userAddress,
                      role: verified.role,
                      clientId,
                      peerId: verified.peerId,
                      updateB64: full.toString('base64'),
                      excludePeerId: clientId,
                      maxBytes: WS_LORO_CHUNK_MAX_TOTAL_BYTES,
                    });
                    sendJson({ type: 'ack', seq: env.seq, transferId });
                  }
                  return;
                }
                if (frameType === WS_FRAME_OPUS) {
                  if (!consumeRateSlot(opusTimestamps, WS_OPUS_RATE_LIMIT_MAX_FRAMES, WS_OPUS_RATE_LIMIT_WINDOW_MS, now)) {
                    return;
                  }
                  if (verified.role === 'viewer') {
                    sendJson({ type: 'error', code: 403, error: 'Viewers cannot publish audio frames' });
                    return;
                  }
                  if (bytes.byteLength > MAX_WS_OPUS_BYTES) {
                    sendJson({ type: 'error', code: 413, error: 'Opus audio frame exceeds size limit' });
                    return;
                  }
                  roomHub.broadcastBinary(songId, bytes, clientId);
                  return;
                }
                sendJson({ type: 'error', code: 400, error: 'Unsupported binary frame type' });
                ws.close(1003, 'Unsupported binary frame type');
                return;
              }
              if (!consumeRateSlot(generalTimestamps, wsRateLimitMax, wsRateLimitWindowMs, now)) {
                return;
              }
              const msg = JSON.parse(String(raw)) as Record<string, unknown>;
              if (msg.type === 'ping') {
                sendJson({ type: 'pong', ts: Date.now() });
                return;
              }
              if (msg.type === 'get_snapshot') {
                const snap = await roomHub.getRoomSnapshotAsync(songId);
                sendJson({
                  type: 'snapshot',
                  songId,
                  snapshotB64: snap?.snapshotB64 ?? null,
                  frontier: snap?.frontier ?? [],
                  seq: snap?.seq ?? 0,
                });
                return;
              }
              if (msg.type === 'loro_update') {
                const parsed = loroUpdateSchema.parse(msg);
                const env = await roomHub.applyLoroUpdateAsync({
                  songId,
                  userAddress: verified.userAddress,
                  role: verified.role,
                  clientId,
                  peerId: verified.peerId,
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

        ws.on('close', cleanupSocket);
        ws.on('error', cleanupSocket);
      });
    };

    if (!hasLiveValkey()) {
      finishUpgrade();
      return;
    }

    void roomHub
      .isRevokedAsync(songId, verified.userAddress, verified.iat)
      .then((revoked) => {
        if (revoked) {
          if (!socket.destroyed) {
            socket.write('HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\n');
            socket.destroy();
          }
          return;
        }
        finishUpgrade();
      })
      .catch((err) => {
        console.warn('[Rooms] WebSocket upgrade auth check failed:', err instanceof Error ? err.message : String(err));
        if (!socket.destroyed) {
          socket.write('HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\n\r\n');
          socket.destroy();
        }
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
      const pairedAddresses = readSessionPairedAddresses(request);
      const role = await getMemberRole(songId, userAddress, pairedAddresses);
      if (!role) return reply.status(403).send({ error: 'You do not have access to this studio room' });
      const revocationCandidates = new Set<string>([
        normalizeAddress(userAddress),
        ...pairedAddresses.map(normalizeAddress),
      ]);
      for (const candidate of revocationCandidates) {
        if (await roomHub.isRevokedAsync(songId, candidate)) {
          return reply.status(403).send({ error: 'Your access to this studio room has been revoked' });
        }
      }
      const lease = await roomHub.mintPeerLease({
        songId,
        userAddress,
        role,
        ttlMs: TICKET_TTL_MS,
      });
      const expiresAt = lease.expiresAt;
      const ticket = signRoomTicket({ songId, userAddress, role, peerId: lease.peerId }, TICKET_TTL_MS);
      const wsPath = `${prefix}/${encodeURIComponent(songId)}/ws`;
      const apiBase = (process.env.API_BASE_URL || '').trim().replace(/\/+$/, '');
      const wsUrl = apiBase ? `${apiBase.replace(/^http/i, 'ws')}${wsPath}` : wsPath;
      const secureCookie =
        apiBase.startsWith('https://') ||
        String(request.headers['x-forwarded-proto'] || '').toLowerCase() === 'https';
      const cookieAttrs = [
        `${ROOM_TICKET_COOKIE}=${encodeURIComponent(ticket)}`,
        `Path=${prefix}/${encodeURIComponent(songId)}`,
        'HttpOnly',
        'SameSite=Lax',
        `Max-Age=${Math.floor(TICKET_TTL_MS / 1000)}`,
        ...(secureCookie ? ['Secure'] : []),
      ];
      reply.header('Set-Cookie', cookieAttrs.join('; '));
      reply.header('Cache-Control', 'no-store');
      return reply.status(201).send({
        ticket,
        wsUrl,
        songId,
        userAddress,
        role,
        peerId: lease.peerId,
        subprotocol: ROOM_WS_SUBPROTOCOL,
        expiresAt,
        endpoints: {
          sse: `${prefix}/${encodeURIComponent(songId)}/events`,
          ws: wsPath,
          updates: `${prefix}/${encodeURIComponent(songId)}/updates`,
          snapshot: `${prefix}/${encodeURIComponent(songId)}/snapshot`,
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
          ? await getWalletPairsByAddresses(rawMembers.map((m) => m.user_address)).catch((err) => {
              warnRooms(`listMembers.pairs(${songId})`, err);
              return [];
            })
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
      await roomHub.unrevokeUserAsync(songId, target.userAddress);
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
      } catch (err) {
        warnRooms('deleteMember.parseAddress', err);
        const pair = await getWalletPairByAddressOrNickname(address).catch((lookupErr) => {
          warnRooms('deleteMember.byNickname', lookupErr);
          return null;
        });
        const resolved = pair?.evmAddress || pair?.svmAddress;
        if (resolved) targetAddress = normalizeAddress(resolved);
      }
      const removed = await removeMember(songId, targetAddress);
      const kickResult = await roomHub.kickUserAsync(songId, targetAddress);
      return reply.send({
        removed,
        userAddress: targetAddress,
        kickedPeers: kickResult.revoked ? kickResult.kickedPeers : 0,
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: formatRoomError(err, 'Failed to remove room collaborator'),
      });
    }
  });

  fastify.post('/:songId/kick', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const actor = await resolveRoomIdentity(request, songId);
      if (actor.role !== 'owner') {
        return reply.status(403).send({ error: 'Only the song owner can kick room collaborators' });
      }
      const parsed = kickMemberSchema.parse(request.body);
      const target = await resolveCollaboratorTarget(parsed.userAddress);
      if (normalizeAddress(target.userAddress) === normalizeAddress(actor.userAddress)) {
        return reply.status(400).send({ error: 'Song owner cannot kick themselves' });
      }
      const kickResult = await roomHub.kickUserAsync(songId, target.userAddress);
      return reply.send({
        kicked: true,
        songId,
        userAddress: target.userAddress,
        kickedPeers: kickResult.kickedPeers,
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: formatRoomError(err, 'Failed to kick room collaborator'),
      });
    }
  });

  fastify.post('/:songId/close', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      const actor = await resolveRoomIdentity(request, songId);
      if (actor.role !== 'owner') {
        return reply.status(403).send({ error: 'Only the song owner can close this studio room' });
      }
      const closed = await roomHub.closeRoomAsync(songId);
      return reply.send(closed);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: formatRoomError(err, 'Failed to close studio room'),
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
        peerId: identity.peerId,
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

  fastify.get('/:songId/snapshot', async (request, reply) => {
    try {
      const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
      await resolveRoomIdentity(request, songId);
      const snap = await roomHub.getRoomSnapshotAsync(songId);
      return reply.send({
        songId,
        snapshotB64: snap?.snapshotB64 ?? null,
        frontier: snap?.frontier ?? [],
        seq: snap?.seq ?? 0,
      });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: formatRoomError(err, 'Failed to read compacted Loro room snapshot'),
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
    let identity: { userAddress: string; role: MemberRole; peerId?: string };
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
      peerId: identity.peerId,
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
      ...(identity.peerId ? { peerId: identity.peerId } : {}),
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
