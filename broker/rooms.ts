import { createHmac, randomUUID, timingSafeEqual } from 'node:crypto';
import type { IncomingMessage } from 'node:http';
import { PassThrough, type Duplex } from 'node:stream';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { LoroDoc } from 'loro-crdt';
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
  sendBinary?: (payload: Buffer) => void;
  close: () => void;
}

export interface RoomSnapshotState {
  snapshotB64: string;
  frontier: unknown[];
  seq: number;
}

interface RoomState {
  songId: string;
  seq: number;
  ops: LoroUpdateEnvelope[];
  doc: LoroDoc;
  hasLoroState: boolean;
  opsSinceCompact: number;
  peers: Map<string, RoomPeer>;
  presence: Map<string, CursorPresence>;
  stopValkeySub?: () => Promise<void>;
  idleTimer?: ReturnType<typeof setTimeout>;
}

const MAX_ROOM_OPS = 500;
const ROOM_COMPACT_INTERVAL = 64;
const MAX_UPDATE_BYTES = 2 * 1024 * 1024;
export const WS_FRAME_LORO = 0x01;
export const WS_FRAME_OPUS = 0x02;
const MAX_WS_OPUS_BYTES = 16 * 1024;
const TICKET_TTL_MS = 10 * 60_000;
const REVOCATION_TTL_SEC = 600;
const REVOCATION_TTL_MS = REVOCATION_TTL_SEC * 1000;
const ROOM_STATE_TTL_SEC = 604_800;
const ROOM_IDLE_EVICT_MS = 300_000;
const ROOM_INSTANCE_ID = randomUUID();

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

const MOQ_INTERNAL_BASE_URL = 'http://moq:4443';
const MOQ_INTERNAL_CERT_URL = `${MOQ_INTERNAL_BASE_URL}/certificate.sha256`;
const MOQ_CERT_HASH_TTL_MS = 60_000;
const MOQ_JWT_KID = 'rawchunks';
const TICKET_DOMAIN = 'room-ticket';

let cachedMoqCertHash: { hash: string; expiresAt: number } | null = null;

function stripWrappingQuotes(value: string): string {
  let out = value.trim();
  while (out.length > 0 && (out.startsWith('"') || out.startsWith("'"))) {
    out = out.slice(1).trim();
  }
  while (out.length > 0 && (out.endsWith('"') || out.endsWith("'"))) {
    out = out.slice(0, -1).trim();
  }
  return out;
}

function isValidRfc1123Hostname(host: string): boolean {
  if (!host || host.length > 253) return false;
  const labels = host.split('.');
  if (labels.length === 0) return false;
  for (const label of labels) {
    if (label.length < 1 || label.length > 63) return false;
    if (label.startsWith('-') || label.endsWith('-')) return false;
    for (let i = 0; i < label.length; i++) {
      const code = label.charCodeAt(i);
      const isLower = code >= 97 && code <= 122;
      const isDigit = code >= 48 && code <= 57;
      const isDash = code === 45;
      if (!isLower && !isDigit && !isDash) return false;
    }
  }
  return true;
}

export function resolveMoqRelayUrl(): string {
  const canonicalHost = 'rawchunks.space';
  const cleaned = stripWrappingQuotes(process.env.PROJECT_DOMAIN || '');
  let candidate = canonicalHost;
  if (cleaned) {
    if (cleaned.startsWith('http://') || cleaned.startsWith('https://')) {
      try {
        candidate = stripWrappingQuotes(new URL(cleaned).hostname).toLowerCase();
      } catch (err) {
        console.warn('[Rooms] Invalid PROJECT_DOMAIN URL, using canonical hostname:', err);
      }
    } else {
      const withoutPath = cleaned.split('/')[0] || '';
      const withoutPort = withoutPath.split(':')[0] || '';
      candidate = stripWrappingQuotes(withoutPort).toLowerCase();
    }
  }
  if (candidate.endsWith('.')) {
    candidate = candidate.slice(0, -1);
  }
  const host = isValidRfc1123Hostname(candidate) ? candidate : canonicalHost;
  const relayHost = host.startsWith('moq.') ? host : `moq.${host}`;
  return `https://${relayHost}:4443`;
}

export function clearMoqCertHashCache(): void {
  cachedMoqCertHash = null;
}

export async function fetchMoqCertHash(fetchImpl?: typeof fetch): Promise<string | undefined> {
  const now = Date.now();
  if (!fetchImpl && cachedMoqCertHash && cachedMoqCertHash.expiresAt > now) {
    return cachedMoqCertHash.hash;
  }
  if (!fetchImpl && process.env.VITEST) {
    return undefined;
  }
  const doFetch = fetchImpl ?? globalThis.fetch;
  if (typeof doFetch !== 'function') {
    return cachedMoqCertHash && cachedMoqCertHash.expiresAt > now ? cachedMoqCertHash.hash : undefined;
  }
  try {
    const res = await doFetch(MOQ_INTERNAL_CERT_URL, {
      method: 'GET',
      signal: AbortSignal.timeout(1500),
    });
    if (!res.ok) {
      return cachedMoqCertHash && cachedMoqCertHash.expiresAt > now ? cachedMoqCertHash.hash : undefined;
    }
    const raw = (await res.text()).trim().toLowerCase();
    if (!/^[0-9a-f]{64}$/.test(raw)) {
      return cachedMoqCertHash && cachedMoqCertHash.expiresAt > now ? cachedMoqCertHash.hash : undefined;
    }
    if (!fetchImpl) {
      cachedMoqCertHash = { hash: raw, expiresAt: now + MOQ_CERT_HASH_TTL_MS };
    }
    return raw;
  } catch (err) {
    console.warn('[Rooms] Failed to fetch MoQ certificate fingerprint:', err instanceof Error ? err.message : String(err));
    return cachedMoqCertHash && cachedMoqCertHash.expiresAt > now ? cachedMoqCertHash.hash : undefined;
  }
}

function warnRooms(context: string, err: unknown): void {
  console.warn(`[Rooms] ${context}:`, err instanceof Error ? err.message : String(err));
}

interface MoqJwtHeader {
  alg: 'HS256';
  typ: 'JWT';
  kid: string;
}

interface MoqJwtClaims {
  root: string;
  publish?: string[];
  subscribe: string[];
  exp: number;
  iat: number;
  jti: string;
  sub: string;
  iss: string;
}

function ticketKey(): Buffer {
  const secret = (process.env.THIRDWEB_WEBHOOK_SECRET || '').trim();
  if (!secret) {
    throw Object.assign(new Error('Session signing secret is not configured'), { statusCode: 503 });
  }
  return createHmac('sha256', secret).update(TICKET_DOMAIN).digest();
}

async function sendMoqControl(
  action: 'kick' | 'unrevoke' | 'close',
  songId: string,
  userAddress: string,
  opts?: { relayUrl?: string; fetchImpl?: typeof fetch; timeoutMs?: number; userAddresses?: string[] },
): Promise<{ notified: boolean; status?: number }> {
  const baseUrl = (opts?.relayUrl ?? MOQ_INTERNAL_BASE_URL).trim().replace(/\/+$/, '');
  if (!baseUrl) return { notified: false };
  if (!opts?.fetchImpl && !opts?.relayUrl && process.env.VITEST) {
    return { notified: false };
  }
  const doFetch = opts?.fetchImpl ?? globalThis.fetch;
  if (typeof doFetch !== 'function') return { notified: false };
  const target = action === 'close' ? '*' : normalizeAddress(userAddress);
  const ts = String(Math.floor(Date.now() / 1000));
  let sig: string;
  try {
    sig = createHmac('sha256', ticketKey())
      .update(`${action}:${songId}:${target}:${ts}`)
      .digest('hex');
  } catch (err) {
    warnRooms(`sendMoqControl.${action}.sign(${songId})`, err);
    return { notified: false };
  }
  const payload: Record<string, unknown> = { songId, userAddress: target, ts: Number(ts) };
  if (action === 'close' && opts?.userAddresses && opts.userAddresses.length > 0) {
    payload.userAddresses = opts.userAddresses.map(normalizeAddress);
  }
  try {
    const res = await doFetch(`${baseUrl}/session/${encodeURIComponent(songId)}/${action}`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        [`x-room-${action}-ts`]: ts,
        [`x-room-${action}-sig`]: sig,
      },
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(opts?.timeoutMs ?? 2000),
    });
    return { notified: res.ok, status: res.status };
  } catch (err) {
    warnRooms(`sendMoqControl.${action}.fetch(${songId})`, err);
    return { notified: false };
  }
}

export async function notifyMoqKick(
  songId: string,
  userAddress: string,
  opts?: { relayUrl?: string; fetchImpl?: typeof fetch; timeoutMs?: number },
): Promise<{ notified: boolean; status?: number }> {
  return sendMoqControl('kick', songId, userAddress, opts);
}

export async function notifyMoqUnrevoke(
  songId: string,
  userAddress: string,
  opts?: { relayUrl?: string; fetchImpl?: typeof fetch; timeoutMs?: number },
): Promise<{ notified: boolean; status?: number }> {
  return sendMoqControl('unrevoke', songId, userAddress, opts);
}

export async function notifyMoqClose(
  songId: string,
  userAddresses: string[] = [],
  opts?: { relayUrl?: string; fetchImpl?: typeof fetch; timeoutMs?: number },
): Promise<{ notified: boolean; status?: number }> {
  return sendMoqControl('close', songId, '*', { ...opts, userAddresses });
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
  const header: MoqJwtHeader = { alg: 'HS256', typ: 'JWT', kid: MOQ_JWT_KID };
  const claims: MoqJwtClaims = {
    root: `session/${cleanSongId}`,
    ...(payload.role !== 'viewer' ? { publish: ['**'] } : {}),
    subscribe: ['**'],
    exp: expSec,
    iat: nowSec,
    jti: randomUUID(),
    sub: userAddress,
    iss: `rawchunks:${payload.role}`,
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
    const header = JSON.parse(Buffer.from(headerB64, 'base64url').toString('utf8')) as Partial<MoqJwtHeader>;
    if (!header || header.alg !== 'HS256' || header.kid !== MOQ_JWT_KID) return null;

    const claims = JSON.parse(Buffer.from(claimsB64, 'base64url').toString('utf8')) as Partial<MoqJwtClaims>;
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
    if (expectedSongId && songId !== expectedSongId) return null;
    const userAddress = normalizeAddress(claims.sub);
    const tokenIat = typeof claims.iat === 'number' && Number.isFinite(claims.iat) ? claims.iat : undefined;
    return {
      songId,
      userAddress,
      role,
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
  if (process.env.VITEST) return false;
  const uri = process.env.VALKEY_REQUESTS_SERVICE_URI || process.env.VALKEY_REQUESTS_HOST || '';
  return Boolean(uri && !uri.includes('127.0.0.1:1'));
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
  private readonly moqOpts?: { relayUrl?: string; fetchImpl?: typeof fetch; timeoutMs?: number };
  private rooms = new Map<string, RoomState>();
  private localRevocations = new Map<string, number>();
  private closedRooms = new Map<string, { closedAtSec: number; expiresAtMs: number }>();

  constructor(options?: {
    instanceId?: string;
    transport?: RoomTransport;
    store?: Store;
    moq?: { relayUrl?: string; fetchImpl?: typeof fetch; timeoutMs?: number };
  }) {
    this.instanceId = options?.instanceId || ROOM_INSTANCE_ID;
    this.transport = options?.transport;
    this.store = options?.store;
    this.moqOpts = options?.moq;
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
            ? [
                `room:revoked:${songId}:${target}`,
                `moq:revoked:${songId}:${target}`,
                `room:revoked:${songId}:*`,
                `moq:revoked:${songId}:*`,
              ]
            : [`room:revoked:${songId}:${target}`, `moq:revoked:${songId}:${target}`];
        const values = await store.mget(...keys);
        if (values[0] || values[1]) {
          this.recordLocalRevocation(songId, target);
          return true;
        }
        this.clearLocalRevocation(songId, target);
        if (tokenIatSec !== undefined) {
          const closedRaw = values[2] || values[3];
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
        .del(`room:revoked:${songId}:${target}`, `moq:revoked:${songId}:${target}`)
        .catch((err) => warnRooms(`unrevokeUser(${songId})`, err));
    }
    this.publishCrossPod(songId, {
      type: 'unrevoke',
      songId,
      userAddress: target,
      ts: Date.now(),
    });
    void notifyMoqUnrevoke(songId, target, this.moqOpts);
  }

  async unrevokeUserAsync(
    songId: string,
    userAddress: string,
    opts?: { relayUrl?: string; fetchImpl?: typeof fetch; timeoutMs?: number },
  ): Promise<{ unrevoked: boolean; moqNotified: boolean }> {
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
          .del(`room:revoked:${songId}:${target}`, `moq:revoked:${songId}:${target}`)
          .catch((err) => warnRooms(`unrevokeUserAsync.del(${songId})`, err)),
      );
    }
    if (this.hasPubSub()) {
      const channel = `room:events:${songId}`;
      const body = JSON.stringify({ originPod: this.instanceId, event });
      const pub = this.transport ? this.transport.publish(channel, body) : valkey.publish(channel, body);
      tasks.push(pub.catch((err) => warnRooms(`unrevokeUserAsync.pub(${songId})`, err)));
    }
    const moqPromise = notifyMoqUnrevoke(songId, target, opts ?? this.moqOpts);
    await Promise.all(tasks);
    const moq = await moqPromise;
    return { unrevoked: true, moqNotified: moq.notified };
  }

  private cancelIdleEviction(room: RoomState): void {
    if (room.idleTimer) {
      clearTimeout(room.idleTimer);
      room.idleTimer = undefined;
    }
  }

  private disposeRoom(room: RoomState): void {
    this.cancelIdleEviction(room);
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
    if (hasLiveValkey()) {
      void valkey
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
    if (bytes.byteLength === 0) return false;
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

  private ingestCrossPodUpdate(songId: string, event: Record<string, unknown>): void {
    const room = this.rooms.get(songId);
    if (!room) return;
    if (
      typeof event.seq !== 'number' ||
      !Number.isFinite(event.seq) ||
      typeof event.updateB64 !== 'string' ||
      typeof event.userAddress !== 'string' ||
      typeof event.clientId !== 'string'
    ) {
      return;
    }
    if (event.seq > room.seq) {
      room.seq = event.seq;
    }
    if (room.ops.some((op) => op.seq === event.seq)) {
      return;
    }
    const envelope: LoroUpdateEnvelope = {
      seq: event.seq,
      songId,
      userAddress: normalizeAddress(event.userAddress),
      clientId: event.clientId,
      updateB64: event.updateB64,
      ...(typeof event.version === 'string' && event.version ? { version: event.version } : {}),
      ...(typeof event.origin === 'string' && event.origin ? { origin: event.origin } : {}),
      ts: typeof event.ts === 'number' && Number.isFinite(event.ts) ? event.ts : Date.now(),
    };
    room.ops.push(envelope);
    const decoded = Buffer.from(event.updateB64, 'base64');
    if (decoded.byteLength > 0 && decoded.byteLength <= MAX_UPDATE_BYTES) {
      this.ingestLoroBytes(room, new Uint8Array(decoded.buffer, decoded.byteOffset, decoded.byteLength));
    }
    if (room.ops.length > 1 && room.ops[room.ops.length - 2].seq > envelope.seq) {
      room.ops.sort((a, b) => a.seq - b.seq);
    }
    if (room.ops.length > MAX_ROOM_OPS) {
      room.ops.splice(0, room.ops.length - MAX_ROOM_OPS);
    }
  }

  private getOrCreate(songId: string): RoomState {
    let room = this.rooms.get(songId);
    if (!room) {
      room = {
        songId,
        seq: 0,
        ops: [],
        doc: new LoroDoc(),
        hasLoroState: false,
        opsSinceCompact: 0,
        peers: new Map(),
        presence: new Map(),
      };
      this.rooms.set(songId, room);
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
              this.ingestCrossPodUpdate(songId, event);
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
      const expiresAtSec = String(Math.floor(Date.now() / 1000) + REVOCATION_TTL_SEC);
      void Promise.all([
        store.set(`room:revoked:${songId}:${target}`, '1', 'EX', REVOCATION_TTL_SEC),
        store.set(`moq:revoked:${songId}:${target}`, expiresAtSec, 'EX', REVOCATION_TTL_SEC),
      ]).catch((err) => {
        console.warn(`[Rooms] Failed to persist revocation for ${songId}:${target}:`, err);
      });
    }
    this.publishCrossPod(songId, {
      type: 'kick',
      songId,
      userAddress: target,
      ts: Date.now(),
    });
    this.kickLocalPeers(songId, target);
    void notifyMoqKick(songId, target, this.moqOpts);
  }

  async kickUserAsync(
    songId: string,
    userAddress: string,
    opts?: { relayUrl?: string; fetchImpl?: typeof fetch; timeoutMs?: number },
  ): Promise<{ revoked: boolean; moqNotified: boolean; kickedPeers: number }> {
    const target = normalizeAddress(userAddress);
    this.recordLocalRevocation(songId, target);
    const localKicked = this.kickLocalPeers(songId, target);
    const event = {
      type: 'kick',
      songId,
      userAddress: target,
      ts: Date.now(),
    };
    const tasks: Array<Promise<unknown>> = [];
    const store = this.getRevocationStore();
    if (store) {
      const expiresAtSec = String(Math.floor(Date.now() / 1000) + REVOCATION_TTL_SEC);
      tasks.push(
        store.set(`room:revoked:${songId}:${target}`, '1', 'EX', REVOCATION_TTL_SEC).catch((err) => {
          console.warn(`[Rooms] Failed to persist async revocation for ${songId}:${target}:`, err);
        }),
        store.set(`moq:revoked:${songId}:${target}`, expiresAtSec, 'EX', REVOCATION_TTL_SEC).catch((err) => {
          console.warn(`[Rooms] Failed to persist MoQ revocation for ${songId}:${target}:`, err);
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
    const moqPromise = notifyMoqKick(songId, target, opts ?? this.moqOpts);
    const [, moq] = await Promise.all([Promise.all(tasks), moqPromise]);
    return { revoked: true, moqNotified: moq.notified, kickedPeers: localKicked > 0 ? localKicked : 1 };
  }

  async closeRoomAsync(
    songId: string,
    opts?: { relayUrl?: string; fetchImpl?: typeof fetch; timeoutMs?: number },
  ): Promise<{
    closed: boolean;
    songId: string;
    closedPeers: number;
    revokedUsers: string[];
    moqNotified: boolean;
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
    const tasks: Array<Promise<unknown>> = [];
    const store = this.getRevocationStore();
    if (store) {
      const closedVal = String(closedAtSec);
      const expiresAtSec = String(closedAtSec + REVOCATION_TTL_SEC);
      tasks.push(
        store.set(`room:revoked:${songId}:*`, closedVal, 'EX', REVOCATION_TTL_SEC).catch((err) => {
          warnRooms(`closeRoomAsync.roomMarker(${songId})`, err);
        }),
        store.set(`moq:revoked:${songId}:*`, closedVal, 'EX', REVOCATION_TTL_SEC).catch((err) => {
          warnRooms(`closeRoomAsync.moqMarker(${songId})`, err);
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
          store.set(`moq:revoked:${songId}:${addr}`, expiresAtSec, 'EX', REVOCATION_TTL_SEC).catch((err) => {
            warnRooms(`closeRoomAsync.moqUser(${songId})`, err);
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
    const moqPromise = notifyMoqClose(songId, activeAddresses, opts ?? this.moqOpts);
    const [, moq] = await Promise.all([Promise.all(tasks), moqPromise]);
    return {
      closed: true,
      songId,
      closedPeers,
      revokedUsers: activeAddresses,
      moqNotified: moq.notified,
    };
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
    this.ingestLoroBytes(room, new Uint8Array(decoded.buffer, decoded.byteOffset, decoded.byteLength));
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
        .then(() =>
          Promise.all([
            valkey.expire(`room:ops:${params.songId}`, ROOM_STATE_TTL_SEC),
            valkey.expire(`room:seq:${params.songId}`, ROOM_STATE_TTL_SEC),
          ]),
        )
        .catch((err) => warnRooms(`applyLoroUpdate.persist(${params.songId})`, err));
    }
    const event = { type: 'loro_update', ...envelope };
    this.broadcastLocal(params.songId, event, params.excludePeerId);
    this.publishCrossPod(params.songId, event);
    if (room.peers.size === 0) {
      this.scheduleIdleEviction(room);
    }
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
        void valkey
          .expire(`room:seq:${params.songId}`, ROOM_STATE_TTL_SEC)
          .catch((err) => warnRooms(`applyLoroUpdateAsync.expire(${params.songId})`, err));
      } catch (err) {
        warnRooms(`applyLoroUpdateAsync.incr(${params.songId})`, err);
      }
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
    const local = this.getRoomSnapshot(songId);
    if (local) return local;
    if (hasLiveValkey()) {
      try {
        const raw = await valkey.get(`room:snapshot:${songId}`);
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
              if (bytes.byteLength === 0) continue;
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
): Promise<{ userAddress: string; role: MemberRole }> {
  const query = (request.query ?? {}) as Record<string, unknown>;
  const headerTicket = typeof request.headers['x-room-ticket'] === 'string' ? request.headers['x-room-ticket'] : undefined;
  const queryTicket = typeof query.ticket === 'string' ? query.ticket : undefined;
  const rawTicket = headerTicket || queryTicket;

  if (rawTicket) {
    const verified = parseVerifiedRoomTicket(rawTicket, songId);
    if (!verified || (await roomHub.isRevokedAsync(songId, verified.userAddress, verified.iat))) {
      throw Object.assign(new Error('Invalid or expired room ticket'), { statusCode: 401 });
    }
    return { userAddress: verified.userAddress, role: verified.role };
  }

  const userAddress = readUser(request);
  if (await roomHub.isRevokedAsync(songId, userAddress)) {
    throw Object.assign(new Error('You do not have access to this studio room'), { statusCode: 403 });
  }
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
    } catch (err) {
      warnRooms('handleUpgrade.parseUrl', err);
      return;
    }
    const match = wsPathPattern.exec(url.pathname);
    if (!match) return;
    const songId = decodeURIComponent(match[1]);
    const ticket = url.searchParams.get('ticket') || '';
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
        const peer: RoomPeer = {
          id: clientId,
          userAddress: verified.userAddress,
          role: verified.role,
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
        void Promise.all([
          roomHub.getPresenceAsync(songId),
          roomHub.replayUpdatesAsync(songId, sinceSeq),
        ])
          .then(([presence, missed]) => {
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
          })
          .catch((initErr) => {
            console.error(`[Rooms] Failed to initialize WS session for ${songId}:`, initErr);
            sendJson({ type: 'error', code: 500, error: 'Failed to load room state' });
          });

        ws.on('message', (raw, isBinary) => {
          void (async () => {
            try {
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
                  const env = await roomHub.applyLoroUpdateAsync({
                    songId,
                    userAddress: verified.userAddress,
                    role: verified.role,
                    clientId,
                    updateB64: bytes.subarray(1).toString('base64'),
                    excludePeerId: clientId,
                  });
                  sendJson({ type: 'ack', seq: env.seq });
                  return;
                }
                if (frameType === WS_FRAME_OPUS) {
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
      const expiresAt = Date.now() + TICKET_TTL_MS;
      const ticket = signRoomTicket({ songId, userAddress, role }, TICKET_TTL_MS);
      const wsPath = `${prefix}/${encodeURIComponent(songId)}/ws?ticket=${encodeURIComponent(ticket)}`;
      const apiBase = (process.env.API_BASE_URL || '').trim().replace(/\/+$/, '');
      const wsUrl = apiBase ? `${apiBase.replace(/^http/i, 'ws')}${wsPath}` : wsPath;
      const moqUrl = resolveMoqRelayUrl();
      const moqNamespace = `session/${songId}`;
      const moqCertHash = await fetchMoqCertHash();
      return reply.status(201).send({
        ticket,
        wsUrl,
        moqUrl,
        ...(moqCertHash ? { moqCertHash } : {}),
        moqNamespace,
        songId,
        userAddress,
        role,
        expiresAt,
        endpoints: {
          sse: `${prefix}/${encodeURIComponent(songId)}/events?ticket=${encodeURIComponent(ticket)}`,
          ws: wsPath,
          moq: `${moqUrl}/${moqNamespace}?jwt=${encodeURIComponent(ticket)}`,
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
      const unrevokeResult = await roomHub.unrevokeUserAsync(songId, target.userAddress);
      return reply.status(201).send({
        member: {
          ...member,
          nickname: target.pair?.nickname ?? null,
          avatar: target.pair?.avatar ?? null,
        },
        moqUnrevoked: unrevokeResult.moqNotified,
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
        moqRevoked: kickResult.moqNotified,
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
        moqRevoked: kickResult.moqNotified,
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
