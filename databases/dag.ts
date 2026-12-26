import { randomUUID } from 'node:crypto';
import { blake3 } from '@noble/hashes/blake3.js';
import { and, eq, notInArray, sql } from 'drizzle-orm';
import { LoroDoc } from 'loro-crdt';
import * as valkeyBroker from '../broker/valkey.js';
import { songDb, songSql } from './client.js';
import * as cache from './cache.js';
import { cached, cacheDel, cacheGet } from './cache.js';
import { RequestError } from './error.js';
import { normalizeAddress } from './address.js';
import { getSongById } from './songs.js';
import { resolveIdentityAddresses } from './users.js';
import type { BlobRecord } from './schema/blobs.js';
import { branches, type Branch } from './schema/branches.js';
import { lanes, type Lane, type LaneKind, type NewLane } from './schema/lanes.js';
import type { Member, MemberRole } from './schema/members.js';
import { snapshots, type Snapshot, type SnapshotProvenance } from './schema/snapshots.js';
import type { Song } from './schema/songs.js';

const DAG_L2_TTL = 120;
const DAG_L1_TTL_MS = 30_000;

export type DagLockFn = <T>(resource: string, fn: () => Promise<T>) => Promise<T>;

let dagLockImpl: DagLockFn = (resource, fn) => {
  if (typeof valkeyBroker.withJobLock !== 'function') {
    throw new Error('Distributed DAG lock unavailable');
  }
  return valkeyBroker.withJobLock(resource, () => fn());
};

export function setDagLockProvider(fn?: DagLockFn): void {
  dagLockImpl =
    fn ??
    ((resource, op) => {
      if (typeof valkeyBroker.withJobLock !== 'function') {
        throw new Error('Distributed DAG lock unavailable');
      }
      return valkeyBroker.withJobLock(resource, () => op());
    });
}

async function withDagLock<T>(songId: string, fn: () => Promise<T>): Promise<T> {
  return dagLockImpl(`dag:${songId}`, fn);
}

export function dagBranchesCacheKey(songId: string): string {
  return `dag:branches:${songId}`;
}

export function dagSnapshotsCacheKey(songId: string, branchId?: string | null): string {
  return `dag:snapshots:${songId}:${branchId || 'all'}`;
}

export function dagLanesCacheKey(songId: string, branchId?: string | null): string {
  return `dag:lanes:${songId}:${branchId || 'all'}`;
}

export function dagMembersCacheKey(songId: string): string {
  return `dag:members:${songId}`;
}

export function dagRoleCacheKey(songId: string, canonicalAddr: string): string {
  return `dag:role:${songId}:${canonicalAddr}`;
}

export interface LaneInput {
  id?: string;
  trackId: string;
  name: string;
  kind?: LaneKind;
  position?: number;
  blobHash?: string | null;
  audioUrl?: string | null;
  isActive?: boolean;
  isMuted?: boolean;
  isSolo?: boolean;
  volume?: number;
  pan?: number;
  config?: Record<string, unknown>;
}

const VALID_BRANCH_NAME = /^[a-zA-Z0-9][a-zA-Z0-9._/-]{0,63}$/;
const VALID_LANE_KINDS = new Set<LaneKind>(['audio', 'stem', 'midi', 'synth', 'drums', 'sampler', 'pattern', 'bus']);

function canonicalize(value: unknown): unknown {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value)) return value.map(canonicalize);
  const out: Record<string, unknown> = {};
  for (const key of Object.keys(value as Record<string, unknown>).sort()) {
    const v = (value as Record<string, unknown>)[key];
    if (v !== undefined) out[key] = canonicalize(v);
  }
  return out;
}

export function computeSnapshotHash(input: {
  songId: string;
  parentId: string | null;
  mergeParentId?: string | null;
  state: Record<string, unknown>;
  loroFrontier?: unknown[];
}): string {
  const canonical = JSON.stringify(
    canonicalize({
      songId: input.songId,
      parentId: input.parentId,
      mergeParentId: input.mergeParentId ?? null,
      state: input.state,
      loroFrontier: input.loroFrontier ?? [],
    }),
  );
  return Buffer.from(blake3(Buffer.from(canonical, 'utf8'))).toString('hex');
}

export function validateBranchName(raw: string): string {
  const name = raw.trim();
  if (!VALID_BRANCH_NAME.test(name) || name.includes('..') || name.endsWith('/')) {
    throw new RequestError('Invalid branch name', 400);
  }
  return name;
}

function decodeLoroBase64(raw: string): Uint8Array {
  const trimmed = raw.trim();
  if (!trimmed) return new Uint8Array(0);
  const buf = Buffer.from(trimmed, 'base64');
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

/**
 * Merges one or more base64-encoded Loro snapshots and optional binary updates into
 * a real LoroDoc and returns a compacted snapshot + serialized OpId frontiers.
 */
export function mergeLoroSnapshots(
  snapshotsB64: Array<string | null | undefined>,
  updatesB64: Array<string | null | undefined> = [],
): { snapshotB64: string; frontier: unknown[] } {
  const doc = new LoroDoc();
  try {
    for (const raw of snapshotsB64) {
      if (typeof raw !== 'string' || !raw.trim()) continue;
      const bytes = decodeLoroBase64(raw);
      if (bytes.byteLength === 0) continue;
      try {
        doc.import(bytes);
      } catch {
        throw new RequestError('Invalid Loro CRDT snapshot payload', 400);
      }
    }
    for (const raw of updatesB64) {
      if (typeof raw !== 'string' || !raw.trim()) continue;
      const bytes = decodeLoroBase64(raw);
      if (bytes.byteLength === 0) continue;
      try {
        doc.import(bytes);
      } catch {
        throw new RequestError('Invalid Loro CRDT update payload', 400);
      }
    }
    const compacted = doc.export({ mode: 'snapshot' });
    const frontier = doc.frontiers() as unknown[];
    return {
      snapshotB64: Buffer.from(compacted).toString('base64'),
      frontier,
    };
  } finally {
    try {
      doc.free();
    } catch (err) {
      console.warn('[DAG] Failed to free temporary LoroDoc:', err instanceof Error ? err.message : err);
    }
  }
}

function mergeFrontierLists(targetFrontier: unknown[] = [], sourceFrontier: unknown[] = []): unknown[] {
  const seen = new Set<string>();
  const out: unknown[] = [];
  for (const item of [...targetFrontier, ...sourceFrontier]) {
    const key = JSON.stringify(canonicalize(item));
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(item);
  }
  return out;
}

function mergeIdArray(targetArr: readonly unknown[], sourceArr: readonly unknown[]): unknown[] {
  const hasStringId = (item: unknown): item is Record<string, unknown> & { id: string } =>
    Boolean(item && typeof item === 'object' && !Array.isArray(item) && typeof (item as Record<string, unknown>).id === 'string' && (item as Record<string, unknown>).id);

  if (!targetArr.every(hasStringId) || !sourceArr.every(hasStringId)) {
    return [...sourceArr];
  }

  const byId = new Map<string, Record<string, unknown>>();
  const order: string[] = [];
  for (const item of targetArr) {
    byId.set(item.id, { ...item });
    order.push(item.id);
  }
  for (const item of sourceArr) {
    const existing = byId.get(item.id);
    if (existing) {
      byId.set(item.id, { ...existing, ...item });
    } else {
      byId.set(item.id, { ...item });
      order.push(item.id);
    }
  }
  return order.map((id) => byId.get(id)!);
}

export function mergeStates(
  targetState: Record<string, unknown>,
  sourceState: Record<string, unknown>,
  strategy: 'theirs' | 'ours' | 'merge',
): Record<string, unknown> {
  if (strategy === 'ours') return { ...targetState };
  if (strategy === 'theirs') return { ...sourceState };
  const merged: Record<string, unknown> = { ...targetState, ...sourceState };
  for (const key of ['tracks', 'trackEdits', 'devices', 'automationLanes', 'clips', 'markers', 'vcaGroups', 'auxBuses', 'modRoutes', 'bus', 'spatial']) {
    const tVal = targetState[key];
    const sVal = sourceState[key];
    if (Array.isArray(tVal) && Array.isArray(sVal)) {
      merged[key] = mergeIdArray(tVal, sVal);
    } else if (tVal && sVal && typeof tVal === 'object' && typeof sVal === 'object' && !Array.isArray(tVal) && !Array.isArray(sVal)) {
      merged[key] = { ...(tVal as Record<string, unknown>), ...(sVal as Record<string, unknown>) };
    }
  }
  return merged;
}

export async function listBranches(songId: string): Promise<Branch[]> {
  return cached(dagBranchesCacheKey(songId), DAG_L2_TTL, DAG_L1_TTL_MS, async () => {
    const rows = await songSql`
      SELECT * FROM branches
      WHERE song_id = ${songId}
      ORDER BY is_default DESC, created_at ASC;
    `;
    return rows as unknown as Branch[];
  });
}

export async function getActiveBranch(songId: string): Promise<Branch | null> {
  const all = await listBranches(songId);
  return all.find((b) => b.is_active) ?? all[0] ?? null;
}

export async function getSnapshotById(songId: string, snapshotId: string): Promise<Snapshot | null> {
  const rows = await songSql`
    SELECT * FROM snapshots
    WHERE song_id = ${songId} AND id = ${snapshotId}
    LIMIT 1;
  `;
  return (rows[0] as unknown as Snapshot | undefined) ?? null;
}

export async function findSnapshotById(id: string): Promise<Snapshot | null> {
  const clean = id.trim();
  if (!clean) return null;
  const rows = await songSql`
    SELECT * FROM snapshots
    WHERE id = ${clean}
    LIMIT 1;
  `;
  return (rows[0] as unknown as Snapshot | undefined) ?? null;
}

export async function getLatestSnapshotId(songId: string, branchId?: string): Promise<string | null> {
  const rows = branchId
    ? await songSql`
        SELECT id FROM snapshots
        WHERE song_id = ${songId} AND branch_id = ${branchId}
        ORDER BY created_at DESC
        LIMIT 1;
      `
    : await songSql`
        SELECT id FROM snapshots
        WHERE song_id = ${songId}
        ORDER BY created_at DESC
        LIMIT 1;
      `;
  const row = rows[0] as { id?: unknown } | undefined;
  return typeof row?.id === 'string' ? row.id : null;
}

export async function listSnapshots(
  songId: string,
  options: { branchId?: string; limit?: number } = {},
): Promise<Snapshot[]> {
  const limit = Math.max(1, Math.min(200, Math.floor(options.limit ?? 50)));
  const branchId = options.branchId;
  const rows = await cached(dagSnapshotsCacheKey(songId, branchId), DAG_L2_TTL, DAG_L1_TTL_MS, async () => {
    if (branchId) {
      const found = await songSql`
        SELECT * FROM snapshots
        WHERE song_id = ${songId} AND branch_id = ${branchId}
        ORDER BY created_at DESC
        LIMIT 200;
      `;
      return found as unknown as Snapshot[];
    }
    const found = await songSql`
      SELECT * FROM snapshots
      WHERE song_id = ${songId}
      ORDER BY created_at DESC
      LIMIT 200;
    `;
    return found as unknown as Snapshot[];
  });
  return rows.slice(0, limit);
}

export async function listLanes(songId: string, branchId?: string | null): Promise<Lane[]> {
  const targetBranchId = branchId ?? (await getActiveBranch(songId))?.id ?? null;
  return cached(dagLanesCacheKey(songId, targetBranchId), DAG_L2_TTL, DAG_L1_TTL_MS, async () => {
    if (targetBranchId) {
      const rows = await songSql`
        SELECT * FROM lanes
        WHERE song_id = ${songId} AND branch_id = ${targetBranchId}
        ORDER BY position ASC, created_at ASC;
      `;
      return rows as unknown as Lane[];
    }
    const rows = await songSql`
      SELECT * FROM lanes
      WHERE song_id = ${songId}
      ORDER BY position ASC, created_at ASC;
    `;
    return rows as unknown as Lane[];
  });
}

function buildLaneWriteQueries(
  songId: string,
  inputs: LaneInput[],
  targetBranchId: string | null,
) {
  const deduped = new Map<string, NewLane>();

  for (let index = 0; index < inputs.length; index++) {
    const lane = inputs[index];
    const trackId = lane.trackId.trim();
    if (!trackId) throw new RequestError('Lane trackId is required', 400);
    const kind: LaneKind = lane.kind && VALID_LANE_KINDS.has(lane.kind) ? lane.kind : 'audio';
    const position = typeof lane.position === 'number' && Number.isFinite(lane.position) ? Math.floor(lane.position) : index;
    const volume = typeof lane.volume === 'number' && Number.isFinite(lane.volume) && lane.volume >= 0 ? lane.volume : 1.0;
    const pan = typeof lane.pan === 'number' && Number.isFinite(lane.pan) ? Math.max(-1, Math.min(1, lane.pan)) : 0.0;
    const id = lane.id?.trim() || `lane-${randomUUID()}`;
    deduped.set(trackId, {
      id,
      song_id: songId,
      branch_id: targetBranchId,
      track_id: trackId,
      name: lane.name.trim() || trackId,
      kind,
      position,
      blob_hash: lane.blobHash ?? null,
      audio_url: lane.audioUrl ?? null,
      is_active: lane.isActive ?? true,
      is_muted: lane.isMuted ?? false,
      is_solo: lane.isSolo ?? false,
      volume,
      pan,
      config: lane.config ?? {},
      updated_at: new Date(),
    });
  }

  const values = [...deduped.values()];
  const keepTrackIds = [...deduped.keys()];

  const upsertQuery =
    values.length > 0
      ? songDb
          .insert(lanes)
          .values(values)
          .onConflictDoUpdate({
            target: [lanes.song_id, lanes.branch_id, lanes.track_id],
            set: {
              name: sql`excluded.name`,
              kind: sql`excluded.kind`,
              position: sql`excluded.position`,
              blob_hash: sql`excluded.blob_hash`,
              audio_url: sql`excluded.audio_url`,
              is_active: sql`excluded.is_active`,
              is_muted: sql`excluded.is_muted`,
              is_solo: sql`excluded.is_solo`,
              volume: sql`excluded.volume`,
              pan: sql`excluded.pan`,
              config: sql`excluded.config`,
              updated_at: sql`NOW()`,
            },
          })
          .returning()
      : null;

  const pruneQuery = targetBranchId
    ? keepTrackIds.length > 0
      ? songDb
          .delete(lanes)
          .where(
            and(
              eq(lanes.song_id, songId),
              eq(lanes.branch_id, targetBranchId),
              notInArray(lanes.track_id, keepTrackIds),
            ),
          )
      : songDb.delete(lanes).where(and(eq(lanes.song_id, songId), eq(lanes.branch_id, targetBranchId)))
    : null;

  return { upsertQuery, pruneQuery };
}

function laneRowToInput(l: Lane): LaneInput {
  return {
    trackId: l.track_id,
    name: l.name,
    kind: l.kind,
    position: l.position,
    blobHash: l.blob_hash,
    audioUrl: l.audio_url,
    isActive: l.is_active,
    isMuted: l.is_muted,
    isSolo: l.is_solo,
    volume: l.volume,
    pan: l.pan,
    config: (l.config ?? {}) as Record<string, unknown>,
  };
}

export async function saveLanes(
  songId: string,
  inputs: LaneInput[],
  branchId?: string | null,
): Promise<Lane[]> {
  const targetBranchId = branchId ?? (await getActiveBranch(songId))?.id ?? null;
  const { upsertQuery, pruneQuery } = buildLaneWriteQueries(songId, inputs, targetBranchId);
  let saved: Lane[] = [];

  if (upsertQuery && pruneQuery) {
    const [upserted] = await songDb.batch([upsertQuery, pruneQuery]);
    saved = upserted as Lane[];
  } else if (upsertQuery) {
    saved = (await upsertQuery) as Lane[];
  } else if (pruneQuery) {
    await pruneQuery;
  }

  await cacheDel(
    dagLanesCacheKey(songId),
    ...(targetBranchId ? [dagLanesCacheKey(songId, targetBranchId)] : []),
  );
  return saved;
}

async function ensureMainBranchUnlocked(
  songId: string,
  author: string,
  initialState: Record<string, unknown> = {},
): Promise<{ branch: Branch; snapshot: Snapshot | null }> {
  const existing = await listBranches(songId);
  const main = existing.find((b) => b.name === 'main' || b.is_default);
  if (main) {
    const head = main.head_snapshot_id ? await getSnapshotById(songId, main.head_snapshot_id) : null;
    return { branch: main, snapshot: head };
  }
  const cleanAuthor = normalizeAddress(author);
  const branchId = `br-${randomUUID()}`;
  const snapshotId = `snap-${randomUUID()}`;
  const merkleRoot = computeSnapshotHash({ songId, parentId: null, state: initialState });

  const [snapRows, branchRows] = await songDb.batch([
    songDb
      .insert(snapshots)
      .values({
        id: snapshotId,
        song_id: songId,
        branch_id: branchId,
        parent_id: null,
        merge_parent_id: null,
        author: cleanAuthor,
        provenance: 'human',
        message: 'Initial branch state',
        merkle_root: merkleRoot,
        loro_frontier: [],
        state: initialState,
      })
      .returning(),
    songDb
      .insert(branches)
      .values({
        id: branchId,
        song_id: songId,
        name: 'main',
        head_snapshot_id: snapshotId,
        base_snapshot_id: snapshotId,
        is_default: true,
        is_active: true,
        is_preview: false,
        created_by: cleanAuthor,
      })
      .returning(),
  ]);
  await cacheDel(
    dagBranchesCacheKey(songId),
    dagSnapshotsCacheKey(songId),
    dagSnapshotsCacheKey(songId, branchId),
  );
  return {
    branch: branchRows[0] as unknown as Branch,
    snapshot: (snapRows[0] as unknown as Snapshot) ?? null,
  };
}

export async function ensureMainBranch(
  songId: string,
  author: string,
  initialState: Record<string, unknown> = {},
): Promise<{ branch: Branch; snapshot: Snapshot | null }> {
  return withDagLock(songId, () => ensureMainBranchUnlocked(songId, author, initialState));
}

export async function createBranch(params: {
  songId: string;
  name: string;
  author: string;
  fromSnapshotId?: string;
  isPreview?: boolean;
  activate?: boolean;
}): Promise<{ branch: Branch; lanes: Lane[] }> {
  const name = validateBranchName(params.name);
  const cleanAuthor = normalizeAddress(params.author);

  return withDagLock(params.songId, async () => {
    const existing = await listBranches(params.songId);
    if (existing.some((b) => b.name === name)) {
      throw new RequestError(`Branch '${name}' already exists`, 409);
    }

    let active = existing.find((b) => b.is_active) ?? existing.find((b) => b.is_default);
    if (!active) {
      const ensured = await ensureMainBranchUnlocked(params.songId, cleanAuthor);
      active = ensured.branch;
    }

    const baseSnapshotId = params.fromSnapshotId ?? active.head_snapshot_id ?? null;
    if (baseSnapshotId) {
      const snap = await getSnapshotById(params.songId, baseSnapshotId);
      if (!snap) throw new RequestError('Base snapshot not found', 404);
    }

    const branchId = `br-${randomUUID()}`;
    const activate = params.activate ?? false;
    const sourceLanes = active ? await listLanes(params.songId, active.id) : [];

    const insertBranchQuery = songDb
      .insert(branches)
      .values({
        id: branchId,
        song_id: params.songId,
        name,
        head_snapshot_id: baseSnapshotId,
        base_snapshot_id: baseSnapshotId,
        is_default: false,
        is_active: activate,
        is_preview: Boolean(params.isPreview),
        created_by: cleanAuthor,
      })
      .returning();

    const cloneQueries =
      sourceLanes.length > 0
        ? buildLaneWriteQueries(params.songId, sourceLanes.map(laneRowToInput), branchId)
        : { upsertQuery: null, pruneQuery: null };

    const stmts: any[] = [];
    if (activate) {
      stmts.push(
        songDb
          .update(branches)
          .set({ is_active: false, updated_at: sql`NOW()` })
          .where(eq(branches.song_id, params.songId)),
      );
    }
    const branchResultIdx = stmts.length;
    stmts.push(insertBranchQuery);
    let lanesResultIdx = -1;
    if (cloneQueries.upsertQuery) {
      lanesResultIdx = stmts.length;
      stmts.push(cloneQueries.upsertQuery);
    }

    const batchResults =
      stmts.length > 1
        ? await songDb.batch(stmts as [any, ...any[]])
        : [await insertBranchQuery];

    const branch = (batchResults[branchResultIdx] as Branch[])[0];
    const clonedLanes = lanesResultIdx >= 0 ? (batchResults[lanesResultIdx] as Lane[]) : [];

    await cacheDel(
      dagBranchesCacheKey(params.songId),
      dagLanesCacheKey(params.songId),
      dagLanesCacheKey(params.songId, branch.id),
    );
    return { branch, lanes: clonedLanes };
  });
}

export async function switchBranch(params: {
  songId: string;
  branchId?: string;
  branchName?: string;
}): Promise<{ branch: Branch; headSnapshot: Snapshot | null; lanes: Lane[] }> {
  return withDagLock(params.songId, async () => {
    const branchesList = await listBranches(params.songId);
    const target = branchesList.find(
      (b) =>
        (params.branchId && b.id === params.branchId) ||
        (params.branchName && b.name === params.branchName.trim()),
    );
    if (!target) throw new RequestError('Branch not found', 404);

    const [, updated] = await songDb.batch([
      songDb
        .update(branches)
        .set({ is_active: false, updated_at: sql`NOW()` })
        .where(eq(branches.song_id, params.songId)),
      songDb
        .update(branches)
        .set({ is_active: true, updated_at: sql`NOW()` })
        .where(and(eq(branches.id, target.id), eq(branches.song_id, params.songId)))
        .returning(),
    ]);
    await cacheDel(dagBranchesCacheKey(params.songId));
    const branch = (updated[0] as unknown as Branch) ?? { ...target, is_active: true };
    const [headSnapshot, branchLanes] = await Promise.all([
      branch.head_snapshot_id ? getSnapshotById(params.songId, branch.head_snapshot_id) : Promise.resolve(null),
      listLanes(params.songId, branch.id),
    ]);
    return { branch, headSnapshot, lanes: branchLanes };
  });
}

export async function commitSnapshot(params: {
  id?: string;
  songId: string;
  author: string;
  message: string;
  state: Record<string, unknown>;
  branchId?: string;
  branchName?: string;
  provenance?: SnapshotProvenance;
  loroFrontier?: unknown[];
  loroSnapshotB64?: string;
  loroUpdatesB64?: string[];
  lanes?: LaneInput[];
}): Promise<{ snapshot: Snapshot; branch: Branch; lanes?: Lane[] }> {
  const cleanAuthor = normalizeAddress(params.author);
  const message = params.message.trim();
  if (!message) throw new RequestError('Commit message is required', 400);

  return withDagLock(params.songId, async () => {
    let target: Branch | undefined;
    const all = await listBranches(params.songId);
    if (params.branchId) target = all.find((b) => b.id === params.branchId);
    else if (params.branchName) target = all.find((b) => b.name === params.branchName!.trim());
    else target = all.find((b) => b.is_active) ?? all.find((b) => b.is_default);

    if (!target) {
      if (params.branchId || params.branchName) throw new RequestError('Target branch not found', 404);
      const ensured = await ensureMainBranchUnlocked(params.songId, cleanAuthor);
      target = ensured.branch;
    }

    const explicitId = params.id?.trim();
    if (explicitId) {
      const existing = await getSnapshotById(params.songId, explicitId);
      if (existing) {
        const existingLanes = params.lanes !== undefined ? await listLanes(params.songId, target.id) : undefined;
        return {
          snapshot: existing,
          branch: target,
          ...(existingLanes ? { lanes: existingLanes } : {}),
        };
      }
    }

    const parentId = target.head_snapshot_id ?? null;
    const parentSnap = parentId ? await getSnapshotById(params.songId, parentId) : null;
    const provenance: SnapshotProvenance = params.provenance ?? 'human';
    const parentLoroB64 = parentSnap?.loro_snapshot_b64 ?? null;
    const incomingLoroB64 =
      typeof params.loroSnapshotB64 === 'string' && params.loroSnapshotB64.trim()
        ? params.loroSnapshotB64.trim()
        : null;
    const incomingUpdates = Array.isArray(params.loroUpdatesB64)
      ? params.loroUpdatesB64.filter((u): u is string => typeof u === 'string' && u.trim().length > 0)
      : [];

    let loroSnapshotB64: string | null = null;
    let loroFrontier: unknown[] = Array.isArray(params.loroFrontier) ? params.loroFrontier : [];
    if (parentLoroB64 || incomingLoroB64 || incomingUpdates.length > 0) {
      const compacted = mergeLoroSnapshots([parentLoroB64, incomingLoroB64], incomingUpdates);
      loroSnapshotB64 = compacted.snapshotB64;
      if (compacted.frontier.length > 0 || loroFrontier.length === 0) {
        loroFrontier = compacted.frontier;
      }
    }

    const stateWithLanes =
      params.lanes !== undefined ? { ...params.state, lanes: params.lanes } : params.state;
    const merkleRoot = computeSnapshotHash({
      songId: params.songId,
      parentId,
      state: stateWithLanes,
      loroFrontier,
    });
    const snapshotId = explicitId || `snap-${randomUUID()}`;

    const insertSnapQuery = songDb
      .insert(snapshots)
      .values({
        id: snapshotId,
        song_id: params.songId,
        branch_id: target.id,
        parent_id: parentId,
        merge_parent_id: null,
        author: cleanAuthor,
        provenance,
        message,
        merkle_root: merkleRoot,
        loro_frontier: loroFrontier,
        loro_snapshot_b64: loroSnapshotB64,
        state: stateWithLanes,
      })
      .returning();

    const updateBranchQuery = songDb
      .update(branches)
      .set({
        head_snapshot_id: snapshotId,
        base_snapshot_id: sql`COALESCE(${branches.base_snapshot_id}, ${snapshotId})`,
        updated_at: sql`NOW()`,
      })
      .where(and(eq(branches.id, target.id), eq(branches.song_id, params.songId)))
      .returning();

    const stmts: any[] = [insertSnapQuery, updateBranchQuery];
    let laneUpsertIdx = -1;
    if (params.lanes !== undefined) {
      const { upsertQuery, pruneQuery } = buildLaneWriteQueries(params.songId, params.lanes, target.id);
      if (upsertQuery) {
        laneUpsertIdx = stmts.length;
        stmts.push(upsertQuery);
      }
      if (pruneQuery) {
        stmts.push(pruneQuery);
      }
    }

    const batchResults = await songDb.batch(stmts as [any, ...any[]]);
    const snapRows = batchResults[0] as Snapshot[];
    const branchRows = batchResults[1] as Branch[];
    const savedLanes =
      params.lanes !== undefined
        ? laneUpsertIdx >= 0
          ? (batchResults[laneUpsertIdx] as Lane[])
          : []
        : undefined;

    await cacheDel(
      dagBranchesCacheKey(params.songId),
      dagSnapshotsCacheKey(params.songId),
      dagSnapshotsCacheKey(params.songId, target.id),
      ...(params.lanes !== undefined
        ? [dagLanesCacheKey(params.songId), dagLanesCacheKey(params.songId, target.id)]
        : []),
    );

    return {
      snapshot: snapRows[0] as unknown as Snapshot,
      branch: (branchRows[0] as unknown as Branch) ?? { ...target, head_snapshot_id: snapshotId },
      ...(savedLanes ? { lanes: savedLanes } : {}),
    };
  });
}

export async function mergeBranch(params: {
  songId: string;
  sourceBranchId?: string;
  sourceBranchName?: string;
  targetBranchId?: string;
  targetBranchName?: string;
  author: string;
  message?: string;
  strategy?: 'theirs' | 'ours' | 'merge';
}): Promise<{ snapshot: Snapshot; targetBranch: Branch; sourceBranch: Branch; lanes: Lane[] }> {
  const cleanAuthor = normalizeAddress(params.author);

  return withDagLock(params.songId, async () => {
    const all = await listBranches(params.songId);
    const source = all.find(
      (b) =>
        (params.sourceBranchId && b.id === params.sourceBranchId) ||
        (params.sourceBranchName && b.name === params.sourceBranchName.trim()),
    );
    if (!source) throw new RequestError('Source branch not found', 404);

    const target =
      all.find(
        (b) =>
          (params.targetBranchId && b.id === params.targetBranchId) ||
          (params.targetBranchName && b.name === params.targetBranchName.trim()),
      ) ??
      all.find((b) => b.is_default) ??
      all.find((b) => b.is_active);
    if (!target) throw new RequestError('Target branch not found', 404);
    if (source.id === target.id) throw new RequestError('Cannot merge a branch into itself', 400);

    const [sourceSnap, targetSnap, sourceLanes, targetLanes] = await Promise.all([
      source.head_snapshot_id ? getSnapshotById(params.songId, source.head_snapshot_id) : Promise.resolve(null),
      target.head_snapshot_id ? getSnapshotById(params.songId, target.head_snapshot_id) : Promise.resolve(null),
      listLanes(params.songId, source.id),
      listLanes(params.songId, target.id),
    ]);

    const strategy = params.strategy ?? 'merge';
    const mergedState = mergeStates(
      (targetSnap?.state ?? {}) as Record<string, unknown>,
      (sourceSnap?.state ?? {}) as Record<string, unknown>,
      strategy,
    );
    const targetLoroB64 = targetSnap?.loro_snapshot_b64 ?? null;
    const sourceLoroB64 = sourceSnap?.loro_snapshot_b64 ?? null;
    let mergedLoroSnapshotB64: string | null = null;
    let mergedFrontier: unknown[] = [];

    if (strategy === 'ours') {
      if (targetLoroB64 || sourceLoroB64) {
        const compacted = mergeLoroSnapshots([targetLoroB64 ?? sourceLoroB64]);
        mergedLoroSnapshotB64 = compacted.snapshotB64;
        mergedFrontier =
          compacted.frontier.length > 0
            ? compacted.frontier
            : (targetSnap?.loro_frontier ?? sourceSnap?.loro_frontier ?? []);
      } else {
        mergedFrontier = targetSnap?.loro_frontier ?? sourceSnap?.loro_frontier ?? [];
      }
    } else if (strategy === 'theirs') {
      if (sourceLoroB64 || targetLoroB64) {
        const compacted = mergeLoroSnapshots([sourceLoroB64 ?? targetLoroB64]);
        mergedLoroSnapshotB64 = compacted.snapshotB64;
        mergedFrontier =
          compacted.frontier.length > 0
            ? compacted.frontier
            : (sourceSnap?.loro_frontier ?? targetSnap?.loro_frontier ?? []);
      } else {
        mergedFrontier = sourceSnap?.loro_frontier ?? targetSnap?.loro_frontier ?? [];
      }
    } else if (targetLoroB64 || sourceLoroB64) {
      const compacted = mergeLoroSnapshots([targetLoroB64, sourceLoroB64]);
      mergedLoroSnapshotB64 = compacted.snapshotB64;
      mergedFrontier = compacted.frontier;
    } else {
      mergedFrontier = mergeFrontierLists(targetSnap?.loro_frontier, sourceSnap?.loro_frontier);
    }

    const merkleRoot = computeSnapshotHash({
      songId: params.songId,
      parentId: target.head_snapshot_id ?? null,
      mergeParentId: source.head_snapshot_id ?? null,
      state: mergedState,
      loroFrontier: mergedFrontier,
    });
    const snapshotId = `snap-${randomUUID()}`;
    const message = params.message?.trim() || `Merge branch '${source.name}' into '${target.name}'`;

    const insertSnapQuery = songDb
      .insert(snapshots)
      .values({
        id: snapshotId,
        song_id: params.songId,
        branch_id: target.id,
        parent_id: target.head_snapshot_id ?? null,
        merge_parent_id: source.head_snapshot_id ?? null,
        author: cleanAuthor,
        provenance: 'merge',
        message,
        merkle_root: merkleRoot,
        loro_frontier: mergedFrontier,
        loro_snapshot_b64: mergedLoroSnapshotB64,
        state: mergedState,
      })
      .returning();

    const updateTargetQuery = songDb
      .update(branches)
      .set({ head_snapshot_id: snapshotId, updated_at: sql`NOW()` })
      .where(and(eq(branches.id, target.id), eq(branches.song_id, params.songId)))
      .returning();

    const stmts: any[] = [insertSnapQuery, updateTargetQuery];
    let laneUpsertIdx = -1;
    let shouldWriteLanes = false;

    if (strategy !== 'ours') {
      const laneMap = new Map<string, Lane>();
      if (strategy === 'merge') {
        for (const l of targetLanes) laneMap.set(l.track_id, l);
      }
      for (const l of sourceLanes) laneMap.set(l.track_id, l);
      if (laneMap.size > 0) {
        shouldWriteLanes = true;
        const { upsertQuery, pruneQuery } = buildLaneWriteQueries(
          params.songId,
          [...laneMap.values()].map(laneRowToInput),
          target.id,
        );
        if (upsertQuery) {
          laneUpsertIdx = stmts.length;
          stmts.push(upsertQuery);
        }
        if (pruneQuery) {
          stmts.push(pruneQuery);
        }
      }
    }

    const batchResults = await songDb.batch(stmts as [any, ...any[]]);
    const snapRows = batchResults[0] as Snapshot[];
    const updatedTargetRows = batchResults[1] as Branch[];
    const mergedLanes =
      strategy === 'ours'
        ? targetLanes
        : shouldWriteLanes && laneUpsertIdx >= 0
          ? (batchResults[laneUpsertIdx] as Lane[])
          : [];

    await cacheDel(
      dagBranchesCacheKey(params.songId),
      dagSnapshotsCacheKey(params.songId),
      dagSnapshotsCacheKey(params.songId, target.id),
      dagLanesCacheKey(params.songId),
      dagLanesCacheKey(params.songId, target.id),
    );

    return {
      snapshot: snapRows[0] as unknown as Snapshot,
      targetBranch: (updatedTargetRows[0] as unknown as Branch) ?? { ...target, head_snapshot_id: snapshotId },
      sourceBranch: source,
      lanes: mergedLanes,
    };
  });
}

export async function revertLast(params: {
  songId: string;
  author: string;
  branchId?: string;
  branchName?: string;
}): Promise<{
  reverted: boolean;
  branch: Branch;
  previousHeadId: string | null;
  snapshot: Snapshot | null;
  lanes: Lane[];
}> {
  return withDagLock(params.songId, async () => {
    const all = await listBranches(params.songId);
    const target = params.branchId
      ? all.find((b) => b.id === params.branchId)
      : params.branchName
        ? all.find((b) => b.name === params.branchName)
        : all.find((b) => b.is_active) ?? all.find((b) => b.is_default);
    if (!target) throw new RequestError('Branch not found', 404);
    if (!target.head_snapshot_id) {
      return { reverted: false, branch: target, previousHeadId: null, snapshot: null, lanes: await listLanes(params.songId, target.id) };
    }

    const head = await getSnapshotById(params.songId, target.head_snapshot_id);
    if (!head || !head.parent_id) {
      return {
        reverted: false,
        branch: target,
        previousHeadId: head?.id ?? null,
        snapshot: head,
        lanes: await listLanes(params.songId, target.id),
      };
    }

    const parent = await getSnapshotById(params.songId, head.parent_id);
    if (!parent) throw new RequestError('Parent snapshot not found', 404);

    const updateBranchQuery = songDb
      .update(branches)
      .set({ head_snapshot_id: parent.id, updated_at: sql`NOW()` })
      .where(and(eq(branches.id, target.id), eq(branches.song_id, params.songId)))
      .returning();

    const snapshotLanes = (parent.state as Record<string, unknown> | null)?.lanes;
    let updatedRows: Branch[];
    let restoredLanes: Lane[];

    if (Array.isArray(snapshotLanes)) {
      const { upsertQuery, pruneQuery } = buildLaneWriteQueries(
        params.songId,
        snapshotLanes as LaneInput[],
        target.id,
      );
      const stmts: any[] = [updateBranchQuery];
      let laneUpsertIdx = -1;
      if (upsertQuery) {
        laneUpsertIdx = stmts.length;
        stmts.push(upsertQuery);
      }
      if (pruneQuery) {
        stmts.push(pruneQuery);
      }
      const batchResults =
        stmts.length > 1
          ? await songDb.batch(stmts as [any, ...any[]])
          : [await updateBranchQuery];
      updatedRows = batchResults[0] as Branch[];
      restoredLanes = laneUpsertIdx >= 0 ? (batchResults[laneUpsertIdx] as Lane[]) : [];
    } else {
      updatedRows = (await updateBranchQuery) as Branch[];
      restoredLanes = await listLanes(params.songId, target.id);
    }

    const updatedBranch = updatedRows[0] ?? { ...target, head_snapshot_id: parent.id };
    await cacheDel(
      dagBranchesCacheKey(params.songId),
      dagSnapshotsCacheKey(params.songId),
      dagSnapshotsCacheKey(params.songId, target.id),
      dagLanesCacheKey(params.songId),
      dagLanesCacheKey(params.songId, target.id),
    );
    return {
      reverted: true,
      branch: updatedBranch,
      previousHeadId: head.id,
      snapshot: parent,
      lanes: restoredLanes,
    };
  });
}

export async function revertAll(params: {
  songId: string;
  author: string;
  branchId?: string;
  branchName?: string;
}): Promise<{
  reverted: boolean;
  branch: Branch;
  previousHeadId: string | null;
  snapshot: Snapshot | null;
  lanes: Lane[];
}> {
  return withDagLock(params.songId, async () => {
    const all = await listBranches(params.songId);
    const target = params.branchId
      ? all.find((b) => b.id === params.branchId)
      : params.branchName
        ? all.find((b) => b.name === params.branchName)
        : all.find((b) => b.is_active) ?? all.find((b) => b.is_default);
    if (!target) throw new RequestError('Branch not found', 404);

    const previousHeadId = target.head_snapshot_id ?? null;
    let root: Snapshot | null = null;
    if (target.base_snapshot_id) {
      root = await getSnapshotById(params.songId, target.base_snapshot_id);
    }
    if (!root && previousHeadId) {
      let cursor = await getSnapshotById(params.songId, previousHeadId);
      const seen = new Set<string>();
      while (cursor?.parent_id && !seen.has(cursor.id)) {
        seen.add(cursor.id);
        const next = await getSnapshotById(params.songId, cursor.parent_id);
        if (!next) break;
        cursor = next;
      }
      root = cursor;
    }
    if (!root || root.id === previousHeadId) {
      return {
        reverted: false,
        branch: target,
        previousHeadId,
        snapshot: root,
        lanes: await listLanes(params.songId, target.id),
      };
    }

    const updateBranchQuery = songDb
      .update(branches)
      .set({ head_snapshot_id: root.id, updated_at: sql`NOW()` })
      .where(and(eq(branches.id, target.id), eq(branches.song_id, params.songId)))
      .returning();

    const snapshotLanes = (root.state as Record<string, unknown> | null)?.lanes;
    let updatedRows: Branch[];
    let restoredLanes: Lane[];

    if (Array.isArray(snapshotLanes)) {
      const { upsertQuery, pruneQuery } = buildLaneWriteQueries(
        params.songId,
        snapshotLanes as LaneInput[],
        target.id,
      );
      const stmts: any[] = [updateBranchQuery];
      let laneUpsertIdx = -1;
      if (upsertQuery) {
        laneUpsertIdx = stmts.length;
        stmts.push(upsertQuery);
      }
      if (pruneQuery) {
        stmts.push(pruneQuery);
      }
      const batchResults =
        stmts.length > 1
          ? await songDb.batch(stmts as [any, ...any[]])
          : [await updateBranchQuery];
      updatedRows = batchResults[0] as Branch[];
      restoredLanes = laneUpsertIdx >= 0 ? (batchResults[laneUpsertIdx] as Lane[]) : [];
    } else {
      updatedRows = (await updateBranchQuery) as Branch[];
      restoredLanes = await listLanes(params.songId, target.id);
    }

    const updatedBranch = updatedRows[0] ?? { ...target, head_snapshot_id: root.id };
    await cacheDel(
      dagBranchesCacheKey(params.songId),
      dagSnapshotsCacheKey(params.songId),
      dagSnapshotsCacheKey(params.songId, target.id),
      dagLanesCacheKey(params.songId),
      dagLanesCacheKey(params.songId, target.id),
    );
    return {
      reverted: true,
      branch: updatedBranch,
      previousHeadId,
      snapshot: root,
      lanes: restoredLanes,
    };
  });
}

export async function listMembers(songId: string): Promise<Member[]> {
  return cached(dagMembersCacheKey(songId), DAG_L2_TTL, DAG_L1_TTL_MS, async () => {
    const rows = await songSql`
      SELECT * FROM members
      WHERE song_id = ${songId}
      ORDER BY created_at ASC;
    `;
    return rows as unknown as Member[];
  });
}

export async function upsertMember(params: {
  songId: string;
  userAddress: string;
  role: MemberRole;
  invitedBy?: string;
}): Promise<Member> {
  const addr = normalizeAddress(params.userAddress);
  const inviter = params.invitedBy ? normalizeAddress(params.invitedBy) : null;
  const rows = await songSql`
    INSERT INTO members (song_id, user_address, role, invited_by)
    VALUES (${params.songId}, ${addr}, ${params.role}, ${inviter})
    ON CONFLICT (song_id, user_address) DO UPDATE SET
      role = EXCLUDED.role,
      invited_by = COALESCE(EXCLUDED.invited_by, members.invited_by)
    RETURNING *;
  `;
  const addrs = await expandIdentitySet(addr);
  await cacheDel(
    dagMembersCacheKey(params.songId),
    ...addrs.map((a) => dagRoleCacheKey(params.songId, a)),
  );
  return rows[0] as unknown as Member;
}

async function expandIdentitySet(userAddress: string, extraAddresses: string[] = []): Promise<string[]> {
  const candidates = new Set<string>();
  for (const raw of [userAddress, ...extraAddresses]) {
    if (!raw) continue;
    try {
      candidates.add(normalizeAddress(raw));
    } catch (err) {
      console.warn('[DAG] Skipping invalid candidate address in expandIdentitySet:', err instanceof Error ? err.message : err);
    }
  }
  const hasEvm = Array.from(candidates).some((addr) => addr.startsWith('0x'));
  const hasSvm = Array.from(candidates).some((addr) => !addr.startsWith('0x'));
  if (!(hasEvm && hasSvm)) {
    try {
      for (const resolved of await resolveIdentityAddresses(userAddress)) {
        candidates.add(normalizeAddress(resolved));
      }
    } catch (err) {
      console.warn('[DAG] Failed to expand linked wallet identity:', err instanceof Error ? err.message : err);
    }
  }
  return [...candidates];
}

export async function removeMember(songId: string, userAddress: string): Promise<boolean> {
  const addrs = await expandIdentitySet(userAddress);
  if (addrs.length === 0) return false;
  const rows = await songSql`
    DELETE FROM members
    WHERE song_id = ${songId} AND user_address = ANY(${addrs})
    RETURNING user_address;
  `;
  await cacheDel(
    dagMembersCacheKey(songId),
    ...addrs.map((a) => dagRoleCacheKey(songId, a)),
  );
  return rows.length > 0;
}

export async function getMemberRole(
  songId: string,
  userAddress: string,
  extraAddresses: string[] = [],
  prefetchedSong?: Song,
): Promise<MemberRole | null> {
  let canonicalAddr: string;
  try {
    canonicalAddr = normalizeAddress(userAddress);
  } catch {
    return null;
  }

  const normalizedExtras: string[] = [];
  for (const raw of extraAddresses) {
    if (!raw) continue;
    try {
      const norm = normalizeAddress(raw);
      if (norm !== canonicalAddr && !normalizedExtras.includes(norm)) {
        normalizedExtras.push(norm);
      }
    } catch (err) {
      console.warn('[DAG] Ignoring invalid extra session address during role lookup:', err instanceof Error ? err.message : err);
    }
  }

  const cacheKey = dagRoleCacheKey(songId, canonicalAddr);
  const cachedRole = await cacheGet<{ role: MemberRole | null; checked?: string[] }>(cacheKey, DAG_L1_TTL_MS);
  if (cachedRole !== undefined) {
    if (cachedRole.role !== null) return cachedRole.role;
    if (
      normalizedExtras.length === 0 ||
      (Array.isArray(cachedRole.checked) && normalizedExtras.every((addr) => cachedRole.checked!.includes(addr)))
    ) {
      return null;
    }
  }

  const [addrs, song, membersList] = await Promise.all([
    expandIdentitySet(userAddress, normalizedExtras),
    prefetchedSong && prefetchedSong.id === songId ? Promise.resolve(prefetchedSong) : getSongById(songId),
    listMembers(songId),
  ]);
  if (addrs.length === 0 || !song) return null;
  const candidateSet = new Set(addrs);

  let resolvedRole: MemberRole | null = null;
  const creatorNorm = normalizeAddress(song.creator);
  if (candidateSet.has(creatorNorm)) {
    resolvedRole = 'owner';
  } else {
    const creatorIsEvm = creatorNorm.startsWith('0x');
    const candidateHasSameKind = addrs.some((addr) => addr.startsWith('0x') === creatorIsEvm);
    if (!candidateHasSameKind) {
      const creatorAddrs = await expandIdentitySet(song.creator);
      if (creatorAddrs.some((addr) => candidateSet.has(addr))) {
        resolvedRole = 'owner';
      }
    }
  }

  if (!resolvedRole) {
    const matched = membersList.find((m) => candidateSet.has(normalizeAddress(m.user_address)));
    const role = matched?.role;
    if (role === 'owner' || role === 'editor' || role === 'viewer') {
      resolvedRole = role;
    }
  }

  if (typeof cache.cacheSetAsync === 'function') {
    cache.cacheSetAsync(cacheKey, { role: resolvedRole, checked: addrs }, DAG_L2_TTL, DAG_L1_TTL_MS);
  } else if (typeof cache.cacheSet === 'function') {
    await cache.cacheSet(cacheKey, { role: resolvedRole, checked: addrs }, DAG_L2_TTL, DAG_L1_TTL_MS);
  }
  return resolvedRole;
}

export async function recordBlob(params: {
  hash: string;
  songId?: string | null;
  r2Bucket?: string;
  r2Key: string;
  contentType?: string;
  byteSize: number;
  durationSec?: number | null;
  sampleRate?: number | null;
  channels?: number | null;
  createdBy: string;
}): Promise<BlobRecord> {
  const hash = params.hash.trim().toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(hash)) throw new RequestError('Invalid BLAKE3 hash', 400);
  const rows = await songSql`
    INSERT INTO blobs (
      hash, song_id, r2_bucket, r2_key, content_type, byte_size,
      duration_sec, sample_rate, channels, created_by
    )
    VALUES (
      ${hash}, ${params.songId ?? null}, ${params.r2Bucket ?? 'versions'}, ${params.r2Key},
      ${params.contentType ?? 'application/octet-stream'}, ${params.byteSize},
      ${params.durationSec ?? null}, ${params.sampleRate ?? null}, ${params.channels ?? null},
      ${normalizeAddress(params.createdBy)}
    )
    ON CONFLICT (hash) DO UPDATE SET
      song_id = COALESCE(blobs.song_id, EXCLUDED.song_id)
    RETURNING *;
  `;
  if (params.songId) {
    await linkSongBlob(params.songId, hash);
  }
  return rows[0] as unknown as BlobRecord;
}

export async function linkSongBlob(songId: string, hash: string): Promise<void> {
  const cleanSong = songId.trim();
  const cleanHash = hash.trim().toLowerCase();
  if (!cleanSong || !/^[a-f0-9]{64}$/.test(cleanHash)) {
    throw new RequestError('Invalid song_blobs association', 400);
  }
  await songSql`
    INSERT INTO song_blobs (song_id, hash)
    VALUES (${cleanSong}, ${cleanHash})
    ON CONFLICT (song_id, hash) DO NOTHING;
  `;
}

export async function hasSongBlob(songId: string, hash: string): Promise<boolean> {
  const cleanSong = songId.trim();
  const cleanHash = hash.trim().toLowerCase();
  if (!cleanSong || !/^[a-f0-9]{64}$/.test(cleanHash)) return false;
  const rows = await songSql`
    SELECT 1 FROM song_blobs
    WHERE song_id = ${cleanSong} AND hash = ${cleanHash}
    LIMIT 1;
  `;
  return rows.length > 0;
}

export async function getBlob(hash: string): Promise<BlobRecord | null> {
  const clean = hash.trim().toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(clean)) return null;
  const rows = await songSql`SELECT * FROM blobs WHERE hash = ${clean} LIMIT 1;`;
  return (rows[0] as unknown as BlobRecord | undefined) ?? null;
}
