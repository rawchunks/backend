import { randomUUID } from 'node:crypto';
import { blake3 } from '@noble/hashes/blake3.js';
import { songSql } from './client.js';
import { RequestError } from './error.js';
import { normalizeAddress } from './address.js';
import { getSongById } from './songs.js';
import type { BlobRecord } from './schema/blobs.js';
import type { Branch } from './schema/branches.js';
import type { Lane, LaneKind } from './schema/lanes.js';
import type { Member, MemberRole } from './schema/members.js';
import type { Snapshot, SnapshotProvenance } from './schema/snapshots.js';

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

function mergeStates(
  targetState: Record<string, unknown>,
  sourceState: Record<string, unknown>,
  strategy: 'theirs' | 'ours' | 'merge',
): Record<string, unknown> {
  if (strategy === 'ours') return { ...targetState };
  if (strategy === 'theirs') return { ...sourceState };
  const merged: Record<string, unknown> = { ...targetState, ...sourceState };
  for (const key of ['tracks', 'trackEdits', 'devices', 'automationLanes', 'bus', 'spatial']) {
    const tVal = targetState[key];
    const sVal = sourceState[key];
    if (tVal && sVal && typeof tVal === 'object' && typeof sVal === 'object' && !Array.isArray(tVal) && !Array.isArray(sVal)) {
      merged[key] = { ...(tVal as Record<string, unknown>), ...(sVal as Record<string, unknown>) };
    }
  }
  return merged;
}

export async function listBranches(songId: string): Promise<Branch[]> {
  const rows = await songSql`
    SELECT * FROM branches
    WHERE song_id = ${songId}
    ORDER BY is_default DESC, created_at ASC;
  `;
  return rows as unknown as Branch[];
}

export async function getActiveBranch(songId: string): Promise<Branch | null> {
  const rows = await songSql`
    SELECT * FROM branches
    WHERE song_id = ${songId}
    ORDER BY is_active DESC, is_default DESC, created_at ASC
    LIMIT 1;
  `;
  return (rows[0] as unknown as Branch | undefined) ?? null;
}

export async function getSnapshotById(songId: string, snapshotId: string): Promise<Snapshot | null> {
  const rows = await songSql`
    SELECT * FROM snapshots
    WHERE song_id = ${songId} AND id = ${snapshotId}
    LIMIT 1;
  `;
  return (rows[0] as unknown as Snapshot | undefined) ?? null;
}

export async function listSnapshots(
  songId: string,
  options: { branchId?: string; limit?: number } = {},
): Promise<Snapshot[]> {
  const limit = Math.max(1, Math.min(200, Math.floor(options.limit ?? 50)));
  if (options.branchId) {
    const rows = await songSql`
      SELECT * FROM snapshots
      WHERE song_id = ${songId} AND branch_id = ${options.branchId}
      ORDER BY created_at DESC
      LIMIT ${limit};
    `;
    return rows as unknown as Snapshot[];
  }
  const rows = await songSql`
    SELECT * FROM snapshots
    WHERE song_id = ${songId}
    ORDER BY created_at DESC
    LIMIT ${limit};
  `;
  return rows as unknown as Snapshot[];
}

export async function listLanes(songId: string, branchId?: string | null): Promise<Lane[]> {
  if (branchId) {
    const rows = await songSql`
      SELECT * FROM lanes
      WHERE song_id = ${songId} AND branch_id = ${branchId}
      ORDER BY position ASC, created_at ASC;
    `;
    return rows as unknown as Lane[];
  }
  const active = await getActiveBranch(songId);
  if (active) {
    const rows = await songSql`
      SELECT * FROM lanes
      WHERE song_id = ${songId} AND branch_id = ${active.id}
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
}

export async function saveLanes(
  songId: string,
  inputs: LaneInput[],
  branchId?: string | null,
): Promise<Lane[]> {
  const targetBranchId = branchId ?? (await getActiveBranch(songId))?.id ?? null;
  const saved: Lane[] = [];
  const keepTrackIds = new Set<string>();

  for (let index = 0; index < inputs.length; index++) {
    const lane = inputs[index];
    const trackId = lane.trackId.trim();
    if (!trackId) throw new RequestError('Lane trackId is required', 400);
    const kind: LaneKind = lane.kind && VALID_LANE_KINDS.has(lane.kind) ? lane.kind : 'audio';
    const position = typeof lane.position === 'number' && Number.isFinite(lane.position) ? Math.floor(lane.position) : index;
    const volume = typeof lane.volume === 'number' && Number.isFinite(lane.volume) && lane.volume >= 0 ? lane.volume : 1.0;
    const pan = typeof lane.pan === 'number' && Number.isFinite(lane.pan) ? Math.max(-1, Math.min(1, lane.pan)) : 0.0;
    const id = lane.id?.trim() || `lane-${randomUUID()}`;
    const configJson = JSON.stringify(lane.config ?? {});
    keepTrackIds.add(trackId);

    const rows = await songSql`
      INSERT INTO lanes (
        id, song_id, branch_id, track_id, name, kind, position,
        blob_hash, audio_url, is_active, is_muted, is_solo, volume, pan, config, updated_at
      )
      VALUES (
        ${id}, ${songId}, ${targetBranchId}, ${trackId}, ${lane.name.trim() || trackId}, ${kind}, ${position},
        ${lane.blobHash ?? null}, ${lane.audioUrl ?? null}, ${lane.isActive ?? true},
        ${lane.isMuted ?? false}, ${lane.isSolo ?? false}, ${volume}, ${pan}, ${configJson}::jsonb, NOW()
      )
      ON CONFLICT (song_id, branch_id, track_id) DO UPDATE SET
        name = EXCLUDED.name,
        kind = EXCLUDED.kind,
        position = EXCLUDED.position,
        blob_hash = EXCLUDED.blob_hash,
        audio_url = EXCLUDED.audio_url,
        is_active = EXCLUDED.is_active,
        is_muted = EXCLUDED.is_muted,
        is_solo = EXCLUDED.is_solo,
        volume = EXCLUDED.volume,
        pan = EXCLUDED.pan,
        config = EXCLUDED.config,
        updated_at = NOW()
      RETURNING *;
    `;
    if (rows[0]) saved.push(rows[0] as unknown as Lane);
  }

  if (targetBranchId) {
    const existing = await listLanes(songId, targetBranchId);
    for (const row of existing) {
      if (!keepTrackIds.has(row.track_id)) {
        await songSql`DELETE FROM lanes WHERE id = ${row.id} AND song_id = ${songId};`;
      }
    }
  }
  return saved;
}

export async function ensureMainBranch(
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

  const snapRows = await songSql`
    INSERT INTO snapshots (
      id, song_id, branch_id, parent_id, merge_parent_id, author, provenance, message, merkle_root, loro_frontier, state
    )
    VALUES (
      ${snapshotId}, ${songId}, ${branchId}, ${null}, ${null}, ${cleanAuthor}, 'human', 'Initial branch state',
      ${merkleRoot}, '[]'::jsonb, ${JSON.stringify(initialState)}::jsonb
    )
    RETURNING *;
  `;
  const branchRows = await songSql`
    INSERT INTO branches (
      id, song_id, name, head_snapshot_id, base_snapshot_id, is_default, is_active, is_preview, created_by
    )
    VALUES (
      ${branchId}, ${songId}, 'main', ${snapshotId}, ${snapshotId}, true, true, false, ${cleanAuthor}
    )
    RETURNING *;
  `;
  return {
    branch: branchRows[0] as unknown as Branch,
    snapshot: (snapRows[0] as unknown as Snapshot) ?? null,
  };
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
  const existing = await listBranches(params.songId);
  if (existing.some((b) => b.name === name)) {
    throw new RequestError(`Branch '${name}' already exists`, 409);
  }

  let active = existing.find((b) => b.is_active) ?? existing.find((b) => b.is_default);
  if (!active) {
    const ensured = await ensureMainBranch(params.songId, cleanAuthor);
    active = ensured.branch;
  }

  let baseSnapshotId = params.fromSnapshotId ?? active.head_snapshot_id ?? null;
  if (baseSnapshotId) {
    const snap = await getSnapshotById(params.songId, baseSnapshotId);
    if (!snap) throw new RequestError('Base snapshot not found', 404);
  }

  const branchId = `br-${randomUUID()}`;
  const activate = params.activate ?? false;
  if (activate) {
    await songSql`UPDATE branches SET is_active = false, updated_at = NOW() WHERE song_id = ${params.songId};`;
  }
  const rows = await songSql`
    INSERT INTO branches (
      id, song_id, name, head_snapshot_id, base_snapshot_id, is_default, is_active, is_preview, created_by
    )
    VALUES (
      ${branchId}, ${params.songId}, ${name}, ${baseSnapshotId}, ${baseSnapshotId},
      false, ${activate}, ${Boolean(params.isPreview)}, ${cleanAuthor}
    )
    RETURNING *;
  `;
  const branch = rows[0] as unknown as Branch;

  const sourceLanes = active ? await listLanes(params.songId, active.id) : [];
  let clonedLanes: Lane[] = [];
  if (sourceLanes.length > 0) {
    clonedLanes = await saveLanes(
      params.songId,
      sourceLanes.map((l) => ({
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
      })),
      branch.id,
    );
  }
  return { branch, lanes: clonedLanes };
}

export async function switchBranch(params: {
  songId: string;
  branchId?: string;
  branchName?: string;
}): Promise<{ branch: Branch; headSnapshot: Snapshot | null; lanes: Lane[] }> {
  const branchesList = await listBranches(params.songId);
  const target = branchesList.find(
    (b) =>
      (params.branchId && b.id === params.branchId) ||
      (params.branchName && b.name === params.branchName.trim()),
  );
  if (!target) throw new RequestError('Branch not found', 404);

  await songSql`UPDATE branches SET is_active = false, updated_at = NOW() WHERE song_id = ${params.songId};`;
  const updated = await songSql`
    UPDATE branches SET is_active = true, updated_at = NOW()
    WHERE id = ${target.id} AND song_id = ${params.songId}
    RETURNING *;
  `;
  const branch = (updated[0] as unknown as Branch) ?? { ...target, is_active: true };
  const [headSnapshot, branchLanes] = await Promise.all([
    branch.head_snapshot_id ? getSnapshotById(params.songId, branch.head_snapshot_id) : Promise.resolve(null),
    listLanes(params.songId, branch.id),
  ]);
  return { branch, headSnapshot, lanes: branchLanes };
}