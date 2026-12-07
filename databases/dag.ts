import { randomUUID } from 'node:crypto';
import { blake3 } from '@noble/hashes/blake3.js';
import { songSql } from './client.js';
import { RequestError } from './error.js';
import { normalizeAddress } from './address.js';
import { getSongById } from './songs.js';
import { resolveIdentityAddresses } from './users.js';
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

export async function commitSnapshot(params: {
  songId: string;
  author: string;
  message: string;
  state: Record<string, unknown>;
  branchId?: string;
  branchName?: string;
  provenance?: SnapshotProvenance;
  loroFrontier?: unknown[];
  loroSnapshotB64?: string;
  lanes?: LaneInput[];
}): Promise<{ snapshot: Snapshot; branch: Branch; lanes?: Lane[] }> {
  const cleanAuthor = normalizeAddress(params.author);
  const message = params.message.trim();
  if (!message) throw new RequestError('Commit message is required', 400);

  let target: Branch | undefined;
  const all = await listBranches(params.songId);
  if (params.branchId) target = all.find((b) => b.id === params.branchId);
  else if (params.branchName) target = all.find((b) => b.name === params.branchName!.trim());
  else target = all.find((b) => b.is_active) ?? all.find((b) => b.is_default);

  if (!target) {
    if (params.branchId || params.branchName) throw new RequestError('Target branch not found', 404);
    const ensured = await ensureMainBranch(params.songId, cleanAuthor);
    target = ensured.branch;
  }

  const parentId = target.head_snapshot_id ?? null;
  const provenance: SnapshotProvenance = params.provenance ?? 'human';
  const loroFrontier = Array.isArray(params.loroFrontier) ? params.loroFrontier : [];
  const stateWithLanes =
    params.lanes !== undefined ? { ...params.state, lanes: params.lanes } : params.state;
  const merkleRoot = computeSnapshotHash({
    songId: params.songId,
    parentId,
    state: stateWithLanes,
    loroFrontier,
  });
  const snapshotId = `snap-${randomUUID()}`;

  const snapRows = await songSql`
    INSERT INTO snapshots (
      id, song_id, branch_id, parent_id, merge_parent_id, author, provenance,
      message, merkle_root, loro_frontier, loro_snapshot_b64, state
    )
    VALUES (
      ${snapshotId}, ${params.songId}, ${target.id}, ${parentId}, ${null}, ${cleanAuthor}, ${provenance},
      ${message}, ${merkleRoot}, ${JSON.stringify(loroFrontier)}::jsonb, ${params.loroSnapshotB64 ?? null},
      ${JSON.stringify(stateWithLanes)}::jsonb
    )
    RETURNING *;
  `;
  const branchRows = await songSql`
    UPDATE branches
    SET head_snapshot_id = ${snapshotId},
        base_snapshot_id = COALESCE(base_snapshot_id, ${snapshotId}),
        updated_at = NOW()
    WHERE id = ${target.id} AND song_id = ${params.songId}
    RETURNING *;
  `;
  const savedLanes =
    params.lanes !== undefined ? await saveLanes(params.songId, params.lanes, target.id) : undefined;

  return {
    snapshot: snapRows[0] as unknown as Snapshot,
    branch: (branchRows[0] as unknown as Branch) ?? { ...target, head_snapshot_id: snapshotId },
    ...(savedLanes ? { lanes: savedLanes } : {}),
  };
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
  const merkleRoot = computeSnapshotHash({
    songId: params.songId,
    parentId: target.head_snapshot_id ?? null,
    mergeParentId: source.head_snapshot_id ?? null,
    state: mergedState,
    loroFrontier: sourceSnap?.loro_frontier ?? targetSnap?.loro_frontier ?? [],
  });
  const snapshotId = `snap-${randomUUID()}`;
  const message = params.message?.trim() || `Merge branch '${source.name}' into '${target.name}'`;

  const snapRows = await songSql`
    INSERT INTO snapshots (
      id, song_id, branch_id, parent_id, merge_parent_id, author, provenance,
      message, merkle_root, loro_frontier, state
    )
    VALUES (
      ${snapshotId}, ${params.songId}, ${target.id}, ${target.head_snapshot_id ?? null}, ${source.head_snapshot_id ?? null},
      ${cleanAuthor}, 'merge', ${message}, ${merkleRoot},
      ${JSON.stringify(sourceSnap?.loro_frontier ?? targetSnap?.loro_frontier ?? [])}::jsonb,
      ${JSON.stringify(mergedState)}::jsonb
    )
    RETURNING *;
  `;
  const updatedTargetRows = await songSql`
    UPDATE branches SET head_snapshot_id = ${snapshotId}, updated_at = NOW()
    WHERE id = ${target.id} AND song_id = ${params.songId}
    RETURNING *;
  `;

  let mergedLanes: Lane[];
  if (strategy === 'ours') {
    mergedLanes = targetLanes;
  } else {
    const laneMap = new Map<string, Lane>();
    if (strategy === 'merge') {
      for (const l of targetLanes) laneMap.set(l.track_id, l);
    }
    for (const l of sourceLanes) laneMap.set(l.track_id, l);
    mergedLanes =
      laneMap.size > 0
        ? await saveLanes(
            params.songId,
            [...laneMap.values()].map((l) => ({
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
            target.id,
          )
        : [];
  }

  return {
    snapshot: snapRows[0] as unknown as Snapshot,
    targetBranch: (updatedTargetRows[0] as unknown as Branch) ?? { ...target, head_snapshot_id: snapshotId },
    sourceBranch: source,
    lanes: mergedLanes,
  };
}

async function restoreLanesFromSnapshot(songId: string, branchId: string, snapshot: Snapshot): Promise<Lane[]> {
  const snapshotLanes = (snapshot.state as Record<string, unknown> | null)?.lanes;
  if (Array.isArray(snapshotLanes)) {
    return saveLanes(songId, snapshotLanes as LaneInput[], branchId);
  }
  return listLanes(songId, branchId);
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

  const updatedRows = await songSql`
    UPDATE branches SET head_snapshot_id = ${parent.id}, updated_at = NOW()
    WHERE id = ${target.id} AND song_id = ${params.songId}
    RETURNING *;
  `;
  const updatedBranch = (updatedRows[0] as unknown as Branch) ?? { ...target, head_snapshot_id: parent.id };
  const lanes = await restoreLanesFromSnapshot(params.songId, target.id, parent);
  return {
    reverted: true,
    branch: updatedBranch,
    previousHeadId: head.id,
    snapshot: parent,
    lanes,
  };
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

  const updatedRows = await songSql`
    UPDATE branches SET head_snapshot_id = ${root.id}, updated_at = NOW()
    WHERE id = ${target.id} AND song_id = ${params.songId}
    RETURNING *;
  `;
  const updatedBranch = (updatedRows[0] as unknown as Branch) ?? { ...target, head_snapshot_id: root.id };
  const lanes = await restoreLanesFromSnapshot(params.songId, target.id, root);
  return {
    reverted: true,
    branch: updatedBranch,
    previousHeadId,
    snapshot: root,
    lanes,
  };
}

export async function listMembers(songId: string): Promise<Member[]> {
  const rows = await songSql`
    SELECT * FROM members
    WHERE song_id = ${songId}
    ORDER BY created_at ASC;
  `;
  return rows as unknown as Member[];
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
  return rows[0] as unknown as Member;
}

async function expandIdentitySet(userAddress: string, extraAddresses: string[] = []): Promise<string[]> {
  const candidates = new Set<string>();
  for (const raw of [userAddress, ...extraAddresses]) {
    if (!raw) continue;
    try {
      candidates.add(normalizeAddress(raw));
    } catch {}
  }
  try {
    for (const resolved of await resolveIdentityAddresses(userAddress)) {
      candidates.add(normalizeAddress(resolved));
    }
  } catch {}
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
  return rows.length > 0;
}

export async function getMemberRole(
  songId: string,
  userAddress: string,
  extraAddresses: string[] = [],
): Promise<MemberRole | null> {
  const addrs = await expandIdentitySet(userAddress, extraAddresses);
  if (addrs.length === 0) return null;
  const candidateSet = new Set(addrs);

  const song = await getSongById(songId);
  if (!song) return null;

  const creatorNorm = normalizeAddress(song.creator);
  if (candidateSet.has(creatorNorm)) return 'owner';

  const creatorAddrs = await expandIdentitySet(song.creator);
  if (creatorAddrs.some((addr) => candidateSet.has(addr))) {
    return 'owner';
  }

  const rows = await songSql`
    SELECT role FROM members
    WHERE song_id = ${songId} AND user_address = ANY(${addrs})
    LIMIT 1;
  `;
  const role = rows[0]?.role;
  if (role === 'owner' || role === 'editor' || role === 'viewer') return role;
  return null;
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
  return rows[0] as unknown as BlobRecord;
}

export async function getBlob(hash: string): Promise<BlobRecord | null> {
  const clean = hash.trim().toLowerCase();
  if (!/^[a-f0-9]{64}$/.test(clean)) return null;
  const rows = await songSql`SELECT * FROM blobs WHERE hash = ${clean} LIMIT 1;`;
  return (rows[0] as unknown as BlobRecord | undefined) ?? null;
}
