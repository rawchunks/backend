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