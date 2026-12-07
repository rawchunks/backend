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