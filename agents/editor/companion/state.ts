import { randomUUID } from 'node:crypto';
import { createBranch as dagCreateBranch, listBranches as dagListBranches } from '../../../databases/dag.js';
import { MAX_LIVE_SESSION_SEC, type LiveSessionInput } from '../schema.js';
import { measureInputAudio } from './session.js';
import type { BranchPersistence, Stage, State } from './types.js';

export const TRANSITIONS: Record<Stage, readonly Stage[]> = {
  idle: ['ready', 'error'],
  ready: ['inspecting', 'staging', 'confirming', 'done', 'error'],
  inspecting: ['inspecting', 'staging', 'confirming', 'done', 'error'],
  staging: ['inspecting', 'staging', 'confirming', 'done', 'error'],
  confirming: ['inspecting', 'staging', 'confirming', 'done', 'error'],
  done: ['done'],
  error: ['error'],
};

export function canTransition(from: Stage, to: Stage): boolean {
  return TRANSITIONS[from].includes(to);
}

export function assertTransition(from: Stage, to: Stage): void {
  if (!canTransition(from, to)) {
    throw new Error(`Invalid companion stage transition: ${from} -> ${to}`);
  }
}

export function transition(state: State, to: Stage, error?: string): State {
  assertTransition(state.stage, to);
  state.stage = to;
  state.history.push(to);
  if (error !== undefined) {
    state.error = error;
  }
  return state;
}

function sanitizeBranchSegment(raw: string): string {
  let out = '';
  for (let i = 0; i < raw.length && out.length < 48; i++) {
    const code = raw.charCodeAt(i);
    const isLower = code >= 97 && code <= 122;
    const isUpper = code >= 65 && code <= 90;
    const isDigit = code >= 48 && code <= 57;
    const ch = raw[i];
    if (isLower || isUpper || isDigit || ch === '-' || ch === '_' || ch === '/') {
      out += ch;
    }
  }
  return out;
}

export function createBranchId(songId: string, sessionId: string, requested?: string): string {
  const cleanRequested = requested ? sanitizeBranchSegment(requested.trim()).replaceAll('..', '') : '';
  let candidate: string;
  if (cleanRequested.startsWith('preview/')) {
    candidate = cleanRequested;
  } else if (cleanRequested) {
    candidate = `preview/live-${cleanRequested}`;
  } else {
    const safeSong = sanitizeBranchSegment(songId).slice(0, 16) || 'session';
    candidate = `preview/live-${safeSong}-${sessionId.slice(-6)}`;
  }
  let trimmed = candidate.slice(0, 64);
  while (trimmed.endsWith('/')) trimmed = trimmed.slice(0, -1);
  return trimmed || `preview/live-${sessionId.slice(-6)}`;
}

/**
 * Ensures a real persisted `branches` row (`is_preview = true`, `is_active = false`)
 * exists in PostgreSQL for a Studio Companion session. Reuses any existing branch matching
 * `branchName` (or `id`), creating a fresh preview branch cloned from the active branch otherwise.
 */
export async function ensureCompanionPreviewBranch(params: {
  songId: string;
  branchName: string;
  author: string;
  store?: BranchPersistence;
}): Promise<{ id: string; name: string }> {
  const store: BranchPersistence = params.store ?? {
    listBranches: dagListBranches,
    createBranch: dagCreateBranch,
  };
  const existing = await store.listBranches(params.songId);
  const hit = existing.find((b) => b.name === params.branchName || b.id === params.branchName);
  if (hit) {
    return { id: hit.id, name: hit.name };
  }
  try {
    const created = await store.createBranch({
      songId: params.songId,
      name: params.branchName,
      author: params.author,
      isPreview: true,
      activate: false,
    });
    return { id: created.branch.id, name: created.branch.name };
  } catch (err: any) {
    // Handle concurrent creation race (409) by re-reading the persisted branch row
    if (err?.statusCode === 409) {
      const retry = await store.listBranches(params.songId);
      const found = retry.find((b) => b.name === params.branchName || b.id === params.branchName);
      if (found) return { id: found.id, name: found.name };
    }
    throw err;
  }
}

export function createState(input: LiveSessionInput): State {
  const measuredAudioSec = input.audioBase64
    ? measureInputAudio(input.audioBase64, input.mimeType).durationSec
    : 0;
  const effectiveElapsedSec = input.sessionDurationSec + measuredAudioSec;
  if (
    input.sessionDurationSec >= MAX_LIVE_SESSION_SEC ||
    measuredAudioSec > MAX_LIVE_SESSION_SEC ||
    effectiveElapsedSec > MAX_LIVE_SESSION_SEC
  ) {
    throw Object.assign(
      new Error(`Voice control session reached the ${MAX_LIVE_SESSION_SEC}s duration limit`),
      { statusCode: 400 },
    );
  }

  const sessionId = `live_${randomUUID().replaceAll('-', '').slice(0, 16)}`;
  const branchId = createBranchId(input.songId, sessionId, input.branchId);
  const remainingSec = Math.max(
    0,
    Math.round((MAX_LIVE_SESSION_SEC - effectiveElapsedSec) * 10) / 10,
  );

  return {
    sessionId,
    songId: input.songId,
    branchId,
    stage: 'idle',
    history: ['idle'],
    elapsedSec: Math.round(effectiveElapsedSec * 10) / 10,
    remainingSec,
    maxDurationSec: MAX_LIVE_SESSION_SEC,
    stagedCount: 0,
    actions: [],
  };
}
