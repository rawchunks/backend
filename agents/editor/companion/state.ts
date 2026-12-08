import { randomUUID } from 'node:crypto';
import { MAX_LIVE_SESSION_SEC, type LiveSessionInput } from '../schema.js';
import { measureInputAudio } from './session.js';
import type { Stage, State } from './types.js';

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
  const cleanRequested = requested ? sanitizeBranchSegment(requested.trim()) : '';
  if (cleanRequested.startsWith('preview/')) {
    return cleanRequested;
  }
  if (cleanRequested) {
    return `preview/live-${cleanRequested}`;
  }
  const safeSong = sanitizeBranchSegment(songId).slice(0, 16) || 'session';
  return `preview/live-${safeSong}-${sessionId.slice(-6)}`;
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
