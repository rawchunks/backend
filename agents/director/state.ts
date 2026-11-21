import { valkeyWips, valkeyWipsReader, WIP_TTL_SECONDS } from '../../broker/valkey.js';

export const VIDEO_CHUNK_TTL_SECONDS = 1800; // 30 minutes safety TTL on live intercepted video binary chunks
export const GENIE_SESSION_TTL_SECONDS = 180;

export interface VideoWipState {
  songId: string;
  runId: string;
  updatedAt: number;
  guidance?: string;
  board?: unknown;
  plan?: unknown;
  previewUrl?: string | null;
  previewKey?: string | null;
  durationSec?: number;
  actsCount?: number;
}

export interface GenieSessionRecord {
  interactionId: string;
  songId: string;
  owner: string;
  stopToken: string;
  createdAt: number;
}

function assertId(id: string): void {
  if (typeof id !== 'string' || !id.trim() || id.length > 256) {
    throw new Error('Invalid identifier');
  }
}

function videoWipKey(songId: string): string {
  return `video:wip:${songId}`;
}

function videoChunkKey(songId: string, runId: string, actIndex: number): string {
  return `video:chunks:${songId}:${runId}:${actIndex}`;
}

function genieSessionKey(interactionId: string): string {
  return `genie:session:${interactionId}`;
}

export async function getVideoWipState(songId: string): Promise<VideoWipState | null> {
  assertId(songId);
  const key = videoWipKey(songId);
  const raw = await valkeyWipsReader.get(key).catch(() => valkeyWips.get(key));
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as VideoWipState;
    if (!parsed || typeof parsed !== 'object' || parsed.songId !== songId) return null;
    valkeyWips.expire(key, WIP_TTL_SECONDS).catch(() => {});
    return parsed;
  } catch {
    return null;
  }
}

export async function setVideoWipState(
  songId: string,
  state: Omit<VideoWipState, 'songId' | 'updatedAt'>
): Promise<VideoWipState> {
  assertId(songId);
  const payload: VideoWipState = {
    ...state,
    songId,
    updatedAt: Date.now(),
  };
  await valkeyWips.set(videoWipKey(songId), JSON.stringify(payload), 'EX', WIP_TTL_SECONDS);
  return payload;
}

export async function deleteVideoWipState(songId: string): Promise<boolean> {
  assertId(songId);
  const removed = await valkeyWips.del(videoWipKey(songId));
  return removed > 0;
}

/**
 * Buffers an intercepted live Genie 4 video chunk in `valkeyWips` under a short safety TTL
 * so server-side stitching reads directly from Valkey without re-uploading from the browser.
 */
export async function appendVideoChunk(
  songId: string,
  runId: string,
  actIndex: number,
  chunk: Buffer
): Promise<number> {
  assertId(songId);
  assertId(runId);
  if (!Buffer.isBuffer(chunk) || chunk.length === 0) return 0;
  const key = videoChunkKey(songId, runId, actIndex);
  const count = await valkeyWips.rpush(key, chunk);
  await valkeyWips.expire(key, VIDEO_CHUNK_TTL_SECONDS).catch(() => {});
  return count;
}

export async function readVideoActBuffer(
  songId: string,
  runId: string,
  actIndex: number
): Promise<Buffer | null> {
  assertId(songId);
  assertId(runId);
  const key = videoChunkKey(songId, runId, actIndex);
  const chunks = await valkeyWips.lrangeBuffer(key, 0, -1);
  if (!chunks || chunks.length === 0) return null;
  return Buffer.concat(chunks);
}

export async function clearVideoChunks(
  songId: string,
  runId: string,
  actCount: number
): Promise<void> {
  assertId(songId);
  assertId(runId);
  const keys: string[] = [];
  const total = Math.max(1, Math.min(12, Math.ceil(actCount)));
  for (let i = 0; i < total; i++) {
    keys.push(videoChunkKey(songId, runId, i));
  }
  await valkeyWips.del(...keys).catch(() => {});
}

export async function setGenieSession(record: GenieSessionRecord): Promise<void> {
  assertId(record.interactionId);
  await valkeyWips.set(
    genieSessionKey(record.interactionId),
    JSON.stringify(record),
    'EX',
    GENIE_SESSION_TTL_SECONDS
  );
}

export async function getGenieSession(interactionId: string): Promise<GenieSessionRecord | null> {
  assertId(interactionId);
  const key = genieSessionKey(interactionId);
  const raw = await valkeyWipsReader.get(key).catch(() => valkeyWips.get(key));
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as GenieSessionRecord;
    if (!parsed || typeof parsed !== 'object' || parsed.interactionId !== interactionId) return null;
    return parsed;
  } catch {
    return null;
  }
}

export async function deleteGenieSession(interactionId: string): Promise<boolean> {
  assertId(interactionId);
  const removed = await valkeyWips.del(genieSessionKey(interactionId));
  return removed > 0;
}
