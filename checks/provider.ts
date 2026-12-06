import { createHash, createHmac, randomUUID, timingSafeEqual } from 'node:crypto';
import { spawn } from 'node:child_process';
import { readFile, unlink, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { Links, Match, Risk, Segment } from '../databases/schema/checks.js';

export const THRESHOLDS = { caution: 50, match: 80 } as const;

const CONSOLE_API = 'https://api-v2.acrcloud.com/api';
const CONTAINER_NAME = 'checks';
const CONTAINER_REGION = 'us-west-2';
const CALLBACK_URL = 'https://api.rawchunks.space/api/checks/webhook';
const FFMPEG_TIMEOUT_MS = 45_000;
const REQUEST_TIMEOUT_MS = 30_000;
const VALID_REGIONS = new Set(['eu-west-1', 'us-west-2', 'ap-southeast-1']);
const KIND_PRIORITY: Record<Match['kind'], number> = { audio: 3, derivative: 2, melody: 1 };

export interface Container {
  id: number;
  region: string;
  callbackSecret: string;
}

export interface Scan {
  state: number;
  durationMs?: number;
  matches: Match[];
  score: number | null;
  risk: Risk | null;
}

export interface Submission {
  providerJobId: string;
  durationMs?: number;
}

export interface ProviderDependencies {
  fetch?: typeof fetch;
  transcode?: (buffer: Buffer, contentType: string, checkId: string) => Promise<Buffer>;
}

interface CachedContainer {
  tokenDigest: string;
  container: Container;
}

let cachedContainer: CachedContainer | null = null;
let containerFlight: Promise<Container> | null = null;

function readPat(): string {
  const token = process.env.ACRCLOUD_PAT?.trim() ?? '';
  if (!token) {
    throw Object.assign(new Error('Audio originality checking is not configured'), { statusCode: 503 });
  }
  return token;
}

export function isChecksConfigured(): boolean {
  return Boolean(process.env.ACRCLOUD_PAT?.trim());
}

export function deriveWebhookSecret(token: string): string {
  return createHmac('sha256', token).update('checks:webhook').digest('hex');
}

export function resetProviderCache(): void {
  cachedContainer = null;
  containerFlight = null;
}