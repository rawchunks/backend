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

function roundSeconds(value: number): number {
  return Math.round(value * 100) / 100;
}

function finiteNumber(value: unknown): number | null {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim()) {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

function cleanText(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function extensionForMime(contentType: string): string {
  const base = contentType.split(';')[0].trim().toLowerCase();
  if (base === 'audio/mpeg' || base === 'audio/mp3') return 'mp3';
  if (base === 'audio/wav' || base === 'audio/x-wav' || base === 'audio/wave') return 'wav';
  if (base === 'audio/flac' || base === 'audio/x-flac') return 'flac';
  if (base === 'audio/ogg') return 'ogg';
  if (base === 'audio/mp4' || base === 'audio/m4a' || base === 'audio/aac') return 'm4a';
  if (base === 'audio/webm') return 'webm';
  return 'bin';
}

function runFfmpeg(args: string[]): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    const proc = spawn('ffmpeg', ['-nostdin', '-hide_banner', '-loglevel', 'error', ...args], {
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    let stderr = '';
    const timer = setTimeout(() => {
      proc.kill('SIGKILL');
      reject(new Error('Audio transcoding timed out'));
    }, FFMPEG_TIMEOUT_MS);
    proc.stderr.on('data', (chunk) => {
      stderr = (stderr + String(chunk)).slice(-1024);
    });
    proc.on('error', (err) => {
      clearTimeout(timer);
      reject(new Error(`Audio transcoder unavailable: ${err.message}`));
    });
    proc.on('exit', (code) => {
      clearTimeout(timer);
      if (code === 0) resolve();
      else reject(new Error(`Audio transcoding failed (${code}): ${stderr.trim()}`));
    });
  });
}

export async function transcodeToMp3(buffer: Buffer, contentType: string, checkId: string): Promise<Buffer> {
  const nonce = randomUUID();
  const safeId = checkId.split('/').join('_').split('..').join('_');
  const inputPath = join('/tmp', `check-in-${safeId}-${nonce}.${extensionForMime(contentType)}`);
  const outputPath = join('/tmp', `check-out-${safeId}-${nonce}.mp3`);
  try {
    await writeFile(inputPath, buffer);
    await runFfmpeg(['-y', '-i', inputPath, '-vn', '-ar', '44100', '-ac', '2', '-b:a', '128k', outputPath]);
    return await readFile(outputPath);
  } finally {
    await Promise.all([
      unlink(inputPath).catch(() => {}),
      unlink(outputPath).catch(() => {}),
    ]);
  }
}