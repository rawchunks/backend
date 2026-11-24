import { randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { GoogleGenAI } from '@google/genai';
import { parseR2Url, readFromR2, uploadToR2 } from '../../storage/r2.js';
import { CancelledError, withAbort, type Asset, type Frame } from './state.js';

export const IMAGE_MODEL = 'gemini-nano-banana-2.1';
const MAX_NB_REFS = 14;

export function createClient(): GoogleGenAI {
  const apiKey = process.env.GOOGLE_GENERATIVE_AI_API_KEY;
  if (!apiKey) {
    throw new Error('GOOGLE_GENERATIVE_AI_API_KEY is not configured');
  }
  return new GoogleGenAI({ apiKey, apiVersion: 'v1beta' });
}

export async function readAssetBuffer(urlOrKey: string): Promise<{ buffer: Buffer; mimeType: string }> {
  const parsed = parseR2Url(urlOrKey);
  if (parsed) {
    const res = await readFromR2(parsed.bucket, parsed.key);
    return { buffer: res.buffer, mimeType: res.contentType || 'image/jpeg' };
  }
  const resp = await fetch(urlOrKey);
  if (!resp.ok) {
    throw new Error(`Failed to fetch reference asset (${resp.status})`);
  }
  const arr = await resp.arrayBuffer();
  const mimeType = resp.headers.get('content-type')?.split(';')[0]?.trim() || 'image/jpeg';
  return { buffer: Buffer.from(arr), mimeType };
}

function runFfmpeg(args: string[], timeoutMs = 30_000): Promise<void> {
  return new Promise((resolve, reject) => {
    const child = spawn('ffmpeg', args, { stdio: ['ignore', 'ignore', 'pipe'] });
    let stderr = '';
    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      reject(new Error('Image processing timed out'));
    }, timeoutMs);
    child.stderr.on('data', (chunk) => {
      stderr += String(chunk);
    });
    child.on('error', (err) => {
      clearTimeout(timer);
      reject(err);
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      if (code === 0) resolve();
      else reject(new Error(`Image processing failed (${code}): ${stderr.slice(0, 300)}`));
    });
  });
}

/**
 * Normalize an uploaded user image into a clean 16:9 JPEG stored in R2 `versions`.
 */
export async function normalizeAndStoreUpload(
  songId: string,
  data: Buffer,
  folder: 'assets' | 'frames'
): Promise<{ url: string; key: string }> {
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-img-'));
  const inPath = join(dir, 'in.bin');
  const outPath = join(dir, 'out.jpg');
  try {
    await writeFile(inPath, data);
    await runFfmpeg([
      '-nostdin',
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      '-i',
      inPath,
      '-vf',
      'scale=1344:768:force_original_aspect_ratio=increase,crop=1344:768,setsar=1',
      '-q:v',
      '3',
      '-frames:v',
      '1',
      outPath,
    ]);
    const normalized = await readFile(outPath);
    const id = randomUUID();
    const key = `videos/wip/${songId}/${folder}/${id}.jpg`;
    const url = await uploadToR2('versions', key, normalized, 'image/jpeg', 'public, max-age=86400');
    return { url, key };
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}