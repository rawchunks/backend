import { createHash } from 'node:crypto';
import { getR2Url } from '../storage/bucket.js';
import { readStoredAlignment } from '../scribe/store.js';

const ALLOWED_EDITING_AUDIO_DIRS = ['stems/', 'sections/', 'edits/', 'sources/'] as const;
const ALLOWED_AUDIO_EXTS = ['.wav', '.flac', '.mp3'] as const;

function isSafeRelativeAudioKey(key: string): boolean {
  if (!key || key.includes('..') || key.includes('\\') || key.startsWith('/')) return false;
  const lower = key.toLowerCase();
  if (!ALLOWED_AUDIO_EXTS.some((ext) => lower.endsWith(ext))) return false;
  for (let i = 0; i < key.length; i++) {
    const code = key.charCodeAt(i);
    const isAlphaNum =
      (code >= 48 && code <= 57) ||
      (code >= 65 && code <= 90) ||
      (code >= 97 && code <= 122);
    const isSafePunct = code === 45 || code === 46 || code === 47 || code === 95;
    if (!isAlphaNum && !isSafePunct) return false;
  }
  return true;
}

function isHexHashWavKey(rest: string): boolean {
  const slash = rest.indexOf('/');
  if (slash !== 64) return false;
  const hash = rest.slice(0, 64).toLowerCase();
  for (let i = 0; i < hash.length; i++) {
    const code = hash.charCodeAt(i);
    const isHex = (code >= 48 && code <= 57) || (code >= 97 && code <= 102);
    if (!isHex) return false;
  }
  const tail = rest.slice(65).toLowerCase();
  if (!tail.endsWith('.wav') || tail.length <= 4) return false;
  const indexPart = tail.slice(0, -4);
  for (let i = 0; i < indexPart.length; i++) {
    const code = indexPart.charCodeAt(i);
    if (code < 48 || code > 57) return false;
  }
  return true;
}

export function canonicalUrl(rawUrl: string): string {
  if (typeof rawUrl !== 'string' || !rawUrl) return rawUrl;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.pathname.startsWith('/api/editing/audio/')) {
      const key = decodeURIComponent(parsed.pathname.slice('/api/editing/audio/'.length));
      if (ALLOWED_EDITING_AUDIO_DIRS.some((dir) => key.startsWith(dir)) && isSafeRelativeAudioKey(key)) {
        return getR2Url('versions', key);
      }
    } else if (parsed.pathname.startsWith('/api/generation/audio/')) {
      const rest = decodeURIComponent(parsed.pathname.slice('/api/generation/audio/'.length));
      if (isHexHashWavKey(rest)) {
        return getR2Url('songs', `generated/${rest}`);
      }
    }
  } catch (err) {
    if (rawUrl.includes('://')) {
      console.warn('[Lineage] Failed to canonicalize URL:', rawUrl, err instanceof Error ? err.message : err);
    }
  }
  return rawUrl;
}

export function cleanText(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  if (!trimmed || trimmed.toLowerCase() === 'n/a') return undefined;
  return trimmed;
}

export function cleanBpm(value: unknown): number | undefined {
  if (typeof value === 'number') return Number.isFinite(value) && value >= 30 && value <= 300 ? value : undefined;
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (!trimmed || trimmed.toLowerCase() === 'n/a') return undefined;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) && parsed >= 30 && parsed <= 300 ? parsed : undefined;
  }
  return undefined;
}

function trimAtLastComma(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const sliced = text.slice(0, maxChars);
  const commaIdx = sliced.lastIndexOf(',');
  return (commaIdx >= 0 ? sliced.slice(0, commaIdx) : sliced).trim();
}

export function buildStyle(parts: Array<string | undefined | null>, maxChars = 180): string {
  const seen = new Set<string>();
  const tokens: string[] = [];
  for (const part of parts) {
    if (typeof part !== 'string') continue;
    for (const piece of part.split(',')) {
      const trimmed = piece.trim();
      if (!trimmed || trimmed.toLowerCase() === 'n/a') continue;
      const key = trimmed.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      tokens.push(trimmed);
    }
  }
  const joined = tokens.join(', ');
  return trimAtLastComma(joined, maxChars);
}

export function mergePrompt(userPrompt: string, songStyleDNA: string, maxChars = 220): string {
  const cleanUser = userPrompt.trim();
  const cleanDNA = songStyleDNA.trim();
  if (!cleanUser) return cleanDNA;
  if (!cleanDNA) return cleanUser;
  if (cleanUser.toLowerCase().includes(cleanDNA.toLowerCase())) return cleanUser;
  const combined = `${cleanUser}. Style: ${cleanDNA}`;
  return trimAtLastComma(combined, maxChars);
}

export function sliceLyrics(takes: any[], fullLyrics: string, startSec: number, endSec: number, fullDuration: number): string {
  if (fullDuration <= 240 || !fullLyrics.trim() || fullLyrics.trim() === '[Instrumental]') return fullLyrics;
  const alignment = readStoredAlignment(takes);
  if (!alignment?.lines?.length) return fullLyrics;
  const padSec = 45.0;
  let winStart = Math.max(0, startSec - padSec);
  let winEnd = Math.min(fullDuration, endSec + padSec);
  if (winEnd - winStart > 240.0) {
    const center = 0.5 * (startSec + endSec);
    winStart = Math.max(0, Math.min(startSec, center - 120.0));
    winEnd = Math.min(fullDuration, winStart + 240.0);
  }
  const selected: string[] = [];
  for (let i = 0; i < alignment.lines.length; i++) {
    const line = alignment.lines[i];
    if (line.isTag) continue;
    if (typeof line.start === 'number' && typeof line.end === 'number' && line.end >= winStart && line.start <= winEnd) {
      if (i > 0 && alignment.lines[i - 1]?.isTag) {
        const tag = alignment.lines[i - 1].text.trim();
        if (tag && selected[selected.length - 1] !== tag) selected.push(tag);
      }
      if (line.text.trim()) selected.push(line.text.trim());
    }
  }
  return selected.length ? selected.join('\n') : fullLyrics;
}

export function failure(message: string, statusCode = 400): Error {
  return Object.assign(new Error(message), { statusCode });
}

export function identity(songId: string, taskId: string): string {
  return createHash('sha256').update(`${songId}:${taskId}`).digest('hex');
}

export function address(value: string): string {
  return value.startsWith('0x') ? value.toLowerCase() : value;
}

export function nextTake(takes: Array<{ take_number: number }>): number {
  return Math.max(0, ...takes.map((take) => Number.isInteger(take.take_number) && take.take_number > 0 ? take.take_number : 0)) + 1;
}

export async function guarded<T>(assertLease: () => Promise<void>, operation: () => Promise<T>): Promise<T> {
  await assertLease();
  return operation();
}

/** Resolve musical choices through the actual source chain, including consumed take snapshots. */
export function sourceSettings(source: any, takes: any[], snapshots: any[], seen = new Set<string>()): Record<string, any> {
  if (!source || seen.has(source.id)) return {};
  seen.add(source.id);
  const parameters = source.provenance?.parameters ?? {};
  const submitted = parameters.submitted ?? parameters;
  const resolved = parameters.resolved ?? {};
  const own = {
    prompt: cleanText(submitted.prompt) ?? cleanText(source.prompt) ?? cleanText(resolved.caption) ?? cleanText(resolved.prompt),
    lyrics: cleanText(submitted.lyrics) ?? cleanText(source.lyrics) ?? cleanText(resolved.lyrics),
    bpm: cleanBpm(submitted.bpm) ?? cleanBpm(resolved.bpm),
    keyScale: cleanText(submitted.keyScale) ?? cleanText(resolved.keyScale) ?? cleanText(resolved.keyscale) ?? cleanText(resolved.key_scale),
    timeSignature: cleanText(submitted.timeSignature) ?? cleanText(resolved.timeSignature) ?? cleanText(resolved.timesignature) ?? cleanText(resolved.time_signature),
    vocalLanguage: cleanText(submitted.vocalLanguage) ?? cleanText(resolved.vocalLanguage) ?? cleanText(resolved.language) ?? cleanText(resolved.vocal_language),
    voice: parameters.voice && typeof parameters.voice === 'object' ? parameters.voice : undefined,
  };
  const parentId = source.provenance?.sourceTakeId;
  const saved = takes.find(take => take.id === parentId) ?? snapshots.flatMap(snap => (snap.state as any)?.takes ?? []).find(take => take.id === parentId);
  return { ...sourceSettings(saved, takes, snapshots, seen), ...Object.fromEntries(Object.entries(own).filter(([, value]) => value !== undefined && value !== null)) };
}
