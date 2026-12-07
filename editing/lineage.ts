import { createHash } from 'node:crypto';
import { getR2Url } from '../storage/bucket.js';
import { readStoredAlignment } from '../scribe/store.js';

export function canonicalUrl(rawUrl: string): string {
  if (typeof rawUrl !== 'string' || !rawUrl) return rawUrl;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.pathname.startsWith('/api/editing/audio/')) {
      const key = decodeURIComponent(parsed.pathname.slice('/api/editing/audio/'.length));
      if (/^(?:stems|sections|edits)\/[A-Za-z0-9._/-]+\.wav$/i.test(key)) {
        return getR2Url('versions', key);
      }
    } else if (parsed.pathname.startsWith('/api/generation/audio/')) {
      const rest = decodeURIComponent(parsed.pathname.slice('/api/generation/audio/'.length));
      if (/^[0-9a-f]{64}\/\d+\.wav$/i.test(rest)) {
        return getR2Url('songs', `generated/${rest}`);
      }
    }
  } catch {
    // Non-HTTP relative or plain identifier stays unchanged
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
  return joined.length <= maxChars ? joined : joined.slice(0, maxChars).replace(/,\s*[^,]*$/, '').trim();
}

export function mergePrompt(userPrompt: string, songStyleDNA: string, maxChars = 220): string {
  const cleanUser = userPrompt.trim();
  const cleanDNA = songStyleDNA.trim();
  if (!cleanUser) return cleanDNA;
  if (!cleanDNA) return cleanUser;
  if (cleanUser.toLowerCase().includes(cleanDNA.toLowerCase())) return cleanUser;
  const combined = `${cleanUser}. Style: ${cleanDNA}`;
  return combined.length <= maxChars ? combined : combined.slice(0, maxChars).replace(/,\s*[^,]*$/, '').trim();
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
export function sourceSettings(source: any, takes: any[], commits: any[], seen = new Set<string>()): Record<string, any> {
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
  const saved = takes.find(take => take.id === parentId) ?? commits.flatMap(commit => (commit.timeline_snapshot as any)?.takes ?? []).find(take => take.id === parentId);
  return { ...sourceSettings(saved, takes, commits, seen), ...Object.fromEntries(Object.entries(own).filter(([, value]) => value !== undefined && value !== null)) };
}
