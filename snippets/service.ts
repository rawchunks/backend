import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { analyzeHighlight, type Cue } from '../editing/analysis.js';
import {
  dequeueSnippet,
  enqueueSnippet,
  finishSnippet,
  withJobLock,
} from '../broker/valkey.js';
import { cacheGet, cacheSet, singleFlight } from '../databases/cache.js';
import type { Snippet, Song } from '../databases/schema/songs.js';
import {
  getSongById,
  getSongByTitleSlug,
  isPublicInMode,
  listSongsNeedingSnippet,
  updateSongSnippet,
} from '../databases/songs.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong } from '../databases/takes.js';
import { getWalletPair } from '../databases/users.js';
import { readStoredAlignment } from '../scribe/service.js';
import { deleteFromR2, parseR2Url, readAudio, uploadToR2 } from '../storage/r2.js';
import { renderSnippetCardPng } from './card.js';

const APP_ORIGIN = (process.env.APP_BASE_URL || 'https://app.rawchunks.space').replace(/\/+$/, '');
const TARGET_SECONDS = 18.0;
const WORKER_CONCURRENCY = 1;
const IDLE_POLL_MS = 2000;
const BACKFILL_PACE_MS = 1000;
const SEED_INTERVAL_MS = 5 * 60_000;
const IMMUTABLE_CACHE = 'public, max-age=31536000, immutable';

const CHORUS_MARKERS = ['chorus', 'hook', 'drop', 'refrain'];
const SEPARATED_STEMS = new Set(['vocals', 'drums', 'bass', 'other']);

export interface Card {
  id: string;
  title: string;
  creator: string;
  creatorHandle: string | null;
  creatorLabel: string;
  cover: string | null;
  tags: string[];
  duration: number;
  plays: number;
  likes: number;
  stems: Array<'vocals' | 'drums' | 'bass' | 'other'>;
  snippet: Snippet;
  songUrl: string;
  embedUrl: string;
}

export function snippetSourceHash(song: Pick<Song, 'url' | 'image' | 'video' | 'title'>): string {
  const seed = `${song.url || ''}|${song.video || ''}|${song.image || ''}|${song.title || ''}`;
  return createHash('sha256').update(seed).digest('hex').slice(0, 12);
}

export function toUrlSlug(raw?: string | null): string {
  if (!raw) return '';
  const trimmed = raw.trim().replace(/^@+/, '').trim();
  if (!trimmed) return '';
  const hyphenated = trimmed
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-+|-+$/g, '');
  return hyphenated ? encodeURIComponent(hyphenated) : '';
}

export function shortAddress(raw: string): string {
  if (!raw) return 'creator';
  return raw.startsWith('0x') ? `${raw.slice(0, 6)}…${raw.slice(-4)}` : `${raw.slice(0, 4)}…${raw.slice(-4)}`;
}

export function canonicalSongUrl(creatorSlug: string, title: string, songId: string): string {
  const cSlug = toUrlSlug(creatorSlug);
  const tSlug = toUrlSlug(title || songId);
  if (cSlug && tSlug) return `${APP_ORIGIN}/${cSlug}/${tSlug}`;
  return `${APP_ORIGIN}/market`;
}

export function canonicalEmbedUrl(songId: string): string {
  return `${APP_ORIGIN}/embed/${encodeURIComponent(songId)}`;
}

function runFfmpeg(args: string[], timeoutMs = 45_000): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    const proc = spawn('ffmpeg', ['-nostdin', '-hide_banner', '-loglevel', 'error', ...args], {
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    let stderr = '';
    const timer = setTimeout(() => {
      proc.kill('SIGKILL');
      reject(new Error('ffmpeg timed out'));
    }, timeoutMs);
    proc.stderr.on('data', (chunk) => {
      stderr = (stderr + String(chunk)).slice(-2048);
    });
    proc.on('error', (err) => {
      clearTimeout(timer);
      reject(new Error(`ffmpeg unavailable: ${err.message}`));
    });
    proc.on('exit', (code) => {
      clearTimeout(timer);
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg failed (${code}): ${stderr.trim()}`));
    });
  });
}

function extractLyricsCues(takes: Awaited<ReturnType<typeof listTakesBySong>>): Cue[] {
  const alignment = readStoredAlignment(takes);
  if (!alignment?.lines?.length) return [];
  const cues: Cue[] = [];
  for (const line of alignment.lines) {
    if (typeof line.start !== 'number' || !Number.isFinite(line.start)) continue;
    if (line.isTag) {
      const lower = (line.text || '').toLowerCase();
      if (CHORUS_MARKERS.some((marker) => lower.includes(marker))) {
        cues.push({ kind: 'chorus', start: line.start });
      }
    } else {
      cues.push({
        kind: 'line',
        start: line.start,
        end: typeof line.end === 'number' && Number.isFinite(line.end) ? line.end : line.start,
      });
    }
  }
  return cues;
}

/**
 * Enforces an exact fixed snippet duration (18.0s for full tracks >= 36s, capped at 50% for short tracks)
 * so previews have consistent timing and never leak paid short tracks in full.
 */
export function clampSnippetBounds(
  startSec: number,
  _endSec: number,
  totalSec: number,
): { start: number; end: number; duration: number } {
  const safeTotal = Number.isFinite(totalSec) && totalSec > 0 ? totalSec : 180;
  const fixedDuration =
    safeTotal <= 5
      ? safeTotal
      : safeTotal < 36
        ? Math.max(5, Math.min(TARGET_SECONDS, Math.floor(safeTotal * 0.5)))
        : TARGET_SECONDS;

  const maxStart = Math.max(0, safeTotal - fixedDuration);
  const start = Math.max(0, Math.min(maxStart, Number.isFinite(startSec) ? startSec : 0));
  const end = Math.min(safeTotal, start + fixedDuration);
  const rStart = Number(start.toFixed(3));
  const rEnd = Number(end.toFixed(3));
  return {
    start: rStart,
    end: rEnd,
    duration: Number(Math.max(0.5, rEnd - rStart).toFixed(3)),
  };
}

function resolveOwnedVideoUrl(videoUrl?: string | null): string | null {
  if (!videoUrl || typeof videoUrl !== 'string') return null;
  const trimmed = videoUrl.trim();
  return trimmed && parseR2Url(trimmed) ? trimmed : null;
}

function resolveOwnedImageUrl(imageUrl?: string | null): string | null {
  if (!imageUrl || typeof imageUrl !== 'string') return null;
  const trimmed = imageUrl.trim();
  return trimmed && parseR2Url(trimmed) ? trimmed : null;
}

export async function extractSnippet(
  songId: string,
  options: { force?: boolean } = {},
): Promise<Snippet | null> {
  return withJobLock(`snippet:${songId}`, async () => {
    const song = await getSongById(songId);
    if (!song || !song.url) return null;

    const source = snippetSourceHash(song);
    if (!options.force && song.snippet?.source === source && song.snippet.url) {
      return song.snippet;
    }

    const [{ buffer: audioBuffer }, takes, profile] = await Promise.all([
      readAudio(song.url, 'audio/wav'),
      listTakesBySong(song.id).catch(() => []),
      getWalletPair(song.creator).catch(() => null),
    ]);

    const lyricsCues = extractLyricsCues(takes);
    const activeTake = takes.find((t) => t.is_active) ?? takes[0];
    const resolvedMeta = (activeTake?.provenance?.parameters as Record<string, any> | undefined)?.resolved;
    const hintBpm =
      typeof resolvedMeta?.bpm === 'number' && Number.isFinite(resolvedMeta.bpm)
        ? resolvedMeta.bpm
        : undefined;

    const highlight = await analyzeHighlight(audioBuffer, {
      targetSec: TARGET_SECONDS,
      minSec: TARGET_SECONDS,
      maxSec: TARGET_SECONDS,
      bpm: hintBpm,
      lyricsCues,
      peakBins: 64,
    });

    const totalSec =
      typeof song.duration === 'number' && Number.isFinite(song.duration) && song.duration > 0
        ? Math.max(song.duration, highlight.endSec)
        : Math.max(highlight.endSec, highlight.durationSec);
    const bounds = clampSnippetBounds(highlight.startSec, highlight.endSec, totalSec);
    const exactDur = bounds.duration.toFixed(3);

    const creatorHandle = profile?.nickname?.trim() || null;
    const creatorLabel = creatorHandle ? `@${creatorHandle}` : shortAddress(song.creator);
    const songUrl = canonicalSongUrl(creatorHandle || song.creator, song.title, song.id);
    const tags = Array.isArray(song.genres) && song.genres.length
      ? song.genres
      : Array.isArray(song.tags)
        ? song.tags
        : [];

    const dir = await mkdtemp(join(tmpdir(), 'rawchunks-snippet-'));
    try {
      const inputAudio = join(dir, 'master.audio');
      const outputMp3 = join(dir, 'snippet.mp3');
      const cardPngPath = join(dir, 'card.png');
      const cardJpgPath = join(dir, 'card.jpg');
      const coverJpgPath = join(dir, 'cover.jpg');
      const outputMp4 = join(dir, 'snippet.mp4');

      await writeFile(inputAudio, audioBuffer);

      // 1. Render studio-grade 1200x630 OG card PNG -> optimized JPEG (< 200 KB) + 300x300 ID3 cover art
      let jpgBytes: Buffer | null = null;
      let cardPngReady = false;
      try {
        const cardPng = await renderSnippetCardPng({
          title: song.title,
          creator: creatorLabel,
          cover: song.image,
          peaks: highlight.peaks,
          durationSec: bounds.duration,
          url: songUrl,
          tags,
        });
        await writeFile(cardPngPath, cardPng);
        cardPngReady = true;
        await runFfmpeg([
          '-i',
          cardPngPath,
          '-frames:v',
          '1',
          '-q:v',
          '3',
          '-y',
          cardJpgPath,
        ]);
        jpgBytes = await readFile(cardJpgPath);
      } catch (err) {
        console.warn(`[snippet] OG card render skipped for ${song.id}:`, err);
      }

      let coverReady = false;
      const ownedCoverUrl = resolveOwnedImageUrl(song.image);
      try {
        if (ownedCoverUrl) {
          await runFfmpeg([
            '-rw_timeout',
            '15000000',
            '-i',
            ownedCoverUrl,
            '-frames:v',
            '1',
            '-vf',
            'scale=300:300:force_original_aspect_ratio=increase,crop=300:300',
            '-q:v',
            '4',
            '-y',
            coverJpgPath,
          ]);
          coverReady = true;
        }
      } catch {
        coverReady = false;
      }
      if (!coverReady && cardPngReady) {
        try {
          await runFfmpeg([
            '-i',
            cardPngPath,
            '-frames:v',
            '1',
            '-vf',
            'scale=300:300:force_original_aspect_ratio=increase,crop=300:300',
            '-q:v',
            '4',
            '-y',
            coverJpgPath,
          ]);
          coverReady = true;
        } catch {
          coverReady = false;
        }
      }

      // 2. Slice exact smart window with clean fade-in / fade-out + ID3v2.3 metadata & embedded cover art
      const filters: string[] = [];
      if (bounds.start > 0.2 && bounds.duration > 1.0) {
        filters.push('afade=t=in:st=0:d=0.15');
      }
      if (bounds.end < totalSec - 0.2 && bounds.duration > 1.5) {
        const fadeOutDur = Math.min(0.6, bounds.duration * 0.2);
        const fadeOutStart = Math.max(0, bounds.duration - fadeOutDur).toFixed(3);
        filters.push(`afade=t=out:st=${fadeOutStart}:d=${fadeOutDur.toFixed(3)}:curve=exp`);
      }

      const mp3Args = [
        '-ss',
        String(bounds.start),
        '-t',
        exactDur,
        '-i',
        inputAudio,
        ...(coverReady ? ['-i', coverJpgPath] : []),
        '-map',
        '0:a:0',
        ...(coverReady ? ['-map', '1:v:0'] : []),
        ...(filters.length ? ['-af', filters.join(',')] : []),
        '-c:a',
        'libmp3lame',
        '-b:a',
        '192k',
        '-ar',
        '44100',
        '-ac',
        '2',
        ...(coverReady
          ? [
              '-c:v',
              'copy',
              '-disposition:v:0',
              'attached_pic',
              '-metadata:s:v',
              'title=Album cover',
              '-metadata:s:v',
              'comment=Cover (front)',
            ]
          : ['-vn']),
        '-id3v2_version',
        '3',
        '-metadata',
        `title=${song.title || 'Untitled'}`,
        '-metadata',
        `artist=${creatorLabel}`,
        '-metadata',
        'album=RAWCHUNKS',
        '-t',
        exactDur,
        '-y',
        outputMp3,
      ];
      await runFfmpeg(mp3Args);
      const mp3Bytes = await readFile(outputMp3);

      // 3. Encode universal 1280x720 H.264 Main@L3.1 yuv420p 24fps + AAC MP4 for Discord inline playback.
      //    Streams any attached song.video directly from R2 over HTTPS (no file-size cap, no RAM buffering);
      //    when no song.video exists yet, encodes from RGB card.png (and re-extracts automatically if a video is attached later).
      let mp4Bytes: Buffer | null = null;
      const ownedVideoUrl = resolveOwnedVideoUrl(song.video);
      try {
        if (ownedVideoUrl) {
          await runFfmpeg(
            [
              '-rw_timeout',
              '30000000',
              '-ss',
              String(bounds.start),
              '-t',
              exactDur,
              '-i',
              ownedVideoUrl,
              '-i',
              outputMp3,
              '-map',
              '0:v:0',
              '-map',
              '1:a:0',
              '-vf',
              'scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p',
              '-r',
              '24',
              '-c:v',
              'libx264',
              '-profile:v',
              'main',
              '-level',
              '3.1',
              '-preset',
              'fast',
              '-crf',
              '24',
              '-maxrate',
              '900k',
              '-bufsize',
              '1800k',
              '-pix_fmt',
              'yuv420p',
              '-c:a',
              'aac',
              '-b:a',
              '160k',
              '-ar',
              '44100',
              '-ac',
              '2',
              '-t',
              exactDur,
              '-movflags',
              '+faststart',
              '-y',
              outputMp4,
            ],
            90_000,
          );
          mp4Bytes = await readFile(outputMp4);
        } else if (cardPngReady) {
          await runFfmpeg([
            '-loop',
            '1',
            '-framerate',
            '24',
            '-i',
            cardPngPath,
            '-i',
            outputMp3,
            '-map',
            '0:v:0',
            '-map',
            '1:a:0',
            '-vf',
            'scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p',
            '-r',
            '24',
            '-c:v',
            'libx264',
            '-profile:v',
            'main',
            '-level',
            '3.1',
            '-tune',
            'stillimage',
            '-preset',
            'fast',
            '-crf',
            '26',
            '-pix_fmt',
            'yuv420p',
            '-c:a',
            'aac',
            '-b:a',
            '160k',
            '-ar',
            '44100',
            '-ac',
            '2',
            '-t',
            exactDur,
            '-movflags',
            '+faststart',
            '-y',
            outputMp4,
          ]);
          mp4Bytes = await readFile(outputMp4);
        }
      } catch (err) {
        console.warn(`[snippet] MP4 encode skipped for ${song.id}:`, err);
      }

      // 4. Upload immutable assets to R2 versions bucket under snippets/<songId>/<source>.*
      const prefix = `snippets/${song.id}/${source}`;
      const [mp3Url, mp4Url, jpgUrl] = await Promise.all([
        uploadToR2('versions', `${prefix}.mp3`, mp3Bytes, 'audio/mpeg', IMMUTABLE_CACHE),
        mp4Bytes
          ? uploadToR2('versions', `${prefix}.mp4`, mp4Bytes, 'video/mp4', IMMUTABLE_CACHE).catch(() => undefined)
          : Promise.resolve(undefined),
        jpgBytes
          ? uploadToR2('versions', `${prefix}.jpg`, jpgBytes, 'image/jpeg', IMMUTABLE_CACHE).catch(() => undefined)
          : Promise.resolve(undefined),
      ]);

      const snippet: Snippet = {
        url: mp3Url,
        ...(mp4Url ? { video: mp4Url } : {}),
        ...(jpgUrl ? { image: jpgUrl } : {}),
        start: bounds.start,
        end: bounds.end,
        duration: bounds.duration,
        peaks: highlight.peaks,
        source,
      };

      await updateSongSnippet(song.id, snippet);

      if (song.snippet && song.snippet.source !== source) {
        const oldAssets = [song.snippet.url, song.snippet.video, song.snippet.image].filter(
          (u): u is string => typeof u === 'string' && u.length > 0,
        );
        void Promise.allSettled(
          oldAssets.map((assetUrl) => {
            const parsed = parseR2Url(assetUrl);
            return parsed ? deleteFromR2(parsed.bucket, parsed.key) : Promise.resolve(false);
          }),
        );
      }

      return snippet;
    } finally {
      await rm(dir, { recursive: true, force: true }).catch(() => {});
    }
  });
}

export async function ensureSnippet(song: Song): Promise<Snippet | null> {
  if (!song.url) return null;
  const source = snippetSourceHash(song);
  if (song.snippet?.url && song.snippet.source === source) {
    return song.snippet;
  }
  return singleFlight(`snippet:extract:${song.id}`, () => extractSnippet(song.id));
}

function isSafeHttpCover(url?: string | null): string | null {
  if (!url || typeof url !== 'string') return null;
  const trimmed = url.trim();
  return /^https?:\/\//i.test(trimmed) ? trimmed : null;
}

/**
 * Resolves a strictly sanitized public snippet card for a published song.
 * NEVER exposes master song.url, stems[].url, or unpublished private drafts.
 */
export async function resolvePublicCard(
  identifier: { id?: string; creator?: string; slug?: string },
): Promise<Card | null> {
  let song: Song | null = null;
  if (identifier.id) {
    song = await getSongById(identifier.id);
    if (!song) {
      song = await getSongByTitleSlug(identifier.id, identifier.creator);
    }
  } else if (identifier.slug) {
    song = await getSongByTitleSlug(identifier.slug, identifier.creator);
    if (!song && identifier.slug.startsWith('sng-')) {
      song = await getSongById(identifier.slug);
    }
  }

  if (!song || !song.url || !isPublicInMode(song)) {
    return null;
  }

  const cacheKey = `snippet:card:${song.id}`;
  const cachedCard = await cacheGet<Card>(cacheKey, 15_000);
  const expectedSource = snippetSourceHash(song);
  if (cachedCard && cachedCard.snippet.source === expectedSource) {
    return cachedCard;
  }

  const [snippet, profile, stemRows] = await Promise.all([
    ensureSnippet(song),
    getWalletPair(song.creator).catch(() => null),
    listStemsBySong(song.id).catch(() => []),
  ]);

  if (!snippet || !snippet.url) return null;

  const creatorHandle = profile?.nickname?.trim() || null;
  const creatorLabel = creatorHandle ? `@${creatorHandle}` : shortAddress(song.creator);
  const available = new Set<'vocals' | 'drums' | 'bass' | 'other'>();
  for (const row of stemRows) {
    const clean = (row.name || '').trim().toLowerCase();
    if (SEPARATED_STEMS.has(clean) && row.url && parseR2Url(row.url)) {
      available.add(clean as 'vocals' | 'drums' | 'bass' | 'other');
    }
  }
  const orderedStems = (['vocals', 'drums', 'bass', 'other'] as const).filter((k) => available.has(k));
  const tags = (Array.isArray(song.genres) && song.genres.length ? song.genres : song.tags ?? [])
    .filter((t): t is string => typeof t === 'string' && t.trim().length > 0)
    .slice(0, 4);

  const card: Card = {
    id: song.id,
    title: song.title,
    creator: song.creator,
    creatorHandle,
    creatorLabel,
    cover: isSafeHttpCover(song.image) ?? snippet.image ?? null,
    tags,
    duration: typeof song.duration === 'number' && song.duration > 0 ? Math.round(song.duration) : 180,
    plays: song.plays ?? 0,
    likes: song.likes ?? 0,
    stems: orderedStems,
    snippet,
    songUrl: canonicalSongUrl(creatorHandle || song.creator, song.title, song.id),
    embedUrl: canonicalEmbedUrl(song.id),
  };

  await cacheSet(cacheKey, card, 120, 15_000);
  return card;
}

class Queue {
  private running = false;
  private loops: Promise<void>[] = [];
  private seedTimer: ReturnType<typeof setInterval> | null = null;

  start(): void {
    if (this.running || process.env.VITEST) return;
    this.running = true;
    void this.seedBackfill();
    this.seedTimer = setInterval(() => {
      void this.seedBackfill();
    }, SEED_INTERVAL_MS);
    this.seedTimer.unref?.();
    for (let i = 0; i < WORKER_CONCURRENCY; i++) {
      this.loops.push(this.workerLoop());
    }
  }

  async stop(): Promise<void> {
    this.running = false;
    if (this.seedTimer) {
      clearInterval(this.seedTimer);
      this.seedTimer = null;
    }
    await Promise.allSettled(this.loops);
    this.loops = [];
  }

  async enqueue(songId: string, options?: { priority?: 'urgent' | 'backfill'; force?: boolean }): Promise<boolean> {
    if (!songId || process.env.VITEST) return false;
    return enqueueSnippet(songId, options).catch(() => false);
  }

  private async seedBackfill(): Promise<void> {
    if (!this.running) return;
    try {
      const ids = await listSongsNeedingSnippet(40);
      for (const id of ids) {
        await enqueueSnippet(id, { priority: 'backfill' }).catch(() => {});
      }
    } catch (err) {
      console.warn('[snippet] Backfill seed skipped:', err);
    }
  }

  private async workerLoop(): Promise<void> {
    while (this.running) {
      let item: { songId: string; tier: 'urgent' | 'backfill'; force: boolean } | null = null;
      try {
        item = await dequeueSnippet();
      } catch {
        await new Promise((r) => setTimeout(r, IDLE_POLL_MS));
        continue;
      }
      if (!item) {
        await new Promise((r) => setTimeout(r, IDLE_POLL_MS));
        continue;
      }
      try {
        await extractSnippet(item.songId, { force: item.force });
      } catch (err) {
        console.warn(`[snippet] Extraction failed for ${item.songId}:`, err);
      } finally {
        await finishSnippet(item.songId);
      }
      if (item.tier === 'backfill' && this.running) {
        await new Promise((r) => setTimeout(r, BACKFILL_PACE_MS));
      }
    }
  }
}

export const snippetQueue = new Queue();
