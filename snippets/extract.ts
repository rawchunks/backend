import { createHash } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { withJobLock } from '../broker/valkey.js';
import { shortAddress } from '../databases/address.js';
import type { Snippet, Song } from '../databases/schema/songs.js';
import { getSongById, updateSongSnippet } from '../databases/songs.js';
import { listTakesBySong } from '../databases/takes.js';
import { getWalletPair } from '../databases/users.js';
import { analyzeHighlight, type Cue } from '../editing/analysis.js';
import { runFfmpeg } from '../editing/process.js';
import { readStoredAlignment } from '../scribe/store.js';
import { deleteFromR2, parseR2Url } from '../storage/bucket.js';
import { readAudio, uploadToR2 } from '../storage/r2.js';
import { renderSnippetCardPng } from './card.js';

const APP_ORIGIN = (process.env.APP_BASE_URL || 'https://app.rawchunks.space').replace(/\/+$/, '');
const TARGET_SECONDS = 18.0;
const IMMUTABLE_CACHE = 'public, max-age=31536000, immutable';
const CHORUS_MARKERS = ['chorus', 'hook', 'drop', 'refrain'];
const MP4_SCALE_FILTER =
  'scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p';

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

export function canonicalSongUrl(creatorSlug: string, title: string, songId: string): string {
  const cSlug = toUrlSlug(creatorSlug);
  const tSlug = toUrlSlug(title || songId);
  if (cSlug && tSlug) return `${APP_ORIGIN}/${cSlug}/${tSlug}`;
  return `${APP_ORIGIN}/market`;
}

export function canonicalEmbedUrl(songId: string): string {
  return `${APP_ORIGIN}/embed/${encodeURIComponent(songId)}`;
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

function resolveOwnedUrl(url?: string | null): string | null {
  if (!url || typeof url !== 'string') return null;
  const trimmed = url.trim();
  return trimmed && parseR2Url(trimmed) ? trimmed : null;
}

async function renderCoverThumb(inputArgs: string[], outputPath: string): Promise<boolean> {
  try {
    await runFfmpeg(
      [
        ...inputArgs,
        '-frames:v',
        '1',
        '-vf',
        'scale=300:300:force_original_aspect_ratio=increase,crop=300:300',
        '-q:v',
        '4',
        '-y',
        outputPath,
      ],
      { timeoutMs: 45_000 },
    );
    return true;
  } catch {
    return false;
  }
}

function buildMp4Args(
  videoInputArgs: string[],
  videoCodecExtra: string[],
  outputMp3: string,
  exactDur: string,
  outputMp4: string,
): string[] {
  return [
    ...videoInputArgs,
    '-i',
    outputMp3,
    '-map',
    '0:v:0',
    '-map',
    '1:a:0',
    '-vf',
    MP4_SCALE_FILTER,
    '-r',
    '24',
    '-c:v',
    'libx264',
    '-profile:v',
    'main',
    '-level',
    '3.1',
    ...videoCodecExtra,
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
  ];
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
        await runFfmpeg(
          ['-i', cardPngPath, '-frames:v', '1', '-q:v', '3', '-y', cardJpgPath],
          { timeoutMs: 45_000 },
        );
        jpgBytes = await readFile(cardJpgPath);
      } catch (err) {
        console.warn(`[snippet] OG card render skipped for ${song.id}:`, err);
      }

      const ownedCoverUrl = resolveOwnedUrl(song.image);
      let coverReady = ownedCoverUrl
        ? await renderCoverThumb(['-rw_timeout', '15000000', '-i', ownedCoverUrl], coverJpgPath)
        : false;
      if (!coverReady && cardPngReady) {
        coverReady = await renderCoverThumb(['-i', cardPngPath], coverJpgPath);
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
      await runFfmpeg(mp3Args, { timeoutMs: 45_000 });
      const mp3Bytes = await readFile(outputMp3);

      // 3. Encode universal 1280x720 H.264 Main@L3.1 yuv420p 24fps + AAC MP4 for Discord inline playback.
      //    Streams any attached song.video directly from R2 over HTTPS (no file-size cap, no RAM buffering);
      //    when no song.video exists yet, encodes from RGB card.png (and re-extracts automatically if a video is attached later).
      let mp4Bytes: Buffer | null = null;
      const ownedVideoUrl = resolveOwnedUrl(song.video);
      try {
        if (ownedVideoUrl) {
          await runFfmpeg(
            buildMp4Args(
              ['-rw_timeout', '30000000', '-ss', String(bounds.start), '-t', exactDur, '-i', ownedVideoUrl],
              ['-preset', 'fast', '-crf', '24', '-maxrate', '900k', '-bufsize', '1800k'],
              outputMp3,
              exactDur,
              outputMp4,
            ),
            { timeoutMs: 90_000 },
          );
          mp4Bytes = await readFile(outputMp4);
        } else if (cardPngReady) {
          await runFfmpeg(
            buildMp4Args(
              ['-loop', '1', '-framerate', '24', '-i', cardPngPath],
              ['-tune', 'stillimage', '-preset', 'fast', '-crf', '26'],
              outputMp3,
              exactDur,
              outputMp4,
            ),
            { timeoutMs: 45_000 },
          );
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
