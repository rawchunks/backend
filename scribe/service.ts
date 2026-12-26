import { createHash } from 'node:crypto';
import { isScribePending } from '../broker/queues.js';
import { withJobLock } from '../broker/valkey.js';
import { cacheGet, cacheSet, singleFlight } from '../databases/cache.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong, updateTakeLyrics } from '../databases/takes.js';
import type { LyricsAlignment } from '../databases/schema/takes.js';
import { readAudio, waitForInFlightAudio } from '../storage/r2.js';
import { buildAlignedLyrics, buildScribeLyrics, toPublicAlignment } from './align.js';
import { callForcedAlignment, callScribe, normalizeVocalAudioForElevenLabs } from './client.js';
import { cleanLanguageCode, isInstrumentalText, parseLyrics } from './parse.js';
import {
  buildCanonicalProvenance,
  readStoredState,
  resolveAudioTarget,
  type Status,
} from './store.js';

const LYRICS_CACHE_TTL_SEC = 3600;
const LYRICS_SHORT_CACHE_TTL_SEC = 60;
const LYRICS_L1_TTL_MS = 60_000;
const LYRICS_SHORT_L1_TTL_MS = 30_000;

interface CachedPublic {
  alignment: LyricsAlignment | null;
  status: 'cached' | 'none';
}

interface CachedEditor {
  lyrics: string;
  vocalLanguage: string;
  alignment: LyricsAlignment | null;
  status: 'cached' | 'none';
}

export interface Options {
  force?: boolean;
  mode?: 'auto' | 'align' | 'extract';
  lyrics?: string;
  languageCode?: string;
  audioUrl?: string;
}

export interface Result {
  lyrics: string;
  vocalLanguage: string;
  alignment: LyricsAlignment | null;
  status: 'cached' | 'none';
}

export function publicLyricsCacheKey(songId: string): string {
  return `lyrics:public:${songId}`;
}

export function editorLyricsCacheKey(songId: string): string {
  return `lyrics:editor:${songId}`;
}

async function writePublicCache(
  songId: string,
  alignment: LyricsAlignment | null,
  ttlSec = LYRICS_CACHE_TTL_SEC,
  l1TtlMs = LYRICS_L1_TTL_MS,
): Promise<void> {
  await cacheSet<CachedPublic>(
    publicLyricsCacheKey(songId),
    { alignment, status: alignment ? 'cached' : 'none' },
    ttlSec,
    l1TtlMs,
  );
}

async function writeEditorCache(
  songId: string,
  value: CachedEditor,
  ttlSec = LYRICS_CACHE_TTL_SEC,
  l1TtlMs = LYRICS_L1_TTL_MS,
): Promise<void> {
  await cacheSet<CachedEditor>(
    editorLyricsCacheKey(songId),
    value,
    ttlSec,
    l1TtlMs,
  );
}

type Listener = (songId: string) => Promise<void> | void;
let lyricsUpdatedListeners: Set<Listener> | undefined;
let queueWake: (() => void) | null = null;
const inFlightJobs = new Map<string, Promise<Result | null>>();

function getLyricsUpdatedListeners(): Set<Listener> {
  lyricsUpdatedListeners ??= new Set<Listener>();
  return lyricsUpdatedListeners;
}

export function registerQueueWake(fn: () => void): void {
  queueWake = fn;
}

export function wakeScribeQueue(): void {
  queueWake?.();
}

export function onLyricsUpdated(listener: Listener): () => void {
  const set = getLyricsUpdatedListeners();
  set.add(listener);
  return () => {
    set.delete(listener);
  };
}

async function notifyLyricsUpdated(songId: string): Promise<void> {
  const set = getLyricsUpdatedListeners();
  if (set.size === 0) return;
  await Promise.allSettled(Array.from(set, (listener) => Promise.resolve(listener(songId))));
}

function buildJobCoalesceKey(songId: string, options: Options): string {
  const mode = options.mode ?? 'auto';
  const trimmedLyrics = typeof options.lyrics === 'string' ? options.lyrics.trim() : '';
  const lyricsHash = trimmedLyrics
    ? createHash('sha256').update(trimmedLyrics).digest('hex').slice(0, 16)
    : 'stored';
  const lang = cleanLanguageCode(options.languageCode) ?? '';
  const audio = options.audioUrl?.trim() ?? '';
  return `${songId}:${mode}:${lyricsHash}:${lang}:${audio}`;
}

/**
 * Resolves audio directly for ElevenLabs Cue / Scribe: uses an already-persisted `vocals` stem
 * when present, or the song's `master` mix directly (no on-demand GPU separation or fallback).
 */
async function resolveAlignmentAudio(
  resolved: { url: string; source: 'vocals' | 'master' },
): Promise<{
  buffer: Buffer;
  contentType: string;
  audioUrl: string;
  source: 'vocals' | 'master';
  masterUrl: string | null;
}> {
  try {
    await waitForInFlightAudio(resolved.url);
  } catch (waitErr) {
    console.warn(`[Scribe] waitForInFlightAudio warning for ${resolved.url}:`, waitErr);
  }
  const loaded = await readAudio(resolved.url);
  return {
    buffer: loaded.buffer,
    contentType: loaded.contentType || 'audio/wav',
    audioUrl: resolved.url,
    source: resolved.source,
    masterUrl: resolved.source === 'master' ? resolved.url : null,
  };
}

/**
 * Single authoritative reference-guided lyrics transcription & alignment pipeline.
 * Runs under a Valkey distributed lease (`lock:scribe:${songId}`), coalescing duplicate
 * in-flight `(songId, mode, lyricsHash)` calls:
 * 1. `auto` / `align` with non-empty songwriter lyrics -> ElevenLabs Cue Forced Alignment (`/v1/forced-alignment`)
 * 2. Empty lyrics or explicit `extract` mode -> ElevenLabs `scribe_v3` (`/v1/speech-to-text`)
 * Reuses an existing `vocals` stem if present, otherwise aligns directly against the `master` mix.
 */
export async function processSongLyrics(songId: string, options: Options = {}): Promise<Result | null> {
  const apiKey = process.env.ELEVENLABS_API_KEY?.trim();
  if (!apiKey) return null;

  const jobKey = buildJobCoalesceKey(songId, options);
  const activeJob = inFlightJobs.get(jobKey);
  if (activeJob) return activeJob;

  const jobPromise = withJobLock(`scribe:${songId}`, async (assertLease) => {
    await assertLease();
    const [takes, stems] = await Promise.all([listTakesBySong(songId), listStemsBySong(songId)]);
    const stored = readStoredState(takes, options.languageCode);
    const resolved = await resolveAudioTarget(songId, stems, takes, options.audioUrl);
    if (!resolved) return null;

    const explicitLyrics =
      typeof options.lyrics === 'string' && options.lyrics.trim() && !isInstrumentalText(options.lyrics)
        ? options.lyrics.trim()
        : '';
    const referenceLyrics = explicitLyrics || stored.referenceLyrics;
    const mode = options.mode ?? 'auto';
    const languageCode = cleanLanguageCode(options.languageCode) ?? stored.vocalLanguage;

    const needsVocalsUpgrade =
      resolved.source === 'vocals' &&
      stored.recordStatus !== 'instrumental' &&
      stored.alignmentSource !== 'vocals';
    const audioChanged =
      resolved.source === 'vocals'
        ? stored.alignmentAudioUrl !== resolved.url
        : stored.alignmentAudioUrl !== resolved.url && stored.alignmentMasterUrl !== resolved.url;
    const isUpToDate =
      !options.force &&
      !explicitLyrics &&
      mode === 'auto' &&
      !needsVocalsUpgrade &&
      !audioChanged &&
      (stored.recordStatus === 'ready' ||
        stored.recordStatus === 'instrumental' ||
        stored.recordStatus === 'empty');

    if (isUpToDate) {
      const result: Result = {
        lyrics: stored.referenceLyrics,
        vocalLanguage: languageCode ?? 'en',
        alignment: stored.alignment,
        status: stored.alignment ? 'cached' : 'none',
      };
      await Promise.all([
        writePublicCache(songId, toPublicAlignment(stored.alignment)),
        writeEditorCache(songId, result),
      ]);
      return result;
    }

    const targets = takes.filter(
      (t) =>
        t.task === 'text2music' ||
        t.is_active ||
        (resolved.vocalsStem && t.stem_id === resolved.vocalsStem.id),
    );
    const takesToUpdate = targets.length > 0 ? targets : takes.slice(0, 1);

    if (stored.isInstrumental && !referenceLyrics && mode !== 'extract') {
      await assertLease();
      await Promise.all(
        takesToUpdate.map((take) =>
          updateTakeLyrics(
            take.id,
            songId,
            take.lyrics ?? '[Instrumental]',
            buildCanonicalProvenance(
              take.provenance,
              songId,
              resolved.url,
              resolved.source,
              'instrumental',
              null,
              languageCode,
              resolved.source === 'master' ? resolved.url : null,
            ),
          ),
        ),
      );
      const result: Result = { lyrics: '', vocalLanguage: languageCode ?? 'en', alignment: null, status: 'none' };
      await Promise.all([
        writePublicCache(songId, null),
        writeEditorCache(songId, result),
      ]);
      await notifyLyricsUpdated(songId);
      return result;
    }

    const parsed = parseLyrics(referenceLyrics);
    const vocal = await resolveAlignmentAudio(resolved);
    const prepared = await normalizeVocalAudioForElevenLabs(vocal.buffer, vocal.contentType);
    const wavBuffer = prepared.buffer;
    const contentType = prepared.contentType;

    let alignment: LyricsAlignment | null = null;
    let finalLyrics = referenceLyrics;
    let resolvedLang = languageCode;
    let verifiedResponse = false;

    if (mode !== 'extract' && parsed.plainText.length > 0) {
      const aligned = await callForcedAlignment(apiKey, wavBuffer, contentType, parsed.plainText);
      if (aligned) {
        verifiedResponse = true;
        alignment = buildAlignedLyrics(parsed, aligned.characters, aligned.words);
      }
    } else {
      const transcribed = await callScribe(apiKey, wavBuffer, contentType, {
        languageCode,
        keyterms: parsed.keyterms,
      });
      if (transcribed) {
        verifiedResponse = true;
        resolvedLang = cleanLanguageCode(transcribed.language_code) ?? resolvedLang;
        const built = buildScribeLyrics(transcribed);
        alignment = built.alignment;
        if (!finalLyrics || mode === 'extract') {
          finalLyrics = built.lyrics || finalLyrics;
        }
      }
    }

    if (!verifiedResponse) {
      const result: Result = {
        lyrics: finalLyrics,
        vocalLanguage: resolvedLang ?? 'en',
        alignment: stored.alignment,
        status: stored.alignment ? 'cached' : 'none',
      };
      return result;
    }

    const recordStatus: Status = alignment ? 'ready' : 'empty';

    await assertLease();
    await Promise.all(
      takesToUpdate.map((take) => {
        const nextLyrics =
          explicitLyrics || mode === 'extract'
            ? finalLyrics || take.lyrics || null
            : take.lyrics?.trim() && !isInstrumentalText(take.lyrics)
              ? take.lyrics
              : finalLyrics || take.lyrics || null;
        const nextProv = buildCanonicalProvenance(
          take.provenance,
          songId,
          vocal.audioUrl,
          vocal.source,
          recordStatus,
          alignment,
          resolvedLang,
          vocal.masterUrl,
        );
        return updateTakeLyrics(take.id, songId, nextLyrics, nextProv);
      }),
    );

    const result: Result = {
      lyrics: finalLyrics,
      vocalLanguage: resolvedLang ?? 'en',
      alignment,
      status: alignment ? 'cached' : 'none',
    };
    await Promise.all([
      writePublicCache(songId, toPublicAlignment(alignment)),
      writeEditorCache(songId, result),
    ]);
    await notifyLyricsUpdated(songId);

    return result;
  }).finally(() => {
    if (inFlightJobs.get(jobKey) === jobPromise) {
      inFlightJobs.delete(jobKey);
    }
  });

  inFlightJobs.set(jobKey, jobPromise);
  return jobPromise;
}

/**
 * Non-blocking public lyrics accessor backed by `valkeyCache` + canonical take provenance.
 * Never leaks `[bracketed]` directives to listeners; enqueues into `queue:scribe:urgent` only if missing.
 */
export async function getPublicLyrics(
  songId: string,
  preferredLanguage?: string,
): Promise<{ alignment: LyricsAlignment | null; status: 'cached' | 'transcribing' | 'none' }> {
  const hit = await cacheGet<CachedPublic>(publicLyricsCacheKey(songId), LYRICS_L1_TTL_MS);
  if (hit) return hit;

  return singleFlight(`sf:lyrics:public:${songId}`, async () => {
    const [takes, stems, pending] = await Promise.all([
      listTakesBySong(songId),
      listStemsBySong(songId),
      isScribePending(songId).catch((err) => {
        console.warn('[Scribe] Failed to check pending lyrics job:', songId, err instanceof Error ? err.message : err);
        return false;
      }),
    ]);
    const stored = readStoredState(takes, preferredLanguage);
    const publicAlignment = toPublicAlignment(stored.alignment);

    const hasVocalsStem = stems.some((s) => s.name.toLowerCase() === 'vocals' && Boolean(s.url));
    const needsVocalsUpgrade = hasVocalsStem && stored.alignmentSource !== 'vocals';

    if (stored.recordStatus === 'ready' && publicAlignment && !needsVocalsUpgrade) {
      await writePublicCache(songId, publicAlignment);
      return { alignment: publicAlignment, status: 'cached' };
    }

    if (
      stored.recordStatus === 'instrumental' ||
      stored.recordStatus === 'empty' ||
      (stored.isInstrumental && !stored.referenceLyrics)
    ) {
      await writePublicCache(songId, null);
      return { alignment: null, status: 'none' };
    }

    if (pending) {
      queueWake?.();
      return { alignment: publicAlignment, status: 'transcribing' };
    }

    // Never trigger unauthenticated GPU/transcription work from public GET;
    // cache the resolved state with a bounded TTL so repeat GETs avoid DB round-trips.
    const ttlSec = needsVocalsUpgrade ? LYRICS_SHORT_CACHE_TTL_SEC : LYRICS_CACHE_TTL_SEC;
    const l1TtlMs = needsVocalsUpgrade ? LYRICS_SHORT_L1_TTL_MS : LYRICS_L1_TTL_MS;
    await writePublicCache(songId, publicAlignment, ttlSec, l1TtlMs);
    return publicAlignment
      ? { alignment: publicAlignment, status: 'cached' }
      : { alignment: null, status: 'none' };
  });
}

/**
 * Non-blocking DAW Editor lyrics accessor backed by `valkeyCache` (`lyrics:editor:${songId}`),
 * preserving `[Section]` tags alongside timed lines.
 */
export async function getEditorLyrics(
  songId: string,
  preferredLanguage?: string,
): Promise<{
  lyrics: string;
  vocalLanguage: string;
  alignment: LyricsAlignment | null;
  status: 'cached' | 'transcribing' | 'aligning' | 'none';
}> {
  const hit = await cacheGet<CachedEditor>(editorLyricsCacheKey(songId), LYRICS_L1_TTL_MS);
  if (hit) return hit;

  return singleFlight(`sf:lyrics:editor:${songId}`, async () => {
    const [takes, stems, pending] = await Promise.all([
      listTakesBySong(songId),
      listStemsBySong(songId),
      isScribePending(songId).catch((err) => {
        console.warn('[Scribe] Failed to check pending editor lyrics job:', songId, err instanceof Error ? err.message : err);
        return false;
      }),
    ]);
    const stored = readStoredState(takes, preferredLanguage);
    const vocalLanguage = stored.vocalLanguage ?? cleanLanguageCode(preferredLanguage) ?? 'en';

    const hasVocalsStem = stems.some((s) => s.name.toLowerCase() === 'vocals' && Boolean(s.url));
    const needsVocalsUpgrade = hasVocalsStem && stored.alignmentSource !== 'vocals';

    if (stored.recordStatus === 'ready' && stored.alignment && !needsVocalsUpgrade) {
      const result: CachedEditor = {
        lyrics: stored.referenceLyrics,
        vocalLanguage,
        alignment: stored.alignment,
        status: 'cached',
      };
      await writeEditorCache(songId, result);
      return result;
    }

    if (stored.recordStatus === 'instrumental' || (stored.isInstrumental && !stored.referenceLyrics)) {
      const result: CachedEditor = { lyrics: '', vocalLanguage, alignment: null, status: 'none' };
      await writeEditorCache(songId, result);
      return result;
    }

    if (stored.recordStatus === 'empty' && !needsVocalsUpgrade) {
      const result: CachedEditor = {
        lyrics: stored.referenceLyrics,
        vocalLanguage,
        alignment: null,
        status: stored.referenceLyrics ? 'cached' : 'none',
      };
      await writeEditorCache(songId, result);
      return result;
    }

    const pendingStatus = stored.referenceLyrics ? 'aligning' : 'transcribing';
    if (pending) {
      queueWake?.();
      return { lyrics: stored.referenceLyrics, vocalLanguage, alignment: stored.alignment, status: pendingStatus };
    }

    const result: CachedEditor = {
      lyrics: stored.referenceLyrics,
      vocalLanguage,
      alignment: stored.alignment,
      status: stored.alignment || stored.referenceLyrics ? 'cached' : 'none',
    };
    const ttlSec = needsVocalsUpgrade ? LYRICS_SHORT_CACHE_TTL_SEC : LYRICS_CACHE_TTL_SEC;
    const l1TtlMs = needsVocalsUpgrade ? LYRICS_SHORT_L1_TTL_MS : LYRICS_L1_TTL_MS;
    await writeEditorCache(songId, result, ttlSec, l1TtlMs);
    return result;
  });
}
