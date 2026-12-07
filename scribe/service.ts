import { enqueueScribe, isScribePending } from '../broker/queues.js';
import { withJobLock } from '../broker/valkey.js';
import { cacheGet, cacheSet } from '../databases/cache.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong, updateTakeLyrics } from '../databases/takes.js';
import type { LyricsAlignment } from '../databases/schema/takes.js';
import { readAudio } from '../storage/r2.js';
import { buildAlignedLyrics, buildScribeLyrics, toPublicAlignment } from './align.js';
import { callForcedAlignment, callScribe, prepareVocalStemWavForElevenLabs } from './client.js';
import { cleanLanguageCode, isInstrumentalText, parseLyrics } from './parse.js';
import {
  buildCanonicalProvenance,
  readStoredState,
  resolveAudioTarget,
  type Status,
} from './store.js';

const PUBLIC_CACHE_TTL_SEC = 3600;

interface Cached {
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

function publicCacheKey(songId: string): string {
  return `lyrics:public:${songId}`;
}

async function writePublicCache(songId: string, alignment: LyricsAlignment | null): Promise<void> {
  await cacheSet<Cached>(
    publicCacheKey(songId),
    { alignment, status: alignment ? 'cached' : 'none' },
    PUBLIC_CACHE_TTL_SEC,
    60_000,
  );
}

type Listener = (songId: string) => Promise<void> | void;
let lyricsUpdatedListeners: Set<Listener> | undefined;
let queueWake: (() => void) | null = null;

function getLyricsUpdatedListeners(): Set<Listener> {
  lyricsUpdatedListeners ??= new Set<Listener>();
  return lyricsUpdatedListeners;
}

export function registerQueueWake(fn: () => void): void {
  queueWake = fn;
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

async function enqueueUrgent(songId: string, force: boolean): Promise<void> {
  await enqueueScribe(songId, { priority: 'urgent', force }).catch(() => false);
  queueWake?.();
}

/**
 * Single authoritative reference-guided lyrics transcription & alignment pipeline.
 * Runs under a Valkey distributed lease (`lock:scribe:${songId}`):
 * 1. Automatic & extract modes -> ElevenLabs `scribe_v3` (`POST /v1/speech-to-text`)
 * 2. Explicit Editor `align` mode -> ElevenLabs Cue Forced Alignment (`POST /v1/forced-alignment`)
 */
export async function processSongLyrics(songId: string, options: Options = {}): Promise<Result | null> {
  const apiKey = process.env.ELEVENLABS_API_KEY?.trim();
  if (!apiKey) return null;

  return withJobLock(`scribe:${songId}`, async () => {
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

    const needsVocalsUpgrade = resolved.source === 'vocals' && stored.alignmentSource !== 'vocals';
    const audioChanged = stored.alignmentAudioUrl !== resolved.url;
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
      await writePublicCache(songId, toPublicAlignment(stored.alignment));
      return {
        lyrics: stored.referenceLyrics,
        vocalLanguage: languageCode ?? 'en',
        alignment: stored.alignment,
        status: stored.alignment ? 'cached' : 'none',
      };
    }

    const targets = takes.filter(
      (t) =>
        t.task === 'text2music' ||
        t.is_active ||
        (resolved.vocalsStem && t.stem_id === resolved.vocalsStem.id),
    );
    const takesToUpdate = targets.length > 0 ? targets : takes.slice(0, 1);

    if (stored.isInstrumental && !referenceLyrics && mode !== 'extract') {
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
            ),
          ),
        ),
      );
      await writePublicCache(songId, null);
      await notifyLyricsUpdated(songId);
      return { lyrics: '', vocalLanguage: languageCode ?? 'en', alignment: null, status: 'none' };
    }

    const parsed = parseLyrics(referenceLyrics);
    const loadedAudio = await readAudio(resolved.url);
    const wavBuffer = prepareVocalStemWavForElevenLabs(loadedAudio.buffer);
    const contentType = loadedAudio.contentType || 'audio/wav';

    let alignment: LyricsAlignment | null = null;
    let finalLyrics = referenceLyrics;
    let resolvedLang = languageCode;

    if (mode === 'align' && parsed.plainText.length > 0) {
      const aligned = await callForcedAlignment(apiKey, wavBuffer, contentType, parsed.plainText);
      if (aligned) {
        alignment = buildAlignedLyrics(parsed, aligned.characters, aligned.words);
      }
    } else {
      const transcribed = await callScribe(apiKey, wavBuffer, contentType, {
        languageCode,
        keyterms: parsed.keyterms,
      });
      if (transcribed) {
        resolvedLang = cleanLanguageCode(transcribed.language_code) ?? resolvedLang;
        const built = buildScribeLyrics(transcribed);
        alignment = built.alignment;
        if (!finalLyrics || mode === 'extract') {
          finalLyrics = built.lyrics || finalLyrics;
        }
      }
    }

    const recordStatus: Status = alignment ? 'ready' : 'empty';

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
          resolved.url,
          resolved.source,
          recordStatus,
          alignment,
          resolvedLang,
        );
        return updateTakeLyrics(take.id, songId, nextLyrics, nextProv);
      }),
    );

    await writePublicCache(songId, toPublicAlignment(alignment));
    await notifyLyricsUpdated(songId);

    return {
      lyrics: finalLyrics,
      vocalLanguage: resolvedLang ?? 'en',
      alignment,
      status: alignment ? 'cached' : 'none',
    };
  });
}

/**
 * Non-blocking public lyrics accessor backed by `valkeyCache` + canonical take provenance.
 * Never leaks `[bracketed]` directives to listeners; enqueues into `queue:scribe:urgent` only if missing.
 */
export async function getPublicLyrics(
  songId: string,
  preferredLanguage?: string,
): Promise<{ alignment: LyricsAlignment | null; status: 'cached' | 'transcribing' | 'none' }> {
  const hit = await cacheGet<Cached>(publicCacheKey(songId), 60_000);
  if (hit) return hit;

  const [takes, stems] = await Promise.all([listTakesBySong(songId), listStemsBySong(songId)]);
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

  const pending = await isScribePending(songId).catch(() => false);
  if (pending) {
    return { alignment: publicAlignment, status: 'transcribing' };
  }

  if (process.env.ELEVENLABS_API_KEY?.trim()) {
    const audio = await resolveAudioTarget(songId, stems, takes);
    if (audio?.url) {
      await enqueueUrgent(songId, needsVocalsUpgrade);
      return { alignment: publicAlignment, status: 'transcribing' };
    }
  }

  return publicAlignment
    ? { alignment: publicAlignment, status: 'cached' }
    : { alignment: null, status: 'none' };
}

/**
 * Non-blocking DAW Editor lyrics accessor preserving `[Section]` tags alongside timed lines.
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
  const [takes, stems] = await Promise.all([listTakesBySong(songId), listStemsBySong(songId)]);
  const stored = readStoredState(takes, preferredLanguage);
  const vocalLanguage = stored.vocalLanguage ?? cleanLanguageCode(preferredLanguage) ?? 'en';

  const hasVocalsStem = stems.some((s) => s.name.toLowerCase() === 'vocals' && Boolean(s.url));
  const needsVocalsUpgrade = hasVocalsStem && stored.alignmentSource !== 'vocals';

  if (stored.recordStatus === 'ready' && stored.alignment && !needsVocalsUpgrade) {
    return { lyrics: stored.referenceLyrics, vocalLanguage, alignment: stored.alignment, status: 'cached' };
  }

  if (stored.recordStatus === 'instrumental' || (stored.isInstrumental && !stored.referenceLyrics)) {
    return { lyrics: '', vocalLanguage, alignment: null, status: 'none' };
  }

  if (stored.recordStatus === 'empty' && !needsVocalsUpgrade) {
    return {
      lyrics: stored.referenceLyrics,
      vocalLanguage,
      alignment: null,
      status: stored.referenceLyrics ? 'cached' : 'none',
    };
  }

  const pendingStatus = stored.referenceLyrics ? 'aligning' : 'transcribing';
  const pending = await isScribePending(songId).catch(() => false);
  if (pending) {
    return { lyrics: stored.referenceLyrics, vocalLanguage, alignment: stored.alignment, status: pendingStatus };
  }

  if (process.env.ELEVENLABS_API_KEY?.trim()) {
    const audio = await resolveAudioTarget(songId, stems, takes);
    if (audio?.url) {
      await enqueueUrgent(songId, needsVocalsUpgrade);
      return { lyrics: stored.referenceLyrics, vocalLanguage, alignment: stored.alignment, status: pendingStatus };
    }
  }

  return {
    lyrics: stored.referenceLyrics,
    vocalLanguage,
    alignment: stored.alignment,
    status: stored.alignment || stored.referenceLyrics ? 'cached' : 'none',
  };
}
