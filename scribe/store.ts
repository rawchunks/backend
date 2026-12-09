import { getSongById } from '../databases/songs.js';
import type { Stem } from '../databases/schema/stems.js';
import type { LyricsAlignment, Take, TakeProvenance } from '../databases/schema/takes.js';
import { isValidAlignment } from './align.js';
import { cleanLanguageCode, isInstrumentalText } from './parse.js';

export type Status = 'ready' | 'instrumental' | 'empty';

export interface State {
  referenceLyrics: string;
  vocalLanguage?: string;
  alignment: LyricsAlignment | null;
  alignmentSource: 'vocals' | 'master' | null;
  alignmentAudioUrl: string | null;
  alignmentMasterUrl: string | null;
  recordStatus: Status | null;
  isInstrumental: boolean;
}

export function prioritizeTakes(takes: Take[]): Take[] {
  const seen = new Set<string>();
  const ordered: Take[] = [];
  for (const group of [
    takes.filter((t) => t.is_active),
    takes.filter((t) => t.task === 'text2music'),
    takes.filter((t) => t.task === 'extract'),
    takes,
  ]) {
    for (const t of group) {
      if (!seen.has(t.id)) {
        seen.add(t.id);
        ordered.push(t);
      }
    }
  }
  return ordered;
}

export function readStoredAlignment(takes: readonly Take[]): LyricsAlignment | null {
  for (const take of prioritizeTakes([...takes])) {
    const candidate = (take.provenance?.parameters as Record<string, any> | undefined)?.lyricsAlignment;
    if (isValidAlignment(candidate)) return candidate;
  }
  return null;
}

export function readStoredState(takes: Take[], preferredLanguage?: string): State {
  const ordered = prioritizeTakes(takes);
  let vocalLanguage = cleanLanguageCode(preferredLanguage);
  let referenceLyrics = '';
  let alignment: LyricsAlignment | null = null;
  let alignmentSource: 'vocals' | 'master' | null = null;
  let alignmentAudioUrl: string | null = null;
  let alignmentMasterUrl: string | null = null;
  let recordStatus: Status | null = null;
  let isInstrumental = false;

  for (const take of ordered) {
    const params = (take.provenance?.parameters ?? {}) as Record<string, any>;
    const submitted = (params.submitted ?? {}) as Record<string, any>;
    const resolved = (params.resolved ?? {}) as Record<string, any>;

    if (!vocalLanguage) {
      vocalLanguage = cleanLanguageCode(
        params.vocalLanguage ?? submitted.vocalLanguage ?? resolved.vocalLanguage ?? resolved.language,
      );
    }

    if (
      submitted.instrumental === true ||
      resolved.instrumental === true ||
      isInstrumentalText(take.lyrics)
    ) {
      isInstrumental = true;
    }

    if (!referenceLyrics) {
      const candidate = take.lyrics ?? submitted.lyrics ?? resolved.lyrics ?? params.lyrics;
      if (typeof candidate === 'string' && candidate.trim() && !isInstrumentalText(candidate)) {
        referenceLyrics = candidate.trim();
      }
    }

    if (!recordStatus) {
      const st = params.lyricsStatus;
      if (st === 'ready' || st === 'instrumental' || st === 'empty') {
        recordStatus = st;
      }
    }

    if (!alignment && isValidAlignment(params.lyricsAlignment) && typeof params.lyricsAlignmentAudioUrl === 'string') {
      alignment = params.lyricsAlignment;
      alignmentSource =
        params.lyricsAlignmentSource === 'vocals' || params.lyricsAlignmentSource === 'master'
          ? params.lyricsAlignmentSource
          : 'master';
      alignmentAudioUrl = params.lyricsAlignmentAudioUrl;
      alignmentMasterUrl =
        typeof params.lyricsAlignmentMasterUrl === 'string' && params.lyricsAlignmentMasterUrl.trim()
          ? params.lyricsAlignmentMasterUrl
          : null;
    }
  }

  if (referenceLyrics) isInstrumental = false;

  return {
    referenceLyrics,
    vocalLanguage,
    alignment,
    alignmentSource,
    alignmentAudioUrl,
    alignmentMasterUrl,
    recordStatus,
    isInstrumental,
  };
}

export async function resolveAudioTarget(
  songId: string,
  stems: Stem[],
  takes: Take[],
  explicitUrl?: string,
): Promise<{ url: string; source: 'vocals' | 'master'; vocalsStem?: Stem } | null> {
  const vocalsStem = stems.find((s) => s.name.toLowerCase() === 'vocals' && Boolean(s.url));
  if (vocalsStem?.url) {
    return { url: vocalsStem.url, source: 'vocals', vocalsStem };
  }
  if (explicitUrl) {
    return { url: explicitUrl, source: 'master' };
  }
  const masterStem =
    stems.find((s) => s.name.toLowerCase() === 'master' && Boolean(s.url)) ??
    stems.find((s) => Boolean(s.url));
  if (masterStem?.url) {
    return { url: masterStem.url, source: 'master' };
  }
  const ordered = prioritizeTakes(takes);
  const takeWithAudio = ordered.find((t) => Boolean(t.url));
  if (takeWithAudio?.url) {
    return { url: takeWithAudio.url, source: 'master' };
  }
  const song = await getSongById(songId).catch(() => null);
  return song?.url ? { url: song.url, source: 'master' } : null;
}

export function buildCanonicalProvenance(
  existing: TakeProvenance | null | undefined,
  songId: string,
  audioUrl: string,
  source: 'vocals' | 'master',
  status: Status,
  alignment: LyricsAlignment | null,
  vocalLanguage?: string,
  masterUrl?: string | null,
): TakeProvenance {
  const base: TakeProvenance = existing ?? {
    taskId: `scribe-${songId}`,
    sourceUrl: audioUrl,
    sourceTakeId: null,
    sourceDuration: null,
    target: 'stem',
    targetStemId: null,
    region: null,
    outputDuration: null,
    parameters: {},
  };
  const nextParameters: Record<string, unknown> = {
    ...(base.parameters ?? {}),
    ...(vocalLanguage ? { vocalLanguage } : {}),
    lyricsStatus: status,
    lyricsAlignmentSource: source,
    lyricsAlignmentAudioUrl: audioUrl,
  };
  if (masterUrl) {
    nextParameters.lyricsAlignmentMasterUrl = masterUrl;
  } else {
    delete nextParameters.lyricsAlignmentMasterUrl;
  }
  if (alignment) {
    nextParameters.lyricsAlignment = alignment;
  } else {
    delete nextParameters.lyricsAlignment;
  }
  return {
    ...base,
    parameters: nextParameters,
  };
}
