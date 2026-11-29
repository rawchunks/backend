import { createHash, randomUUID } from 'node:crypto';
import { z } from 'zod';
import { getTaskContext, setTaskContext, withJobLock } from '../broker/valkey.js';
import { client, refinementShift, type Release } from '../generation/client.js';
import { getSongById } from '../databases/songs.js';
import { createTake, activateTake, listTakesBySong, getTakeById, deleteTake } from '../databases/takes.js';
import type { TakeProvenance } from '../databases/schema/takes.js';
import { createStem, createStemsBatch, updateStemMixer, listStemsBySong } from '../databases/stems.js';
import { createCommit, listCommitsBySong } from '../databases/commits.js';
import { filterInFlightUrls, getR2Url, persistAudioToR2, playableUrl, readAudio, stageToR2, uploadToR2, waitForInFlightAudio } from '../storage/r2.js';
import { composeEdit, decodeWave, insertGapWave, matchLoudness, mixWaves, readWave, sliceWave, silentWave, getInMemoryPeaks } from './audio.js';
import { peekCachedRhythm } from './analysis.js';
import { resolveVoice, applyVoiceTrigger } from '../voice/service.js';
import { scribeQueue, readStoredAlignment } from '../scribe/service.js';
import { COMPLETE_PRESETS, partitionSongTags } from '../options.js';

function canonicalAudioUrl(rawUrl: string): string {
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

function presentAudio(url: string, inFlight?: ReadonlySet<string>): string {
  return playableUrl(url, '/api/editing/audio', inFlight);
}

function presentItem<T extends { url?: string | null }>(item: T, inFlight?: ReadonlySet<string>): T {
  if (!item?.url) return item;
  const peaks = getInMemoryPeaks(item.url);
  const url = presentAudio(item.url, inFlight);
  if (url === item.url && !peaks) return item;
  return { ...item, url, ...(peaks ? { peaks } : {}) };
}

const stemsListeners = new Set<(songId: string) => void>();
export function onStemsUpdated(fn: (songId: string) => void): () => void {
  stemsListeners.add(fn);
  return () => { stemsListeners.delete(fn); };
}

export interface Edit {
  songId: string;
  stemId?: string;
  sourceTakeId?: string;
  userAddress: string;
  task: 'edit' | 'lego' | 'complete' | 'extend' | 'remix' | 'extract';
  prompt?: string;
  lyrics?: string;
  seed?: number;
  bpm?: number;
  keyScale?: string;
  timeSignature?: string;
  vocalLanguage?: string;
  editStart?: number;
  editEnd?: number;
  editMode?: 'conservative' | 'balanced' | 'aggressive';
  editStrength?: number;
  editLatentCrossfadeFrames?: number;
  editCrossfadeSec?: number;
  globalCaption?: string;
  trackName?: string;
  trackClasses?: string[];
  legoContextTrackIds?: string[];
  audioDuration?: number;
  remixStrength?: number;
  remixMode?: 'style' | 'preserve';
  srcAudioUrl?: string;
  voiceId?: string;
  voiceMode?: 'reference' | 'trained';
  voiceCoverStrength?: number;
  refAudioUrl?: string;
  modelQuality?: 'turbo' | 'sft' | 'base';
  modelVariant?: 'turbo' | 'sft' | 'base';
}

export interface Merge {
  takeIds: string[];
  layerNames?: string[];
  placements?: { takeId: string; shift: number }[];
  region: { start: number; end: number };
  audioOffset?: number;
  original: boolean;
  commitId: string | null;
  srcAudioUrl: string;
}

interface Context {
  kind: 'edit';
  dispatch?: Release | { src_audio_path: string; stem_type: string };
  dispatched?: boolean;
  workerTaskId?: string;
  params: Edit;
  model: string;
  provenance?: TakeProvenance;
  rawUrl?: string;
  audioUrl?: string;
  stem?: any;
  take?: any;
  commit?: any;
  nextTake?: number;
  stems?: Record<string, string>;
  extracted?: any[];
  extractedTakes?: boolean[];
  result?: any;
}

const taskSchema = z.enum(['edit', 'lego', 'complete', 'extend', 'remix', 'extract']);
const modelSchema = z.enum(['turbo', 'sft', 'base']);
const editSchema = z.object({
  songId: z.string().min(1), stemId: z.string().optional(), sourceTakeId: z.string().optional(), userAddress: z.string().min(1), task: taskSchema,
  prompt: z.string().optional(), lyrics: z.string().optional(), srcAudioUrl: z.string().refine((value) => !/^[a-z][a-z\d+.-]*:/i.test(value) || /^https?:\/\//i.test(value)).optional(),
  seed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(), bpm: z.number().finite().min(30).max(300).optional(), keyScale: z.string().optional(), timeSignature: z.string().optional(), vocalLanguage: z.string().optional(),
  modelQuality: modelSchema.optional(), modelVariant: modelSchema.optional(),
  editStart: z.number().finite().min(0).optional(), editEnd: z.number().finite().min(0).optional(),
  editMode: z.enum(['conservative', 'balanced', 'aggressive']).optional(), editStrength: z.number().finite().min(0).max(1).optional(),
  editLatentCrossfadeFrames: z.number().finite().int().min(0).optional(), editCrossfadeSec: z.number().finite().min(0).optional(),
  audioDuration: z.number().finite().min(5).optional(), remixStrength: z.number().finite().min(0).max(1).optional(), remixMode: z.enum(['style', 'preserve']).optional(),
  globalCaption: z.string().optional(), trackName: z.string().optional(), trackClasses: z.array(z.string()).optional(), legoContextTrackIds: z.array(z.string()).optional(),
  voiceId: z.string().min(1).optional(), voiceMode: z.enum(['reference', 'trained']).optional(), voiceCoverStrength: z.number().finite().min(0).max(1).optional(),
  refAudioUrl: z.string().refine((value) => !/^[a-z][a-z\d+.-]*:/i.test(value) || /^https?:\/\//i.test(value)).optional(),
});

function cleanText(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  if (!trimmed || trimmed.toLowerCase() === 'n/a') return undefined;
  return trimmed;
}

function cleanBpm(value: unknown): number | undefined {
  if (typeof value === 'number') return Number.isFinite(value) && value >= 30 && value <= 300 ? value : undefined;
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (!trimmed || trimmed.toLowerCase() === 'n/a') return undefined;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) && parsed >= 30 && parsed <= 300 ? parsed : undefined;
  }
  return undefined;
}

function buildSongStyleDNA(parts: Array<string | undefined | null>, maxChars = 180): string {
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

function mergeStylePrompt(userPrompt: string, songStyleDNA: string, maxChars = 220): string {
  const cleanUser = userPrompt.trim();
  const cleanDNA = songStyleDNA.trim();
  if (!cleanUser) return cleanDNA;
  if (!cleanDNA) return cleanUser;
  if (cleanUser.toLowerCase().includes(cleanDNA.toLowerCase())) return cleanUser;
  const combined = `${cleanUser}. Style: ${cleanDNA}`;
  return combined.length <= maxChars ? combined : combined.slice(0, maxChars).replace(/,\s*[^,]*$/, '').trim();
}

function sliceWindowLyrics(takes: any[], fullLyrics: string, startSec: number, endSec: number, fullDuration: number): string {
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

function failure(message: string, statusCode = 400): Error {
  return Object.assign(new Error(message), { statusCode });
}

function identity(songId: string, taskId: string): string {
  return createHash('sha256').update(`${songId}:${taskId}`).digest('hex');
}

function address(value: string): string {
  return value.startsWith('0x') ? value.toLowerCase() : value;
}

function nextTake(takes: Array<{ take_number: number }>): number {
  return Math.max(0, ...takes.map((take) => Number.isInteger(take.take_number) && take.take_number > 0 ? take.take_number : 0)) + 1;
}

async function guarded<T>(assertLease: () => Promise<void>, operation: () => Promise<T>): Promise<T> {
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

export class Service {
  async extractSection(params: { songId: string; stemId?: string; sourceTakeId?: string; srcAudioUrl?: string; userAddress: string; start: number; end: number }) {
    return withJobLock(`song:${params.songId}`, async assertLease => {
      const song = await getSongById(params.songId);
      if (!song) throw failure('Song not found', 404);
      const stems = await listStemsBySong(song.id);
      const stem = params.stemId ? stems.find(stem => stem.id === params.stemId) : stems.find(stem => stem.name.toLowerCase() === 'master');
      if (params.stemId && !stem) throw failure('Stem does not belong to the song', 409);
      const takes = await listTakesBySong(song.id);
      const sourceTake = (params.sourceTakeId ? takes.find(take => take.id === params.sourceTakeId) : undefined)
        ?? takes.find(take => take.is_active && take.stem_id === (stem?.id ?? null));
      const sourceUrl = params.srcAudioUrl ?? sourceTake?.url ?? stem?.url ?? song.url;
      const source = await decodeWave((await readAudio(sourceUrl)).buffer);
      const region = { start: params.start, end: params.end };
      const section = sliceWave(source, region);
      const id = randomUUID();
      const url = await guarded(assertLease, () => uploadToR2('versions', `sections/${id}.wav`, section, 'audio/wav'));
      const take = await guarded(assertLease, () => createTake({
        id, song_id: song.id, stem_id: stem?.id ?? null, take_number: nextTake(takes), model: 'slice', task: 'extract', url, is_active: false,
        editing_start: region.start, editing_end: region.end,
        provenance: { taskId: id, sourceUrl, sourceTakeId: sourceTake?.id ?? null, sourceDuration: readWave(source).duration, outputDuration: readWave(section).duration, audioOffset: 0, target: !stem || stem.name.toLowerCase() === 'master' ? 'master' : 'stem', targetStemId: stem?.id ?? null, region, parameters: params },
      }));
      return { success: true, take };
    });
  }

  async sliceSection(params: { songId: string; stemId?: string; sourceTakeId?: string; srcAudioUrl?: string; userAddress: string; start: number; end: number }) {
    return this.extractSection(params);
  }

  async createCommitSnapshot(params: { songId: string; message: string; userAddress: string; timelineSnapshot?: any }) {
    return withJobLock(`song:${params.songId}`, async (assertLease) => {
      const stems = await listStemsBySong(params.songId);
      const takes = await listTakesBySong(params.songId);
      const commits = await listCommitsBySong(params.songId);
      const commit = await guarded(assertLease, () => createCommit({
        id: `commit-${randomUUID()}`, song_id: params.songId, user_address: address(params.userAddress), parent_commit_id: commits[0]?.id ?? null,
        message: params.message, timeline_snapshot: params.timelineSnapshot ?? { stems, activeTakeId: takes.find((take) => take.is_active)?.id ?? null, takesCount: takes.length, timestamp: new Date().toISOString() },
      }));
      return { success: true, commit };
    });
  }

  async separateStems(params: { songId: string; stemType?: string; srcAudioUrl?: string; userAddress?: string }): Promise<any> {
    const DEMUCS_STEMS = new Set(['all', 'vocals', 'drums', 'bass', 'other', 'instrumental']);
    const requestedStem = (params.stemType || 'all').trim().toLowerCase();
    const song = await getSongById(params.songId);
    if (!song) throw failure(`Song ${params.songId} not found`, 404);
    const srcAudio = params.srcAudioUrl || song.url;
    if (!srcAudio) throw failure(`No audio source available for song ${params.songId}`);
    const userAddress = params.userAddress || song.creator;
    if (!userAddress) throw failure(`User address or song creator is required to record separation for song ${params.songId}`);
    if (!DEMUCS_STEMS.has(requestedStem)) {
      return this.dispatchEditTask({
        songId: params.songId,
        userAddress,
        task: 'extract',
        trackName: requestedStem,
        srcAudioUrl: srcAudio,
        modelQuality: 'base',
      });
    }
    const operationId = `sep-${randomUUID()}`;
    const payload = { src_audio_path: srcAudio, stem_type: requestedStem };
    const ctx: Context = { kind: 'edit', params: { songId: params.songId, userAddress, task: 'extract', srcAudioUrl: srcAudio }, model: 'demucs-htdemucs', dispatch: payload, dispatched: true };
    await setTaskContext(operationId, ctx);
    const response = await client.separate(payload, { idempotencyKey: operationId });
    const taskId = response.task_id || operationId;
    if (response.status === 'ready') {
      const stems = Object.fromEntries(Object.entries(response.stems ?? {}).filter((entry): entry is [string, string] => typeof entry[1] === 'string' && !!entry[1]));
      if (!Object.keys(stems).length) throw failure('Separation completed without valid stems', 502);
      ctx.stems = stems;
    } else if (response.status === 'error') ctx.result = { taskId, status: 'error', progress: 0, songId: params.songId, task: 'extract' };
    if (taskId !== operationId || ctx.stems || ctx.result) {
      await withJobLock(`task:${taskId}`, async (assertLease) => {
        if (taskId !== operationId && await getTaskContext(taskId)) throw failure('Worker returned an already bound task identifier', 502);
        await guarded(assertLease, () => setTaskContext(taskId, ctx, { terminal: !!ctx.result }));
      });
      if (taskId !== operationId) await setTaskContext(operationId, { ...ctx, workerTaskId: taskId }, { terminal: true });
    }
    if (response.status !== 'ready') return { taskId, status: response.status, songId: params.songId, task: 'extract' };
    return { ...await this.finalizeEditResult({ ...ctx.params, taskId }), taskId, songId: params.songId, task: 'extract' };
  }

  async isolateStems(params: { songId: string; stemType?: string; srcAudioUrl?: string; userAddress?: string }): Promise<any> {
    return this.separateStems(params);
  }

  async dispatchEditTask(params: Edit): Promise<any> {
    if (!taskSchema.safeParse(params.task).success) throw failure(`Invalid editing task '${params.task}'`);
    editSchema.parse(params);
    if (params.modelQuality && params.modelVariant && params.modelQuality !== params.modelVariant) throw failure('Conflicting modelQuality and modelVariant');
    const rawExtractTrack = params.trackName?.trim().toLowerCase();
    if (params.task === 'extract' && (!rawExtractTrack || rawExtractTrack === 'all' || rawExtractTrack === 'other' || rawExtractTrack === 'instrumental')) {
      return this.separateStems({ songId: params.songId, stemType: rawExtractTrack || (params as any).stemType || 'all', srcAudioUrl: params.srcAudioUrl, userAddress: params.userAddress });
    }
    if (params.task === 'edit' && (params.editStart === undefined || params.editEnd === undefined || params.editEnd <= params.editStart)) throw failure('Edit start and end bounds must define a positive interval');
    if (params.task === 'extend' && params.audioDuration === undefined) throw failure('Target audio duration is required for extension');
    if (params.task === 'lego' && !params.trackName?.trim()) throw failure('Select the instrument track to generate');
    if (params.task === 'remix' && params.remixStrength === undefined) throw failure('Remix strength is required');
    const song = await getSongById(params.songId);
    if (!song) throw failure(`Song ${params.songId} not found`, 404);
    const stems = await listStemsBySong(params.songId);
    const master = stems.find(stem => stem.name.toLowerCase() === 'master');
    const targetStem = params.stemId ? stems.find(stem => stem.id === params.stemId) : master;
    if (params.stemId && !targetStem) throw failure('Stem does not belong to the song', 409);
    const targetStemId = (params.task === 'lego' || params.task === 'extract') ? null : targetStem?.id ?? null;
    const takes = await listTakesBySong(params.songId);
    const commits = await listCommitsBySong(params.songId);
    const currentTake = takes.find(take => take.is_active && take.stem_id === (targetStem?.id ?? null));
    const srcAudio = params.srcAudioUrl || currentTake?.url || targetStem?.url || song.url;
    if (!srcAudio) throw failure('Source audio URL is required for editing tasks');
    const submitted = { ...params };
    const allTakes = [...takes, ...commits.flatMap(commit => (commit.timeline_snapshot as any)?.takes ?? [])];
    const sourceTake = (params.sourceTakeId ? allTakes.find(take => take.id === params.sourceTakeId) : undefined)
      ?? allTakes.find(take => take.url === srcAudio)
      ?? currentTake
      ?? takes.find(take => take.is_active)
      ?? takes[0];
    const initialGenTake = allTakes.find(take => take.task === 'text2music' && (take.provenance?.parameters || take.prompt || take.lyrics));
    const vocalsStem = stems.find(stem => stem.name.toLowerCase() === 'vocals');
    const vocalsTakeWithLyrics = vocalsStem
      ? allTakes.find(take => take.stem_id === vocalsStem.id && typeof take.lyrics === 'string' && take.lyrics.trim() && take.lyrics.trim().toLowerCase() !== '[instrumental]')
      : undefined;
    const anyTakeWithLyrics = vocalsTakeWithLyrics
      ?? allTakes.find(take => typeof take.lyrics === 'string' && take.lyrics.trim() && take.lyrics.trim().toLowerCase() !== '[instrumental]');
    const inherited = {
      ...sourceSettings(initialGenTake, takes, commits),
      ...(anyTakeWithLyrics ? sourceSettings(anyTakeWithLyrics, takes, commits) : {}),
      ...sourceSettings(sourceTake, takes, commits),
    };
    if ((!inherited.lyrics || inherited.lyrics.trim().toLowerCase() === '[instrumental]') && anyTakeWithLyrics?.lyrics) {
      inherited.lyrics = anyTakeWithLyrics.lyrics;
    }
    const partitioned = partitionSongTags({
      genres: Array.isArray((song as any).genres) ? (song as any).genres : undefined,
      production: Array.isArray((song as any).production) ? (song as any).production : undefined,
      mood: Array.isArray((song as any).mood) ? (song as any).mood : undefined,
      vocal: Array.isArray((song as any).vocal) ? (song as any).vocal : undefined,
      tags: Array.isArray(song.tags) ? song.tags : undefined,
    });
    const songStyleDNA = buildSongStyleDNA([
      params.globalCaption,
      inherited.prompt,
      ...partitioned.allConditioningTags,
      ...(Array.isArray(song.tags) ? song.tags : []),
    ]);
    const VALID_TRACK_NAMES = new Set([
      'vocals', 'backing_vocals', 'drums', 'bass', 'guitar', 'keyboard',
      'percussion', 'strings', 'synth', 'fx', 'brass', 'woodwinds',
    ]);
    const TRACK_ALIASES: Record<string, string> = {
      vocal: 'vocals',
      voice: 'vocals',
      singing: 'vocals',
      backing: 'backing_vocals',
      'backing vocals': 'backing_vocals',
      'backing_vocal': 'backing_vocals',
      choir: 'backing_vocals',
      harmony: 'backing_vocals',
      drum: 'drums',
      beat: 'drums',
      guitars: 'guitar',
      keys: 'keyboard',
      piano: 'keyboard',
      organ: 'keyboard',
      synths: 'synth',
      synthesizer: 'synth',
      pad: 'synth',
      string: 'strings',
      violin: 'strings',
      cello: 'strings',
      horn: 'brass',
      horns: 'brass',
      trumpet: 'brass',
      trombone: 'brass',
      woodwind: 'woodwinds',
      flute: 'woodwinds',
      sax: 'woodwinds',
      saxophone: 'woodwinds',
      sfx: 'fx',
      effects: 'fx',
    };
    const rawTrack = (params.trackName || '').replace(/[\[\]()]/g, '').trim().toLowerCase();
    const normalizedTrack = VALID_TRACK_NAMES.has(rawTrack)
      ? rawTrack
      : (TRACK_ALIASES[rawTrack] || (rawTrack.includes('backing') ? 'backing_vocals' : rawTrack.includes('vocal') ? 'vocals' : 'guitar'));
    if (params.task === 'lego' || params.task === 'extract') {
      params = { ...params, trackName: normalizedTrack };
    }
    const isVocalLayer = normalizedTrack === 'vocals' || normalizedTrack === 'backing_vocals';
    const inheritedCleanLyrics = typeof inherited.lyrics === 'string' && inherited.lyrics.trim().toLowerCase() !== '[instrumental]'
      ? inherited.lyrics.trim()
      : '';
    const resolvedLyrics = params.task === 'extract'
      ? ''
      : params.task === 'lego'
        ? (isVocalLayer ? (params.lyrics?.trim() || inheritedCleanLyrics || '') : '[Instrumental]')
        : (params.lyrics !== undefined ? params.lyrics.trim() : (inherited.lyrics ?? ''));
    const resolvedVocalLanguage = (params.vocalLanguage || inherited.vocalLanguage || 'en').toLowerCase();
    const userPrompt = params.prompt?.trim() || '';
    const effectivePrompt = params.task === 'extract'
      ? ''
      : params.task === 'remix'
        ? (userPrompt || songStyleDNA)
        : params.task === 'lego'
          ? mergeStylePrompt(userPrompt || normalizedTrack.replace('_', ' '), songStyleDNA)
          : mergeStylePrompt(userPrompt, songStyleDNA);
    params = {
      ...params,
      lyrics: resolvedLyrics,
      bpm: params.bpm ?? inherited.bpm,
      keyScale: params.keyScale ?? inherited.keyScale,
      timeSignature: params.timeSignature ?? inherited.timeSignature,
      vocalLanguage: resolvedVocalLanguage,
      globalCaption: songStyleDNA || undefined,
      prompt: effectivePrompt,
    };
    if (params.task === 'edit') {
      params = {
        ...params,
        editMode: params.editMode ?? 'balanced',
        editStrength: params.editStrength ?? 0.5,
      };
    } else if (params.task === 'extend') {
      params = {
        ...params,
        editMode: params.editMode ?? 'balanced',
        editStrength: params.editStrength ?? 0.35,
      };
    }
    const isBaseOnlyTask = params.task === 'lego' || params.task === 'complete' || params.task === 'extract';
    const quality = params.modelQuality ?? params.modelVariant ?? (isBaseOnlyTask ? 'base' : 'sft');
    if (isBaseOnlyTask && quality !== 'base') throw failure(`${params.task} requires the XL Base model`);
    const model = `acestep-v15-xl-${quality}`;
    const workerTask: Release['task_type'] =
      params.task === 'edit' || params.task === 'extend'
        ? 'repaint'
        : params.task === 'remix'
          ? (params.remixMode === 'preserve' ? 'cover-nofsq' : 'cover')
          : params.task;
    const guidanceScale = quality === 'turbo'
      ? 1.0
      : params.task === 'edit' || params.task === 'extend' || params.task === 'extract'
        ? 6.0
        : params.task === 'lego' || params.task === 'remix'
          ? 6.5
          : 7.0;
    const payload: Release = {
      model, task: workerTask, task_type: workerTask, src_audio_path: srcAudio,
      prompt: params.prompt ?? '', lyrics: params.lyrics ?? '',
      thinking: false,
      sample_mode: false,
      inference_steps: quality === 'turbo' ? 8 : 50,
      guidance_scale: guidanceScale,
      shift: refinementShift(model),
      use_adg: quality === 'base' && (params.task === 'lego' || params.task === 'extract' || params.task === 'complete' || params.task === 'remix'),
      dcw_enabled: quality === 'turbo',
      cfg_interval_start: 0.0,
      cfg_interval_end: quality === 'turbo' ? 1.0 : (params.task === 'edit' || params.task === 'extend' ? 0.95 : 1.0),
      sampler_mode: (quality !== 'turbo' && (params.task === 'edit' || params.task === 'extend')) ? 'heun' : 'euler',
      enable_normalization: params.task === 'remix',
      batch_size: 1, audio_format: 'wav',
      use_format: false, use_cot_caption: false, use_cot_language: false,
      seed: params.seed, use_random_seed: params.seed === undefined,
      bpm: params.bpm, key_scale: params.keyScale, time_signature: params.timeSignature, vocal_language: params.vocalLanguage,
    };
    let sourceDuration = currentTake?.provenance?.outputDuration ?? song.duration ?? null;
    if (params.task === 'extend' || params.task === 'edit') {
      let workerStart = params.editStart;
      let workerEnd = params.editEnd;
      if (params.task === 'extend' || !sourceDuration || sourceDuration <= 0) {
        const source = await decodeWave((await readAudio(srcAudio)).buffer);
        sourceDuration = readWave(source).duration;
        if (params.task === 'extend') {
          if (params.audioDuration! <= sourceDuration) throw failure('Extension duration must be greater than the source duration');
          const extLength = params.audioDuration! - sourceDuration;
          const insertPoint = (params.editEnd !== undefined && params.editEnd > 0 && params.editEnd < sourceDuration - 0.05)
            ? params.editEnd
            : sourceDuration;
          const targetDuration = insertPoint + extLength;
          const prefixWave = insertPoint < sourceDuration - 0.05 ? sliceWave(source, { start: 0, end: insertPoint }) : source;
          const prefixUrl = await uploadToR2('versions', `sources/${params.songId}/${randomUUID()}.wav`, prefixWave);
          const paddedUrl = await uploadToR2('versions', `sources/${params.songId}/${randomUUID()}.wav`, padWave(prefixWave, Math.ceil(targetDuration)));
          const beatSec = params.bpm && params.bpm >= 40 ? 60 / params.bpm : 0.5;
          const snappedOverlap = Math.max(0.5, Math.min(1.5, Math.round(1.0 / beatSec) * beatSec));
          const pickupOverlap = insertPoint > 2.0 ? Math.min(snappedOverlap, insertPoint * 0.25) : 0;
          params = { ...params, editStart: insertPoint, editEnd: targetDuration };
          workerStart = Math.max(0, Number((insertPoint - pickupOverlap).toFixed(3)));
          workerEnd = targetDuration;
          payload.src_audio_path = paddedUrl;
          payload.reference_audio_path = prefixUrl;
          payload.audio_duration = targetDuration;
        }
      }
      if (params.task === 'edit') {
        const refAudio = master?.url || song.url || srcAudio;
        if (refAudio) payload.reference_audio_path = refAudio;
        if (sourceDuration && sourceDuration > 240 && params.editStart !== undefined && params.editEnd !== undefined) {
          payload.lyrics = sliceWindowLyrics(allTakes, payload.lyrics ?? '', params.editStart, params.editEnd, sourceDuration);
        }
      }
      const crossfadeSec = params.editCrossfadeSec !== undefined && params.editCrossfadeSec > 0
        ? Math.max(0.015, Math.min(0.50, params.editCrossfadeSec))
        : params.editCrossfadeSec;
      Object.assign(payload, {
        chunk_mask_mode: 'explicit',
        repainting_start: workerStart,
        repainting_end: workerEnd,
        repaint_mode: params.editMode,
        repaint_strength: params.editStrength,
        repaint_latent_crossfade_frames: params.editLatentCrossfadeFrames,
        repaint_wav_crossfade_sec: crossfadeSec,
      });
    }
    if (params.task === 'lego') {
      const nonMasterStems = stems.filter(stem => stem.name.toLowerCase() !== 'master' && stem.url);
      const explicitStemIds = (params.legoContextTrackIds ?? []).filter(id => id !== 'master');
      let contextStems = explicitStemIds.length > 0
        ? nonMasterStems.filter(stem => explicitStemIds.includes(stem.id))
        : nonMasterStems.some(stem => stem.name.toLowerCase() === normalizedTrack)
          ? nonMasterStems.filter(stem => stem.name.toLowerCase() !== normalizedTrack)
          : [];
      if (contextStems.length > 1 && contextStems.some(stem => stem.name.toLowerCase() === normalizedTrack)) {
        contextStems = contextStems.filter(stem => stem.name.toLowerCase() !== normalizedTrack);
      }
      if (!params.srcAudioUrl && contextStems.length > 0) {
        const stemBuffers = await Promise.all(contextStems.map(async stem => (await readAudio(stem.url)).buffer));
        const mixedBacking = await mixWaves(stemBuffers);
        payload.src_audio_path = await uploadToR2('versions', `sources/${params.songId}/${randomUUID()}.wav`, mixedBacking);
      }
      if (params.trackName) payload.track_name = params.trackName;
      if (params.trackClasses) payload.track_classes = params.trackClasses;
      if (params.audioDuration !== undefined) payload.audio_duration = params.audioDuration;
      const canonicalLegoInstruction = `Generate the ${normalizedTrack.toUpperCase()} track based on the audio context:`;
      if (params.editStart !== undefined && params.editEnd !== undefined && params.editEnd > params.editStart) {
        Object.assign(payload, {
          chunk_mask_mode: 'explicit',
          repainting_start: params.editStart,
          repainting_end: params.editEnd,
          instruction: canonicalLegoInstruction,
        });
      } else {
        Object.assign(payload, {
          chunk_mask_mode: 'auto',
          instruction: canonicalLegoInstruction,
        });
      }
    }
    if (params.task === 'extract' && params.trackName) {
      payload.track_name = params.trackName;
      payload.prompt = '';
      payload.lyrics = '';
      payload.instruction = `Extract the ${normalizedTrack.toUpperCase()} track from the audio:`;
      if (params.editStart !== undefined && params.editEnd !== undefined && params.editEnd > params.editStart) {
        Object.assign(payload, {
          chunk_mask_mode: 'explicit',
          repainting_start: params.editStart,
          repainting_end: params.editEnd,
        });
      }
    }
    if (params.globalCaption && params.task !== 'extract') payload.global_caption = params.globalCaption;
    if (params.task === 'complete') {
      if (params.audioDuration !== undefined && sourceDuration && params.audioDuration < sourceDuration) {
        throw failure('Completion duration cannot shorten the source duration');
      }
      const trackClasses = params.trackClasses?.length ? params.trackClasses : [...COMPLETE_PRESETS[0].trackClasses];
      params = { ...params, trackClasses };
      payload.track_classes = trackClasses;
      if (params.audioDuration !== undefined) payload.audio_duration = params.audioDuration;
    }
    if (params.task === 'remix') {
      Object.assign(payload, { audio_cover_strength: params.remixStrength });
    }
    const intentId = `edit-${randomUUID()}`;
    const ctx: Context = { kind: 'edit', params: { ...params }, model, dispatch: payload };
    ctx.provenance = {
      taskId: intentId, sourceUrl: srcAudio, sourceTakeId: sourceTake?.id ?? null,
      sourceDuration, target: params.task === 'lego' ? 'layer' : params.stemId && params.stemId !== master?.id ? 'stem' : 'master',
      targetStemId, ...(params.task === 'lego' ? { layerName: params.trackName ?? params.prompt ?? 'instrument' } : {}),
      region: params.editStart !== undefined && params.editEnd !== undefined ? { start: params.editStart, end: params.editEnd } : null,
      outputDuration: params.task === 'extend' ? params.audioDuration! : sourceDuration, parameters: { ...params, submitted, resolved: { prompt: payload.prompt, lyrics: payload.lyrics, bpm: payload.bpm, keyScale: payload.key_scale, timeSignature: payload.time_signature, vocalLanguage: payload.vocal_language, seed: payload.seed, shift: payload.shift, samplerMode: payload.sampler_mode, remixMode: params.remixMode } },
    };
    await setTaskContext(intentId, ctx);
    const response = await client.releaseTask(payload, { idempotencyKey: intentId });
    if (typeof response.task_id !== 'string' || !response.task_id.trim() || !['pending', 'processing', 'ready'].includes(response.status)) throw failure('Invalid worker task release response', 502);
    await withJobLock(`task:${response.task_id}`, async (assertLease) => {
      if (response.task_id !== intentId && await getTaskContext(response.task_id)) throw failure('Worker returned an already bound task identifier', 502);
      ctx.dispatched = true;
      ctx.provenance!.taskId = response.task_id;
      await guarded(assertLease, () => setTaskContext(response.task_id, ctx));
    });
    if (response.task_id !== intentId) await setTaskContext(intentId, { ...ctx, workerTaskId: response.task_id }, { terminal: true });
    return { taskId: response.task_id, status: response.status, songId: params.songId, stemId: params.stemId, task: params.task };
  }

  async finalizeEditResult(params: { taskId: string; songId: string; stemId?: string; userAddress: string; task: Edit['task']; prompt?: string; editStart?: number; editEnd?: number }): Promise<any> {
    const initial = await getTaskContext<Context>(params.taskId);
    if (!initial || initial.kind !== 'edit') throw failure('Unknown edit task', 404);
    if (initial.workerTaskId) return this.finalizeEditResult({ ...params, taskId: initial.workerTaskId });
    const bound = initial.params;
    if (bound.songId !== params.songId || bound.task !== params.task || address(bound.userAddress) !== address(params.userAddress) || (params.stemId !== undefined && params.stemId !== bound.stemId)) throw failure('Task does not match supplied song, user, stem or task kind', 409);
    if (initial.result && !initial.result.take) return initial.result;
    let prefetchedTask: any;
    if (!initial.result && !initial.rawUrl && !(initial.params.task === 'extract' && initial.stems)) {
      prefetchedTask = (await client.queryResult([params.taskId], ...(initial.model && !initial.model.endsWith('-turbo') ? [initial.model] : []))).results[params.taskId];
      if (!prefetchedTask) return { status: 'pending', progress: 0 };
      if (prefetchedTask.status !== 'ready' && prefetchedTask.status !== 'error') {
        return { status: prefetchedTask.status, progress: prefetchedTask.progress, error: prefetchedTask.error };
      }
    }
    return withJobLock(`song:${params.songId}`, async (assertLease) => {
      const ctx = await getTaskContext<Context>(params.taskId);
      if (!ctx || ctx.kind !== 'edit') throw failure('Unknown edit task', 404);
      if (ctx.result) {
        if (ctx.result.take) {
          const take = await getTakeById(ctx.result.take.id);
          const committed = !take && (await listCommitsBySong(params.songId)).some(commit => (commit.timeline_snapshot as any)?.provenance?.candidates?.includes(ctx.result!.take.id));
          return { ...ctx.result, take: take ?? null, versionState: take ? take.is_active || take.provenance?.mergedInto ? 'merged' : 'pending' : committed ? 'merged' : 'discarded' };
        }
        return ctx.result;
      }
      if (!(await getSongById(params.songId))) throw failure(`Song ${params.songId} not found`, 404);
      const save = async () => { await guarded(assertLease, () => setTaskContext(params.taskId, ctx)); };
      const id = identity(params.songId, params.taskId);
      if (ctx.params.task === 'extract' && ctx.stems) return this.finalizeSeparation(params.taskId, ctx, id, assertLease);
      if (!ctx.rawUrl) {
        const task = prefetchedTask ?? (await client.queryResult([params.taskId], ...(ctx.model && !ctx.model.endsWith('-turbo') ? [ctx.model] : []))).results[params.taskId];
        if (!task) return { status: 'pending', progress: 0 };
        if (task.status !== 'ready') {
          const result = { status: task.status, progress: task.progress, error: task.error };
          if (task.status === 'error') { ctx.result = result; await guarded(assertLease, () => setTaskContext(params.taskId, ctx, { terminal: true })); }
          return result;
        }
        if (ctx.params.task === 'extract' && task.stems && Object.keys(task.stems).length) {
          ctx.stems = task.stems;
          return this.finalizeSeparation(params.taskId, ctx, id, assertLease);
        }
        if (ctx.params.task === 'extract' && ctx.params.trackName && Array.isArray(task.audio_urls) && typeof task.audio_urls[0] === 'string' && task.audio_urls[0]) {
          ctx.stems = { [ctx.params.trackName]: task.audio_urls[0] };
          return this.finalizeSeparation(params.taskId, ctx, id, assertLease);
        }
        if (ctx.params.task === 'extract' || !Array.isArray(task.audio_urls) || typeof task.audio_urls[0] !== 'string' || !task.audio_urls[0]) {
          ctx.result = { status: 'error', progress: 0, error: 'Worker completed without valid output' };
          await guarded(assertLease, () => setTaskContext(params.taskId, ctx, { terminal: true })); return ctx.result;
        }
        ctx.rawUrl = task.audio_urls[0]; await save();
      }
      const rawUrl = ctx.rawUrl;
      if (!ctx.audioUrl) {
        if (ctx.provenance?.region) {
          const [source, generated] = await Promise.all([readAudio(ctx.provenance.sourceUrl), readAudio(rawUrl)]);
          const decodedSource = await decodeWave(source.buffer);
          const srcDur = readWave(decodedSource).duration;
          const decodedGen = await decodeWave(generated.buffer);
          const genDur = readWave(decodedGen).duration;
          const isMidSongExtend = ctx.params.task === 'extend' && ctx.provenance.region.start > 0 && ctx.provenance.region.start < srcDur - 0.05;
          const workerAlreadySplicedEdit = ctx.params.task === 'edit' && Math.abs(genDur - srcDur) <= 0.15;
          const workerAlreadySplicedEndExtend = ctx.params.task === 'extend' && !isMidSongExtend && Math.abs(genDur - ctx.provenance.region.end) <= 0.25;
          if (workerAlreadySplicedEdit || workerAlreadySplicedEndExtend) {
            ctx.provenance.outputDuration = genDur;
            ctx.audioUrl = await guarded(assertLease, () => uploadToR2('versions', `edits/${id}.wav`, decodedGen));
          } else {
            let baseBuffer = source.buffer;
            if (ctx.params.task === 'lego') {
              baseBuffer = silentWave(decodedSource);
            } else if (ctx.params.task === 'extend') {
              const insertPt = ctx.provenance.region.start;
              const extEnd = ctx.provenance.region.end;
              const extLen = extEnd - insertPt;
              if (insertPt > 0 && insertPt < srcDur - 0.05 && extLen > 0) {
                const prefix = padWave(sliceWave(decodedSource, { start: 0, end: insertPt }), srcDur + extLen);
                baseBuffer = await composeEdit(prefix, decodedSource, { start: extEnd, end: srcDur + extLen }, insertPt);
              }
            }
            const composed = await composeEdit(baseBuffer, generated.buffer, ctx.provenance.region);
            ctx.provenance.outputDuration = readWave(composed).duration;
            ctx.audioUrl = await guarded(assertLease, () => uploadToR2('versions', `edits/${id}.wav`, composed));
          }
        } else ctx.audioUrl = await guarded(assertLease, () => persistAudioToR2('versions', `edits/${id}.wav`, rawUrl));
        await save();
      }
      const audioUrl = ctx.audioUrl;
      const stemId = ctx.provenance?.targetStemId ?? ctx.params.stemId ?? null;
      if (!ctx.take) {
        const takes = await listTakesBySong(params.songId);
        ctx.take = takes.find((take) => take.id === `take-${id}`);
        if (!ctx.take) {
          ctx.nextTake ??= nextTake(takes); await save();
          ctx.take = await guarded(assertLease, () => createTake({ id: `take-${id}`, song_id: params.songId, stem_id: stemId, take_number: ctx.nextTake, model: ctx.model, task: ctx.params.task, prompt: ctx.params.prompt || null, lyrics: ctx.params.lyrics ?? null, editing_start: ctx.params.editStart ?? null, editing_end: ctx.params.editEnd ?? null, url: audioUrl, waveform_url: null, is_active: false, seed: ctx.params.seed ?? null, provenance: ctx.provenance ?? null }));
        }
        await save();
      }
      ctx.result = { status: 'ready', progress: 100, versionState: 'pending', take: ctx.take, audioUrl: ctx.audioUrl, audioUrls: [ctx.audioUrl] };
      await guarded(assertLease, () => setTaskContext(params.taskId, ctx, { terminal: true })); return ctx.result;
    });
  }

  private async finalizeSeparation(taskId: string, ctx: Context, id: string, assertLease: () => Promise<void>) {
    await assertLease();
    const extracted = ctx.extracted ??= [];
    const extractedTakes = ctx.extractedTakes ??= [];
    const entries = Object.entries(ctx.stems!);
    const needsTakes = entries.some((_, index) => !extractedTakes[index]);
    const needsCommit = !ctx.commit;
    const [uploadedUrls, existingTakes, commits] = await Promise.all([
      Promise.all(
        entries.map(async ([, rawUrl], index) => {
          if (extracted[index]?.url) return extracted[index].url as string;
          return persistAudioToR2('versions', `stems/${id}-${index}.wav`, rawUrl);
        })
      ),
      needsTakes ? listTakesBySong(ctx.params.songId) : Promise.resolve([]),
      needsCommit ? listCommitsBySong(ctx.params.songId) : Promise.resolve([]),
    ]);
    let nextTakeNumber = needsTakes ? nextTake(existingTakes) : 1;
    await Promise.all(
      entries.map(async ([name], index) => {
        if (!extracted[index]) {
          const url = uploadedUrls[index];
          const stem = await createStem({ id: `stem-${ctx.params.songId}-${name}`, song_id: ctx.params.songId, name: name.toLowerCase(), url, waveform_peaks_url: null, volume: 1, pan: 0, is_muted: true, is_solo: false });
          const peaks = getInMemoryPeaks(url);
          if (peaks) {
            (stem as any).peaks = peaks;
          }
          extracted[index] = stem;
        }
        if (!extractedTakes[index]) {
          const takeId = `take-extract-${id}-${index}`;
          const takeNum = nextTakeNumber++;
          if (!existingTakes.some((take) => take.id === takeId)) {
            await createTake({ id: takeId, song_id: ctx.params.songId, stem_id: extracted[index].id, take_number: takeNum, model: ctx.model, task: 'extract', prompt: null, lyrics: null, url: extracted[index].url, waveform_url: null, is_active: true, seed: null });
          }
          extractedTakes[index] = true;
        }
      })
    );
    if (!ctx.commit) {
      ctx.commit = commits.find((commit) => commit.id === `commit-${id}`) ?? await createCommit({ id: `commit-${id}`, song_id: ctx.params.songId, user_address: address(ctx.params.userAddress), parent_commit_id: commits[0]?.id ?? null, message: `Extracted real multi-track stems (${entries.map(([name]) => name).join(', ')})`, timeline_snapshot: { stems: ctx.extracted, stemsCount: extracted.length, timestamp: new Date().toISOString() } });
    }
    const vocalsStem = extracted.find((s: any) => s && typeof s.name === 'string' && s.name.toLowerCase() === 'vocals');
    if (vocalsStem?.url) {
      await scribeQueue.enqueue(ctx.params.songId, { priority: 'urgent', force: true }).catch(() => {});
    }
    ctx.result = { status: 'ready', progress: 100, stems: ctx.extracted };
    await setTaskContext(taskId, ctx, { terminal: true });
    for (const fn of stemsListeners) {
      try { fn(ctx.params.songId); } catch { }
    }
    return ctx.result;
  }

  private inFlightAutoStems = new Map<string, Promise<void>>();

  ensureSongStems(songId: string): void {
    if (process.env.VITEST || !songId) return;
    void this.awaitSongStems(songId);
  }

  async awaitSongStems(songId: string, signal?: AbortSignal): Promise<void> {
    if (process.env.VITEST || !songId) return;
    let pending = this.inFlightAutoStems.get(songId);
    if (!pending) {
      pending = (async () => {
        try {
          const existing = await listStemsBySong(songId).catch(() => []);
          const hasSeparated = existing.some(
            (s) => s && typeof s.name === 'string' && s.name.toLowerCase() !== 'master' && Boolean(s.url),
          );
          if (hasSeparated) return;
          const song = await getSongById(songId);
          if (!song?.url || !song.creator) return;
          const init = await this.separateStems({ songId, stemType: 'all', userAddress: song.creator });
          if (init?.status === 'ready' || !init?.taskId) return;
          for (let attempt = 0; attempt < 45; attempt++) {
            await new Promise((r) => setTimeout(r, 2000));
            const res = await this.finalizeEditResult({
              taskId: init.taskId,
              songId,
              userAddress: song.creator,
              task: 'extract',
            }).catch(() => null);
            if (!res || res.status === 'ready' || res.status === 'error') break;
          }
        } catch {
          // Non-blocking background stem separation
        } finally {
          this.inFlightAutoStems.delete(songId);
        }
      })();
      this.inFlightAutoStems.set(songId, pending);
    }
    if (!signal) {
      await pending;
      return;
    }
    if (signal.aborted) return;
    await Promise.race([
      pending,
      new Promise<void>((resolve) => signal.addEventListener('abort', () => resolve(), { once: true })),
    ]);
  }

  async switchActiveTake(songId: string, stemId: string | null, takeId: string, userAddress?: string, action: 'base' | 'merge' = 'base', merge?: Merge) {
    return withJobLock(`song:${songId}`, async assertLease => {
      if (action === 'merge' && merge) return this.mergeCandidates(songId, merge, userAddress, assertLease);
      const song = await getSongById(songId);
      if (!song) throw failure('Song not found', 404);
      let take = (await listTakesBySong(songId)).find(take => take.id === takeId);
      if (!take) throw failure('Take not found in this song', 404);
      const isLayerTake = take.task === 'lego' || take.provenance?.target === 'layer';
      const isFullSongRemix = take.task === 'remix' && !take.provenance?.region;
      if (stemId !== null && stemId !== take.stem_id && !isLayerTake && !isFullSongRemix) throw failure('Take does not belong to the selected stem', 409);
      if (take.is_active) return { success: true, activeTakeId: takeId, take, versionState: 'merged' };
      const stems = await listStemsBySong(songId);
      const takes = await listTakesBySong(songId);
      const commits = await listCommitsBySong(songId);
      const layerName = (take.provenance?.layerName || (take.provenance?.parameters as any)?.trackName || 'instrument').toLowerCase();
      const existingLayerStem = isLayerTake
        ? ((stemId ? stems.find(stem => stem.id === stemId) : undefined) ?? stems.find(stem => stem.name.toLowerCase() === layerName))
        : undefined;
      const currentUrl = isLayerTake
        ? (existingLayerStem?.url ?? null)
        : (take.stem_id ? stems.find(stem => stem.id === take!.stem_id)?.url : song.url);
      if (action === 'merge' && !take.provenance?.region && !isLayerTake) throw failure('Select a segment to merge');
      if (action === 'merge' && take.provenance?.region && currentUrl) {
        const [current, version] = await Promise.all([readAudio(currentUrl), readAudio(take.url)]);
        const composed = await composeEdit(current.buffer, version.buffer, take.provenance.region, take.provenance.audioOffset ?? take.provenance.region.start);
        const url = await guarded(assertLease, () => uploadToR2('versions', `edits/${identity(songId, takeId)}/merge-${identity(currentUrl, takeId)}.wav`, composed, 'audio/wav'));
        take = { ...take, url, provenance: { ...take.provenance, outputDuration: readWave(composed).duration, audioOffset: take.provenance.region.start } };
      }
      const layer = isLayerTake ? {
        id: existingLayerStem?.id ?? `stem-${songId}-${layerName}`,
        song_id: songId,
        name: existingLayerStem?.name ?? layerName,
        url: take.url,
        waveform_peaks_url: existingLayerStem?.waveform_peaks_url ?? null,
        volume: existingLayerStem?.volume ?? 1,
        pan: existingLayerStem?.pan ?? 0,
        is_muted: false,
        is_solo: existingLayerStem?.is_solo ?? false,
      } : undefined;
      const masterStem = stems.find(stem => stem.name.toLowerCase() === 'master' || stem.id.startsWith('stem-master') || stem.id.startsWith('stm-master'));
      const targetStemId = layer?.id ?? (isFullSongRemix ? (masterStem?.id ?? take.stem_id ?? null) : take.stem_id);
      const master = !layer && (isFullSongRemix || take.provenance?.target === 'master' || !targetStemId || targetStemId.startsWith('stem-master') || targetStemId.startsWith('stm-master') || stems.some(stem => stem.id === targetStemId && stem.name.toLowerCase() === 'master'));
      if (layer) {
        take = {
          ...take,
          provenance: {
            ...(take.provenance ?? {
              taskId: take.id,
              sourceUrl: take.url,
              sourceTakeId: null,
              sourceDuration: song.duration ?? null,
              target: 'layer' as const,
              region: null,
              outputDuration: song.duration ?? null,
              parameters: {},
              targetStemId: layer.id,
            }),
            targetStemId: layer.id,
            mergedInto: layer.id,
          },
        };
      } else if (isFullSongRemix) {
        take = {
          ...take,
          provenance: {
            ...(take.provenance ?? {
              taskId: take.id,
              sourceUrl: take.url,
              sourceTakeId: null,
              sourceDuration: song.duration ?? null,
              target: 'master' as const,
              region: null,
              outputDuration: song.duration ?? null,
              parameters: {},
              targetStemId: masterStem?.id ?? null,
            }),
            targetStemId: masterStem?.id ?? null,
            mergedInto: masterStem?.id ?? 'master',
          },
        };
      }
      const finalTake = take;
      const consume = isLayerTake
        ? takes
            .filter(item => item.id !== takeId && !item.is_active && (item.task === 'lego' || item.provenance?.target === 'layer') && (item.provenance?.layerName || (item.provenance?.parameters as any)?.trackName || 'instrument').toLowerCase() === layerName)
            .map(item => item.id)
        : isFullSongRemix
          ? takes
              .filter(item => item.id !== takeId && !item.is_active && item.task === 'remix' && !item.provenance?.region)
              .map(item => item.id)
          : undefined;
      const mergedTake = { ...finalTake, is_active: true, stem_id: targetStemId };
      const mergedStems = layer
        ? (existingLayerStem ? stems.map(stem => stem.id === layer.id ? layer : stem) : [...stems, layer])
        : stems.map(stem => stem.id === targetStemId ? { ...stem, url: finalTake.url } : stem);
      const commit = {
        id: `commit-${randomUUID()}`, song_id: songId, user_address: address(userAddress ?? song.creator), parent_commit_id: commits[0]?.id ?? null,
        message: `${action === 'merge' ? 'Merged segment' : 'Selected base'} (Take #${finalTake.take_number})`,
        timeline_snapshot: { stems: mergedStems, takes: takes.filter(item => !consume?.includes(item.id)).map(item => item.id === takeId ? mergedTake : item.stem_id === targetStemId ? { ...item, is_active: false } : item), activeTakeId: takeId, action, provenance: finalTake.provenance, timestamp: new Date().toISOString() },
      };
      await guarded(assertLease, () => activateTake(songId, targetStemId, takeId, { stem: layer, consume, master, commit, url: finalTake.url, provenance: finalTake.provenance, duration: master ? finalTake.provenance?.outputDuration ?? undefined : undefined }));
      if (master) {
        void scribeQueue.enqueue(songId, { priority: 'urgent', force: true }).catch(() => {});
      }
      return { success: true, activeTakeId: takeId, take: mergedTake, commit, versionState: action === 'merge' ? 'merged' : 'active' };
    });
  }

  private async mergeCandidates(songId: string, merge: Merge, userAddress: string | undefined, assertLease: () => Promise<void>) {
    const song = await getSongById(songId);
    if (!song?.url) throw failure('Song audio not found', 404);
    const takes = await listTakesBySong(songId), commits = await listCommitsBySong(songId), stems = await listStemsBySong(songId);
    const hasLayerNames = Boolean(merge.layerNames && merge.layerNames.length > 0);
    const id = `take-merge-${identity(songId, JSON.stringify({ ...merge, takeIds: [...merge.takeIds].sort(), ...(hasLayerNames ? { layerNames: [...merge.layerNames!].sort() } : {}), srcAudioUrl: merge.takeIds.length === 0 ? merge.srcAudioUrl : undefined }))}`;
    const previous = takes.find(take => take.id === id);
    if (previous) return { success: true, take: previous, activeTakeId: id, versionState: 'merged' };
    const masterCommits = commits.filter(c => (c.timeline_snapshot as any)?.action);
    if ((commits[0]?.id ?? null) !== merge.commitId && (masterCommits[0]?.id ?? null) !== merge.commitId) throw failure('The master changed. Reload its current version before merging.', 409);
    if ((!merge.takeIds.length && !hasLayerNames) || new Set(merge.takeIds).size !== merge.takeIds.length) throw failure('Select distinct candidates to merge');
    const candidates = merge.takeIds.map(id => takes.find(take => take.id === id));
    if (candidates.some(take => !take || take.is_active || take.provenance?.mergedInto || (take.provenance?.target === 'stem' && !hasLayerNames))) throw failure('Selected candidates are not pending master sections', 409);
    const { start, end } = merge.region;
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || start > (song.duration ?? Infinity)) throw failure('Invalid merge interval');
    const placements = merge.placements ?? merge.takeIds.map(takeId => ({takeId,shift:0}));
    if (placements.length !== candidates.length || new Set(placements.map(item => item.takeId)).size !== candidates.length || placements.some(item => !merge.takeIds.includes(item.takeId) || !Number.isFinite(item.shift))) throw failure('Invalid candidate placement');
    const remaining: { id: string; provenance: TakeProvenance }[] = [], consume: string[] = [];
    const EPS = 1e-3;
    for (const candidate of candidates) {
      const shift = placements.find(item => item.takeId === candidate!.id)!.shift;
      const ranges = candidate!.provenance?.regions ?? [candidate!.provenance?.region ?? { start: 0, end: candidate!.provenance?.outputDuration ?? song.duration ?? 0 }];
      if (ranges.some(range => range.start + shift < 0)) throw failure('Invalid candidate placement before timeline zero');
      if (!ranges.some(range => range.start + shift < end && range.end + shift > start)) throw failure('Candidate does not overlap the selected section');
      const sourceStart = start - shift, sourceEnd = end - shift;
      const regions = ranges.flatMap(range => range.end <= sourceStart + EPS || range.start >= sourceEnd - EPS ? [range] : [
        ...(range.start < sourceStart - EPS ? [{ start: range.start, end: sourceStart }] : []),
        ...(range.end > sourceEnd + EPS ? [{ start: sourceEnd, end: range.end }] : []),
      ]);
      if (regions.length) remaining.push({ id: candidate!.id, provenance: { ...candidate!.provenance!, regions } });
      else consume.push(candidate!.id);
    }
    const [source, rendered] = await Promise.all([readAudio(song.url), readAudio(merge.srcAudioUrl)]);
    const renderedWave = readWave(await decodeWave(rendered.buffer));
    const offset = start > 0.05 && renderedWave.duration < end - 0.05 ? 0 : start;
    const spliceRegion = renderedWave.duration > end - offset + 0.05 && candidates.some(c => c?.task === 'extend')
      ? { start, end: start + renderedWave.duration - offset }
      : merge.region;
    const audio = await composeEdit(source.buffer, rendered.buffer, spliceRegion, offset, true);
    const url = await guarded(assertLease, () => uploadToR2('versions', `edits/${id}.wav`, audio, 'audio/wav'));
    const master = stems.find(stem => stem.name.toLowerCase() === 'master' || stem.id.startsWith('stem-master') || stem.id.startsWith('stm-master'));
    const provenance: TakeProvenance = { taskId: id, sourceUrl: song.url, sourceTakeId: takes.find(take => take.is_active && take.provenance?.target === 'master')?.id ?? null, sourceDuration: readWave(await decodeWave(source.buffer)).duration, target: 'master', targetStemId: master?.id ?? null, region: merge.region, outputDuration: readWave(audio).duration, audioOffset: start, candidates: merge.takeIds, original: merge.original, parameters: { commitId: merge.commitId, placements, ...(hasLayerNames ? { layerNames: merge.layerNames } : {}) } };
    const take = { id, song_id: songId, stem_id: master?.id ?? null, take_number: nextTake(takes), task: 'merge', model: candidates[0]?.model ?? 'daw-mixdown', prompt: null, lyrics: null, url, is_active: true, provenance };
    const commit = { id: `commit-${id}`, song_id: songId, user_address: address(userAddress ?? song.creator), parent_commit_id: commits[0]?.id ?? merge.commitId, message: 'Merged section', timeline_snapshot: { action: 'merge', activeTakeId: id, takes: candidates, provenance, timestamp: new Date().toISOString() } };
    await guarded(assertLease, () => activateTake(songId, master?.id ?? null, id, { take, consume, remaining, master: true, url, duration: provenance.outputDuration!, commit }));
    void scribeQueue.enqueue(songId, { priority: 'urgent', force: true }).catch(() => {});
    return { success: true, activeTakeId: id, take, commit, versionState: 'merged' };
  }

  async deleteTake(takeId: string) {
    const initial = await getTakeById(takeId);
    if (!initial) return { success: false, deletedTakeId: takeId };
    return withJobLock(`song:${initial.song_id}`, async assertLease => {
      const take = await getTakeById(takeId);
      if (take?.is_active) throw failure('Merge another version before discarding the active take', 409);
      return { success: await guarded(assertLease, () => deleteTake(takeId, initial.song_id, true)), deletedTakeId: takeId };
    });
  }

  async updateTrackMixer(stemId: string, mixer: { volume?: number; pan?: number; is_muted?: boolean; is_solo?: boolean }) {
    return updateStemMixer(stemId, mixer);
  }

  async getTimelineHistory(songId: string) {
    const key = `history:${songId}`;
    const [fastStems, fastTakes, fastCommits, fastContext] = await Promise.all([
      listStemsBySong(songId),
      listTakesBySong(songId),
      listCommitsBySong(songId),
      getTaskContext<any>(key),
    ]);
    if (fastContext?.done || (fastStems.length && !fastContext)) {
      return { stems: fastStems, takes: fastTakes, commits: fastCommits };
    }

    return withJobLock(`song:${songId}`, async (assertLease) => {
      const [stems, takes, commits, context] = await Promise.all([
        listStemsBySong(songId),
        listTakesBySong(songId),
        listCommitsBySong(songId),
        getTaskContext<any>(key),
      ]);
      if (context?.done || (stems.length && !context)) return { stems, takes, commits };
      const song = await getSongById(songId);
      if (!song?.url) return { stems, takes, commits };
      const ctx = context ?? {};
      const save = async () => { await guarded(assertLease, () => setTaskContext(key, ctx)); };
      await save();
      if (!ctx.stem) {
        ctx.stem = stems.find((stem) => stem.id === `stem-master-${songId}`) ?? await guarded(assertLease, () => createStem({ id: `stem-master-${songId}`, song_id: songId, name: 'Master', url: song.url, waveform_peaks_url: null, volume: 1, pan: 0, is_muted: false, is_solo: false })); await save();
      }
      if (!ctx.take) {
        ctx.take = takes.find((take) => take.id === `take-1-${songId}`) ?? await guarded(assertLease, () => createTake({ id: `take-1-${songId}`, song_id: songId, stem_id: ctx.stem.id, take_number: nextTake(takes), model: 'acestep-v15-xl-turbo', task: 'text2music', prompt: null, lyrics: null, url: song.url, waveform_url: null, is_active: true, seed: null })); await save();
      }
      if (!ctx.commit) {
        ctx.commit = commits.find((commit) => commit.id === `commit-init-${songId}`) ?? await guarded(assertLease, () => createCommit({ id: `commit-init-${songId}`, song_id: songId, user_address: song.creator, parent_commit_id: commits[0]?.id ?? null, message: `Initial Master Track (${song.title})`, timeline_snapshot: { stems: [ctx.stem], takes: takes.length ? takes : [ctx.take], activeTakeId: ctx.take.id, takesCount: takes.length + 1, timestamp: new Date().toISOString() } })); await save();
      }
      ctx.done = true; await guarded(assertLease, () => setTaskContext(key, ctx, { terminal: true }));
      return { stems: stems.length ? stems : [ctx.stem], takes: takes.length ? takes : [ctx.take], commits: commits.length ? commits : [ctx.commit] };
    });
  }
}

export const service = new Service();
export const editingService = service;
export type ApplyEditParams = Edit;
export type EditingService = Service;
