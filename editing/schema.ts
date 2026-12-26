import { z } from 'zod';
import { getR2Url, type R2Bucket } from '../storage/bucket.js';
import { canonicalUrl } from './lineage.js';

export const audioUrlSchema = z.string().refine((value) => !/^[a-z][a-z\d+.-]*:/i.test(value) || /^https?:\/\//i.test(value));

export const FORBIDDEN_RAW_VOICE_FIELDS = [
  'refAudioUrl',
  'loraPath',
  'loraManifestUrl',
  'loraManifestDigest',
  'loraAlpha',
  'adapterType',
] as const;

export function assertNoRawVoiceOverrides(input: unknown): void {
  if (!input || typeof input !== 'object' || Array.isArray(input)) return;
  const record = input as Record<string, unknown>;
  for (const field of FORBIDDEN_RAW_VOICE_FIELDS) {
    if (Object.hasOwn(record, field) && record[field] !== undefined) {
      throw Object.assign(
        new Error(`Raw ${field} override is not permitted; use a verified voiceId`),
        { statusCode: 400 },
      );
    }
  }
}

export interface OwnedAudio {
  url: string;
  bucket: 'songs' | 'versions';
  key: string;
  songScoped: boolean;
  sampleHash?: string;
  chunkHash?: string;
}

const FORBIDDEN_VERSION_PREFIXES = [
  'checks-staging/',
  'staging/',
  'licenses/',
  'uploads/',
  'vocals/',
] as const;

function isLowerHex64(value: string): boolean {
  if (value.length !== 64) return false;
  for (let i = 0; i < 64; i++) {
    const code = value.charCodeAt(i);
    const isDigit = code >= 48 && code <= 57;
    const isHexLower = code >= 97 && code <= 102;
    if (!isDigit && !isHexLower) return false;
  }
  return true;
}

function r2Prefix(bucket: R2Bucket): string | null {
  try {
    const sentinel = '__probe__';
    const sample = getR2Url(bucket, sentinel);
    return sample.endsWith(sentinel) ? sample.slice(0, -sentinel.length) : null;
  } catch (err) {
    console.warn('[editing/schema] Failed to resolve R2 bucket prefix:', bucket, err instanceof Error ? err.message : String(err));
    return null;
  }
}

function hasControlOrTraversal(key: string): boolean {
  if (!key || key.includes('\\')) return true;
  for (let i = 0; i < key.length; i++) {
    const code = key.charCodeAt(i);
    if (code <= 0x1f || code === 0x7f) return true;
  }
  const parts = key.split('/');
  return parts.some((part) => !part || part === '.' || part === '..');
}

/**
 * Validates that a supplied audio URL points strictly to an owned R2 `songs` or `versions`
 * object (rejecting external HTTP(S) URLs, non-audio buckets, staging/check-staging keys,
 * and cross-song `sources/` or `samples/` keys).
 */
export function parseOwnedAudioUrl(rawUrl: string, songId?: string): OwnedAudio {
  const canonical = canonicalUrl(rawUrl).trim();
  if (!canonical) {
    throw Object.assign(new Error('Source audio URL is required'), { statusCode: 400 });
  }
  let parsedUrl: URL;
  try {
    parsedUrl = new URL(canonical);
  } catch {
    throw Object.assign(new Error('Source audio must be an owned platform audio asset'), { statusCode: 400 });
  }
  if (
    (parsedUrl.protocol !== 'https:' && parsedUrl.protocol !== 'http:') ||
    parsedUrl.username ||
    parsedUrl.password ||
    parsedUrl.search ||
    parsedUrl.hash
  ) {
    throw Object.assign(new Error('Source audio must be an owned platform audio asset'), { statusCode: 400 });
  }

  let matchedBucket: 'songs' | 'versions' | null = null;
  let encodedTail = '';
  for (const bucket of ['versions', 'songs'] as const) {
    const prefix = r2Prefix(bucket);
    if (prefix && canonical.startsWith(prefix)) {
      matchedBucket = bucket;
      encodedTail = canonical.slice(prefix.length);
      break;
    }
  }
  if (!matchedBucket) {
    throw Object.assign(new Error('Source audio must be an owned platform audio asset'), { statusCode: 400 });
  }

  let key: string;
  try {
    key = decodeURIComponent(encodedTail);
  } catch {
    throw Object.assign(new Error('Invalid platform audio reference'), { statusCode: 400 });
  }
  if (hasControlOrTraversal(key)) {
    throw Object.assign(new Error('Invalid platform audio reference'), { statusCode: 400 });
  }

  let songScoped = false;
  let sampleHash: string | undefined;
  let chunkHash: string | undefined;

  if (matchedBucket === 'versions') {
    for (const forbidden of FORBIDDEN_VERSION_PREFIXES) {
      if (key.startsWith(forbidden)) {
        throw Object.assign(new Error('Audio asset is not permitted for editing'), { statusCode: 400 });
      }
    }
    const parts = key.split('/');
    if (parts[0] === 'sources') {
      if (parts.length < 3) {
        throw Object.assign(new Error('Invalid source audio reference'), { statusCode: 400 });
      }
      if (songId && parts[1] !== songId) {
        throw Object.assign(new Error('Source audio does not belong to this song'), { statusCode: 403 });
      }
      if (songId && parts[1] === songId) {
        songScoped = true;
      }
    } else if (parts[0] === 'samples') {
      if (parts.length !== 3 || !parts[2].endsWith('.wav')) {
        throw Object.assign(new Error('Invalid sample audio reference'), { statusCode: 400 });
      }
      if (songId && parts[1] !== songId) {
        throw Object.assign(new Error('Sample audio does not belong to this song'), { statusCode: 403 });
      }
      const hashCandidate = parts[2].slice(0, -4).toLowerCase();
      if (!isLowerHex64(hashCandidate)) {
        throw Object.assign(new Error('Invalid sample audio reference'), { statusCode: 400 });
      }
      sampleHash = hashCandidate;
      if (songId && parts[1] === songId) {
        songScoped = true;
      }
    } else if (parts[0] === 'exports' || parts[0] === 'latents') {
      if (parts.length < 2) {
        throw Object.assign(new Error(`Invalid ${parts[0].slice(0, -1)} audio reference`), { statusCode: 400 });
      }
      if (parts.length >= 3) {
        if (songId && parts[1] !== songId) {
          throw Object.assign(new Error('Audio asset does not belong to this song'), { statusCode: 403 });
        }
        if (songId && parts[1] === songId) {
          songScoped = true;
        }
      }
    } else if (parts[0] === 'chunks') {
      if (parts.length !== 3 || !isLowerHex64(parts[2].toLowerCase())) {
        throw Object.assign(new Error('Invalid chunk audio reference'), { statusCode: 400 });
      }
      chunkHash = parts[2].toLowerCase();
    }
  }

  return {
    url: canonical,
    bucket: matchedBucket,
    key,
    songScoped,
    ...(sampleHash ? { sampleHash } : {}),
    ...(chunkHash ? { chunkHash } : {}),
  };
}

export const latentsUrlSchema = audioUrlSchema.refine((value) => {
  try {
    parseOwnedAudioUrl(value);
    return true;
  } catch (err) {
    console.warn('[editing/schema] Rejected unowned sourceRepaintLatents URL:', err instanceof Error ? err.message : String(err));
    return false;
  }
}, 'sourceRepaintLatents must be an owned platform audio asset');

export const compositionSchema = z.object({
  overlayTakeIds: z.array(z.string().min(1)).max(32).optional(),
  mutedRanges: z
    .array(
      z
        .object({
          start: z.number().finite().min(0),
          end: z.number().finite().min(0),
        })
        .refine((r) => r.end > r.start, { message: 'Muted range end must be greater than start' }),
    )
    .max(64)
    .optional(),
});

export const sectionLayoutSchema = z
  .object({
    label: z.string().min(1).max(64),
    startBar: z.number().finite().min(0),
    endBar: z.number().finite().positive(),
    chords: z.array(z.string().min(1).max(32)).max(64).optional(),
    activeTracks: z.array(z.string().min(1).max(64)).max(32).optional(),
    startSec: z.number().finite().min(0).optional(),
    endSec: z.number().finite().min(0).optional(),
  })
  .refine((s) => s.endBar > s.startBar, { message: 'Section endBar must be greater than startBar' });

export const midiEventSchema = z
  .object({
    pitch: z.number().int().min(0).max(127),
    startSec: z.number().finite().min(0),
    endSec: z.number().finite().positive(),
    velocity: z.number().int().min(0).max(127).optional(),
    channel: z.number().int().min(0).max(15).optional(),
    trackRole: z.string().trim().min(1).max(64).optional(),
  })
  .refine((event) => event.endSec > event.startSec, {
    message: 'MIDI event endSec must be greater than startSec',
  });

export const taskSchema = z.enum(['edit', 'lego', 'complete', 'extend', 'remix', 'extract']);
export const modelSchema = z.enum(['turbo', 'sft', 'base']);
export const qualityTierSchema = z.enum(['fast', 'balanced', 'master']);
export const separatorModeSchema = z.enum([
  '6stem',
  'drum_kit',
  'dereverb',
  'debleed',
]);
export const separatorModelSchema = z.enum([
  '6stem',
  'drum_kit',
  'dereverb',
  'debleed',
]);
export const separatorQualitySchema = z.enum(['fast', 'studio']);
export const audioFormatSchema = z.enum(['wav', 'wav32', 'flac', 'mp3', 'opus']);
export const voiceModeSchema = z.enum(['instant', 'trained']);
export const voicePitchSchema = z.union([z.literal('auto'), z.number().int().min(-12).max(12)]);
export const voiceSpaceSchema = z.enum(['off', 'front', 'wide', 'close']);
export const remixModeSchema = z.enum(['style', 'preserve', 'voice']);

export const baseSchema = {
  songId: z.string().min(1),
  stemId: z.string().optional(),
  sourceTakeId: z.string().optional(),
  userAddress: z.string().min(10),
  srcAudioUrl: audioUrlSchema.optional(),
  modelQuality: modelSchema.optional(),
  modelVariant: modelSchema.optional(),
  qualityTier: qualityTierSchema.optional(),
  seed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  bpm: z.number().finite().min(30).max(300).optional(),
  keyScale: z.string().optional(),
  timeSignature: z.string().optional(),
  vocalLanguage: z.string().optional(),
  globalCaption: z.string().optional(),
  voiceId: z.string().min(1).optional(),
  voiceMode: voiceModeSchema.optional(),
  voiceCoverStrength: z.number().finite().min(0).max(1).optional(),
  voiceBlend: z.number().finite().min(0).max(1).optional(),
  voicePitch: voicePitchSchema.optional(),
  voiceHarmony: z.boolean().optional(),
  voiceSpace: voiceSpaceSchema.optional(),
  vibratoRate: z.number().finite().min(0).max(12).optional(),
  vibratoDepth: z.number().finite().min(0).max(150).optional(),
  fryCorrection: z.number().finite().min(0).max(1).optional(),
  batchSize: z.number().int().min(1).max(2).optional(),
  variations: z.number().int().min(1).max(2).optional(),
  audioFormat: audioFormatSchema.optional(),
  inferMethod: z.enum(['ode', 'sde']).optional(),
  samplerMode: z.enum(['euler', 'heun']).optional(),
  cfgIntervalStart: z.number().finite().min(0).max(1).optional(),
  cfgIntervalEnd: z.number().finite().min(0).max(1).optional(),
  timesteps: z.string().min(1).optional(),
  audioCodeString: z.string().min(1).max(65_536).optional(),
  sections: z.array(sectionLayoutSchema).max(64).optional(),
  midiEvents: z.array(midiEventSchema).max(2048).optional(),
  flowEditMorph: z.boolean().optional(),
  flowEditSourceCaption: z.string().optional(),
  flowEditSourceLyrics: z.string().optional(),
  flowEditNMin: z.number().finite().min(0).max(1).optional(),
  flowEditNMax: z.number().finite().min(0).max(1).optional(),
  flowEditNAvg: z.number().int().min(1).max(16).optional(),
  retakeSeed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  retakeVariance: z.number().finite().min(0).max(1).optional(),
  sourceRepaintLatents: latentsUrlSchema.optional(),
};

export const editSchema = z.object({
  songId: z.string().min(1),
  stemId: z.string().optional(),
  sourceTakeId: z.string().optional(),
  userAddress: z.string().min(1),
  task: taskSchema,
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  srcAudioUrl: audioUrlSchema.optional(),
  seed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  bpm: z.number().finite().min(30).max(300).optional(),
  keyScale: z.string().optional(),
  timeSignature: z.string().optional(),
  vocalLanguage: z.string().optional(),
  modelQuality: modelSchema.optional(),
  modelVariant: modelSchema.optional(),
  qualityTier: qualityTierSchema.optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
  editMode: z.enum(['conservative', 'balanced', 'aggressive']).optional(),
  editStrength: z.number().finite().min(0).max(1).optional(),
  editLatentCrossfadeFrames: z.number().finite().int().min(0).optional(),
  editCrossfadeSec: z.number().finite().min(0).optional(),
  audioDuration: z.number().finite().min(5).optional(),
  remixStrength: z.number().finite().min(0).max(1).optional(),
  remixMode: remixModeSchema.optional(),
  globalCaption: z.string().optional(),
  trackName: z.string().optional(),
  trackClasses: z.array(z.string()).optional(),
  legoContextTrackIds: z.array(z.string()).optional(),
  voiceId: z.string().min(1).optional(),
  voiceMode: voiceModeSchema.optional(),
  voiceCoverStrength: z.number().finite().min(0).max(1).optional(),
  voiceBlend: z.number().finite().min(0).max(1).optional(),
  voicePitch: voicePitchSchema.optional(),
  voiceHarmony: z.boolean().optional(),
  voiceSpace: voiceSpaceSchema.optional(),
  vibratoRate: z.number().finite().min(0).max(12).optional(),
  vibratoDepth: z.number().finite().min(0).max(150).optional(),
  fryCorrection: z.number().finite().min(0).max(1).optional(),
  batchSize: z.number().int().min(1).max(2).optional(),
  variations: z.number().int().min(1).max(2).optional(),
  audioFormat: audioFormatSchema.optional(),
  inferMethod: z.enum(['ode', 'sde']).optional(),
  samplerMode: z.enum(['euler', 'heun']).optional(),
  cfgIntervalStart: z.number().finite().min(0).max(1).optional(),
  cfgIntervalEnd: z.number().finite().min(0).max(1).optional(),
  timesteps: z.string().min(1).optional(),
  audioCodeString: z.string().min(1).max(65_536).optional(),
  sections: z.array(sectionLayoutSchema).max(64).optional(),
  midiEvents: z.array(midiEventSchema).max(2048).optional(),
  flowEditMorph: z.boolean().optional(),
  flowEditSourceCaption: z.string().optional(),
  flowEditSourceLyrics: z.string().optional(),
  flowEditNMin: z.number().finite().min(0).max(1).optional(),
  flowEditNMax: z.number().finite().min(0).max(1).optional(),
  flowEditNAvg: z.number().int().min(1).max(16).optional(),
  retakeSeed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  retakeVariance: z.number().finite().min(0).max(1).optional(),
  sourceRepaintLatents: latentsUrlSchema.optional(),
  separatorMode: separatorModeSchema.optional(),
  separatorModel: separatorModelSchema.optional(),
  quality: separatorQualitySchema.optional(),
  mimoPasses: z.number().int().min(1).max(3).optional(),
  composition: compositionSchema.optional(),
});

export const editSectionSchema = z.object({
  ...baseSchema,
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  start: z.number().finite().min(0),
  end: z.number().finite().min(0),
  editMode: z.enum(['conservative', 'balanced', 'aggressive']).optional(),
  editStrength: z.number().finite().min(0).max(1).optional(),
  editLatentCrossfadeFrames: z.number().finite().int().min(0).optional(),
  editCrossfadeSec: z.number().finite().min(0).optional(),
  composition: compositionSchema.optional(),
}).refine((p) => p.end > p.start, { message: 'Edit end must be greater than start' });

export const layerSchema = z.object({
  ...baseSchema,
  prompt: z.string().min(1),
  lyrics: z.string().optional(),
  trackName: z.string().optional(),
  trackClasses: z.array(z.string()).optional(),
  audioDuration: z.number().finite().min(5).optional(),
  legoContextTrackIds: z.array(z.string()).optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
});

export const commitSchema = z.object({
  songId: z.string().min(1),
  message: z.string().min(1),
  userAddress: z.string().min(10),
  timelineSnapshot: z.record(z.string(), z.any()).optional(),
  snapshot: z.record(z.string(), z.any()).optional(),
});

export const extendSchema = z.object({
  ...baseSchema,
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  audioDuration: z.number().finite().min(5),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
  editMode: z.enum(['conservative', 'balanced', 'aggressive']).optional(),
  editStrength: z.number().finite().min(0).max(1).optional(),
  editLatentCrossfadeFrames: z.number().finite().int().min(0).optional(),
  editCrossfadeSec: z.number().finite().min(0).optional(),
  composition: compositionSchema.optional(),
});

export const accompanySchema = z.object({
  ...baseSchema,
  prompt: z.string().min(1),
  lyrics: z.string().optional(),
  trackClasses: z.array(z.string()).optional(),
  audioDuration: z.number().finite().min(5).optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
  composition: compositionSchema.optional(),
}).superRefine((value, ctx) => {
  const s = value.editStart ?? value.start;
  const e = value.editEnd ?? value.end;
  if ((s !== undefined) !== (e !== undefined)) {
    ctx.addIssue({ code: 'custom', path: [s === undefined ? 'start' : 'end'], message: 'Both start and end are required for a section accompaniment' });
  } else if (s !== undefined && e !== undefined && e <= s) {
    ctx.addIssue({ code: 'custom', path: ['end'], message: 'Section end must be greater than start' });
  }
});

export const remixSchema = z.object({
  ...baseSchema,
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  remixStrength: z.number().finite().min(0).max(1).optional(),
  remixMode: remixModeSchema.optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
  composition: compositionSchema.optional(),
}).superRefine((value, ctx) => {
  if (value.remixMode === 'voice') {
    if (!value.voiceId) {
      ctx.addIssue({ code: 'custom', path: ['voiceId'], message: 'Select a voice for voice swap remix' });
    }
  } else if (!value.prompt || !value.prompt.trim()) {
    ctx.addIssue({ code: 'custom', path: ['prompt'], message: 'Prompt is required for remix' });
  }
});

export const editorVoiceSchema = z.object({
  songId: z.string().min(1),
  trackId: z.string().min(1).optional(),
  stemId: z.string().min(1).optional(),
  sourceTakeId: z.string().min(1).optional(),
  srcAudioUrl: audioUrlSchema.optional(),
  startSec: z.number().finite().min(0),
  endSec: z.number().finite().min(0),
  name: z.string().trim().min(1).max(80),
  mode: voiceModeSchema.default('instant'),
  originMode: z.enum(['self', 'other']).optional(),
  biometricConsent: z.boolean().optional(),
}).refine((value) => value.endSec > value.startSec, {
  message: 'endSec must be greater than startSec',
});

export const separateSchema = z.object({
  ...baseSchema,
  stemType: z.string().optional(),
  separatorMode: separatorModeSchema.optional(),
  separatorModel: separatorModelSchema.optional(),
  quality: separatorQualitySchema.optional(),
  mimoPasses: z.number().int().min(1).max(3).optional(),
  audioFormat: z.enum(['wav', 'wav32', 'flac', 'mp3']).optional(),
});

export const applySchema = z.object({
  ...baseSchema,
  task: taskSchema,
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
  audioDuration: z.number().finite().min(5).optional(),
  remixStrength: z.number().finite().min(0).max(1).optional(),
  remixMode: remixModeSchema.optional(),
  editMode: z.enum(['conservative', 'balanced', 'aggressive']).optional(),
  editStrength: z.number().finite().min(0).max(1).optional(),
  editLatentCrossfadeFrames: z.number().finite().int().min(0).optional(),
  editCrossfadeSec: z.number().finite().min(0).optional(),
  trackName: z.string().optional(),
  trackClasses: z.array(z.string()).optional(),
  legoContextTrackIds: z.array(z.string()).optional(),
  stemType: z.string().optional(),
  separatorMode: separatorModeSchema.optional(),
  separatorModel: separatorModelSchema.optional(),
  quality: separatorQualitySchema.optional(),
  mimoPasses: z.number().int().min(1).max(3).optional(),
  srcAudioUrl: audioUrlSchema.optional(),
  composition: compositionSchema.optional(),
});

export const sliceSchema = z.object({
  songId: z.string().min(1),
  stemId: z.string().optional(),
  sourceTakeId: z.string().optional(),
  srcAudioUrl: audioUrlSchema.optional(),
  start: z.number().finite().min(0),
  end: z.number().finite().min(0),
}).refine((params) => params.end > params.start);

export const extractAiSchema = z.object({
  ...baseSchema,
  trackName: z.string().optional(),
  stemType: z.string().optional(),
  separatorMode: separatorModeSchema.optional(),
  separatorModel: separatorModelSchema.optional(),
  quality: separatorQualitySchema.optional(),
  mimoPasses: z.number().int().min(1).max(3).optional(),
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
});

export const wipPayloadSchema = z.object({
  branchId: z.string().min(1).max(128).optional(),
  sectionEdits: z.array(z.any()).optional(),
  masterEq: z.record(z.string(), z.any()).optional(),
  matchTargetLufs: z.number().finite().optional(),
  automationLanes: z.array(z.any()).optional(),
  modRoutes: z.array(z.any()).optional(),
  synthLanes: z.array(z.any()).optional(),
  synthTracks: z.array(z.any()).optional(),
  trackEdits: z.record(z.string(), z.any()).optional(),
  dirtyFlags: z.object({
    lanes: z.boolean().optional(),
    mixer: z.boolean().optional(),
    fx: z.boolean().optional(),
    sculpt: z.boolean().optional(),
  }).optional(),
  originals: z.array(z.object({ start: z.number().finite(), end: z.number().finite() })).optional(),
  bpm: z.number().finite().min(30).max(300).optional(),
  sectionGain: z.number().finite().optional(),
  sectionLow: z.number().finite().optional(),
  sectionMid: z.number().finite().optional(),
  sectionHigh: z.number().finite().optional(),
});

const boundQueryNumber = z.string().regex(/^\d+(?:\.\d+)?$/).transform(Number).pipe(z.number().finite().min(0)).optional();

export const statusQuerySchema = z.object({
  songId: z.string().min(1),
  stemId: z.string().optional(),
  userAddress: z.string().min(10),
  task: taskSchema,
  prompt: z.string().optional(),
  editStart: boundQueryNumber,
  editEnd: boundQueryNumber,
}).refine((p) => p.editStart === undefined || p.editEnd === undefined || p.editEnd > p.editStart);

export const activateSchema = z.object({
  songId: z.string().min(1),
  stemId: z.string().optional(),
  takeId: z.string().min(1),
  userAddress: z.string().min(10).optional(),
  action: z.enum(['base', 'merge']).optional(),
  composition: z.object({
    placements: z.array(z.object({ takeId: z.string().min(1), shift: z.number().finite() })).optional(),
    takeIds: z.array(z.string().min(1)).default([]),
    layerNames: z.array(z.string().min(1)).optional(),
    region: z.object({ start: z.number().finite().min(0), end: z.number().finite().positive() }),
    audioOffset: z.number().finite().min(0).optional(),
    original: z.boolean(),
    commitId: z.string().nullable(),
    srcAudioUrl: z.url(),
  }).optional(),
});

export const mixerSchema = z.object({
  volume: z.number().finite().min(0).optional(),
  pan: z.number().finite().min(-1).max(1).optional(),
  is_muted: z.boolean().optional(),
  is_solo: z.boolean().optional(),
});
