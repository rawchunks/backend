import { z } from 'zod';

export const audioUrlSchema = z.string().refine((value) => !/^[a-z][a-z\d+.-]*:/i.test(value) || /^https?:\/\//i.test(value));

export const taskSchema = z.enum(['edit', 'lego', 'complete', 'extend', 'remix', 'extract']);
export const modelSchema = z.enum(['turbo', 'sft', 'base']);
export const qualityTierSchema = z.enum(['fast', 'studio', 'master']);
export const separatorModeSchema = z.enum(['pro-vocals', 'hybrid', 'standard']);
export const separatorModelSchema = z.enum(['htdemucs', 'bs_roformer', 'hybrid', 'stems_cpp']);
export const audioFormatSchema = z.enum(['wav', 'wav32', 'flac', 'mp3', 'opus']);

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
  voiceMode: z.enum(['reference', 'trained']).optional(),
  voiceCoverStrength: z.number().finite().min(0).max(1).optional(),
  refAudioUrl: audioUrlSchema.optional(),
  batchSize: z.number().int().min(1).max(4).optional(),
  variations: z.number().int().min(1).max(4).optional(),
  audioFormat: audioFormatSchema.optional(),
  inferMethod: z.enum(['ode', 'sde']).optional(),
  samplerMode: z.enum(['euler', 'heun']).optional(),
  cfgIntervalStart: z.number().finite().min(0).max(1).optional(),
  cfgIntervalEnd: z.number().finite().min(0).max(1).optional(),
  timesteps: z.string().min(1).optional(),
  flowEditMorph: z.boolean().optional(),
  flowEditSourceCaption: z.string().optional(),
  flowEditSourceLyrics: z.string().optional(),
  flowEditNMin: z.number().finite().min(0).max(1).optional(),
  flowEditNMax: z.number().finite().min(0).max(1).optional(),
  flowEditNAvg: z.number().int().min(1).max(16).optional(),
  retakeSeed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  retakeVariance: z.number().finite().min(0).max(1).optional(),
  sourceRepaintLatents: z.string().min(1).optional(),
  loraPath: z.string().min(1).optional(),
  loraManifestUrl: audioUrlSchema.optional(),
  loraManifestDigest: z.string().regex(/^[0-9a-f]{64}$/).optional(),
  loraAlpha: z.number().finite().min(0).max(1).optional(),
  adapterType: z.enum(['lora', 'lokr']).optional(),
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
  remixMode: z.enum(['style', 'preserve']).optional(),
  globalCaption: z.string().optional(),
  trackName: z.string().optional(),
  trackClasses: z.array(z.string()).optional(),
  legoContextTrackIds: z.array(z.string()).optional(),
  voiceId: z.string().min(1).optional(),
  voiceMode: z.enum(['reference', 'trained']).optional(),
  voiceCoverStrength: z.number().finite().min(0).max(1).optional(),
  refAudioUrl: audioUrlSchema.optional(),
  batchSize: z.number().int().min(1).max(4).optional(),
  variations: z.number().int().min(1).max(4).optional(),
  audioFormat: audioFormatSchema.optional(),
  inferMethod: z.enum(['ode', 'sde']).optional(),
  samplerMode: z.enum(['euler', 'heun']).optional(),
  cfgIntervalStart: z.number().finite().min(0).max(1).optional(),
  cfgIntervalEnd: z.number().finite().min(0).max(1).optional(),
  timesteps: z.string().min(1).optional(),
  flowEditMorph: z.boolean().optional(),
  flowEditSourceCaption: z.string().optional(),
  flowEditSourceLyrics: z.string().optional(),
  flowEditNMin: z.number().finite().min(0).max(1).optional(),
  flowEditNMax: z.number().finite().min(0).max(1).optional(),
  flowEditNAvg: z.number().int().min(1).max(16).optional(),
  retakeSeed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  retakeVariance: z.number().finite().min(0).max(1).optional(),
  sourceRepaintLatents: z.string().min(1).optional(),
  loraPath: z.string().min(1).optional(),
  loraManifestUrl: audioUrlSchema.optional(),
  loraManifestDigest: z.string().regex(/^[0-9a-f]{64}$/).optional(),
  loraAlpha: z.number().finite().min(0).max(1).optional(),
  adapterType: z.enum(['lora', 'lokr']).optional(),
  separatorMode: separatorModeSchema.optional(),
  separatorModel: separatorModelSchema.optional(),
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
});

export const remixSchema = z.object({
  ...baseSchema,
  prompt: z.string().min(1),
  lyrics: z.string().optional(),
  remixStrength: z.number().finite().min(0).max(1).optional(),
  remixMode: z.enum(['style', 'preserve']).optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
});

export const separateSchema = z.object({
  ...baseSchema,
  stemType: z.string().optional(),
  separatorMode: separatorModeSchema.optional(),
  separatorModel: separatorModelSchema.optional(),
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
  remixMode: z.enum(['style', 'preserve']).optional(),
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
  srcAudioUrl: audioUrlSchema.optional(),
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
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  start: z.number().finite().min(0).optional(),
  end: z.number().finite().min(0).optional(),
  editStart: z.number().finite().min(0).optional(),
  editEnd: z.number().finite().min(0).optional(),
});

export const wipPayloadSchema = z.object({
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
