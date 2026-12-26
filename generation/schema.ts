import { z } from 'zod';
import { instrumentTagsSchema } from '../options/tags.js';

export const generateSchema = z.object({
  creatorAddress: z.string().min(10), prompt: z.string().optional().default(''),
  title: z.string().optional(), image: z.string().optional(), albumId: z.string().optional(), lyrics: z.string().optional(), instrumental: z.boolean().optional(),
  modelVariant: z.enum(['turbo', 'sft']).default('turbo'),
  vocalLanguage: z.string().optional(),
  bpm: z.number().finite().min(30).max(300).optional(), keyScale: z.string().optional(),
  audioDuration: z.number().finite().min(5).max(300).optional(), seed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(), voiceId: z.string().min(1).optional(),
  voiceCoverStrength: z.number().finite().min(0).max(1).optional(),
  voicePitch: z.union([z.literal('auto'), z.number().int().min(-12).max(12)]).optional(),
  voiceHarmony: z.boolean().optional(),
  fryCorrection: z.number().finite().min(0).max(1).optional(),
  tags: z.array(z.string()).optional(),
  genres: z.array(z.string()).optional(), production: z.array(z.string()).optional(), mood: z.array(z.string()).optional(), vocal: z.array(z.string()).optional(), instruments: instrumentTagsSchema.optional(),
  timeSignature: z.enum(['2', '3', '4', '6']).optional(),
  voiceMode: z.enum(['instant', 'trained']).optional(),
  thinking: z.boolean().optional(),
  useAdg: z.boolean().optional(),
  lmCfgScale: z.number().finite().min(1).max(5).optional(),
  lmTemperature: z.number().finite().min(0.1).max(2).optional(),
}).strict().superRefine((value, context) => {
  const promptTrimmed = (value.prompt ?? '').trim();
  if (promptTrimmed.length > 0 && promptTrimmed.length < 3) {
    context.addIssue({ code: 'custom', path: ['prompt'], message: 'Prompt must be at least 3 characters' });
  }
  const hasPrompt = promptTrimmed.length >= 3;
  const hasLyrics = (value.lyrics ?? '').trim().length >= 3;
  const hasTags = [value.tags, value.genres, value.production, value.mood, value.instrumental ? [] : value.vocal, value.instruments]
    .some(list => Array.isArray(list) && list.some(tag => tag.trim().length > 0));
  if (value.instrumental && !hasPrompt && !hasTags) {
    context.addIssue({ code: 'custom', path: ['prompt'], message: 'Prompt is required for instrumental songs (min 3 chars)' });
  } else if (!value.instrumental && !hasPrompt && !hasLyrics && !hasTags) {
    context.addIssue({ code: 'custom', path: ['prompt'], message: 'Either prompt or lyrics is required for non-instrumental songs' });
  }
  if (value.instrumental && (value.voiceId || value.voiceMode)) {
    context.addIssue({ code: 'custom', path: ['voiceId'], message: 'Voice cannot be used on instrumental songs' });
  }
  if (value.voiceId && !value.voiceMode) context.addIssue({ code: 'custom', path: ['voiceMode'], message: 'Choose instant or trained voice mode' });
  if (value.voiceMode === 'trained' && !value.voiceId) context.addIssue({ code: 'custom', path: ['voiceId'], message: 'A trained voice requires its saved voice ID' });
  if (value.voiceMode === 'instant' && !value.voiceId) context.addIssue({ code: 'custom', path: ['voiceId'], message: 'An instant voice requires its saved voice ID' });
});
