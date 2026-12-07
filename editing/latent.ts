import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { readSong } from '../databases/guard.js';
import { client, type Release } from '../generation/client.js';
import { waitForInFlightAudio } from '../storage/r2.js';
import { canonicalUrl } from './lineage.js';
import { audioFormatSchema, audioUrlSchema, modelSchema, qualityTierSchema } from './schema.js';
import { service } from './service.js';

export const latentMorphSchema = z.object({
  songId: z.string().min(1),
  stemId: z.string().optional(),
  srcAudioUrl: audioUrlSchema.optional(),
  prompt: z.string().min(1),
  lyrics: z.string().optional(),
  sourceCaption: z.string().default(''),
  sourceLyrics: z.string().default(''),
  nMin: z.number().finite().min(0).max(1).default(0.1),
  nMax: z.number().finite().min(0).max(1).default(0.85),
  nAvg: z.number().int().min(1).max(16).default(1),
  remixStrength: z.number().finite().min(0).max(1).default(0.65),
  remixMode: z.enum(['style', 'preserve']).default('preserve'),
  qualityTier: qualityTierSchema.optional(),
  modelQuality: modelSchema.optional(),
  batchSize: z.number().int().min(1).max(4).optional(),
  audioFormat: audioFormatSchema.optional(),
  seed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  retakeSeed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  retakeVariance: z.number().finite().min(0).max(1).optional(),
  loraPath: z.string().min(1).optional(),
  loraManifestUrl: audioUrlSchema.optional(),
  loraManifestDigest: z.string().regex(/^[0-9a-f]{64}$/).optional(),
  loraAlpha: z.number().finite().min(0).max(1).optional(),
  adapterType: z.enum(['lora', 'lokr']).optional(),
}).refine((p) => p.nMax >= p.nMin, { message: 'nMax must be greater than or equal to nMin' });

export const latentRepaintSchema = z.object({
  songId: z.string().min(1),
  stemId: z.string().optional(),
  srcAudioUrl: audioUrlSchema.optional(),
  sourceRepaintLatents: z.string().min(1).optional(),
  prompt: z.string().optional(),
  lyrics: z.string().optional(),
  start: z.number().finite().min(0),
  end: z.number().finite().min(0),
  editMode: z.enum(['conservative', 'balanced', 'aggressive']).default('balanced'),
  editStrength: z.number().finite().min(0).max(1).default(0.5),
  editLatentCrossfadeFrames: z.number().int().min(0).optional(),
  editCrossfadeSec: z.number().finite().min(0).optional(),
  qualityTier: qualityTierSchema.optional(),
  modelQuality: modelSchema.optional(),
  batchSize: z.number().int().min(1).max(4).optional(),
  audioFormat: audioFormatSchema.optional(),
  seed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  retakeSeed: z.number().int().min(0).max(Number.MAX_SAFE_INTEGER).optional(),
  retakeVariance: z.number().finite().min(0).max(1).optional(),
  loraPath: z.string().min(1).optional(),
  loraManifestUrl: audioUrlSchema.optional(),
  loraManifestDigest: z.string().regex(/^[0-9a-f]{64}$/).optional(),
  loraAlpha: z.number().finite().min(0).max(1).optional(),
  adapterType: z.enum(['lora', 'lokr']).optional(),
}).refine((p) => p.end > p.start, { message: 'Repaint end must be greater than start' });

export const latentCodesSchema = z.object({
  songId: z.string().min(1),
  srcAudioUrl: audioUrlSchema.optional(),
  mode: z.enum(['codes', 'analysis', 'full-analysis']).default('codes'),
  modelQuality: modelSchema.default('base'),
});

export const latentUnifiedSchema = z.discriminatedUnion('mode', [
  latentMorphSchema.extend({ mode: z.literal('morph') }),
  latentRepaintSchema.extend({ mode: z.literal('repaint') }),
  latentCodesSchema.extend({ mode: z.literal('codes') }),
]);

export async function dispatchFlowMorph(
  parsed: z.infer<typeof latentMorphSchema>,
  userAddress: string,
) {
  return service.dispatchEditTask({
    songId: parsed.songId,
    stemId: parsed.stemId,
    userAddress,
    task: 'remix',
    srcAudioUrl: parsed.srcAudioUrl,
    prompt: parsed.prompt,
    lyrics: parsed.lyrics,
    remixStrength: parsed.remixStrength,
    remixMode: parsed.remixMode,
    qualityTier: parsed.qualityTier,
    modelQuality: parsed.modelQuality,
    batchSize: parsed.batchSize,
    audioFormat: parsed.audioFormat,
    seed: parsed.seed,
    retakeSeed: parsed.retakeSeed,
    retakeVariance: parsed.retakeVariance,
    flowEditMorph: true,
    flowEditSourceCaption: parsed.sourceCaption,
    flowEditSourceLyrics: parsed.sourceLyrics,
    flowEditNMin: parsed.nMin,
    flowEditNMax: parsed.nMax,
    flowEditNAvg: parsed.nAvg,
    loraPath: parsed.loraPath,
    loraManifestUrl: parsed.loraManifestUrl,
    loraManifestDigest: parsed.loraManifestDigest,
    loraAlpha: parsed.loraAlpha,
    adapterType: parsed.adapterType,
  });
}

export async function dispatchLatentRepaint(
  parsed: z.infer<typeof latentRepaintSchema>,
  userAddress: string,
) {
  return service.dispatchEditTask({
    songId: parsed.songId,
    stemId: parsed.stemId,
    userAddress,
    task: 'edit',
    srcAudioUrl: parsed.srcAudioUrl,
    sourceRepaintLatents: parsed.sourceRepaintLatents,
    prompt: parsed.prompt,
    lyrics: parsed.lyrics,
    editStart: parsed.start,
    editEnd: parsed.end,
    editMode: parsed.editMode,
    editStrength: parsed.editStrength,
    editLatentCrossfadeFrames: parsed.editLatentCrossfadeFrames,
    editCrossfadeSec: parsed.editCrossfadeSec,
    qualityTier: parsed.qualityTier,
    modelQuality: parsed.modelQuality,
    batchSize: parsed.batchSize,
    audioFormat: parsed.audioFormat,
    seed: parsed.seed,
    retakeSeed: parsed.retakeSeed,
    retakeVariance: parsed.retakeVariance,
    loraPath: parsed.loraPath,
    loraManifestUrl: parsed.loraManifestUrl,
    loraManifestDigest: parsed.loraManifestDigest,
    loraAlpha: parsed.loraAlpha,
    adapterType: parsed.adapterType,
  });
}

export async function dispatchSemanticCodes(
  parsed: z.infer<typeof latentCodesSchema>,
  fallbackSongUrl: string,
) {
  const srcAudio = canonicalUrl(parsed.srcAudioUrl || fallbackSongUrl);
  if (!srcAudio) {
    throw Object.assign(new Error('Source audio URL is required for semantic code extraction'), { statusCode: 400 });
  }
  await waitForInFlightAudio(srcAudio);
  const model = `acestep-v15-xl-${parsed.modelQuality}`;
  const operationId = `codes-${randomUUID()}`;
  const workerPayload: Record<string, unknown> = {
    model,
    task: 'cover',
    task_type: 'cover',
    src_audio_path: srcAudio,
    thinking: false,
    extract_codes_only: parsed.mode === 'codes',
    analysis_only: parsed.mode === 'analysis',
    full_analysis_only: parsed.mode === 'full-analysis',
    batch_size: 1,
    audio_format: 'wav',
  };
  const response = await client.releaseTask(workerPayload as Release, { idempotencyKey: operationId });
  return {
    taskId: response.task_id,
    status: response.status,
    songId: parsed.songId,
    mode: parsed.mode,
    model,
  };
}

export const latentEditingRoutes: FastifyPluginAsync = async (fastify) => {
  fastify.post('/latent/morph', async (request, reply) => {
    try {
      const parsed = latentMorphSchema.parse(request.body);
      const { userAddress, song } = await readSong(request, parsed.songId);
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const res = await dispatchFlowMorph(parsed, userAddress);
      return reply.status(202).send(res);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Flow-matching morph failed to initiate',
      });
    }
  });

  fastify.post('/latent/repaint', async (request, reply) => {
    try {
      const parsed = latentRepaintSchema.parse(request.body);
      const { userAddress, song } = await readSong(request, parsed.songId);
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const res = await dispatchLatentRepaint(parsed, userAddress);
      return reply.status(202).send(res);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Latent repaint failed to initiate',
      });
    }
  });

  fastify.post('/latent/codes', async (request, reply) => {
    try {
      const parsed = latentCodesSchema.parse(request.body);
      const { song } = await readSong(request, parsed.songId);
      const res = await dispatchSemanticCodes(parsed, song.url);
      return reply.status(202).send(res);
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Semantic code extraction failed to initiate',
      });
    }
  });

  fastify.post('/latent', async (request, reply) => {
    try {
      const raw = (request.body ?? {}) as Record<string, unknown>;
      const mode = raw.mode;
      if (mode === 'morph') {
        const parsed = latentMorphSchema.parse(raw);
        const { userAddress, song } = await readSong(request, parsed.songId);
        if (song?.metadata_cid) return reply.status(409).send({ error: 'Open an editable version before changing this song' });
        return reply.status(202).send(await dispatchFlowMorph(parsed, userAddress));
      }
      if (mode === 'repaint') {
        const parsed = latentRepaintSchema.parse(raw);
        const { userAddress, song } = await readSong(request, parsed.songId);
        if (song?.metadata_cid) return reply.status(409).send({ error: 'Open an editable version before changing this song' });
        return reply.status(202).send(await dispatchLatentRepaint(parsed, userAddress));
      }
      if (mode === 'codes' || mode === 'analysis' || mode === 'full-analysis') {
        const parsed = latentCodesSchema.parse(raw);
        const { song } = await readSong(request, parsed.songId);
        return reply.status(202).send(await dispatchSemanticCodes(parsed, song.url));
      }
      return reply.status(400).send({ error: 'Latent mode must be morph, repaint, or codes' });
    } catch (err: any) {
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: err.message || 'Latent editing failed to initiate',
      });
    }
  });
};
