import type { FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { extractSessionToken, verifyComposeToken } from '../../../broker/compose.js';
import { RequestError } from '../../../databases/error.js';
import { readSong, readUser } from '../../../databases/guard.js';
import { isValidVideoStyle, MAX_CONCEPT_STYLES } from '../../../options/catalog.js';
import { MAX_ASSETS, type Shot, type Wip } from '../types.js';

export const qualitySchema = z.enum(['544p', '720p', '1080p']);
export const styleSchema = z.string().refine(isValidVideoStyle, 'Invalid visual style');
export const stylesSchema = z.array(styleSchema).max(MAX_CONCEPT_STYLES);
export const transitionSchema = z.enum([
  'cut',
  'flash',
  'whip',
  'punch',
  'dissolve',
  'fade',
  'blur',
  'iris',
  'radial',
  'zoom',
]);
export const editKindSchema = z.enum(['restyle', 'retake', 'day_to_night', 'clean_plate', 'refine']);
export const upscaleSchema = z.enum(['none', '1080p', '4k']);
export const upscaleTargetSchema = z.enum(['1080p', '4k']);
export const sketchModeSchema = z.enum(['none', 'half', 'all', 'section', 'shots']);

export const conceptsBody = z.object({
  songId: z.string().min(1),
  instruction: z.string().max(1500).optional(),
  quality: qualitySchema.optional(),
  style: styleSchema.optional(),
  styles: stylesSchema.optional(),
});

export const conceptSingleBody = z.object({
  songId: z.string().min(1),
  conceptId: z.string().min(1).max(64),
  instruction: z.string().min(1).max(1500),
  style: styleSchema.optional(),
});

export const conceptApproveBody = z.object({
  songId: z.string().min(1),
  conceptId: z.string().min(1).max(64),
});

export const storyboardBody = z.object({
  songId: z.string().min(1),
  instruction: z.string().max(1500).optional(),
  sectionId: z.string().max(64).optional(),
  shotId: z.string().max(64).optional(),
  quality: qualitySchema.optional(),
  style: styleSchema.optional(),
});

export const songIdBody = z.object({
  songId: z.string().min(1),
});

export const cancelBody = z.object({
  songId: z.string().min(1),
  jobId: z.string().min(1).max(64).optional(),
});

export const shotPatchBody = z.object({
  songId: z.string().min(1),
  shotId: z.string().min(1).max(64),
  prompt: z.string().max(4000).optional(),
  camera: z.string().max(300).optional(),
  motion: z.string().max(300).optional(),
  lipSync: z.boolean().optional(),
  vocalCue: z.string().max(400).optional(),
  continuity: z.enum(['continue', 'cut']).optional(),
  audioTrack: z.enum(['vocals', 'drums', 'bass', 'other', 'guitar', 'piano', 'instrumental', 'mix', 'none']).optional(),
  mode: z.enum(['image', 'refs', 'text']).optional(),
  transition: transitionSchema.optional(),
  accent: z.enum(['none', 'pulse', 'ramp', 'strobe']).optional(),
  startFramePrompt: z.string().max(4000).optional(),
  endFramePrompt: z.string().max(4000).optional(),
  assetIds: z.array(z.string().max(64)).max(MAX_ASSETS).optional(),
  splitAtSec: z.number().positive().optional(),
  approved: z.boolean().optional(),
  activeTakeId: z.string().max(64).optional(),
  trimInSec: z.number().min(0).max(30).optional(),
  syncNudgeMs: z.number().min(-500).max(500).optional(),
  mergeWithNext: z.boolean().optional(),
  delete: z.boolean().optional(),
});

export const sketchBody = z.object({
  songId: z.string().min(1),
  mode: sketchModeSchema.optional(),
  sectionId: z.string().max(64).optional(),
  shotIds: z.array(z.string().min(1).max(64)).max(200).optional(),
  onlyUnsketched: z.boolean().optional(),
});

export const biblePatchBody = z.object({
  songId: z.string().min(1),
  concept: z.string().max(800).optional(),
  look: z.string().max(800).optional(),
  palette: z.string().max(500).optional(),
  lens: z.string().max(500).optional(),
  lighting: z.string().max(500).optional(),
  motif: z.string().max(500).optional(),
  quality: qualitySchema.optional(),
  style: styleSchema.optional(),
  styles: stylesSchema.optional(),
});

const bboxCoordsSchema = z.tuple([
  z.number().min(0).max(1000),
  z.number().min(0).max(1000),
  z.number().min(0).max(1000),
  z.number().min(0).max(1000),
]);

const bboxSchema = z.object({
  id: z.string().min(1).max(64),
  from: z.string().max(32).optional(),
  bbox: bboxCoordsSchema.optional(),
  src_bbox: bboxCoordsSchema.nullable().optional(),
  tgt_bbox: bboxCoordsSchema.nullable().optional(),
  desc: z.string().max(400).optional(),
});

export const frameBody = z.object({
  songId: z.string().min(1),
  target: z.enum(['start', 'end', 'asset']),
  shotId: z.string().max(64).optional(),
  assetId: z.string().max(64).optional(),
  label: z.string().max(80).optional(),
  role: z.enum(['character', 'world', 'style', 'prop']).optional(),
  prompt: z.string().min(1).max(4000),
  edit: z.boolean().optional(),
  imageSize: z.enum(['1K', '2K']).optional(),
  bboxes: z.array(bboxSchema).max(24).optional(),
});

export const renderBody = z.object({
  songId: z.string().min(1),
  quality: qualitySchema.optional(),
  sectionId: z.string().max(64).optional(),
  shotId: z.string().max(64).optional(),
  onlyUnrendered: z.boolean().optional(),
});

export const editClipBody = z.object({
  songId: z.string().min(1),
  shotId: z.string().min(1).max(64),
  instruction: z.string().min(1).max(800),
  quality: qualitySchema.optional(),
  editKind: editKindSchema.optional(),
  startTime: z.number().min(0).max(20).optional(),
  endTime: z.number().min(0).max(20).optional(),
  maskUrl: z.string().url().optional(),
  maskB64: z.string().max(15_000_000).optional(),
  bboxes: z.array(bboxSchema).max(24).optional(),
});

export const assembleBody = z.object({
  songId: z.string().min(1),
  useProducer: z.boolean().optional(),
  instruction: z.string().max(800).optional(),
  upscale: upscaleSchema.optional(),
  saveAfter: z.boolean().optional(),
});

export const upscaleBody = z.object({
  songId: z.string().min(1),
  target: upscaleTargetSchema,
  saveAfter: z.boolean().optional(),
});

export interface State {
  input?: any;
  wip?: Wip | null;
  sketchTargets?: Shot[];
  renderTargets?: Shot[];
  renderSkippedApproved?: number;
  shotRenderLocked?: boolean;
  editShot?: Shot;
}

export function getDirectorState(request: FastifyRequest): State {
  const req = request as FastifyRequest & { directorState?: State };
  if (!req.directorState) req.directorState = {};
  return req.directorState;
}

export async function hydrateSessionUserHeader(request: FastifyRequest): Promise<boolean> {
  if (typeof request.headers['x-session-user-address'] === 'string' && request.headers['x-session-user-address'].trim()) {
    return true;
  }
  const verified = (request as FastifyRequest & { verifiedSession?: { sub?: string } }).verifiedSession;
  if (verified?.sub) {
    request.headers['x-session-user-address'] = verified.sub;
    return true;
  }
  const token = extractSessionToken(request);
  if (token) {
    const payload = await verifyComposeToken(token);
    if (payload?.sub) {
      request.headers['x-session-user-address'] = payload.sub;
      return true;
    }
  }
  return false;
}

export function prepareDirectorRoute<T extends { songId: string }>(
  schema: z.ZodType<T>,
  invalidMessage: string,
  precheck?: (input: T, request: FastifyRequest, reply: FastifyReply) => Promise<void> | void
) {
  return async function directorPreHandler(request: FastifyRequest, reply: FastifyReply) {
    const hydrated = await hydrateSessionUserHeader(request);
    if (!hydrated) {
      try {
        readUser(request);
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(401).send({ error: 'Verified session authentication is required' });
      }
    }
    const parsed = schema.safeParse(request.body ?? {});
    if (!parsed.success) {
      return reply.code(400).send({ error: invalidMessage });
    }
    const state = getDirectorState(request);
    state.input = parsed.data;

    try {
      await readSong(request, parsed.data.songId);
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(403).send({ error: 'Unauthorized' });
    }

    if (precheck) {
      await precheck(parsed.data, request, reply);
    }
  };
}

export async function authorizeSongOrReply(request: FastifyRequest, reply: FastifyReply, songId: string): Promise<boolean> {
  try {
    await readSong(request, songId);
    return true;
  } catch (err: any) {
    if (err instanceof RequestError) {
      reply.code(err.statusCode).send({ error: err.message });
    } else {
      reply.code(403).send({ error: 'Unauthorized' });
    }
    return false;
  }
}
