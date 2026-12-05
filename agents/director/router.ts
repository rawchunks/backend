import { createHash, randomUUID } from 'node:crypto';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { PassThrough } from 'node:stream';
import { z } from 'zod';
import {
  deferPayment,
  extractSessionToken,
  finalizeDirectorPayment,
  parseComposeToken,
  PRICING,
  priceSketches,
  priceVideoDuration,
  registerDirectorPayment,
  requireSessionPayment,
  SKETCH_ATOMICS,
  updateDirectorPayment,
  type SessionPaymentConfig,
} from '../../broker/payment.js';
import { valkey, withJobLock } from '../../broker/valkey.js';
import { projectSongs } from '../../databases/songs.js';
import { readSong, RequestError } from '../../databases/users.js';
import { deleteFromR2, filterInFlightUrls, getR2Url, playableUrl, serveMedia } from '../../storage/r2.js';
import {
  approveConcept,
  createEmptyPlan,
  mergeMessagesById,
  mergePlanIntoLatest,
  mergeTakesById,
  mutateWip,
  pickRicherReview,
  proposeConcepts,
  refineConcept,
  reflectAndRepairTake,
  runDirectorTurn,
  selectRenderTargets,
  selectSketchTargets,
  sketchShotsBatch,
  type AgentEvent,
  type SketchMode,
} from './agent.js';
import { assemblePreview, cleanupWipObjects, commitPreviewToSong, removeSavedVideo } from './assemble.js';
import {
  cancelVideoJobs,
  desiredBurstForPlan,
  editShotClip,
  formatUserError,
  prewarmRenderAssets,
  prewarmShotPrompt,
  renderBatch,
  resolutionRank,
  upscaleBatch,
  warmVideoFleet,
} from './clips.js';
import { planEdl } from './producer.js';
import { expandManualCaption, generateAsset, generateFrame, normalizeAndStoreUpload, selectKleinRefs } from './frames.js';
import { computeRenderSec, extractShotVocals, findPrimaryHit, snapToGrid } from './rhythm.js';
import { analyzeSong, analyzeSongFast, awaitDirectorSongContext } from './song.js';
import {
  abortJob,
  abortSongJobs,
  allShots,
  CancelledError,
  createCoalescedSaver,
  createIdleWip,
  createJobSignal,
  deleteWip,
  deriveStage,
  findShot,
  FPS,
  getWip,
  isAbortError,
  MAX_ASSETS,
  MAX_CONCEPT_FREE_EDITS,
  publishJobEvent as rawPublishJobEvent,
  pushTake,
  saveWip,
  selectTake,
  subscribeJobEvents,
  upsertJob,
  type Asset,
  type BBox,
  type EditKind,
  type Job,
  type Quality,
  type Resolution,
  type Shot,
  type Wip,
} from './state.js';

const HEARTBEAT_MS = 15_000;
const STALE_JOB_MS = 10 * 60_000;

const qualitySchema = z.enum(['544p', '720p', '1080p']);
const editKindSchema = z.enum(['restyle', 'retake', 'day_to_night', 'clean_plate', 'refine']);
const upscaleSchema = z.enum(['none', '1080p', '4k']);
const upscaleTargetSchema = z.enum(['1080p', '4k']);
const sketchModeSchema = z.enum(['none', 'half', 'all', 'section', 'shots']);

const conceptsBody = z.object({
  songId: z.string().min(1),
  instruction: z.string().max(1500).optional(),
  quality: qualitySchema.optional(),
});

const conceptSingleBody = z.object({
  songId: z.string().min(1),
  conceptId: z.string().min(1).max(64),
  instruction: z.string().min(1).max(1500),
});

const conceptApproveBody = z.object({
  songId: z.string().min(1),
  conceptId: z.string().min(1).max(64),
});

const storyboardBody = z.object({
  songId: z.string().min(1),
  instruction: z.string().max(1500).optional(),
  sectionId: z.string().max(64).optional(),
  shotId: z.string().max(64).optional(),
  quality: qualitySchema.optional(),
});

const planBody = z.object({
  songId: z.string().min(1),
  instruction: z.string().max(1500).optional(),
  sectionId: z.string().max(64).optional(),
  shotId: z.string().max(64).optional(),
  quality: qualitySchema.optional(),
});

const songIdBody = z.object({
  songId: z.string().min(1),
});

const cancelBody = z.object({
  songId: z.string().min(1),
  jobId: z.string().min(1).max(64).optional(),
});

const shotPatchBody = z.object({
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
  transition: z.enum(['cut', 'flash', 'whip', 'punch', 'dissolve', 'fade']).optional(),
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

const sketchBody = z.object({
  songId: z.string().min(1),
  mode: sketchModeSchema.optional(),
  sectionId: z.string().max(64).optional(),
  shotIds: z.array(z.string().min(1).max(64)).max(200).optional(),
  onlyUnsketched: z.boolean().optional(),
});

const biblePatchBody = z.object({
  songId: z.string().min(1),
  concept: z.string().max(800).optional(),
  look: z.string().max(800).optional(),
  palette: z.string().max(500).optional(),
  lens: z.string().max(500).optional(),
  lighting: z.string().max(500).optional(),
  motif: z.string().max(500).optional(),
  quality: qualitySchema.optional(),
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

const frameBody = z.object({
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

const renderBody = z.object({
  songId: z.string().min(1),
  quality: qualitySchema.optional(),
  sectionId: z.string().max(64).optional(),
  shotId: z.string().max(64).optional(),
  onlyUnrendered: z.boolean().optional(),
});

const editClipBody = z.object({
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

const assembleBody = z.object({
  songId: z.string().min(1),
  useProducer: z.boolean().optional(),
  instruction: z.string().max(800).optional(),
  upscale: upscaleSchema.optional(),
  saveAfter: z.boolean().optional(),
});

const upscaleBody = z.object({
  songId: z.string().min(1),
  target: upscaleTargetSchema,
  saveAfter: z.boolean().optional(),
});

type DirectorRequestState = {
  input?: any;
  wip?: Wip | null;
  sketchTargets?: Shot[];
  renderTargets?: Shot[];
  renderSkippedApproved?: number;
  shotRenderLocked?: boolean;
  editShot?: Shot;
};

function getDirectorState(request: FastifyRequest): DirectorRequestState {
  const req = request as FastifyRequest & { directorState?: DirectorRequestState };
  if (!req.directorState) req.directorState = {};
  return req.directorState;
}

function hydrateSessionUserHeader(request: FastifyRequest): boolean {
  if (typeof request.headers['x-session-user-address'] === 'string' && request.headers['x-session-user-address'].trim()) {
    return true;
  }
  const token = extractSessionToken(request);
  if (token) {
    const payload = parseComposeToken(token);
    if (payload?.sub) {
      request.headers['x-session-user-address'] = payload.sub;
      return true;
    }
  }
  return false;
}

function prepareDirectorRoute<T extends { songId: string }>(
  schema: z.ZodType<T>,
  invalidMessage: string,
  precheck?: (input: T, request: FastifyRequest, reply: FastifyReply) => Promise<void> | void
) {
  return async function directorPreHandler(request: FastifyRequest, reply: FastifyReply) {
    const parsed = schema.safeParse(request.body ?? {});
    if (!parsed.success) {
      return reply.code(400).send({ error: invalidMessage });
    }
    const state = getDirectorState(request);
    state.input = parsed.data;

    if (hydrateSessionUserHeader(request)) {
      try {
        await readSong(request, parsed.data.songId);
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(403).send({ error: 'Unauthorized' });
      }
    }

    if (precheck) {
      await precheck(parsed.data, request, reply);
    }
  };
}

function presentMediaUrl(
  url: string | null | undefined,
  inFlight?: ReadonlySet<string>,
): string | null | undefined {
  if (!url) return url;
  return playableUrl(url, '/api/video/media', inFlight);
}

function collectWipUrls(wip: Wip): string[] {
  const urls: string[] = [];
  if (wip.previewUrl) urls.push(wip.previewUrl);
  if (wip.concepts?.options) {
    for (const opt of wip.concepts.options) {
      for (const asset of opt.assets) {
        if (asset.url) urls.push(asset.url);
      }
      if (opt.openingFrame?.url) urls.push(opt.openingFrame.url);
    }
  }
  if (!wip.plan) return urls;
  for (const asset of wip.plan.bible.assets) {
    if (asset.url) urls.push(asset.url);
  }
  for (const sec of wip.plan.sections) {
    for (const sh of sec.shots) {
      if (sh.clipUrl) urls.push(sh.clipUrl);
      if (sh.startFrame?.url) urls.push(sh.startFrame.url);
      if (sh.endFrame?.url) urls.push(sh.endFrame.url);
      if (Array.isArray(sh.takes)) {
        for (const tk of sh.takes) {
          if (tk.url) urls.push(tk.url);
        }
      }
    }
  }
  return urls;
}

function presentWip(wip: Wip, inFlight?: ReadonlySet<string>): Wip {
  const previewUrl = presentMediaUrl(wip.previewUrl, inFlight);
  const presentedConcepts = wip.concepts
    ? {
        ...wip.concepts,
        options: wip.concepts.options.map((opt) => {
          const assets = opt.assets.map((asset) => {
            const url = presentMediaUrl(asset.url, inFlight) || asset.url;
            return url === asset.url ? asset : { ...asset, url };
          });
          const openingUrl = opt.openingFrame?.url
            ? presentMediaUrl(opt.openingFrame.url, inFlight) || opt.openingFrame.url
            : undefined;
          const openingFrame =
            opt.openingFrame && openingUrl !== undefined && openingUrl !== opt.openingFrame.url
              ? { ...opt.openingFrame, url: openingUrl }
              : opt.openingFrame;
          return { ...opt, assets, openingFrame };
        }),
      }
    : wip.concepts;

  if (!wip.plan) {
    if (previewUrl === wip.previewUrl && !wip.concepts) return wip;
    return {
      ...wip,
      ...(wip.previewUrl !== undefined ? { previewUrl } : {}),
      ...(wip.concepts ? { concepts: presentedConcepts } : {}),
    };
  }
  return {
    ...wip,
    ...(wip.previewUrl !== undefined ? { previewUrl } : {}),
    ...(wip.concepts ? { concepts: presentedConcepts } : {}),
    plan: {
      ...wip.plan,
      bible: {
        ...wip.plan.bible,
        assets: wip.plan.bible.assets.map((asset) => {
          const url = presentMediaUrl(asset.url, inFlight) || asset.url;
          return url === asset.url ? asset : { ...asset, url };
        }),
      },
      sections: wip.plan.sections.map((sec) => ({
        ...sec,
        shots: sec.shots.map((sh) => {
          const clipUrl = presentMediaUrl(sh.clipUrl, inFlight);
          const startUrl = sh.startFrame?.url
            ? presentMediaUrl(sh.startFrame.url, inFlight) || sh.startFrame.url
            : undefined;
          const endUrl = sh.endFrame?.url
            ? presentMediaUrl(sh.endFrame.url, inFlight) || sh.endFrame.url
            : undefined;
          const takes = Array.isArray(sh.takes)
            ? sh.takes.map((tk) => {
                const url = presentMediaUrl(tk.url, inFlight) || tk.url;
                return url === tk.url ? tk : { ...tk, url };
              })
            : sh.takes;
          return {
            ...sh,
            ...(sh.clipUrl !== undefined ? { clipUrl } : {}),
            ...(sh.startFrame && startUrl !== undefined && startUrl !== sh.startFrame.url
              ? { startFrame: { ...sh.startFrame, url: startUrl } }
              : {}),
            ...(sh.endFrame && endUrl !== undefined && endUrl !== sh.endFrame.url
              ? { endFrame: { ...sh.endFrame, url: endUrl } }
              : {}),
            ...(takes !== sh.takes ? { takes } : {}),
          };
        }),
      })),
    },
  };
}

async function presentWipAsync(wip: Wip): Promise<Wip> {
  const inFlight = await filterInFlightUrls(collectWipUrls(wip));
  return presentWip(wip, inFlight);
}

function presentEvent(event: Record<string, unknown>): Record<string, unknown> {
  let out = event;
  if (out.wip && typeof out.wip === 'object') {
    out = { ...out, wip: presentWip(out.wip as Wip) };
  }
  if (typeof out.url === 'string') {
    const live = presentMediaUrl(out.url);
    if (live && live !== out.url) {
      out = out === event ? { ...out, url: live } : { ...out, url: live };
    }
  }
  return out;
}

function publishJobEvent(songId: string, event: Record<string, unknown>): Promise<void> {
  return rawPublishJobEvent(songId, presentEvent(event));
}

function writeNdjson(stream: PassThrough, event: Record<string, unknown>): void {
  if (!stream.destroyed && !stream.writableEnded) {
    stream.write(`${JSON.stringify(presentEvent(event))}\n`);
  }
}

function openNdjsonStream(reply: FastifyReply): {
  stream: PassThrough;
  send: (event: Record<string, unknown>) => void;
  close: () => void;
} {
  const stream = new PassThrough();
  reply.header('Content-Type', 'application/x-ndjson; charset=utf-8');
  reply.header('Cache-Control', 'no-cache, no-transform');
  reply.header('X-Accel-Buffering', 'no');

  let closed = false;
  const heartbeat = setInterval(() => {
    writeNdjson(stream, { type: 'ping' });
  }, HEARTBEAT_MS);
  heartbeat.unref?.();

  const close = () => {
    if (closed) return;
    closed = true;
    clearInterval(heartbeat);
    if (!stream.destroyed && !stream.writableEnded) {
      stream.end();
    }
  };

  reply.raw.once('close', close);

  return {
    stream,
    send: (event) => {
      if (!closed) writeNdjson(stream, event);
    },
    close,
  };
}

async function settleAndEmit(
  request: FastifyRequest,
  songId: string,
  jobId: string,
  emitBoth: (ev: Record<string, unknown>) => void,
  terminalEvent:
    | Record<string, unknown>
    | (() => Promise<Record<string, unknown>>),
  succeeded: boolean,
  options?: { finalAmountWei?: string; reason?: string },
): Promise<void> {
  const payment = await finalizeDirectorPayment(request, songId, jobId, succeeded, options);
  const resolvedEvent = typeof terminalEvent === 'function' ? await terminalEvent() : terminalEvent;
  if (payment) {
    emitBoth({ type: 'payment', ...payment });
  }
  emitBoth(resolvedEvent);
}

function createJobRecord(
  type: Job['type'],
  label: string,
  detail?: string,
  targetIds?: string[]
): Job {
  const now = Date.now();
  return {
    id: `job-${randomUUID().slice(0, 8)}`,
    type,
    status: 'running',
    label,
    detail,
    targetIds,
    startedAt: now,
    updatedAt: now,
  };
}

function activeFreshJobs(wip: Wip | null | undefined): Job[] {
  if (!wip || !Array.isArray(wip.jobs)) return [];
  const now = Date.now();
  return wip.jobs.filter(
    (j) => j.status === 'running' && now - (j.updatedAt || j.startedAt || 0) < STALE_JOB_MS
  );
}

function collectShotR2Keys(shot: Shot): string[] {
  const keys = new Set<string>();
  if (shot.startFrame?.key) keys.add(shot.startFrame.key);
  if (shot.endFrame?.key) keys.add(shot.endFrame.key);
  if (shot.clipKey) keys.add(shot.clipKey);
  if (Array.isArray(shot.takes)) {
    for (const tk of shot.takes) {
      if (tk.key) keys.add(tk.key);
    }
  }
  return [...keys];
}

function reindexPlan(wip: Wip): void {
  if (!wip.plan) return;
  let idx = 0;
  for (const sec of wip.plan.sections) {
    for (const sh of sec.shots) {
      sh.index = idx++;
      sh.sectionId = sec.id;
    }
  }
}

/**
 * Short-duration state lock (~10ms) so quick metadata edits (`PATCH /shot`, `PATCH /bible`)
 * never block behind multi-minute background renders and never get clobbered by render saves.
 */
async function mutateWip<T>(songId: string, fn: (wip: Wip | null) => Promise<T> | T): Promise<T> {
  return withJobLock(`video:state:${songId}`, async () => {
    const cur = await getWip(songId, { consistent: true });
    return fn(cur);
  });
}

export const directorRouter: FastifyPluginAsync = async (fastify) => {
  /**
   * GET /video/wip/:songId
   * Read-only hydration: returns song, musical Score, and active Valkey WIP.
   * Defaults new projects to Standard `720p`.
   */
  fastify.get<{ Params: { songId: string } }>('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);

      const [existing, analyzed] = await Promise.all([
        getWip(songId, { consistent: true }).catch(() => null),
        analyzeSongFast(songId),
      ]);
      if (!analyzed) {
        return reply.code(404).send({ error: 'Song not found' });
      }

      const [projected] = await projectSongs([analyzed.song]);
      const wip: Wip = existing ?? createIdleWip(songId, '720p');

      if (wip.plan && activeFreshJobs(wip).length === 0) {
        const unrendered = allShots(wip.plan).filter((sh) => !sh.clipUrl).length;
        if (unrendered >= 1) {
          prewarmRenderAssets({
            songId,
            plan: wip.plan,
            songAudioUrl: analyzed.song.url,
            vocalStemUrl: analyzed.score.vocalStemUrl,
            stems: analyzed.score.stems,
            bpm: analyzed.score.bpm,
          });
        }
      }

      return reply.send({
        song: projected,
        score: analyzed.score,
        wip: await presentWipAsync(wip),
      });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      request.log.error(err, '[Director] Failed to hydrate WIP');
      return reply.code(err?.statusCode || 500).send({ error: err?.message || 'Failed to load video project' });
    }
  });

  /**
   * GET /video/stream/:songId
   * Live NDJSON re-attachment stream for ALL concurrent background jobs across page reloads & replicas.
   */
  fastify.get<{ Params: { songId: string } }>('/stream/:songId', async (request, reply) => {
    const { songId } = request.params;
    try {
      await readSong(request, songId);
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(403).send({ error: 'Unauthorized' });
    }

    const conn = openNdjsonStream(reply);
    let finished = false;
    let unsub: (() => void) | null = null;
    let guardTimer: NodeJS.Timeout | null = null;

    const cleanup = () => {
      if (finished) return;
      finished = true;
      if (guardTimer) {
        clearInterval(guardTimer);
        guardTimer = null;
      }
      if (unsub) {
        unsub();
        unsub = null;
      }
      conn.close();
    };

    // Subscribe BEFORE reading initial WIP snapshot so zero events can drop between GET and SUBSCRIBE
    unsub = await subscribeJobEvents(songId, (event) => {
      if (finished) return;
      conn.send(event);
      const t = String(event.type || '');
      if ((t === 'done' || t === 'cancelled' || t === 'error') && event.wip) {
        if (activeFreshJobs(event.wip as Wip).length === 0) {
          cleanup();
        }
      }
    });

    const cur = (await getWip(songId, { consistent: true }).catch(() => null)) ?? createIdleWip(songId, '720p');
    const presentedCur = await presentWipAsync(cur);
    conn.send({ type: 'wip', wip: presentedCur });

    if (activeFreshJobs(cur).length === 0) {
      conn.send({ type: 'done', wip: presentedCur });
      cleanup();
      return reply.send(conn.stream);
    }

    // Lightweight 5s Valkey state safety check in case a remote replica restarted or missed a terminal publish
    guardTimer = setInterval(() => {
      if (finished) return;
      void getWip(songId, { consistent: true })
        .then(async (latest) => {
          if (finished || !latest) return;
          if (activeFreshJobs(latest).length === 0) {
            const presentedLatest = await presentWipAsync(latest);
            if (finished) return;
            conn.send({ type: 'wip', wip: presentedLatest });
            conn.send({ type: 'done', wip: presentedLatest });
            cleanup();
          }
        })
        .catch(() => {});
    }, 5_000);
    guardTimer.unref?.();

    reply.raw.once('close', cleanup);

    return reply.send(conn.stream);
  });

  /**
   * POST /video/plan
   * Starts or iterates the Director loop (NDJSON stream, detached from socket close).
   * Fresh storyboards acquire `video:plan:${songId}`; targeted revisions run concurrently with unrelated shots.
   * Immediately kicks off non-blocking post-plan pre-warming (prompts + audio WAVs + burst GPUs).
   */
  const runConceptsStream = (
    request: FastifyRequest,
    reply: FastifyReply,
    opts: { isFollowUp: boolean }
  ) => {
    const state = getDirectorState(request);
    const { songId, instruction, quality } = state.input as z.infer<typeof conceptsBody>;

    return (async () => {
      try {
        await readSong(request, songId);
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(403).send({ error: 'Unauthorized' });
      }

      const fastCheck = await analyzeSongFast(songId);
      if (!fastCheck) {
        return reply.code(404).send({ error: 'Song not found' });
      }

      deferPayment(request);
      const jobRec = createJobRecord(
        'concepts',
        opts.isFollowUp ? 'Regenerating 3 visual concepts' : 'Designing 3 visual concepts'
      );
      const conn = openNdjsonStream(reply);
      const emitBoth = (ev: Record<string, unknown>) => {
        const tagged = { ...ev, jobId: jobRec.id };
        conn.send(tagged);
        void publishJobEvent(songId, tagged);
      };

      // Warm burst GPU fleet immediately in parallel with Gemini concept ideation
      warmVideoFleet(songId, 6);

      const job = createJobSignal(songId, jobRec.id);

      void withJobLock(`video:plan:${songId}`, async () => {
        if (await job.checkCancelled()) throw new CancelledError();
        const wip = await mutateWip(songId, async (existing) => {
          const next = existing ?? createIdleWip(songId, quality ?? '720p');
          if (quality) next.quality = quality;
          upsertJob(next, jobRec);
          return saveWip(next);
        });
        await registerDirectorPayment(request, songId, jobRec.id);
        emitBoth({ type: 'wip', wip });

        // Warm full Demucs+Librosa+Scribe song context non-blocking in background;
        // serializeWorldOverview omits synthetic 120 BPM values cleanly until DSP completes.
        void awaitDirectorSongContext(songId, job.signal).catch(() => {});
        if (await job.checkCancelled()) throw new CancelledError();

        const res = await proposeConcepts({
          wip,
          score: fastCheck.score,
          instruction,
          isFollowUp: opts.isFollowUp && Boolean(wip.concepts?.options.length),
          signal: job.signal,
          emit: (ev: AgentEvent) => {
            if (ev.type === 'done') return;
            emitBoth(ev as unknown as Record<string, unknown>);
          },
        });

        await settleAndEmit(
          request,
          songId,
          jobRec.id,
          emitBoth,
          async () => {
            const finalWip = await mutateWip(songId, async (existing) => {
              const latest = existing ?? res.wip;
              latest.concepts = res.wip.concepts;
              latest.quality = res.wip.quality;
              latest.error = null;
              upsertJob(latest, { ...jobRec, status: 'done' });
              return saveWip(latest);
            });
            emitBoth({ type: 'wip', wip: finalWip });
            return { type: 'done', summary: res.summary, wip: finalWip };
          },
          true,
        );
      })
        .catch(async (err: any) => {
          if (isAbortError(err) || job.signal.aborted) {
            await settleAndEmit(
              request,
              songId,
              jobRec.id,
              emitBoth,
              async () => {
                const cur = await mutateWip(songId, async (latest) => {
                  if (!latest) return null;
                  upsertJob(latest, { ...jobRec, status: 'cancelled' });
                  latest.error = null;
                  return saveWip(latest);
                }).catch(() => null);
                return { type: 'cancelled', wip: cur ?? undefined };
              },
              false,
              { reason: 'Concept generation cancelled' },
            );
            return;
          }
          const message = formatUserError(err, 'Could not generate visual concepts. Please try again.');
          await settleAndEmit(
            request,
            songId,
            jobRec.id,
            emitBoth,
            async () => {
              const cur = await mutateWip(songId, async (latest) => {
                if (!latest) return null;
                upsertJob(latest, { ...jobRec, status: 'error', detail: message });
                latest.error = message;
                return saveWip(latest);
              }).catch(() => null);
              return { type: 'error', message, wip: cur ?? undefined };
            },
            false,
            { reason: message },
          );
        })
        .finally(async () => {
          await finalizeDirectorPayment(request, songId, jobRec.id, false);
          job.dispose();
          conn.close();
        });

      return reply.send(conn.stream);
    })();
  };

  /**
   * POST /video/concepts
   * Initial 3-concept visual proposal (2 references + Shot-1 opening frame per concept).
   * Priced at 5 CR ($0.05 USDC). Initializes the 3 free follow-up allowance.
   */
  fastify.post(
    '/concepts',
    {
      preHandler: [
        prepareDirectorRoute(conceptsBody, 'Invalid concepts request'),
        requireSessionPayment(PRICING.conceptsAll),
      ],
    },
    (request, reply) => runConceptsStream(request, reply, { isFollowUp: false })
  );

  /**
   * POST /video/concepts/all
   * Regenerate all 3 concepts during follow-up.
   * Free for the first 3 edits (`editsUsed < 3`), then 5 CR ($0.05 USDC).
   */
  fastify.post(
    '/concepts/all',
    {
      preHandler: [
        prepareDirectorRoute(conceptsBody, 'Invalid concepts request', async (input, request) => {
          const state = getDirectorState(request);
          state.wip = await getWip(input.songId, { consistent: true });
        }),
        requireSessionPayment(async (request): Promise<SessionPaymentConfig | null> => {
          const wip = getDirectorState(request).wip;
          const board = wip?.concepts;
          if (board && board.options.length > 0) {
            const limit = board.maxFreeEdits ?? MAX_CONCEPT_FREE_EDITS;
            if ((board.editsUsed ?? 0) < limit) return null;
          }
          return PRICING.conceptsAll;
        }),
      ],
    },
    (request, reply) => runConceptsStream(request, reply, { isFollowUp: true })
  );

  /**
   * POST /video/concepts/single
   * Refine one chosen concept (text, references, and/or Shot-1 opening frame).
   * Free for the first 3 edits (`editsUsed < 3`), then 2 CR ($0.02 USDC).
   */
  fastify.post(
    '/concepts/single',
    {
      preHandler: [
        prepareDirectorRoute(conceptSingleBody, 'Invalid concept edit request', async (input, request, reply) => {
          const state = getDirectorState(request);
          const wip = await getWip(input.songId, { consistent: true });
          state.wip = wip;
          if (!wip?.concepts?.options.length) {
            return reply.code(400).send({ error: 'Generate visual concepts before refining one' });
          }
          if (!wip.concepts.options.some((c) => c.id === input.conceptId)) {
            return reply.code(404).send({ error: 'Selected concept not found' });
          }
        }),
        requireSessionPayment(async (request): Promise<SessionPaymentConfig | null> => {
          const board = getDirectorState(request).wip?.concepts;
          if (board && (board.editsUsed ?? 0) < (board.maxFreeEdits ?? MAX_CONCEPT_FREE_EDITS)) {
            return null;
          }
          return PRICING.conceptsSingle;
        }),
      ],
    },
    async (request, reply) => {
      const { songId, conceptId, instruction } = getDirectorState(request).input as z.infer<typeof conceptSingleBody>;
      try {
        await readSong(request, songId);
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(403).send({ error: 'Unauthorized' });
      }

      const fastCheck = await analyzeSongFast(songId);
      if (!fastCheck) return reply.code(404).send({ error: 'Song not found' });

      deferPayment(request);
      const jobRec = createJobRecord('concepts', 'Refining visual concept');
      const conn = openNdjsonStream(reply);
      const emitBoth = (ev: Record<string, unknown>) => {
        const tagged = { ...ev, jobId: jobRec.id };
        conn.send(tagged);
        void publishJobEvent(songId, tagged);
      };

      const job = createJobSignal(songId, jobRec.id);

      void withJobLock(`video:plan:${songId}`, async () => {
        if (await job.checkCancelled()) throw new CancelledError();
        const wip = await mutateWip(songId, async (existing) => {
          if (!existing?.concepts?.options.length) {
            throw new Error('Generate visual concepts before refining one');
          }
          upsertJob(existing, jobRec);
          return saveWip(existing);
        });
        await registerDirectorPayment(request, songId, jobRec.id);
        emitBoth({ type: 'wip', wip });

        // Unblock concept refinement immediately on metadata+lyrics while full audio context warms in background
        void awaitDirectorSongContext(songId, job.signal).catch(() => {});
        if (await job.checkCancelled()) throw new CancelledError();

        const res = await refineConcept({
          wip,
          score: fastCheck.score,
          conceptId,
          instruction,
          signal: job.signal,
          emit: (ev: AgentEvent) => {
            if (ev.type === 'done') return;
            emitBoth(ev as unknown as Record<string, unknown>);
          },
        });

        await settleAndEmit(
          request,
          songId,
          jobRec.id,
          emitBoth,
          async () => {
            const finalWip = await mutateWip(songId, async (existing) => {
              const latest = existing ?? res.wip;
              latest.concepts = res.wip.concepts;
              latest.error = null;
              upsertJob(latest, { ...jobRec, status: 'done' });
              return saveWip(latest);
            });
            emitBoth({ type: 'wip', wip: finalWip });
            return { type: 'done', summary: res.summary, wip: finalWip };
          },
          true,
        );
      })
        .catch(async (err: any) => {
          if (isAbortError(err) || job.signal.aborted) {
            await settleAndEmit(
              request,
              songId,
              jobRec.id,
              emitBoth,
              async () => {
                const cur = await mutateWip(songId, async (latest) => {
                  if (!latest) return null;
                  upsertJob(latest, { ...jobRec, status: 'cancelled' });
                  latest.error = null;
                  return saveWip(latest);
                }).catch(() => null);
                return { type: 'cancelled', wip: cur ?? undefined };
              },
              false,
              { reason: 'Concept refinement cancelled' },
            );
            return;
          }
          const message = formatUserError(err, 'Could not refine concept. Please try again.');
          await settleAndEmit(
            request,
            songId,
            jobRec.id,
            emitBoth,
            async () => {
              const cur = await mutateWip(songId, async (latest) => {
                if (!latest) return null;
                upsertJob(latest, { ...jobRec, status: 'error', detail: message });
                latest.error = message;
                return saveWip(latest);
              }).catch(() => null);
              return { type: 'error', message, wip: cur ?? undefined };
            },
            false,
            { reason: message },
          );
        })
        .finally(async () => {
          await finalizeDirectorPayment(request, songId, jobRec.id, false);
          job.dispose();
          conn.close();
        });

      return reply.send(conn.stream);
    }
  );

  /**
   * POST /video/concepts/approve
   * Free action: commits the selected concept's bible, 2 references, and Shot-1 frame into WIP
   * and cleans up unchosen concept images in R2.
   */
  fastify.post('/concepts/approve', async (request, reply) => {
    try {
      const parsed = conceptApproveBody.safeParse(request.body ?? {});
      if (!parsed.success) return reply.code(400).send({ error: 'Invalid concept approval request' });
      const { songId, conceptId } = parsed.data;
      await readSong(request, songId);

      const analyzed = (await awaitDirectorSongContext(songId)) ?? (await analyzeSongFast(songId));
      if (!analyzed) return reply.code(404).send({ error: 'Song not found' });

      const { wip, obsoleteKeys } = await mutateWip(songId, async (existing) => {
        if (!existing?.concepts?.options.length) {
          throw new RequestError('No visual concepts available to approve', 400);
        }
        const approved = approveConcept(existing, analyzed.score, conceptId);
        const saved = await saveWip(existing);
        return { wip: saved, obsoleteKeys: approved.obsoleteKeys };
      });

      for (const key of obsoleteKeys) {
        void deleteFromR2('versions', key).catch(() => {});
      }

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: formatUserError(err, 'Could not approve concept') });
    }
  });

  /**
   * POST /video/storyboard
   * Builds the full shot-by-shot storyboard from the approved concept (or applies targeted revisions).
   * Priced at 2 CR ($0.02 USDC). Does NOT auto-generate sketches — prompts user via Sketch Modal.
   */
  fastify.post(
    '/storyboard',
    {
      preHandler: [
        prepareDirectorRoute(storyboardBody, 'Invalid storyboard request'),
        requireSessionPayment(PRICING.storyboard),
      ],
    },
    async (request, reply) => {
      const { songId, instruction, sectionId, shotId, quality } = getDirectorState(request).input as z.infer<
        typeof storyboardBody
      >;
      try {
        await readSong(request, songId);
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(403).send({ error: 'Unauthorized' });
      }

      const fastCheck = await analyzeSongFast(songId);
      if (!fastCheck) {
        return reply.code(404).send({ error: 'Song not found' });
      }

      deferPayment(request);
      const jobLabel = shotId
        ? `Revising ${shotId.toUpperCase()}`
        : sectionId
          ? 'Revising section'
          : 'Building storyboard';
      const jobRec = createJobRecord('plan', jobLabel, undefined, shotId ? [shotId] : undefined);
      const conn = openNdjsonStream(reply);
      const emitBoth = (ev: Record<string, unknown>) => {
        const tagged = { ...ev, jobId: jobRec.id };
        conn.send(tagged);
        void publishJobEvent(songId, tagged);
      };

      const job = createJobSignal(songId, jobRec.id);
      const lockKey = shotId ? `video:shot:${songId}:${shotId}` : `video:plan:${songId}`;

      void withJobLock(lockKey, async () => {
        if (await job.checkCancelled()) {
          throw new CancelledError();
        }
        const wip = await mutateWip(songId, async (existing) => {
          const next = existing ?? createIdleWip(songId, quality ?? '720p');
          if (quality) next.quality = quality;
          upsertJob(next, jobRec);
          return saveWip(next);
        });
        await registerDirectorPayment(request, songId, jobRec.id);
        emitBoth({ type: 'wip', wip });

        const fullContextPromise = awaitDirectorSongContext(songId, job.signal, (status) => {
          emitBoth({
            type: 'step',
            stepId: 'sync-context',
            status,
            label:
              status === 'running'
                ? 'Syncing stems, rhythm & lyric timestamps'
                : 'Synced stems, rhythm & lyric timestamps',
          });
        }).catch(() => null);

        const isFreshPlan =
          !sectionId &&
          !shotId &&
          (!wip.plan ||
            wip.plan.sections.length === 0 ||
            wip.plan.sections.every((s) => s.shots.length === 0 || s.shots.every((sh) => !sh.prompt)));

        const initialAnalyzed = isFreshPlan ? fastCheck : ((await fullContextPromise) ?? fastCheck);
        if (await job.checkCancelled()) {
          throw new CancelledError();
        }

        warmVideoFleet(songId, Math.min(6, Math.max(3, initialAnalyzed.score.sections.length - 1)));

        const turnWip = await runDirectorTurn({
          wip,
          score: initialAnalyzed.score,
          songAudioUrl: initialAnalyzed.song.url,
          ...(isFreshPlan
            ? {
                resolveFullScore: async () => {
                  const full = await fullContextPromise;
                  return full ? { score: full.score, songAudioUrl: full.song.url } : null;
                },
              }
            : {}),
          instruction,
          sectionId,
          shotId,
          signal: job.signal,
          emit: (ev: AgentEvent) => {
            if (ev.type === 'done') return;
            emitBoth(ev as unknown as Record<string, unknown>);
          },
        });

        const analyzed = (await fullContextPromise) ?? initialAnalyzed;
        const summary = wip.messages[wip.messages.length - 1]?.text || 'Storyboard ready.';

        const completed: { wip: Wip | null } = { wip: null };
        await settleAndEmit(
          request,
          songId,
          jobRec.id,
          emitBoth,
          async () => {
            const finalWip = await mutateWip(songId, async (existing) => {
              const latest = existing ?? turnWip;
              mergePlanIntoLatest(latest, wip, { sectionId, shotId, isFresh: isFreshPlan });
              latest.messages = mergeMessagesById(latest.messages, wip.messages);
              latest.quality = wip.quality;
              latest.sketchPromptPending = wip.sketchPromptPending;
              latest.error = null;
              upsertJob(latest, { ...jobRec, status: 'done' });
              return saveWip(latest);
            });
            completed.wip = finalWip;
            emitBoth({ type: 'wip', wip: finalWip });
            return { type: 'done', summary, wip: finalWip };
          },
          true,
        );

        if (!isFreshPlan && completed.wip?.plan) {
          prewarmRenderAssets({
            songId,
            plan: completed.wip.plan,
            songAudioUrl: analyzed.song.url,
            vocalStemUrl: analyzed.score.vocalStemUrl,
            stems: analyzed.score.stems,
            bpm: analyzed.score.bpm,
          });
        }
      })
        .catch(async (err: any) => {
          if (isAbortError(err) || job.signal.aborted) {
            await settleAndEmit(
              request,
              songId,
              jobRec.id,
              emitBoth,
              async () => {
                const cur = await mutateWip(songId, async (latest) => {
                  if (!latest) return null;
                  upsertJob(latest, { ...jobRec, status: 'cancelled' });
                  latest.error = null;
                  return saveWip(latest);
                }).catch(() => null);
                return { type: 'cancelled', wip: cur ?? undefined };
              },
              false,
              { reason: 'Storyboard cancelled' },
            );
            return;
          }
          const message = formatUserError(err, 'Could not update storyboard. Please try again.');
          await settleAndEmit(
            request,
            songId,
            jobRec.id,
            emitBoth,
            async () => {
              const cur = await mutateWip(songId, async (latest) => {
                if (!latest) return null;
                upsertJob(latest, { ...jobRec, status: 'error', detail: message });
                latest.error = message;
                return saveWip(latest);
              }).catch(() => null);
              return { type: 'error', message, wip: cur ?? undefined };
            },
            false,
            { reason: message },
          );
        })
        .finally(async () => {
          await finalizeDirectorPayment(request, songId, jobRec.id, false);
          job.dispose();
          conn.close();
        });

      return reply.send(conn.stream);
    }
  );

  /**
   * POST /video/plan
   * Starts or iterates the Director loop (NDJSON stream, detached from socket close).
   * Fresh storyboards acquire `video:plan:${songId}`; targeted revisions run concurrently with unrelated shots.
   * Immediately kicks off non-blocking post-plan pre-warming (prompts + audio WAVs + burst GPUs).
   */
  fastify.post('/plan', async (request, reply) => {
    const parsed = planBody.safeParse(request.body);
    if (!parsed.success) {
      return reply.code(400).send({ error: 'Invalid planning request' });
    }

    const { songId, instruction, sectionId, shotId, quality } = parsed.data;
    try {
      await readSong(request, songId);
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(403).send({ error: 'Unauthorized' });
    }

    const fastCheck = await analyzeSongFast(songId);
    if (!fastCheck) {
      return reply.code(404).send({ error: 'Song not found' });
    }

    const jobLabel = shotId
      ? `Revising ${shotId.toUpperCase()}`
      : sectionId
        ? 'Revising section'
        : 'Planning storyboard';
    const jobRec = createJobRecord('plan', jobLabel, undefined, shotId ? [shotId] : undefined);
    const conn = openNdjsonStream(reply);
    const emitBoth = (ev: Record<string, unknown>) => {
      const tagged = { ...ev, jobId: jobRec.id };
      conn.send(tagged);
      void publishJobEvent(songId, tagged);
    };

    const job = createJobSignal(songId, jobRec.id);
    const lockKey = shotId ? `video:shot:${songId}:${shotId}` : `video:plan:${songId}`;

    void withJobLock(lockKey, async () => {
      if (await job.checkCancelled()) {
        throw new CancelledError();
      }
      const wip = await mutateWip(songId, async (existing) => {
        const next = existing ?? createIdleWip(songId, quality ?? '720p');
        if (quality) next.quality = quality;
        upsertJob(next, jobRec);
        return saveWip(next);
      });
      emitBoth({ type: 'wip', wip });

      // Ensure background stem isolation, Scribe word timestamps & full WAV DSP rhythm are 100% ready before Director plans
      const analyzed =
        (await awaitDirectorSongContext(songId, job.signal, (status) => {
          emitBoth({
            type: 'step',
            stepId: 'sync-context',
            status,
            label:
              status === 'running'
                ? 'Syncing stems, rhythm & lyric timestamps'
                : 'Synced stems, rhythm & lyric timestamps',
          });
        })) ?? fastCheck;
      if (await job.checkCancelled()) {
        throw new CancelledError();
      }

      // Pre-warm burst Blackwell GPUs immediately while Director plans & sketches
      warmVideoFleet(songId, Math.min(6, Math.max(3, analyzed.score.sections.length - 1)));

      await runDirectorTurn({
        wip,
        score: analyzed.score,
        songAudioUrl: analyzed.song.url,
        instruction,
        sectionId,
        shotId,
        signal: job.signal,
        emit: (ev: AgentEvent) => {
          if (ev.type === 'done') return;
          emitBoth(ev as unknown as Record<string, unknown>);
        },
      });

      const finalWip = await mutateWip(songId, async (existing) => {
        const latest = existing ?? wip;
        latest.plan = wip.plan;
        latest.messages = wip.messages;
        latest.quality = wip.quality;
        latest.error = null;
        upsertJob(latest, { ...jobRec, status: 'done' });
        return saveWip(latest);
      });

      const summary = wip.messages[wip.messages.length - 1]?.text || 'Storyboard ready.';
      emitBoth({ type: 'wip', wip: finalWip });
      emitBoth({ type: 'done', summary, wip: finalWip });

      // Non-blocking background pre-warm: encode all prompts on Anchor + warm master/stems WAV cache + burst GPUs
      if (finalWip.plan) {
        prewarmRenderAssets({
          songId,
          plan: finalWip.plan,
          songAudioUrl: analyzed.song.url,
          vocalStemUrl: analyzed.score.vocalStemUrl,
          stems: analyzed.score.stems,
          bpm: analyzed.score.bpm,
        });
      }
    })
      .catch(async (err: any) => {
        if (isAbortError(err) || job.signal.aborted) {
          const cur = await mutateWip(songId, async (latest) => {
            if (!latest) return null;
            upsertJob(latest, { ...jobRec, status: 'cancelled' });
            latest.error = null;
            return saveWip(latest);
          }).catch(() => null);
          emitBoth({ type: 'cancelled', wip: cur ?? undefined });
          return;
        }
        const message = formatUserError(err, 'Could not update storyboard. Please try again.');
        const cur = await mutateWip(songId, async (latest) => {
          if (!latest) return null;
          upsertJob(latest, { ...jobRec, status: 'error', detail: message });
          latest.error = message;
          return saveWip(latest);
        }).catch(() => null);
        emitBoth({ type: 'error', message, wip: cur ?? undefined });
      })
      .finally(() => {
        job.dispose();
        conn.close();
      });

    return reply.send(conn.stream);
  });

  /**
   * PATCH /video/bible
   * Direct edit of visual bible fields or default render quality (fast state lock).
   */
  fastify.patch('/bible', async (request, reply) => {
    try {
      const parsed = biblePatchBody.safeParse(request.body);
      if (!parsed.success) return reply.code(400).send({ error: 'Invalid bible update' });
      const { songId } = parsed.data;
      await readSong(request, songId);

      const wip = await mutateWip(songId, async (existing) => {
        const cur = existing ?? createIdleWip(songId);
        if (parsed.data.quality) cur.quality = parsed.data.quality;
        if (cur.plan) {
          const b = cur.plan.bible;
          if (parsed.data.concept !== undefined) b.concept = parsed.data.concept.trim();
          if (parsed.data.look !== undefined) b.look = parsed.data.look.trim();
          if (parsed.data.palette !== undefined) b.palette = parsed.data.palette.trim();
          if (parsed.data.lens !== undefined) b.lens = parsed.data.lens.trim();
          if (parsed.data.lighting !== undefined) b.lighting = parsed.data.lighting.trim();
          if (parsed.data.motif !== undefined) b.motif = parsed.data.motif.trim();
        }
        return saveWip(cur);
      });

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(500).send({ error: err?.message || 'Failed to update visual bible' });
    }
  });

  /**
   * PATCH /video/shot
   * Fast non-blocking edit of ONE shot: prompt/camera/motion/mode/transition/accent/assets,
   * approved lock, take switch, trimInSec, syncNudgeMs, playhead split, mergeWithNext, or delete.
   */
  fastify.patch('/shot', async (request, reply) => {
    try {
      const parsed = shotPatchBody.safeParse(request.body);
      if (!parsed.success) return reply.code(400).send({ error: 'Invalid shot update' });
      const { songId, shotId } = parsed.data;
      await readSong(request, songId);

      const needsScore = Boolean(parsed.data.splitAtSec || parsed.data.mergeWithNext || parsed.data.delete);
      const analyzed = needsScore ? await analyzeSong(songId, { useCache: true }) : null;

      const keysToDelete: string[] = [];

      const wip = await mutateWip(songId, async (cur) => {
        if (!cur?.plan) throw new Error('No active storyboard');
        const hit = findShot(cur.plan, shotId);
        if (!hit) throw new Error('Shot not found');
        const { section, shot } = hit;
        const data = parsed.data;

        // 1. Delete shot cleanly while shifting neighbor so timeline remains contiguous with zero gaps
        if (data.delete) {
          const all = allShots(cur.plan);
          if (all.length <= 1) {
            throw new Error('Cannot delete the only shot in the storyboard');
          }
          const pos = section.shots.findIndex((s) => s.id === shot.id);
          if (section.shots.length <= 1) {
            throw new Error('Cannot delete the only shot in this section');
          }
          const neighbor = pos > 0 ? section.shots[pos - 1] : section.shots[pos + 1];
          if (pos > 0) {
            neighbor.endSec = shot.endSec;
            neighbor.endFrameIdx = shot.endFrameIdx;
          } else {
            neighbor.startSec = shot.startSec;
            neighbor.startFrameIdx = shot.startFrameIdx;
          }
          const scoreSec = analyzed?.score.sections.find((s) => s.id === section.id);
          if (analyzed) {
            neighbor.vocals = extractShotVocals(neighbor.startSec, neighbor.endSec, scoreSec?.lyrics ?? []);
            neighbor.lipSync = Boolean(neighbor.lipSync && neighbor.vocals.length > 0);
            neighbor.primaryHitSec = findPrimaryHit(
              neighbor.startSec,
              neighbor.endSec,
              analyzed.score.hits,
              analyzed.score.segments
            );
          }
          neighbor.renderSec = computeRenderSec(Math.max(0.4, neighbor.endSec - neighbor.startSec), {
            lipSync: neighbor.lipSync,
            hasEndFrame: Boolean(neighbor.endFrame?.url || neighbor.endFramePrompt),
          });
          neighbor.approved = false;

          keysToDelete.push(...collectShotR2Keys(shot));
          section.shots.splice(pos, 1);
          reindexPlan(cur);
          if (cur.previewUrl) cur.assemblyStale = true;
          return saveWip(cur);
        }

        // 2. Merge shot with immediately following shot in the same section
        if (data.mergeWithNext) {
          const pos = section.shots.findIndex((s) => s.id === shot.id);
          const next = section.shots[pos + 1];
          if (!next) {
            throw new Error('No following shot in this section to merge with');
          }
          const combinedDur = next.endSec - shot.startSec;
          if (combinedDur > 15.0) {
            throw new Error('Merged shot cannot exceed 15 seconds');
          }
          shot.endSec = next.endSec;
          shot.endFrameIdx = next.endFrameIdx;
          if (next.prompt && next.prompt !== shot.prompt) {
            shot.prompt = `${shot.prompt} ${next.prompt}`.trim().slice(0, 1100);
          }
          if (next.endFrame) shot.endFrame = next.endFrame;
          if (next.endFramePrompt) shot.endFramePrompt = next.endFramePrompt;
          const scoreSec = analyzed?.score.sections.find((s) => s.id === section.id);
          if (analyzed) {
            shot.vocals = extractShotVocals(shot.startSec, shot.endSec, scoreSec?.lyrics ?? []);
            shot.lipSync = Boolean((shot.lipSync || next.lipSync) && shot.vocals.length > 0);
            shot.primaryHitSec = findPrimaryHit(
              shot.startSec,
              shot.endSec,
              analyzed.score.hits,
              analyzed.score.segments
            );
          }
          shot.renderSec = computeRenderSec(Math.max(0.4, shot.endSec - shot.startSec), {
            lipSync: shot.lipSync,
            hasEndFrame: Boolean(shot.endFrame?.url || shot.endFramePrompt),
          });
          shot.approved = false;
          shot.status = 'draft';
          shot.clipUrl = null;
          shot.clipKey = null;

          // Keep next's endFrame if adopted by shot; delete other R2 objects from merged next
          for (const k of collectShotR2Keys(next)) {
            if (k !== shot.endFrame?.key) keysToDelete.push(k);
          }
          section.shots.splice(pos + 1, 1);
          reindexPlan(cur);
          if (cur.previewUrl) cur.assemblyStale = true;
          return saveWip(cur);
        }

        // 3. Beat-snapped split at playhead (or explicit timestamp)
        if (data.splitAtSec !== undefined && analyzed) {
          let splitT = snapToGrid(
            data.splitAtSec,
            analyzed.score.bars,
            analyzed.score.beats,
            analyzed.score.durationSec
          );
          if (splitT <= shot.startSec + 0.8 || splitT >= shot.endSec - 0.8) {
            // Fall back to exact requested split timestamp if nearest bar/beat snapped outside bounds
            splitT = Math.round(data.splitAtSec * FPS) / FPS;
          }
          if (splitT <= shot.startSec + 0.8 || splitT >= shot.endSec - 0.8) {
            throw new Error('Split point must leave at least 0.8s on each side');
          }
          const origEnd = shot.endSec;
          const scoreSec = analyzed.score.sections.find((s) => s.id === section.id);
          const secLyrics = scoreSec?.lyrics ?? [];

          const secondVocals = extractShotVocals(splitT, origEnd, secLyrics);
          const secondLipSync = Boolean(shot.lipSync && secondVocals.length > 0);
          const second: Shot = {
            ...shot,
            id: `shot-${randomUUID().slice(0, 6)}`,
            startSec: splitT,
            endSec: origEnd,
            startFrameIdx: Math.round(splitT * FPS),
            endFrameIdx: Math.round(origEnd * FPS),
            renderSec: computeRenderSec(origEnd - splitT, {
              lipSync: secondLipSync,
              hasEndFrame: Boolean(shot.endFrame?.url || shot.endFramePrompt),
            }),
            primaryHitSec: findPrimaryHit(splitT, origEnd, analyzed.score.hits, analyzed.score.segments),
            vocals: secondVocals,
            lipSync: secondLipSync,
            startFrame: null,
            endFrame: shot.endFrame ?? null,
            transition: 'cut',
            status: 'draft',
            clipUrl: null,
            clipKey: null,
            seed: undefined,
            editTurns: 0,
            trimInSec: undefined,
            syncOffsetMs: undefined,
            syncNudgeMs: 0,
            motionPeakSec: undefined,
            qa: null,
            error: null,
            approved: false,
            takes: [],
            activeTakeId: undefined,
          };

          shot.endSec = splitT;
          shot.endFrameIdx = Math.round(splitT * FPS);
          shot.vocals = extractShotVocals(shot.startSec, shot.endSec, secLyrics);
          shot.lipSync = Boolean(shot.lipSync && shot.vocals.length > 0);
          shot.renderSec = computeRenderSec(shot.endSec - shot.startSec, {
            lipSync: shot.lipSync,
            hasEndFrame: false,
          });
          shot.primaryHitSec = findPrimaryHit(shot.startSec, shot.endSec, analyzed.score.hits, analyzed.score.segments);
          shot.endFrame = null;
          shot.approved = false;

          const pos = section.shots.findIndex((s) => s.id === shot.id);
          section.shots.splice(pos + 1, 0, second);
          reindexPlan(cur);
          if (cur.previewUrl) cur.assemblyStale = true;
          return saveWip(cur);
        }

        // 4. Switch active take from preserved Take history (up to MAX_TAKES = 3)
        let assemblyDirty = false;
        if (data.activeTakeId !== undefined) {
          const ok = selectTake(shot, data.activeTakeId);
          if (!ok) throw new Error('Take not found');
          assemblyDirty = true;
        }

        if (data.approved !== undefined) shot.approved = data.approved;
        if (data.trimInSec !== undefined) {
          shot.trimInSec = Math.round(data.trimInSec * 1000) / 1000;
          assemblyDirty = true;
        }
        if (data.syncNudgeMs !== undefined) {
          shot.syncNudgeMs = Math.round(data.syncNudgeMs);
          assemblyDirty = true;
        }
        if (data.prompt !== undefined) {
          shot.prompt = data.prompt.trim();
        }
        if (data.camera !== undefined) shot.camera = data.camera.trim();
        if (data.motion !== undefined) shot.motion = data.motion.trim();
        if (data.lipSync !== undefined) {
          shot.lipSync = data.lipSync && Array.isArray(shot.vocals) && shot.vocals.length > 0;
        }
        if (data.vocalCue !== undefined) shot.vocalCue = data.vocalCue.trim() || undefined;
        if (data.continuity !== undefined) shot.continuity = data.continuity;
        if (data.audioTrack !== undefined) {
          shot.audioTrack = shot.lipSync ? 'vocals' : data.audioTrack;
        }
        if (data.mode !== undefined) shot.mode = data.mode;
        if (data.transition !== undefined && data.transition !== shot.transition) {
          shot.transition = data.transition;
          assemblyDirty = true;
        }
        if (data.accent !== undefined && data.accent !== shot.accent) {
          shot.accent = data.accent;
          assemblyDirty = true;
        }
        if (data.startFramePrompt !== undefined) {
          const nextStart = data.startFramePrompt.trim();
          if (nextStart !== shot.startFramePrompt) {
            shot.startFrameBboxes = undefined;
          }
          shot.startFramePrompt = nextStart;
        }
        if (data.endFramePrompt !== undefined) {
          const nextEnd = data.endFramePrompt.trim();
          if (nextEnd !== shot.endFramePrompt) {
            shot.endFrameBboxes = undefined;
          }
          shot.endFramePrompt = nextEnd;
        }
        if (data.assetIds !== undefined) {
          // Snapshot previous assetIds on pre-existing generated startFrame so Option A detects the exact diff
          if (shot.startFrame && shot.startFrame.source !== 'uploaded' && !Array.isArray(shot.startFrame.assetIds)) {
            shot.startFrame.assetIds = [...shot.assetIds].sort();
          }
          const allowed = new Set(cur.plan.bible.assets.map((a) => a.id));
          shot.assetIds = data.assetIds.filter((id) => allowed.has(id)).slice(0, MAX_ASSETS);
        }

        shot.renderSec = computeRenderSec(Math.max(0.4, shot.endSec - shot.startSec), {
          lipSync: Boolean(shot.lipSync),
          hasEndFrame: Boolean(shot.endFrame?.url || shot.endFramePrompt),
        });
        if (assemblyDirty && cur.previewUrl) {
          cur.assemblyStale = true;
        }
        return saveWip(cur);
      });

      if (keysToDelete.length > 0) {
        void Promise.allSettled(keysToDelete.map((k) => deleteFromR2('versions', k)));
      }

      // Non-blocking prompt re-encode when text, performance, or attached references changed so Render stays instant
      const promptChanged =
        parsed.data.prompt !== undefined ||
        parsed.data.camera !== undefined ||
        parsed.data.motion !== undefined ||
        parsed.data.lipSync !== undefined ||
        parsed.data.vocalCue !== undefined ||
        parsed.data.assetIds !== undefined;
      if (promptChanged && wip.plan) {
        const updatedHit = findShot(wip.plan, shotId);
        if (updatedHit) {
          const bibleLook = `${wip.plan.bible.look} ${wip.plan.bible.palette}`.trim();
          prewarmShotPrompt({
            songId,
            shot: updatedHit.shot,
            bibleLook,
            bpm: analyzed?.score.bpm,
            assets: wip.plan.bible.assets,
          });
        }
      }

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Failed to update shot' });
    }
  });

  /**
   * POST /video/sketch/frame
   * Generate, redo, or conversationally edit one shot keyframe (start/end) or shared Bible reference sheet.
   * Priced at 0.5 CR ($0.005 USDC).
   */
  fastify.post(
    '/sketch/frame',
    {
      preHandler: [
        prepareDirectorRoute(frameBody, 'Invalid frame request', async (input, request, reply) => {
          const snapshot = await getWip(input.songId, { consistent: true });
          getDirectorState(request).wip = snapshot;
          if (input.target === 'asset') {
            if (input.assetId) {
              if (!snapshot?.plan?.bible.assets.some((a) => a.id === input.assetId)) {
                return reply.code(404).send({ error: 'Reference asset not found' });
              }
            } else if ((snapshot?.plan?.bible.assets.length ?? 0) >= MAX_ASSETS) {
              return reply.code(400).send({ error: `Maximum ${MAX_ASSETS} reference assets allowed` });
            }
            return;
          }
          if (!input.shotId) {
            return reply.code(400).send({ error: 'shotId is required for shot keyframes' });
          }
          if (!snapshot?.plan) {
            return reply.code(400).send({ error: 'No active storyboard' });
          }
          if (!findShot(snapshot.plan, input.shotId)) {
            return reply.code(404).send({ error: 'Shot not found' });
          }
        }),
        requireSessionPayment(PRICING.sketch),
      ],
    },
    async (request, reply) => {
      try {
        const { songId, target, shotId, assetId, label, role, prompt, edit, imageSize, bboxes } =
          getDirectorState(request).input as z.infer<typeof frameBody>;
        await readSong(request, songId);
        const cleanPrompt = prompt.trim();

        if (target === 'asset') {
          const snapshot = (await getWip(songId, { consistent: true })) ?? createIdleWip(songId);
          if (!snapshot.plan) {
            const analyzed = await analyzeSong(songId, { useCache: true });
            if (!analyzed) throw new Error('Song not found');
            snapshot.plan = createEmptyPlan(analyzed.score);
          }
          const bibleLook = `${snapshot.plan.bible.look} ${snapshot.plan.bible.palette}`.trim();

          if (assetId) {
            const existing = snapshot.plan.bible.assets.find((a) => a.id === assetId);
            if (!existing) throw new Error('Reference asset not found');
            const isEdit = Boolean(edit && existing.url);
            const mode = isEdit ? 'edit' : 'compose';
            const editRefs = isEdit
              ? [
                  {
                    id: existing.id,
                    url: existing.url,
                    label: existing.label,
                    role: existing.role,
                    description: existing.prompt,
                  },
                ]
              : undefined;
            const untouchedAssetPrompt =
              !isEdit && Boolean(existing.prompt?.trim()) && cleanPrompt === existing.prompt!.trim();
            const expanded = await expandManualCaption({
              instruction: cleanPrompt,
              mode,
              baseImage: isEdit ? { url: existing.url } : undefined,
              existingPrompt: existing.prompt,
              bibleLook,
              rawL3: untouchedAssetPrompt,
            });
            const updated = await generateFrame({
              songId,
              prompt: expanded.prompt,
              references: editRefs,
              mode,
              pinFirst: isEdit,
              bboxes: (bboxes as BBox[] | undefined) ?? expanded.bboxes,
              imageSize: imageSize ?? '2K',
              folder: 'assets',
            });
            const wip = await mutateWip(songId, async (latest) => {
              const cur = latest ?? snapshot;
              if (!cur.plan) throw new Error('No active storyboard');
              const dst = cur.plan.bible.assets.find((a) => a.id === assetId);
              if (!dst) throw new Error('Reference asset not found');
              const oldKey = dst.key;
              dst.url = updated.url;
              dst.key = updated.key;
              dst.prompt = cleanPrompt;
              if (label?.trim()) dst.label = label.trim();
              if (role) dst.role = role;
              if (cur.concepts?.options?.length) {
                for (const opt of cur.concepts.options) {
                  for (const ca of opt.assets) {
                    if (ca.id === assetId) {
                      ca.url = dst.url;
                      ca.key = dst.key;
                      ca.prompt = dst.prompt;
                      ca.label = dst.label;
                      ca.role = dst.role;
                    }
                  }
                }
              }
              if (oldKey && oldKey !== updated.key) {
                const stillReferenced =
                  cur.plan.bible.assets.some((a) => a.key === oldKey) ||
                  Boolean(cur.concepts?.options?.some((opt) => opt.assets.some((a) => a.key === oldKey)));
                if (!stillReferenced) {
                  void deleteFromR2('versions', oldKey).catch(() => {});
                }
              }
              return saveWip(cur);
            });
            return reply.send({ wip: await presentWipAsync(wip) });
          }

          if (snapshot.plan.bible.assets.length >= MAX_ASSETS) {
            throw new Error(`Maximum ${MAX_ASSETS} reference assets allowed`);
          }
          const expanded = await expandManualCaption({
            instruction: cleanPrompt,
            mode: 'compose',
            bibleLook,
          });
          const created = await generateAsset({
            songId,
            label: label || 'Reference',
            role: role || 'character',
            prompt: expanded.prompt,
            imageSize: imageSize ?? '2K',
            mode: 'compose',
            bboxes: (bboxes as BBox[] | undefined) ?? expanded.bboxes,
            userProvided: true,
          });
          created.prompt = cleanPrompt;
          const wip = await mutateWip(songId, async (latest) => {
            const cur = latest ?? snapshot;
            if (!cur.plan) {
              const analyzed = await analyzeSong(songId, { useCache: true });
              if (!analyzed) throw new Error('Song not found');
              cur.plan = createEmptyPlan(analyzed.score);
            }
            if (cur.plan.bible.assets.length >= MAX_ASSETS) {
              void deleteFromR2('versions', created.key).catch(() => {});
              throw new Error(`Maximum ${MAX_ASSETS} reference assets allowed`);
            }
            cur.plan.bible.assets.push(created);
            return saveWip(cur);
          });
          return reply.send({ wip: await presentWipAsync(wip) });
        }

        if (!shotId) throw new Error('shotId is required for shot keyframes');

        // Run caption expansion, FLUX generation, and R2 staging OUTSIDE any long-held per-shot lock so
        // concurrent sketch clicks run in parallel and never block POST /video/render; commit via atomic mutateWip.
        const snapshot = await getWip(songId, { consistent: true });
        if (!snapshot?.plan) throw new Error('No active storyboard');
        const hit = findShot(snapshot.plan, shotId);
        if (!hit) throw new Error('Shot not found');

        const existingFrame = target === 'end' ? hit.shot.endFrame : hit.shot.startFrame;
        const shotRefs =
          hit.shot.mode === 'text'
            ? []
            : snapshot.plan.bible.assets
                .filter((a) => hit.shot.assetIds.includes(a.id))
                .map((a) => ({ id: a.id, url: a.url, label: a.label, role: a.role, description: a.prompt }));

        const isEdit = Boolean(edit && existingFrame?.url);
        const pinFirst = isEdit;
        const mode = isEdit ? 'edit' : 'compose';
        const candidateRefs = isEdit
          ? [{ id: 'base-frame', url: existingFrame!.url, label: 'Current shot frame to edit' }, ...shotRefs]
          : target === 'end' && hit.shot.startFrame?.url && hit.shot.mode !== 'text'
            ? [
                {
                  id: 'start-frame',
                  url: hit.shot.startFrame.url,
                  label: 'Opening frame of this shot for visual continuity',
                },
                ...shotRefs,
              ]
            : shotRefs;
        const references = selectKleinRefs(candidateRefs, { pinFirst });

        const bibleLook = `${snapshot.plan.bible.look} ${snapshot.plan.bible.palette}`.trim();
        const authoredFramePrompt = (target === 'end' ? hit.shot.endFramePrompt : hit.shot.startFramePrompt)?.trim();
        const untouchedShotPrompt =
          !isEdit &&
          (cleanPrompt === authoredFramePrompt || cleanPrompt === existingFrame?.prompt?.trim());
        const expanded = await expandManualCaption({
          instruction: cleanPrompt,
          mode,
          baseImage: isEdit ? { url: existingFrame!.url } : undefined,
          references: isEdit ? references.slice(1) : references,
          bibleLook,
          existingPrompt: isEdit
            ? existingFrame?.prompt || authoredFramePrompt || hit.shot.prompt
            : authoredFramePrompt || existingFrame?.prompt,
          lipSync: Boolean(hit.shot.lipSync),
          rawL3: untouchedShotPrompt,
        });
        const finalPrompt = expanded.prompt;
        const finalBboxes: BBox[] | undefined = (bboxes as BBox[] | undefined) ?? expanded.bboxes;

        const nextFrame = await generateFrame({
          songId,
          prompt: finalPrompt,
          references: references.length > 0 ? references : undefined,
          mode,
          pinFirst,
          bboxes: finalBboxes,
          imageSize: imageSize ?? '1K',
          folder: 'frames',
        });
        nextFrame.prompt = cleanPrompt;
        nextFrame.assetIds = hit.shot.mode === 'text' ? [] : [...hit.shot.assetIds].sort();
        nextFrame.promptHash = createHash('sha256').update(cleanPrompt).digest('hex').slice(0, 16);

        const wip = await mutateWip(songId, async (latest) => {
          const cur = latest ?? snapshot;
          if (!cur.plan) throw new Error('No active storyboard');
          const curHit = findShot(cur.plan, shotId);
          if (!curHit) throw new Error('Shot not found');
          const prev = target === 'end' ? curHit.shot.endFrame : curHit.shot.startFrame;
          if (prev?.key && prev.key !== nextFrame.key) {
            void deleteFromR2('versions', prev.key).catch(() => {});
          }
          if (target === 'end') {
            curHit.shot.endFrame = nextFrame;
            curHit.shot.endFramePrompt = cleanPrompt;
            curHit.shot.endFrameBboxes = isEdit ? undefined : finalBboxes;
          } else {
            curHit.shot.startFrame = nextFrame;
            curHit.shot.startFramePrompt = cleanPrompt;
            curHit.shot.startFrameBboxes = isEdit ? undefined : finalBboxes;
          }
          curHit.shot.renderSec = computeRenderSec(Math.max(0.4, curHit.shot.endSec - curHit.shot.startSec), {
            lipSync: Boolean(curHit.shot.lipSync),
            hasEndFrame: Boolean(curHit.shot.endFrame?.url || curHit.shot.endFramePrompt),
          });
          return saveWip(cur);
        });

        return reply.send({ wip: await presentWipAsync(wip) });
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(400).send({ error: formatUserError(err, 'Keyframe generation failed') });
      }
    }
  );

  /**
   * POST /video/frame
   * Generate or conversationally edit a keyframe (start/end) or shared Bible reference sheet.
   * Zero song-wide lock: asset creation runs fully concurrently; shot keyframes lock ONLY that shot.
   */
  fastify.post('/frame', async (request, reply) => {
    try {
      const parsed = frameBody.safeParse(request.body);
      if (!parsed.success) return reply.code(400).send({ error: 'Invalid frame request' });

      const { songId, target, shotId, assetId, label, role, prompt, edit, imageSize } = parsed.data;
      await readSong(request, songId);

      if (target === 'asset') {
        const snapshot = (await getWip(songId, { consistent: true })) ?? createIdleWip(songId);
        if (!snapshot.plan) {
          const analyzed = await analyzeSong(songId, { useCache: true });
          if (!analyzed) throw new Error('Song not found');
          snapshot.plan = createEmptyPlan(analyzed.score);
        }

        if (edit && assetId) {
          const existing = snapshot.plan.bible.assets.find((a) => a.id === assetId);
          if (!existing) throw new Error('Reference asset not found');
          const updated = await generateFrame({
            songId,
            prompt,
            previousInteractionId: existing.interactionId,
            references: existing.interactionId ? undefined : [{ url: existing.url, label: existing.label }],
            imageSize: imageSize ?? '1K',
            thinking: 'medium',
            folder: 'assets',
          });
          const wip = await mutateWip(songId, async (latest) => {
            const cur = latest ?? snapshot;
            if (!cur.plan) throw new Error('No active storyboard');
            const dst = cur.plan.bible.assets.find((a) => a.id === assetId);
            if (!dst) throw new Error('Reference asset not found');
            if (dst.key) void deleteFromR2('versions', dst.key).catch(() => { });
            dst.url = updated.url;
            dst.key = updated.key;
            dst.prompt = updated.prompt;
            dst.interactionId = updated.interactionId;
            dst.source = 'generated';
            return saveWip(cur);
          });
          return reply.send({ wip: presentWip(wip) });
        }

        if (snapshot.plan.bible.assets.length >= MAX_ASSETS) {
          throw new Error(`Maximum ${MAX_ASSETS} reference assets allowed`);
        }
        const created = await generateAsset({
          songId,
          label: label || 'Reference',
          role: role || 'character',
          prompt: `${prompt}. ${snapshot.plan.bible.look}`.trim(),
        });
        const wip = await mutateWip(songId, async (latest) => {
          const cur = latest ?? snapshot;
          if (!cur.plan) {
            const analyzed = await analyzeSong(songId, { useCache: true });
            if (!analyzed) throw new Error('Song not found');
            cur.plan = createEmptyPlan(analyzed.score);
          }
          if (cur.plan.bible.assets.length >= MAX_ASSETS) {
            void deleteFromR2('versions', created.key).catch(() => { });
            throw new Error(`Maximum ${MAX_ASSETS} reference assets allowed`);
          }
          cur.plan.bible.assets.push(created);
          return saveWip(cur);
        });
        return reply.send({ wip: presentWip(wip) });
      }

      if (!shotId) throw new Error('shotId is required for shot keyframes');

      const wip = await withJobLock(`video:shot:${songId}:${shotId}`, async () => {
        const snapshot = await getWip(songId, { consistent: true });
        if (!snapshot?.plan) throw new Error('No active storyboard');
        const hit = findShot(snapshot.plan, shotId);
        if (!hit) throw new Error('Shot not found');

        const existingFrame = target === 'end' ? hit.shot.endFrame : hit.shot.startFrame;
        const shotRefs = snapshot.plan.bible.assets
          .filter((a) => hit.shot.assetIds.includes(a.id))
          .map((a) => ({ url: a.url, label: a.label, role: a.role, description: a.prompt }));

        // Always pass the current frame (on edit) OR opening frame (when generating an end frame)
        // + EVERY attached shot reference explicitly so End Frames preserve exact location & lighting.
        const references =
          edit && existingFrame?.url
            ? [{ url: existingFrame.url, label: 'Current shot frame to edit' }, ...shotRefs]
            : target === 'end' && hit.shot.startFrame?.url
              ? [
                  {
                    url: hit.shot.startFrame.url,
                    label: 'Opening frame of this exact shot — preserve same location, lighting, and actors',
                  },
                  ...shotRefs,
                ]
              : shotRefs;
        const usePrevChain = Boolean(edit && existingFrame?.interactionId && references.length === 0);

        const nextFrame = await generateFrame({
          songId,
          prompt: usePrevChain ? prompt : `${prompt}. ${snapshot.plan.bible.look}`.trim(),
          previousInteractionId: usePrevChain ? existingFrame!.interactionId : undefined,
          references: references.length > 0 ? references : undefined,
          imageSize: imageSize ?? '1K',
          thinking: references.length > 0 ? 'medium' : 'minimal',
          folder: 'frames',
        });
        nextFrame.assetIds = [...hit.shot.assetIds].sort();
        nextFrame.promptHash = createHash('sha256').update(prompt.trim()).digest('hex').slice(0, 16);

        return mutateWip(songId, async (latest) => {
          const cur = latest ?? snapshot;
          if (!cur.plan) throw new Error('No active storyboard');
          const curHit = findShot(cur.plan, shotId);
          if (!curHit) throw new Error('Shot not found');
          const prev = target === 'end' ? curHit.shot.endFrame : curHit.shot.startFrame;
          if (prev?.key && prev.key !== nextFrame.key) {
            void deleteFromR2('versions', prev.key).catch(() => { });
          }
          if (target === 'end') {
            curHit.shot.endFrame = nextFrame;
            curHit.shot.endFramePrompt = prompt;
          } else {
            curHit.shot.startFrame = nextFrame;
            curHit.shot.startFramePrompt = prompt;
          }
          curHit.shot.renderSec = computeRenderSec(Math.max(0.4, curHit.shot.endSec - curHit.shot.startSec), {
            lipSync: Boolean(curHit.shot.lipSync),
            hasEndFrame: Boolean(curHit.shot.endFrame?.url || curHit.shot.endFramePrompt),
          });
          return saveWip(cur);
        });
      });

      return reply.send({ wip: presentWip(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: formatUserError(err, 'Keyframe generation failed') });
    }
  });

  /**
   * POST /video/upload?songId=...&target=asset|start|end&shotId=...&label=...&role=...
   * Upload a custom reference image or replace a shot's start/end keyframe.
   */
  fastify.post<{
    Querystring: { songId?: string; target?: string; shotId?: string; label?: string; role?: string };
  }>('/upload', async (request, reply) => {
    try {
      const songId = (request.query.songId || '').trim();
      if (!songId) return reply.code(400).send({ error: 'songId is required' });
      await readSong(request, songId);

      const file = await request.file();
      if (!file) return reply.code(400).send({ error: 'Image file is required' });
      const data = await file.toBuffer();
      if (!data.length || data.length > 20 * 1024 * 1024) {
        return reply.code(400).send({ error: 'Image must be between 1 byte and 20 MB' });
      }

      const target = request.query.target === 'start' || request.query.target === 'end' ? request.query.target : 'asset';
      const stored = await normalizeAndStoreUpload(songId, data, target === 'asset' ? 'assets' : 'frames');

      const wip = await mutateWip(songId, async (existing) => {
        const cur = existing ?? createIdleWip(songId);
        if (!cur.plan) {
          const analyzed = await analyzeSong(songId, { useCache: true });
          if (!analyzed) throw new Error('Song not found');
          cur.plan = createEmptyPlan(analyzed.score);
        }

        if (target === 'asset') {
          if (cur.plan.bible.assets.length >= MAX_ASSETS) {
            void deleteFromR2('versions', stored.key).catch(() => { });
            throw new Error(`Maximum ${MAX_ASSETS} reference assets allowed`);
          }
          const rawRole = request.query.role;
          const role: Asset['role'] =
            rawRole === 'character' || rawRole === 'world' || rawRole === 'style' || rawRole === 'prop'
              ? rawRole
              : 'character';
          const asset: Asset = {
            id: `asset-${randomUUID().slice(0, 8)}`,
            label: (request.query.label || file.filename || 'Reference').slice(0, 60),
            role,
            url: stored.url,
            key: stored.key,
            source: 'uploaded',
            userProvided: true,
          };
          cur.plan.bible.assets.push(asset);
          return saveWip(cur);
        }

        const shotId = request.query.shotId;
        if (!shotId) {
          void deleteFromR2('versions', stored.key).catch(() => { });
          throw new Error('shotId is required when uploading a keyframe');
        }
        const hit = findShot(cur.plan, shotId);
        if (!hit) {
          void deleteFromR2('versions', stored.key).catch(() => { });
          throw new Error('Shot not found');
        }

        const prev = target === 'end' ? hit.shot.endFrame : hit.shot.startFrame;
        if (prev?.key) void deleteFromR2('versions', prev.key).catch(() => { });

        const frame = {
          url: stored.url,
          key: stored.key,
          prompt: prev?.prompt || hit.shot.prompt || 'Uploaded keyframe',
          source: 'uploaded' as const,
        };
        if (target === 'end') hit.shot.endFrame = frame;
        else hit.shot.startFrame = frame;
        return saveWip(cur);
      });

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Upload failed' });
    }
  });

  /**
   * DELETE /video/asset/:songId/:assetId
   * Remove a shared reference asset and detach it from shots.
   */
  fastify.delete<{ Params: { songId: string; assetId: string } }>('/asset/:songId/:assetId', async (request, reply) => {
    try {
      const { songId, assetId } = request.params;
      await readSong(request, songId);

      const wip = await mutateWip(songId, async (cur) => {
        if (!cur?.plan) throw new Error('No active storyboard');
        const idx = cur.plan.bible.assets.findIndex((a) => a.id === assetId);
        if (idx < 0) throw new Error('Reference not found');
        const [removed] = cur.plan.bible.assets.splice(idx, 1);
        for (const sh of allShots(cur.plan)) {
          sh.assetIds = sh.assetIds.filter((id) => id !== assetId);
        }
        if (removed.key) void deleteFromR2('versions', removed.key).catch(() => { });
        return saveWip(cur);
      });

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Failed to remove reference' });
    }
  });

  /**
   * POST /video/sketch
   * Parallel storyboard sketching (`none` | `half` | `all` | `section` | `shots`).
   * Priced at 0.5 CR ($0.005 USDC) per target sketch; `none` or 0 targets is free (0 CR).
   */
  fastify.post(
    '/sketch',
    {
      preHandler: [
        prepareDirectorRoute(sketchBody, 'Invalid sketch request', async (input, request, reply) => {
          const cur = await getWip(input.songId, { consistent: true });
          const state = getDirectorState(request);
          state.wip = cur;
          if (!cur?.plan) {
            return reply.code(400).send({ error: 'Create a storyboard before sketching' });
          }
          state.sketchTargets = selectSketchTargets(cur.plan, {
            mode: input.mode as SketchMode | undefined,
            sectionId: input.sectionId,
            shotIds: input.shotIds,
            onlyUnsketched: input.onlyUnsketched,
          });
        }),
        requireSessionPayment(async (request): Promise<SessionPaymentConfig | null> => {
          const targets = getDirectorState(request).sketchTargets ?? [];
          return priceSketches(targets.length, 'video-sketch');
        }),
      ],
    },
    async (request, reply) => {
      const state = getDirectorState(request);
      const parsed = state.input as z.infer<typeof sketchBody>;
      const { songId } = parsed;

      try {
        await readSong(request, songId);
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(403).send({ error: 'Unauthorized' });
      }

      const preTargets = state.sketchTargets ?? [];
      if (parsed.mode === 'none' || preTargets.length === 0) {
        const cur = await mutateWip(songId, async (existing) => {
          if (!existing) return null;
          if (existing.sketchPromptPending) {
            existing.sketchPromptPending = false;
            return saveWip(existing);
          }
          return existing;
        });
        const conn = openNdjsonStream(reply);
        conn.send({ type: 'done', wip: cur ?? state.wip ?? undefined, sketched: 0 });
        conn.close();
        return reply.send(conn.stream);
      }

      deferPayment(request);
      const jobRec = createJobRecord('sketch', `Sketching ${preTargets.length} frame${preTargets.length === 1 ? '' : 's'}`);
      const conn = openNdjsonStream(reply);
      const emitBoth = (ev: Record<string, unknown>) => {
        const tagged = { ...ev, jobId: jobRec.id };
        conn.send(tagged);
        void publishJobEvent(songId, tagged);
      };

      const job = createJobSignal(songId, jobRec.id);
      let sketchedSoFar = 0;
      const deliveredSketchWei = (count = sketchedSoFar) => String(BigInt(Math.max(0, count)) * SKETCH_ATOMICS);

      void (async () => {
        if (await job.checkCancelled()) {
          throw new CancelledError();
        }
        const cur = await getWip(songId, { consistent: true });
        if (!cur?.plan) {
          await settleAndEmit(request, songId, jobRec.id, emitBoth, { type: 'error', message: 'Create a storyboard before sketching', wip: cur ?? undefined }, false, { reason: 'Missing storyboard' });
          return;
        }

        const wantedIds = new Set(preTargets.map((t) => t.id));
        const targets = allShots(cur.plan).filter((sh) => wantedIds.has(sh.id));

        if (targets.length === 0) {
          await settleAndEmit(request, songId, jobRec.id, emitBoth, { type: 'done', wip: cur, sketched: 0 }, false, { finalAmountWei: '0', reason: 'No target sketches to generate' });
          return;
        }

        jobRec.label = `Sketching ${targets.length} frame${targets.length === 1 ? '' : 's'}`;
        jobRec.targetIds = targets.map((t) => t.id);

        const startedWip = await mutateWip(songId, async (existing) => {
          const latest = existing ?? cur;
          latest.sketchPromptPending = false;
          upsertJob(latest, jobRec);
          return saveWip(latest);
        });
        await registerDirectorPayment(request, songId, jobRec.id);
        cur.rev = startedWip.rev;
        cur.sketchPromptPending = false;
        cur.jobs = startedWip.jobs;
        cur.stage = startedWip.stage;
        emitBoth({ type: 'wip', wip: startedWip });
        warmVideoFleet(songId, desiredBurstForPlan(cur.plan));

        emitBoth({
          type: 'step',
          stepId: `sketch-${jobRec.id}`,
          status: 'running',
          label: jobRec.label,
          detail: `0 / ${targets.length}`,
        });

        let lastSavedWip: Wip = startedWip;
        const pendingSketched = new Map<string, Shot>();
        const sketchSaver = createCoalescedSaver<Wip>(
          async () => {
            const batch = new Map(pendingSketched);
            pendingSketched.clear();
            if (batch.size === 0) return lastSavedWip;
            const saved = await mutateWip(songId, async (existing) => {
              const latest = existing ?? cur;
              for (const shot of batch.values()) {
                const hit = findShot(latest.plan, shot.id);
                if (hit && shot.startFrame) {
                  hit.shot.startFrame = shot.startFrame;
                  hit.shot.startFramePrompt = shot.startFramePrompt;
                }
              }
              upsertJob(latest, { ...jobRec, detail: `${sketchedSoFar} / ${targets.length}` });
              return saveWip(latest);
            });
            lastSavedWip = saved;
            cur.rev = saved.rev;
            cur.jobs = saved.jobs;
            cur.stage = saved.stage;
            return saved;
          },
          { delayMs: 150, signal: job.signal }
        );

        const res = await sketchShotsBatch({
          wip: cur,
          shots: targets,
          persist: async () => {},
          onShotSketched: async (shot) => {
            sketchedSoFar += 1;
            pendingSketched.set(shot.id, shot);
            void updateDirectorPayment(songId, jobRec.id, deliveredSketchWei(sketchedSoFar));
            return sketchSaver.schedule();
          },
          signal: job.signal,
          emit: (ev) => emitBoth(ev as unknown as Record<string, unknown>),
        });

        await sketchSaver.flush();

        const actualSketched = Math.max(res.sketched, sketchedSoFar);
        const finalWei = deliveredSketchWei(actualSketched);

        emitBoth({
          type: 'step',
          stepId: `sketch-${jobRec.id}`,
          status: 'done',
          label: `Sketched ${res.sketched} frame${res.sketched === 1 ? '' : 's'}`,
        });
        await settleAndEmit(
          request,
          songId,
          jobRec.id,
          emitBoth,
          async () => {
            const finalWip = await mutateWip(songId, async (existing) => {
              const latest = existing ?? cur;
              latest.sketchPromptPending = false;
              upsertJob(latest, {
                ...jobRec,
                status: 'done',
                detail: `${res.sketched} sketched`,
              });
              return saveWip(latest);
            });
            return { type: 'done', wip: finalWip, ...res };
          },
          actualSketched > 0,
          { finalAmountWei: finalWei, reason: actualSketched > 0 ? undefined : 'No sketches generated' },
        );
      })()
        .catch(async (err: any) => {
          const partialWei = deliveredSketchWei(sketchedSoFar);
          if (isAbortError(err) || job.signal.aborted) {
            await settleAndEmit(
              request,
              songId,
              jobRec.id,
              emitBoth,
              async () => {
                const cur = await mutateWip(songId, async (latest) => {
                  if (!latest) return null;
                  upsertJob(latest, { ...jobRec, status: 'cancelled' });
                  return saveWip(latest);
                }).catch(() => null);
                return { type: 'cancelled', wip: cur ?? undefined };
              },
              sketchedSoFar > 0,
              { finalAmountWei: partialWei, reason: sketchedSoFar > 0 ? undefined : 'Sketching cancelled' },
            );
            return;
          }
          const message = formatUserError(err, 'Sketching failed');
          await settleAndEmit(
            request,
            songId,
            jobRec.id,
            emitBoth,
            async () => {
              const cur = await mutateWip(songId, async (latest) => {
                if (!latest) return null;
                upsertJob(latest, { ...jobRec, status: 'error', detail: message });
                return saveWip(latest);
              }).catch(() => null);
              return { type: 'error', message, wip: cur ?? undefined };
            },
            sketchedSoFar > 0,
            { finalAmountWei: partialWei, reason: message },
          );
        })
        .finally(async () => {
          const partialWei = deliveredSketchWei(sketchedSoFar);
          await finalizeDirectorPayment(request, songId, jobRec.id, sketchedSoFar > 0, { finalAmountWei: partialWei });
          job.dispose();
          conn.close();
        });

      return reply.send(conn.stream);
    }
  );

  /**
   * POST /video/render
   * Phase 2 — Clip rendering (full song, section, or isolated shot).
   * Priced at 50 CR ($0.50 USDC) per generated minute based on exact target shot durations.
   */
  fastify.post(
    '/render',
    {
      preHandler: [
        prepareDirectorRoute(renderBody, 'Invalid render request', async (input, request, reply) => {
          const cur = await getWip(input.songId, { consistent: true });
          const state = getDirectorState(request);
          state.wip = cur;
          if (input.shotId) {
            const lockHeld = Boolean(
              await valkey.get(`lock:video:shot:${input.songId}:${input.shotId}`).catch(() => null)
            );
            if (lockHeld) {
              state.shotRenderLocked = true;
              state.renderTargets = [];
              state.renderSkippedApproved = 0;
              return;
            }
          }
          const activeTargetSet = new Set(
            activeFreshJobs(cur).flatMap((j) => (j.type === 'render' || j.type === 'edit' ? j.targetIds ?? [] : []))
          );
          const sel = selectRenderTargets(cur, input, activeTargetSet);
          if (sel.error) {
            return reply.code(sel.error.includes('not found') ? 404 : 400).send({ error: sel.error });
          }
          state.renderTargets = sel.targets;
          state.renderSkippedApproved = sel.skippedApproved;
        }),
        requireSessionPayment(async (request): Promise<SessionPaymentConfig | null> => {
          const state = getDirectorState(request);
          if (state.shotRenderLocked) return null;
          const input = state.input as z.infer<typeof renderBody>;
          const targets = state.renderTargets ?? [];
          if (targets.length === 0) return null;
          const totalSec = targets.reduce((sum, sh) => sum + Math.max(0.4, sh.endSec - sh.startSec), 0);
          const action = input.shotId
            ? 'video-render-shot'
            : input.sectionId
              ? 'video-render-section'
              : 'video-render-all';
          return priceVideoDuration(totalSec, action);
        }),
      ],
    },
    async (request, reply) => {
      const state = getDirectorState(request);
      const parsed = { data: state.input as z.infer<typeof renderBody> };
      const { songId } = parsed.data;

      try {
        await readSong(request, songId);
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(403).send({ error: 'Unauthorized' });
      }

      if (state.shotRenderLocked) {
        const cur = state.wip ?? (await getWip(songId, { consistent: true }));
        const conn = openNdjsonStream(reply);
        conn.send({
          type: 'error',
          message: 'This shot is already rendering. Wait for it to finish or cancel it first.',
          wip: cur ?? undefined,
        });
        conn.close();
        return reply.send(conn.stream);
      }

      const preTargets = state.renderTargets ?? [];
      if (preTargets.length === 0) {
        const cur = state.wip ?? (await getWip(songId, { consistent: true }));
        const conn = openNdjsonStream(reply);
        if (parsed.data.shotId) {
          conn.send({
            type: 'error',
            message: 'Could not start rendering this shot. Refresh the storyboard and try again.',
            wip: cur ?? undefined,
          });
        } else {
          if (cur) conn.send({ type: 'wip', wip: cur });
          conn.send({
            type: 'done',
            wip: cur ?? undefined,
            completed: 0,
            failed: 0,
            cancelled: false,
            skippedApproved: state.renderSkippedApproved ?? 0,
          });
        }
        conn.close();
        return reply.send(conn.stream);
      }

      deferPayment(request);
      const isSingleShot = Boolean(parsed.data.shotId);
      const renderAction = isSingleShot
        ? 'video-render-shot'
        : parsed.data.sectionId
          ? 'video-render-section'
          : 'video-render-all';
      const jobRec = createJobRecord(
        'render',
        isSingleShot
          ? `Rendering ${parsed.data.shotId!.toUpperCase()}`
          : parsed.data.sectionId
            ? 'Rendering section'
            : 'Rendering clips'
      );
      const conn = openNdjsonStream(reply);
      const emitBoth = (ev: Record<string, unknown>) => {
        const tagged = { ...ev, jobId: jobRec.id };
        conn.send(tagged);
        void publishJobEvent(songId, tagged);
      };

      const job = createJobSignal(songId, jobRec.id);
      const targetIds = new Set<string>();
      const billedTargetIds = new Set(preTargets.map((sh) => sh.id));
      const completedShotSec = new Map<string, number>();
      const deliveredRenderWei = () => {
        let totalSec = 0;
        for (const sec of completedShotSec.values()) totalSec += sec;
        if (totalSec <= 0) return '0';
        return priceVideoDuration(totalSec, renderAction)?.amountWei ?? '0';
      };

      const runRenderOp = async () => {
        if (await job.checkCancelled()) {
          throw new CancelledError();
        }
        const [analyzed, cur] = await Promise.all([
          awaitDirectorSongContext(songId, job.signal),
          getWip(songId, { consistent: true }),
        ]);
        if (await job.checkCancelled()) {
          throw new CancelledError();
        }
        if (!analyzed) {
          await settleAndEmit(request, songId, jobRec.id, emitBoth, { type: 'error', message: 'Song not found', wip: cur ?? undefined }, false, { reason: 'Song not found' });
          return;
        }
        if (!cur?.plan) {
          await settleAndEmit(request, songId, jobRec.id, emitBoth, { type: 'error', message: 'Create a storyboard before rendering', wip: cur ?? undefined }, false, { reason: 'Missing storyboard' });
          return;
        }

        const quality: Quality = parsed.data.quality ?? cur.quality ?? '720p';
        cur.quality = quality;

        const skippedApproved = state.renderSkippedApproved ?? 0;
        const targets = allShots(cur.plan).filter((sh) => billedTargetIds.has(sh.id));

        if (targets.length === 0) {
          emitBoth({ type: 'wip', wip: cur });
          await settleAndEmit(
            request,
            songId,
            jobRec.id,
            emitBoth,
            {
              type: 'done',
              wip: cur,
              completed: 0,
              failed: 0,
              cancelled: false,
              skippedApproved,
            },
            false,
            { finalAmountWei: '0', reason: 'No target clips to render' },
          );
          return;
        }

        for (const sh of targets) {
          targetIds.add(sh.id);
          sh.status = 'queued';
          sh.error = null;
          if (isSingleShot) sh.approved = false;
        }

      const shotLabel = isSingleShot
        ? `Shot ${String(targets[0].index + 1).padStart(2, '0')}`
        : `${targets.length} clips`;
      jobRec.label = `Rendering ${shotLabel} (${quality})`;
      jobRec.detail = isSingleShot ? 'Queued' : `0 / ${targets.length} ready`;
      jobRec.targetIds = [...targetIds];

      let completedCount = 0;
      const pendingMutators: Array<(latest: Wip) => void> = [];
      const renderSaver = createCoalescedSaver<Wip>(
        async () => {
          const mutators = pendingMutators.splice(0, pendingMutators.length);
          const saved = await mutateWip(songId, async (existing) => {
            const latest = existing ?? cur;
            latest.quality = cur.quality;
            if (cur.assemblyStale) latest.assemblyStale = true;
            upsertJob(latest, jobRec);
            if (latest.plan && cur.plan) {
              // Merge ONLY this job's targetIds so concurrent sketches, ref uploads, and other shot renders are NEVER overwritten!
              for (const sh of allShots(cur.plan)) {
                if (!targetIds.has(sh.id)) continue;
                const hit = findShot(latest.plan, sh.id);
                if (!hit) continue;
                const dst = hit.shot;
                dst.prompt = sh.prompt;
                dst.camera = sh.camera;
                dst.motion = sh.motion;
                dst.mode = sh.mode;
                dst.lipSync = sh.lipSync;
                dst.vocalCue = sh.vocalCue;
                if (sh.startFramePrompt !== undefined) dst.startFramePrompt = sh.startFramePrompt;
                if (sh.startFrameBboxes !== undefined) dst.startFrameBboxes = sh.startFrameBboxes;
                if (sh.startFrame) dst.startFrame = sh.startFrame;
                dst.status = sh.status;
                dst.resolution = sh.resolution;
                dst.clipUrl = sh.clipUrl;
                dst.clipKey = sh.clipKey;
                dst.seed = sh.seed;
                dst.editTurns = sh.editTurns;
                dst.motionPeakSec = sh.motionPeakSec;
                dst.syncOffsetMs = sh.syncOffsetMs;
                const prevActiveTakeId = dst.activeTakeId;
                const mergedTakes = mergeTakesById(dst.takes, sh.takes);
                if (mergedTakes.length > 0) {
                  dst.takes = mergedTakes;
                  sh.takes = mergedTakes;
                }
                const nextActiveTakeId = sh.activeTakeId ?? dst.activeTakeId;
                dst.activeTakeId = nextActiveTakeId;
                const sameActiveTake = !nextActiveTakeId || prevActiveTakeId === nextActiveTakeId;
                const activeTakeQa = nextActiveTakeId
                  ? mergedTakes.find((t) => t.id === nextActiveTakeId)?.qa
                  : undefined;
                dst.qa =
                  activeTakeQa !== undefined
                    ? pickRicherReview(sameActiveTake ? dst.qa : null, activeTakeQa)
                    : sameActiveTake
                      ? pickRicherReview(dst.qa, sh.qa)
                      : sh.qa;
                sh.qa = dst.qa;
                dst.error = sh.error;
                dst.chainedFromPrev = sh.chainedFromPrev;
                if (sh.trimInSec !== undefined) dst.trimInSec = sh.trimInSec;
                if (isSingleShot) dst.approved = sh.approved;
              }
            }
            for (const fn of mutators) fn(latest);
            return saveWip(latest);
          });
          cur.rev = saved.rev;
          cur.jobs = saved.jobs;
          cur.stage = saved.stage;
          return saved;
        },
        { delayMs: 150, signal: job.signal }
      );
      const persist = (mutator?: (latest: Wip) => void): Promise<Wip> => {
        if (mutator) {
          pendingMutators.push(mutator);
          return renderSaver.flush();
        }
        return renderSaver.schedule();
      };
      const flushPersist = (mutator?: (latest: Wip) => void): Promise<Wip> => {
        if (mutator) pendingMutators.push(mutator);
        return renderSaver.flush();
      };

      const startedWip = await flushPersist();
      await registerDirectorPayment(request, songId, jobRec.id);
      emitBoth({ type: 'wip', wip: startedWip });

      const emitEvent = (ev: AgentEvent) => emitBoth(ev as unknown as Record<string, unknown>);

      const summary = await renderBatch({
        songId,
        jobId: jobRec.id,
        shots: targets,
        planSections: cur.plan.sections,
        quality,
        bibleLook: `${cur.plan.bible.look} ${cur.plan.bible.palette}`.trim(),
        assets: cur.plan.bible.assets,
        getAssets: () => cur.plan!.bible.assets,
        songAudioUrl: analyzed.song.url,
        vocalStemUrl: analyzed.score.vocalStemUrl,
        stems: analyzed.score.stems,
        bpm: analyzed.score.bpm,
        signal: job.signal,
        onShotStart: async (shot) => {
          if (job.signal.aborted) return;
          shot.status = 'rendering';
          shot.resolution = quality;
          const secLabel = cur.plan?.sections.find((s) => s.id === shot.sectionId)?.label;
          const shotTag = `Shot ${String(shot.index + 1).padStart(2, '0')}`;
          jobRec.detail = isSingleShot
            ? 'Rendering'
            : `${secLabel ? `${secLabel} · ` : ''}${completedCount} / ${targets.length} ready · ${shotTag}`;
          const snap = await persist().catch(() => null);
          if (snap) {
            emitBoth({ type: 'shot', shotId: shot.id, status: 'rendering', wip: snap });
          } else {
            emitBoth({ type: 'shot', shotId: shot.id, status: 'rendering' });
          }
        },
        onShotDone: async (shot, res) => {
          if (job.signal.aborted) return;
          const evicted = pushTake(shot, res.take);
          for (const key of evicted) {
            void deleteFromR2('versions', key).catch(() => { });
          }
          shot.chainedFromPrev = Boolean(res.chainedFromPrev);
          shot.editTurns = 0;
          shot.status = 'ready';
          shot.error = null;
          completedCount += 1;
          completedShotSec.set(shot.id, Math.max(0.4, shot.endSec - shot.startSec));
          void updateDirectorPayment(songId, jobRec.id, deliveredRenderWei());
          const secLabel = cur.plan?.sections.find((s) => s.id === shot.sectionId)?.label;
          jobRec.detail = isSingleShot
            ? 'Ready'
            : `${secLabel ? `${secLabel} · ` : ''}${completedCount} / ${targets.length} ready`;
          if (cur.previewUrl) cur.assemblyStale = true;
          const snap = await persist();
          emitBoth({ type: 'shot', shotId: shot.id, status: 'ready', wip: snap });
        },
        onShotError: async (shot, message) => {
          if (job.signal.aborted) return;
          shot.status = 'failed';
          shot.error = message;
          const snap = await flushPersist();
          emitBoth({ type: 'shot', shotId: shot.id, status: 'failed', message, wip: snap });
        },
        onFrameSynced: async (shot, frame) => {
          if (job.signal.aborted) return;
          shot.startFrame = frame;
          const snap = await flushPersist((latest) => {
            const h = findShot(latest.plan, shot.id);
            if (h) h.shot.startFrame = frame;
          });
          emitBoth({
            type: 'sketch',
            shotId: shot.id,
            sectionId: shot.sectionId,
            url: frame.url,
            wip: snap,
          });
        },
        onRepairTake: async (shot, review) =>
          reflectAndRepairTake({
            wip: cur,
            shot,
            review,
            emit: emitEvent,
            persist: () =>
              flushPersist((latest) => {
                const hit = findShot(latest.plan, shot.id);
                if (!hit) return;
                hit.shot.prompt = shot.prompt;
                hit.shot.camera = shot.camera;
                hit.shot.motion = shot.motion;
                hit.shot.mode = shot.mode;
                hit.shot.lipSync = shot.lipSync;
                hit.shot.vocalCue = shot.vocalCue;
                if (shot.startFramePrompt !== undefined) hit.shot.startFramePrompt = shot.startFramePrompt;
                if (shot.startFrameBboxes !== undefined) hit.shot.startFrameBboxes = shot.startFrameBboxes;
                if (shot.startFrame) hit.shot.startFrame = shot.startFrame;
              }),
            signal: job.signal,
          }),
        onReviewReady: async (shot, takeId, review) => {
          const localTk = shot.takes?.find((t) => t.id === takeId);
          if (localTk) localTk.qa = pickRicherReview(localTk.qa, review);
          if (!shot.activeTakeId || shot.activeTakeId === takeId) {
            shot.qa = pickRicherReview(shot.qa, review);
          }
          const updated = await mutateWip(songId, async (latest) => {
            if (!latest?.plan) return null;
            const hit = findShot(latest.plan, shot.id);
            if (!hit) return null;
            const tk = hit.shot.takes?.find((t) => t.id === takeId);
            if (tk) tk.qa = pickRicherReview(tk.qa, review);
            if (!hit.shot.activeTakeId || hit.shot.activeTakeId === takeId) {
              hit.shot.qa = pickRicherReview(hit.shot.qa, review);
            }
            return saveWip(latest);
          }).catch(() => null);
          if (updated) {
            void publishJobEvent(songId, { type: 'wip', wip: updated, jobId: jobRec.id });
          }
        },
      });

      const wasCancelled = summary.cancelled || (await job.checkCancelled());
      if (wasCancelled) {
        const partialWei = deliveredRenderWei();
        await settleAndEmit(
          request,
          songId,
          jobRec.id,
          emitBoth,
          async () => {
            const finalWip = await mutateWip(songId, async (existing) => {
              const latest = existing ?? cur;
              for (const sh of allShots(latest.plan)) {
                if (targetIds.has(sh.id) && (sh.status === 'queued' || sh.status === 'rendering' || sh.status === 'checking')) {
                  sh.status = sh.clipUrl ? 'ready' : 'draft';
                }
              }
              upsertJob(latest, { ...jobRec, status: 'cancelled', detail: 'Stopped' });
              return saveWip(latest);
            });
            return { type: 'cancelled', wip: finalWip, ...summary, skippedApproved };
          },
          BigInt(partialWei) > 0n,
          { finalAmountWei: partialWei, reason: BigInt(partialWei) > 0n ? undefined : 'Render cancelled before any clips finished' },
        );
        return;
      }

      const allFailed = summary.failed > 0 && summary.completed === 0;
      const finalWei = deliveredRenderWei();
      if (cur.previewUrl && summary.completed > 0) {
        cur.assemblyStale = true;
      }
      // Persist rendered clip/take results while jobRec.status is still 'running', then settle atomically
      // before flipping jobRec.status to 'done'/'error' so recoverPayments never double-settles or aborts.
      await flushPersist();
      await settleAndEmit(
        request,
        songId,
        jobRec.id,
        emitBoth,
        async () => {
          jobRec.status = allFailed ? 'error' : 'done';
          jobRec.detail = allFailed
            ? `${summary.failed} failed`
            : `${summary.completed}/${targets.length} ready`;
          const finalWip = await flushPersist();
          emitBoth({ type: 'wip', wip: finalWip });
          return { type: 'done', wip: finalWip, ...summary, skippedApproved };
        },
        BigInt(finalWei) > 0n,
        { finalAmountWei: finalWei, reason: BigInt(finalWei) > 0n ? undefined : 'All shots failed to render' },
      );
    };

    const runPromise = parsed.data.shotId
      ? withJobLock(`video:shot:${songId}:${parsed.data.shotId}`, runRenderOp)
      : runRenderOp();

    void runPromise
      .catch(async (err: any) => {
        const partialWei = deliveredRenderWei();
        if (isAbortError(err) || job.signal.aborted) {
          await settleAndEmit(
            request,
            songId,
            jobRec.id,
            emitBoth,
            async () => {
              const cur = await mutateWip(songId, async (latest) => {
                if (!latest) return null;
                for (const sh of allShots(latest.plan)) {
                  if (targetIds.has(sh.id) && (sh.status === 'queued' || sh.status === 'rendering' || sh.status === 'checking')) {
                    sh.status = sh.clipUrl ? 'ready' : 'draft';
                  }
                }
                upsertJob(latest, { ...jobRec, status: 'cancelled', detail: 'Stopped' });
                return saveWip(latest);
              }).catch(() => null);
              return { type: 'cancelled', wip: cur ?? undefined };
            },
            BigInt(partialWei) > 0n,
            { finalAmountWei: partialWei, reason: BigInt(partialWei) > 0n ? undefined : 'Render cancelled' },
          );
          return;
        }
        const message = formatUserError(err, 'Render could not complete. Please retry.');
        await settleAndEmit(
          request,
          songId,
          jobRec.id,
          emitBoth,
          async () => {
            const cur = await mutateWip(songId, async (latest) => {
              if (!latest) return null;
              for (const sh of allShots(latest.plan)) {
                if (targetIds.has(sh.id) && (sh.status === 'queued' || sh.status === 'rendering' || sh.status === 'checking')) {
                  sh.status = sh.clipUrl ? 'ready' : 'draft';
                }
              }
              upsertJob(latest, { ...jobRec, status: 'error', detail: message });
              return saveWip(latest);
            }).catch(() => null);
            return { type: 'error', message, wip: cur ?? undefined };
          },
          BigInt(partialWei) > 0n,
          { finalAmountWei: partialWei, reason: message },
        );
      })
      .finally(async () => {
        const partialWei = deliveredRenderWei();
        await finalizeDirectorPayment(request, songId, jobRec.id, BigInt(partialWei) > 0n, { finalAmountWei: partialWei });
        job.dispose();
        conn.close();
      });

    return reply.send(conn.stream);
  });

  /**
   * POST /video/edit
   * Surgical conversational edit on ONE already-rendered shot (per-shot lock only -> 100% concurrent across shots!).
   * Priced at 50 CR ($0.50 USDC) per generated minute based on exact shot duration.
   */
  fastify.post(
    '/edit',
    {
      preHandler: [
        prepareDirectorRoute(editClipBody, 'Invalid edit request', async (input, request, reply) => {
          const cur = await getWip(input.songId, { consistent: true });
          const state = getDirectorState(request);
          state.wip = cur;
          if (!cur?.plan) {
            return reply.code(400).send({ error: 'No active storyboard' });
          }
          const hit = findShot(cur.plan, input.shotId);
          if (!hit) {
            return reply.code(404).send({ error: 'Shot not found' });
          }
          state.editShot = hit.shot;
        }),
        requireSessionPayment(async (request): Promise<SessionPaymentConfig | null> => {
          const shot = getDirectorState(request).editShot;
          if (!shot) return null;
          const durationSec = Math.max(0.4, shot.endSec - shot.startSec);
          return priceVideoDuration(durationSec, 'video-edit');
        }),
      ],
    },
    async (request, reply) => {
      try {
        const parsed = { data: getDirectorState(request).input as z.infer<typeof editClipBody> };
        const { songId, shotId } = parsed.data;
        await readSong(request, songId);

      const analyzed = await analyzeSong(songId, { useCache: true });
      if (!analyzed) return reply.code(404).send({ error: 'Song not found' });

      const jobRec = createJobRecord('edit', `Editing ${shotId.toUpperCase()}`, 'Rendering', [shotId]);

      const wip = await withJobLock(`video:shot:${songId}:${shotId}`, async () => {
        const cur = await getWip(songId, { consistent: true });
        if (!cur?.plan) throw new Error('No active storyboard');
        const hit = findShot(cur.plan, shotId);
        if (!hit) throw new Error('Shot not found');

        jobRec.label = `Editing Shot ${String(hit.shot.index + 1).padStart(2, '0')}`;
        await mutateWip(songId, async (latest) => {
          if (!latest?.plan) return null;
          const h = findShot(latest.plan, shotId);
          if (h) h.shot.status = 'rendering';
          upsertJob(latest, jobRec);
          return saveWip(latest);
        });

        try {
          const baseRes: Quality =
            hit.shot.resolution === '544p' || hit.shot.resolution === '720p' || hit.shot.resolution === '1080p'
              ? hit.shot.resolution
              : cur.quality ?? '720p';
          const quality: Quality = parsed.data.quality ?? baseRes;
          const refUrls = [
            ...(hit.shot.startFrame?.url ? [hit.shot.startFrame.url] : []),
            ...cur.plan.bible.assets.filter((a) => hit.shot.assetIds.includes(a.id)).map((a) => a.url),
          ];

          const res = await editShotClip({
            songId,
            shot: hit.shot,
            instruction: parsed.data.instruction,
            quality,
            bibleLook: `${cur.plan.bible.look} ${cur.plan.bible.palette}`.trim(),
            assets: cur.plan.bible.assets,
            editKind: (parsed.data.editKind as EditKind | undefined) ?? 'restyle',
            bboxes: parsed.data.bboxes as BBox[] | undefined,
            startTime: parsed.data.startTime,
            endTime: parsed.data.endTime,
            maskUrl: parsed.data.maskUrl,
            maskB64: parsed.data.maskB64,
            songAudioUrl: analyzed.song.url,
            vocalStemUrl: analyzed.score.vocalStemUrl,
            stems: analyzed.score.stems,
            endImageUrl: null,
            bpm: analyzed.score.bpm,
            referenceUrls: refUrls,
            onReviewReady: async (editedShot, takeId, review) => {
              const updated = await mutateWip(songId, async (latest) => {
                if (!latest?.plan) return null;
                const h = findShot(latest.plan, editedShot.id);
                if (!h) return null;
                const tk = h.shot.takes?.find((t) => t.id === takeId);
                if (tk) tk.qa = review;
                if (!h.shot.activeTakeId || h.shot.activeTakeId === takeId) {
                  h.shot.qa = review;
                }
                return saveWip(latest);
              }).catch(() => null);
              if (updated) {
                void publishJobEvent(songId, { type: 'wip', wip: updated, jobId: jobRec.id });
              }
            },
          });

          return mutateWip(songId, async (latest) => {
            const targetWip = latest ?? cur;
            const targetHit = findShot(targetWip.plan, shotId);
            if (!targetHit) throw new Error('Shot not found');
            const evicted = pushTake(targetHit.shot, res.take);
            for (const key of evicted) {
              void deleteFromR2('versions', key).catch(() => { });
            }
            targetHit.shot.editTurns += 1;
            targetHit.shot.chainedFromPrev = false;
            if (hit.shot.startFrame) targetHit.shot.startFrame = hit.shot.startFrame;
            targetHit.shot.status = 'ready';
            targetHit.shot.error = null;
            targetHit.shot.approved = false;
            if (targetWip.previewUrl) {
              targetWip.assemblyStale = true;
            }
            upsertJob(targetWip, { ...jobRec, status: 'done', detail: 'Ready' });
            return saveWip(targetWip);
          });
        } catch (err) {
          const message = formatUserError(err, 'Clip edit failed');
          await mutateWip(songId, async (latest) => {
            if (!latest?.plan) return null;
            const h = findShot(latest.plan, shotId);
            if (h) {
              h.shot.status = h.shot.clipUrl ? 'ready' : 'failed';
              h.shot.error = message;
            }
            upsertJob(latest, { ...jobRec, status: 'error', detail: message });
            return saveWip(latest);
          }).catch(() => {});
          throw err;
        }
      });

      return reply.send({ wip: await presentWipAsync(wip) });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: formatUserError(err, 'Clip edit failed') });
    }
  });

  /**
   * POST /video/assemble
   * Phase 3 — Explicit user-triggered Assembly via Dedicated Producer Sub-Agent (`producer.ts`)
   * + optional 1080p/4K Master Upscale + EDL-driven chunked FFmpeg mount with synchronized master audio (`AAC 192k`).
   * Priced at 5 CR ($0.05 USDC), or 10 CR ($0.10 USDC) when combined with 1080p/4K upscale.
   */
  fastify.post(
    '/assemble',
    {
      preHandler: [
        prepareDirectorRoute(assembleBody, 'Invalid assembly request', async (input, request, reply) => {
          const cur = await getWip(input.songId, { consistent: true });
          const state = getDirectorState(request);
          state.wip = cur;
          if (!cur?.plan) {
            return reply.code(400).send({ error: 'Create a storyboard before assembling' });
          }
          const readyCount = allShots(cur.plan).filter((s) => Boolean(s.clipUrl)).length;
          if (readyCount === 0) {
            return reply.code(400).send({ error: 'Render at least one clip before assembling' });
          }
        }),
        requireSessionPayment(async (request): Promise<SessionPaymentConfig | null> => {
          const input = getDirectorState(request).input as z.infer<typeof assembleBody>;
          return input.upscale && input.upscale !== 'none' ? PRICING.assembleUpscale : PRICING.assemble;
        }),
      ],
    },
    async (request, reply) => {
      const parsed = { data: getDirectorState(request).input as z.infer<typeof assembleBody> };
      const { songId } = parsed.data;

      try {
        await readSong(request, songId);
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(403).send({ error: 'Unauthorized' });
      }

      const analyzed = await awaitDirectorSongContext(songId);
      if (!analyzed) return reply.code(404).send({ error: 'Song not found' });

      deferPayment(request);
      const jobRec = createJobRecord('assemble', 'Assembling master video', 'Preparing');
      const conn = openNdjsonStream(reply);
      const emitBoth = (ev: Record<string, unknown>) => {
        const tagged = { ...ev, jobId: jobRec.id };
        conn.send(tagged);
        void publishJobEvent(songId, tagged);
      };

      const job = createJobSignal(songId, jobRec.id);

    void withJobLock(`video:assemble:${songId}`, async () => {
      if (await job.checkCancelled()) {
        throw new CancelledError();
      }
      const cur = await getWip(songId, { consistent: true });
      if (!cur?.plan) {
        await settleAndEmit(request, songId, jobRec.id, emitBoth, { type: 'error', message: 'Create a storyboard before assembling', wip: cur ?? undefined }, false, { reason: 'Missing storyboard' });
        return;
      }
      const readyCount = allShots(cur.plan).filter((s) => Boolean(s.clipUrl)).length;
      if (readyCount === 0) {
        await settleAndEmit(request, songId, jobRec.id, emitBoth, { type: 'error', message: 'Render at least one clip before assembling', wip: cur }, false, { reason: 'No rendered clips' });
        return;
      }

      const upscaleTarget = parsed.data.upscale && parsed.data.upscale !== 'none' ? parsed.data.upscale : null;
      const saveAfter = Boolean(parsed.data.saveAfter);

      jobRec.label = upscaleTarget ? `Upscaling & assembling (${upscaleTarget.toUpperCase()})` : 'Assembling master';
      jobRec.detail = upscaleTarget ? `Upscaling to ${upscaleTarget.toUpperCase()}` : 'Reviewing clips';

      const startedWip = await mutateWip(songId, async (existing) => {
        const latest = existing ?? cur;
        upsertJob(latest, jobRec);
        return saveWip(latest);
      });
      await registerDirectorPayment(request, songId, jobRec.id);
      emitBoth({ type: 'wip', wip: startedWip });

      // Run neural super-resolution and Producer EDL planning in parallel (EDL inspects cached Take metadata & existing cuts)
      const upscalePromise = (async (): Promise<Map<string, Buffer> | undefined> => {
        if (!upscaleTarget) return undefined;
        const planShots = allShots(cur.plan!);
        const toUpscale = planShots.filter(
          (s) => Boolean(s.clipUrl) && resolutionRank(s.resolution) < resolutionRank(upscaleTarget)
        );
        if (toUpscale.length === 0) return undefined;
        emitBoth({
          type: 'step',
          stepId: 'assemble-upscale',
          status: 'running',
          label: `Super-resolving ${toUpscale.length} cuts to ${upscaleTarget.toUpperCase()}`,
          detail: `0 / ${toUpscale.length}`,
        });
        // Strictly non-destructive neural super-resolution: NEVER replaces or mutates storyboard shots!
        const upRes = await upscaleBatch({
          songId,
          shots: toUpscale,
          target: upscaleTarget,
          signal: job.signal,
          onShotDone: async (_shot, doneCount, totalCount) => {
            jobRec.detail = `Super-resolving ${doneCount}/${totalCount} (${upscaleTarget.toUpperCase()})`;
            emitBoth({
              type: 'step',
              stepId: 'assemble-upscale',
              status: doneCount >= totalCount ? 'done' : 'running',
              label:
                doneCount >= totalCount
                  ? `Super-resolved ${doneCount} cuts to ${upscaleTarget.toUpperCase()}`
                  : `Super-resolving cuts to ${upscaleTarget.toUpperCase()}`,
              detail: `${doneCount} / ${totalCount}`,
            });
          },
        });
        return upRes.clips;
      })();

      const edlPromise = planEdl({
        wip: cur,
        score: analyzed.score,
        instruction: parsed.data.instruction,
        useProducer: parsed.data.useProducer ?? true,
        emit: (ev) => emitBoth(ev as unknown as Record<string, unknown>),
        signal: job.signal,
      });

      const [upscaledClips, { edl }] = await Promise.all([upscalePromise, edlPromise]);

      if (await job.checkCancelled()) {
        throw new CancelledError();
      }

      const renderedResolutions = allShots(cur.plan)
        .filter((s) => Boolean(s.clipUrl))
        .map((s) => s.resolution);
      const highestRendered = renderedResolutions.sort((a, b) => resolutionRank(b) - resolutionRank(a))[0];
      const outputResolution: Resolution = upscaleTarget ?? cur.quality ?? highestRendered ?? '720p';
      jobRec.detail = `Mounting ${outputResolution.toUpperCase()} master`;
      const edlWip = await mutateWip(songId, async (existing) => {
        const latest = existing ?? cur;
        latest.edl = edl;
        upsertJob(latest, jobRec);
        return saveWip(latest);
      });
      emitBoth({ type: 'edl', edl, wip: edlWip });

      emitBoth({
        type: 'step',
        stepId: 'assemble-mount',
        status: 'running',
        label: `Mounting ${outputResolution.toUpperCase()} master`,
      });

      const assembled = await assemblePreview(cur, analyzed.score, {
        edl,
        songAudioUrl: analyzed.song.url,
        outputResolution,
        upscaledClips,
        onProgress: (done, total) => {
          emitBoth({
            type: 'step',
            stepId: 'assemble-mount',
            status: 'running',
            label: `Mounting ${outputResolution.toUpperCase()} master`,
            detail: `${done} / ${total} cuts`,
          });
        },
        signal: job.signal,
      });

      if (await job.checkCancelled()) {
        throw new CancelledError();
      }

      let savedVideoUrl: string | undefined;
      let stagedWip = await mutateWip(songId, async (existing) => {
        const latest = existing ?? cur;
        latest.edl = edl;
        latest.previewUrl = assembled.previewUrl;
        latest.previewKey = assembled.previewKey;
        latest.previewRev = (latest.previewRev || 0) + 1;
        latest.masterResolution = outputResolution;
        latest.durationSec = assembled.durationSec;
        latest.assemblyStale = false;
        latest.error = null;
        return saveWip(latest);
      });

      if (saveAfter) {
        const committed = await commitPreviewToSong(stagedWip);
        savedVideoUrl = committed.video;
      }

      emitBoth({
        type: 'step',
        stepId: 'assemble-mount',
        status: 'done',
        label: saveAfter ? 'Master saved to song' : 'Master video ready',
      });
      await settleAndEmit(
        request,
        songId,
        jobRec.id,
        emitBoth,
        async () => {
          const finalWip = await mutateWip(songId, async (existing) => {
            const latest = existing ?? stagedWip;
            if (saveAfter) latest.stage = 'saved';
            upsertJob(latest, { ...jobRec, status: 'done', detail: 'Master ready' });
            return saveWip(latest);
          });
          emitBoth({ type: 'wip', wip: finalWip });
          return { type: 'done', wip: finalWip, edl, ...(savedVideoUrl ? { video: savedVideoUrl } : {}) };
        },
        true,
      );
    })
      .catch(async (err: any) => {
        if (isAbortError(err) || job.signal.aborted) {
          await settleAndEmit(
            request,
            songId,
            jobRec.id,
            emitBoth,
            async () => {
              const cur = await mutateWip(songId, async (latest) => {
                if (!latest) return null;
                upsertJob(latest, { ...jobRec, status: 'cancelled', detail: 'Stopped' });
                latest.error = null;
                return saveWip(latest);
              }).catch(() => null);
              return { type: 'cancelled', wip: cur ?? undefined };
            },
            false,
            { reason: 'Assembly cancelled' },
          );
          return;
        }
        const message = formatUserError(err, 'Assembly could not complete. Please retry.');
        await settleAndEmit(
          request,
          songId,
          jobRec.id,
          emitBoth,
          async () => {
            const cur = await mutateWip(songId, async (latest) => {
              if (!latest) return null;
              upsertJob(latest, { ...jobRec, status: 'error', detail: message });
              latest.error = message;
              return saveWip(latest);
            }).catch(() => null);
            return { type: 'error', message, wip: cur ?? undefined };
          },
          false,
          { reason: message },
        );
      })
      .finally(async () => {
        await finalizeDirectorPayment(request, songId, jobRec.id, false);
        job.dispose();
        conn.close();
      });

    return reply.send(conn.stream);
  });

  /**
   * POST /video/upscale
   * Non-destructive 1080p / 4K super-resolution of rendered clips + master remount using existing EDL.
   * Priced at 5 CR ($0.05 USDC). Supports optional `saveAfter: true` to save directly to the song record.
   */
  fastify.post(
    '/upscale',
    {
      preHandler: [
        prepareDirectorRoute(upscaleBody, 'Invalid upscale request', async (input, request, reply) => {
          const cur = await getWip(input.songId, { consistent: true });
          const state = getDirectorState(request);
          state.wip = cur;
          if (!cur?.plan) {
            return reply.code(400).send({ error: 'Create a storyboard before upscaling' });
          }
          const readyCount = allShots(cur.plan).filter((s) => Boolean(s.clipUrl)).length;
          if (readyCount === 0) {
            return reply.code(400).send({ error: 'Render at least one clip before upscaling' });
          }
        }),
        requireSessionPayment(PRICING.upscale),
      ],
    },
    async (request, reply) => {
      const { songId, target: upscaleTarget, saveAfter } = getDirectorState(request).input as z.infer<
        typeof upscaleBody
      >;

      try {
        await readSong(request, songId);
      } catch (err: any) {
        if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
        return reply.code(403).send({ error: 'Unauthorized' });
      }

      const analyzed = await awaitDirectorSongContext(songId);
      if (!analyzed) return reply.code(404).send({ error: 'Song not found' });

      deferPayment(request);
      const jobRec = createJobRecord(
        'upscale',
        `Upscaling master (${upscaleTarget.toUpperCase()})`,
        `Upscaling to ${upscaleTarget.toUpperCase()}`
      );
      const conn = openNdjsonStream(reply);
      const emitBoth = (ev: Record<string, unknown>) => {
        const tagged = { ...ev, jobId: jobRec.id };
        conn.send(tagged);
        void publishJobEvent(songId, tagged);
      };

      const job = createJobSignal(songId, jobRec.id);

      void withJobLock(`video:assemble:${songId}`, async () => {
        if (await job.checkCancelled()) throw new CancelledError();
        const cur = await getWip(songId, { consistent: true });
        if (!cur?.plan) {
          await settleAndEmit(request, songId, jobRec.id, emitBoth, { type: 'error', message: 'Create a storyboard before upscaling', wip: cur ?? undefined }, false, { reason: 'Missing storyboard' });
          return;
        }
        const planShots = allShots(cur.plan);
        const readyShots = planShots.filter((s) => Boolean(s.clipUrl));
        if (readyShots.length === 0) {
          await settleAndEmit(request, songId, jobRec.id, emitBoth, { type: 'error', message: 'Render at least one clip before upscaling', wip: cur }, false, { reason: 'No rendered clips' });
          return;
        }

        const startedWip = await mutateWip(songId, async (existing) => {
          const latest = existing ?? cur;
          upsertJob(latest, jobRec);
          return saveWip(latest);
        });
        await registerDirectorPayment(request, songId, jobRec.id);
        emitBoth({ type: 'wip', wip: startedWip });

        let upscaledClips: Map<string, Buffer> | undefined;
        const toUpscale = readyShots.filter((s) => resolutionRank(s.resolution) < resolutionRank(upscaleTarget));
        if (toUpscale.length > 0) {
          emitBoth({
            type: 'step',
            stepId: 'upscale-clips',
            status: 'running',
            label: `Super-resolving ${toUpscale.length} cuts to ${upscaleTarget.toUpperCase()}`,
            detail: `0 / ${toUpscale.length}`,
          });
          const upRes = await upscaleBatch({
            songId,
            shots: toUpscale,
            target: upscaleTarget,
            signal: job.signal,
            onShotDone: async (_shot, doneCount, totalCount) => {
              jobRec.detail = `Super-resolving ${doneCount}/${totalCount} (${upscaleTarget.toUpperCase()})`;
              emitBoth({
                type: 'step',
                stepId: 'upscale-clips',
                status: doneCount >= totalCount ? 'done' : 'running',
                label:
                  doneCount >= totalCount
                    ? `Super-resolved ${doneCount} cuts to ${upscaleTarget.toUpperCase()}`
                    : `Super-resolving cuts to ${upscaleTarget.toUpperCase()}`,
                detail: `${doneCount} / ${totalCount}`,
              });
            },
          });
          upscaledClips = upRes.clips;
        }

        if (await job.checkCancelled()) throw new CancelledError();

        const edl =
          cur.edl ??
          (
            await planEdl({
              wip: cur,
              score: analyzed.score,
              useProducer: false,
              emit: (ev) => emitBoth(ev as unknown as Record<string, unknown>),
              signal: job.signal,
            })
          ).edl;
        jobRec.detail = `Mounting ${upscaleTarget.toUpperCase()} master`;
        emitBoth({
          type: 'step',
          stepId: 'upscale-mount',
          status: 'running',
          label: `Mounting ${upscaleTarget.toUpperCase()} master`,
        });

        const assembled = await assemblePreview(cur, analyzed.score, {
          edl,
          songAudioUrl: analyzed.song.url,
          outputResolution: upscaleTarget,
          upscaledClips,
          onProgress: (done, total) => {
            emitBoth({
              type: 'step',
              stepId: 'upscale-mount',
              status: 'running',
              label: `Mounting ${upscaleTarget.toUpperCase()} master`,
              detail: `${done} / ${total} cuts`,
            });
          },
          signal: job.signal,
        });

        if (await job.checkCancelled()) throw new CancelledError();

        let savedVideoUrl: string | undefined;
        const stagedWip = await mutateWip(songId, async (existing) => {
          const latest = existing ?? cur;
          latest.edl = edl;
          latest.previewUrl = assembled.previewUrl;
          latest.previewKey = assembled.previewKey;
          latest.previewRev = (latest.previewRev || 0) + 1;
          latest.masterResolution = upscaleTarget;
          latest.durationSec = assembled.durationSec;
          latest.assemblyStale = false;
          latest.error = null;
          return saveWip(latest);
        });

        if (saveAfter) {
          const committed = await commitPreviewToSong(stagedWip);
          savedVideoUrl = committed.video;
        }

        emitBoth({
          type: 'step',
          stepId: 'upscale-mount',
          status: 'done',
          label: saveAfter
            ? `${upscaleTarget.toUpperCase()} master saved to song`
            : `${upscaleTarget.toUpperCase()} master ready`,
        });
        await settleAndEmit(
          request,
          songId,
          jobRec.id,
          emitBoth,
          async () => {
            const finalWip = await mutateWip(songId, async (existing) => {
              const latest = existing ?? stagedWip;
              if (saveAfter) latest.stage = 'saved';
              upsertJob(latest, { ...jobRec, status: 'done', detail: `${upscaleTarget.toUpperCase()} master ready` });
              return saveWip(latest);
            });
            emitBoth({ type: 'wip', wip: finalWip });
            return { type: 'done', wip: finalWip, edl, ...(savedVideoUrl ? { video: savedVideoUrl } : {}) };
          },
          true,
        );
      })
        .catch(async (err: any) => {
          if (isAbortError(err) || job.signal.aborted) {
            await settleAndEmit(
              request,
              songId,
              jobRec.id,
              emitBoth,
              async () => {
                const cur = await mutateWip(songId, async (latest) => {
                  if (!latest) return null;
                  upsertJob(latest, { ...jobRec, status: 'cancelled', detail: 'Stopped' });
                  latest.error = null;
                  return saveWip(latest);
                }).catch(() => null);
                return { type: 'cancelled', wip: cur ?? undefined };
              },
              false,
              { reason: 'Upscaling cancelled' },
            );
            return;
          }
          const message = formatUserError(err, 'Upscaling could not complete. Please retry.');
          await settleAndEmit(
            request,
            songId,
            jobRec.id,
            emitBoth,
            async () => {
              const cur = await mutateWip(songId, async (latest) => {
                if (!latest) return null;
                upsertJob(latest, { ...jobRec, status: 'error', detail: message });
                latest.error = message;
                return saveWip(latest);
              }).catch(() => null);
              return { type: 'error', message, wip: cur ?? undefined };
            },
            false,
            { reason: message },
          );
        })
        .finally(async () => {
          await finalizeDirectorPayment(request, songId, jobRec.id, false);
          job.dispose();
          conn.close();
        });

      return reply.send(conn.stream);
    }
  );

  /**
   * POST /video/cancel
   * Multi-replica instant cancellation: pass `jobId` to stop ONE operation cleanly without interrupting
   * concurrent jobs, or omit `jobId` to stop all active operations on the song.
   */
  fastify.post('/cancel', async (request, reply) => {
    try {
      const parsed = cancelBody.safeParse(request.body);
      if (!parsed.success) return reply.code(400).send({ error: 'songId is required' });
      const { songId, jobId } = parsed.data;
      await readSong(request, songId);

      if (jobId) {
        await abortJob(songId, jobId);
        void cancelVideoJobs({ jobId: `${songId}:${jobId}` });
      } else {
        await abortSongJobs(songId);
        void cancelVideoJobs({ songId });
      }

      const cur = await mutateWip(songId, async (latest) => {
        if (!latest) return null;
        const targetShotSet = new Set<string>();
        const nextJobs = (Array.isArray(latest.jobs) ? latest.jobs : []).map((j) => {
          if (j.status !== 'running') return j;
          if (jobId && j.id !== jobId) return j;
          for (const tid of j.targetIds ?? []) targetShotSet.add(tid);
          return { ...j, status: 'cancelled' as const, detail: 'Stopped', updatedAt: Date.now() };
        });
        latest.jobs = nextJobs;
        for (const sh of allShots(latest.plan)) {
          if (sh.status === 'queued' || sh.status === 'rendering') {
            if (!jobId || targetShotSet.has(sh.id)) {
              sh.status = sh.clipUrl ? 'ready' : 'draft';
            }
          }
        }
        latest.stage = deriveStage(latest);
        latest.error = null;
        return saveWip(latest);
      });
      if (cur) {
        void publishJobEvent(songId, { type: 'cancelled', ...(jobId ? { jobId } : {}), wip: cur });
      }
      return reply.send({ ok: true, wip: cur });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(500).send({ error: err?.message || 'Cancel failed' });
    }
  });

  /**
   * POST /video/save
   * Explicitly promote approved audio-muxed preview MP4 from R2 `versions` to immutable R2 `songs`.
   */
  fastify.post('/save', async (request, reply) => {
    try {
      const parsed = songIdBody.safeParse(request.body);
      if (!parsed.success) return reply.code(400).send({ error: 'songId is required' });
      const { songId } = parsed.data;
      await readSong(request, songId);

      const result = await withJobLock(`video:assemble:${songId}`, async () => {
        const cur = await getWip(songId, { consistent: true });
        if (!cur) throw new Error('No active video project');
        const { video } = await commitPreviewToSong(cur);
        const saved = await mutateWip(songId, async (latest) => {
          const next = latest ?? cur;
          next.stage = 'saved';
          return saveWip(next);
        });
        return { video, wip: saved };
      });

      return reply.send(result);
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Failed to save video' });
    }
  });

  /**
   * DELETE /video/wip/:songId
   * Discard active WIP and clean up all R2 `versions` objects cleanly (including all Take history keys).
   */
  fastify.delete<{ Params: { songId: string } }>('/wip/:songId', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);
      await abortSongJobs(songId);
      void cancelVideoJobs({ songId });
      const existing = await getWip(songId, { consistent: true });
      await deleteWip(songId);
      await cleanupWipObjects(existing);
      return reply.send({ ok: true, wip: createIdleWip(songId, '720p') });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(500).send({ error: err?.message || 'Failed to discard project' });
    }
  });

  /**
   * GET /video/media/*
   * Immediate L1/L2 in-flight media serving for freshly staged WIP clips, frames, assets, and previews
   * with HTTP 206 Range support and 302 redirect to permanent R2 once background upload completes.
   */
  fastify.get('/media/*', async (request, reply) => {
    const rawKey = ((request.params as Record<string, string>)['*'] || '').replace(/^\/+/, '');
    let key: string;
    try {
      key = decodeURIComponent(rawKey);
    } catch {
      return reply.status(400).send({ error: 'Invalid video media identifier' });
    }
    if (
      !/^videos\/wip\/[A-Za-z0-9._/-]+\.(?:mp4|jpe?g|png|webp)$/i.test(key) ||
      key.split('/').some((part) => !part || part === '.' || part === '..')
    ) {
      return reply.status(400).send({ error: 'Invalid video media identifier' });
    }
    const ext = key.split('.').pop()?.toLowerCase();
    const defaultCt = ext === 'mp4' ? 'video/mp4' : ext === 'png' ? 'image/png' : ext === 'webp' ? 'image/webp' : 'image/jpeg';
    const destination = getR2Url('versions', key);
    return serveMedia(request, reply, destination, defaultCt);
  });

  /**
   * DELETE /video/:songId
   * Remove persisted `songs.video`.
   */
  fastify.delete<{ Params: { songId: string } }>('/:songId', async (request, reply) => {
    try {
      const { songId } = request.params;
      await readSong(request, songId);
      await removeSavedVideo(songId);
      return reply.send({ ok: true });
    } catch (err: any) {
      if (err instanceof RequestError) return reply.code(err.statusCode).send({ error: err.message });
      return reply.code(400).send({ error: err?.message || 'Failed to remove saved video' });
    }
  });
};
