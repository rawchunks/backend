import { randomInt, randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { stageToR2 } from '../../../storage/r2.js';
import { evaluateClip, evaluateGateA, type Gate } from '../critic.js';
import { CancelledError, isAbortError, withAbort } from '../jobs.js';
import { downloadClipToDisk, probeVideoStream, readAssetBuffer, runMedia, runPool } from '../media.js';
import { framesForDuration, resolveShotGuides } from '../rhythm.js';
import { setTakeThumbs } from '../state.js';
import { FPS, type Asset, type Frame, type Quality, type Review, type Shot, type Take } from '../types.js';
import {
  callVideoWorker,
  INITIAL_CONCURRENCY,
  MAX_BURST_WORKERS,
  qualityToTier,
  resolutionRank,
  setVideoDemand,
} from '../worker.js';
import { resolveShotAudioWav, sliceShotAudioB64 } from './audio.js';
import {
  buildShotPrompt,
  CARRY_FRAMES,
  isStartFrameStaleForRefs,
  LIP_SYNC_LEAD_SEC,
  resolveStartStrength,
  syncStaleStartFrameIfNeeded,
} from './prompt.js';

export function shouldEscalateShotRetry(review: Review): boolean {
  if (review.frozen || review.durationSec < 1.5) return true;
  if (review.gateBStatus === 'error') return false;
  if (!review.passed) return true;
  if (typeof review.anatomyIntact === 'number' && review.anatomyIntact < 0.55) return true;
  if (typeof review.physicsPlausible === 'number' && review.physicsPlausible < 0.55) return true;
  if (typeof review.matchesReferences === 'number' && review.matchesReferences < 0.5) return true;
  return false;
}

/** Strict hard-defect gate for automatic post-wave batch repair (prevents subjective Vision Critic retry storms). */
export function shouldEscalateBatchRepair(review: Review): boolean {
  if (review.frozen || review.durationSec < 1.5) return true;
  if (review.gateBStatus === 'error') return false;
  if (typeof review.anatomyIntact === 'number' && review.anatomyIntact < 0.35) return true;
  if (typeof review.physicsPlausible === 'number' && review.physicsPlausible < 0.35) return true;
  if (!review.passed && reviewQualityScore(review) < 0.4) return true;
  return false;
}

export function reviewQualityScore(review: Review): number {
  if (typeof review.score === 'number' && Number.isFinite(review.score)) {
    return review.score;
  }
  if (review.frozen || review.durationSec < 1.5) return 0.05;
  const parts = [
    review.hasMotion,
    review.followsDirection,
    review.artifactFree,
    review.anatomyIntact,
    review.physicsPlausible,
    review.energyFit,
    review.matchesReferences,
    review.lipSyncScore,
  ].filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  if (parts.length > 0) {
    return parts.reduce((sum, v) => sum + v, 0) / parts.length;
  }
  return review.passed ? 0.85 : 0.2;
}

/**
 * Extract the exact trailing `carryFrames` (17f = 0.71s) ending at `prevShot`'s cut point
 * as a clean CRF-12 MP4 for single-shot Redo velocity continuity.
 */
export async function extractCarryVideoB64(
  prevShot: Shot,
  carryFrames = CARRY_FRAMES,
  signal?: AbortSignal
): Promise<string | null> {
  if (!prevShot.clipUrl) return null;
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-carry-'));
  const inPath = join(dir, 'prev.mp4');
  const outPath = join(dir, 'carry.mp4');
  try {
    await downloadClipToDisk(prevShot.clipUrl, prevShot.clipKey, inPath, signal);
    const probe = await probeVideoStream(inPath, signal);
    const prevSlotDur = Math.max(0.4, prevShot.endSec - prevShot.startSec);
    const trimIn = prevShot.chainedFromPrev ? 0 : Math.max(0, prevShot.trimInSec ?? prevShot.qa?.alignedTrimSec ?? 0);
    const cutSec = Math.min(probe.durationSec, trimIn + prevSlotDur);
    const carryDur = carryFrames / FPS;
    const startSec = Math.max(0, cutSec - carryDur);

    await runMedia(
      [
        'carry',
        inPath,
        '--start',
        startSec.toFixed(4),
        '--frames',
        String(carryFrames),
        '--fps',
        String(FPS),
        '--out',
        outPath,
      ],
      30_000,
      signal
    );
    const buf = await readFile(outPath);
    return buf.length > 512 ? buf.toString('base64') : null;
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError('Render cancelled');
    return null;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

export interface Options {
  songId: string;
  jobId?: string;
  shot: Shot;
  quality: Quality;
  style?: string;
  hqDev?: boolean;
  maxAttempts?: number;
  asyncCritic?: boolean;
  bibleLook: string;
  assets: Asset[];
  getAssets?: () => Asset[];
  readAsset?: (url: string) => Promise<{ buffer: Buffer; mimeType: string }>;
  songAudioUrl?: string | null;
  vocalStemUrl?: string | null;
  masterWavBuffer?: Buffer | null;
  masterWavPromise?: Promise<Buffer | null>;
  precomputedAudioB64?: string | null;
  stemsWavMap?: Map<string, Buffer>;
  promptEmbedsB64?: string | null;
  carryVideoB64?: string | null;
  endImageUrl?: string | null;
  bpm?: number;
  signal?: AbortSignal;
  onRateLimit?: () => void;
  onVideoReady?: () => void;
  onFrameSynced?: (shot: Shot, frame: Frame) => Promise<void> | void;
  onRepairTake?: (shot: Shot, review: Review) => Promise<boolean>;
  onReviewReady?: (shot: Shot, takeId: string, review: Review) => Promise<void> | void;
  onGateBPromise?: (promise: Promise<void>) => void;
}

export interface Result {
  clipUrl: string;
  clipKey: string;
  seed?: number;
  trimInSec?: number;
  syncOffsetMs?: number;
  chainedFromPrev?: boolean;
  review: Review;
  take: Take;
}

/**
 * Shared R2 clip staging + Take construction helper used by `renderShot`, `editShotClip`, and `renderBatch`.
 */
export async function finalizeClipTake(opts: {
  songId: string;
  shotId: string;
  keyTag?: string;
  mp4: Buffer;
  quality: Quality;
  seed?: number;
  chained: boolean;
  review: Review;
  gateA?: Gate;
}): Promise<Result> {
  const takeId = `take-${randomUUID().slice(0, 8)}`;
  const suffix = opts.keyTag ? `${opts.keyTag}-${takeId.slice(-8)}` : takeId.slice(-8);
  const clipKey = `videos/wip/${opts.songId}/shots/${opts.shotId}-${suffix}.mp4`;
  const clipUrl = await stageToR2('versions', clipKey, opts.mp4, 'video/mp4', { cacheControl: 'public, max-age=86400' });

  const trimInSec = opts.chained ? 0 : opts.review.alignedTrimSec;
  const syncOffsetMs = opts.chained ? 0 : opts.review.syncOffsetMs;
  const take: Take = {
    id: takeId,
    url: clipUrl,
    key: clipKey,
    resolution: opts.quality,
    seed: opts.seed,
    trimInSec,
    syncOffsetMs,
    motionPeakSec: opts.review.motionPeakSec,
    durationSec: opts.review.durationSec,
    meanLuma: opts.gateA?.meanLuma,
    qa: opts.review,
    createdAt: Date.now(),
  };

  if (opts.gateA?.startThumbB64 || opts.gateA?.midThumbB64) {
    void setTakeThumbs(opts.songId, takeId, {
      startThumbB64: opts.gateA.startThumbB64,
      midThumbB64: opts.gateA.midThumbB64,
    });
  }

  return {
    clipUrl,
    clipKey,
    seed: opts.seed,
    trimInSec,
    syncOffsetMs,
    chainedFromPrev: opts.chained,
    review: opts.review,
    take,
  };
}

/**
 * Render ONE isolated shot on self-hosted LTX-2.5 Blackwell GKE worker.
 */
export async function renderShot(opts: Options): Promise<Result> {
  const {
    songId,
    shot,
    quality,
    style,
    asyncCritic = false,
    bibleLook,
    songAudioUrl,
    masterWavBuffer = null,
    masterWavPromise,
    precomputedAudioB64,
    stemsWavMap = new Map<string, Buffer>(),
    promptEmbedsB64,
    carryVideoB64,
    endImageUrl,
    bpm,
    signal,
    onRateLimit,
    onVideoReady,
    onFrameSynced,
    onRepairTake,
    onReviewReady,
  } = opts;
  const loadAsset = opts.readAsset ?? readAssetBuffer;
  const maxAttempts = opts.maxAttempts ?? (quality === '544p' ? 1 : 2);
  const tier = qualityToTier(quality);

  if (isStartFrameStaleForRefs(shot)) {
    const initialAssets = opts.getAssets ? opts.getAssets() : opts.assets;
    await syncStaleStartFrameIfNeeded({
      songId,
      shot,
      bibleLook,
      assets: initialAssets,
      signal,
      onFrameSynced,
    });
  }

  let bestResult: {
    mp4: Buffer;
    seed?: number;
    review: Review;
    score: number;
    chained: boolean;
    evalShot: Shot;
    audioSourceWav: Buffer | null;
    refUrlsForQa: string[];
    leadInSec: number;
    gateA?: Gate;
  } | null = null;

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    if (signal?.aborted) {
      throw new CancelledError('Render cancelled');
    }

    const currentAssets = opts.getAssets ? opts.getAssets() : opts.assets;
    const guides = shot.mode !== 'text' ? resolveShotGuides(shot, currentAssets) : [];
    const attachedAssets = guides.map((g) => g.asset);
    const refUrlsForQa = [
      ...(shot.startFrame?.url ? [shot.startFrame.url] : []),
      ...guides.map((g) => g.asset.url),
    ].slice(0, 4);

    const hasStartFrame = shot.mode !== 'text' && Boolean(shot.startFrame?.url);
    const isCarried = !hasStartFrame && Boolean(carryVideoB64);
    const numFrames = framesForDuration(shot.renderSec);
    const clipDurationSec = numFrames / FPS;
    const slotDur = Math.max(0.4, shot.endSec - shot.startSec);
    const leadInSec = !isCarried && shot.lipSync && clipDurationSec - slotDur >= 0.45 ? LIP_SYNC_LEAD_SEC : 0;
    const exactCutFrameIdx = Math.max(10, Math.min(numFrames, Math.round((leadInSec + slotDur) * FPS)));
    const seed = randomInt(1, 2_147_483_647);

    const compiledPrompt = buildShotPrompt(shot, bibleLook, {
      clipDurationSec,
      leadInSec,
      bpm,
      attachedAssets,
      useMsrSlots: attachedAssets.length > 0,
    });
    const requestId = `${songId}:${opts.jobId || 'shot'}:${shot.id}:a${attempt}-${randomUUID().slice(0, 6)}`;
    const body: Record<string, unknown> = {
      request_id: requestId,
      job_id: opts.jobId ? `${songId}:${opts.jobId}` : songId,
      song_id: songId,
      prompt: compiledPrompt.length > 2600 ? compiledPrompt.slice(0, 2600).trimEnd() : compiledPrompt,
      ...(promptEmbedsB64 && attempt === 0
        ? promptEmbedsB64.startsWith('emb-')
          ? { prompt_embed_id: promptEmbedsB64 }
          : { prompt_embeds_b64: promptEmbedsB64 }
        : {}),
      tier,
      num_frames: numFrames,
      fps: FPS,
      seed,
      lip_sync: Boolean(shot.lipSync),
      hq_dev: Boolean(opts.hqDev),
      use_generated_keyframes: quality === '1080p' && !isCarried,
    };

    const effectiveEndUrl = shot.mode !== 'text' ? (shot.endFrame?.url || endImageUrl || null) : null;
    const carrySec = isCarried ? CARRY_FRAMES / FPS : 0;
    const sliceStart = Math.max(0, shot.startSec - (isCarried ? carrySec : leadInSec));
    const sliceEnd = sliceStart + carrySec + clipDurationSec + 0.25;

    const [startBuf, endBuf, loadedGuides, audioSlice] = await Promise.all([
      hasStartFrame && shot.startFrame?.url ? loadAsset(shot.startFrame.url) : Promise.resolve(null),
      effectiveEndUrl ? loadAsset(effectiveEndUrl) : Promise.resolve(null),
      Promise.all(
        guides.map(async (g) => {
          const buf = await loadAsset(g.asset.url);
          return {
            image_b64: buf.buffer.toString('base64'),
            role: g.asset.role,
            strength: g.strength,
          };
        })
      ),
      precomputedAudioB64 !== undefined && attempt === 0
        ? Promise.resolve({
            wav: resolveShotAudioWav(shot, stemsWavMap, masterWavBuffer).wav,
            audioB64: precomputedAudioB64 ?? undefined,
          })
        : sliceShotAudioB64({
            shot,
            stemsWav: stemsWavMap,
            masterWav: masterWavBuffer,
            startSec: sliceStart,
            endSec: sliceEnd,
            signal,
          }),
    ]);

    if (loadedGuides.length > 0) body.ref_guides = loadedGuides;
    if (startBuf) {
      body.start_image_b64 = startBuf.buffer.toString('base64');
      body.start_strength = resolveStartStrength(shot);
    } else if (isCarried) {
      body.carry_video_b64 = carryVideoB64;
      body.carry_frames = CARRY_FRAMES;
    }
    if (endBuf) {
      body.end_image_b64 = endBuf.buffer.toString('base64');
      body.end_frame_idx = Math.max(1, exactCutFrameIdx - 1);
      body.end_strength = 0.75;
    }
    if (audioSlice.audioB64) {
      body.audio_b64 = audioSlice.audioB64;
      body.audio_start_sec = 0;
    }

    const rendered = await callVideoWorker('/generate', body, signal, onRateLimit);
    if (signal?.aborted) throw new CancelledError('Render cancelled');

    if (attempt + 1 >= maxAttempts) {
      onVideoReady?.();
    }

    const resolvedMasterWav = audioSlice.wav ?? masterWavBuffer ?? (masterWavPromise ? await masterWavPromise.catch(() => null) : null);
    const evalShot: Shot = isCarried ? { ...shot, chainedFromPrev: true } : shot;
    const gateA = await withAbort(
      evaluateGateA({
        mp4Buffer: rendered.mp4,
        shot: evalShot,
        quality,
        songAudioUrl,
        masterWavBuffer: resolvedMasterWav,
        leadInSec: isCarried ? 0 : leadInSec,
        includeGateB: quality !== '544p',
        signal,
      }),
      signal
    );

    if (asyncCritic) {
      const score = reviewQualityScore(gateA.review);
      if (!bestResult || score >= bestResult.score) {
        bestResult = {
          mp4: rendered.mp4,
          seed: rendered.seed ?? seed,
          review: gateA.review,
          score,
          chained: isCarried,
          evalShot,
          audioSourceWav: resolvedMasterWav,
          refUrlsForQa,
          leadInSec: isCarried ? 0 : leadInSec,
          gateA,
        };
      }
      if (gateA.review.passed || attempt + 1 >= maxAttempts) {
        onVideoReady?.();
        break;
      }
      continue;
    }

    const review = await withAbort(
      evaluateClip({
        mp4Buffer: rendered.mp4,
        shot: evalShot,
        quality,
        style,
        bibleLook,
        songAudioUrl,
        masterWavBuffer: resolvedMasterWav,
        referenceUrls: refUrlsForQa,
        leadInSec: isCarried ? 0 : leadInSec,
        precomputedGateA: gateA,
        signal,
      }),
      signal
    );

    const score = reviewQualityScore(review);
    if (!bestResult || score >= bestResult.score) {
      bestResult = {
        mp4: rendered.mp4,
        seed: rendered.seed ?? seed,
        review,
        score,
        chained: isCarried,
        evalShot,
        audioSourceWav: resolvedMasterWav,
        refUrlsForQa,
        leadInSec: isCarried ? 0 : leadInSec,
        gateA,
      };
    }

    const needsBestOfTwo = attempt + 1 < maxAttempts && shouldEscalateShotRetry(review);
    if (!needsBestOfTwo) {
      onVideoReady?.();
      break;
    }

    if (!review.passed && onRepairTake) {
      await onRepairTake(shot, review).catch(() => false);
    }
  }

  if (signal?.aborted) throw new CancelledError('Render cancelled');
  if (!bestResult) throw new Error('Shot render produced no output');

  const result = await finalizeClipTake({
    songId,
    shotId: shot.id,
    mp4: bestResult.mp4,
    quality,
    seed: bestResult.seed,
    chained: bestResult.chained,
    review: bestResult.review,
    gateA: bestResult.gateA,
  });

  if (asyncCritic && quality !== '544p' && bestResult.review.passed && onReviewReady) {
    const captured = bestResult;
    const gateB = evaluateClip({
      mp4Buffer: captured.mp4,
      shot: captured.evalShot,
      quality,
      style,
      bibleLook,
      songAudioUrl,
      masterWavBuffer: captured.audioSourceWav ?? masterWavBuffer,
      referenceUrls: captured.refUrlsForQa,
      leadInSec: captured.leadInSec,
      precomputedGateA: captured.gateA,
    })
      .then((fullReview) => onReviewReady(shot, result.take.id, fullReview))
      .catch(() => {});
    opts.onGateBPromise?.(gateB);
  }

  return result;
}

/**
 * Non-destructive real pixel-space neural super-resolution pass for ONE clip (`1080p` or `4k`).
 */
export async function upscaleShotClip(opts: {
  songId: string;
  shot: Shot;
  target: '1080p' | '4k';
  signal?: AbortSignal;
}): Promise<{ mp4: Buffer }> {
  const { songId, shot, target, signal } = opts;
  if (!shot.clipUrl) {
    throw new Error('Shot has no rendered clip to upscale');
  }

  const res = await callVideoWorker(
    '/upscale',
    {
      song_id: songId,
      video_url: shot.clipUrl,
      target,
      seed: shot.seed ?? randomInt(1, 2_147_483_647),
    },
    signal
  );

  return { mp4: res.mp4 };
}

/**
 * Fleet-parallel non-destructive Master Super-Resolution across winning rendered clips for assembly.
 */
export async function upscaleBatch(opts: {
  songId: string;
  shots: Shot[];
  target: '1080p' | '4k';
  signal?: AbortSignal;
  onShotDone?: (shot: Shot, doneCount: number, totalCount: number) => Promise<void> | void;
}): Promise<{ clips: Map<string, Buffer>; upscaled: number; total: number }> {
  const targets = opts.shots.filter((s) => Boolean(s.clipUrl) && resolutionRank(s.resolution) < resolutionRank(opts.target));
  const clips = new Map<string, Buffer>();
  if (targets.length === 0) return { clips, upscaled: 0, total: 0 };

  await setVideoDemand(`up-${opts.songId}`, Math.min(MAX_BURST_WORKERS, Math.max(0, targets.length - 1)), 420);

  let upscaled = 0;
  try {
    await runPool(
      targets,
      Math.min(INITIAL_CONCURRENCY, targets.length),
      async (shot) => {
        if (opts.signal?.aborted) throw new CancelledError('Upscale cancelled');
        const res = await upscaleShotClip({
          songId: opts.songId,
          shot,
          target: opts.target,
          signal: opts.signal,
        });
        clips.set(shot.id, res.mp4);
        upscaled += 1;
        await opts.onShotDone?.(shot, upscaled, targets.length);
      },
      opts.signal
    );

    return { clips, upscaled, total: targets.length };
  } finally {
    await setVideoDemand(`up-${opts.songId}`, 0);
  }
}
