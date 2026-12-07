import { randomInt, randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expandManualCaption } from '../caption.js';
import { evaluateClip, evaluateGateA } from '../critic.js';
import { generateFrame, selectKleinRefs, type Reference } from '../frames.js';
import { CancelledError, isAbortError, withAbort } from '../jobs.js';
import { downloadClipToDisk, readAssetBuffer, runProcess, sha16 } from '../media.js';
import { framesForDuration, resolveShotGuides } from '../rhythm.js';
import { loadSongStems } from '../song.js';
import { FPS, type Asset, type BBox, type Edit, type Quality, type Review, type Shot } from '../types.js';
import { callVideoWorker, qualityToTier } from '../worker.js';
import { readOrWarmAudioWav, resolveShotStemKey, sliceShotAudioB64 } from './audio.js';
import { buildShotPrompt, LIP_SYNC_LEAD_SEC, resolveStartStrength } from './prompt.js';
import { finalizeClipTake, type Result } from './render.js';

/**
 * Extract the real visible frame from an existing rendered clip at `atSec` in-memory.
 */
async function extractClipFrameBuffer(
  clipUrl: string,
  clipKey: string | null | undefined,
  atSec: number,
  signal?: AbortSignal
): Promise<Buffer | null> {
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-eframe-'));
  const inPath = join(dir, 'clip.mp4');
  const outPath = join(dir, 'frame.jpg');
  try {
    await downloadClipToDisk(clipUrl, clipKey, inPath, signal);
    await runProcess(
      'ffmpeg',
      [
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-ss',
        Math.max(0, atSec).toFixed(3),
        '-i',
        inPath,
        '-frames:v',
        '1',
        '-q:v',
        '2',
        outPath,
      ],
      25_000,
      signal
    );
    const jpg = await readFile(outPath);
    return jpg.length >= 512 ? jpg : null;
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) throw new CancelledError('Render cancelled');
    return null;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

/**
 * Reference-locked surgical single-shot video edit via FLUX 3 Image Klein + LTX-2.5.
 */
export async function editShotClip(opts: {
  songId: string;
  shot: Shot;
  instruction: string;
  quality: Quality;
  bibleLook?: string;
  assets?: Asset[];
  editKind?: Edit;
  bboxes?: BBox[];
  startTime?: number;
  endTime?: number;
  maskUrl?: string;
  maskB64?: string;
  songAudioUrl?: string | null;
  vocalStemUrl?: string | null;
  stems?: Record<string, string> | null;
  endImageUrl?: string | null;
  bpm?: number;
  referenceUrls?: string[];
  signal?: AbortSignal;
  onReviewReady?: (shot: Shot, takeId: string, review: Review) => Promise<void> | void;
}): Promise<Result> {
  const {
    songId,
    shot,
    instruction,
    quality,
    bibleLook = '',
    assets = [],
    editKind = 'restyle',
    bboxes,
    startTime,
    endTime,
    maskUrl,
    maskB64,
    songAudioUrl,
    vocalStemUrl,
    stems,
    endImageUrl,
    bpm,
    referenceUrls,
    signal,
    onReviewReady,
  } = opts;
  if (signal?.aborted) throw new CancelledError('Render cancelled');
  if (!shot.clipUrl && editKind !== 'restyle') {
    throw new Error('This shot must be rendered before editing');
  }

  const tier = qualityToTier(quality);
  const numFrames = framesForDuration(shot.renderSec);
  const clipDurationSec = numFrames / FPS;
  const slotDur = Math.max(0.4, shot.endSec - shot.startSec);
  const leadInSec = shot.lipSync && clipDurationSec - slotDur >= 0.45 ? LIP_SYNC_LEAD_SEC : 0;

  const editGuides = shot.mode !== 'text' ? resolveShotGuides(shot, assets) : [];
  let cleanInstr = instruction.trim();
  while (cleanInstr.endsWith('.')) cleanInstr = cleanInstr.slice(0, -1).trim();
  const editPrompt = buildShotPrompt(
    { ...shot, prompt: cleanInstr || shot.prompt },
    '',
    {
      clipDurationSec,
      leadInSec,
      bpm,
      attachedAssets: editGuides.map((g) => g.asset),
      useMsrSlots: editKind === 'restyle' && editGuides.length > 0,
    }
  ).slice(0, 2600);

  const audioPrepTask = (async () => {
    const stemsWav = new Map<string, Buffer>();
    let masterWav: Buffer | null = null;
    const dbStems = await loadSongStems(songId);
    const stemUrls: Record<string, string> = { ...dbStems, ...(stems ?? {}) };
    if (vocalStemUrl && !stemUrls.vocals) stemUrls.vocals = vocalStemUrl;

    const { key: stemKey, silent } = resolveShotStemKey(shot, (k) => Boolean(stemUrls[k]));
    const chosenUrl = silent ? null : ((stemKey ? stemUrls[stemKey] : null) || songAudioUrl || null);

    if (chosenUrl) {
      const decoded = await readOrWarmAudioWav(chosenUrl, signal);
      if (decoded) {
        if (stemKey && stemUrls[stemKey] === chosenUrl) stemsWav.set(stemKey, decoded);
        else masterWav = decoded;
      }
    }

    const sliceStart = Math.max(0, shot.startSec - leadInSec);
    const { wav: resolvedWav, audioB64 } = await sliceShotAudioB64({
      shot,
      stemsWav,
      masterWav,
      startSec: sliceStart,
      endSec: sliceStart + clipDurationSec + 0.25,
      signal,
    });
    return { resolvedWav, masterWav, audioB64 };
  })();
  audioPrepTask.catch(() => {});

  let rendered: { mp4: Buffer; seed?: number };
  let resolvedWav: Buffer | null = null;
  let masterWav: Buffer | null = null;

  if (editKind === 'restyle') {
    const clipFrameBuf = shot.clipUrl
      ? await extractClipFrameBuffer(shot.clipUrl, shot.clipKey, shot.trimInSec ?? 0, signal)
      : null;

    const baseRef: Reference | null = clipFrameBuf
      ? { id: 'base-frame', buffer: clipFrameBuf, mimeType: 'image/jpeg', label: 'Current rendered shot frame to edit' }
      : shot.startFrame?.url
        ? { id: 'base-frame', url: shot.startFrame.url, label: 'Current shot frame to edit' }
        : null;

    const donorRefs: Reference[] =
      shot.mode === 'text'
        ? []
        : assets
            .filter((x) => shot.assetIds.includes(x.id))
            .map((a) => ({ id: a.id, url: a.url, label: a.label, role: a.role, description: a.prompt }));
    const isEdit = Boolean(baseRef);
    const cappedRefs = selectKleinRefs(baseRef ? [baseRef, ...donorRefs] : donorRefs, { pinFirst: isEdit });

    const baseImageForRewrite = clipFrameBuf
      ? { buffer: clipFrameBuf, mimeType: 'image/jpeg' }
      : shot.startFrame?.url
        ? { url: shot.startFrame.url }
        : undefined;
    const expanded = await expandManualCaption({
      instruction: cleanInstr || instruction,
      mode: isEdit ? 'edit' : 'compose',
      baseImage: baseImageForRewrite,
      references: isEdit ? cappedRefs.slice(1) : cappedRefs,
      bibleLook,
      existingPrompt: shot.startFramePrompt || shot.prompt,
      lipSync: shot.lipSync,
      signal,
    });

    const effectiveBboxes = bboxes && bboxes.length > 0 ? bboxes : expanded.bboxes;
    const updatedFrame = await generateFrame({
      songId,
      prompt: expanded.prompt,
      references: cappedRefs,
      imageSize: '1K',
      folder: 'frames',
      mode: isEdit ? 'edit' : 'compose',
      pinFirst: isEdit,
      bboxes: effectiveBboxes,
      signal,
    });
    updatedFrame.assetIds = shot.mode === 'text' ? [] : [...shot.assetIds].sort();
    updatedFrame.promptHash = sha16(cleanInstr || instruction);
    shot.startFrame = updatedFrame;

    const effectiveEndUrl = shot.endFrame?.url || endImageUrl || null;
    const [audioPrep, frameBuf, endBuf, loadedGuides] = await Promise.all([
      audioPrepTask,
      readAssetBuffer(updatedFrame.url),
      effectiveEndUrl ? readAssetBuffer(effectiveEndUrl) : Promise.resolve(null),
      Promise.all(
        editGuides.map(async (g) => {
          const buf = await readAssetBuffer(g.asset.url);
          return {
            image_b64: buf.buffer.toString('base64'),
            role: g.asset.role,
            strength: g.strength,
          };
        })
      ),
    ]);
    resolvedWav = audioPrep.resolvedWav;
    masterWav = audioPrep.masterWav;

    const body: Record<string, unknown> = {
      request_id: `${songId}:edit:${shot.id}-${randomUUID().slice(0, 6)}`,
      job_id: songId,
      song_id: songId,
      prompt: editPrompt,
      tier,
      num_frames: numFrames,
      fps: FPS,
      seed: randomInt(1, 2_147_483_647),
      lip_sync: Boolean(shot.lipSync),
      start_image_b64: frameBuf.buffer.toString('base64'),
      start_strength: resolveStartStrength(shot),
      use_generated_keyframes: quality === '1080p',
    };

    if (loadedGuides.length > 0) body.ref_guides = loadedGuides;
    if (endBuf) {
      const exactCutFrameIdx = Math.max(10, Math.min(numFrames, Math.round((leadInSec + slotDur) * FPS)));
      body.end_image_b64 = endBuf.buffer.toString('base64');
      body.end_frame_idx = Math.max(1, exactCutFrameIdx - 1);
      body.end_strength = 0.75;
    }
    if (audioPrep.audioB64) {
      body.audio_b64 = audioPrep.audioB64;
      body.audio_start_sec = 0;
    }
    rendered = await callVideoWorker('/generate', body, signal);
  } else {
    const audioPrep = await audioPrepTask;
    resolvedWav = audioPrep.resolvedWav;
    masterWav = audioPrep.masterWav;
    const body: Record<string, unknown> = {
      edit_kind: editKind,
      video_url: shot.clipUrl,
      prompt: editPrompt,
      tier,
      seed: randomInt(1, 2_147_483_647),
      regenerate_audio: false,
    };
    if (typeof startTime === 'number' && Number.isFinite(startTime)) body.start_time = startTime;
    if (typeof endTime === 'number' && Number.isFinite(endTime)) body.end_time = endTime;
    if (maskUrl) body.mask_url = maskUrl;
    if (maskB64) body.mask_b64 = maskB64;
    if (audioPrep.audioB64) body.audio_b64 = audioPrep.audioB64;
    rendered = await callVideoWorker('/edit', body, signal);
  }

  if (signal?.aborted) throw new CancelledError('Render cancelled');
  const evalShot: Shot = { ...shot, chainedFromPrev: false };
  const gateA = await withAbort(
    evaluateGateA({
      mp4Buffer: rendered.mp4,
      shot: evalShot,
      quality,
      songAudioUrl,
      masterWavBuffer: resolvedWav ?? masterWav,
      leadInSec,
      signal,
    }),
    signal
  );

  const result = await finalizeClipTake({
    songId,
    shotId: shot.id,
    keyTag: `e${shot.editTurns + 1}`,
    mp4: rendered.mp4,
    quality,
    seed: rendered.seed,
    chained: false,
    review: gateA.review,
    gateA,
  });

  if (quality !== '544p' && gateA.review.passed && onReviewReady) {
    void evaluateClip({
      mp4Buffer: rendered.mp4,
      shot: evalShot,
      quality,
      songAudioUrl,
      masterWavBuffer: resolvedWav ?? masterWav,
      referenceUrls,
      leadInSec,
      precomputedGateA: gateA,
    })
      .then((fullReview) => onReviewReady(shot, result.take.id, fullReview))
      .catch(() => {});
  }

  return result;
}
