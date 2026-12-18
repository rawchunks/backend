import { randomInt, randomUUID } from 'node:crypto';
import { evaluateClip, evaluateGateA } from '../critic.js';
import { formatUserError } from '../errors.js';
import { CancelledError, createJobSignal, isAbortError, withAbort } from '../jobs.js';
import { readAssetBuffer, runPool, sha16 } from '../media.js';
import { framesForDuration, partitionParallelChunks, resolveShotGuides, splitGroupsForGpus } from '../rhythm.js';
import { loadSongStems } from '../song.js';
import { getCachedPromptEmbeds, mergeCachedPromptEmbeds } from '../state.js';
import { FPS, type Asset, type Frame, type Quality, type Review, type Section, type Shot } from '../types.js';
import {
  callVideoStanza,
  encodePromptsBatch,
  INITIAL_CONCURRENCY,
  MAX_BURST_WORKERS,
  qualityToTier,
  setVideoDemand,
} from '../worker.js';
import { readOrWarmAudioWav, resolveShotStemKey, sliceColdAudioUrlB64, sliceShotAudioB64 } from './audio.js';
import {
  CARRY_FRAMES,
  compileShotPrompt,
  isStartFrameStaleForRefs,
  LIP_SYNC_LEAD_SEC,
  resolveStartStrength,
  syncStaleStartFrameIfNeeded,
} from './prompt.js';
import {
  extractCarryVideoB64,
  finalizeClipTake,
  renderShot,
  reviewQualityScore,
  shouldEscalateBatchRepair,
  type Result,
} from './render.js';

interface Group {
  id: string;
  sectionId: string;
  shots: Shot[];
}

interface Repair {
  shot: Shot;
  prevInGroup: Shot | null;
  isCarried: boolean;
  prevScore: number;
  prevReview: Review;
}

/**
 * Stanza-Parallel + Intra-Stanza 17f In-VRAM Velocity-Carry Renderer.
 */
export async function renderBatch(opts: {
  songId: string;
  jobId?: string;
  shots: Shot[];
  planSections?: Section[];
  quality: Quality;
  style?: string;
  bibleLook: string;
  assets: Asset[];
  getAssets?: () => Asset[];
  songAudioUrl?: string | null;
  vocalStemUrl?: string | null;
  stems?: Record<string, string> | null;
  bpm?: number;
  signal?: AbortSignal;
  onShotStart?: (shot: Shot) => Promise<void> | void;
  onShotDone?: (shot: Shot, result: Result) => Promise<void> | void;
  onShotError?: (shot: Shot, message: string) => Promise<void> | void;
  onFrameSynced?: (shot: Shot, frame: Frame) => Promise<void> | void;
  onRepairTake?: (shot: Shot, review: Review) => Promise<boolean>;
  onReviewReady?: (shot: Shot, takeId: string, review: Review) => Promise<void> | void;
}): Promise<{ completed: number; failed: number; cancelled: boolean }> {
  const opId = opts.jobId || `op-${randomUUID().slice(0, 8)}`;
  const ownedJob = opts.signal ? null : createJobSignal(opts.songId, opId);
  const signal = opts.signal ?? ownedJob!.signal;
  const getAssets = opts.getAssets ?? (() => opts.assets);

  const sectionOrder: string[] = [];
  const shotsBySection = new Map<string, Shot[]>();
  for (const sh of opts.shots) {
    let list = shotsBySection.get(sh.sectionId);
    if (!list) {
      list = [];
      shotsBySection.set(sh.sectionId, list);
      sectionOrder.push(sh.sectionId);
    }
    list.push(sh);
  }
  for (const list of shotsBySection.values()) {
    list.sort((a, b) => a.index - b.index);
  }

  const multiSection = sectionOrder.length >= 2;
  const rawGroups: Shot[][] = [];
  for (const secId of sectionOrder) {
    const list = shotsBySection.get(secId) ?? [];
    for (const chunkShots of partitionParallelChunks(list, { groupByStanza: multiSection, maxStanzaSize: 5 })) {
      rawGroups.push(chunkShots);
    }
  }
  const availableGpus = Math.min(INITIAL_CONCURRENCY, MAX_BURST_WORKERS + 1);
  const balancedGroups = splitGroupsForGpus(rawGroups, availableGpus);
  const subCountBySec = new Map<string, number>();
  const renderGroups: Group[] = balancedGroups.map((chunkShots) => {
    const secId = chunkShots[0].sectionId;
    const idx = (subCountBySec.get(secId) ?? 0) + 1;
    subCountBySec.set(secId, idx);
    return {
      id: idx > 1 ? `${secId}#${idx}` : secId,
      sectionId: secId,
      shots: chunkShots,
    };
  });

  const demandJobId = `render-${opts.songId}-${opId}`;
  const desiredBurst = Math.min(MAX_BURST_WORKERS, Math.max(0, renderGroups.length - 1));
  if (desiredBurst > 0) {
    void setVideoDemand(`warm-${opts.songId}`, 0);
    void setVideoDemand(demandJobId, desiredBurst, 420);
  }

  let masterWavBuffer: Buffer | null = null;
  const stemsWavMap = new Map<string, Buffer>();

  try {
    const planSections = opts.planSections ?? [];
    const sectionById = new Map<string, Section>();
    for (const sec of planSections) sectionById.set(sec.id, sec);

    const assetBufCache = new Map<string, Promise<{ buffer: Buffer; mimeType: string }>>();
    const readCachedAsset = (url: string): Promise<{ buffer: Buffer; mimeType: string }> => {
      const existing = assetBufCache.get(url);
      if (existing) return existing;
      const req = readAssetBuffer(url).catch((err) => {
        assetBufCache.delete(url);
        throw err;
      });
      assetBufCache.set(url, req);
      return req;
    };

    const allTargetShots = renderGroups.flatMap((rg) => rg.shots);
    const initAssets = getAssets();
    const promptByShotId = new Map<string, string>();
    const hashByShotId = new Map<string, string>();
    for (const sh of allTargetShots) {
      const compiled = compileShotPrompt(sh, opts.bibleLook, opts.bpm, initAssets);
      promptByShotId.set(sh.id, compiled);
      hashByShotId.set(sh.id, sha16(compiled));
    }

    const embedsByShotId = new Map<string, string>();
    const hasProvidedStems = Boolean(opts.stems && Object.keys(opts.stems).length > 0);
    let resolvedStems: Record<string, string> = { ...(opts.stems ?? {}) };
    if (opts.vocalStemUrl && !resolvedStems.vocals) resolvedStems.vocals = opts.vocalStemUrl;

    const stemsReadyPromise = hasProvidedStems
      ? Promise.resolve(resolvedStems)
      : (async () => {
          const dbStems = await loadSongStems(opts.songId);
          resolvedStems = { ...dbStems, ...resolvedStems };
          return resolvedStems;
        })();

    let masterWavPromise: Promise<Buffer | null> | null = null;
    const ensureMasterWav = (): Promise<Buffer | null> => {
      if (!opts.songAudioUrl) return Promise.resolve(null);
      if (!masterWavPromise) {
        masterWavPromise = readOrWarmAudioWav(opts.songAudioUrl, signal).then((buf) => {
          masterWavBuffer = buf;
          return buf;
        });
      }
      return masterWavPromise;
    };

    const stemWavPromises = new Map<string, Promise<Buffer | null>>();
    const ensureStemWav = (key: string): Promise<Buffer | null> => {
      const existing = stemWavPromises.get(key);
      if (existing) return existing;
      const req = stemsReadyPromise.then(async (stems) => {
        const url = stems[key];
        if (!url) return null;
        const buf = await readOrWarmAudioWav(url, signal);
        if (buf) stemsWavMap.set(key, buf);
        return buf;
      });
      stemWavPromises.set(key, req);
      return req;
    };

    const ensureShotsAudio = async (shots: Shot[]): Promise<void> => {
      const stems = await stemsReadyPromise;
      const tasks: Array<Promise<unknown>> = [];
      const seenStems = new Set<string>();
      let needsMaster = false;
      for (const sh of shots) {
        const { key, silent } = resolveShotStemKey(sh, (k) => Boolean(stems[k]));
        if (silent) continue;
        if (key && stems[key]) {
          if (!seenStems.has(key)) {
            seenStems.add(key);
            tasks.push(ensureStemWav(key));
          }
        } else {
          needsMaster = true;
        }
      }
      if (needsMaster && opts.songAudioUrl) {
        tasks.push(ensureMasterWav());
      }
      if (tasks.length > 0) await Promise.all(tasks);
    };

    const cachedEmbedsPromise =
      allTargetShots.length > 0 ? getCachedPromptEmbeds(opts.songId) : Promise.resolve<Record<string, string>>({});
    let fullEncodePromise: Promise<void> | null = null;
    const ensureShotsEmbeds = async (shots: Shot[]): Promise<void> => {
      if (shots.length === 0) return;
      const cached = await cachedEmbedsPromise;
      let hasMissing = false;
      for (const sh of shots) {
        const h = hashByShotId.get(sh.id)!;
        if (embedsByShotId.has(sh.id)) continue;
        if (cached[h]) {
          embedsByShotId.set(sh.id, cached[h]);
        } else {
          hasMissing = true;
        }
      }
      if (!hasMissing) return;
      if (!fullEncodePromise) {
        fullEncodePromise = (async () => {
          const missingHashes: string[] = [];
          const missingPrompts: string[] = [];
          const seenMissing = new Set<string>();
          for (const sh of allTargetShots) {
            const h = hashByShotId.get(sh.id)!;
            if (cached[h]) {
              embedsByShotId.set(sh.id, cached[h]);
            } else if (!seenMissing.has(h)) {
              seenMissing.add(h);
              missingHashes.push(h);
              missingPrompts.push(promptByShotId.get(sh.id) || sh.prompt);
            }
          }
          if (missingPrompts.length >= 2) {
            const encoded = await encodePromptsBatch(missingPrompts, signal);
            if (encoded && encoded.length === missingPrompts.length) {
              const patch: Record<string, string> = {};
              missingHashes.forEach((h, i) => {
                patch[h] = encoded[i];
              });
              for (const sh of allTargetShots) {
                const h = hashByShotId.get(sh.id)!;
                if (!embedsByShotId.has(sh.id) && patch[h]) {
                  embedsByShotId.set(sh.id, patch[h]);
                }
              }
              void mergeCachedPromptEmbeds(opts.songId, patch);
            }
          }
        })();
      }
      await fullEncodePromise;
    };

    const staleSyncPromises = new Map<string, Promise<unknown>>();
    const ensureShotsStaleSynced = async (shots: Shot[]): Promise<void> => {
      const stale = shots.filter((sh) => isStartFrameStaleForRefs(sh));
      if (stale.length === 0) return;
      await runPool(
        stale,
        4,
        async (sh) => {
          let p = staleSyncPromises.get(sh.id);
          if (!p) {
            const req = syncStaleStartFrameIfNeeded({
              songId: opts.songId,
              shot: sh,
              bibleLook: opts.bibleLook,
              assets: getAssets(),
              signal,
              onFrameSynced: opts.onFrameSynced,
            });
            staleSyncPromises.set(sh.id, req);
            p = req;
          }
          await p;
        },
        signal
      );
    };

    // Prioritize Stanza 1's audio + images immediately without blocking it on Stanzas 2..N.
    const prefetchGroupAssets = (shots: Shot[]): void => {
      const urls = new Set<string>();
      for (const sh of shots) {
        if (sh.mode === 'text') continue;
        if (sh.startFrame?.url && !isStartFrameStaleForRefs(sh)) urls.add(sh.startFrame.url);
        if (sh.endFrame?.url) urls.add(sh.endFrame.url);
        for (const g of resolveShotGuides(sh, initAssets)) urls.add(g.asset.url);
      }
      for (const u of urls) {
        void readCachedAsset(u).catch(() => {});
      }
    };
    const isSingleShotRequest = opts.shots.length === 1;
    const startRemainingBackgroundWarm = (): void => {
      for (let idx = 1; idx < renderGroups.length; idx++) {
        prefetchGroupAssets(renderGroups[idx].shots);
        void ensureShotsAudio(renderGroups[idx].shots).catch(() => {});
      }
      if (opts.songAudioUrl && opts.quality !== '544p') {
        void ensureMasterWav().catch(() => {});
      }
    };
    if (renderGroups.length > 0) {
      prefetchGroupAssets(renderGroups[0].shots);
      if (!isSingleShotRequest) {
        void ensureShotsAudio(renderGroups[0].shots).catch(() => {});
        void ensureShotsEmbeds(allTargetShots).catch(() => {});
      }
    }

    let completed = 0;
    let failed = 0;
    let cancelled = false;
    const tier = qualityToTier(opts.quality);
    const repairQueue: Repair[] = [];
    const pendingGateB: Array<Promise<void>> = [];
    const MAX_GATE_B_CONCURRENCY = 3;
    let gateBActive = 0;
    const gateBQueue: Array<() => void> = [];
    const runBoundedGateB = <T>(fn: () => Promise<T>): Promise<T> =>
      (async () => {
        if (gateBActive >= MAX_GATE_B_CONCURRENCY) {
          await new Promise<void>((resolve) => gateBQueue.push(resolve));
        }
        gateBActive += 1;
        try {
          return await fn();
        } finally {
          gateBActive = Math.max(0, gateBActive - 1);
          const next = gateBQueue.shift();
          if (next) next();
        }
      })();

    const runSingleShotIsolated = async (sh: Shot, sec: Section | undefined, onDispatched?: () => void) => {
      let dispatched = false;
      const markDispatched = () => {
        if (!dispatched) {
          dispatched = true;
          onDispatched?.();
        }
      };
      try {
        if (signal.aborted) {
          cancelled = true;
          return;
        }
        let precomputedAudioB64: string | null | undefined;
        let coldMasterWavPromise: Promise<Buffer | null> | undefined;
        let carryVideoB64: string | null = null;
        try {
          const hasStartFrame = sh.mode !== 'text' && Boolean(sh.startFrame?.url);
          const needsCarry = Boolean(sec && !hasStartFrame && sh.continuity === 'continue' && sh.mode !== 'text');
          const prevPos = needsCarry && sec ? sec.shots.findIndex((s) => s.id === sh.id) : -1;
          const prevShot = prevPos > 0 && sec && sec.shots[prevPos - 1].clipUrl ? sec.shots[prevPos - 1] : null;

          const audioTask = isSingleShotRequest
            ? (async () => {
                const stems = await stemsReadyPromise;
                const { key, silent, isVocal } = resolveShotStemKey(sh, (k) => Boolean(stems[k]));
                if (silent) {
                  precomputedAudioB64 = null;
                  return;
                }
                const chosenUrl = (key && stems[key] ? stems[key] : null) || opts.songAudioUrl || null;
                if (!chosenUrl) {
                  precomputedAudioB64 = null;
                  return;
                }
                const numFrames = framesForDuration(sh.renderSec);
                const clipDurationSec = numFrames / FPS;
                const slotDur = Math.max(0.4, sh.endSec - sh.startSec);
                const isCarried = Boolean(prevShot);
                const carrySec = isCarried ? CARRY_FRAMES / FPS : 0;
                const leadInSec = !isCarried && sh.lipSync && clipDurationSec - slotDur >= 0.45 ? LIP_SYNC_LEAD_SEC : 0;
                const sliceStart = Math.max(0, sh.startSec - (isCarried ? carrySec : leadInSec));
                const sliceEnd = sliceStart + carrySec + clipDurationSec + 0.25;
                const sliced = await sliceColdAudioUrlB64({
                  shot: sh,
                  url: chosenUrl,
                  isVocal,
                  startSec: sliceStart,
                  endSec: sliceEnd,
                  warmFullInBg: Boolean(sh.lipSync || opts.quality !== '544p'),
                  signal,
                });
                precomputedAudioB64 = sliced.audioB64 ?? null;
                if (sliced.fullWav) {
                  if (key && stems[key] === chosenUrl) stemsWavMap.set(key, sliced.fullWav);
                  else masterWavBuffer = sliced.fullWav;
                } else if (sliced.fullWavPromise) {
                  coldMasterWavPromise = sliced.fullWavPromise.then((buf) => {
                    if (buf) {
                      if (key && stems[key] === chosenUrl) stemsWavMap.set(key, buf);
                      else masterWavBuffer = buf;
                    }
                    return buf;
                  });
                }
              })()
            : ensureShotsAudio([sh]);

          const [, , , extractedCarry] = await Promise.all([
            audioTask,
            ensureShotsEmbeds([sh]),
            ensureShotsStaleSynced([sh]),
            prevShot ? extractCarryVideoB64(prevShot, CARRY_FRAMES, signal) : Promise.resolve(null),
          ]);
          carryVideoB64 = extractedCarry;
        } catch (prepErr) {
          if (isAbortError(prepErr) || signal.aborted) {
            cancelled = true;
            return;
          }
          failed += 1;
          await opts.onShotError?.(sh, formatUserError(prepErr));
          return;
        }
        // Non-blocking status notification: matches runStanzaGroup so Valkey mutateWip never stalls GPU dispatch.
        void Promise.resolve(opts.onShotStart?.(sh)).catch(() => {});
        try {
          markDispatched();

          const result = await renderShot({
            songId: opts.songId,
            jobId: opId,
            shot: sh,
            quality: opts.quality,
            style: opts.style,
            asyncCritic: true,
            bibleLook: opts.bibleLook,
            assets: getAssets(),
            getAssets,
            readAsset: readCachedAsset,
            songAudioUrl: opts.songAudioUrl,
            vocalStemUrl: resolvedStems.vocals ?? opts.vocalStemUrl,
            masterWavBuffer,
            masterWavPromise: coldMasterWavPromise,
            precomputedAudioB64,
            stemsWavMap,
            promptEmbedsB64: embedsByShotId.get(sh.id) ?? null,
            carryVideoB64,
            endImageUrl: null,
            bpm: opts.bpm,
            signal,
            onFrameSynced: opts.onFrameSynced,
            onRepairTake: opts.onRepairTake,
            onReviewReady: async (reviewedShot, takeId, fullReview) => {
              await opts.onReviewReady?.(reviewedShot, takeId, fullReview);
              if (!isSingleShotRequest && shouldEscalateBatchRepair(fullReview)) {
                const prevPos = sec ? sec.shots.findIndex((s) => s.id === sh.id) : -1;
                repairQueue.push({
                  shot: sh,
                  prevInGroup: prevPos > 0 && sec ? sec.shots[prevPos - 1] : null,
                  isCarried: Boolean(sh.chainedFromPrev),
                  prevScore: reviewQualityScore(fullReview),
                  prevReview: fullReview,
                });
              }
            },
            onGateBPromise: !isSingleShotRequest ? (p) => pendingGateB.push(p) : undefined,
          });
          if (signal.aborted) {
            cancelled = true;
            return;
          }
          sh.chainedFromPrev = Boolean(result.chainedFromPrev);
          completed += 1;
          await opts.onShotDone?.(sh, result);
        } catch (err) {
          if (isAbortError(err) || signal.aborted) {
            cancelled = true;
            return;
          }
          failed += 1;
          await opts.onShotError?.(sh, formatUserError(err));
        }
      } finally {
        markDispatched();
      }
    };

    const runStanzaGroup = async (rg: Group, onDispatched?: () => void) => {
      const group = rg.shots;
      if (group.length === 0) {
        onDispatched?.();
        return;
      }
      const sec = sectionById.get(rg.sectionId);

      if (group.length === 1) {
        await runSingleShotIsolated(group[0], sec, onDispatched);
        return;
      }

      let dispatched = false;
      const markDispatched = () => {
        if (!dispatched) {
          dispatched = true;
          onDispatched?.();
        }
      };
      const completedInGroup = new Set<string>();
      try {
        await Promise.all([
          ensureShotsAudio(group),
          ensureShotsEmbeds(group),
          ensureShotsStaleSynced(group),
        ]);
        const currentAssets = getAssets();
        const shotById = new Map<string, Shot>();
        const leadInByShotId = new Map<string, number>();
        const audioWavByShotId = new Map<string, Buffer | null>();

        const uniqueStanzaAssets = new Map<string, Asset>();
        const guidesByShotId = new Map<string, ReturnType<typeof resolveShotGuides>>();
        for (const sh of group) {
          shotById.set(sh.id, sh);
          const guides = sh.mode !== 'text' ? resolveShotGuides(sh, currentAssets) : [];
          guidesByShotId.set(sh.id, guides);
          for (const g of guides) uniqueStanzaAssets.set(g.asset.id, g.asset);
        }

        const refImagesB64: Record<string, string> = {};
        await Promise.all(
          Array.from(uniqueStanzaAssets.values()).map(async (asset) => {
            const loaded = await readCachedAsset(asset.url).catch(() => null);
            if (loaded) refImagesB64[asset.id] = loaded.buffer.toString('base64');
          })
        );

        const stanzaShotsSpec = await Promise.all(
          group.map(async (sh, j) => {
            const hasStartFrame = sh.mode !== 'text' && Boolean(sh.startFrame?.url);
            const canCarry = j > 0 && !hasStartFrame && sh.continuity !== 'cut' && sh.mode !== 'text';
            const numFrames = framesForDuration(sh.renderSec);
            const clipDurationSec = numFrames / FPS;
            const slotDur = Math.max(0.4, sh.endSec - sh.startSec);
            const leadInSec = !canCarry && sh.lipSync && clipDurationSec - slotDur >= 0.45 ? LIP_SYNC_LEAD_SEC : 0;
            leadInByShotId.set(sh.id, leadInSec);

            const exactCutFrameIdx = Math.max(10, Math.min(numFrames, Math.round((leadInSec + slotDur) * FPS)));
            const embToken = embedsByShotId.get(sh.id);
            const guides = (guidesByShotId.get(sh.id) ?? []).filter((g) => Boolean(refImagesB64[g.asset.id]));

            const spec: Record<string, unknown> = {
              shot_id: sh.id,
              prompt: promptByShotId.get(sh.id) || sh.prompt,
              ...(embToken
                ? embToken.startsWith('emb-')
                  ? { prompt_embed_id: embToken }
                  : { prompt_embeds_b64: embToken }
                : {}),
              num_frames: numFrames,
              exact_cut_frame_idx: exactCutFrameIdx,
              seed: randomInt(1, 2_147_483_647),
              lip_sync: Boolean(sh.lipSync),
              carry_from_prev: canCarry,
              carry_frames: canCarry ? CARRY_FRAMES : 0,
              use_generated_keyframes: opts.quality === '1080p' && !canCarry,
              ...(guides.length > 0
                ? {
                    ref_guides: guides.map((g) => ({
                      ref_id: g.asset.id,
                      role: g.asset.role,
                      strength: g.strength,
                    })),
                  }
                : {}),
            };

            const effectiveEndUrl = sh.mode !== 'text' ? (sh.endFrame?.url || null) : null;
            const carrySec = canCarry ? CARRY_FRAMES / FPS : 0;
            const sliceStart = Math.max(0, sh.startSec - (canCarry ? carrySec : leadInSec));
            const sliceEnd = sliceStart + carrySec + clipDurationSec + 0.25;

            const [startBuf, endBuf, audioSlice] = await Promise.all([
              hasStartFrame && sh.startFrame?.url ? readCachedAsset(sh.startFrame.url) : Promise.resolve(null),
              effectiveEndUrl ? readCachedAsset(effectiveEndUrl) : Promise.resolve(null),
              sliceShotAudioB64({
                shot: sh,
                stemsWav: stemsWavMap,
                masterWav: masterWavBuffer,
                startSec: sliceStart,
                endSec: sliceEnd,
                signal,
              }),
            ]);
            audioWavByShotId.set(sh.id, audioSlice.wav);

            if (startBuf) {
              spec.start_image_b64 = startBuf.buffer.toString('base64');
              spec.start_strength = resolveStartStrength(sh);
            }
            if (endBuf) {
              spec.end_image_b64 = endBuf.buffer.toString('base64');
              spec.end_frame_idx = Math.max(1, exactCutFrameIdx - 1);
              spec.end_strength = 0.75;
            }
            if (audioSlice.audioB64) {
              spec.audio_b64 = audioSlice.audioB64;
              spec.audio_start_sec = 0;
            }
            return spec;
          })
        );

        markDispatched();
        await callVideoStanza(
          {
            job_id: `${opts.songId}:${opId}`,
            song_id: opts.songId,
            tier,
            fps: FPS,
            ...(Object.keys(refImagesB64).length > 0 ? { ref_images_b64: refImagesB64 } : {}),
            shots: stanzaShotsSpec,
          },
          async (ev) => {
            if (signal.aborted) throw new CancelledError('Render cancelled');
            const sh = shotById.get(ev.shotId);
            if (!sh) return;
            const shotPos = group.findIndex((x) => x.id === sh.id);
            const isCarried = ev.carryFrames > 0;
            sh.chainedFromPrev = isCarried;

            const shotGuides = resolveShotGuides(sh, getAssets());
            const refUrlsForQa = [
              ...(sh.startFrame?.url ? [sh.startFrame.url] : []),
              ...shotGuides.map((g) => g.asset.url),
            ].slice(0, 4);
            const leadInSec = isCarried ? 0 : (leadInByShotId.get(sh.id) ?? 0);

            const gateA = await withAbort(
              evaluateGateA({
                mp4Buffer: ev.mp4,
                shot: sh,
                quality: opts.quality,
                songAudioUrl: opts.songAudioUrl,
                masterWavBuffer: audioWavByShotId.get(sh.id) ?? masterWavBuffer,
                leadInSec,
                includeGateB: opts.quality !== '544p',
                signal,
              }),
              signal
            );
            const review = gateA.review;
            const finalResult = await finalizeClipTake({
              songId: opts.songId,
              shotId: sh.id,
              mp4: ev.mp4,
              quality: opts.quality,
              seed: ev.seed,
              chained: isCarried,
              review,
              gateA,
            });

            sh.chainedFromPrev = Boolean(finalResult.chainedFromPrev);
            completedInGroup.add(sh.id);
            completed += 1;
            await opts.onShotDone?.(sh, finalResult);

            if (opts.quality !== '544p') {
              if (!review.passed) {
                repairQueue.push({
                  shot: sh,
                  prevInGroup: shotPos > 0 ? group[shotPos - 1] : null,
                  isCarried,
                  prevScore: reviewQualityScore(review),
                  prevReview: review,
                });
              } else {
                const gateBPromise = runBoundedGateB(() =>
                  evaluateClip({
                    mp4Buffer: ev.mp4,
                    shot: sh,
                    quality: opts.quality,
                    style: opts.style,
                    bibleLook: opts.bibleLook,
                    songAudioUrl: opts.songAudioUrl,
                    masterWavBuffer: audioWavByShotId.get(sh.id) ?? masterWavBuffer,
                    referenceUrls: refUrlsForQa,
                    leadInSec,
                    precomputedGateA: gateA,
                    signal,
                  }),
                )
                  .then(async (fullReview) => {
                    if (signal.aborted) return;
                    await opts.onReviewReady?.(sh, finalResult.take.id, fullReview);
                    if (shouldEscalateBatchRepair(fullReview)) {
                      repairQueue.push({
                        shot: sh,
                        prevInGroup: shotPos > 0 ? group[shotPos - 1] : null,
                        isCarried,
                        prevScore: reviewQualityScore(fullReview),
                        prevReview: fullReview,
                      });
                    }
                  })
                  .catch(() => {});
                pendingGateB.push(gateBPromise);
              }
            }
          },
          signal,
          async (startedShotId) => {
            if (signal.aborted) return;
            const sh = shotById.get(startedShotId);
            if (sh) await opts.onShotStart?.(sh);
          }
        );
      } catch (err) {
        markDispatched();
        if (isAbortError(err) || signal.aborted) {
          cancelled = true;
          return;
        }
        const msg = formatUserError(err);
        for (const sh of group) {
          if (!completedInGroup.has(sh.id)) {
            failed += 1;
            await opts.onShotError?.(sh, msg);
          }
        }
      } finally {
        markDispatched();
      }
    };

    if (renderGroups.length === 1) {
      await runStanzaGroup(renderGroups[0]).catch((err) => {
        if (isAbortError(err) || signal.aborted) {
          cancelled = true;
          return;
        }
        throw err;
      });
    } else if (renderGroups.length > 1) {
      let releaseRest!: () => void;
      const firstDispatched = new Promise<void>((resolve) => {
        releaseRest = resolve;
      });
      const firstPromise = runStanzaGroup(renderGroups[0], () => {
        startRemainingBackgroundWarm();
        releaseRest();
      });
      await firstDispatched;
      const restGroups = renderGroups.slice(1);
      const restConcurrency = Math.min(Math.max(1, INITIAL_CONCURRENCY - 1), restGroups.length);
      const restPromise = runPool(restGroups, restConcurrency, (rg) => runStanzaGroup(rg), signal);
      await Promise.all([firstPromise, restPromise]).catch((err) => {
        if (isAbortError(err) || signal.aborted) {
          cancelled = true;
          return;
        }
        throw err;
      });
    }

    if (!cancelled && !signal.aborted && pendingGateB.length > 0) {
      await Promise.allSettled(pendingGateB);
    }

    if (!cancelled && !signal.aborted && repairQueue.length > 0) {
      repairQueue.sort((a, b) => a.prevScore - b.prevScore);
      const maxRepairs = Math.max(2, Math.ceil(allTargetShots.length * 0.15));
      const boundedRepairs = repairQueue.slice(0, maxRepairs);
      await runPool(
        boundedRepairs,
        Math.min(INITIAL_CONCURRENCY, boundedRepairs.length),
        async (item) => {
          try {
            await ensureShotsAudio([item.shot]);
            if (opts.onRepairTake) {
              await opts.onRepairTake(item.shot, item.prevReview).catch(() => false);
            }
            const retryCarry =
              !item.shot.startFrame?.url && item.isCarried && item.prevInGroup?.clipUrl
                ? await extractCarryVideoB64(item.prevInGroup, CARRY_FRAMES, signal)
                : null;
            const retryRes = await renderShot({
              songId: opts.songId,
              jobId: opId,
              shot: item.shot,
              quality: opts.quality,
              style: opts.style,
              hqDev: false,
              maxAttempts: 1,
              bibleLook: opts.bibleLook,
              assets: getAssets(),
              getAssets,
              readAsset: readCachedAsset,
              songAudioUrl: opts.songAudioUrl,
              vocalStemUrl: resolvedStems.vocals ?? opts.vocalStemUrl,
              masterWavBuffer,
              stemsWavMap,
              carryVideoB64: retryCarry,
              endImageUrl: null,
              bpm: opts.bpm,
              onFrameSynced: opts.onFrameSynced,
              signal,
            });
            if (reviewQualityScore(retryRes.review) >= item.prevScore) {
              item.shot.chainedFromPrev = Boolean(retryRes.chainedFromPrev);
              await opts.onShotDone?.(item.shot, retryRes);
            } else if (item.shot.clipUrl) {
              item.shot.status = 'ready';
            }
          } catch (retryErr) {
            if (item.shot.clipUrl) item.shot.status = 'ready';
            if (isAbortError(retryErr) || signal.aborted) {
              cancelled = true;
              return;
            }
          }
        },
        signal
      ).catch((err) => {
        if (isAbortError(err) || signal.aborted) {
          cancelled = true;
          return;
        }
        throw err;
      });
    }

    if (signal.aborted) cancelled = true;
    return { completed, failed, cancelled };
  } finally {
    masterWavBuffer = null;
    stemsWavMap.clear();
    if (desiredBurst > 0) {
      await setVideoDemand(demandJobId, 0);
    }
    ownedJob?.dispose();
  }
}
