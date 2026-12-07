import { generateFrame, ordinalRefLabel, selectKleinRefs, type Reference } from '../frames.js';
import { countWords, sha16, splitWords } from '../media.js';
import { framesForDuration, resolveShotGuides } from '../rhythm.js';
import { loadSongStems } from '../song.js';
import { allShots, getCachedPromptEmbeds, mergeCachedPromptEmbeds } from '../state.js';
import { FPS, type Asset, type Frame, type Plan, type Shot } from '../types.js';
import { desiredBurstForPlan, encodePromptsBatch, warmVideoFleet } from '../worker.js';
import { readOrWarmAudioWav, resolveShotStemKey } from './audio.js';

export const LIP_SYNC_LEAD_SEC = 0.5;
export const CARRY_FRAMES = 17;

function ensureSentence(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return '';
  const last = trimmed[trimmed.length - 1];
  return last === '.' || last === '!' || last === '?' ? trimmed : `${trimmed}.`;
}

function firstSentenceClause(text: string): string {
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '.' || ch === '!' || ch === '?' || ch === '\n') {
      return text.slice(0, i).trim();
    }
  }
  return text.trim();
}

function trimTrailingPunct(text: string): string {
  let end = text.length;
  while (end > 0) {
    const ch = text[end - 1];
    if (ch === ',' || ch === ':' || ch === ';') end -= 1;
    else break;
  }
  return text.slice(0, end).trim();
}

function summarizeAssetVisualCue(asset: Asset): string {
  const raw = (asset.prompt || '').trim();
  if (!raw) return '';
  let clause = firstSentenceClause(raw) || raw;
  const lower = clause.toLowerCase();
  for (const prefix of [
    'clean single-view 16:9 cinematic hero portrait of ',
    'clean single-view 16:9 cinematic establishing plate of ',
    'clean single-view 16:9 hero portrait of ',
    'clean single-view 16:9 establishing plate of ',
    'single-view 16:9 cinematic hero portrait of ',
    'single-view 16:9 cinematic establishing plate of ',
    'cinematic hero portrait of ',
    'cinematic establishing plate of ',
  ]) {
    if (lower.startsWith(prefix)) {
      clause = clause.slice(prefix.length).trim();
      break;
    }
  }
  const words = splitWords(clause).slice(0, 14);
  if (words.length < 3) return '';
  const summary = trimTrailingPunct(words.join(' '));
  if (!summary || summary.toLowerCase() === asset.label.trim().toLowerCase()) return '';
  return ensureSentence(summary.charAt(0).toUpperCase() + summary.slice(1));
}

function summarizeAssetTag(asset: Asset): string {
  const label = asset.label.trim();
  if (label) return label;
  const rawDesc = (asset.prompt || '').trim();
  const firstClause = firstSentenceClause(rawDesc) || rawDesc;
  return firstClause.length > 48 ? firstClause.slice(0, 48).trimEnd() : firstClause;
}

export function resolveStartStrength(_shot: Shot): number {
  return 0.85;
}

/**
 * Option A deterministic staleness check:
 * Returns true iff the shot has an AI-generated startFrame whose recorded `assetIds`
 * no longer match the shot's current `assetIds`. Never flags user-uploaded keyframes.
 */
export function isStartFrameStaleForRefs(shot: Shot): boolean {
  if (shot.mode === 'text' || !shot.startFrame?.url) return false;
  if (shot.startFrame.source === 'uploaded') return false;
  if (!Array.isArray(shot.startFrame.assetIds)) return false;
  const frameIds = [...shot.startFrame.assetIds].sort();
  const shotIds = [...(shot.assetIds ?? [])].sort();
  if (frameIds.length !== shotIds.length) return true;
  for (let i = 0; i < frameIds.length; i++) {
    if (frameIds[i] !== shotIds[i]) return true;
  }
  return false;
}

/**
 * Option A Auto-Sync:
 * Refresh `shot.startFrame` on FLUX 3 Image Klein when attached references changed before Render.
 * Strictly preserves `source === 'uploaded'` frames untouched.
 */
export async function syncStaleStartFrameIfNeeded(opts: {
  songId: string;
  shot: Shot;
  bibleLook: string;
  assets: Asset[];
  signal?: AbortSignal;
  onFrameSynced?: (shot: Shot, frame: Frame) => Promise<void> | void;
}): Promise<boolean> {
  const { songId, shot, assets, signal, onFrameSynced } = opts;
  if (!isStartFrameStaleForRefs(shot) || !shot.startFrame?.url) return false;

  const attachedRefs: Reference[] =
    shot.mode === 'text'
      ? []
      : assets
          .filter((a) => shot.assetIds.includes(a.id))
          .map((a) => ({
            id: a.id,
            url: a.url,
            label: a.label,
            role: a.role,
            description: a.prompt,
          }));
  const refs = selectKleinRefs(
    [{ url: shot.startFrame.url, label: 'Current shot opening frame to update' }, ...attachedRefs],
    { pinFirst: true }
  );

  const promptBase = (shot.startFramePrompt || shot.prompt || '').trim();
  const refBindings = refs
    .slice(1)
    .map((r, i) => `${ordinalRefLabel(i + 1)} (${r.label || r.role || 'reference'})`)
    .join(', ');
  const syncPrompt =
    `In the first image, update the visible subjects, props, and environment to match ${refBindings || 'the attached references'} cleanly while preserving the existing camera angle, framing, lighting direction, and spatial layout.${promptBase ? ` ${promptBase}` : ''}`.trim();

  const updated = await generateFrame({
    songId,
    prompt: syncPrompt,
    references: refs,
    imageSize: '1K',
    folder: 'frames',
    mode: 'edit',
    pinFirst: true,
    signal,
  });

  updated.assetIds = shot.mode === 'text' ? [] : [...shot.assetIds].sort();
  updated.promptHash = sha16(promptBase);
  shot.startFrame = updated;
  shot.startFrameBboxes = undefined;
  await onFrameSynced?.(shot, updated);
  return true;
}

/**
 * Compile a concise, present-tense Gemma 4 cinematography prompt tuned for LTX-2.5 + LiconStudio MSR V2.
 */
export function buildShotPrompt(
  shot: Shot,
  bibleLook: string,
  opts: {
    clipDurationSec?: number;
    leadInSec?: number;
    bpm?: number;
    attachedAssets?: Asset[];
    useMsrSlots?: boolean;
  } = {}
): string {
  const parts: string[] = [];
  const attached = (opts.attachedAssets ?? []).filter((a) => Boolean(a.url));
  const main = (shot.prompt || '').trim();
  const mainLow = main.toLowerCase();

  if (opts.useMsrSlots && attached.length > 0) {
    const slotHeaders = attached.slice(0, 4).map((asset, idx) => {
      const slotNum = idx + 1;
      const summary = summarizeAssetTag(asset);
      const cue = summarizeAssetVisualCue(asset);
      const header = asset.role === 'world' ? `Image ${slotNum}: Scene, ${summary}.` : `Image ${slotNum}: ${summary}.`;
      return cue ? `${header} ${cue}` : header;
    });
    parts.push(slotHeaders.join(' '));
  }

  if (main) parts.push(ensureSentence(main));

  const mainWordCount = countWords(main);
  const isCompactPrompt = mainWordCount < 30;

  const motion = (shot.motion || '').trim();
  if (motion && isCompactPrompt && !mainLow.includes(motion.toLowerCase().slice(0, 24))) {
    parts.push(ensureSentence(motion));
  }

  const camera = (shot.camera || '').trim();
  if (camera && isCompactPrompt && !mainLow.includes(camera.toLowerCase().slice(0, 20))) {
    parts.push(ensureSentence(`Captured with ${camera}`));
  }

  const look = (bibleLook || '').trim();
  if (look && mainWordCount < 45 && !mainLow.includes(look.toLowerCase().slice(0, 20))) {
    parts.push(ensureSentence(`Rendered in ${look}`));
  }

  if (!opts.useMsrSlots && attached.length > 0) {
    const missingRefs = attached.filter((a) => a.label.trim() && !mainLow.includes(a.label.trim().toLowerCase()));
    if (missingRefs.length > 0) {
      parts.push(ensureSentence(`Featuring ${missingRefs.map((a) => a.label.trim()).join(', ')}`));
    }
  }

  if (shot.lipSync && Array.isArray(shot.vocals) && shot.vocals.length > 0) {
    const lyrics = shot.vocals.map((v) => v.text).join(' ').trim();
    const cue = shot.vocalCue?.trim() || 'natural singing articulation';
    const tempo = opts.bpm && Number.isFinite(opts.bpm) ? ` at ${Math.round(opts.bpm)} BPM` : '';
    parts.push(
      `The singer clearly articulates "${lyrics}"${tempo} (${cue}), lips locked to the accompanying vocal audio.`
    );
  }

  return parts.join(' ').trim();
}

export function compileShotPrompt(shot: Shot, bibleLook: string, bpm?: number, assets: Asset[] = []): string {
  const numFrames = framesForDuration(shot.renderSec);
  const clipDurationSec = numFrames / FPS;
  const slotDur = Math.max(0.4, shot.endSec - shot.startSec);
  const hasStartFrame = shot.mode !== 'text' && Boolean(shot.startFrame?.url);
  const canCarry = !hasStartFrame && shot.continuity === 'continue' && shot.mode !== 'text';
  const leadInSec = !canCarry && shot.lipSync && clipDurationSec - slotDur >= 0.45 ? LIP_SYNC_LEAD_SEC : 0;
  const guides = shot.mode !== 'text' ? resolveShotGuides(shot, assets) : [];
  const attachedAssets = guides.map((g) => g.asset);
  const compiled = buildShotPrompt(shot, bibleLook, {
    clipDurationSec,
    leadInSec,
    bpm,
    attachedAssets,
    useMsrSlots: attachedAssets.length > 0,
  });
  return compiled.length > 2600 ? compiled.slice(0, 2600).trimEnd() : compiled;
}

const inFlightEmbedPrewarm = new Set<string>();
const inFlightAudioPrewarm = new Set<string>();
const lastFleetWarmAt = new Map<string, number>();
const FLEET_WARM_DEDUP_MS = 30_000;

/**
 * Non-blocking post-storyboard pre-warm:
 * 1. Pre-encodes all shot prompts on Anchor into EmbedCache.
 * 2. Pre-decodes master + persisted Song R2 stems into tmpfs WAV cache.
 * 3. Refreshes burst GPU warm demand.
 */
export function prewarmRenderAssets(opts: {
  songId: string;
  plan: Plan;
  songAudioUrl?: string | null;
  vocalStemUrl?: string | null;
  stems?: Record<string, string> | null;
  bpm?: number;
}): void {
  if (process.env.VITEST) return;
  const shots = allShots(opts.plan);
  if (shots.length === 0) return;
  const bibleLook = `${opts.plan.bible.look} ${opts.plan.bible.palette}`.trim();

  const now = Date.now();
  const prevWarm = lastFleetWarmAt.get(opts.songId) ?? 0;
  if (now - prevWarm >= FLEET_WARM_DEDUP_MS) {
    lastFleetWarmAt.set(opts.songId, now);
    warmVideoFleet(opts.songId, desiredBurstForPlan(opts.plan));
  }

  if (!inFlightEmbedPrewarm.has(opts.songId)) {
    inFlightEmbedPrewarm.add(opts.songId);
    void (async () => {
      try {
        const existing = await getCachedPromptEmbeds(opts.songId);
        const missingHashes: string[] = [];
        const missingPrompts: string[] = [];
        const seen = new Set<string>();
        for (const sh of shots) {
          const compiled = compileShotPrompt(sh, bibleLook, opts.bpm, opts.plan.bible.assets);
          const h = sha16(compiled);
          if (existing[h] || seen.has(h)) continue;
          seen.add(h);
          missingHashes.push(h);
          missingPrompts.push(compiled);
        }
        if (missingPrompts.length > 0) {
          const embedIds = await encodePromptsBatch(missingPrompts);
          if (embedIds && embedIds.length === missingPrompts.length) {
            const patch: Record<string, string> = {};
            missingHashes.forEach((h, i) => {
              patch[h] = embedIds[i];
            });
            await mergeCachedPromptEmbeds(opts.songId, patch);
          }
        }
      } catch {
        // Non-fatal background pre-warm
      } finally {
        inFlightEmbedPrewarm.delete(opts.songId);
      }
    })();
  }

  if (!inFlightAudioPrewarm.has(opts.songId)) {
    inFlightAudioPrewarm.add(opts.songId);
    void (async () => {
      try {
        const dbStems = await loadSongStems(opts.songId);
        const resolvedStems: Record<string, string> = { ...dbStems, ...(opts.stems ?? {}) };
        if (opts.vocalStemUrl && !resolvedStems.vocals) resolvedStems.vocals = opts.vocalStemUrl;
        const urls = new Set<string>();
        if (opts.songAudioUrl) urls.add(opts.songAudioUrl);
        for (const sh of shots) {
          const { key } = resolveShotStemKey(sh, (k) => Boolean(resolvedStems[k]));
          if (key && resolvedStems[key]) urls.add(resolvedStems[key]);
        }
        await Promise.allSettled(Array.from(urls).map((u) => readOrWarmAudioWav(u)));
      } catch {
        // Non-fatal background pre-warm
      } finally {
        inFlightAudioPrewarm.delete(opts.songId);
      }
    })();
  }
}

/**
 * Non-blocking single-shot prompt pre-encode triggered when the artist edits a shot prompt/camera/motion.
 */
export function prewarmShotPrompt(opts: {
  songId: string;
  shot: Shot;
  bibleLook: string;
  bpm?: number;
  assets?: Asset[];
}): void {
  if (process.env.VITEST) return;
  void (async () => {
    try {
      const compiled = compileShotPrompt(opts.shot, opts.bibleLook, opts.bpm, opts.assets ?? []);
      const h = sha16(compiled);
      const embedIds = await encodePromptsBatch([compiled]);
      if (embedIds?.[0]) {
        await mergeCachedPromptEmbeds(opts.songId, { [h]: embedIds[0] });
      }
    } catch {
      // Non-fatal
    }
  })();
}
