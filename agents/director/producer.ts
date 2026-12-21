import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DIRECTOR_MODEL, runValidatedTool, type Event } from './gemini.js';
import { CancelledError } from './jobs.js';
import {
  clamp,
  computeTrimInSec,
  defaultTransitionFrames,
  downloadClipToDisk,
  probeVideoStream,
  round3,
  runMedia,
  runPool,
} from './media.js';
import { getProducerSkill } from './skills.js';
import { allShots, getTakeThumbs, type Thumbs } from './state.js';
import {
  FPS,
  type Accent,
  type Cut,
  type Edl,
  type Grade,
  type Score,
  type Shot,
  type Transition,
  type Wip,
} from './types.js';

export const PRODUCER_MODEL = DIRECTOR_MODEL;
const SAMPLE_CONCURRENCY = 4;
const MAX_VISUAL_SAMPLES = 16;

export interface Sample {
  shotId: string;
  durationSec: number;
  slotDurSec: number;
  meanLuma: number;
  startJpeg?: Buffer;
  midJpeg?: Buffer;
}

const ALL_TRANSITIONS = [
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
] as const;

const VALID_TRANSITIONS = new Set<Transition>(ALL_TRANSITIONS);
const VALID_ACCENTS = new Set<Accent>(['none', 'pulse', 'ramp', 'strobe']);

function parseRgbTriplet(raw: unknown): [number, number, number] | undefined {
  if (!Array.isArray(raw) || raw.length !== 3) return undefined;
  const r = Number(raw[0]);
  const g = Number(raw[1]);
  const b = Number(raw[2]);
  if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) return undefined;
  const cr = round3(clamp(r, -0.12, 0.12));
  const cg = round3(clamp(g, -0.12, 0.12));
  const cb = round3(clamp(b, -0.12, 0.12));
  if (Math.abs(cr) < 0.005 && Math.abs(cg) < 0.005 && Math.abs(cb) < 0.005) return undefined;
  return [cr, cg, cb];
}

function parseGrade(raw: unknown): Grade | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const g = raw as Record<string, unknown>;
  const brightness =
    typeof g.brightness === 'number' && Number.isFinite(g.brightness) ? round3(clamp(g.brightness, -0.12, 0.12)) : 0;
  const contrast =
    typeof g.contrast === 'number' && Number.isFinite(g.contrast) ? round3(clamp(g.contrast, 0.88, 1.15)) : 1;
  const saturation =
    typeof g.saturation === 'number' && Number.isFinite(g.saturation) ? round3(clamp(g.saturation, 0.85, 1.2)) : 1;
  const shadows = parseRgbTriplet(g.shadows);
  const midtones = parseRgbTriplet(g.midtones);
  const highlights = parseRgbTriplet(g.highlights);
  const vignette = g.vignette === true ? true : undefined;
  const grain =
    typeof g.grain === 'number' && Number.isFinite(g.grain) && g.grain >= 1
      ? Math.round(clamp(g.grain, 0, 12))
      : undefined;

  const isNeutral =
    Math.abs(brightness) < 0.005 &&
    Math.abs(contrast - 1) < 0.01 &&
    Math.abs(saturation - 1) < 0.01 &&
    !shadows &&
    !midtones &&
    !highlights &&
    !vignette &&
    !grain;

  if (isNeutral) return undefined;
  return {
    brightness,
    contrast,
    saturation,
    ...(shadows ? { shadows } : {}),
    ...(midtones ? { midtones } : {}),
    ...(highlights ? { highlights } : {}),
    ...(vignette ? { vignette } : {}),
    ...(grain ? { grain } : {}),
  };
}

/**
 * Pure deterministic 24fps EDL validator.
 * Enforces exact frame boundaries, lip-sync timing lock, approved-shot protection,
 * bounded speed-fit [0.90, 1.12], integer transitionFrames, and subtle grade limits.
 */
export function validateEdl(opts: {
  rawCuts: unknown;
  shots: Shot[];
  clipDurations: Map<string, number>;
  existingEdlRev?: number;
  summary?: string;
}): { ok: true; edl: Edl } | { ok: false; errors: string[] } {
  const { rawCuts, shots, clipDurations, existingEdlRev = 0 } = opts;
  if (!Array.isArray(rawCuts) || rawCuts.length === 0) {
    return { ok: false, errors: ['cuts must be a non-empty array covering every shot in order'] };
  }

  const byId = new Map<string, Record<string, unknown>>();
  for (const item of rawCuts) {
    if (item && typeof item === 'object' && typeof (item as Record<string, unknown>).shotId === 'string') {
      byId.set(String((item as Record<string, unknown>).shotId), item as Record<string, unknown>);
    }
  }

  const errors: string[] = [];
  const cuts: Cut[] = [];

  for (let i = 0; i < shots.length; i++) {
    const shot = shots[i];
    const raw = byId.get(shot.id);
    if (!raw) {
      errors.push(`Missing cut entry for ${shot.id}`);
      continue;
    }

    const slotFrames = Math.max(10, shot.endFrameIdx - shot.startFrameIdx);
    const slotDurSec = slotFrames / FPS;
    const clipDurSec = clipDurations.get(shot.id) ?? shot.qa?.durationSec ?? shot.renderSec;

    const rawTx = raw.transition;
    let transition: Transition = shot.transition;
    if (rawTx !== undefined) {
      if (typeof rawTx !== 'string' || !VALID_TRANSITIONS.has(rawTx as Transition)) {
        errors.push(`${shot.id}: invalid transition "${String(rawTx)}"`);
        continue;
      }
      transition = rawTx as Transition;
    }

    const rawAcc = raw.accent;
    let accent: Accent = shot.accent;
    if (rawAcc !== undefined) {
      if (typeof rawAcc !== 'string' || !VALID_ACCENTS.has(rawAcc as Accent)) {
        errors.push(`${shot.id}: invalid accent "${String(rawAcc)}"`);
        continue;
      }
      accent = rawAcc as Accent;
    }

    let speedFactor = 1.0;
    if (raw.speedFactor !== undefined) {
      if (typeof raw.speedFactor !== 'number' || !Number.isFinite(raw.speedFactor)) {
        errors.push(`${shot.id}: speedFactor must be a finite number`);
        continue;
      }
      if (raw.speedFactor < 0.5 || raw.speedFactor > 2.0) {
        errors.push(`${shot.id}: speedFactor ${raw.speedFactor} out of bounds [0.90, 1.12]`);
        continue;
      }
      speedFactor = round3(clamp(raw.speedFactor, 0.9, 1.12));
    }

    let trimInSec = 0;
    if (raw.trimInSec !== undefined) {
      if (typeof raw.trimInSec !== 'number' || !Number.isFinite(raw.trimInSec)) {
        errors.push(`${shot.id}: trimInSec must be a finite number`);
        continue;
      }
      if (raw.trimInSec < -0.05) {
        errors.push(`${shot.id}: trimInSec (${raw.trimInSec}) cannot be negative`);
        continue;
      }
      if (clipDurSec > 0 && raw.trimInSec > Math.max(0.25, clipDurSec - 0.4)) {
        errors.push(`${shot.id}: trimInSec (${raw.trimInSec}s) exceeds available clip length (${clipDurSec}s)`);
        continue;
      }
      trimInSec = Math.max(0, raw.trimInSec);
    }

    const maxTxFrames = Math.max(0, Math.min(14, Math.floor(slotFrames * 0.25)));
    let transitionFrames = defaultTransitionFrames(transition, slotFrames);
    if (raw.transitionFrames !== undefined) {
      if (typeof raw.transitionFrames !== 'number' || !Number.isFinite(raw.transitionFrames)) {
        errors.push(`${shot.id}: transitionFrames must be an integer`);
        continue;
      }
      transitionFrames = Math.round(clamp(raw.transitionFrames, 0, maxTxFrames));
    }

    if (shot.approved) {
      transition = shot.transition;
      accent = shot.accent;
      speedFactor = 1.0;
      transitionFrames = defaultTransitionFrames(transition, slotFrames);
      if (typeof shot.trimInSec === 'number' && Number.isFinite(shot.trimInSec)) {
        trimInSec = Math.max(0, shot.trimInSec);
      }
    }

    if (shot.chainedFromPrev) {
      speedFactor = 1.0;
      transition = 'cut';
      transitionFrames = 0;
      trimInSec = 0;
    } else if (shot.lipSync) {
      speedFactor = 1.0;
      if (transition !== 'cut' && transition !== 'punch') {
        transition = 'cut';
      }
      transitionFrames = 0;
      const baseAligned =
        typeof shot.trimInSec === 'number' && Number.isFinite(shot.trimInSec)
          ? shot.trimInSec
          : typeof shot.qa?.alignedTrimSec === 'number' && Number.isFinite(shot.qa.alignedTrimSec)
            ? shot.qa.alignedTrimSec
            : 0;
      const nudgeSec = (shot.syncNudgeMs ?? 0) / 1000;
      const maxSlack = Math.max(0, clipDurSec - slotDurSec);
      trimInSec = round3(clamp(baseAligned + nudgeSec, 0, maxSlack));
    } else {
      if (i === 0 || transition === 'cut' || transition === 'punch') {
        transitionFrames = 0;
      } else if (transitionFrames < 2 && maxTxFrames >= 2) {
        transitionFrames = Math.min(maxTxFrames, defaultTransitionFrames(transition, slotFrames));
      }
      const neededSourceSec = slotDurSec * speedFactor;
      const maxSlack = Math.max(0, clipDurSec - neededSourceSec);
      trimInSec = round3(clamp(trimInSec, 0, maxSlack));
    }

    const grade = shot.approved ? undefined : parseGrade(raw.grade);
    const note = typeof raw.note === 'string' && raw.note.trim() ? raw.note.trim().slice(0, 140) : undefined;

    cuts.push({
      shotId: shot.id,
      trimInSec,
      speedFactor,
      transition,
      transitionFrames,
      accent,
      ...(grade ? { grade } : {}),
      ...(note ? { note } : {}),
    });
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  const summary =
    typeof opts.summary === 'string' && opts.summary.trim()
      ? opts.summary.trim().slice(0, 420)
      : `Locked ${cuts.length} cuts at ${FPS}fps.`;

  return {
    ok: true,
    edl: {
      rev: existingEdlRev + 1,
      createdAt: Date.now(),
      summary,
      cuts,
    },
  };
}

/**
 * Deterministic EDL builder for direct non-AI assembly or strict baseline checks.
 */
export function buildDefaultEdl(
  shots: Shot[],
  clipDurations: Map<string, number>,
  existingEdlRev = 0
): Edl {
  const cuts: Cut[] = shots.map((shot, i) => {
    const slotFrames = Math.max(10, shot.endFrameIdx - shot.startFrameIdx);
    const slotDurSec = slotFrames / FPS;
    const clipDurSec = clipDurations.get(shot.id) ?? shot.qa?.durationSec ?? shot.renderSec;

    let speedFactor = 1.0;
    if (!shot.chainedFromPrev && !shot.lipSync && !shot.approved && clipDurSec > 0.5 && clipDurSec < slotDurSec) {
      const ratio = clipDurSec / slotDurSec;
      if (ratio >= 0.9) {
        speedFactor = round3(clamp(ratio, 0.9, 1.0));
      }
    }

    const transition: Transition = shot.chainedFromPrev
      ? 'cut'
      : shot.lipSync && shot.transition !== 'punch'
        ? 'cut'
        : shot.transition;
    const transitionFrames =
      i === 0 || shot.chainedFromPrev || shot.lipSync || transition === 'cut' || transition === 'punch'
        ? 0
        : defaultTransitionFrames(transition, slotFrames);

    const baseTrim = computeTrimInSec({
      clipDurationSec: clipDurSec,
      targetDurationSec: slotDurSec * speedFactor,
      shotStartSec: shot.startSec,
      primaryHitSec: shot.primaryHitSec,
      motionPeakSec: shot.motionPeakSec,
      lipSync: shot.lipSync,
      chainedFromPrev: shot.chainedFromPrev,
      alignedTrimSec: shot.trimInSec ?? shot.qa?.alignedTrimSec,
    });
    const nudgeSec = !shot.chainedFromPrev && shot.lipSync ? (shot.syncNudgeMs ?? 0) / 1000 : 0;
    const maxSlack = Math.max(0, clipDurSec - slotDurSec * speedFactor);
    const trimInSec = shot.chainedFromPrev ? 0 : round3(clamp(baseTrim + nudgeSec, 0, maxSlack));

    return {
      shotId: shot.id,
      trimInSec,
      speedFactor,
      transition,
      transitionFrames,
      accent: shot.accent,
    };
  });

  return {
    rev: existingEdlRev + 1,
    createdAt: Date.now(),
    summary: `Assembled ${cuts.length} cuts directly from timeline settings.`,
    cuts,
  };
}

/**
 * Sample start + mid 320x180 JPEG frames, exact duration, and mean luma for each rendered clip.
 */
export async function sampleClipFrames(shots: Shot[], signal?: AbortSignal, songId?: string): Promise<Sample[]> {
  if (signal?.aborted) throw new CancelledError();
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-ed-'));
  const results: Sample[] = new Array(shots.length);

  const renderedIndices = shots.map((s, idx) => (s.clipUrl ? idx : -1)).filter((idx) => idx >= 0);
  const visualSet = new Set<number>();
  if (renderedIndices.length <= MAX_VISUAL_SAMPLES) {
    for (const idx of renderedIndices) visualSet.add(idx);
  } else {
    for (let k = 0; k < MAX_VISUAL_SAMPLES; k++) {
      const pos = Math.round((k * (renderedIndices.length - 1)) / (MAX_VISUAL_SAMPLES - 1));
      visualSet.add(renderedIndices[pos]);
    }
  }

  const activeTakeIds: string[] = [];
  for (const idx of visualSet) {
    const sh = shots[idx];
    if (!sh?.clipUrl) continue;
    const tk =
      (sh.activeTakeId ? sh.takes?.find((t) => t.id === sh.activeTakeId) : undefined) ??
      sh.takes?.find((t) => t.url === sh.clipUrl);
    if (tk?.id) activeTakeIds.push(tk.id);
  }
  const thumbsByTakeId: Map<string, Thumbs> =
    songId && activeTakeIds.length > 0 ? await getTakeThumbs(songId, activeTakeIds) : new Map();

  try {
    await runPool(
      shots,
      SAMPLE_CONCURRENCY,
      async (shot, i) => {
        const slotDurSec = Math.max(10, shot.endFrameIdx - shot.startFrameIdx) / FPS;

        if (!shot.clipUrl) {
          results[i] = {
            shotId: shot.id,
            durationSec: slotDurSec,
            slotDurSec: round3(slotDurSec),
            meanLuma: 0.5,
          };
          return;
        }

        const needVisual = visualSet.has(i);
        const activeTake =
          (shot.activeTakeId ? shot.takes?.find((t) => t.id === shot.activeTakeId) : undefined) ??
          shot.takes?.find((t) => t.url === shot.clipUrl);
        const cachedDur = activeTake?.durationSec ?? shot.qa?.durationSec;
        const cachedLuma = activeTake?.meanLuma;
        const takeThumbs = activeTake ? thumbsByTakeId.get(activeTake.id) : undefined;
        const hasCachedThumbs = Boolean(takeThumbs?.startThumbB64 && takeThumbs?.midThumbB64);

        if (
          typeof cachedDur === 'number' &&
          Number.isFinite(cachedDur) &&
          cachedDur > 0 &&
          typeof cachedLuma === 'number' &&
          Number.isFinite(cachedLuma) &&
          (!needVisual || hasCachedThumbs)
        ) {
          results[i] = {
            shotId: shot.id,
            durationSec: round3(cachedDur),
            slotDurSec: round3(slotDurSec),
            meanLuma: round3(cachedLuma),
            startJpeg: needVisual && takeThumbs?.startThumbB64 ? Buffer.from(takeThumbs.startThumbB64, 'base64') : undefined,
            midJpeg: needVisual && takeThumbs?.midThumbB64 ? Buffer.from(takeThumbs.midThumbB64, 'base64') : undefined,
          };
          return;
        }

        const rawPath = join(dir, `clip_${i}.mp4`);
        const grayPath = join(dir, `g_${i}.raw`);
        const startJpgPath = join(dir, `s_${i}.jpg`);
        const midJpgPath = join(dir, `m_${i}.jpg`);

        try {
          await downloadClipToDisk(shot.clipUrl, shot.clipKey, rawPath, signal);
          const probe = await probeVideoStream(rawPath, signal);
          const dur = probe.durationSec > 0 ? probe.durationSec : (shot.qa?.durationSec ?? slotDurSec);
          const tStart = Math.max(0, Math.min(Math.max(0, dur - 0.08), Math.min(0.25, dur * 0.15)));
          const tMid = Math.max(tStart + 0.05, Math.min(Math.max(0.05, dur - 0.08), dur * 0.5));

          let meanLuma = 0.5;
          let startJpeg: Buffer | undefined;
          let midJpeg: Buffer | undefined;

          try {
            const spec: Record<string, unknown> = {
              gray: {
                outPath: grayPath,
                width: 64,
                height: 36,
                singleAtSec: round3(tMid),
              },
            };
            if (needVisual) {
              spec.startThumb = {
                outPath: startJpgPath,
                atSec: round3(tStart),
                maxWidth: 320,
                maxHeight: 180,
                quality: 80,
              };
              spec.midThumb = {
                outPath: midJpgPath,
                atSec: round3(tMid),
                maxWidth: 320,
                maxHeight: 180,
                quality: 80,
              };
            }
            await runMedia(['probe-clip', rawPath, '--spec', JSON.stringify(spec)], 25_000, signal);
            const [grayBuf, sBuf, mBuf] = await Promise.all([
              readFile(grayPath).catch(() => null),
              needVisual ? readFile(startJpgPath).catch(() => null) : Promise.resolve(null),
              needVisual ? readFile(midJpgPath).catch(() => null) : Promise.resolve(null),
            ]);
            if (grayBuf && grayBuf.length > 0) {
              let sum = 0;
              for (let p = 0; p < grayBuf.length; p++) sum += grayBuf[p];
              meanLuma = round3(sum / (grayBuf.length * 255));
            }
            if (sBuf && sBuf.length > 256) startJpeg = sBuf;
            if (mBuf && mBuf.length > 256) midJpeg = mBuf;
          } catch {
            // keep neutral 0.5 luma if single-pass probe fails
          }

          results[i] = {
            shotId: shot.id,
            durationSec: round3(dur),
            slotDurSec: round3(slotDurSec),
            meanLuma,
            startJpeg,
            midJpeg,
          };
        } finally {
          await rm(rawPath, { force: true }).catch(() => {});
          await rm(grayPath, { force: true }).catch(() => {});
          await rm(startJpgPath, { force: true }).catch(() => {});
          await rm(midJpgPath, { force: true }).catch(() => {});
        }
      },
      signal
    );
    return results;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => {});
  }
}

const PRODUCER_SYSTEM_INSTRUCTION = `You are a post-production film producer mounting rendered clips to a music track at 24fps.

You receive the musical score (BPM, sections, structural segments, strongest hits), Visual Bible, every shot's exact slot duration, measured clip duration, mean brightness (meanLuma 0..1), lip-sync status, user-locked approved flags, and sampled frames from the actual rendered clips.

Your job is to inspect the real footage and commit a tight, rhythmic, visually cohesive 24fps Edit Decision List via \`commit_edl\`:
- Cover EVERY shot ID in exact order.
- Preserve creative settings (transition, accent, trimInSec, speedFactor) unchanged on shots with approved: true.
- Keep trimInSec = 0, speedFactor = 1.0, transition = "cut", and transitionFrames = 0 on shots with chainedFromPrev: true — frame 0 is pixel-continuous from the preceding shot.
- Keep speedFactor = 1.0 and transitionFrames = 0 on shots with lipSync: true; lock their alignedTrimSec + syncNudgeMs exact.
- For non-lip-sync shots that are slightly shorter than their slot (within ~10%), use a gentle speedFactor in [0.90, 0.99] so smooth sub-frame blending fills the slot cleanly.
- Use \`trimInSec\` within available slack to land strong visual movement (\`motionPeakSec\`) cleanly onto musical drops/hits (\`primaryHitSec\`).
- Pick transitions (\`cut\`, \`punch\`, \`flash\`, \`whip\`, \`dissolve\`, \`fade\`, \`blur\`, \`iris\`, \`radial\`, \`zoom\`) and exact integer 24fps \`transitionFrames\` (0 for cut/punch/shot-0, 2-12 for crossfades) plus accents (\`none\`, \`pulse\`, \`ramp\`, \`strobe\`) that fit the song's energy curve.
- Use subtle \`grade\` adjustments (\`brightness\` [-0.12, 0.12], \`contrast\` [0.88, 1.15], \`saturation\` [0.85, 1.20], 3-way RGB \`shadows\`/\`midtones\`/\`highlights\` each [-0.12, 0.12], optional \`vignette\`, optional \`grain\` [0, 12]) to match exposure and color temperature across adjacent cuts so the mounted cut reads as one cohesive film.
- Keep your summary crisp, plain language, 1-2 sentences, with no technical jargon or markdown formatting.

${getProducerSkill()}`;

const RGB_TRIPLET_SCHEMA = {
  type: 'array',
  items: { type: 'number' },
  minItems: 3,
  maxItems: 3,
  description: '[r, g, b] tint adjustment in [-0.12, 0.12].',
};

const PRODUCER_TOOLS = [
  {
    type: 'function',
    name: 'commit_edl',
    description: 'Commit the complete 24fps Edit Decision List for every shot in timeline order.',
    parameters: {
      type: 'object',
      properties: {
        summary: {
          type: 'string',
          description: 'Concise 1-2 sentence plain-language summary of the producerial choices made.',
        },
        cuts: {
          type: 'array',
          description: 'One cut entry per shot in exact timeline order.',
          items: {
            type: 'object',
            properties: {
              shotId: { type: 'string' },
              trimInSec: { type: 'number', description: 'In-point offset in seconds inside the rendered clip (>= 0).' },
              speedFactor: { type: 'number', description: 'Playback speed factor in [0.90, 1.12]; 1.0 for normal/lipSync.' },
              transition: { type: 'string', enum: [...ALL_TRANSITIONS] },
              transitionFrames: { type: 'integer', description: 'Integer 24fps overlap frames (0 for cut/punch/lipSync/first shot).' },
              accent: { type: 'string', enum: ['none', 'pulse', 'ramp', 'strobe'] },
              grade: {
                type: 'object',
                properties: {
                  brightness: { type: 'number' },
                  contrast: { type: 'number' },
                  saturation: { type: 'number' },
                  shadows: RGB_TRIPLET_SCHEMA,
                  midtones: RGB_TRIPLET_SCHEMA,
                  highlights: RGB_TRIPLET_SCHEMA,
                  vignette: { type: 'boolean' },
                  grain: { type: 'number', description: 'Subtle organic grain strength [0, 12].' },
                },
              },
              note: { type: 'string', description: 'Optional brief producerial reason.' },
            },
            required: ['shotId', 'trimInSec', 'speedFactor', 'transition', 'transitionFrames', 'accent'],
          },
        },
      },
      required: ['summary', 'cuts'],
    },
  },
];

export interface Options {
  wip: Wip;
  score: Score;
  instruction?: string;
  useProducer?: boolean;
  emit: (event: Event) => void;
  signal?: AbortSignal;
}

/**
 * Dedicated Producer sub-agent: inspects rendered clips and produces a validated 24fps EDL.
 */
export async function planEdl(opts: Options): Promise<{
  edl: Edl;
  clipDurations: Map<string, number>;
}> {
  const { wip, score, instruction, useProducer = true, emit, signal } = opts;
  if (signal?.aborted) throw new CancelledError();
  if (!wip.plan) throw new Error('Cannot plan edits without a storyboard');

  const shots = allShots(wip.plan);
  const renderedCount = shots.filter((s) => Boolean(s.clipUrl)).length;
  if (renderedCount === 0) {
    throw new Error('Render at least one clip before assembling');
  }

  emit({
    type: 'step',
    stepId: 'producer-sample',
    status: 'running',
    label: `Reviewing ${renderedCount} rendered clip${renderedCount === 1 ? '' : 's'}`,
  });

  const samples = await sampleClipFrames(shots, signal, wip.songId);
  const clipDurations = new Map<string, number>();
  for (const sm of samples) {
    clipDurations.set(sm.shotId, sm.durationSec);
  }

  emit({
    type: 'step',
    stepId: 'producer-sample',
    status: 'done',
    label: `Reviewed ${renderedCount} clip${renderedCount === 1 ? '' : 's'}`,
  });

  if (!useProducer) {
    const edl = buildDefaultEdl(shots, clipDurations, wip.edl?.rev ?? 0);
    return { edl, clipDurations };
  }

  emit({
    type: 'step',
    stepId: 'producer-edl',
    status: 'running',
    label: 'Locking 24fps Edit Decision List',
  });

  const sampleById = new Map(samples.map((s) => [s.shotId, s]));
  const inputBlocks: Array<Record<string, unknown>> = [];

  for (const sm of samples) {
    if (sm.startJpeg || sm.midJpeg) {
      inputBlocks.push({
        type: 'text',
        text: `${sm.shotId} (clip=${sm.durationSec}s, slot=${sm.slotDurSec}s, meanLuma=${sm.meanLuma}):`,
      });
      if (sm.startJpeg) {
        inputBlocks.push({
          type: 'image',
          mime_type: 'image/jpeg',
          resolution: 'low',
          data: sm.startJpeg.toString('base64'),
        });
      }
      if (sm.midJpeg) {
        inputBlocks.push({
          type: 'image',
          mime_type: 'image/jpeg',
          resolution: 'low',
          data: sm.midJpeg.toString('base64'),
        });
      }
    }
  }

  const contextPayload = {
    artistInstruction: instruction?.trim() || undefined,
    song: {
      title: score.title,
      bpm: score.bpm,
      meter: `${score.meter}/4`,
      durationSec: score.durationSec,
      segments: (score.segments ?? []).slice(0, 24),
    },
    visualBible: {
      look: wip.plan.bible.look,
      palette: wip.plan.bible.palette,
      lighting: wip.plan.bible.lighting,
    },
    sections: wip.plan.sections.map((sec) => ({
      id: sec.id,
      label: sec.label,
      startSec: sec.startSec,
      endSec: sec.endSec,
      energy: sec.energy,
    })),
    shots: shots.map((sh) => {
      const sm = sampleById.get(sh.id);
      const slotFrames = Math.max(10, sh.endFrameIdx - sh.startFrameIdx);
      return {
        shotId: sh.id,
        sectionId: sh.sectionId,
        index: sh.index,
        rendered: Boolean(sh.clipUrl),
        approved: Boolean(sh.approved),
        startSec: sh.startSec,
        endSec: sh.endSec,
        slotFrames,
        slotDurSec: round3(slotFrames / FPS),
        clipDurSec: sm?.durationSec ?? sh.renderSec,
        meanLuma: sm?.meanLuma ?? 0.5,
        primaryHitSec: sh.primaryHitSec,
        motionPeakSec: sh.motionPeakSec,
        lipSync: Boolean(sh.lipSync),
        chainedFromPrev: Boolean(sh.chainedFromPrev),
        alignedTrimSec: sh.trimInSec ?? sh.qa?.alignedTrimSec,
        syncNudgeMs: sh.syncNudgeMs ?? 0,
        currentTransition: sh.transition,
        currentAccent: sh.accent,
      };
    }),
  };

  inputBlocks.push({
    type: 'text',
    text: JSON.stringify(contextPayload),
  });

  const result = await runValidatedTool<Edl>({
    model: PRODUCER_MODEL,
    systemInstruction: PRODUCER_SYSTEM_INSTRUCTION,
    tools: PRODUCER_TOOLS,
    toolName: 'commit_edl',
    input: inputBlocks,
    thinkingLevel: 'low',
    maxTurns: 2,
    missingCallMessage: [{ type: 'text', text: 'Call commit_edl with one validated cut entry for every shot in order.' }],
    validate: (args) => {
      const checked = validateEdl({
        rawCuts: args.cuts,
        shots,
        clipDurations,
        existingEdlRev: wip.edl?.rev ?? 0,
        summary: typeof args.summary === 'string' ? args.summary : undefined,
      });
      return checked.ok ? { ok: true, value: checked.edl } : { ok: false, errors: checked.errors.slice(0, 12) };
    },
    onThought: (thought) => emit({ type: 'thought', text: thought }),
    signal,
  });

  if (!result) {
    throw new Error('Producer could not lock a valid cut list. Please retry.');
  }

  emit({
    type: 'step',
    stepId: 'producer-edl',
    status: 'done',
    label: `Edit Decision List ready (${result.value.cuts.length} cuts)`,
  });

  return { edl: result.value, clipDurations };
}
