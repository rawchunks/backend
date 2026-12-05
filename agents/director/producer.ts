import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DIRECTOR_MODEL, streamInteraction, type AgentEvent } from './agent.js';
import { computeTrimInSec, downloadClipToDisk, probeVideoStream, runProcess } from './assemble.js';
import {
  allShots,
  CancelledError,
  FPS,
  type Accent,
  type Cut,
  type Edl,
  type Grade,
  type Score,
  type Shot,
  type Transition,
  type Wip,
} from './state.js';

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

const VALID_TRANSITIONS = new Set<Transition>(['cut', 'flash', 'whip', 'punch', 'dissolve', 'fade']);
const VALID_ACCENTS = new Set<Accent>(['none', 'pulse', 'ramp', 'strobe']);

export function defaultTransitionFrames(transition: Transition, slotFrames: number): number {
  const maxFrames = Math.max(0, Math.min(14, Math.floor(slotFrames * 0.25)));
  switch (transition) {
    case 'flash':
      return Math.min(maxFrames, 3);
    case 'whip':
      return Math.min(maxFrames, 4);
    case 'dissolve':
      return Math.min(maxFrames, 9);
    case 'fade':
      return Math.min(maxFrames, 10);
    case 'cut':
    case 'punch':
    default:
      return 0;
  }
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function parseGrade(raw: unknown): Grade | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const g = raw as Record<string, unknown>;
  const brightness = typeof g.brightness === 'number' && Number.isFinite(g.brightness)
    ? round3(clamp(g.brightness, -0.12, 0.12))
    : 0;
  const contrast = typeof g.contrast === 'number' && Number.isFinite(g.contrast)
    ? round3(clamp(g.contrast, 0.88, 1.15))
    : 1;
  const saturation = typeof g.saturation === 'number' && Number.isFinite(g.saturation)
    ? round3(clamp(g.saturation, 0.85, 1.2))
    : 1;
  if (Math.abs(brightness) < 0.005 && Math.abs(contrast - 1) < 0.01 && Math.abs(saturation - 1) < 0.01) {
    return undefined;
  }
  return { brightness, contrast, saturation };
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

    // Validate transition
    const rawTx = raw.transition;
    let transition: Transition = shot.transition;
    if (rawTx !== undefined) {
      if (typeof rawTx !== 'string' || !VALID_TRANSITIONS.has(rawTx as Transition)) {
        errors.push(`${shot.id}: invalid transition "${String(rawTx)}"`);
        continue;
      }
      transition = rawTx as Transition;
    }

    // Validate accent
    const rawAcc = raw.accent;
    let accent: Accent = shot.accent;
    if (rawAcc !== undefined) {
      if (typeof rawAcc !== 'string' || !VALID_ACCENTS.has(rawAcc as Accent)) {
        errors.push(`${shot.id}: invalid accent "${String(rawAcc)}"`);
        continue;
      }
      accent = rawAcc as Accent;
    }

    // Validate speedFactor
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

    // Validate trimInSec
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

    // Validate integer 24fps transitionFrames
    const maxTxFrames = Math.max(0, Math.min(14, Math.floor(slotFrames * 0.25)));
    let transitionFrames = defaultTransitionFrames(transition, slotFrames);
    if (raw.transitionFrames !== undefined) {
      if (typeof raw.transitionFrames !== 'number' || !Number.isFinite(raw.transitionFrames)) {
        errors.push(`${shot.id}: transitionFrames must be an integer`);
        continue;
      }
      transitionFrames = Math.round(clamp(raw.transitionFrames, 0, maxTxFrames));
    }

    // Enforce approved shot protection (preserve artist's locked creative decisions verbatim)
    if (shot.approved) {
      transition = shot.transition;
      accent = shot.accent;
      speedFactor = 1.0;
      transitionFrames = defaultTransitionFrames(transition, slotFrames);
      if (typeof shot.trimInSec === 'number' && Number.isFinite(shot.trimInSec)) {
        trimInSec = Math.max(0, shot.trimInSec);
      }
    }

    // Enforce seamless frame-0 lock on velocity-carried intra-stanza continuations
    if (shot.chainedFromPrev) {
      speedFactor = 1.0;
      transition = 'cut';
      transitionFrames = 0;
      trimInSec = 0;
    } else if (shot.lipSync) {
      // Enforce strict lip-sync preservation (zero speed distortion, zero incoming xfade overlap)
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
      // First shot cannot xfade from prior shot; cut/punch carry 0 xfade overlap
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
export async function sampleClipFrames(
  shots: Shot[],
  signal?: AbortSignal
): Promise<Sample[]> {
  if (signal?.aborted) throw new CancelledError();
  const dir = await mkdtemp(join(tmpdir(), 'rawchunks-ed-'));
  const results: Sample[] = new Array(shots.length);
  let cursor = 0;

  // Choose at most MAX_VISUAL_SAMPLES evenly spaced rendered shots for JPEG extraction
  const renderedIndices = shots
    .map((s, idx) => (s.clipUrl ? idx : -1))
    .filter((idx) => idx >= 0);
  const visualSet = new Set<number>();
  if (renderedIndices.length <= MAX_VISUAL_SAMPLES) {
    for (const idx of renderedIndices) visualSet.add(idx);
  } else {
    for (let k = 0; k < MAX_VISUAL_SAMPLES; k++) {
      const pos = Math.round((k * (renderedIndices.length - 1)) / (MAX_VISUAL_SAMPLES - 1));
      visualSet.add(renderedIndices[pos]);
    }
  }

  try {
    const worker = async () => {
      while (true) {
        if (signal?.aborted) throw new CancelledError();
        const i = cursor++;
        if (i >= shots.length) return;
        const shot = shots[i];
        const slotDurSec = Math.max(10, shot.endFrameIdx - shot.startFrameIdx) / FPS;

        if (!shot.clipUrl) {
          results[i] = {
            shotId: shot.id,
            durationSec: slotDurSec,
            slotDurSec: round3(slotDurSec),
            meanLuma: 0.5,
          };
          continue;
        }

        const needVisual = visualSet.has(i);
        const activeTake =
          (shot.activeTakeId ? shot.takes?.find((t) => t.id === shot.activeTakeId) : undefined) ??
          shot.takes?.find((t) => t.url === shot.clipUrl);
        const cachedDur = activeTake?.durationSec ?? shot.qa?.durationSec;
        const cachedLuma = activeTake?.meanLuma;
        const hasCachedThumbs = Boolean(activeTake?.startThumbB64 && activeTake?.midThumbB64);

        // Zero R2 download / zero FFmpeg when Gate A already cached duration, luma, and Producer thumbnails on Take!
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
            startJpeg: needVisual && activeTake?.startThumbB64 ? Buffer.from(activeTake.startThumbB64, 'base64') : undefined,
            midJpeg: needVisual && activeTake?.midThumbB64 ? Buffer.from(activeTake.midThumbB64, 'base64') : undefined,
          };
          continue;
        }

        const rawPath = join(dir, `clip_${i}.mp4`);
        const grayPath = join(dir, `g_${i}.raw`);
        const startJpgPath = join(dir, `s_${i}.jpg`);
        const midJpgPath = join(dir, `m_${i}.jpg`);

        try {
          await downloadClipToDisk(shot.clipUrl, shot.clipKey, rawPath, signal);
          const probe = await probeVideoStream(rawPath, signal);
          const dur = probe.durationSec > 0 ? probe.durationSec : shot.qa?.durationSec ?? slotDurSec;
          const tStart = Math.max(0, Math.min(Math.max(0, dur - 0.08), Math.min(0.25, dur * 0.15)));
          const tMid = Math.max(tStart + 0.05, Math.min(Math.max(0.05, dur - 0.08), dur * 0.5));

          let meanLuma = 0.5;
          let startJpeg: Buffer | undefined;
          let midJpeg: Buffer | undefined;

          try {
            const fc = needVisual
              ? `[0:v]split=3[vg][vs][vm];[vg]select='gte(t\\,${tMid.toFixed(3)})',scale=64:36,format=gray[og];[vs]select='gte(t\\,${tStart.toFixed(3)})',scale=320:180:force_original_aspect_ratio=decrease[os];[vm]select='gte(t\\,${tMid.toFixed(3)})',scale=320:180:force_original_aspect_ratio=decrease[om]`
              : `[0:v]select='gte(t\\,${tMid.toFixed(3)})',scale=64:36,format=gray[og]`;
            const args = [
              '-nostdin',
              '-hide_banner',
              '-loglevel',
              'error',
              '-y',
              '-i',
              rawPath,
              '-filter_complex',
              fc,
              '-map',
              '[og]',
              '-fps_mode',
              'vfr',
              '-frames:v',
              '1',
              '-f',
              'rawvideo',
              grayPath,
            ];
            if (needVisual) {
              args.push(
                '-map',
                '[os]',
                '-fps_mode',
                'vfr',
                '-frames:v',
                '1',
                '-q:v',
                '6',
                startJpgPath,
                '-map',
                '[om]',
                '-fps_mode',
                'vfr',
                '-frames:v',
                '1',
                '-q:v',
                '6',
                midJpgPath
              );
            }
            await runProcess('ffmpeg', args, 20_000, signal);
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
          await rm(rawPath, { force: true }).catch(() => { });
          await rm(grayPath, { force: true }).catch(() => { });
          await rm(startJpgPath, { force: true }).catch(() => { });
          await rm(midJpgPath, { force: true }).catch(() => { });
        }
      }
    };

    const workers = Math.min(SAMPLE_CONCURRENCY, Math.max(1, shots.length));
    await Promise.all(Array.from({ length: workers }, () => worker()));
    return results;
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => { });
  }
}

const PRODUCER_SYSTEM_INSTRUCTION = `You are a post-production film producer mounting rendered clips to a music track at 24fps.

You receive the musical score (BPM, sections, structural segments, strongest hits), Visual Bible, every shot's exact slot duration, measured clip duration, mean brightness (meanLuma 0..1), lip-sync status, user-locked approved flags, and sampled frames from the actual rendered clips.

Your job is to inspect the real footage and commit a tight, rhythmic, visually cohesive 24fps Edit Decision List via \`commit_edl\`:
- Cover EVERY shot ID in exact order.
- Never alter creative settings (transition, accent, trimInSec, speedFactor) on shots with approved: true.
- Never apply trimInSec > 0, speedFactor != 1.0, or incoming crossfade overlap (transitionFrames > 0) to shots with chainedFromPrev: true — frame 0 is pixel-continuous from the preceding shot.
- Never apply speedFactor != 1.0 or incoming crossfade overlap (transitionFrames > 0) to shots with lipSync: true; keep their alignedTrimSec + syncNudgeMs exact.
- For non-lip-sync shots that are slightly shorter than their slot (within ~10%), use a gentle speedFactor in [0.90, 0.99] so motion fills the slot smoothly instead of freezing on the final frame.
- Use \`trimInSec\` within available slack to land strong visual movement (` + '`motionPeakSec`' + `) cleanly onto musical drops/hits (` + '`primaryHitSec`' + `).
- Pick transitions (\`cut\`, \`punch\`, \`flash\`, \`whip\`, \`dissolve\`, \`fade\`) and exact integer 24fps \`transitionFrames\` (0 for cut/punch/shot-0, 2-12 for crossfades) plus accents (\`none\`, \`pulse\`, \`ramp\`, \`strobe\`) that fit the song's energy curve.
- Use subtle \`grade\` adjustments (\`brightness\` in [-0.12, 0.12], \`contrast\` in [0.88, 1.15], \`saturation\` in [0.85, 1.20]) ONLY when adjacent shots show jarring exposure or saturation jumps (compare \`meanLuma\` and the sampled frames) so the mounted cut reads as one cohesive film.
- Keep your summary crisp, plain language, 1-2 sentences, with no technical jargon or markdown formatting.`;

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
              transition: { type: 'string', enum: ['cut', 'flash', 'whip', 'punch', 'dissolve', 'fade'] },
              transitionFrames: { type: 'integer', description: 'Integer 24fps overlap frames (0 for cut/punch/lipSync/first shot).' },
              accent: { type: 'string', enum: ['none', 'pulse', 'ramp', 'strobe'] },
              grade: {
                type: 'object',
                properties: {
                  brightness: { type: 'number' },
                  contrast: { type: 'number' },
                  saturation: { type: 'number' },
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

export interface PlanEdlOptions {
  wip: Wip;
  score: Score;
  instruction?: string;
  useProducer?: boolean;
  emit: (event: AgentEvent) => void;
  signal?: AbortSignal;
}

/**
 * Dedicated Producer sub-agent: inspects rendered clips and produces a validated 24fps EDL.
 */
export async function planEdl(opts: PlanEdlOptions): Promise<{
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

  const samples = await sampleClipFrames(shots, signal);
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

  let prevId: string | undefined;
  let nextInput: unknown = inputBlocks;
  let committed: Edl | null = null;

  for (let turn = 0; turn < 2; turn++) {
    if (signal?.aborted) throw new CancelledError();
    const payload: Record<string, unknown> = {
      model: PRODUCER_MODEL,
      system_instruction: PRODUCER_SYSTEM_INSTRUCTION,
      tools: PRODUCER_TOOLS,
      input: nextInput,
      generation_config: {
        thinking_level: 'low',
        thinking_summaries: 'auto',
        tool_choice: { allowed_tools: { mode: 'any', tools: ['commit_edl'] } },
      },
    };
    if (prevId) payload.previous_interaction_id = prevId;

    const res = await streamInteraction(
      payload,
      (thought) => emit({ type: 'thought', text: thought }),
      signal
    );
    if (signal?.aborted) throw new CancelledError();
    if (res.id) prevId = res.id;

    const call = res.calls.find((c) => c.name === 'commit_edl');
    if (!call) {
      nextInput = [{ type: 'text', text: 'Call commit_edl with one validated cut entry for every shot in order.' }];
      continue;
    }

    const args = call.arguments ?? {};
    const checked = validateEdl({
      rawCuts: args.cuts,
      shots,
      clipDurations,
      existingEdlRev: wip.edl?.rev ?? 0,
      summary: typeof args.summary === 'string' ? args.summary : undefined,
    });

    if (checked.ok) {
      committed = checked.edl;
      break;
    }

    nextInput = [
      {
        type: 'function_result',
        name: call.name,
        call_id: call.id,
        is_error: true,
        result: [{ type: 'text', text: JSON.stringify({ ok: false, errors: checked.errors.slice(0, 12) }) }],
      },
    ];
  }

  if (!committed) {
    throw new Error('Producer could not lock a valid cut list. Please retry.');
  }

  emit({
    type: 'step',
    stepId: 'producer-edl',
    status: 'done',
    label: `Edit Decision List ready (${committed.cuts.length} cuts)`,
  });

  return { edl: committed, clipDurations };
}
