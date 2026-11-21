import type { Board } from './sketchboard.js';

/**
 * Canonical Genie 4 (`models/genie-4`) real-time transition physics,
 * ~2-minute act partitioning, lead-time compilation, and plan validation.
 */

export type Key =
  | 'key_w'
  | 'key_a'
  | 'key_s'
  | 'key_d'
  | 'arrow_up'
  | 'arrow_down'
  | 'arrow_left'
  | 'arrow_right';

export const VALID_KEYS: ReadonlySet<string> = new Set<Key>([
  'key_w',
  'key_a',
  'key_s',
  'key_d',
  'arrow_up',
  'arrow_down',
  'arrow_left',
  'arrow_right',
]);

export const TIMING = {
  /** Target output frame rate for mastered H.264 MP4s (24 fps). */
  fps: 24,
  stepFrames: 4,
  stepMs: 1000 / 6,
  /** Empirically measured `world_setup` -> Frame 1 warmup (~3.5-4.5s). */
  setupLeadSec: 5.5,
  /** Mid-session live prompt hot-swap lead via standby deck `world_setup`. */
  steerLeadSec: 4.5,
  impulseRepeats: 1,
  impulseIntervalMs: 0,
  steerCooldownSec: 6.0,
  /** Native `user_action` (WASD / Arrow) visual uptake latency (0.2-0.5s). */
  actionLeadSec: 0.35,
  /** Maximum hold duration for any single `user_action` key to avoid monotonous straight-line locks. */
  maxActionHoldSec: 3.5,
  /** Real empirical `models/genie-4` v1beta hard session cap (`184,320` video tokens ≈ 30s). */
  hardCapSec: 30,
  /** Musical scene duration bounds: every scene is 14-24s so NO session ever hits the 30s cutoff. */
  actMinSec: 14,
  actTargetSec: 20,
  actMaxSec: 24,
  /** Pre-warm standby deck 5.5s before `cutSec` so Frame 1 is decoded & waiting to swap right on beat. */
  prewarmLeadSec: 5.5,
  /** Brief camera settle before capturing `reference_image` on continuity transitions. */
  stabilizeLeadSec: 1.5,
  /** Crisp cinematic crossfade duration between scenes (600ms). */
  crossfadeMs: 600,
  /** Final scene safety margin. */
  finalActCutoffSec: 2.0,
  /** WebRTC SCTP safe JPEG ceiling (< 48 KB raw -> < 64 KB base64 JSON). */
  maxSeedBytes: 46_000,
} as const;

export interface Segment {
  label: string;
  startSec: number;
  endSec: number;
  energy: number;
}

export interface Window {
  startSec: number;
  endSec: number;
  energy: number;
  slope: number;
}

export interface Slot {
  index: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  /** Seconds on song clock when next act pre-warm starts (null on final act). */
  captureSec: number | null;
  /** Seconds on song clock when camera motion calms before capture (null on final act). */
  stabilizeSec: number | null;
  /** Seconds on song clock when crossfade to next act completes (null on final act). */
  cutSec: number | null;
  /** Whether this act seeds from the previous act's captured live frame. */
  usesReferenceFrame: boolean;
}

export interface Act {
  index: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  captureSec: number | null;
  stabilizeSec: number | null;
  cutSec: number | null;
  /** True only when this scene continues inside the same location via `reference_image`. */
  usesReferenceFrame: boolean;
  /** `'cut'` launches a bold new location/shot in the same visual medium; `'continue'` seeds from previous frame. */
  transition: 'open' | 'cut' | 'continue';
  worldPrompt: string;
  continuityNote?: string;
}

export interface Cue {
  id: string;
  actIndex: number;
  kind: 'input' | 'action';
  /** Target musical/lyrical moment on the song clock (seconds). */
  targetSec: number;
  /** Pre-compensated dispatch time on the song clock (seconds, before live RTT/2 adjustment). */
  fireSec: number;
  /** Optional scene note / text prompt. */
  prompt?: string;
  /** Native movement/look key for `kind === 'action'`. */
  key?: Key;
  /** Hold duration for `kind === 'action'` (`key_down` -> `key_up`). */
  durationSec?: number;
  /** Musical/lyrical anchor explaining why this cue hits at `targetSec`. */
  reason: string;
}

export interface DraftAct {
  index: number;
  worldPrompt: string;
  transition?: 'open' | 'cut' | 'continue';
  continuityNote?: string;
}

export interface DraftCue {
  kind: 'input' | 'action';
  targetSec: number;
  prompt?: string;
  key?: string;
  durationSec?: number;
  reason?: string;
}

export interface Plan {
  songId: string;
  title: string;
  durationSec: number;
  bpm: number;
  acts: Act[];
  cues: Cue[];
  timing: typeof TIMING;
}

export interface Validation {
  valid: boolean;
  errors: string[];
  plan?: Plan;
}

const DISALLOWED_VISUAL_PHRASES: ReadonlyArray<{ pattern: RegExp; reason: string }> = [
  {
    pattern: /\b(?:hard\s+cut|jump\s+cut|quick\s+cuts?|cut\s+to\s+(?:an?\s+)?(?:aerial|wide|close|drone|shot)|montage|split\s+screen)\b/i,
    reason: 'Hard camera cuts/montages fracture Genie 4 spatial continuity; use continuous in-world physical transitions.',
  },
  {
    pattern: /\b(?:soundtrack|background\s+music|synthwave\s+score|orchestral\s+score|musical\s+score|bass\s+drop\s+audio|engine\s+hum|deep\s+rumble|jet\s+roar)\b/i,
    reason: 'Soundtrack and narrowband drone words are rewritten by Genie 4 and distort visuals (native audio is muted); keep prompts purely visual.',
  },
  {
    pattern: /\bAudio\s*:/i,
    reason: 'Omit `Audio:` clauses; Genie 4 audio is muted and stripped so the Rawchunks track carries 100% of the sound.',
  },
];

const MEDIUM_CONTRADICTIONS: Readonly<Record<string, { forbidden: RegExp; hint: string }>> = {
  'anime-cel': {
    forbidden: /\b(?:live-action|photorealistic|arri\s+alexa|35mm\s+(?:live-action|film|cinema|anamorphic)|16mm\s+(?:documentary|film)|camcorder|vhs\s+footage)\b/i,
    hint: 'Sketchboard chose `anime-cel` (hand-painted 2D anime); remove live-action/photorealistic film stock terms.',
  },
  'graphic-illustration': {
    forbidden: /\b(?:live-action|photorealistic|arri\s+alexa|35mm\s+(?:live-action|film|cinema|anamorphic)|16mm\s+(?:documentary|film)|camcorder)\b/i,
    hint: 'Sketchboard chose `graphic-illustration`; remove live-action/photorealistic camera terms.',
  },
  'oil-impasto': {
    forbidden: /\b(?:live-action|photorealistic|arri\s+alexa|camcorder|vhs\s+footage|anime\s+cel)\b/i,
    hint: 'Sketchboard chose `oil-impasto`; keep prompts grounded in living oil paint rather than live-action/VHS/anime.',
  },
  'stop-motion-miniature': {
    forbidden: /\b(?:live-action|photorealistic\s+street|anime\s+cel|3d\s+cgi)\b/i,
    hint: 'Sketchboard chose `stop-motion-miniature`; keep prompts grounded in physical handcrafted miniatures.',
  },
  'photorealistic-cinema': {
    forbidden: /\b(?:anime|cel-shaded|cartoon|oil\s+painting|impasto\s+brushstrokes|stop-motion\s+clay|video\s+game)\b/i,
    hint: 'Sketchboard chose `photorealistic-cinema`; remove cartoon, anime, oil-painting, or video-game terms.',
  },
  'raw-documentary': {
    forbidden: /\b(?:anime|cel-shaded|cartoon|oil\s+painting|impasto\s+brushstrokes|stop-motion\s+clay|video\s+game)\b/i,
    hint: 'Sketchboard chose `raw-documentary`; remove stylized cartoon, anime, or painting terms.',
  },
  'nature-cinema': {
    forbidden: /\b(?:anime|cel-shaded|cartoon|oil\s+painting|impasto\s+brushstrokes|video\s+game)\b/i,
    hint: 'Sketchboard chose `nature-cinema`; keep prompts grounded in photorealistic nature cinematography.',
  },
  'analog-tape': {
    forbidden: /\b(?:anime|cel-shaded|cartoon|oil\s+painting|impasto\s+brushstrokes|3d\s+cgi)\b/i,
    hint: 'Sketchboard chose `analog-tape`; keep prompts grounded in authentic vintage camera/tape footage.',
  },
  'surreal-photoreal': {
    forbidden: /\b(?:anime|cel-shaded|cartoon|oil\s+painting|impasto\s+brushstrokes|video\s+game)\b/i,
    hint: 'Sketchboard chose `surreal-photoreal`; keep prompts photorealistic live-action without cartoon/anime terms.',
  },
};

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

/**
 * Splits a song of arbitrary duration into musical Genie 4 scenes strictly <= `TIMING.actMaxSec` (24s,
 * safely beneath Google's empirical ~30s / 184,320-token session ceiling), snapping every cut boundary
 * to the strongest musical section boundary or waveform energy surge/valley inside `[actMinSec, actMaxSec]`.
 */
export function partitionActs(
  durationSec: number,
  sections: readonly Segment[],
  energy: readonly Window[]
): Slot[] {
  const total = Math.max(10, Number.isFinite(durationSec) ? durationSec : 120);
  if (total <= TIMING.actMaxSec) {
    return [
      {
        index: 0,
        startSec: 0,
        endSec: round2(total),
        durationSec: round2(total),
        captureSec: null,
        stabilizeSec: null,
        cutSec: null,
        usesReferenceFrame: false,
      },
    ];
  }

  const cuts: number[] = [];
  let cursor = 0;

  while (total - cursor > TIMING.actMaxSec) {
    const remaining = total - cursor;
    const minCut = cursor + TIMING.actMinSec;
    const maxCut = Math.min(cursor + TIMING.actMaxSec, total - 8);
    if (maxCut <= minCut) {
      cuts.push(round2(cursor + remaining / 2));
      break;
    }
    const idealCut =
      remaining <= TIMING.actMaxSec * 1.85
        ? Math.min(maxCut, Math.max(minCut, cursor + remaining / 2))
        : cursor + TIMING.actTargetSec;

    let bestCut = Math.min(maxCut, Math.max(minCut, idealCut));
    let bestScore = -Infinity;

    // Candidate 1: exact musical stanza / section boundaries
    for (const sec of sections) {
      if (sec.startSec >= minCut && sec.startSec <= maxCut) {
        const distPenalty = Math.abs(sec.startSec - idealCut) * 0.12;
        const score = 4.0 - distPenalty;
        if (score > bestScore) {
          bestScore = score;
          bestCut = sec.startSec;
        }
      }
    }

    // Candidate 2: waveform energy transitions (surges or valleys) inside the allowed scene band
    for (const w of energy) {
      const mid = (w.startSec + w.endSec) / 2;
      if (mid >= minCut && mid <= maxCut) {
        const distPenalty = Math.abs(mid - idealCut) * 0.1;
        const contrastBonus = Math.abs(w.slope) * 2.4;
        const score = 1.5 + contrastBonus - distPenalty;
        if (score > bestScore) {
          bestScore = score;
          bestCut = mid;
        }
      }
    }

    const snapped = round2(Math.min(maxCut, Math.max(minCut, bestCut)));
    cuts.push(snapped);
    cursor = snapped;
  }

  const boundaries = [0, ...cuts, round2(total)];
  const slots: Slot[] = [];
  for (let i = 0; i < boundaries.length - 1; i++) {
    const startSec = boundaries[i];
    const endSec = boundaries[i + 1];
    const isLast = i === boundaries.length - 2;
    const cutSec = isLast ? null : endSec;
    const captureSec = cutSec !== null ? round2(Math.max(startSec + 4, cutSec - TIMING.prewarmLeadSec)) : null;
    const stabilizeSec =
      captureSec !== null ? round2(Math.max(startSec + 2, captureSec - TIMING.stabilizeLeadSec)) : null;

    slots.push({
      index: i,
      startSec,
      endSec,
      durationSec: round2(endSec - startSec),
      captureSec,
      stabilizeSec,
      cutSec,
      // Default false (fresh location cut per musical chapter); Director can opt into 'continue' when staying in-place
      usesReferenceFrame: false,
    });
  }

  return slots;
}

/**
 * Validates Director acts & cues against Genie 4 rules and compiles exact
 * lead-time-compensated `fireSec` timestamps.
 */
export function compilePlan(params: {
  songId: string;
  title: string;
  durationSec: number;
  bpm: number;
  slots: readonly Slot[];
  acts: readonly DraftAct[];
  cues: readonly DraftCue[];
  board?: Board | null;
}): Validation {
  const errors: string[] = [];
  const { slots, board } = params;

  if (!Array.isArray(params.acts) || params.acts.length !== slots.length) {
    errors.push(
      `Expected exactly ${slots.length} act(s) matching the partitioned timeline (${slots
        .map((s) => `Act ${s.index}: ${s.startSec}s-${s.endSec}s`)
        .join(', ')}), received ${Array.isArray(params.acts) ? params.acts.length : 0}.`
    );
  }

  if (board && board.seams.length > 0 && Array.isArray(params.acts) && board.seams.length !== slots.length - 1) {
    errors.push(
      `Sketchboard declares ${board.seams.length} seam(s) but timeline requires ${slots.length} scenes (${slots.length - 1} transitions).`
    );
  }

  const mediumGuard = board?.medium ? MEDIUM_CONTRADICTIONS[board.medium] : undefined;

  const compiledActs: Act[] = [];
  for (const slot of slots) {
    const draft = params.acts?.find((a) => a.index === slot.index) ?? params.acts?.[slot.index];
    const prompt = String(draft?.worldPrompt || '').replace(/\*+/g, '').trim();
    if (prompt.length < 40) {
      errors.push(`Scene ${slot.index} worldPrompt is too short (${prompt.length} chars); write a vivid, physically grounded Genie 4 scene description (>= 40 chars).`);
    }
    if (prompt.length > 900) {
      errors.push(`Scene ${slot.index} worldPrompt exceeds 900 chars; keep it concise and physically concrete.`);
    }
    for (const rule of DISALLOWED_VISUAL_PHRASES) {
      if (rule.pattern.test(prompt)) {
        errors.push(`Scene ${slot.index} worldPrompt violation: ${rule.reason}`);
      }
    }
    if (mediumGuard && mediumGuard.forbidden.test(prompt)) {
      errors.push(`Scene ${slot.index} worldPrompt medium contradiction: ${mediumGuard.hint}`);
    }
    const transition: 'open' | 'cut' | 'continue' =
      slot.index === 0 ? 'open' : draft?.transition === 'continue' ? 'continue' : 'cut';
    const usesReferenceFrame = transition === 'continue';
    if (usesReferenceFrame && !draft?.continuityNote?.trim()) {
      errors.push(`Scene ${slot.index} uses transition="continue"; include a continuityNote describing what carries forward from Scene ${slot.index - 1}.`);
    }
    compiledActs.push({
      ...slot,
      usesReferenceFrame,
      transition,
      worldPrompt: prompt,
      continuityNote: draft?.continuityNote?.trim() || undefined,
    });
  }

  const rawCues = Array.isArray(params.cues) ? params.cues : [];
  if (rawCues.length === 0) {
    errors.push('Provide expressive camera movement cues (`kind="action"`) aligned to the scenes and musical dynamics.');
  }

  const compiledCues: Cue[] = [];
  const sortedDrafts = [...rawCues].sort((a, b) => Number(a.targetSec) - Number(b.targetSec));

  for (let i = 0; i < sortedDrafts.length; i++) {
    const c = sortedDrafts[i];
    const targetSec = Number(c.targetSec);
    if (!Number.isFinite(targetSec) || targetSec < 0 || targetSec > params.durationSec + 0.5) {
      errors.push(`Cue #${i + 1} has out-of-range targetSec (${c.targetSec}); song duration is ${params.durationSec}s.`);
      continue;
    }

    const slot =
      slots.find((s) => targetSec >= s.startSec && (targetSec < s.endSec || s.index === slots.length - 1)) ??
      slots[slots.length - 1];

    if (c.kind === 'input') {
      const prompt = String(c.prompt || '').replace(/\*+/g, '').trim();
      if (prompt.length < 8) {
        errors.push(`Input cue at ${targetSec}s requires a concrete visual description (>= 8 chars).`);
        continue;
      }
      for (const rule of DISALLOWED_VISUAL_PHRASES) {
        if (rule.pattern.test(prompt)) {
          errors.push(`Input cue at ${targetSec}s violation: ${rule.reason}`);
        }
      }
      const fireSec = round2(Math.max(slot.startSec + 0.5, targetSec - TIMING.steerLeadSec));
      if (slot.stabilizeSec !== null && fireSec >= slot.stabilizeSec && fireSec <= slot.endSec) {
        errors.push(
          `Input cue at ${targetSec}s (fires ${fireSec}s) falls inside Scene ${slot.index} rollover capture freeze [${slot.stabilizeSec}s..${slot.endSec}s].`
        );
        continue;
      }
      if (slot.cutSec === null && targetSec > slot.endSec - TIMING.finalActCutoffSec) {
        errors.push(
          `Input cue at ${targetSec}s falls inside the final ${TIMING.finalActCutoffSec}s cutoff (${round2(
            slot.endSec - TIMING.finalActCutoffSec
          )}s..${slot.endSec}s) of the last scene.`
        );
        continue;
      }
      compiledCues.push({
        id: `cue-${slot.index}-${compiledCues.length + 1}`,
        actIndex: slot.index,
        kind: 'input',
        targetSec: round2(targetSec),
        fireSec,
        prompt,
        reason: String(c.reason || '').trim() || `Aligned to ${round2(targetSec)}s`,
      });
    } else if (c.kind === 'action') {
      const key = String(c.key || '').trim() as Key;
      if (!VALID_KEYS.has(key)) {
        errors.push(
          `Action cue at ${targetSec}s uses unsupported key "${c.key}". Use only trained Genie 4 keys: key_w, key_a, key_s, key_d, arrow_up, arrow_down, arrow_left, arrow_right.`
        );
        continue;
      }
      const durationSec = round2(Math.max(0.25, Math.min(TIMING.maxActionHoldSec, Number(c.durationSec) || 1.8)));
      const fireSec = round2(Math.max(slot.startSec + 0.1, targetSec - TIMING.actionLeadSec));
      const clampedEnd = slot.stabilizeSec !== null ? Math.min(fireSec + durationSec, slot.stabilizeSec) : Math.min(fireSec + durationSec, slot.endSec);
      const effectiveDuration = round2(clampedEnd - fireSec);
      if (effectiveDuration < 0.2) {
        continue;
      }
      compiledCues.push({
        id: `cue-${slot.index}-${compiledCues.length + 1}`,
        actIndex: slot.index,
        kind: 'action',
        targetSec: round2(targetSec),
        fireSec,
        key,
        durationSec: effectiveDuration,
        reason: String(c.reason || '').trim() || `Camera/motion at ${round2(targetSec)}s`,
      });
    } else {
      errors.push(`Cue #${i + 1} has invalid kind "${String((c as any).kind)}"; use "action" or "input".`);
    }
  }

  // Enforce >= steerCooldownSec spacing between any optional input cues within the same scene
  const lastInputFireByAct = new Map<number, number>();
  for (const cue of compiledCues) {
    if (cue.kind !== 'input') continue;
    const prev = lastInputFireByAct.get(cue.actIndex);
    if (prev !== undefined && cue.fireSec - prev < TIMING.steerCooldownSec - 0.05) {
      errors.push(
        `Input cue "${cue.prompt?.slice(0, 48)}" at target ${cue.targetSec}s is too close to the previous input cue in Scene ${cue.actIndex}; keep >= ${TIMING.steerCooldownSec}s spacing.`
      );
    }
    lastInputFireByAct.set(cue.actIndex, cue.fireSec);
  }

  // Ensure scene prompts actually vary across chapters (never copy-paste the exact same scene!)
  const uniquePrompts = new Set(compiledActs.map((a) => a.worldPrompt.toLowerCase()));
  if (compiledActs.length > 1 && uniquePrompts.size < compiledActs.length) {
    errors.push('Every scene must have a distinct worldPrompt evolving the setting, framing, lighting, or action — do not repeat identical scene prompts.');
  }

  if (errors.length > 0) {
    return { valid: false, errors };
  }

  return {
    valid: true,
    errors: [],
    plan: {
      songId: params.songId,
      title: params.title,
      durationSec: round2(params.durationSec),
      bpm: params.bpm,
      acts: compiledActs,
      cues: compiledCues,
      timing: TIMING,
    },
  };
}

export function getTimingLibraryContext(): string {
  return [
    'Genie 4 Real-Time Multi-Scene Physics (Empirically Verified):',
    `- Output stream: 1280x720 (16:9), native audio MUTED.`,
    `- Hard session ceiling: ~${TIMING.hardCapSec}s per interaction (184,320 video tokens). Every song is partitioned into distinct ${TIMING.actMinSec}-${TIMING.actMaxSec}s musical scenes snapped to stanzas & energy shifts.`,
    `- Scene transitions: Standby deck pre-warms ${TIMING.prewarmLeadSec}s before cutSec (~3.5-4.0s warmup) and dissolves (${TIMING.crossfadeMs}ms) RIGHT ON THE BEAT.`,
    `- Dramatic scene changes come from each scene's distinct \`worldPrompt\` (\`transition="cut"\` for new locations/chapters; \`transition="continue"\` with \`reference_image\` only when staying inside the same physical room/street).`,
    `- Within each scene, expressive native camera keys (\`kind="action"\`, hold 0.6-${TIMING.maxActionHoldSec}s, onset ~${TIMING.actionLeadSec}s) choreograph pans, tilts, lateral parallax, and pull-backs.`,
  ].join('\n');
}
