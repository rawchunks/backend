import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  buildNormalizeFilterGraph,
  buildVideoProfile,
  joinSegmentsFfmpeg,
  normalizeSegmentFfmpeg,
  xfadeSpec,
} from '../../agents/director/assemble.js';
import { approveConcept } from '../../agents/director/concepts.js';
import { serializeSingleSectionContext, serializeWorldOverview } from '../../agents/director/context.js';
import { computeLumaStdDevFromGray } from '../../agents/director/critic.js';
import { probeVideoStream, runFfmpeg } from '../../agents/director/media.js';
import { validateEdl } from '../../agents/director/producer.js';
import {
  buildConceptsInstruction,
  buildSectionInstruction,
  STORYBOARD_TOOLS,
} from '../../agents/director/prompts.js';
import { framesForDuration, WARM_LTX_FRAMES } from '../../agents/director/rhythm.js';
import {
  GENRE_SKILLS,
  getGenreSkill,
  getProducerSkill,
  getStorySkill,
  getStyleSkill,
  resolveGenreSkill,
} from '../../agents/director/skills.js';
import { createIdleWip } from '../../agents/director/state.js';
import type { Plan, Score, Shot, Transition } from '../../agents/director/types.js';
import {
  DEFAULT_VIDEO_STYLE,
  GENRE_CATEGORIES,
  isValidVideoStyle,
  MAX_CONCEPT_STYLES,
  normalizeVideoStyles,
  VIDEO_STYLE_CATEGORIES,
  VIDEO_STYLE_IDS,
} from '../../options/catalog.js';

describe('Video Director Styles, Genres, Harness & FFmpeg Finishing', () => {
  it('enforces symmetrical 6x6 = 36 style catalog and unbiased AUTO default', () => {
    expect(DEFAULT_VIDEO_STYLE).toBe('auto');
    expect(isValidVideoStyle('auto')).toBe(true);
    expect(isValidVideoStyle('nonexistent-style')).toBe(false);
    expect(VIDEO_STYLE_CATEGORIES).toHaveLength(6);

    const allIds: string[] = [];
    for (const cat of VIDEO_STYLE_CATEGORIES) {
      expect(cat.tags).toHaveLength(6);
      for (const tag of cat.tags) {
        allIds.push(tag.id);
        expect(isValidVideoStyle(tag.id)).toBe(true);
        const sheet = getStyleSkill(tag.id);
        expect(sheet.length).toBeGreaterThan(300);
        expect(sheet).toContain('## Medium & Optical Surface');
        expect(sheet).toContain('## Framing & Camera Grammar');
        expect(sheet).toContain('## Lighting & Color Architecture');
        expect(sheet).toContain('## FLUX 3 Still Craft');
        expect(sheet).toContain('## LTX-2.5 Motion Cadence');
        // Zero Pink-Elephant negative bans and zero 24fps-hostile stepped/boil/empty-paper directives
        const low = sheet.toLowerCase();
        expect(low).not.toContain('no warping');
        expect(low).not.toContain('without artifacts');
        expect(low).not.toContain('do not write');
        expect(low).not.toContain('never say');
        expect(low).not.toContain('12fps');
        expect(low).not.toContain('10–12fps');
        expect(low).not.toContain('on twos');
        expect(low).not.toContain('pen-boil');
        expect(low).not.toContain('texture boil');
        expect(low).not.toContain('huge open paper');
      }
    }
    expect(new Set(allIds).size).toBe(36);
    expect(VIDEO_STYLE_IDS.size).toBe(36);

    // AUTO injects 0 style files and 0 hardcoded style-axis lists
    expect(getStyleSkill('auto')).toBe('');
    expect(getStyleSkill(undefined)).toBe('');
    expect(getStyleSkill('unknown')).toBe('');

    const autoPrompt = buildConceptsInstruction(['Pop'], []);
    expect(autoPrompt).not.toContain('Selected Visual Style Slot Mandate');
    expect(autoPrompt).not.toContain('Lived-in everyday naturalism');
    expect(autoPrompt).not.toContain('Tactile analog, period');

    // 1 selected style -> Concept 1 mandatory, Concepts 2 & 3 AUTO
    const oneStylePrompt = buildConceptsInstruction(['Pop'], ['gouache']);
    expect(oneStylePrompt).toContain('Selected Visual Style Slot Mandate');
    expect(oneStylePrompt).toContain('Concept 1 (`options[0]`) — Mandatory Style: Gouache (`gouache`)');
    expect(oneStylePrompt).toContain('Visual Style — Gouache');
    expect(oneStylePrompt).toContain('Concept 2 (`options[1]`) — AUTO (Director Choice)');
    expect(oneStylePrompt).toContain('Concept 3 (`options[2]`) — AUTO (Director Choice)');

    // 2 selected styles -> Concept 1 & 2 mandatory, Concept 3 AUTO
    const twoStylePrompt = buildConceptsInstruction(['Pop'], ['anime', 'clay']);
    expect(twoStylePrompt).toContain('Concept 1 (`options[0]`) — Mandatory Style: Modern Anime (`anime`)');
    expect(twoStylePrompt).toContain('Concept 2 (`options[1]`) — Mandatory Style: Claymation (`clay`)');
    expect(twoStylePrompt).toContain('Concept 3 (`options[2]`) — AUTO (Director Choice)');

    // 3 selected styles -> all 3 slots locked 1-to-1
    const threeStylePrompt = buildConceptsInstruction(['Pop'], ['stickmen', 'anime', 'neo-noir']);
    expect(threeStylePrompt).toContain('Concept 1 (`options[0]`) — Mandatory Style: Stickmen (`stickmen`)');
    expect(threeStylePrompt).toContain('Concept 2 (`options[1]`) — Mandatory Style: Modern Anime (`anime`)');
    expect(threeStylePrompt).toContain('Concept 3 (`options[2]`) — Mandatory Style: Neo-Noir (`neo-noir`)');
    expect(threeStylePrompt).not.toContain('AUTO (Director Choice)');

    expect(MAX_CONCEPT_STYLES).toBe(3);
    expect(normalizeVideoStyles(['auto', 'anime', 'anime', 'clay', 'noir', 'gouache'])).toEqual([
      'anime',
      'clay',
      'noir',
    ]);
  });

  it('snaps standard shot durations to pre-warmed CUDA Graph buckets, catches blank frames, and locks approved concept style', () => {
    for (const sec of [2.4, 3.0, 3.3, 4.0, 4.5, 5.0, 5.5, 6.2]) {
      const f = framesForDuration(sec);
      expect((WARM_LTX_FRAMES as readonly number[]).includes(f), `frames=${f} for ${sec}s should be warm`).toBe(true);
    }
    expect(framesForDuration(3.0)).toBe(81);
    expect(framesForDuration(4.0)).toBe(105);
    expect(framesForDuration(5.0)).toBe(129);
    expect(framesForDuration(6.3)).toBe(153);
    expect(framesForDuration(7.5)).toBe(185);

    const frameBytes = 64 * 36;
    const blankFrames = Buffer.alloc(frameBytes * 12, 200);
    expect(computeLumaStdDevFromGray(blankFrames)).toBeLessThan(0.025);

    const inkFrames = Buffer.alloc(frameBytes * 12, 210);
    for (let f = 0; f < 12; f++) {
      for (let p = 0; p < 300; p++) inkFrames[f * frameBytes + p] = 20;
    }
    expect(computeLumaStdDevFromGray(inkFrames)).toBeGreaterThan(0.15);

    const prof720 = buildVideoProfile('720p', 175);
    expect(prof720.crf).toBe(23);
    expect(prof720.maxBitrateKbps).toBe(2800);
    expect(prof720.gopFrames).toBe(24);

    const wip = createIdleWip('song-style-lock', '720p');
    wip.styles = ['stickmen', 'anime', 'neo-noir'];
    wip.concepts = {
      options: [
        {
          id: 'c-1',
          title: 'Doodle World',
          tagline: 'Ink stickman journey',
          style: 'stickmen',
          bible: { concept: 'c', look: 'l', palette: 'p', lens: 'le', lighting: 'li', motif: 'm' },
          sectionArcs: [],
          assets: [],
          openingPrompt: 'opener',
          openingFrame: null,
        },
        {
          id: 'c-2',
          title: 'Neon Rain',
          tagline: 'Anamorphic nocturnal chase',
          style: 'neo-noir',
          bible: { concept: 'c2', look: 'l2', palette: 'p2', lens: 'le2', lighting: 'li2', motif: 'm2' },
          sectionArcs: [],
          assets: [],
          openingPrompt: 'opener2',
          openingFrame: null,
        },
      ],
      editsUsed: 0,
      maxFreeEdits: 3,
      messages: [],
    };
    const minimalScore: Score = {
      songId: 'song-style-lock',
      title: 'Test',
      prompt: 'Test',
      genres: ['Pop'],
      mood: [],
      production: [],
      vocal: [],
      bpm: 120,
      pulseBpm: 120,
      meter: 4,
      durationSec: 12,
      beats: [],
      bars: [],
      hits: [],
      segments: [],
      sections: [{ id: 'sec-1', label: 'Verse', tags: [], cues: [], startSec: 0, endSec: 12, startBar: 0, endBar: 4, energy: 0.5, lyrics: [] }],
    };
    approveConcept(wip, minimalScore, 'c-2');
    expect(wip.style).toBe('neo-noir');
    expect(wip.styles).toEqual(['neo-noir']);
  });

  it('maps every catalog genre tag deterministically and loads at most 1 genre sheet', () => {
    expect(GENRE_SKILLS).toHaveLength(12);
    for (const cat of GENRE_CATEGORIES) {
      for (const tag of cat.tags) {
        const resolved = resolveGenreSkill([tag.id]);
        expect(resolved, `Unmapped catalog genre tag: ${tag.id}`).not.toBeNull();
        expect(getGenreSkill([tag.id]).length).toBeGreaterThan(200);
      }
    }

    // SkillClash immunity: multiple genres load ONLY the first matched sheet
    const single = getGenreSkill(['Hip-Hop', 'Rock', 'Jazz']);
    expect(single).toContain('Hip-Hop');
    expect(single).not.toContain('Visual Genre — Jazz');
    expect(getGenreSkill(['UnmappedCustomGenre'])).toBe('');
  });

  it('loads story and edit skills and excludes critic rubric from read_skill', () => {
    expect(getStorySkill().length).toBeGreaterThan(300);
    expect(getProducerSkill().length).toBeGreaterThan(300);

    const readSkillTool = STORYBOARD_TOOLS.find((t) => t.name === 'read_skill') as any;
    expect(readSkillTool.parameters.properties.skill.enum).toEqual(['flux', 'video', 'story']);

    const secInst = buildSectionInstruction(['Jazz'], 'noir');
    expect(secInst).toContain('Storytelling');
    expect(secInst).toContain('Visual Style — Film Noir');
  });

  it('adds deterministic acoustic centroidHz/hitDensity and section handoffs without altering vocal/tag context', () => {
    const score: Score = {
      songId: 'song-1',
      title: 'Night Drive',
      prompt: 'Midnight synthwave duet',
      genres: ['Synthwave'],
      mood: ['Melancholic'],
      production: ['Analog Warmth'],
      vocal: ['Female Vocals', 'Male Vocals'],
      bpm: 112,
      pulseBpm: 112,
      meter: 4,
      keyScale: 'A minor',
      vocalLanguage: 'en',
      durationSec: 16,
      beats: [{ index: 0, bar: 0, beatInBar: 0, t: 0, strength: 1 }],
      bars: [
        { index: 0, startSec: 0, endSec: 8, energy: 0.4, centroidHz: 1420, bandwidthHz: 800, flatness: 0.1, chroma: [] },
        { index: 1, startSec: 8, endSec: 16, energy: 0.85, centroidHz: 3150, bandwidthHz: 1200, flatness: 0.2, chroma: [] },
      ],
      hits: [
        { t: 1.0, strength: 0.7 },
        { t: 9.0, strength: 0.8 },
        { t: 10.0, strength: 0.9 },
        { t: 11.0, strength: 0.75 },
      ],
      segments: [0, 8],
      tags: ['Synthwave', 'Female Vocals', 'Male Vocals'],
      vocalCast: {
        mode: 'duet',
        vocalists: [
          { id: 'v1', gender: 'female', confidence: 0.95, f0MedianHz: 245, lineCount: 4, isPrimary: true },
          { id: 'v2', gender: 'male', confidence: 0.91, f0MedianHz: 128, lineCount: 2, isPrimary: false },
        ],
      },
      sections: [
        {
          id: 'sec-1',
          label: 'Verse 1',
          tags: ['Verse', 'Intimate'],
          cues: [],
          startSec: 0,
          endSec: 8,
          startBar: 0,
          endBar: 1,
          energy: 0.4,
          lyrics: [
            { text: 'Headlights on wet stone', startSec: 1, endSec: 4, vocalistId: 'v1', gender: 'female', role: 'lead', f0MedianHz: 245 },
          ],
        },
        {
          id: 'sec-2',
          label: 'Chorus',
          tags: ['Chorus', 'Anthemic'],
          cues: [],
          startSec: 8,
          endSec: 16,
          startBar: 1,
          endBar: 2,
          energy: 0.85,
          lyrics: [
            { text: 'We outrun the dawn', startSec: 9, endSec: 14, vocalistId: 'v2', gender: 'male', role: 'chorus', ensemble: true, f0MedianHz: 128 },
          ],
        },
      ],
    };

    const overview = JSON.parse(serializeWorldOverview(score, []));
    expect(overview.song.vocalCast.mode).toBe('duet');
    expect(overview.song.vocal).toEqual(['Female Vocals', 'Male Vocals']);
    expect(overview.song.allTags).toEqual(['Synthwave', 'Female Vocals', 'Male Vocals']);
    expect(overview.sections[0].centroidHz).toBe(1420);
    expect(overview.sections[0].hitDensity).toBe(0.13);
    expect(overview.sections[1].centroidHz).toBe(3150);
    expect(overview.sections[1].hitDensity).toBe(0.38);
    expect(overview.sections[0].vocalLines[0].gender).toBe('female');
    expect(overview.sections[1].vocalLines[0].ensemble).toBe(true);

    const plan: Plan = {
      bible: { concept: 'c', look: 'l', palette: 'p', lens: 'le', lighting: 'li', motif: 'm', assets: [] },
      sections: [
        {
          id: 'sec-1',
          label: 'Verse 1',
          tags: ['Verse'],
          startSec: 0,
          endSec: 8,
          energy: 0.4,
          location: 'Rainy street',
          notes: 'Quiet opening',
          exitBridge: 'Tail-light streak sweeps left across wet glass',
          shots: [],
        },
        {
          id: 'sec-2',
          label: 'Chorus',
          tags: ['Chorus'],
          startSec: 8,
          endSec: 16,
          energy: 0.85,
          location: 'Highway overpass',
          notes: 'Explosive lift',
          entryVisual: 'Matches light streak into soaring overpass reveal',
          shots: [],
        },
      ],
    };
    const sec1Ctx = JSON.parse(serializeSingleSectionContext(score, plan, 0, []));
    expect(sec1Ctx.continuity.nextSection.entryVisual).toBe('Matches light streak into soaring overpass reveal');
    const sec2Ctx = JSON.parse(serializeSingleSectionContext(score, plan, 1, []));
    expect(sec2Ctx.continuity.prevSection.exitBridge).toBe('Tail-light streak sweeps left across wet glass');
  });

  it('validates all 10 transitions and 3-way colorbalance grade while locking approved/chained/lipSync shots', () => {
    const allTx: Transition[] = ['cut', 'flash', 'whip', 'punch', 'dissolve', 'fade', 'blur', 'iris', 'radial', 'zoom'];
    const shots: Shot[] = allTx.map((tx, idx) => ({
      id: `shot-${idx + 1}`,
      sectionId: 'sec-1',
      index: idx,
      startSec: idx * 2,
      endSec: (idx + 1) * 2,
      startFrameIdx: idx * 48,
      endFrameIdx: (idx + 1) * 48,
      renderSec: 3,
      primaryHitSec: null,
      prompt: 'test',
      camera: 'static',
      motion: 'slow',
      vocals: [],
      lipSync: idx === 2,
      chainedFromPrev: idx === 3,
      approved: idx === 4,
      mode: 'image',
      transition: tx,
      accent: 'none',
      assetIds: [],
      status: 'ready',
      resolution: '720p',
      editTurns: 0,
      trimInSec: 0.25,
    }));
    const clipDurations = new Map(shots.map((s) => [s.id, 3.0]));
    const rawCuts = shots.map((s, idx) => ({
      shotId: s.id,
      trimInSec: 0.3,
      speedFactor: 0.95,
      transition: allTx[idx],
      transitionFrames: 6,
      accent: 'pulse',
      grade: {
        brightness: 0.05,
        contrast: 1.05,
        saturation: 1.08,
        shadows: [-0.04, 0, 0.05],
        midtones: [0.02, 0.01, -0.02],
        highlights: [0.04, 0.02, -0.03],
        vignette: true,
        grain: 6,
      },
    }));

    const res = validateEdl({ rawCuts, shots, clipDurations });
    expect(res.ok).toBe(true);
    if (!res.ok) return;

    // lipSync shot (#3, idx=2) stays locked to speed 1.0, hard cut, 0 overlap
    expect(res.edl.cuts[2].speedFactor).toBe(1.0);
    expect(res.edl.cuts[2].transition).toBe('cut');
    expect(res.edl.cuts[2].transitionFrames).toBe(0);

    // chainedFromPrev shot (#4, idx=3) stays locked to trimIn 0, speed 1.0, cut, 0 overlap
    expect(res.edl.cuts[3].trimInSec).toBe(0);
    expect(res.edl.cuts[3].speedFactor).toBe(1.0);
    expect(res.edl.cuts[3].transition).toBe('cut');
    expect(res.edl.cuts[3].transitionFrames).toBe(0);

    // approved shot (#5, idx=4) preserves original shot settings and clears AI grade override
    expect(res.edl.cuts[4].speedFactor).toBe(1.0);
    expect(res.edl.cuts[4].accent).toBe('none');
    expect(res.edl.cuts[4].grade).toBeUndefined();

    // New transitions blur/iris/radial/zoom and 3-way colorbalance grade pass cleanly
    expect(res.edl.cuts[6].transition).toBe('blur');
    expect(res.edl.cuts[7].transition).toBe('iris');
    expect(res.edl.cuts[8].transition).toBe('radial');
    expect(res.edl.cuts[9].transition).toBe('zoom');
    expect(res.edl.cuts[6].grade?.shadows).toEqual([-0.04, 0, 0.05]);
    expect(res.edl.cuts[6].grade?.vignette).toBe(true);
    expect(res.edl.cuts[6].grade?.grain).toBe(6);

    // Filtergraph uses 100% LGPL filters (never GPL vf_eq)
    const vf = buildNormalizeFilterGraph({
      width: 1280,
      height: 720,
      fps: 24,
      frames: 48,
      speedFactor: 0.94,
      punch: true,
      accent: 'pulse',
      accentHitsSec: [0.5, 1.2],
      grade: res.edl.cuts[6].grade,
    });
    expect(vf).toContain('colorbalance=');
    expect(vf).toContain('lutyuv=');
    expect(vf).toContain('tblend=all_mode=average');
    expect(vf).toContain('flags=bicubic');
    expect(vf).toContain('vignette=');
    expect(vf).toContain('noise=alls=6');
    expect(vf).not.toContain('eq=');
  });

  it('executes real FFmpeg finishing pipeline (colorbalance, tblend, chained whip+dissolve+fade xfade, 256k AAC) with exact 24fps frame count', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'rawchunks-ff-test-'));
    try {
      const src0 = join(dir, 'src0.mp4');
      const src1 = join(dir, 'src1.mp4');
      const seg0 = join(dir, 'seg0.mp4');
      const seg1 = join(dir, 'seg1.mp4');
      const seg2 = join(dir, 'seg2.mp4');
      const seg3 = join(dir, 'seg3.mp4');
      const audio = join(dir, 'audio.wav');
      const out = join(dir, 'master.mp4');

      await runFfmpeg([
        '-y',
        '-f',
        'lavfi',
        '-i',
        'testsrc2=size=640x360:rate=24:duration=2.5',
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        src0,
      ]);
      await runFfmpeg([
        '-y',
        '-f',
        'lavfi',
        '-i',
        'smptebars=size=640x360:rate=24:duration=2.5',
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        src1,
      ]);
      await runFfmpeg([
        '-y',
        '-f',
        'lavfi',
        '-i',
        'sine=frequency=440:sample_rate=48000:duration=8.5',
        audio,
      ]);

      const profile = { ...buildVideoProfile('544p', 120), width: 640, height: 360 };
      const whip = xfadeSpec('whip', 4, 48, 48);
      const dissolve = xfadeSpec('dissolve', 8, 48, 48);
      const fade = xfadeSpec('fade', 10, 48, 48);
      expect(whip).toEqual({ name: 'smoothleft', frames: 4, isWhip: true });
      expect(dissolve).toEqual({ name: 'fade', frames: 8 });
      expect(fade).toEqual({ name: 'fadeblack', frames: 10 });

      await normalizeSegmentFfmpeg({
        inputPath: src0,
        outputPath: seg0,
        trimInSec: 0.1,
        frames: 52, // 48 exact + 4 whip overlap
        speedFactor: 0.94,
        profile,
        punch: true,
        accent: 'pulse',
        accentHitsSec: [0.6, 1.4],
        grade: {
          brightness: 0.03,
          contrast: 1.04,
          saturation: 1.06,
          shadows: [-0.03, 0, 0.04],
          highlights: [0.03, 0.01, -0.02],
          vignette: true,
          grain: 4,
        },
      });
      await normalizeSegmentFfmpeg({
        inputPath: src1,
        outputPath: seg1,
        trimInSec: 0,
        frames: 56, // 48 exact + 8 dissolve overlap
        speedFactor: 1.0,
        profile,
        punch: false,
        accent: 'none',
        accentHitsSec: [],
      });
      await normalizeSegmentFfmpeg({
        inputPath: src0,
        outputPath: seg2,
        trimInSec: 0,
        frames: 58, // 48 exact + 10 fade overlap
        speedFactor: 1.0,
        profile,
        punch: false,
        accent: 'none',
        accentHitsSec: [],
      });
      await normalizeSegmentFfmpeg({
        inputPath: src1,
        outputPath: seg3,
        trimInSec: 0,
        frames: 48,
        speedFactor: 1.0,
        profile,
        punch: false,
        accent: 'none',
        accentHitsSec: [],
      });

      const joined = await joinSegmentsFfmpeg({
        segments: [
          { path: seg0, frames: 52, inTx: null },
          { path: seg1, frames: 56, inTx: whip },
          { path: seg2, frames: 58, inTx: dissolve },
          { path: seg3, frames: 48, inTx: fade },
        ],
        outPath: out,
        dir,
        profile,
        audioPath: audio,
      });

      expect(joined.frames).toBe(192);
      const probed = await probeVideoStream(out);
      expect(probed.frames).toBe(192);
      expect(probed.durationSec).toBe(8);
      expect(probed.width).toBe(640);
      expect(probed.height).toBe(360);
      expect(probed.fps).toBe(24);
      expect(probed.hasAudio).toBe(true);
    } finally {
      await rm(dir, { recursive: true, force: true }).catch(() => {});
    }
  }, 45_000);
});
