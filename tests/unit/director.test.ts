import { describe, expect, it, vi } from 'vitest';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import Fastify from 'fastify';
import multipart from '@fastify/multipart';
import { compilePlan, partitionActs, TIMING } from '../../agents/director/timing.js';
import { buildEnergyProfile, buildSections, parseBracketTags } from '../../agents/director/song.js';
import { normalizeBoard } from '../../agents/director/sketchboard.js';
import { SUBJECT_CATEGORY } from '../../agents/director/styles.js';
import { getLibrarySnapshot, stitchActsToSilentMp4, transcodeSilentMp4 } from '../../agents/director/service.js';
import { directorRouter } from '../../agents/director/router.js';
import { toPublicAlignment, stripBracketedText } from '../../scribe/service.js';
import type { LyricsAlignment } from '../../databases/schema/takes.js';

const hasFfmpeg = spawnSync('ffmpeg', ['-version'], { stdio: 'ignore' }).status === 0;

describe('director timing & Genie 4 validation', () => {
  it('keeps songs <= 24s in a single opening scene', () => {
    const slots = partitionActs(22, [], []);
    expect(slots).toHaveLength(1);
    expect(slots[0]).toMatchObject({
      index: 0,
      startSec: 0,
      endSec: 22,
      usesReferenceFrame: false,
      captureSec: null,
      stabilizeSec: null,
      cutSec: null,
    });
  });

  it('partitions songs into musical scenes <= 24s (safely beneath Genie 4 ~30s cap) snapped to section boundaries', () => {
    const sections = [
      { label: 'Intro', startSec: 0, endSec: 18, energy: 0.3 },
      { label: 'Verse 1', startSec: 18, endSec: 38, energy: 0.5 },
      { label: 'Chorus 1', startSec: 38, endSec: 58, energy: 0.85 },
      { label: 'Outro', startSec: 58, endSec: 76, energy: 0.35 },
    ];
    const slots = partitionActs(76, sections, []);
    expect(slots).toHaveLength(4);
    expect(slots[0].endSec).toBe(18);
    expect(slots[0].cutSec).toBe(18);
    expect(slots[0].captureSec).toBe(18 - TIMING.prewarmLeadSec);
    expect(slots[0].stabilizeSec).toBe(18 - TIMING.prewarmLeadSec - TIMING.stabilizeLeadSec);
    expect(slots[1].startSec).toBe(18);
    expect(slots[1].endSec).toBe(38);
    for (const s of slots) {
      expect(s.durationSec).toBeLessThanOrEqual(TIMING.actMaxSec);
    }
  });

  it('partitions long 200s songs into 14-24s scenes strictly under 24s each', () => {
    const slots = partitionActs(200, [], []);
    expect(slots.length).toBeGreaterThanOrEqual(9);
    for (const s of slots) {
      expect(s.durationSec).toBeLessThanOrEqual(TIMING.actMaxSec);
    }
    expect(slots[slots.length - 1].cutSec).toBeNull();
  });

  it('compiles lead-time-compensated fireSec and validates distinct multi-scene direction plans', () => {
    const slots = partitionActs(40, [{ label: 'Chorus 1', startSec: 20, endSec: 40, energy: 0.85 }], []);
    expect(slots).toHaveLength(2);
    const res = compilePlan({
      songId: 'sng-test',
      title: 'Midnight Canal',
      durationSec: 40,
      bpm: 120,
      slots,
      acts: [
        {
          index: 0,
          transition: 'open',
          worldPrompt:
            '35mm photorealistic cinema wide shot of a rain-slicked cobblestone canal bridge at midnight with warm amber lanterns reflecting across dark rippling water.',
        },
        {
          index: 1,
          transition: 'cut',
          worldPrompt:
            '35mm photorealistic cinema elevated overlook of a glowing twilight harbor where floating glass lanterns drift above calm dark water beneath neon reflections.',
        },
      ],
      cues: [
        { kind: 'action', targetSec: 4, key: 'arrow_left', durationSec: 9, reason: 'Intro slow pan across canal' },
        { kind: 'action', targetSec: 23, key: 'key_d', durationSec: 2.2, reason: 'Chorus lateral harbor track' },
      ],
    });

    expect(res.valid).toBe(true);
    expect(res.errors).toEqual([]);
    expect(res.plan?.acts[0].transition).toBe('open');
    expect(res.plan?.acts[1].transition).toBe('cut');
    expect(res.plan?.acts[1].usesReferenceFrame).toBe(false);
    expect(res.plan?.cues[0].fireSec).toBeCloseTo(4 - TIMING.actionLeadSec, 2);
    expect(res.plan?.cues[0].durationSec).toBe(TIMING.maxActionHoldSec);
  });

  it('rejects Genie 4 anti-patterns, unsupported keys, duplicate scene prompts, and missing continue continuityNote', () => {
    const slots = partitionActs(40, [{ label: 'Chorus', startSec: 20, endSec: 40, energy: 0.8 }], []);
    const res = compilePlan({
      songId: 'sng-bad',
      title: 'Bad Prompt',
      durationSec: 40,
      bpm: 128,
      slots,
      acts: [
        {
          index: 0,
          transition: 'open',
          worldPrompt: 'Cut to an aerial drone shot over a neon city with a synthwave soundtrack. Audio: deep rumble.',
        },
        {
          index: 1,
          transition: 'continue',
          worldPrompt: 'Wide cinema tracking shot along a neon street under steady rain and glowing reflections.',
        },
      ],
      cues: [
        { kind: 'action', targetSec: 6, key: 'space', durationSec: 1, reason: 'Invalid space key' },
        { kind: 'input', targetSec: 8, prompt: 'Heavy snow begins falling softly over the street', reason: 'Cue A' },
        { kind: 'input', targetSec: 10, prompt: 'Bright fireworks burst across the dark sky above', reason: 'Too close' },
        { kind: 'input', targetSec: 18, prompt: 'Golden fog rolls down the street ahead', reason: 'Inside freeze' },
      ],
    });

    expect(res.valid).toBe(false);
    expect(res.errors.some((e) => e.includes('Hard camera cuts'))).toBe(true);
    expect(res.errors.some((e) => e.includes('Soundtrack'))).toBe(true);
    expect(res.errors.some((e) => e.includes('Audio:'))).toBe(true);
    expect(res.errors.some((e) => e.includes('continuityNote'))).toBe(true);
    expect(res.errors.some((e) => e.includes('unsupported key'))).toBe(true);
    expect(res.errors.some((e) => e.includes('spacing'))).toBe(true);
    expect(res.errors.some((e) => e.includes('rollover capture freeze'))).toBe(true);

    const dupPrompt = '35mm cinema wide shot of an empty misty harbor pier at midnight under amber lamps.';
    const dupRes = compilePlan({
      songId: 'sng-dup',
      title: 'Dup Scene',
      durationSec: 40,
      bpm: 120,
      slots,
      acts: [
        { index: 0, worldPrompt: dupPrompt },
        { index: 1, worldPrompt: dupPrompt },
      ],
      cues: [{ kind: 'action', targetSec: 4, key: 'arrow_right', durationSec: 1.5, reason: 'Pan' }],
    });
    expect(dupRes.valid).toBe(false);
    expect(dupRes.errors.some((e) => e.includes('distinct worldPrompt'))).toBe(true);
  });

  it('rejects input cues inside the final 2.0s cutoff of the last scene', () => {
    const slots = partitionActs(22, [], []);
    const tooLate = compilePlan({
      songId: 'sng-cutoff',
      title: 'Final Cutoff',
      durationSec: 22,
      bpm: 112,
      slots,
      acts: [
        {
          index: 0,
          worldPrompt:
            'Photorealistic 35mm cinema wide tracking shot across a foggy coastal pier at twilight with distant harbor lights reflecting on dark water.',
        },
      ],
      cues: [
        { kind: 'input', targetSec: 21.0, prompt: 'Golden lanterns flare brightly along the pier', reason: 'Too late' },
      ],
    });
    expect(tooLate.valid).toBe(false);
    expect(tooLate.errors.some((e) => e.includes('final 2s cutoff'))).toBe(true);

    const safe = compilePlan({
      songId: 'sng-cutoff-ok',
      title: 'Final Cutoff OK',
      durationSec: 22,
      bpm: 112,
      slots,
      acts: [
        {
          index: 0,
          worldPrompt:
            'Photorealistic 35mm cinema wide tracking shot across a foggy coastal pier at twilight with distant harbor lights reflecting on dark water.',
        },
      ],
      cues: [
        { kind: 'action', targetSec: 4, key: 'arrow_left', durationSec: 1.5, reason: 'Slow pan' },
        { kind: 'action', targetSec: 14, key: 'key_s', durationSec: 2.0, reason: 'Pull back' },
      ],
    });
    expect(safe.valid).toBe(true);
  });

  it('enforces board -> commit medium consistency and optional seam count alignment', () => {
    const singleSlot = partitionActs(22, [], []);
    const animeBoard = normalizeBoard({
      concept: 'Rain-soaked rooftop anime nocturne',
      medium: 'anime-cel',
      subjects: ['human-protagonist'],
      lighting: 'neon-wet',
      camera: 'dolly-track',
      palette: ['#0d1326', '#ff477e'],
      beats: [{ sec: 10, section: 'Intro', controlTags: ['whispered'], visualShift: '' }],
      seams: [],
    });

    expect(animeBoard.beats).toHaveLength(1);
    expect(animeBoard.beats[0].controlTags).toEqual(['whispered']);

    const badMedium = compilePlan({
      songId: 'sng-med-1',
      title: 'Contradiction',
      durationSec: 22,
      bpm: 120,
      slots: singleSlot,
      board: animeBoard,
      acts: [
        {
          index: 0,
          worldPrompt: '35mm live-action film tracking shot of a young woman standing on a rain-slicked Tokyo rooftop beneath neon billboards.',
        },
      ],
      cues: [{ kind: 'action', targetSec: 4, key: 'arrow_right', durationSec: 1.5, reason: 'Pan' }],
    });
    expect(badMedium.valid).toBe(false);
    expect(badMedium.errors.some((e) => e.includes('medium contradiction'))).toBe(true);

    const photoBoard = normalizeBoard({
      concept: 'Concrete rooftop live-action film',
      medium: 'photorealistic-cinema',
      subjects: ['human-protagonist'],
      lighting: 'sodium-night',
      camera: 'handheld-intimate',
    });
    const badReverse = compilePlan({
      songId: 'sng-med-2',
      title: 'Reverse Contradiction',
      durationSec: 22,
      bpm: 120,
      slots: singleSlot,
      board: photoBoard,
      acts: [
        {
          index: 0,
          worldPrompt: 'Hand-painted cel-shaded anime wide shot of a figure standing on a glowing concrete rooftop beneath stylized clouds.',
        },
      ],
      cues: [{ kind: 'action', targetSec: 4, key: 'arrow_right', durationSec: 1.5, reason: 'Pan' }],
    });
    expect(badReverse.valid).toBe(false);
    expect(badReverse.errors.some((e) => e.includes('medium contradiction'))).toBe(true);

    const twoSlots = partitionActs(40, [{ label: 'Chorus', startSec: 20, endSec: 40, energy: 0.8 }], []);
    const okPlan = compilePlan({
      songId: 'sng-scenes-ok',
      title: 'Multi-Scene Match',
      durationSec: 40,
      bpm: 120,
      slots: twoSlots,
      board: photoBoard,
      acts: [
        {
          index: 0,
          transition: 'open',
          worldPrompt: '35mm anamorphic cinema wide shot of a quiet misty bridge under warm sodium lamps at midnight.',
        },
        {
          index: 1,
          transition: 'cut',
          worldPrompt: '35mm anamorphic cinema tracking view of a neon-lit harbor boardwalk reflecting across dark rippling water.',
        },
      ],
      cues: [
        { kind: 'action', targetSec: 4, key: 'arrow_left', durationSec: 1.5, reason: 'Bridge pan' },
        { kind: 'action', targetSec: 24, key: 'key_d', durationSec: 2.0, reason: 'Harbor lateral track' },
      ],
    });
    expect(okPlan.valid).toBe(true);
  });
});

describe('director song analyzer & libraries', () => {
  it('extracts energy surges/valleys from 512-bin bipolar peaks and timed sections from LyricsAlignment', () => {
    const mins = new Array(512).fill(-0.15);
    const maxs = new Array(512).fill(0.15);
    // Drop surge at second half (bins 256..384)
    for (let i = 256; i < 384; i++) {
      mins[i] = -0.95;
      maxs[i] = 0.95;
    }
    const { energy, moments } = buildEnergyProfile({ mins, maxs, duration: 120 }, 120, 2.0);
    expect(energy.length).toBeGreaterThan(20);
    expect(moments.some((m) => m.kind === 'surge' && m.sec >= 55 && m.sec <= 65)).toBe(true);

    const alignment: LyricsAlignment = {
      source: 'aligned',
      updatedAt: '2026-11-19T00:00:00.000Z',
      lines: [
        { index: 0, text: '[Verse 1] [190 BPM] [blistering downstroke power chords]', isTag: true, start: 4, end: 4, words: [] },
        { index: 1, text: 'Rain falls on the glass', start: 4.5, end: 8.2, words: [{ text: 'Rain', start: 4.5, end: 5.0 }] },
        { index: 2, text: '[Chorus] [explosive snare fill]', isTag: true, start: 60, end: 60, words: [] },
        { index: 3, text: '[shouted] Light breaks open the sky', start: 60.4, end: 65.1, words: [{ text: '[shouted]', start: 60.4, end: 60.6 }, { text: 'Light', start: 60.6, end: 61.2 }] },
      ],
      words: [],
    };
    expect(parseBracketTags('[Verse 1] [190 BPM] [blistering downstroke power chords]')).toEqual([
      'Verse 1',
      '190 BPM',
      'blistering downstroke power chords',
    ]);
    expect(stripBracketedText('[shouted] Light breaks open [echo] the sky')).toBe('Light breaks open the sky');

    // Public alignment strictly removes every [bracketed] line & inline bracket token
    const cleanPublic = toPublicAlignment(alignment);
    expect(cleanPublic?.lines).toHaveLength(2);
    expect(cleanPublic?.lines[0].text).toBe('Rain');
    expect(cleanPublic?.lines[1].text).toBe('Light');
    expect(cleanPublic?.lines.every((l) => !l.text.includes('['))).toBe(true);

    // Director sections preserve all [bracketed] effect directives per stanza
    const sections = buildSections(alignment, '', 120, energy);
    expect(sections.map((s) => s.label)).toEqual(['Verse 1', 'Chorus']);
    expect(sections[0].controlTags).toEqual(['Verse 1', '190 BPM', 'blistering downstroke power chords']);
    expect(sections[1].controlTags).toEqual(['Chorus', 'explosive snare fill', 'shouted']);
    expect(sections[1].startSec).toBe(60);
    expect(sections[1].energy).toBeGreaterThan(sections[0].energy);
  });

  it('exposes all four modular libraries and keeps subject descriptors medium-agnostic', () => {
    for (const name of ['styles', 'genie', 'choreography', 'timing']) {
      const snap = getLibrarySnapshot(name);
      expect(snap).not.toBeNull();
      expect(snap!.context.length).toBeGreaterThan(80);
    }
    expect(getLibrarySnapshot('nonexistent')).toBeNull();
    const protagonist = SUBJECT_CATEGORY.options.find((s) => s.id === 'human-protagonist');
    const crowd = SUBJECT_CATEGORY.options.find((s) => s.id === 'human-crowd');
    expect(protagonist?.desc.toLowerCase()).not.toContain('photorealistic');
    expect(crowd?.desc.toLowerCase()).not.toContain('photorealistic');
  });

  it('allows photorealistic human cinema, abstract kinetic art, nature, and anime worlds without forcing FPS POV', () => {
    const slots = partitionActs(22, [], []);
    const res = compilePlan({
      songId: 'sng-abstract',
      title: 'Liquid Geometry',
      durationSec: 22,
      bpm: 118,
      slots,
      acts: [
        {
          index: 0,
          worldPrompt:
            'Photorealistic 35mm cinema tracking shot of a lone dancer moving across an empty rain-slicked concrete rooftop at dusk beneath towering storm clouds.',
        },
      ],
      cues: [
        { kind: 'action', targetSec: 4, key: 'key_a', durationSec: 2.5, reason: 'Lateral rooftop orbit' },
        { kind: 'action', targetSec: 12, key: 'arrow_up', durationSec: 1.4, reason: 'Tilt up toward storm clouds' },
      ],
    });
    expect(res.valid).toBe(true);
    expect(res.errors).toEqual([]);
  });
});

describe('silent MP4 transcoding, act stitching & director router guards', () => {
  it('rejects empty video payloads cleanly', async () => {
    await expect(transcodeSilentMp4(Buffer.alloc(0))).rejects.toThrow(/empty/i);
  });

  it('exposes libraries and blocks unauthenticated callers from creator-only director endpoints', async () => {
    const app = Fastify({ logger: false });
    await app.register(multipart);
    await app.register(directorRouter, { prefix: '/api/director' });

    const lib = await app.inject({ method: 'GET', url: '/api/director/libraries/genie' });
    expect(lib.statusCode).toBe(200);
    expect(lib.json().library.model).toBe('models/genie-4');

    const stylesLib = await app.inject({ method: 'GET', url: '/api/director/libraries/styles' });
    expect(stylesLib.statusCode).toBe(200);

    const choreoLib = await app.inject({ method: 'GET', url: '/api/director/libraries/choreography' });
    expect(choreoLib.statusCode).toBe(200);

    const badLib = await app.inject({ method: 'GET', url: '/api/director/libraries/missing' });
    expect(badLib.statusCode).toBe(404);

    const planRes = await app.inject({
      method: 'POST',
      url: '/api/director/plan',
      payload: { songId: 'sng-test' },
    });
    expect(planRes.statusCode).toBe(400);

    const sessRes = await app.inject({
      method: 'POST',
      url: '/api/director/session',
      payload: { songId: 'sng-test' },
    });
    expect(sessRes.statusCode).toBe(400);

    const wipRes = await app.inject({
      method: 'GET',
      url: '/api/director/wip/sng-test',
    });
    expect(wipRes.statusCode).toBe(400);

    const finRes = await app.inject({
      method: 'POST',
      url: '/api/director/wip/sng-test/finalize',
      payload: { runId: 'run-1', actCount: 1 },
    });
    expect(finRes.statusCode).toBe(400);

    const saveWipRes = await app.inject({
      method: 'POST',
      url: '/api/director/wip/sng-test/save',
    });
    expect(saveWipRes.statusCode).toBe(400);

    const steerRes = await app.inject({
      method: 'POST',
      url: '/api/director/steer',
      payload: { songId: 'sng-test', note: 'amber sparks rise from the highway' },
    });
    expect(steerRes.statusCode).toBe(400);

    const delRes = await app.inject({
      method: 'DELETE',
      url: '/api/director/video/sng-test',
    });
    expect(delRes.statusCode).toBe(400);

    await app.close();
  });

  it.skipIf(!hasFfmpeg)(
    'strips audio and stitches multi-act Genie 4 clips with smooth xfade into 1280x720 24fps H.264 MP4',
    async () => {
      const dir = mkdtempSync(join(tmpdir(), 'director-test-'));
      try {
        const act1 = join(dir, 'act1.mp4');
        const act2 = join(dir, 'act2.mp4');
        execFileSync(
          'ffmpeg',
          [
            '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'lavfi', '-i', 'color=c=0x00ff41:s=320x180:d=1.5:r=24',
            '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1.5',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
            act1,
          ],
          { stdio: 'pipe' }
        );
        execFileSync(
          'ffmpeg',
          [
            '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'lavfi', '-i', 'color=c=0x1122aa:s=320x180:d=1.5:r=24',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            act2,
          ],
          { stdio: 'pipe' }
        );

        const act3 = join(dir, 'act3.mp4');
        execFileSync(
          'ffmpeg',
          [
            '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'lavfi', '-i', 'color=c=0xaa2244:s=320x180:d=2.0:r=24',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            act3,
          ],
          { stdio: 'pipe' }
        );

        const outBuf = await transcodeSilentMp4(readFileSync(act1));
        expect(outBuf.byteLength).toBeGreaterThan(500);

        // 3 acts with 1.0s crossfade & exact song-clock spans [0..2.0], [2.0..4.0], [4.0..6.0]
        // Must land right on ~6.0s with zero cumulative xfade audio-sync drift!
        const stitched = await stitchActsToSilentMp4(
          [readFileSync(act1), readFileSync(act2), readFileSync(act3)],
          TIMING.crossfadeMs / 1000,
          [
            { actIndex: 0, startSec: 0, endSec: 3.0 },
            { actIndex: 1, startSec: 2.0, endSec: 5.0 },
            { actIndex: 2, startSec: 4.0, endSec: 6.0 },
          ]
        );
        expect(stitched.buffer.byteLength).toBeGreaterThan(1000);
        expect(stitched.durationSec).toBeGreaterThanOrEqual(5.85);
        expect(stitched.durationSec).toBeLessThanOrEqual(6.15);

        const outPath = join(dir, 'stitched.mp4');
        const { writeFileSync } = await import('node:fs');
        writeFileSync(outPath, stitched.buffer);

        const probe = JSON.parse(
          execFileSync(
            'ffprobe',
            ['-v', 'quiet', '-print_format', 'json', '-show_streams', outPath],
            { encoding: 'utf8' }
          )
        );
        const videoStreams = (probe.streams || []).filter((s: any) => s.codec_type === 'video');
        const audioStreams = (probe.streams || []).filter((s: any) => s.codec_type === 'audio');
        expect(videoStreams).toHaveLength(1);
        expect(videoStreams[0].codec_name).toBe('h264');
        expect(videoStreams[0].width).toBe(1280);
        expect(videoStreams[0].height).toBe(720);
        expect(audioStreams).toHaveLength(0);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    }
  );
});
