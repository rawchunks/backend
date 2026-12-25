import { describe, expect, it } from 'vitest';
import { musicOptions } from '../../options/router.js';

const workerOptions = {
  models: [
    { name: 'acestep-v15-xl-turbo', supported_task_types: ['text2music', 'repaint', 'cover'] },
    { name: 'acestep-v15-xl-sft', supported_task_types: ['text2music', 'repaint', 'cover'] },
    { name: 'acestep-v15-xl-base', supported_task_types: ['text2music', 'repaint', 'cover', 'lego', 'extract', 'complete'] },
  ],
  languages: ['en', 'it', 'ja', 'unknown'],
  keys: ['C major', 'A minor', 'D minor'],
};

describe('musicOptions model ordering and editing parameters', () => {
  it('orders editing modes base-first globally and per task, except remix which stays sft-first', () => {
    const opts = musicOptions(workerOptions);
    expect(opts.editing.modes.map(m => m.id)).toEqual(['base', 'sft', 'turbo']);

    const byTask = Object.fromEntries(opts.editing.tasks.map(t => [t.id, t.modes]));
    expect(byTask.edit).toEqual(['base', 'sft', 'turbo']);
    expect(byTask.extend).toEqual(['base', 'sft', 'turbo']);
    expect(byTask.lego).toEqual(['base']);
    expect(byTask.extract).toEqual(['base']);
    expect(byTask.complete).toEqual(['base']);
    expect(byTask.remix).toEqual(['sft', 'base', 'turbo']);
  });

  it('exposes real editing conditioning parameters and removes dead globalCaption', () => {
    const opts = musicOptions(workerOptions);
    const params = opts.editing.parameters as Record<string, any>;

    expect(params.globalCaption).toBeUndefined();
    expect(params.remixStrength.tasks).toEqual(['remix']);
    expect(params.remixMode.tasks).toEqual(['remix']);
    expect(params.editCrossfadeSec.tasks).toEqual(['edit', 'extend']);
    expect(params.bpm.tasks).toEqual(['edit', 'extend', 'lego', 'complete', 'remix']);
    expect(params.keyScale.tasks).toEqual(['edit', 'extend', 'lego', 'complete', 'remix']);
    expect(params.timeSignature.tasks).toEqual(['edit', 'extend', 'lego', 'complete', 'remix']);
    expect(params.voiceMode.tasks).toEqual(['edit', 'extend', 'remix', 'lego']);
    expect(params.voiceCoverStrength.tasks).toEqual(['edit', 'extend', 'remix', 'lego']);
    expect(params.refAudioUrl).toBeUndefined();
    expect(params.trackName.tasks).toEqual(['lego', 'extract']);
    expect(params.trackClasses.tasks).toEqual(['complete']);
  });

  it('exposes dynamic voice verification, HSVC voice options, credits, and sample screening policy options', () => {
    const opts = musicOptions(workerOptions);
    expect(opts.generation.modes).toEqual([
      { id: 'turbo', label: 'FAST', credits: 5, description: expect.any(String) },
      { id: 'sft', label: 'MASTER', credits: 10, description: expect.any(String) },
    ]);
    expect(opts.generation.duration).toEqual({ min: 5, max: 300, default: 120 });
    expect(opts.generation.limits).toEqual({ genres: 3, production: 4, mood: 3, vocal: 4, instruments: 3, voiceNameMax: 80 });
    expect(opts.voices).toMatchObject({
      minActiveSec: 4,
      maxAttempts: 3,
      challengeTtlSec: 60,
      policyVersion: expect.any(String),
      modes: [
        { id: 'instant', label: 'INSTANT', credits: 0, isolateCredits: 2, description: expect.any(String) },
        { id: 'trained', label: 'TRAINED', credits: 5, description: expect.any(String) },
      ],
      instant: { credits: 0, isolateCredits: 2, minSec: 10, maxSec: 30, maxBytesMb: 25 },
      train: { credits: 5, minSec: 60, recommendedSec: 300, maxSec: 900, maxClips: 10, maxBytesMb: 50 },
      parameters: {
        resemblance: { label: 'Resemblance', min: 0, max: 1, step: 0.05, default: 0.7 },
        pitch: { label: 'Pitch', min: -12, max: 12, step: 1, default: 0, auto: true },
        harmony: { label: 'Harmony', type: 'boolean', default: true },
        blend: { label: 'Blend', min: 0, max: 1, step: 0.05, default: 1 },
        spacePresets: [
          { id: 'off', label: 'OFF' },
          { id: 'front', label: 'FRONT' },
          { id: 'wide', label: 'WIDE' },
          { id: 'close', label: 'CLOSE' },
        ],
        vibratoRate: { label: 'Vibrato Rate', type: 'number', min: 0, max: 12, step: 0.5, default: 0 },
        vibratoDepth: { label: 'Vibrato Depth', type: 'number', min: 0, max: 150, step: 5, default: 0 },
        fryRepair: { label: 'Fry Repair', type: 'number', min: 0, max: 1, step: 0.05, default: 0 },
      },
    });
    const taskCredits = Object.fromEntries(opts.editing.tasks.map(t => [t.id, t.credits]));
    expect(taskCredits).toEqual({ edit: 2, lego: 2, extend: 2, complete: 2, remix: 2, extract: 3 });
    expect(opts.editing.tiers).toEqual({
      fast: { model: 'turbo', steps: 8, credits: 2 },
      balanced: { model: 'base', steps: 40, credits: 3 },
      master: { model: 'sft', steps: 50, credits: 4 },
    });
    expect(opts.editing.composer).toEqual({ credits: 5 });
    expect(opts.editing.voice).toEqual({
      swapCredits: 3,
      captureCredits: 0,
      captureIsolateCredits: 2,
      trainCredits: 5,
    });
    expect(opts.editing.qualityTiers.map(q => q.id)).toEqual(['fast', 'balanced', 'master']);
    expect(opts.editing.separatorModes.map(s => ({ id: s.id, credits: s.credits }))).toEqual([
      { id: '6stem', credits: 3 },
      { id: 'drum_kit', credits: 3 },
      { id: 'dereverb', credits: 2 },
      { id: 'debleed', credits: 2 },
    ]);
    expect(opts.editing.takes).toEqual({ min: 1, max: 2, default: 1 });
    expect(opts.editing.extendDeltas).toEqual([15, 30, 45, 60, 120]);
    expect(opts.editing.remixModes.map(r => r.id)).toEqual(['style', 'preserve', 'voice']);
    expect(opts.samples).toEqual({
      minScanSec: 1.5,
      tileTargetSec: 12,
      thresholds: { caution: 50, match: 80 },
    });
  });

  it('exposes 36 verbatim instrument tags across 3 single-select categories with zero cross-dimension overlap', () => {
    const opts = musicOptions(workerOptions);
    expect(opts.generation.limits.instruments).toBe(3);
    expect(opts.generation.instruments.map(c => c.id)).toEqual(['rhythm', 'keys', 'strings']);
    expect(opts.generation.instruments.map(c => c.label)).toEqual([
      'Drums & Bass',
      'Keys & Synths',
      'Guitar & Orchestra',
    ]);

    for (const cat of opts.generation.instruments) {
      expect(cat.max).toBe(1);
      expect(cat.desc.endsWith('(select 1)')).toBe(true);
      expect(cat.tags).toHaveLength(12);
      for (const tag of cat.tags) {
        expect(tag.id).toBe(tag.label);
        expect(tag.desc.length).toBeGreaterThan(0);
      }
    }

    const flattened = opts.generation.instruments.flatMap(c => c.tags.map(t => t.id));
    expect(opts.generation.instrumentTags).toEqual(flattened);
    expect(opts.generation.instrumentTags).toHaveLength(36);
    expect(new Set(opts.generation.instrumentTags).size).toBe(36);

    const otherTags = new Set([
      ...opts.generation.tags,
      ...opts.generation.moodTags,
      ...opts.generation.vocalTags,
    ]);
    for (const tag of opts.generation.instrumentTags) {
      expect(otherTags.has(tag)).toBe(false);
    }
  });
});
