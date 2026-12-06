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
    expect(params.refAudioUrl.tasks).toEqual(['edit', 'extend', 'remix']);
    expect(params.trackName.tasks).toEqual(['lego', 'extract']);
    expect(params.trackClasses.tasks).toEqual(['complete']);
  });
});
