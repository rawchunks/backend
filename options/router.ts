import type { FastifyPluginAsync } from 'fastify';
import { client } from '../generation/client.js';
import { PRICING } from '../broker/pricing.js';
import { THRESHOLDS } from '../checks/parse.js';
import { isChecksConfigured } from '../checks/provider.js';
import {
  COMPLETE_PRESETS,
  DEMUCS_STEMS,
  DURATION_PRESETS,
  EDIT_PRESETS,
  GENRE_CATEGORIES,
  MOOD_CATEGORIES,
  MOOD_TAGS,
  PRODUCTION_CATEGORIES,
  PROMPT_TAGS,
  REMIX_MODES,
  REMIX_PRESETS,
  ROOT_NOTES,
  SCALE_MODES,
  SCULPT_MODES,
  STYLE_CATEGORIES,
  STYLE_TAGS,
  TEMPO_PRESETS,
  TIME_SIGNATURES,
  TRACK_OPTIONS,
  VOCAL_CATEGORIES,
  VOCAL_TAGS,
} from './catalog.js';

const modes = {
  turbo: { id: 'turbo', label: 'Fast' },
  sft: { id: 'sft', label: 'Detailed' },
  base: { id: 'base', label: 'Flexible' },
};

const tasks = {
  edit: { id: 'edit', label: 'Edit', description: 'Change a selected section.' },
  lego: { id: 'lego', label: 'Layer', description: 'Add an instrument alongside the source.' },
  extend: { id: 'extend', label: 'Extend', description: 'Continue the song beyond its ending.' },
  complete: { id: 'complete', label: 'Accompany', description: 'Create accompaniment for the source.' },
  remix: { id: 'remix', label: 'Remix', description: 'Remix the song in a different style.' },
  extract: { id: 'extract', label: 'Extract', description: 'Extract the recording into tracks.' },
};

const number = (label: string, min: number, max: number, extra: Record<string, unknown> = {}) => ({
  label,
  type: 'number',
  min,
  max,
  ...extra,
});

const creditsOf = (amountWei: string) => Math.round(Number(amountWei) / 10_000);

export function musicOptions(source: Record<string, any>) {
  if (!Array.isArray(source.models) || !Array.isArray(source.languages) || !Array.isArray(source.keys)) {
    throw new Error('Invalid music options');
  }
  const available = source.models.filter(
    (model: any) =>
      typeof model?.name === 'string' &&
      /^acestep-v15-xl-(turbo|sft|base)$/.test(model.name) &&
      Array.isArray(model.supported_task_types),
  );
  const BASE_FIRST_ORDER: Record<string, number> = { base: 0, sft: 1, turbo: 2 };
  const REMIX_ORDER: Record<string, number> = { sft: 0, base: 1, turbo: 2 };
  const supported = (workerTask: string, order: Record<string, number> = BASE_FIRST_ORDER) =>
    available
      .filter((model: any) => model.supported_task_types.includes(workerTask))
      .map((model: any) => model.name.split('-').at(-1) as keyof typeof modes)
      .sort((a: string, b: string) => (order[a] ?? 99) - (order[b] ?? 99));
  const generation = supported('text2music', REMIX_ORDER).filter((id: string) => id !== 'base');
  if (
    !generation.length ||
    source.languages.some((language: unknown) => typeof language !== 'string') ||
    source.keys.some((key: unknown) => typeof key !== 'string')
  ) {
    throw new Error('Music options are unavailable');
  }
  const languages = new Intl.DisplayNames(['en'], { type: 'language' });
  const workerTaskFor = (task: string) =>
    task === 'edit' || task === 'extend' ? 'repaint' : task === 'remix' ? 'cover' : task;
  const taskModes = Object.fromEntries(
    Object.keys(tasks).map((task) => [
      task,
      supported(workerTaskFor(task), task === 'remix' ? REMIX_ORDER : BASE_FIRST_ORDER),
    ]),
  );
  const orderedEditModes = Array.from(
    new Set(available.map((model: any) => model.name.split('-').at(-1) as keyof typeof modes)),
  )
    .sort((a, b) => (BASE_FIRST_ORDER[a] ?? 99) - (BASE_FIRST_ORDER[b] ?? 99))
    .map((id) => modes[id]);
  const fastCredits = creditsOf(PRICING.generationFast.amountWei);
  const masterCredits = creditsOf(PRICING.generationMaster.amountWei);

  return {
    generation: {
      variations: 2,
      modes: Object.values(modes)
        .filter((mode) => generation.some((id) => id === mode.id))
        .map((mode) =>
          mode.id === 'turbo'
            ? { id: mode.id, label: `FAST (${fastCredits} CR)`, description: 'Rapid synthesis for fast sketching and iteration.' }
            : { id: mode.id, label: `MASTER (${masterCredits} CR)`, description: 'Full-fidelity studio synthesis.' },
        ),
      languages: source.languages
        .filter((id: string) => id !== 'unknown')
        .map((id: string) => ({ id, label: languages.of(id) })),
      duration: { min: 5, max: 300 },
      genres: GENRE_CATEGORIES,
      production: PRODUCTION_CATEGORIES,
      moods: MOOD_CATEGORIES,
      vocals: VOCAL_CATEGORIES,
      styles: STYLE_CATEGORIES,
      tags: STYLE_TAGS,
      moodTags: MOOD_TAGS,
      vocalTags: VOCAL_TAGS,
      roots: ROOT_NOTES,
      scales: SCALE_MODES,
      timeSignatures: TIME_SIGNATURES,
      tempoPresets: TEMPO_PRESETS,
      durationPresets: DURATION_PRESETS,
      parameters: {
        bpm: number('Tempo', 30, 300, { step: 1 }),
        timeSignature: { label: 'Meter', type: 'select', options: TIME_SIGNATURES },
        keyScale: { label: 'Key', type: 'select', options: source.keys.map((id: string) => ({ id, label: id })) },
        voiceCoverStrength: number('Voice resemblance', 0, 1, { step: 0.05 }),
      },
    },
    editing: {
      modes: orderedEditModes,
      tasks: Object.values(tasks)
        .filter((task) => task.id === 'extract' || taskModes[task.id].length)
        .map((task) => ({ ...task, modes: taskModes[task.id] })),
      editModes: [
        { id: 'conservative', label: 'Conservative' },
        { id: 'balanced', label: 'Balanced' },
        { id: 'aggressive', label: 'Aggressive' },
      ],
      stems: Array.from(DEMUCS_STEMS, (id) => ({ id, label: id[0].toUpperCase() + id.slice(1) })),
      tracks: TRACK_OPTIONS,
      editPresets: EDIT_PRESETS,
      remixPresets: REMIX_PRESETS,
      remixModes: REMIX_MODES,
      completePresets: COMPLETE_PRESETS,
      promptTags: PROMPT_TAGS,
      sculptModes: SCULPT_MODES,
      duration: { min: 5, max: 300 },
      parameters: {
        remixStrength: number('Source preservation', 0.05, 1, { step: 0.05, tasks: ['remix'] }),
        remixMode: { label: 'Remix mode', type: 'select', tasks: ['remix'], options: REMIX_MODES },
        editCrossfadeSec: number('Transition length (seconds)', 0.02, 0.5, { step: 0.01, tasks: ['edit', 'extend'] }),
        bpm: number('Tempo', 30, 300, { step: 1, tasks: ['edit', 'extend', 'lego', 'complete', 'remix'] }),
        keyScale: {
          label: 'Key',
          type: 'select',
          tasks: ['edit', 'extend', 'lego', 'complete', 'remix'],
          options: source.keys.map((id: string) => ({ id, label: id })),
        },
        timeSignature: {
          label: 'Meter',
          type: 'select',
          tasks: ['edit', 'extend', 'lego', 'complete', 'remix'],
          options: TIME_SIGNATURES,
        },
        voiceMode: {
          label: 'Voice mode',
          type: 'select',
          tasks: ['edit', 'extend', 'remix', 'lego'],
          options: [
            { id: 'trained', label: 'Trained' },
            { id: 'reference', label: 'Reference' },
          ],
        },
        voiceCoverStrength: number('Voice resemblance', 0, 1, { step: 0.05, tasks: ['edit', 'extend', 'remix', 'lego'] }),
        refAudioUrl: { label: 'Reference audio', type: 'text', tasks: ['edit', 'extend', 'remix'] },
        trackName: {
          label: 'Instrument',
          type: 'select',
          tasks: ['lego', 'extract'],
          options: TRACK_OPTIONS,
        },
        trackClasses: {
          label: 'Instrument groups',
          type: 'multiselect',
          tasks: ['complete'],
          options: TRACK_OPTIONS,
        },
      },
    },
    checks: {
      enabled: isChecksConfigured(),
      scopes: [
        {
          id: 'audio' as const,
          label: 'AUDIO & MELODY',
          credits: creditsOf(PRICING.check.amountWei),
          atomics: PRICING.check.amountWei,
          description: 'Check audio and melody against commercial releases.',
        },
      ],
      thresholds: { ...THRESHOLDS },
    },
  };
}

export const optionsRouter: FastifyPluginAsync = async (app) => {
  app.get('/options', async (request, reply) => {
    try {
      reply.header('Cache-Control', 'no-store');
      return musicOptions(await client.options());
    } catch (error) {
      request.log.error(error);
      return reply.code(503).send({ error: 'Music options are unavailable' });
    }
  });
};
