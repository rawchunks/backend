import type { FastifyPluginAsync } from 'fastify';
import { client } from '../generation/client.js';
import {
  EDIT_TIER_ATOMICS,
  PRICING,
  creditsFromAtomics,
  priceComposer,
  priceIsolate,
  priceVoiceCapture,
  priceVoiceSwap,
} from '../broker/pricing.js';
import { THRESHOLDS } from '../checks/parse.js';
import { isChecksConfigured } from '../checks/provider.js';
import { VOICE_POLICY } from '../voice/stt.js';
import {
  COMPLETE_PRESETS,
  DEFAULT_DURATION_SEC,
  DEFAULT_VIDEO_STYLE,
  DEMUCS_STEMS,
  DURATION_PRESETS,
  EDIT_PRESETS,
  EXTEND_DELTAS,
  GENRE_CATEGORIES,
  INSTRUMENT_CATEGORIES,
  INSTRUMENT_TAGS,
  MAX_GENRE_TAGS,
  MAX_INSTRUMENT_TAGS,
  MAX_MOOD_TAGS,
  MAX_PRODUCTION_TAGS,
  MAX_VOCAL_TAGS,
  MAX_VOICE_NAME,
  MOOD_CATEGORIES,
  MOOD_TAGS,
  PRODUCTION_CATEGORIES,
  PROMPT_TAGS,
  QUALITY_TIERS,
  REMIX_MODES,
  REMIX_PRESETS,
  ROOT_NOTES,
  SCALE_MODES,
  SCULPT_MODES,
  SEPARATOR_MODES,
  STYLE_CATEGORIES,
  STYLE_TAGS,
  TEMPO_PRESETS,
  TIME_SIGNATURES,
  TRACK_OPTIONS,
  VIDEO_STYLE_CATEGORIES,
  VOCAL_CATEGORIES,
  VOCAL_TAGS,
  VOICE_FRY_REPAIR,
  VOICE_SPACE_PRESETS,
  VOICE_VIBRATO_DEPTH,
  VOICE_VIBRATO_RATE,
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

const creditsOf = (amountWei: string | bigint) => creditsFromAtomics(amountWei);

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
  const editCredits = creditsOf(PRICING.edit.amountWei);
  const extractCredits = creditsOf(PRICING.isolate6Stem.amountWei);
  const composerCredits = creditsOf(priceComposer().amountWei);
  const voiceSwapCredits = creditsOf(priceVoiceSwap().amountWei);
  const voiceCaptureVocal = priceVoiceCapture({ mode: 'instant', isAlreadyVocalStem: true });
  const voiceCaptureVocalCredits = voiceCaptureVocal ? creditsOf(voiceCaptureVocal.amountWei) : 0;
  const voiceCaptureIsolate = priceVoiceCapture({ mode: 'instant', isAlreadyVocalStem: false });
  const voiceCaptureIsolateCredits = voiceCaptureIsolate ? creditsOf(voiceCaptureIsolate.amountWei) : 0;
  const voiceTrainConfig = priceVoiceCapture({ mode: 'trained' })!;
  const voiceTrainCredits = creditsOf(voiceTrainConfig.amountWei);

  return {
    generation: {
      variations: 2,
      modes: Object.values(modes)
        .filter((mode) => generation.some((id) => id === mode.id))
        .map((mode) =>
          mode.id === 'turbo'
            ? { id: mode.id, label: 'FAST', credits: fastCredits, description: 'Rapid synthesis for sketching and iteration.' }
            : { id: mode.id, label: 'MASTER', credits: masterCredits, description: 'Full-fidelity studio synthesis.' },
        ),
      languages: source.languages
        .filter((id: string) => id !== 'unknown')
        .map((id: string) => ({ id, label: languages.of(id) })),
      duration: { min: 5, max: 300, default: DEFAULT_DURATION_SEC },
      limits: {
        genres: MAX_GENRE_TAGS,
        production: MAX_PRODUCTION_TAGS,
        mood: MAX_MOOD_TAGS,
        vocal: MAX_VOCAL_TAGS,
        instruments: MAX_INSTRUMENT_TAGS,
        voiceNameMax: MAX_VOICE_NAME,
      },
      genres: GENRE_CATEGORIES,
      production: PRODUCTION_CATEGORIES,
      moods: MOOD_CATEGORIES,
      vocals: VOCAL_CATEGORIES,
      instruments: INSTRUMENT_CATEGORIES,
      styles: STYLE_CATEGORIES,
      tags: STYLE_TAGS,
      moodTags: MOOD_TAGS,
      vocalTags: VOCAL_TAGS,
      instrumentTags: INSTRUMENT_TAGS,
      roots: ROOT_NOTES,
      scales: SCALE_MODES,
      timeSignatures: TIME_SIGNATURES,
      tempoPresets: TEMPO_PRESETS,
      durationPresets: DURATION_PRESETS,
      parameters: {
        bpm: number('Tempo', 30, 300, { step: 1 }),
        timeSignature: { label: 'Meter', type: 'select', options: TIME_SIGNATURES },
        keyScale: { label: 'Key', type: 'select', options: source.keys.map((id: string) => ({ id, label: id })) },
        voiceCoverStrength: number('Voice resemblance', 0, 1, { step: 0.05, default: 0.7 }),
        voicePitch: number('Pitch', -12, 12, { step: 1, default: 0, auto: true }),
        voiceHarmony: { label: 'Harmony', type: 'boolean', default: true },
      },
    },
    editing: {
      modes: orderedEditModes,
      tasks: Object.values(tasks)
        .filter((task) => task.id === 'extract' || taskModes[task.id].length)
        .map((task) => ({
          ...task,
          credits: task.id === 'extract' ? extractCredits : editCredits,
          modes: taskModes[task.id],
        })),
      tiers: {
        fast: { model: 'turbo', steps: 8, credits: creditsOf(EDIT_TIER_ATOMICS.fast) },
        balanced: { model: 'base', steps: 40, credits: creditsOf(EDIT_TIER_ATOMICS.balanced) },
        master: { model: 'sft', steps: 50, credits: creditsOf(EDIT_TIER_ATOMICS.master) },
      },
      composer: {
        credits: composerCredits,
      },
      voice: {
        swapCredits: voiceSwapCredits,
        captureCredits: voiceCaptureVocalCredits,
        captureIsolateCredits: voiceCaptureIsolateCredits,
        trainCredits: voiceTrainCredits,
      },
      qualityTiers: QUALITY_TIERS,
      separatorModes: SEPARATOR_MODES.map((mode) => ({
        ...mode,
        credits: creditsOf(priceIsolate({ separatorMode: mode.id }).amountWei),
      })),
      takes: { min: 1, max: 2, default: 1 },
      extendDeltas: [...EXTEND_DELTAS],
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
            { id: 'instant', label: 'Instant' },
            { id: 'trained', label: 'Trained' },
          ],
        },
        voiceCoverStrength: number('Voice resemblance', 0, 1, { step: 0.05, default: 0.7, tasks: ['edit', 'extend', 'remix', 'lego'] }),
        voiceBlend: number('Blend', 0, 1, { step: 0.05, default: 1, tasks: ['remix'] }),
        voicePitch: number('Pitch', -12, 12, { step: 1, default: 0, auto: true, tasks: ['edit', 'extend', 'remix', 'lego'] }),
        voiceHarmony: { label: 'Harmony', type: 'boolean', default: true, tasks: ['edit', 'extend', 'remix', 'lego'] },
        voiceSpace: { label: 'Space', type: 'select', default: 'off', tasks: ['remix'], options: VOICE_SPACE_PRESETS },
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
    voices: {
      minActiveSec: VOICE_POLICY.minActiveSec,
      maxAttempts: VOICE_POLICY.maxAttempts,
      challengeTtlSec: VOICE_POLICY.challengeTtlSec,
      policyVersion: VOICE_POLICY.policyVersion,
      modes: [
        {
          id: 'instant',
          label: 'INSTANT',
          credits: voiceCaptureVocalCredits,
          isolateCredits: voiceCaptureIsolateCredits,
          description: 'Ready immediately from a 10–30s vocal clip.',
        },
        {
          id: 'trained',
          label: 'TRAINED',
          credits: voiceTrainCredits,
          description: 'Full voice profile trained for phrasing, range, and dynamics.',
        },
      ],
      instant: {
        credits: voiceCaptureVocalCredits,
        isolateCredits: voiceCaptureIsolateCredits,
        minSec: 10,
        maxSec: 30,
        maxBytesMb: 25,
      },
      train: {
        credits: voiceTrainCredits,
        minSec: 60,
        recommendedSec: 300,
        maxSec: 900,
        maxClips: 10,
        maxBytesMb: 50,
      },
      parameters: {
        resemblance: number('Resemblance', 0, 1, { step: 0.05, default: 0.7 }),
        pitch: number('Pitch', -12, 12, { step: 1, default: 0, auto: true }),
        harmony: { label: 'Harmony', type: 'boolean', default: true },
        blend: number('Blend', 0, 1, { step: 0.05, default: 1 }),
        spacePresets: VOICE_SPACE_PRESETS,
        vibratoRate: { ...VOICE_VIBRATO_RATE },
        vibratoDepth: { ...VOICE_VIBRATO_DEPTH },
        fryRepair: { ...VOICE_FRY_REPAIR },
      },
    },
    samples: {
      minScanSec: 1.5,
      tileTargetSec: 12,
      thresholds: { ...THRESHOLDS },
    },
    video: {
      defaultStyle: DEFAULT_VIDEO_STYLE,
      styles: VIDEO_STYLE_CATEGORIES,
    },
  };
}

export const optionsRouter: FastifyPluginAsync = async (app) => {
  app.get('/options', async (request, reply) => {
    try {
      reply.header('Cache-Control', 'public, max-age=60, stale-while-revalidate=300');
      return musicOptions(await client.options());
    } catch (error) {
      request.log.error(error);
      return reply.code(503).send({ error: 'Music options are unavailable' });
    }
  });
};
