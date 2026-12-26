import type { FastifyRequest } from 'fastify';

export interface Config {
  amountWei: string;
  priceUsd: number;
  action: string;
  payTo?: string;
  creatorAddress?: string;
  durationMs?: number;
}

export type Resolver = (req: FastifyRequest) => Promise<Config | null> | Config | null;

export interface Options {
  isExempt?: (req: FastifyRequest) => Promise<boolean> | boolean;
  metered?: boolean;
  overlap?: boolean;
}

export const ATOMICS_PER_CREDIT = 10_000n;
export const SKETCH_ATOMICS = 5000n;
export const VIDEO_MINUTE_ATOMICS = 500_000n;
export const CREATOR_SHARE_BPS = 8000n;
export const BPS_DENOMINATOR = 10000n;

export function creditsFromAtomics(amountWei: string | bigint): number {
  return Math.round(Number(BigInt(amountWei)) / Number(ATOMICS_PER_CREDIT));
}

export const PRICING = {
  vibe: { amountWei: '50000', priceUsd: 0.05, action: 'vibe' },
  composer: { amountWei: '50000', priceUsd: 0.05, action: 'composer' },
  assistant: { amountWei: '10000', priceUsd: 0.01, action: 'editor-assistant' },
  companion: { amountWei: '20000', priceUsd: 0.02, action: 'editor-companion' },
  conceptsAll: { amountWei: '50000', priceUsd: 0.05, action: 'video-concepts-all' },
  conceptsSingle: { amountWei: '20000', priceUsd: 0.02, action: 'video-concepts-single' },
  storyboard: { amountWei: '20000', priceUsd: 0.02, action: 'video-storyboard' },
  sketch: { amountWei: '5000', priceUsd: 0.005, action: 'video-sketch' },
  assemble: { amountWei: '50000', priceUsd: 0.05, action: 'video-assemble' },
  upscale: { amountWei: '50000', priceUsd: 0.05, action: 'video-upscale' },
  assembleUpscale: { amountWei: '100000', priceUsd: 0.1, action: 'video-assemble-upscale' },
  check: { amountWei: '30000', priceUsd: 0.03, action: 'check' },
  generationFast: { amountWei: '50000', priceUsd: 0.05, action: 'generation-fast' },
  generationMaster: { amountWei: '100000', priceUsd: 0.1, action: 'generation-master' },
  edit: { amountWei: '20000', priceUsd: 0.02, action: 'edit' },
  isolate2Stem: { amountWei: '20000', priceUsd: 0.02, action: 'isolate-2stem' },
  isolate6Stem: { amountWei: '30000', priceUsd: 0.03, action: 'isolate-6stem' },
  voiceSwap: { amountWei: '30000', priceUsd: 0.03, action: 'edit-voice-swap' },
  voiceTrain: { amountWei: '50000', priceUsd: 0.05, action: 'voice-train' },
  synthRender: { amountWei: '20000', priceUsd: 0.02, action: 'synth-render' },
} as const satisfies Record<string, Config>;

export type Tier = 'fast' | 'balanced' | 'master';

export const EDIT_TIER_ATOMICS: Record<Tier, bigint> = {
  fast: 20_000n,
  balanced: 30_000n,
  master: 40_000n,
};

export function priceGeneration(params: {
  modelVariant?: string | null;
  qualityTier?: string | null;
}): Config {
  const variant = String(params.modelVariant || '').trim().toLowerCase();
  const tier = String(params.qualityTier || '').trim().toLowerCase();
  return variant === 'sft' || (!variant && tier === 'master')
    ? PRICING.generationMaster
    : PRICING.generationFast;
}

export function priceEdit(params: {
  qualityTier?: string | null;
  modelQuality?: string | null;
  modelVariant?: string | null;
  batchSize?: number | null;
  variations?: number | null;
  action?: string;
}): Config {
  const tierRaw = params.qualityTier ?? (
    params.modelQuality === 'turbo' || params.modelVariant === 'turbo'
      ? 'fast'
      : params.modelQuality === 'sft' || params.modelVariant === 'sft'
        ? 'master'
        : 'balanced'
  );
  const tier: Tier = tierRaw === 'master' ? 'master' : tierRaw === 'fast' ? 'fast' : 'balanced';
  const rawBatch = Number(params.batchSize ?? params.variations ?? 1);
  const batch = Number.isFinite(rawBatch) ? Math.max(1, Math.min(2, Math.floor(rawBatch))) : 1;
  const atomics = EDIT_TIER_ATOMICS[tier] * BigInt(batch);
  return {
    amountWei: String(atomics),
    priceUsd: Number(atomics) / 1_000_000,
    action: params.action ?? 'edit',
  };
}

export function priceIsolate(params: {
  stemType?: string | null;
  separatorMode?: string | null;
  separatorModel?: string | null;
}): Config {
  const model = (params.separatorModel || '').toLowerCase();
  const mode = (params.separatorMode || '').toLowerCase();
  const stem = (params.stemType || '').toLowerCase();
  if (
    model.includes('6stem') ||
    model.includes('drum_kit') ||
    mode.includes('6-stem') ||
    mode.includes('6stem') ||
    mode.includes('drum') ||
    stem === '6stem' ||
    stem === 'drum_kit'
  ) {
    return PRICING.isolate6Stem;
  }
  return PRICING.isolate2Stem;
}

export function priceExtract(params: {
  separable: boolean;
  stemType?: string | null;
  separatorMode?: string | null;
  separatorModel?: string | null;
  qualityTier?: string | null;
  modelQuality?: string | null;
  modelVariant?: string | null;
  batchSize?: number | null;
  variations?: number | null;
  action?: string;
}): Config {
  if (params.separable) {
    return priceIsolate({
      stemType: params.stemType,
      separatorMode: params.separatorMode,
      separatorModel: params.separatorModel,
    });
  }
  const requestedExtractTier: Tier =
    typeof params.qualityTier === 'string'
      ? params.qualityTier === 'master'
        ? 'master'
        : 'balanced'
      : params.modelQuality === 'sft' || params.modelVariant === 'sft'
        ? 'master'
        : 'balanced';
  return priceEdit({
    qualityTier: requestedExtractTier,
    batchSize: params.batchSize,
    variations: params.variations,
    action: params.action ?? 'edit-extract',
  });
}

export function priceVoiceSwap(action = PRICING.voiceSwap.action): Config {
  return {
    amountWei: PRICING.voiceSwap.amountWei,
    priceUsd: PRICING.voiceSwap.priceUsd,
    action,
  };
}

export function priceVoiceCapture(params: {
  mode: 'instant' | 'trained';
  isAlreadyVocalStem?: boolean;
}): Config | null {
  if (params.mode === 'trained') {
    return PRICING.voiceTrain;
  }
  return params.isAlreadyVocalStem ? null : PRICING.isolate2Stem;
}

export function priceComposer(): Config {
  return PRICING.composer;
}

export function computeCreatorShare(gross: bigint, prevGross?: bigint): bigint {
  const cumulative = (gross * CREATOR_SHARE_BPS) / BPS_DENOMINATOR;
  if (prevGross === undefined) return cumulative;
  return cumulative - (prevGross * CREATOR_SHARE_BPS) / BPS_DENOMINATOR;
}

export function priceSketches(count: number, action = 'video-sketch'): Config | null {
  if (!Number.isFinite(count) || count <= 0) return null;
  const whole = Math.floor(count);
  if (whole <= 0) return null;
  const atomics = BigInt(whole) * SKETCH_ATOMICS;
  return {
    amountWei: String(atomics),
    priceUsd: Number(atomics) / 1_000_000,
    action,
  };
}

export function priceVideoDuration(durationSec: number, action: string): Config | null {
  if (!Number.isFinite(durationSec) || durationSec <= 0) return null;
  const durationMs = Math.max(1, Math.ceil(durationSec * 1000));
  const atomics = (VIDEO_MINUTE_ATOMICS * BigInt(durationMs) + 59_999n) / 60_000n;
  if (atomics <= 0n) return null;
  return {
    amountWei: String(atomics),
    priceUsd: Number(atomics) / 1_000_000,
    action,
    durationMs,
  };
}
