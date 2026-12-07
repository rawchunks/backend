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
}

export const SKETCH_ATOMICS = 5000n;
export const VIDEO_MINUTE_ATOMICS = 500_000n;
export const CREATOR_SHARE_BPS = 8000n;
export const BPS_DENOMINATOR = 10000n;

export const PRICING = {
  vibe: { amountWei: '50000', priceUsd: 0.05, action: 'vibe' },
  composer: { amountWei: '50000', priceUsd: 0.05, action: 'composer' },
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
  voiceTrain: { amountWei: '50000', priceUsd: 0.05, action: 'voice-train' },
} as const satisfies Record<string, Config>;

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
