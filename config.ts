export interface Runtime {
  dspPoolInline: boolean;
  deferSettlementToFinish: boolean;
  allowUnauthenticatedPaymentBypass: boolean;
  stylePriorsQueryEnabled: boolean;
  companionLoggingEnabled: boolean;
  backgroundAutoStemsEnabled: boolean;
  publicVerdictL2Default: boolean;
  dispatchWarmPrefetchEnabled: boolean;
  finalizeBackgroundCacheEnabled: boolean;
  legoFastShotEnabled: boolean;
  analysisCrossPodLockDefault: boolean;
  voicePrewarmEnabled: boolean;
  defaultRateLimitMax: number;
  deferCreditSettlementToFinish: boolean;
  hotBalanceInvalidationEnabled: boolean;
  generationWaitEnabled: boolean;
  generationSafetyPollIntervalMs: number;
  generationPrepareOverlapEnabled: boolean;
  postFinalizeBackgroundEnabled: boolean;
  requireProvenanceSigning: boolean;
}

const DEFAULTS: Readonly<Runtime> = Object.freeze({
  dspPoolInline: false,
  deferSettlementToFinish: true,
  allowUnauthenticatedPaymentBypass: false,
  stylePriorsQueryEnabled: true,
  companionLoggingEnabled: true,
  backgroundAutoStemsEnabled: true,
  publicVerdictL2Default: true,
  dispatchWarmPrefetchEnabled: true,
  finalizeBackgroundCacheEnabled: true,
  legoFastShotEnabled: true,
  analysisCrossPodLockDefault: true,
  voicePrewarmEnabled: true,
  defaultRateLimitMax: 300,
  deferCreditSettlementToFinish: true,
  hotBalanceInvalidationEnabled: true,
  generationWaitEnabled: true,
  generationSafetyPollIntervalMs: 5_000,
  generationPrepareOverlapEnabled: true,
  postFinalizeBackgroundEnabled: true,
  requireProvenanceSigning: true,
});

const RUNTIME_SYMBOL = Symbol.for('rawchunks.runtime');
const globalHolder = globalThis as Record<symbol, Runtime | undefined>;

export const runtime: Runtime = (globalHolder[RUNTIME_SYMBOL] ??= { ...DEFAULTS });

export function configureRuntime(patch: Partial<Runtime>): void {
  Object.assign(runtime, patch);
}

export function resetRuntime(): void {
  Object.assign(runtime, DEFAULTS);
}
