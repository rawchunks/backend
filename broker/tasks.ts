export type Spec =
  | { kind: 'generate'; taskId: string; songId: string }
  | { kind: 'edit'; taskId: string; params: Record<string, unknown> }
  | { kind: 'voice'; taskId: string }
  | { kind: 'check'; taskId: string };

export type Terminal = 'ready' | 'error' | null;

const NOT_FOUND_GRACE_MS = 15 * 60_000;

export async function pollTaskTerminalState(
  spec: Spec,
  options?: { createdAt?: number; missingOnError?: boolean },
): Promise<Terminal> {
  try {
    if (spec.kind === 'generate') {
      const { service } = await import('../generation/service.js');
      const res = await service.checkStatusAndFinalize(spec.taskId, spec.songId);
      if (res?.status === 'ready' || res?.status === 'error') return res.status;
      return null;
    }
    if (spec.kind === 'edit') {
      const { service } = await import('../editing/service.js');
      const res = await service.finalizeEditResult({ ...(spec.params as any), taskId: spec.taskId });
      if (res?.status === 'ready' || res?.status === 'error') return res.status;
      return null;
    }
    if (spec.kind === 'voice') {
      const { voiceService } = await import('../voice/service.js');
      const adapterStatus = await voiceService.getTrainingJobStatus(spec.taskId);
      if (adapterStatus) {
        if (adapterStatus === 'ready') return 'ready';
        if (adapterStatus === 'error') return 'error';
        return null;
      }
      const voice = await voiceService.getVoice(spec.taskId);
      if (!voice) return 'error';
      if (voice.status === 'saved' || voice.status === 'ready') return 'ready';
      if (voice.status === 'error') return 'error';
      return null;
    }
    if (spec.kind === 'check') {
      const { checksService } = await import('../checks/service.js');
      const check = await checksService.reconcileCheck(spec.taskId);
      if (!check) return 'error';
      if (check.status === 'ready') return 'ready';
      if (check.status === 'error') return 'error';
      return null;
    }
    return null;
  } catch (err: any) {
    if (options?.missingOnError && (spec.kind === 'voice' || spec.kind === 'check')) {
      return 'error';
    }
    if (
      err?.statusCode === 404 &&
      options?.createdAt !== undefined &&
      Date.now() - options.createdAt > NOT_FOUND_GRACE_MS
    ) {
      return 'error';
    }
    return null;
  }
}
