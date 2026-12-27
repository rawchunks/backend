import { MAX_LIVE_SESSION_SEC, type LiveSessionInput } from '../schema.js';
import { loadContext } from './context.js';
import { resolveGraph } from './graph.js';
import { runSession } from './session.js';
import { createState, ensureCompanionPreviewBranch, transition } from './state.js';
import type { Options, Result, StageAction } from './types.js';

function summarizeActions(resultActions: Result['actions']): string {
  if (resultActions.length === 0) {
    return 'Ready for your next studio command.';
  }
  const stageCount = resultActions.reduce(
    (sum, a) => sum + (a.type === 'stage_graph' ? a.operations.length : 0),
    0,
  );
  if (stageCount > 0) {
    return `Staged ${stageCount} studio operation${stageCount === 1 ? '' : 's'} on preview branch.`;
  }
  const editAction = resultActions.find((a) => a.type === 'prepare_edit');
  if (editAction && editAction.type === 'prepare_edit') {
    return `Prepared ${editAction.task} proposal (${editAction.estimatedCredits} CR) for confirmation.`;
  }
  const transportAction = resultActions.find((a) => a.type === 'transport');
  if (transportAction && transportAction.type === 'transport') {
    return `Applied transport ${transportAction.command}.`;
  }
  return `Staged ${resultActions.length} studio action${resultActions.length === 1 ? '' : 's'} on preview branch.`;
}

/**
 * Orchestrates a complete Studio Companion turn:
 * `state (FSM) -> context (300ms parallel JSON) -> graph (<1ms DAG) -> session (Live WS + tools)`.
 */
export async function runCompanionTurn(
  input: LiveSessionInput,
  options?: Options,
): Promise<Result> {
  const state = createState(input);

  try {
    if (options?.userAddress) {
      const persisted = await ensureCompanionPreviewBranch({
        songId: input.songId,
        branchName: state.branchId,
        author: options.userAddress,
        store: options.branchStore,
      });
      state.branchId = persisted.name;
      state.branchRecordId = persisted.id;
    }

    const context = options?.precomputed?.context ?? (await loadContext(input, options?.signal));
    const graph = options?.precomputed?.graph ?? resolveGraph(input, context);
    transition(state, 'ready');

    const output = await runSession({ input, state, context, graph }, options);
    transition(state, 'done');

    const lastStage = [...state.actions]
      .reverse()
      .find((a): a is StageAction => a.type === 'stage_graph');

    const reply = output.reply || summarizeActions(state.actions);

    return {
      sessionId: state.sessionId,
      branchId: state.branchId,
      ...(state.branchRecordId ? { branchRecordId: state.branchRecordId } : {}),
      stage: state.stage,
      reply,
      maxDurationSec: MAX_LIVE_SESSION_SEC,
      remainingSec: state.remainingSec,
      actions: state.actions,
      ...(state.stagedCount > 0
        ? {
            proposedDiff: {
              branchId: state.branchId,
              staged: true,
              operationCount: state.stagedCount,
              ...(lastStage ? { compensationDb: lastStage.compensationDb } : {}),
            },
          }
        : {}),
      ...(output.audioBase64 ? { audioBase64: output.audioBase64, mimeType: output.mimeType } : {}),
      capabilities: {
        fullDuplexAudio: true,
        isolatedPreviewBranch: true,
        maxDurationSec: MAX_LIVE_SESSION_SEC,
      },
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Companion turn failed';
    if (state.stage !== 'done' && state.stage !== 'error') {
      transition(state, 'error', message);
    }
    throw err;
  }
}
