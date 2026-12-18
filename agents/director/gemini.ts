import { randomUUID } from 'node:crypto';
import { GoogleGenAI } from '@google/genai';
import { CancelledError, withAbort } from './jobs.js';
import { readAssetBuffer } from './media.js';
import type { Asset, Wip } from './types.js';

export const DIRECTOR_MODEL = 'gemini-4-hydrogen';

export interface Event {
  type: 'step' | 'thought' | 'section' | 'sketch' | 'wip' | 'done' | 'error';
  stepId?: string;
  status?: 'running' | 'done' | 'error';
  label?: string;
  detail?: string;
  text?: string;
  sectionId?: string;
  shotId?: string;
  url?: string;
  doneCount?: number;
  totalCount?: number;
  wip?: Wip;
  summary?: string;
  message?: string;
}

export interface Call {
  id: string;
  name: string;
  arguments: Record<string, any>;
}

export interface Result {
  id?: string;
  text: string;
  calls: Call[];
}

export function createClient(): GoogleGenAI {
  const apiKey = process.env.GOOGLE_GENERATIVE_AI_API_KEY;
  if (!apiKey) {
    throw new Error('GOOGLE_GENERATIVE_AI_API_KEY is not configured');
  }
  return new GoogleGenAI({ apiKey, apiVersion: 'v1beta' });
}

/**
 * Stream an Interactions API call with `stream: true` and `thinking_summaries: 'auto'`,
 * forwarding live thought summaries, handling protocol `ErrorEvent` frames explicitly,
 * and assembling function_call arguments and text output.
 */
export async function streamInteraction(
  payload: Record<string, unknown>,
  onThought?: (text: string) => void,
  signal?: AbortSignal,
  onArgumentsDelta?: (callName: string, delta: string, accumulated: string) => void
): Promise<Result> {
  if (signal?.aborted) throw new CancelledError();
  const client = createClient();
  const stream = (await withAbort(
    (client.interactions.create as any)(
      {
        ...payload,
        stream: true,
      },
      signal ? { signal } : undefined
    ),
    signal
  )) as AsyncIterable<any>;

  let interactionId: string | undefined;
  let outputText = '';
  const stepMeta = new Map<number, { type: string; id: string; name: string; rawArgs: string; parsedArgs?: Record<string, any> }>();
  const calls: Call[] = [];

  const iterator = stream[Symbol.asyncIterator]();
  try {
    while (true) {
      if (signal?.aborted) throw new CancelledError();
      const next = await withAbort(iterator.next(), signal);
      if (next.done) break;
      const event = next.value;
      const evType = event?.event_type;
      if (evType === 'error') {
        const msg = event?.error?.message || event?.error?.code || 'Director stream failed';
        throw new Error(String(msg));
      } else if (evType === 'interaction.created' && event?.interaction?.id) {
        interactionId = String(event.interaction.id);
      } else if (evType === 'interaction.completed' && event?.interaction?.id) {
        interactionId = String(event.interaction.id);
      } else if (evType === 'step.start') {
        const idx = Number(event?.index ?? 0);
        const step = event?.step ?? {};
        const type = String(step.type || '');
        const hasPresetArgs = step.arguments && typeof step.arguments === 'object' && Object.keys(step.arguments).length > 0;
        stepMeta.set(idx, {
          type,
          id: String(step.id || randomUUID()),
          name: String(step.name || ''),
          rawArgs: '',
          parsedArgs: hasPresetArgs ? step.arguments : undefined,
        });
      } else if (evType === 'step.delta') {
        const idx = Number(event?.index ?? 0);
        const delta = event?.delta ?? {};
        const meta = stepMeta.get(idx);

        if (delta.type === 'thought_summary') {
          const txt =
            typeof delta.content?.text === 'string'
              ? delta.content.text
              : typeof delta.text === 'string'
                ? delta.text
                : '';
          if (txt && onThought) onThought(txt);
        } else if (delta.type === 'text' && typeof delta.text === 'string') {
          outputText += delta.text;
        } else if (delta.type === 'arguments_delta' && meta) {
          if (typeof delta.arguments === 'string') {
            meta.rawArgs += delta.arguments;
            if (onArgumentsDelta && meta.name) {
              onArgumentsDelta(meta.name, delta.arguments, meta.rawArgs);
            }
          } else if (delta.arguments && typeof delta.arguments === 'object') {
            meta.parsedArgs = delta.arguments;
          }
        }
      } else if (evType === 'step.stop') {
        const idx = Number(event?.index ?? 0);
        const meta = stepMeta.get(idx);
        if (meta && meta.type === 'function_call' && meta.name) {
          let args: Record<string, any> = meta.parsedArgs ?? {};
          if (meta.rawArgs.trim()) {
            try {
              const parsed = JSON.parse(meta.rawArgs);
              if (parsed && typeof parsed === 'object') args = parsed;
            } catch {
              // Keep parsedArgs if partial JSON
            }
          }
          calls.push({ id: meta.id, name: meta.name, arguments: args });
        }
      }
    }
  } finally {
    if (signal?.aborted) {
      void iterator.return?.().catch(() => {});
    }
  }

  return { id: interactionId, text: outputText.trim(), calls };
}

export async function buildInlineImageBlock(
  url: string,
  resolution: 'low' | 'medium' = 'medium'
): Promise<Record<string, unknown> | null> {
  try {
    const { buffer, mimeType } = await readAssetBuffer(url);
    return {
      type: 'image',
      mime_type: mimeType === 'image/png' || mimeType === 'image/webp' ? mimeType : 'image/jpeg',
      resolution,
      data: buffer.toString('base64'),
    };
  } catch (err) {
    console.warn('[Director] Failed to load inline reference image:', url, err instanceof Error ? err.message : String(err));
    return null;
  }
}

export async function buildUserAssetBlocks(
  assets: Asset[],
  resolution: 'low' | 'medium' = 'medium'
): Promise<Array<Record<string, unknown>>> {
  const loaded = await Promise.all(
    assets.map(async (asset) => ({ asset, block: await buildInlineImageBlock(asset.url, resolution) }))
  );
  const blocks: Array<Record<string, unknown>> = [];
  for (const { asset: a, block } of loaded) {
    if (!block) continue;
    blocks.push({
      type: 'text',
      text: `User-provided reference (id=${a.id}, label="${a.label}", role=${a.role}${a.prompt ? `, prompt="${a.prompt.slice(0, 220)}"` : ''}):\n`,
    });
    blocks.push(block);
  }
  return blocks;
}

/**
 * Shared multi-turn forced-tool validation loop used across Concepts, World/Section planning, and Producer EDL.
 */
export async function runValidatedTool<T>(opts: {
  model?: string;
  systemInstruction: string;
  tools: unknown[];
  toolName: string;
  input: unknown;
  thinkingLevel?: 'minimal' | 'low' | 'medium' | 'high';
  streamFunctionCallArguments?: boolean;
  maxTurns: number;
  missingCallMessage: unknown;
  validate: (args: Record<string, any>, call: Call) => { ok: true; value: T } | { ok: false; errors: string[] };
  onThought?: (text: string) => void;
  onArgumentsDelta?: (callName: string, delta: string, accumulated: string) => void;
  onTurnStart?: (turn: number) => void;
  signal?: AbortSignal;
}): Promise<{ value: T; interactionId?: string; text: string } | null> {
  const {
    model = DIRECTOR_MODEL,
    systemInstruction,
    tools,
    toolName,
    thinkingLevel = 'low',
    streamFunctionCallArguments = false,
    maxTurns,
    missingCallMessage,
    validate,
    onThought,
    onArgumentsDelta,
    onTurnStart,
    signal,
  } = opts;

  let prevId: string | undefined;
  let nextInput: unknown = opts.input;

  for (let turn = 0; turn < maxTurns; turn++) {
    if (signal?.aborted) throw new CancelledError();
    onTurnStart?.(turn);
    const payload: Record<string, unknown> = {
      model,
      system_instruction: systemInstruction,
      tools,
      input: nextInput,
      generation_config: {
        thinking_level: thinkingLevel,
        thinking_summaries: 'auto',
        ...(streamFunctionCallArguments ? { stream_function_call_arguments: true } : {}),
        tool_choice: { allowed_tools: { mode: 'any', tools: [toolName] } },
      },
    };
    if (prevId) payload.previous_interaction_id = prevId;

    const res = await streamInteraction(payload, onThought, signal, onArgumentsDelta);
    if (signal?.aborted) throw new CancelledError();
    if (res.id) prevId = res.id;

    const call = res.calls.find((c) => c.name === toolName);
    if (!call) {
      nextInput = missingCallMessage;
      continue;
    }

    const checked = validate(call.arguments ?? {}, call);
    if (checked.ok) {
      return { value: checked.value, interactionId: prevId, text: res.text };
    }

    nextInput = [
      {
        type: 'function_result',
        name: call.name,
        call_id: call.id,
        is_error: true,
        result: [{ type: 'text', text: JSON.stringify({ ok: false, errors: checked.errors }) }],
      },
    ];
  }

  return null;
}
