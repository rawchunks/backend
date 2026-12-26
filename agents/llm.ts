export const FIREWORKS_API_URL = 'https://api.fireworks.ai/inference/v1/chat/completions';
export const FIREWORKS_MODEL = 'accounts/fireworks/models/deepseek-v4p1-flash-1214';

export interface ToolCall {
  id: string;
  name: string;
  arguments: string;
}

export type Effort = 'none' | 'low' | 'medium' | 'high';

export interface Usage {
  promptTokens?: number;
  cachedTokens?: number;
  completionTokens?: number;
}

function extractUsage(raw: any): Usage | undefined {
  if (!raw || typeof raw !== 'object') return undefined;
  const promptTokens = typeof raw.prompt_tokens === 'number' ? raw.prompt_tokens : undefined;
  const cachedTokens =
    typeof raw.prompt_tokens_details?.cached_tokens === 'number'
      ? raw.prompt_tokens_details.cached_tokens
      : typeof raw.prompt_cache_hit_tokens === 'number'
        ? raw.prompt_cache_hit_tokens
        : undefined;
  const completionTokens = typeof raw.completion_tokens === 'number' ? raw.completion_tokens : undefined;
  if (promptTokens === undefined && cachedTokens === undefined && completionTokens === undefined) {
    return undefined;
  }
  const usage: Usage = {};
  if (promptTokens !== undefined) usage.promptTokens = promptTokens;
  if (cachedTokens !== undefined) usage.cachedTokens = cachedTokens;
  if (completionTokens !== undefined) usage.completionTokens = completionTokens;
  return usage;
}

function applyOptionalBodyParams(
  body: Record<string, unknown>,
  params: {
    topP?: number;
    frequencyPenalty?: number;
    presencePenalty?: number;
    responseFormat?: Record<string, unknown>;
    reasoningEffort?: Effort;
    onUsage?: (usage: Usage) => void;
  },
  isStream: boolean,
): void {
  if (params.topP !== undefined) body.top_p = params.topP;
  if (params.frequencyPenalty !== undefined) body.frequency_penalty = params.frequencyPenalty;
  if (params.presencePenalty !== undefined) body.presence_penalty = params.presencePenalty;
  if (params.responseFormat !== undefined) body.response_format = params.responseFormat;
  body.reasoning_effort = params.reasoningEffort ?? 'none';
  if (isStream && params.onUsage) body.stream_options = { include_usage: true };
}

function getFireworksApiKey(): string {
  const key = (process.env.FIREWORKS_API_KEY || '').trim();
  if (!key) {
    throw Object.assign(new Error('FIREWORKS_API_KEY is not configured'), { statusCode: 500 });
  }
  return key;
}

export function isCompleteJsonObject(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) return false;
  try {
    const parsed = JSON.parse(trimmed);
    return Boolean(parsed && typeof parsed === 'object');
  } catch {
    return false;
  }
}

const FIREWORKS_RETRY_DELAY_MS = 300;

function isRetryableFireworksStatus(status: number): boolean {
  return status === 408 || status === 429 || status >= 500;
}

async function fetchFireworksWithBoundedRetry(
  body: Record<string, unknown>,
  apiKey: string,
  signal?: AbortSignal,
  timeoutMs?: number,
): Promise<Response> {
  const payload = JSON.stringify(body);
  let lastErr: unknown;
  for (let attempt = 0; attempt < 2; attempt++) {
    if (signal?.aborted) {
      throw signal.reason ?? Object.assign(new Error('Model request aborted'), { name: 'AbortError', statusCode: 499 });
    }
    try {
      const response = await fetch(FIREWORKS_API_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${apiKey}`,
        },
        body: payload,
        signal: resolveSignal(signal, timeoutMs),
      });
      if (response.ok || !isRetryableFireworksStatus(response.status) || attempt === 1) {
        return response;
      }
      await response.body?.cancel().catch(() => {});
    } catch (err) {
      if (signal?.aborted) throw err;
      lastErr = err;
      if (attempt === 1) throw err;
    }
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => {
        signal?.removeEventListener('abort', onAbort);
        resolve();
      }, FIREWORKS_RETRY_DELAY_MS);
      const onAbort = () => {
        clearTimeout(timer);
        reject(signal?.reason ?? Object.assign(new Error('Model request aborted'), { name: 'AbortError', statusCode: 499 }));
      };
      signal?.addEventListener('abort', onAbort, { once: true });
    });
  }
  throw lastErr;
}

function resolveSignal(signal?: AbortSignal, timeoutMs?: number): AbortSignal | undefined {
  if (signal && timeoutMs) {
    return AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]);
  }
  if (timeoutMs) return AbortSignal.timeout(timeoutMs);
  return signal;
}

export async function streamToolTurn(params: {
  model: string;
  messages: any[];
  tools: any[];
  toolChoice?: 'auto' | 'required';
  temperature?: number;
  topP?: number;
  frequencyPenalty?: number;
  presencePenalty?: number;
  responseFormat?: Record<string, unknown>;
  reasoningEffort?: Effort;
  maxTokens?: number;
  onToolCallReady?: (call: ToolCall) => Promise<void> | void;
  onUsage?: (usage: Usage) => void;
  signal?: AbortSignal;
  timeoutMs?: number;
  errorPrefix?: string;
}): Promise<{ calls: ToolCall[]; textContent: string }> {
  const apiKey = getFireworksApiKey();
  const body: Record<string, unknown> = {
    model: params.model,
    messages: params.messages,
    tools: params.tools,
    tool_choice: params.toolChoice ?? 'required',
    temperature: params.temperature ?? 0.6,
    max_tokens: params.maxTokens ?? 1024,
    stream: true,
  };
  applyOptionalBodyParams(body, params, true);

  const response = await fetchFireworksWithBoundedRetry(body, apiKey, params.signal, params.timeoutMs);

  if (!response.ok || !response.body) {
    const errText = await response.text().catch((readErr) => {
      console.warn('[LLM] Failed to read error body from streamToolTurn:', readErr instanceof Error ? readErr.message : String(readErr));
      return '';
    });
    const err: any = new Error(`${params.errorPrefix ?? 'Model request'} failed (${response.status}): ${errText}`);
    err.statusCode = 502;
    err.upstreamStatus = response.status;
    err.upstreamBody = errText;
    throw err;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let textContent = '';
  const toolCallsByIndex = new Map<number, ToolCall>();
  const emittedIndices = new Set<number>();

  const flushCompletedUpTo = async (upToExclusiveIndex: number, force = false) => {
    for (const [idx, call] of toolCallsByIndex.entries()) {
      if (idx < upToExclusiveIndex && !emittedIndices.has(idx) && call.name) {
        if (!force && !isCompleteJsonObject(call.arguments)) continue;
        emittedIndices.add(idx);
        if (params.onToolCallReady) await params.onToolCallReady(call);
      }
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === '[DONE]') continue;

      let parsed: any;
      try {
        parsed = JSON.parse(payload);
      } catch {
        continue;
      }

      if (params.onUsage && parsed?.usage) {
        const usage = extractUsage(parsed.usage);
        if (usage) params.onUsage(usage);
      }

      const delta = parsed?.choices?.[0]?.delta;
      if (typeof delta?.content === 'string' && delta.content.length > 0) {
        textContent += delta.content;
      }

      const deltaToolCalls = delta?.tool_calls;
      if (Array.isArray(deltaToolCalls)) {
        for (const tc of deltaToolCalls) {
          const idx = typeof tc.index === 'number' ? tc.index : 0;
          if (idx > 0) {
            await flushCompletedUpTo(idx, false);
          }
          const existing = toolCallsByIndex.get(idx) || {
            id: tc.id || `call_${idx}`,
            name: '',
            arguments: '',
          };
          if (tc.id) existing.id = tc.id;
          if (tc.function?.name) existing.name += tc.function.name;
          if (tc.function?.arguments) existing.arguments += tc.function.arguments;
          toolCallsByIndex.set(idx, existing);
        }
      }
    }
  }

  await flushCompletedUpTo(Number.MAX_SAFE_INTEGER, true);
  return {
    calls: Array.from(toolCallsByIndex.values()),
    textContent: textContent.trim(),
  };
}

export async function streamText(params: {
  model: string;
  messages: any[];
  temperature?: number;
  topP?: number;
  frequencyPenalty?: number;
  presencePenalty?: number;
  reasoningEffort?: Effort;
  maxTokens?: number;
  onDelta: (delta: string) => void;
  onUsage?: (usage: Usage) => void;
  signal?: AbortSignal;
  timeoutMs?: number;
  errorPrefix?: string;
}): Promise<string> {
  const apiKey = getFireworksApiKey();
  const body: Record<string, unknown> = {
    model: params.model,
    messages: params.messages,
    temperature: params.temperature ?? 0.75,
    max_tokens: params.maxTokens ?? 1200,
    stream: true,
  };
  applyOptionalBodyParams(body, params, true);

  const response = await fetchFireworksWithBoundedRetry(body, apiKey, params.signal, params.timeoutMs);

  if (!response.ok || !response.body) {
    const errText = await response.text().catch((readErr) => {
      console.warn('[LLM] Failed to read error body from streamText:', readErr instanceof Error ? readErr.message : String(readErr));
      return '';
    });
    const err: any = new Error(`${params.errorPrefix ?? 'Model stream'} failed (${response.status}): ${errText}`);
    err.statusCode = 502;
    err.upstreamStatus = response.status;
    err.upstreamBody = errText;
    throw err;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let fullText = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === '[DONE]') continue;

      let parsed: any;
      try {
        parsed = JSON.parse(payload);
      } catch {
        continue;
      }

      if (params.onUsage && parsed?.usage) {
        const usage = extractUsage(parsed.usage);
        if (usage) params.onUsage(usage);
      }

      const contentDelta = parsed?.choices?.[0]?.delta?.content;
      if (typeof contentDelta === 'string' && contentDelta.length > 0) {
        fullText += contentDelta;
        params.onDelta(contentDelta);
      }
    }
  }

  return fullText;
}

export async function completeChat(params: {
  model: string;
  messages: any[];
  temperature?: number;
  topP?: number;
  frequencyPenalty?: number;
  presencePenalty?: number;
  responseFormat?: Record<string, unknown>;
  reasoningEffort?: Effort;
  maxTokens?: number;
  onUsage?: (usage: Usage) => void;
  signal?: AbortSignal;
  timeoutMs?: number;
  errorPrefix?: string;
}): Promise<string> {
  const apiKey = getFireworksApiKey();
  const body: Record<string, unknown> = {
    model: params.model,
    messages: params.messages,
    temperature: params.temperature ?? 0.65,
    max_tokens: params.maxTokens ?? 260,
    stream: false,
  };
  applyOptionalBodyParams(body, params, false);

  const response = await fetchFireworksWithBoundedRetry(body, apiKey, params.signal, params.timeoutMs);

  if (!response.ok) {
    const errText = await response.text().catch((readErr) => {
      console.warn('[LLM] Failed to read error body from completeChat:', readErr instanceof Error ? readErr.message : String(readErr));
      return '';
    });
    const err: any = new Error(`${params.errorPrefix ?? 'Model completion'} failed (${response.status}): ${errText}`);
    err.statusCode = 502;
    err.upstreamStatus = response.status;
    err.upstreamBody = errText;
    throw err;
  }

  const data: any = await response.json();
  if (params.onUsage && data?.usage) {
    const usage = extractUsage(data.usage);
    if (usage) params.onUsage(usage);
  }
  return String(data?.choices?.[0]?.message?.content || '');
}
