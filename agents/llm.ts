export const NEBIUS_API_URL = 'https://api.studio.nebius.com/v1/chat/completions';

export interface ToolCall {
  id: string;
  name: string;
  arguments: string;
}

function getNebiusApiKey(): string {
  const key = (process.env.NEBIUS_API_KEY || '').trim();
  if (!key) {
    throw Object.assign(new Error('NEBIUS_API_KEY is not configured'), { statusCode: 500 });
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
  maxTokens?: number;
  onToolCallReady?: (call: ToolCall) => Promise<void> | void;
  signal?: AbortSignal;
  timeoutMs?: number;
  errorPrefix?: string;
}): Promise<{ calls: ToolCall[]; textContent: string }> {
  const apiKey = getNebiusApiKey();
  const response = await fetch(NEBIUS_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: params.model,
      messages: params.messages,
      tools: params.tools,
      tool_choice: params.toolChoice ?? 'required',
      temperature: params.temperature ?? 0.6,
      max_tokens: params.maxTokens ?? 1024,
      stream: true,
      chat_template_kwargs: { enable_thinking: false },
    }),
    signal: resolveSignal(params.signal, params.timeoutMs),
  });

  if (!response.ok || !response.body) {
    const errText = await response.text().catch(() => '');
    const err: any = new Error(`${params.errorPrefix ?? 'Nemotron request'} failed (${response.status}): ${errText}`);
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
  maxTokens?: number;
  onDelta: (delta: string) => void;
  signal?: AbortSignal;
  timeoutMs?: number;
  errorPrefix?: string;
}): Promise<string> {
  const apiKey = getNebiusApiKey();
  const response = await fetch(NEBIUS_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: params.model,
      messages: params.messages,
      temperature: params.temperature ?? 0.75,
      max_tokens: params.maxTokens ?? 1200,
      stream: true,
      chat_template_kwargs: { enable_thinking: false },
    }),
    signal: resolveSignal(params.signal, params.timeoutMs),
  });

  if (!response.ok || !response.body) {
    const errText = await response.text().catch(() => '');
    const err: any = new Error(`${params.errorPrefix ?? 'Nemotron stream'} failed (${response.status}): ${errText}`);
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
  maxTokens?: number;
  signal?: AbortSignal;
  timeoutMs?: number;
  errorPrefix?: string;
}): Promise<string> {
  const apiKey = getNebiusApiKey();
  const response = await fetch(NEBIUS_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: params.model,
      messages: params.messages,
      temperature: params.temperature ?? 0.65,
      max_tokens: params.maxTokens ?? 260,
      stream: false,
      chat_template_kwargs: { enable_thinking: false },
    }),
    signal: resolveSignal(params.signal, params.timeoutMs),
  });

  if (!response.ok) {
    const errText = await response.text().catch(() => '');
    const err: any = new Error(`${params.errorPrefix ?? 'Nemotron completion'} failed (${response.status}): ${errText}`);
    err.statusCode = 502;
    err.upstreamStatus = response.status;
    err.upstreamBody = errText;
    throw err;
  }

  const data: any = await response.json();
  return String(data?.choices?.[0]?.message?.content || '');
}
