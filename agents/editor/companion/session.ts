import {
  GoogleGenAI,
  Modality,
  type FunctionResponse,
  type LiveServerMessage,
} from '@google/genai';
import { encodeMono16Wave, encodeWave, readSample, readWave, type Wave } from '../../../editing/audio.js';
import { runtime } from '../../../config.js';
import { MAX_AUDIT_AUDIO_BYTES, MAX_LIVE_SESSION_SEC } from '../schema.js';
import { serializeContext } from './context.js';
import { buildDeclarations, executeTool } from './tools.js';
import type { Client, Options, SessionHandle, Turn, Usage } from './types.js';

export const LIVE_MODEL = 'gemini-4-live';
export const LIVE_API_VERSION = 'v1beta';

export function setCompanionLogging(enabled: boolean): void {
  runtime.companionLoggingEnabled = enabled;
}

function logCompanion(level: 'info' | 'warn', message: string, meta: Record<string, unknown>): void {
  if (!runtime.companionLoggingEnabled) return;
  console[level](message, meta);
}
export const DEFAULT_TIMEOUT_MS = 25_000;
const MAX_TIMEOUT_MS = 35_000;
const MAX_TOOL_ROUNDS = 6;
const INPUT_SAMPLE_RATE = 16_000;
const DEFAULT_OUTPUT_SAMPLE_RATE = 24_000;

const BLOCKED_TERMS = [
  'gemini',
  'google',
  'nebius',
  'nemotron',
  'tokenfactory',
  'fireworks',
  'deepseek',
  'stripe',
  'thirdweb',
  'compose',
  'elevenlabs',
  'ace-step',
  'acestep',
  'compose.market',
  'wclap',
  'valkey',
  'neon.tech',
  'neondb',
  'cloudflare',
  'cartesia',
  'v1beta',
  'bidigeneratecontent',
] as const;

function stripDataUri(raw: string): string {
  const trimmed = raw.trim();
  const comma = trimmed.startsWith('data:') ? trimmed.indexOf(',') : -1;
  return comma >= 0 ? trimmed.slice(comma + 1).trim() : trimmed;
}

function parseSampleRateFromMime(mimeType: string | undefined, fallbackRate: number): number {
  if (!mimeType) return fallbackRate;
  const lower = mimeType.toLowerCase();
  const rateIdx = lower.indexOf('rate=');
  if (rateIdx < 0) return fallbackRate;
  let digits = '';
  for (let i = rateIdx + 5; i < lower.length; i++) {
    const code = lower.charCodeAt(i);
    if (code >= 48 && code <= 57) {
      digits += lower[i];
    } else {
      break;
    }
  }
  const parsed = Number.parseInt(digits, 10);
  return Number.isFinite(parsed) && parsed >= 8000 && parsed <= 96000 ? parsed : fallbackRate;
}

function parseChannelsFromMime(mimeType: string | undefined): number {
  if (!mimeType) return 1;
  const lower = mimeType.toLowerCase();
  const chIdx = lower.indexOf('channels=');
  if (chIdx < 0) return 1;
  let digits = '';
  for (let i = chIdx + 9; i < lower.length; i++) {
    const code = lower.charCodeAt(i);
    if (code >= 48 && code <= 57) {
      digits += lower[i];
    } else {
      break;
    }
  }
  const parsed = Number.parseInt(digits, 10);
  return Number.isFinite(parsed) && parsed >= 1 && parsed <= 2 ? parsed : 1;
}

/**
 * Decodes client-submitted WAV or raw PCM16 base64 audio and computes its exact
 * server-measured byte size and duration in seconds (never trusting client duration claims).
 */
export function measureInputAudio(
  audioBase64: string,
  mimeType?: string,
): { bytes: number; durationSec: number; sampleRate: number; channels: number } {
  const cleanB64 = stripDataUri(audioBase64);
  if (!cleanB64) {
    throw Object.assign(new Error('Voice clip payload is empty'), { statusCode: 400 });
  }
  const raw = Buffer.from(cleanB64, 'base64');
  if (raw.length === 0) {
    throw Object.assign(new Error('Voice clip payload is empty'), { statusCode: 400 });
  }
  if (raw.length > MAX_AUDIT_AUDIO_BYTES) {
    throw Object.assign(
      new Error(`Voice clip exceeds the ${Math.round(MAX_AUDIT_AUDIO_BYTES / (1024 * 1024))} MB upload limit`),
      { statusCode: 413 },
    );
  }

  if (
    raw.length >= 44 &&
    raw.toString('ascii', 0, 4) === 'RIFF' &&
    raw.toString('ascii', 8, 12) === 'WAVE'
  ) {
    let wave: ReturnType<typeof readWave>;
    try {
      wave = readWave(raw);
    } catch (wavErr) {
      console.warn('[StudioCompanion] Rejected invalid WAV audio payload:', wavErr instanceof Error ? wavErr.message : wavErr);
      throw Object.assign(new Error('Invalid WAV voice clip payload'), { statusCode: 400 });
    }
    const durationSec = wave.rate > 0 ? wave.frames / wave.rate : 0;
    return {
      bytes: raw.length,
      durationSec,
      sampleRate: wave.rate,
      channels: wave.channels,
    };
  }

  const sampleRate = parseSampleRateFromMime(mimeType, INPUT_SAMPLE_RATE);
  const channels = parseChannelsFromMime(mimeType);
  const durationSec = raw.length / (sampleRate * 2 * channels);
  return {
    bytes: raw.length,
    durationSec,
    sampleRate,
    channels,
  };
}

/**
 * Converts client-submitted WAV or raw PCM base64 audio into 16 kHz mono PCM16
 * suitable for Gemini Live `sendRealtimeInput`.
 */
export function normalizeAudioToPcm16(
  audioBase64: string,
  mimeType?: string,
): { data: string; mimeType: string } {
  const measured = measureInputAudio(audioBase64, mimeType);
  if (measured.durationSec > MAX_LIVE_SESSION_SEC) {
    throw Object.assign(
      new Error(`Voice clip duration exceeds the ${MAX_LIVE_SESSION_SEC}s limit`),
      { statusCode: 400 },
    );
  }
  const cleanB64 = stripDataUri(audioBase64);
  const raw = Buffer.from(cleanB64, 'base64');

  if (
    raw.length >= 44 &&
    raw.toString('ascii', 0, 4) === 'RIFF' &&
    raw.toString('ascii', 8, 12) === 'WAVE'
  ) {
    const wave = readWave(raw);
    const outFrames = Math.max(1, Math.round((wave.frames * INPUT_SAMPLE_RATE) / wave.rate));
    const pcm = Buffer.alloc(outFrames * 2);
    const ratio = wave.rate / INPUT_SAMPLE_RATE;

    for (let outIdx = 0; outIdx < outFrames; outIdx++) {
      const srcPos = outIdx * ratio;
      const idx0 = Math.min(wave.frames - 1, Math.floor(srcPos));
      const idx1 = Math.min(wave.frames - 1, idx0 + 1);
      const frac = srcPos - idx0;

      let s0 = 0;
      let s1 = 0;
      for (let ch = 0; ch < wave.channels; ch++) {
        s0 += readSample(wave, idx0, ch);
        s1 += readSample(wave, idx1, ch);
      }
      const mono = (s0 / wave.channels) * (1 - frac) + (s1 / wave.channels) * frac;
      const clamped = Math.max(-1, Math.min(1, mono));
      pcm.writeInt16LE(Math.round(clamped * 32767), outIdx * 2);
    }

    return {
      data: pcm.toString('base64'),
      mimeType: `audio/pcm;rate=${INPUT_SAMPLE_RATE}`,
    };
  }

  const rate = parseSampleRateFromMime(mimeType, INPUT_SAMPLE_RATE);
  return {
    data: cleanB64,
    mimeType: `audio/pcm;rate=${rate}`,
  };
}

function collapseSpaces(raw: string): string {
  let out = '';
  let prevSpace = true;
  for (let i = 0; i < raw.length; i++) {
    const code = raw.charCodeAt(i);
    if (code <= 32) {
      if (!prevSpace) {
        out += ' ';
        prevSpace = true;
      }
    } else {
      out += raw[i];
      prevSpace = false;
    }
  }
  return out.endsWith(' ') ? out.slice(0, -1) : out;
}

export function sanitizeReply(raw: string): string {
  const clean = collapseSpaces(raw);
  if (!clean) return '';
  const lower = clean.toLowerCase();
  for (const term of BLOCKED_TERMS) {
    if (lower.includes(term)) {
      return '';
    }
  }
  return clean;
}

export function buildSystemInstruction(turn: Turn): string {
  const mountedSlices = turn.graph.nodes.map((n) => n.slice);
  return JSON.stringify({
    role: 'Studio Companion',
    branchId: turn.state.branchId,
    rules: [
      'Stage every mix, device, plugin, routing, spatial, or mastering mutation exclusively via stage_graph on branchId for loudness-matched A/B/Delta preview.',
      'Use ONLY exact trackId values from context.daw.tracks or "master".',
      'For studio plugins (pluginId), ALWAYS use op="set_wclap_device" or op="set_wclap_param" (never add_device) and ONLY exact writable parameter names and [min..max] bounds from mountedDomains or discover_domain.',
      'For EQ cuts/boosts with bands[], ALWAYS use op="set_device_param" with device="eq" (or op="set_master_eq" on master).',
      'Use discover_domain before setting parameters on any unmounted domain or unfamiliar studio plugin.',
      'If any tool returns an error, IMMEDIATELY call the corrected tool before giving your final spoken reply.',
      'Use prepare_edit for creative audio edits; never claim credits were spent before user confirmation.',
      'Speak 1-2 crisp producer sentences citing real tracks, frequencies, or dB values. Never mention model names, vendors, or infrastructure.',
    ],
    context: JSON.parse(serializeContext(turn.context)),
    mountedDomains: mountedSlices,
  });
}

export interface SessionOutput {
  reply: string;
  audioBase64?: string;
  mimeType?: string;
  toolRounds: number;
}

/**
 * Executes a single turn over Google's real `gemini-4-live` WebSocket (`v1beta` `BidiGenerateContent`)
 * running the multi-step `toolCall -> executeTool -> sendToolResponse` FSM loop and cleanly tearing
 * down the socket in `finally`.
 */
export async function runSession(turn: Turn, options?: Options): Promise<SessionOutput> {
  if (options?.signal?.aborted) {
    throw Object.assign(new Error('Companion turn aborted'), { name: 'AbortError', statusCode: 499 });
  }

  let client: Client;
  if (options?.client) {
    client = options.client;
  } else {
    const apiKey = process.env.GOOGLE_GENERATIVE_AI_API_KEY?.trim() || '';
    if (!apiKey) {
      throw Object.assign(new Error('Studio companion is not configured'), { statusCode: 503 });
    }
    client = new GoogleGenAI({ apiKey, apiVersion: LIVE_API_VERSION }) as unknown as Client;
  }

  const timeoutMs = Math.min(MAX_TIMEOUT_MS, Math.max(1000, options?.timeoutMs ?? DEFAULT_TIMEOUT_MS));
  const declarations = buildDeclarations(turn.graph.tools);
  const systemInstruction = buildSystemInstruction(turn);

  const audioChunks: Buffer[] = [];
  let audioSampleRate = DEFAULT_OUTPUT_SAMPLE_RATE;
  let audioAlreadyWav = false;
  const outputTranscript: string[] = [];
  const textParts: string[] = [];
  const cancelledIds = new Set<string>();

  let toolRounds = 0;
  let inFlightTools = 0;
  let deferredTurnComplete = false;
  let pendingToolTurnClose = false;
  let receivedPostToolContent = false;
  let lastToolErrored = false;
  let retryGraceTimer: ReturnType<typeof setTimeout> | undefined;
  let turnDone = false;
  let settled = false;
  let session: SessionHandle | null = null;
  let timer: ReturnType<typeof setTimeout> | undefined;

  let resolveDone!: () => void;
  let rejectDone!: (err: Error) => void;
  const donePromise = new Promise<void>((resolve, reject) => {
    resolveDone = resolve;
    rejectDone = reject;
  });

  const clearRetryGrace = () => {
    if (retryGraceTimer) {
      clearTimeout(retryGraceTimer);
      retryGraceTimer = undefined;
    }
  };

  const finishOk = () => {
    if (settled) return;
    clearRetryGrace();
    settled = true;
    resolveDone();
  };

  const finishErr = (err: Error) => {
    if (settled) return;
    clearRetryGrace();
    settled = true;
    rejectDone(err);
  };

  const maybeComplete = () => {
    if (turnDone && inFlightTools === 0) {
      finishOk();
    }
  };

  const evaluateTurnComplete = () => {
    if (pendingToolTurnClose && !receivedPostToolContent) {
      pendingToolTurnClose = false;
      if (audioChunks.length > 0 || outputTranscript.length > 0) {
        // Model already spoke before this tool call; finish cleanly if no follow-up speech arrives
        clearRetryGrace();
        retryGraceTimer = setTimeout(() => {
          turnDone = true;
          maybeComplete();
        }, 1800);
        retryGraceTimer.unref?.();
      }
    } else if (lastToolErrored && toolRounds < MAX_TOOL_ROUNDS) {
      // Allow brief window for model to emit self-corrected tool call right after interim audio turn
      clearRetryGrace();
      retryGraceTimer = setTimeout(() => {
        lastToolErrored = false;
        turnDone = true;
        maybeComplete();
      }, 2000);
      retryGraceTimer.unref?.();
    } else {
      turnDone = true;
      maybeComplete();
    }
  };

  const onMessage = (msg: LiveServerMessage) => {
    if (settled) return;

    if (msg.usageMetadata) {
      const usage: Usage = {
        promptTokens: msg.usageMetadata.promptTokenCount,
        responseTokens: msg.usageMetadata.responseTokenCount,
        totalTokens: msg.usageMetadata.totalTokenCount,
      };
      options?.onUsage?.(usage);
      logCompanion('info', '[StudioCompanion] turn usage', {
        sessionId: turn.state.sessionId,
        ...usage,
      });
    }

    if (msg.toolCallCancellation?.ids?.length) {
      for (const cid of msg.toolCallCancellation.ids) {
        if (cid) cancelledIds.add(cid);
      }
    }

    if (msg.toolCall?.functionCalls?.length) {
      const calls = msg.toolCall.functionCalls;
      clearRetryGrace();
      turnDone = false;
      inFlightTools += 1;
      try {
        if (!settled && session) {
          toolRounds += 1;
          const responses: FunctionResponse[] = [];
          let roundHadError = false;
          for (const call of calls) {
            if (call.id && cancelledIds.has(call.id)) continue;
            if (toolRounds > MAX_TOOL_ROUNDS) {
              responses.push({
                id: call.id || `limit_${toolRounds}`,
                name: call.name || 'unknown',
                response: { error: 'Maximum tool rounds reached for this turn. Summarize concisely now.' },
              });
              continue;
            }
            const executed = executeTool(call, turn);
            if ('error' in executed.response) {
              roundHadError = true;
            }
            responses.push({
              id: executed.id,
              name: executed.name,
              response: executed.response,
            });
          }
          lastToolErrored = roundHadError;
          inFlightTools = Math.max(0, inFlightTools - 1);
          if (responses.length > 0 && !settled) {
            deferredTurnComplete = false;
            pendingToolTurnClose = true;
            receivedPostToolContent = false;
            turnDone = false;
            session.sendToolResponse({ functionResponses: responses });
          } else {
            pendingToolTurnClose = false;
            if (inFlightTools === 0 && deferredTurnComplete && !settled) {
              deferredTurnComplete = false;
              evaluateTurnComplete();
            }
          }
        } else {
          inFlightTools = Math.max(0, inFlightTools - 1);
          pendingToolTurnClose = false;
          if (inFlightTools === 0 && deferredTurnComplete && !settled) {
            deferredTurnComplete = false;
            evaluateTurnComplete();
          }
        }
      } catch (err) {
        inFlightTools = Math.max(0, inFlightTools - 1);
        finishErr(err instanceof Error ? err : new Error('Tool execution failed'));
      }
    }

    const sc = msg.serverContent;
    if (sc) {
      if (sc.outputTranscription?.text) {
        clearRetryGrace();
        outputTranscript.push(sc.outputTranscription.text);
        receivedPostToolContent = true;
        pendingToolTurnClose = false;
      }
      const parts = sc.modelTurn?.parts ?? [];
      for (const part of parts) {
        if (part.inlineData?.data && part.inlineData.mimeType?.toLowerCase().startsWith('audio/')) {
          clearRetryGrace();
          const mime = part.inlineData.mimeType.toLowerCase();
          if (mime.includes('wav')) audioAlreadyWav = true;
          else audioSampleRate = parseSampleRateFromMime(mime, audioSampleRate);
          audioChunks.push(Buffer.from(part.inlineData.data, 'base64'));
          receivedPostToolContent = true;
          pendingToolTurnClose = false;
        } else if (typeof part.text === 'string' && part.text.trim() && !part.thought) {
          clearRetryGrace();
          textParts.push(part.text.trim());
          receivedPostToolContent = true;
          pendingToolTurnClose = false;
        }
      }
      if (sc.turnComplete) {
        if (inFlightTools > 0) {
          deferredTurnComplete = true;
        } else {
          deferredTurnComplete = false;
          evaluateTurnComplete();
        }
      }
    }
  };

  const promptText = turn.input.prompt?.trim() ?? '';
  const pcmAudio = turn.input.audioBase64
    ? normalizeAudioToPcm16(turn.input.audioBase64, turn.input.mimeType)
    : null;

  const onAbort = () => {
    finishErr(Object.assign(new Error('Companion turn aborted'), { name: 'AbortError', statusCode: 499 }));
  };
  options?.signal?.addEventListener('abort', onAbort, { once: true });

  timer = setTimeout(() => {
    finishErr(Object.assign(new Error('Voice control turn timed out'), { statusCode: 504 }));
  }, timeoutMs);
  timer.unref?.();

  try {
    session = await client.live.connect({
      model: LIVE_MODEL,
      config: {
        responseModalities: [Modality.AUDIO],
        outputAudioTranscription: {},
        ...(pcmAudio
          ? {
              inputAudioTranscription: {},
              realtimeInputConfig: {
                automaticActivityDetection: { disabled: true },
              },
            }
          : {}),
        systemInstruction,
        tools: declarations.length > 0 ? [{ functionDeclarations: declarations }] : undefined,
      },
      callbacks: {
        onmessage: onMessage,
        onerror: (errEvent) => {
          if (!settled) {
            const rawMsg = typeof errEvent?.message === 'string' ? errEvent.message : 'WebSocket error';
            const safeMsg = rawMsg.includes('key=') ? rawMsg.slice(0, rawMsg.indexOf('key=')) : rawMsg;
            logCompanion('warn', '[StudioCompanion] Live stream error', {
              sessionId: turn.state.sessionId,
              message: safeMsg,
            });
          }
          finishErr(Object.assign(new Error('Voice control stream interrupted'), { statusCode: 502 }));
        },
        onclose: (closeEvent) => {
          if (turnDone || audioChunks.length > 0 || outputTranscript.length > 0 || textParts.length > 0) {
            finishOk();
          } else if (!settled) {
            logCompanion('warn', '[StudioCompanion] Live session closed unexpectedly', {
              sessionId: turn.state.sessionId,
              code: closeEvent?.code,
              reason: typeof closeEvent?.reason === 'string' ? closeEvent.reason : '',
              wasClean: Boolean(closeEvent?.wasClean),
            });
            finishErr(Object.assign(new Error('Voice control session closed unexpectedly'), { statusCode: 502 }));
          }
        },
      },
    });

    if (pcmAudio) {
      const rawPcm = Buffer.from(pcmAudio.data, 'base64');
      const chunkBytes = 3200; // 100 ms @ 16 kHz mono PCM16
      session.sendRealtimeInput({ activityStart: {} });
      if (promptText) {
        session.sendRealtimeInput({ text: promptText });
      }
      for (let offset = 0; offset < rawPcm.length; offset += chunkBytes) {
        const slice = rawPcm.subarray(offset, Math.min(rawPcm.length, offset + chunkBytes));
        session.sendRealtimeInput({
          audio: { data: slice.toString('base64'), mimeType: pcmAudio.mimeType },
        });
      }
      session.sendRealtimeInput({ activityEnd: {} });
    } else {
      session.sendClientContent({
        turns: [{ role: 'user', parts: [{ text: promptText }] }],
        turnComplete: true,
      });
    }

    await donePromise;
  } finally {
    if (timer) clearTimeout(timer);
    clearRetryGrace();
    options?.signal?.removeEventListener('abort', onAbort);
    try {
      session?.close();
    } catch (closeErr) {
      console.warn('[StudioCompanion] Live socket close failed:', closeErr);
    }
  }

  let audioBase64: string | undefined;
  let mimeType: string | undefined;
  if (audioChunks.length > 0) {
    if (audioAlreadyWav) {
      let firstWave: Wave | null = null;
      const pcmParts: Buffer[] = [];
      for (const chunk of audioChunks) {
        if (chunk.length >= 44 && chunk.subarray(0, 4).toString('ascii') === 'RIFF') {
          try {
            const parsed = readWave(chunk);
            if (!firstWave) firstWave = parsed;
            pcmParts.push(parsed.samples);
            continue;
          } catch {
            // Fall through to raw PCM chunk handling when trailing fragment lacks full RIFF header
          }
        }
        pcmParts.push(chunk);
      }
      const rawPcm = Buffer.concat(pcmParts);
      audioBase64 = (firstWave ? encodeWave(firstWave, rawPcm) : encodeMono16Wave(rawPcm, audioSampleRate)).toString('base64');
      mimeType = 'audio/wav';
    } else {
      const merged = Buffer.concat(audioChunks);
      const wav = encodeMono16Wave(merged, audioSampleRate);
      audioBase64 = wav.toString('base64');
      mimeType = 'audio/wav';
    }
  }

  const rawTranscript = outputTranscript.join('').trim() || textParts.join(' ').trim();
  const safeReply = sanitizeReply(rawTranscript);

  return {
    reply: safeReply,
    ...(audioBase64 ? { audioBase64, mimeType } : {}),
    toolRounds,
  };
}
