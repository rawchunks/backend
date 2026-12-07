import { randomUUID } from 'node:crypto';
import { resolveSongStrudelMetadata } from '../composer/service.js';
import { streamToolTurn, type ToolCall } from '../llm.js';
import { analyzeMix, resolveTrackRole, type AnalyzeReport } from '../mix/analyze.js';
import { calculateMaster } from '../mix/master.js';
import { round1, type Genre, type TargetId } from '../mix/schema.js';
import type { Event, Measurement, Plan, TurnInput } from './schema.js';
import { STUDIO_TOOLS, estimateCompensationDb, validateStagedOperations } from './tools.js';

export const STUDIO_COPILOT_MODEL = 'nvidia/Nemotron-3-Ultra-550b-a55b';

const DEFAULT_STUDIO_TURN_TIMEOUT_MS = 45_000;
const STUDIO_MAX_TOKENS = 1800;

function createAbortError(): Error {
  return Object.assign(new Error('Studio copilot request aborted'), {
    name: 'AbortError',
    statusCode: 499,
  });
}

function extractMeasurements(report: AnalyzeReport | null): Measurement[] {
  if (!report) return [];
  const items: Measurement[] = [];

  for (const m of report.masking.slice(0, 3)) {
    items.push({
      kind: 'masking',
      label: `+${m.overlapDb} dB overlap @ ${m.freqRangeHz[0]}–${m.freqRangeHz[1]} Hz (${m.primaryName} / ${m.maskerName})`,
      valueDb: m.overlapDb,
      freqRangeHz: m.freqRangeHz,
      trackIds: [m.primaryTrackId, m.maskerTrackId],
    });
  }

  for (const h of report.headroom) {
    if (h.recommendedTrimDb <= -1.0) {
      items.push({
        kind: 'headroom',
        label: `${h.name} peak ${h.peakDbfs} dBFS (trim ${h.recommendedTrimDb} dB)`,
        valueDb: h.peakDbfs,
        trackIds: [h.trackId],
      });
    }
  }

  if (report.master.correlation !== null && report.master.correlation < 0.2) {
    items.push({
      kind: 'phase',
      label: `Master phase correlation ${report.master.correlation}`,
      trackIds: ['master'],
    });
  }

  items.push({
    kind: 'loudness',
    label: `Master ${report.master.measuredLufs} LUFS / ${report.master.truePeakDbtp} dBTP (target ${report.master.targetLufs} LUFS)`,
    valueDb: report.master.lufsDeltaDb,
    trackIds: ['master'],
  });

  return items;
}

function buildStudioMessages(params: {
  input: TurnInput;
  bpm: number;
  keyScale: string;
  timeSignature: string;
  activeSection?: string;
  activeLyrics?: string;
  analysis: AnalyzeReport | null;
}): Array<{ role: 'system' | 'user'; content: string }> {
  const { input, bpm, keyScale, timeSignature, activeSection, activeLyrics, analysis } = params;

  const systemPrompt = [
    'You are the Rawchunks Studio Mix & Mastering Copilot. You operate strictly on real, non-destructive DAW parameters staged for loudness-matched A/B preview.',
    'Rules:',
    '- Always inspect the provided session context and measured acoustic telemetry, then call `stage_studio_edits` with 1 to 6 surgical, editable operations.',
    '- Use ONLY exact `trackId` values listed in SESSION TRACKS (or "master").',
    '- Available operations: `add_device`, `set_device_param`, `set_mixer`, `add_automation`, `set_spatial`, `set_master_eq`, `match_lufs`.',
    '- Available stock devices: `eq`, `comp`, `limiter`, `reverb`, `delay`, `saturator`, `pitch`, `modulator`, `spatial`, `sculpt`.',
    '- Write crisp, measured producer copy citing exact frequencies, dB values, and time ranges. Never mention internal models, providers, or backend infrastructure.',
    '- Keep every operation non-destructive and loudness-balanced for blind A/B auditioning.',
  ].join('\n');

  const trackLines = input.tracks.length
    ? input.tracks.map((t) => {
        const role = resolveTrackRole({ name: t.name, role: t.role });
        const flags = [t.solo ? 'SOLO' : '', t.muted ? 'MUTE' : ''].filter(Boolean).join(',');
        const mixerBits = [
          typeof t.volumeDb === 'number' ? `vol=${round1(t.volumeDb)}dB` : '',
          typeof t.pan === 'number' ? `pan=${t.pan}` : '',
          typeof t.width === 'number' ? `width=${t.width}` : '',
          typeof t.hpfHz === 'number' ? `hpf=${Math.round(t.hpfHz)}Hz` : '',
        ]
          .filter(Boolean)
          .join(' ');
        const inlineDevices = (t.devices || [])
          .map((d) => `${d.device}${d.enabled === false ? '(bypass)' : ''}`)
          .join(',');
        return `  - id="${t.id}" name="${t.name}" role=${role}${flags ? ` [${flags}]` : ''}${mixerBits ? ` (${mixerBits})` : ''}${inlineDevices ? ` devices=[${inlineDevices}]` : ''}`;
      })
    : ['  - id="master" name="Master" role=other'];

  const deviceLines = input.activeDevices.length
    ? input.activeDevices.map(
        (d) =>
          `  - trackId="${d.trackId}" device="${d.device}"${d.id ? ` id="${d.id}"` : ''}${d.preset ? ` preset="${d.preset}"` : ''}${d.enabled === false ? ' [bypassed]' : ''}`
      )
    : [];

  const telemetryLines: string[] = [];
  if (analysis) {
    telemetryLines.push(
      `MASTER TELEMETRY: ${analysis.master.measuredLufs} LUFS (target ${analysis.master.targetLufs} LUFS, delta ${analysis.master.lufsDeltaDb >= 0 ? '+' : ''}${analysis.master.lufsDeltaDb} LU) | TruePeak=${analysis.master.truePeakDbtp} dBTP | Crest=${analysis.master.crestDb} dB${analysis.master.correlation !== null ? ` | Corr=${analysis.master.correlation}` : ''}`
    );
    if (analysis.masking.length > 0) {
      telemetryLines.push(
        'DETECTED MASKING:',
        ...analysis.masking.slice(0, 4).map((m) => `  - ${m.summary}`)
      );
    }
    const flaggedHeadroom = analysis.headroom.filter((h) => h.issues.length > 0);
    if (flaggedHeadroom.length > 0) {
      telemetryLines.push(
        'HEADROOM / PHASE DIAGNOSTICS:',
        ...flaggedHeadroom.slice(0, 4).map((h) => `  - ${h.name} (${h.trackId}): ${h.issues.join(' ')}`)
      );
    }
  }

  const userLines = [
    `PRODUCER REQUEST: ${input.prompt.trim()}`,
    `SESSION: ${bpm} BPM | ${timeSignature} | Key: ${keyScale} | Target: ${input.targetLufs.toFixed(1)} LUFS${activeSection ? ` | Section: [${activeSection}]` : ''}`,
    input.selection
      ? `SELECTION: ${input.selection.start.toFixed(2)}s – ${input.selection.end.toFixed(2)}s${input.selection.trackId ? ` (trackId="${input.selection.trackId}")` : ''}`
      : typeof input.playhead === 'number'
        ? `PLAYHEAD: ${input.playhead.toFixed(2)}s`
        : '',
    activeLyrics ? `ACTIVE LYRICS: "${activeLyrics}"` : '',
    'SESSION TRACKS:',
    ...trackLines,
    deviceLines.length ? 'ACTIVE DEVICES:\n' + deviceLines.join('\n') : '',
    telemetryLines.join('\n'),
  ]
    .filter(Boolean)
    .join('\n');

  return [
    { role: 'system', content: systemPrompt },
    { role: 'user', content: userLines },
  ];
}

/**
 * Runs a streaming pure-audio Studio Copilot turn via ReAct tool calls,
 * staging validated, loudness-matched DAW edits for instant client A/B Preview / Apply.
 */
export async function runStudioTurnStream(params: {
  request: TurnInput;
  emit: (event: Event) => void;
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<{ plan: Plan; analysis: AnalyzeReport | null }> {
  const { request, emit, signal, timeoutMs = DEFAULT_STUDIO_TURN_TIMEOUT_MS } = params;

  if (signal?.aborted) {
    throw createAbortError();
  }

  const windowStart = request.selection?.start ?? request.playhead ?? 0;
  const windowEnd =
    request.selection?.end && request.selection.end > windowStart
      ? request.selection.end
      : windowStart + 12;

  const songMeta = await resolveSongStrudelMetadata(request.songId, windowStart, windowEnd);
  if (signal?.aborted) {
    throw createAbortError();
  }

  const bpm = request.bpm ?? songMeta.bpm ?? 120;
  const keyScale = request.keyScale || request.key || songMeta.keyScale || 'C minor';
  const timeSignature = request.timeSignature || songMeta.timeSignature || '4/4';

  const analysis: AnalyzeReport | null = request.meterSnapshot
    ? analyzeMix({
        songId: request.songId,
        targetLufs: request.targetLufs,
        master: request.meterSnapshot.master,
        tracks: request.meterSnapshot.tracks || [],
      })
    : null;

  const measurements = extractMeasurements(analysis);
  const measuredLufs = analysis ? analysis.master.measuredLufs : null;

  if (analysis) {
    emit({
      type: 'analysis',
      measuredLufs,
      targetLufs: request.targetLufs,
      measurements,
      summary: analysis.summary,
    });
  }

  emit({ type: 'status', step: 'Analyzing session telemetry & staging edits...' });

  const messages: any[] = buildStudioMessages({
    input: request,
    bpm,
    keyScale,
    timeSignature,
    activeSection: songMeta.activeSection,
    activeLyrics: songMeta.activeLyrics,
    analysis,
  });

  let stagedPlan: Plan | null = null;
  let lastError = '';

  const handleToolCall = (call: ToolCall): string => {
    let args: Record<string, any> = {};
    if (call.arguments && call.arguments.trim()) {
      try {
        const parsed = JSON.parse(call.arguments);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          throw new Error('Tool arguments must be a JSON object');
        }
        args = parsed;
      } catch (err: any) {
        const detail = err?.message || 'Malformed JSON arguments';
        lastError = `Malformed tool JSON: ${detail}`;
        emit({ type: 'status', step: 'Repairing structured edit payload...' });
        return `json_parse_error: ${detail}. Retry ${call.name} with complete valid JSON.`;
      }
    }

    switch (call.name) {
      case 'inspect_mix_telemetry': {
        if (!request.meterSnapshot) {
          return JSON.stringify({ available: false, note: 'No meterSnapshot supplied in request.' });
        }
        emit({ type: 'status', step: 'Measuring masking & stem headroom...' });
        const customTarget =
          typeof args.targetLufs === 'number' && Number.isFinite(args.targetLufs)
            ? args.targetLufs
            : request.targetLufs;
        const report = analyzeMix({
          songId: request.songId,
          targetLufs: customTarget,
          master: request.meterSnapshot.master,
          tracks: request.meterSnapshot.tracks || [],
        });
        return JSON.stringify({
          scores: report.scores,
          master: report.master,
          masking: report.masking,
          headroom: report.headroom,
          summary: report.summary,
        });
      }
      case 'compute_master_chain': {
        if (!request.meterSnapshot) {
          return JSON.stringify({ available: false, note: 'No master meterSnapshot supplied.' });
        }
        emit({ type: 'status', step: 'Calculating mastering chain...' });
        const target: TargetId =
          args.target === 'CLB' || args.target === 'BRC' ? args.target : 'STR';
        const genre: Genre =
          args.genre === 'club' ||
          args.genre === 'electronic' ||
          args.genre === 'hiphop' ||
          args.genre === 'pop' ||
          args.genre === 'rock' ||
          args.genre === 'acoustic' ||
          args.genre === 'cinematic'
            ? args.genre
            : 'balanced';
        const result = calculateMaster({
          songId: request.songId,
          target,
          genre,
          linearPhase: args.linearPhase !== false,
          source: request.meterSnapshot.master,
        });
        return JSON.stringify(result);
      }
      case 'stage_studio_edits': {
        const title = typeof args.title === 'string' && args.title.trim() ? args.title.trim().toUpperCase().slice(0, 64) : 'STAGED MIX EDITS';
        const rationale = typeof args.rationale === 'string' ? args.rationale.trim() : '';
        if (!rationale) {
          lastError = 'rationale is required';
          return 'validation_error: rationale must be a concise non-empty explanation of the staged edits.';
        }

        const validation = validateStagedOperations(args.operations, request.tracks);
        if (!validation.valid) {
          lastError = validation.error;
          emit({ type: 'status', step: `Refining staged operations: ${validation.error}` });
          return `validation_error: ${validation.error} Fix the invalid operation and call stage_studio_edits again.`;
        }

        const targetLufs =
          typeof args.targetLufs === 'number' && Number.isFinite(args.targetLufs)
            ? round1(Math.max(-26, Math.min(-6, args.targetLufs)))
            : request.targetLufs;

        const compensationDb = estimateCompensationDb(
          validation.operations,
          measuredLufs,
          targetLufs
        );

        const plan: Plan = {
          id: `plan_${randomUUID().slice(0, 12)}`,
          title,
          rationale,
          ...(request.selection && request.selection.end > request.selection.start
            ? { range: { startSec: request.selection.start, endSec: request.selection.end } }
            : {}),
          loudnessMatch: {
            targetLufs,
            measuredLufs,
            compensationDb,
            deltaLufs: 0.0,
            mode: 'ab_loudness_matched',
          },
          operations: validation.operations,
          measurements,
        };

        stagedPlan = plan;
        lastError = '';
        plan.operations.forEach((operation, index) => {
          emit({ type: 'operation', index, operation });
        });
        emit({ type: 'plan', plan });
        return 'ok';
      }
      default:
        return 'unknown_tool';
    }
  };

  for (let turn = 0; turn < 3; turn++) {
    if (signal?.aborted) {
      throw createAbortError();
    }

    const toolOutputs: { call: ToolCall; output: string }[] = [];
    const { calls } = await streamToolTurn({
      model: STUDIO_COPILOT_MODEL,
      messages,
      tools: STUDIO_TOOLS,
      toolChoice: 'required',
      temperature: 0.3,
      maxTokens: STUDIO_MAX_TOKENS,
      timeoutMs,
      errorPrefix: 'Studio copilot turn',
      onToolCallReady: async (call) => {
        if (signal?.aborted) return;
        const output = handleToolCall(call);
        toolOutputs.push({ call, output });
      },
      signal,
    });

    if (signal?.aborted) {
      throw createAbortError();
    }

    if (stagedPlan) {
      break;
    }

    if (!calls.length) break;

    messages.push({
      role: 'assistant',
      content: null,
      tool_calls: calls.map((c) => ({
        id: c.id,
        type: 'function',
        function: { name: c.name, arguments: c.arguments || '{}' },
      })),
    });

    for (const { call, output } of toolOutputs) {
      messages.push({
        role: 'tool',
        tool_call_id: call.id,
        name: call.name,
        content: output,
      });
    }
  }

  if (signal?.aborted) {
    throw createAbortError();
  }

  if (!stagedPlan) {
    throw Object.assign(
      new Error(`Studio copilot failed to stage valid edits${lastError ? `: ${lastError}` : ''}`),
      { statusCode: 502 }
    );
  }

  emit({ type: 'done', plan: stagedPlan });
  return { plan: stagedPlan, analysis };
}
