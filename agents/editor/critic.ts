import { GoogleGenAI, type Decisions } from '@google/genai';
import { clamp } from '../mix/schema.js';
import { decodeAuditWavBase64, type AuditInput } from './schema.js';

export const STUDIO_CRITIC_MODEL = 'models/gemini-decision-1';
export const STUDIO_CRITIC_API_VERSION = 'v1beta';
export const DEFAULT_CRITIC_TIMEOUT_MS = 8_000;
const MAX_CRITIC_TIMEOUT_MS = 8_000;
const DEFECT_PROBABILITY_THRESHOLD = 0.5;
const MIN_PASSING_TRANSLATION_SCORE = 60;

const TRANSLATION_RUBRIC: string[] = [
  '0/100: Unusable mix with severe clipping, phase collapse, or broken balance.',
  '10/100: Major technical flaws across loudness, tonal balance, and dynamics.',
  '20/100: Muddy or harsh balance with clear artifacts that fail on consumer speakers.',
  '30/100: Rough demo balance with noticeable masking and inconsistent headroom.',
  '40/100: Workable draft but needs substantial EQ, compression, and stereo cleanup.',
  '50/100: Acceptable rough mix with minor tonal or dynamic compromises.',
  '60/100: Solid mix with clean headroom and usable translation across playback systems.',
  '70/100: Well-balanced mix with clear separation, controlled dynamics, and solid depth.',
  '80/100: Release-ready commercial mix with crisp vocals, punchy low-end, and strong translation.',
  '90/100: Polished master-grade mix with cohesive glue, depth, and effortless clarity.',
  '100/100: Reference-grade commercial master translating cleanly on headphones, clubs, and small speakers.',
];

export interface DecisionsClientLike {
  decisions: {
    create(
      params: Decisions.CreateDecisionRequest & { api_version?: string },
      options?: {
        timeout_ms?: number;
        fetch_options?: Omit<RequestInit, 'method' | 'body'>;
      },
    ): Promise<Decisions.CreateDecisionResponse>;
  };
}

export interface CriticCheck {
  detected: boolean;
  probability: number;
  confidence: number;
}

export interface MixAuditResult {
  passed: boolean;
  mixTranslationScore: number;
  checks: {
    pumping: CriticCheck;
    sibilance_harshness: CriticCheck;
    phase_comb: CriticCheck;
    headroom_clip: CriticCheck;
  };
  refinementSuggested: string | null;
  latencyMs: number;
}

export interface AuditMixPreviewParams {
  previewAudioB64: string;
  plan: AuditInput['plan'];
  targetLufs?: number;
  timeoutMs?: number;
}

export interface AuditMixPreviewOptions {
  client?: DecisionsClientLike;
  signal?: AbortSignal;
}

function createAuditAbortError(): Error {
  return Object.assign(new Error('Mix preview audit aborted'), {
    name: 'AbortError',
    statusCode: 499,
  });
}

function buildCriticPrompt(plan: AuditInput['plan'], targetLufs?: number): string {
  const opsSummary = plan.operations
    .slice(0, 8)
    .map((op) => {
      const track = 'trackId' in op ? `${op.trackId}:` : 'master:';
      return `${track}${op.op}${op.summary ? `(${op.summary})` : ''}`;
    })
    .join('; ');
  const contextNote = plan.summary || plan.rationale || '';
  return [
    `Staged mix plan: ${plan.title}`,
    contextNote ? `Intent: ${contextNote}` : '',
    `Operations: ${opsSummary}`,
    typeof targetLufs === 'number' && Number.isFinite(targetLufs) ? `Target loudness: ${targetLufs.toFixed(1)} LUFS` : '',
    'Listen carefully to the attached stereo WAV preview and judge psychoacoustic artifacts and commercial translation.',
  ]
    .filter(Boolean)
    .join('\n');
}

function stripDataUri(b64: string): string {
  const cleaned = b64.trim();
  const idx = cleaned.startsWith('data:') ? cleaned.indexOf(',') : -1;
  return idx >= 0 ? cleaned.slice(idx + 1).trim() : cleaned;
}

function readNoulCheck(raw: unknown): CriticCheck {
  if (!raw || typeof raw !== 'object') {
    return { detected: false, probability: 0, confidence: 0 };
  }
  const ans = raw as Partial<Decisions.NoulAnswer>;
  const prob = typeof ans.noul === 'number' && Number.isFinite(ans.noul) ? clamp(ans.noul, 0, 1) : 0;
  const conf =
    typeof ans.confidence === 'number' && Number.isFinite(ans.confidence)
      ? clamp(ans.confidence, 0, 1)
      : Math.max(prob, 1 - prob);
  return {
    detected: prob >= DEFECT_PROBABILITY_THRESHOLD,
    probability: Math.round(prob * 1000) / 1000,
    confidence: Math.round(conf * 1000) / 1000,
  };
}

function readTranslationScore(raw: unknown): number {
  if (!raw || typeof raw !== 'object') return 0;
  const ans = raw as Partial<Decisions.ScoreAnswer>;
  if (typeof ans.score !== 'number' || !Number.isFinite(ans.score)) return 0;
  const maxLevel = TRANSLATION_RUBRIC.length - 1; // 10
  const legendKeys = ans.legend && typeof ans.legend === 'object' ? Object.keys(ans.legend).map(Number).filter(Number.isFinite) : [];
  const inferredMax = legendKeys.length > 0 ? Math.max(...legendKeys) : maxLevel;
  if (ans.score > maxLevel || inferredMax > maxLevel) {
    return Math.round(clamp(ans.score, 0, 100));
  }
  return Math.round(clamp((ans.score / maxLevel) * 100, 0, 100));
}

function buildRefinementSuggestion(
  checks: MixAuditResult['checks'],
  mixTranslationScore: number,
): string | null {
  const notes: string[] = [];
  if (checks.headroom_clip.detected) {
    notes.push('Lower makeup gain or limiter drive to restore clean true-peak headroom');
  }
  if (checks.pumping.detected) {
    notes.push('Ease bus compression ratio or lengthen release time to eliminate pumping');
  }
  if (checks.sibilance_harshness.detected) {
    notes.push('Apply a focused dynamic cut between 5.5–8 kHz to smooth vocal sibilance and harshness');
  }
  if (checks.phase_comb.detected) {
    notes.push('Reduce stereo widening or check parallel bus polarity to clear comb filtering');
  }
  if (notes.length === 0 && mixTranslationScore < MIN_PASSING_TRANSLATION_SCORE) {
    notes.push('Rebalance tonal tilt and mid-range separation for stronger playback translation');
  }
  return notes.length > 0 ? `${notes.join('. ')}.` : null;
}

/**
 * Stage 2 psychoacoustic critic evaluating a rendered WAV preview with 4 calibrated
 * artifact detectors (`pumping`, `sibilance_harshness`, `phase_comb`, `headroom_clip`)
 * and a 0..100 mix translation rubric score.
 */
export async function auditMixPreview(
  params: AuditMixPreviewParams,
  options?: AuditMixPreviewOptions,
): Promise<MixAuditResult> {
  const callerSignal = options?.signal;
  if (callerSignal?.aborted) {
    throw createAuditAbortError();
  }
  const startedAt = performance.now();
  const wavBuffer = decodeAuditWavBase64(params.previewAudioB64);
  if (!wavBuffer) {
    throw Object.assign(new Error('previewAudioB64 must be a valid base64 RIFF WAV up to 4 MB'), {
      statusCode: 400,
    });
  }

  let client: DecisionsClientLike;
  if (options?.client) {
    client = options.client;
  } else {
    const apiKey = process.env.GOOGLE_GENERATIVE_AI_API_KEY?.trim() || '';
    if (!apiKey) {
      throw Object.assign(new Error('Mix preview audit service is not configured'), {
        statusCode: 503,
      });
    }
    client = new GoogleGenAI({ apiKey, apiVersion: STUDIO_CRITIC_API_VERSION });
  }

  const timeoutMs = Math.min(MAX_CRITIC_TIMEOUT_MS, Math.max(500, params.timeoutMs ?? DEFAULT_CRITIC_TIMEOUT_MS));
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  let onCallerAbort: (() => void) | undefined;

  const requestPayload: Decisions.CreateDecisionRequest = {
    model: STUDIO_CRITIC_MODEL,
    input: [
      {
        type: 'audio',
        data: stripDataUri(params.previewAudioB64),
        mime_type: 'audio/wav',
      },
      {
        type: 'text',
        text: buildCriticPrompt(params.plan, params.targetLufs),
      },
    ],
    questions: {
      pumping: {
        type: 'noul',
        instructions:
          'Does this audio mix exhibit audible compressor or limiter pumping, breathing artifacts, or collapsed transients?',
        criteria: {
          true_description: 'Audible gain pumping, breathing, or crushed transients are present.',
          false_description: 'Dynamics breathe naturally without pumping or transient collapse.',
        },
      },
      sibilance_harshness: {
        type: 'noul',
        instructions:
          'Does this audio mix exhibit excessive vocal sibilance (5–9 kHz) or fatiguing upper-mid harshness (2.5–6 kHz)?',
        criteria: {
          true_description: 'Piercing sibilance or harsh upper-mid resonance is audible.',
          false_description: 'Presence and brilliance bands sound smooth and controlled.',
        },
      },
      phase_comb: {
        type: 'noul',
        instructions:
          'Does this audio mix suffer from audible phase cancellation, hollow comb filtering, or stereo-to-mono collapse?',
        criteria: {
          true_description: 'Hollow comb filtering, phase smear, or low-end cancellation is audible.',
          false_description: 'Stereo image is phase-coherent without comb-filtering artifacts.',
        },
      },
      headroom_clip: {
        type: 'noul',
        instructions:
          'Does this audio mix exhibit audible digital clipping, inter-sample distortion, or crushed true-peak headroom?',
        criteria: {
          true_description: 'Audible clipping, distortion, or over-driven limiting artifacts are present.',
          false_description: 'Clean headroom with no audible clipping or distortion.',
        },
      },
      mix_translation_0_100: {
        type: 'score',
        instructions:
          'Rate how cleanly this mix translates across headphones, studio monitors, club systems, and small speakers (0 = unusable, 10 = reference-grade commercial master).',
        criteria: TRANSLATION_RUBRIC,
      },
    },
  };

  let response: Decisions.CreateDecisionResponse;
  try {
    const candidates: Array<Promise<Decisions.CreateDecisionResponse>> = [
      client.decisions.create(requestPayload, {
        timeout_ms: timeoutMs,
        fetch_options: { signal: controller.signal },
      }),
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => {
          controller.abort();
          reject(Object.assign(new Error('Mix preview audit timed out'), { statusCode: 504 }));
        }, timeoutMs);
        timer.unref?.();
      }),
    ];
    if (callerSignal) {
      candidates.push(
        new Promise<never>((_, reject) => {
          onCallerAbort = () => {
            if (!controller.signal.aborted) controller.abort();
            reject(createAuditAbortError());
          };
          if (callerSignal.aborted) {
            onCallerAbort();
            return;
          }
          callerSignal.addEventListener('abort', onCallerAbort, { once: true });
        }),
      );
    }
    response = await Promise.race(candidates);
  } catch (err) {
    if (callerSignal?.aborted) {
      throw createAuditAbortError();
    }
    throw err;
  } finally {
    if (timer) clearTimeout(timer);
    if (callerSignal && onCallerAbort) callerSignal.removeEventListener('abort', onCallerAbort);
  }

  const answers = response?.answers ?? {};
  const checks: MixAuditResult['checks'] = {
    pumping: readNoulCheck(answers.pumping),
    sibilance_harshness: readNoulCheck(answers.sibilance_harshness),
    phase_comb: readNoulCheck(answers.phase_comb),
    headroom_clip: readNoulCheck(answers.headroom_clip),
  };
  const mixTranslationScore = readTranslationScore(answers.mix_translation_0_100);
  const anyDefect =
    checks.pumping.detected ||
    checks.sibilance_harshness.detected ||
    checks.phase_comb.detected ||
    checks.headroom_clip.detected;
  const passed = !anyDefect && mixTranslationScore >= MIN_PASSING_TRANSLATION_SCORE;
  const refinementSuggested = passed ? null : buildRefinementSuggestion(checks, mixTranslationScore);
  const latencyMs = Math.max(1, Math.round(performance.now() - startedAt));

  return {
    passed,
    mixTranslationScore,
    checks,
    refinementSuggested,
    latencyMs,
  };
}
