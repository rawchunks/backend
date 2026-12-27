import { Type, type FunctionCall, type FunctionDeclaration } from '@google/genai';
import { SEPARATOR_MODES } from '../../../options/catalog.js';
import { analyzeMix } from '../../mix/analyze.js';
import { calculateMaster } from '../../mix/master.js';
import { round1, type Genre, type TargetId } from '../../mix/schema.js';
import { DEVICES, EQ_BAND_TYPES, GROUP_BUS_IDS, MOD_ROUTE_ACTIONS, MOD_SOURCE_KINDS } from '../schema.js';
import { detectErb32MaskingCollisions } from '../service.js';
import {
  estimateCompensationDb,
  formatExciterWritableParamList,
  formatWclapWritableParamList,
  resolveWclapPlugin,
  validateStagedOperations,
} from '../tools.js';
import {
  DOMAINS,
  EDIT_TASKS,
  discoverDomain,
  estimateEditCost,
  listOperationNames,
} from './catalog.js';
import { buildSectionDetail, findSection } from './context.js';
import { transition } from './state.js';
import type {
  EditAction,
  EditTask,
  SeparatorMode,
  StageAction,
  Tier,
  ToolName,
  TransportAction,
  TransportCommand,
  Turn,
} from './types.js';

const TRANSPORT_COMMANDS: readonly TransportCommand[] = [
  'play',
  'pause',
  'stop',
  'seek',
  'loop',
  'select_range',
];

const GENRES: readonly Genre[] = [
  'balanced',
  'club',
  'electronic',
  'hiphop',
  'pop',
  'rock',
  'acoustic',
  'cinematic',
];

function buildAllDeclarations(): Record<ToolName, FunctionDeclaration> {
  const opNames = listOperationNames();

  return {
    discover_domain: {
      name: 'discover_domain',
      description:
        'Load exact parameter schemas, bounds, and capabilities for a DAW domain or a specific studio plugin/device ID on demand.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          domain: {
            type: Type.STRING,
            enum: [...DOMAINS, 'all'],
            description: 'Domain slice to inspect (or "all" for full index).',
          },
          id: {
            type: Type.STRING,
            description:
              'Optional specific plugin ID (e.g. "space.rawchunks.mtrans", "deess"), stock device key (e.g. "exciter"), or operation name.',
          },
        },
        required: ['domain'],
      },
    },

    inspect_mix: {
      name: 'inspect_mix',
      description:
        'Run real acoustic mix diagnostics (LUFS, true-peak headroom, crest factor, phase correlation, ERB32 masking collisions) and optional master chain calculation.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          trackId: {
            type: Type.STRING,
            description: 'Optional trackId to focus headroom and masking diagnostics.',
          },
          targetLufs: {
            type: Type.NUMBER,
            description: 'Target integrated loudness in LUFS (e.g. -14, -9, -23).',
          },
          preset: {
            type: Type.STRING,
            enum: ['STR', 'CLB', 'BRC'],
            description: 'Optional mastering standard to calculate.',
          },
          genre: {
            type: Type.STRING,
            enum: [...GENRES],
            description: 'Optional tonal tilt profile for master calculation.',
          },
        },
      },
    },

    inspect_section: {
      name: 'inspect_section',
      description:
        'Inspect a single song section by sectionId, label (e.g. "Chorus 1", "Bridge"), or time range to load its bar acoustics, strong hits, segments, chords, and word-timed lyrics.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          sectionId: {
            type: Type.STRING,
            description: 'Exact section id from song.sections (e.g. "sec-03").',
          },
          label: {
            type: Type.STRING,
            description: 'Section label to look up (e.g. "Chorus 1", "Verse 2", "Bridge").',
          },
          startSec: {
            type: Type.NUMBER,
            description: 'Optional start timestamp in seconds.',
          },
          endSec: {
            type: Type.NUMBER,
            description: 'Optional end timestamp in seconds.',
          },
        },
      },
    },

    transport: {
      name: 'transport',
      description:
        'Control DAW playback transport or timeline selection (play, pause, stop, seek, loop, select_range), supporting named song sections.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          command: {
            type: Type.STRING,
            enum: [...TRANSPORT_COMMANDS],
            description: 'Transport or range selection command.',
          },
          positionSec: {
            type: Type.NUMBER,
            description: 'Target playhead position in seconds for seek.',
          },
          startSec: {
            type: Type.NUMBER,
            description: 'Range start in seconds for loop or select_range.',
          },
          endSec: {
            type: Type.NUMBER,
            description: 'Range end in seconds for loop or select_range.',
          },
          sectionLabel: {
            type: Type.STRING,
            description: 'Optional named song section resolved from real song timestamps (e.g. "Chorus 1").',
          },
          trackId: {
            type: Type.STRING,
            description: 'Optional trackId to focus when selecting a range.',
          },
        },
        required: ['command'],
      },
    },

    stage_graph: {
      name: 'stage_graph',
      description:
        'Stage an ordered multi-step DAW operation graph on the isolated preview branch for loudness-matched A/B/Delta review.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          title: {
            type: Type.STRING,
            description: 'Short uppercase title (2-4 words, e.g. "VOCAL PRESENCE").',
          },
          rationale: {
            type: Type.STRING,
            description: 'Concise producer explanation citing exact tracks, frequencies, or dB values.',
          },
          targetLufs: {
            type: Type.NUMBER,
            description: 'Target loudness in LUFS for A/B loudness matching (e.g. -14.0).',
          },
          operations: {
            type: Type.ARRAY,
            description: 'Ordered list of 1 to 8 validated DAW operations.',
            items: {
              type: Type.OBJECT,
              properties: {
                op: {
                  type: Type.STRING,
                  enum: opNames,
                  description:
                    'Exact DAW op: use set_wclap_device/set_wclap_param for pluginId, set_device_param (device="eq") for track EQ bands, set_master_eq for master EQ bands, add_device for stock devices only.',
                },
                trackId: { type: Type.STRING, description: 'Exact trackId from context or "master".' },
                deviceId: { type: Type.STRING },
                device: {
                  type: Type.STRING,
                  enum: [...DEVICES],
                  description: 'Stock device key for add_device / set_device_param.',
                },
                pluginId: {
                  type: Type.STRING,
                  description: 'Exact studio plugin ID for set_wclap_device / set_wclap_param.',
                },
                bypass: { type: Type.BOOLEAN },
                slot: { type: Type.NUMBER },
                preset: { type: Type.STRING },
                paramsJson: {
                  type: Type.STRING,
                  description:
                    'JSON object string of flat parameter key-value pairs using ONLY exact writable parameter names & [min..max] bounds from mountedDomains or discover_domain (e.g. "{\\"Low Attack\\":0.35,\\"Mix\\":0.8}"). Never invent parameter names.',
                },
                bands: {
                  type: Type.ARRAY,
                  description: 'Top-level EQ band array for set_master_eq or EQ set_device_param.',
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      index: { type: Type.NUMBER },
                      id: { type: Type.STRING },
                      freqHz: { type: Type.NUMBER },
                      gainDb: { type: Type.NUMBER },
                      q: { type: Type.NUMBER },
                      type: { type: Type.STRING, enum: [...EQ_BAND_TYPES] },
                      channel: { type: Type.STRING, enum: ['stereo', 'mid', 'side'] },
                      dynamicDb: { type: Type.NUMBER },
                      sidechainTrackId: { type: Type.STRING },
                      enabled: { type: Type.BOOLEAN },
                    },
                    required: ['freqHz', 'gainDb'],
                  },
                },
                linearPhase: { type: Type.BOOLEAN },
                volumeDb: { type: Type.NUMBER },
                trimDb: { type: Type.NUMBER },
                pan: { type: Type.NUMBER },
                width: { type: Type.NUMBER },
                hpfHz: { type: Type.NUMBER },
                mute: { type: Type.BOOLEAN },
                solo: { type: Type.BOOLEAN },
                polarity: { type: Type.BOOLEAN },
                mono: { type: Type.BOOLEAN },
                groupId: { type: Type.STRING, enum: [...GROUP_BUS_IDS] },
                sendA: { type: Type.NUMBER },
                sendB: { type: Type.NUMBER },
                sidechainSource: { type: Type.STRING },
                vcaId: { type: Type.STRING },
                name: { type: Type.STRING },
                gainDb: { type: Type.NUMBER },
                memberTrackIds: { type: Type.ARRAY, items: { type: Type.STRING } },
                auxId: { type: Type.STRING },
                sendLevel: { type: Type.NUMBER },
                preFader: { type: Type.BOOLEAN },
                soloSafe: { type: Type.BOOLEAN },
                returnGainDb: { type: Type.NUMBER },
                monitorLevelDb: { type: Type.NUMBER },
                dimEnabled: { type: Type.BOOLEAN },
                dimDb: { type: Type.NUMBER },
                monoCheck: { type: Type.BOOLEAN },
                refSource: { type: Type.STRING, enum: ['mix', 'ref', 'delta'] },
                calibrationProfile: {
                  type: Type.STRING,
                  enum: ['flat', 'studio-monitors', 'headphones-open', 'headphones-closed', 'car', 'phone'],
                },
                action: {
                  type: Type.STRING,
                  enum: [...MOD_ROUTE_ACTIONS],
                  description: 'For set_mod_routes: upsert, remove, replace, or clear.',
                },
                sources: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      id: { type: Type.NUMBER },
                      kind: { type: Type.STRING, enum: [...MOD_SOURCE_KINDS] },
                      p0: { type: Type.NUMBER },
                      p1: { type: Type.NUMBER },
                      p2: { type: Type.NUMBER },
                      p3: { type: Type.NUMBER },
                    },
                    required: ['id', 'kind'],
                  },
                },
                routes: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      id: { type: Type.STRING },
                      slot: { type: Type.NUMBER },
                      srcId: { type: Type.NUMBER },
                      sourceTrackId: { type: Type.STRING },
                      sourceId: { type: Type.STRING },
                      sourceKind: { type: Type.STRING, enum: [...MOD_SOURCE_KINDS] },
                      targetTrackId: { type: Type.STRING },
                      targetDeviceId: { type: Type.STRING },
                      targetParam: { type: Type.STRING },
                      depth: { type: Type.NUMBER },
                      bipolar: { type: Type.BOOLEAN },
                      curve: { type: Type.NUMBER },
                      deviceName: { type: Type.STRING },
                      deviceKind: { type: Type.STRING, enum: [...DEVICES] },
                    },
                    required: ['id', 'targetTrackId', 'targetDeviceId', 'targetParam', 'depth'],
                  },
                },
                removeRouteIds: {
                  type: Type.ARRAY,
                  items: { type: Type.STRING },
                },
                parameter: { type: Type.STRING },
                mode: { type: Type.STRING, enum: ['absolute', 'trim'] },
                points: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      timeSec: { type: Type.NUMBER },
                      value: { type: Type.NUMBER },
                      curve: { type: Type.STRING },
                      rampSec: { type: Type.NUMBER },
                      bpm: { type: Type.NUMBER },
                      meterNumerator: { type: Type.NUMBER },
                      meterDenominator: { type: Type.NUMBER },
                    },
                    required: ['timeSec'],
                  },
                },
                azimuthDeg: { type: Type.NUMBER },
                elevationDeg: { type: Type.NUMBER },
                distance: { type: Type.NUMBER },
                spread: { type: Type.NUMBER },
                roomSize: { type: Type.NUMBER },
                binaural: { type: Type.BOOLEAN },
                targetLufs: { type: Type.NUMBER },
                ceilingDbtp: { type: Type.NUMBER },
                makeupGainDb: { type: Type.NUMBER },
                autoLevelPreview: { type: Type.BOOLEAN },
                label: { type: Type.STRING },
                summary: { type: Type.STRING },
              },
              required: ['op'],
            },
          },
        },
        required: ['title', 'operations'],
      },
    },

    prepare_edit: {
      name: 'prepare_edit',
      description:
        'Stage a localized creative audio deck proposal with transparent credit cost preview; never executes or charges extra credits without user confirmation.',
      parameters: {
        type: Type.OBJECT,
        properties: {
          task: {
            type: Type.STRING,
            enum: [...EDIT_TASKS],
            description: 'Creative edit task kind.',
          },
          startSec: { type: Type.NUMBER, description: 'Region start timestamp in seconds.' },
          endSec: { type: Type.NUMBER, description: 'Region end timestamp in seconds.' },
          sectionLabel: {
            type: Type.STRING,
            description: 'Optional song section label to resolve exact startSec/endSec.',
          },
          prompt: {
            type: Type.STRING,
            description: 'Concise musical direction for the prepared edit.',
          },
          trackName: {
            type: Type.STRING,
            description: 'Optional instrument or target track name.',
          },
          qualityTier: {
            type: Type.STRING,
            enum: ['fast', 'balanced', 'master'],
            description: 'Quality tier controlling fidelity and credit preview.',
          },
          separatorMode: {
            type: Type.STRING,
            enum: SEPARATOR_MODES.map((m) => m.id),
            description: 'Optional stem separation mode for extract/isolate tasks.',
          },
        },
        required: ['task', 'prompt'],
      },
    },
  };
}

let cachedDeclarations: Record<ToolName, FunctionDeclaration> | null = null;

export function buildDeclarations(allowed: readonly ToolName[]): FunctionDeclaration[] {
  if (!cachedDeclarations) {
    cachedDeclarations = buildAllDeclarations();
  }
  const out: FunctionDeclaration[] = [];
  const seen = new Set<ToolName>();
  for (const name of allowed) {
    if (seen.has(name)) continue;
    seen.add(name);
    const decl = cachedDeclarations[name];
    if (decl) out.push(decl);
  }
  return out;
}

function asFinite(val: unknown): number | undefined {
  return typeof val === 'number' && Number.isFinite(val) ? val : undefined;
}

function asString(val: unknown): string {
  return typeof val === 'string' ? val.trim() : '';
}

function prepareRawOperations(rawOps: unknown): { ok: true; ops: unknown[] } | { ok: false; error: string } {
  if (!Array.isArray(rawOps) || rawOps.length === 0) {
    return { ok: false, error: 'operations must be a non-empty array of DAW operations.' };
  }
  const out: unknown[] = [];
  for (let i = 0; i < rawOps.length; i++) {
    const item = rawOps[i];
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      out.push(item);
      continue;
    }
    const copy: Record<string, unknown> = { ...(item as Record<string, unknown>) };
    if (typeof copy.paramsJson === 'string' && copy.paramsJson.trim()) {
      try {
        const parsed: unknown = JSON.parse(copy.paramsJson);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          return { ok: false, error: `Operation #${i + 1} paramsJson must decode to a JSON object.` };
        }
        copy.params = copy.params && typeof copy.params === 'object'
          ? { ...(parsed as Record<string, unknown>), ...(copy.params as Record<string, unknown>) }
          : parsed;
      } catch (err) {
        const detail = err instanceof Error ? err.message : 'invalid JSON';
        return { ok: false, error: `Operation #${i + 1} paramsJson is not valid JSON (${detail}).` };
      }
      delete copy.paramsJson;
    }
    out.push(copy);
  }
  return { ok: true, ops: out };
}

export interface ToolExecution {
  id: string;
  name: string;
  response: Record<string, unknown>;
}

/**
 * Executes a single Gemini Live function call against real backend DSP/analysis/validation
 * engines and updates the companion FSM state.
 */
export function executeTool(call: FunctionCall, turn: Turn): ToolExecution {
  const id = asString(call.id) || `call_${Date.now()}`;
  const name = asString(call.name);
  const args: Record<string, unknown> =
    call.args && typeof call.args === 'object' && !Array.isArray(call.args)
      ? (call.args as Record<string, unknown>)
      : {};

  switch (name) {
    case 'discover_domain': {
      transition(turn.state, 'inspecting');
      const domain = asString(args.domain) || 'all';
      const targetId = asString(args.id) || asString(args.targetId) || undefined;
      return {
        id,
        name,
        response: { output: discoverDomain(domain, targetId) },
      };
    }

    case 'inspect_mix': {
      transition(turn.state, 'inspecting');
      if (!turn.context.rawMeters) {
        return {
          id,
          name,
          response: {
            output: {
              available: false,
              note: 'No live meter telemetry was attached to this turn; rely on track mixer states.',
            },
          },
        };
      }
      const focusTrackId = asString(args.trackId) || undefined;
      const targetLufs = asFinite(args.targetLufs) ?? turn.context.targetLufs;
      const report = analyzeMix({
        songId: turn.context.song.id,
        targetLufs,
        master: turn.context.rawMeters.master,
        tracks: turn.context.rawMeters.tracks ?? [],
      });
      const erbCollisions = detectErb32MaskingCollisions(turn.context.rawMeters.tracks);
      const rawPreset = asString(args.preset).toUpperCase();
      const preset: TargetId =
        rawPreset === 'CLB' || rawPreset === 'BRC'
          ? rawPreset
          : targetLufs >= -11
            ? 'CLB'
            : targetLufs <= -19
              ? 'BRC'
              : 'STR';
      const rawGenre = asString(args.genre).toLowerCase();
      const genre: Genre = (GENRES as readonly string[]).includes(rawGenre)
        ? (rawGenre as Genre)
        : 'balanced';
      const masterPlan = calculateMaster({
        songId: turn.context.song.id,
        target: preset,
        genre,
        linearPhase: true,
        source: turn.context.rawMeters.master,
      });

      const filteredMasking = focusTrackId
        ? report.masking.filter((m) => m.primaryTrackId === focusTrackId || m.maskerTrackId === focusTrackId)
        : report.masking;
      const filteredErb = focusTrackId
        ? erbCollisions.filter((c) => c.primaryTrackId === focusTrackId || c.maskerTrackId === focusTrackId)
        : erbCollisions;
      const filteredHeadroom = focusTrackId
        ? report.headroom.filter((h) => h.trackId === focusTrackId)
        : report.headroom;

      return {
        id,
        name,
        response: {
          output: {
            ...(focusTrackId ? { focusTrackId } : {}),
            scores: report.scores,
            master: report.master,
            masking: filteredMasking.slice(0, 5),
            erbMasking: filteredErb.slice(0, 4),
            headroom: filteredHeadroom,
            masterTarget: {
              preset: masterPlan.preset,
              targetLufs: masterPlan.targetLufs,
              ceilingDbtp: masterPlan.ceilingDbtp,
              limiterDriveDb: masterPlan.chain.limiter.driveDb,
              predictedGrDb: masterPlan.chain.limiter.predictedGrDb,
              compRatio: masterPlan.chain.compressor.ratio,
              hpfHz: masterPlan.chain.eq.hpfHz,
              abCompensationDb: masterPlan.loudnessMatch.abCompensationDb,
            },
            summary: report.summary,
          },
        },
      };
    }

    case 'inspect_section': {
      transition(turn.state, 'inspecting');
      const sectionId = asString(args.sectionId) || undefined;
      const label = asString(args.label) || undefined;
      const startSec = asFinite(args.startSec);
      const endSec = asFinite(args.endSec);
      return {
        id,
        name,
        response: {
          output: buildSectionDetail(turn.context, { sectionId, label, startSec, endSec }),
        },
      };
    }

    case 'transport': {
      const cmdRaw = asString(args.command).toLowerCase() as TransportCommand;
      if (!TRANSPORT_COMMANDS.includes(cmdRaw)) {
        return {
          id,
          name,
          response: {
            error: `Invalid transport command "${cmdRaw}". Valid commands: ${TRANSPORT_COMMANDS.join(', ')}.`,
          },
        };
      }

      let positionSec = asFinite(args.positionSec);
      let startSec = asFinite(args.startSec);
      let endSec = asFinite(args.endSec);
      const sectionLabel = asString(args.sectionLabel) || undefined;
      const trackId = asString(args.trackId) || undefined;

      if (sectionLabel) {
        const matchedSection = findSection(turn.context.song.sections, { label: sectionLabel });
        if (!matchedSection) {
          return {
            id,
            name,
            response: {
              error: `Section "${sectionLabel}" not found.`,
              availableSections: turn.context.song.sections.map((s) => s.label),
            },
          };
        }
        if (cmdRaw === 'seek') {
          positionSec = matchedSection.startSec;
        } else if (cmdRaw === 'loop' || cmdRaw === 'select_range') {
          startSec = matchedSection.startSec;
          endSec = matchedSection.endSec;
        }
      }

      if (cmdRaw === 'seek' && (positionSec === undefined || positionSec < 0)) {
        return {
          id,
          name,
          response: { error: 'seek requires a non-negative positionSec or valid sectionLabel.' },
        };
      }
      if ((cmdRaw === 'loop' || cmdRaw === 'select_range') && (startSec === undefined || endSec === undefined || endSec <= startSec)) {
        return {
          id,
          name,
          response: { error: `${cmdRaw} requires startSec < endSec or a valid sectionLabel.` },
        };
      }

      transition(turn.state, 'staging');
      const action: TransportAction = {
        type: 'transport',
        branchId: turn.state.branchId,
        staged: true,
        command: cmdRaw,
        ...(positionSec !== undefined ? { positionSec: round1(positionSec) } : {}),
        ...(startSec !== undefined ? { startSec: round1(startSec) } : {}),
        ...(endSec !== undefined ? { endSec: round1(endSec) } : {}),
        ...(sectionLabel ? { sectionLabel } : {}),
        ...(trackId ? { trackId } : {}),
      };
      turn.state.actions.push(action);

      return {
        id,
        name,
        response: { output: { ok: true, action } },
      };
    }

    case 'stage_graph': {
      const prepared = prepareRawOperations(args.operations);
      if (!prepared.ok) {
        return {
          id,
          name,
          response: { error: prepared.error, hint: 'Fix the operation payload and call stage_graph again.' },
        };
      }

      const checked = validateStagedOperations(prepared.ops, turn.context.rawTracks);
      if (!checked.valid) {
        const hasPluginOnStockOp = prepared.ops.some((item) => {
          if (!item || typeof item !== 'object') return false;
          const rec = item as Record<string, unknown>;
          return (
            typeof rec.pluginId === 'string' &&
            (rec.op === 'add_device' || rec.op === 'set_device_param')
          );
        });
        const hasBandsOnAddDevice = prepared.ops.some((item) => {
          if (!item || typeof item !== 'object') return false;
          const rec = item as Record<string, unknown>;
          return rec.op === 'add_device' && Array.isArray(rec.bands);
        });
        const validPluginParams: Record<string, string[]> = {};
        for (const item of prepared.ops) {
          if (!item || typeof item !== 'object') continue;
          const rec = item as Record<string, unknown>;
          if (typeof rec.pluginId === 'string') {
            const plugin = resolveWclapPlugin(rec.pluginId);
            if (plugin && !validPluginParams[plugin.id]) {
              validPluginParams[plugin.id] = formatWclapWritableParamList(plugin);
            }
          } else if (rec.device === 'exciter' && !validPluginParams.exciter) {
            validPluginParams.exciter = formatExciterWritableParamList();
          }
        }
        const hintParts: string[] = [];
        if (hasPluginOnStockOp) {
          hintParts.push('For any studio plugin (pluginId), use op="set_wclap_device" or op="set_wclap_param" instead of add_device.');
        }
        if (hasBandsOnAddDevice) {
          hintParts.push('For EQ bands[], use op="set_device_param" with device="eq" (or op="set_master_eq" on master).');
        }
        hintParts.push('Fix the invalid operation and IMMEDIATELY call stage_graph again before speaking your reply.');
        return {
          id,
          name,
          response: {
            error: checked.error,
            retryRequired: true,
            ...(Object.keys(validPluginParams).length > 0 ? { validPluginParams } : {}),
            hint: hintParts.join(' '),
          },
        };
      }

      const title = asString(args.title).toUpperCase().slice(0, 64) || 'STAGED MIX';
      const rationale = asString(args.rationale).slice(0, 400) || undefined;
      const targetLufs = round1(
        Math.max(-26, Math.min(-6, asFinite(args.targetLufs) ?? turn.context.targetLufs)),
      );
      const compensationDb = estimateCompensationDb(
        checked.operations,
        turn.context.meters?.measuredLufs ?? null,
        targetLufs,
      );

      transition(turn.state, 'staging');
      const action: StageAction = {
        type: 'stage_graph',
        branchId: turn.state.branchId,
        staged: true,
        title,
        ...(rationale ? { rationale } : {}),
        operations: checked.operations,
        compensationDb,
        targetLufs,
      };
      turn.state.actions.push(action);
      turn.state.stagedCount += checked.operations.length;

      return {
        id,
        name,
        response: {
          output: {
            ok: true,
            branchId: turn.state.branchId,
            staged: true,
            operationCount: checked.operations.length,
            compensationDb,
            targetLufs,
            operations: checked.operations.map((o) => ({
              op: o.op,
              label: o.label,
              summary: o.summary,
            })),
          },
        },
      };
    }

    case 'prepare_edit': {
      const rawTask = asString(args.task).toLowerCase() as EditTask;
      if (!EDIT_TASKS.includes(rawTask)) {
        return {
          id,
          name,
          response: { error: `Invalid edit task "${rawTask}". Valid tasks: ${EDIT_TASKS.join(', ')}.` },
        };
      }
      const prompt = asString(args.prompt);
      if (!prompt) {
        return {
          id,
          name,
          response: { error: 'prepare_edit requires a concise non-empty prompt.' },
        };
      }

      const sectionLabel = asString(args.sectionLabel) || undefined;
      const matchedSection = sectionLabel
        ? findSection(turn.context.song.sections, { label: sectionLabel })
        : null;

      const explicitStart = asFinite(args.startSec);
      const explicitEnd = asFinite(args.endSec);
      const hasExplicitRegion = explicitStart !== undefined || explicitEnd !== undefined || Boolean(matchedSection);

      let startSec: number | undefined;
      let endSec: number | undefined;
      if (rawTask !== 'extract' || hasExplicitRegion) {
        let resolvedStart =
          explicitStart ?? matchedSection?.startSec ?? turn.context.selection?.start ?? turn.context.playheadSec;
        let resolvedEnd =
          explicitEnd ?? matchedSection?.endSec ?? turn.context.selection?.end ?? resolvedStart + 15;
        resolvedStart = Math.max(0, round1(resolvedStart));
        const maxDur = turn.context.song.durationSec ?? 300;
        resolvedEnd = round1(Math.max(resolvedStart + 1, Math.min(maxDur, resolvedEnd)));
        startSec = resolvedStart;
        endSec = resolvedEnd;
      }

      const rawTier = asString(args.qualityTier).toLowerCase();
      const qualityTier: Tier =
        rawTier === 'master' ? 'master' : rawTier === 'fast' ? 'fast' : 'balanced';
      const rawSepMode = asString(args.separatorMode).toLowerCase();
      const parsedSeparatorMode: SeparatorMode | undefined =
        rawSepMode === '6stem' ||
        rawSepMode === 'drum_kit' ||
        rawSepMode === 'dereverb' ||
        rawSepMode === 'debleed'
          ? rawSepMode
          : undefined;
      const separatorMode: SeparatorMode | undefined =
        rawTask === 'isolate' ? (parsedSeparatorMode ?? '6stem') : parsedSeparatorMode;
      const trackName = asString(args.trackName) || undefined;
      const { estimatedCredits, priceUsd } = estimateEditCost(rawTask, qualityTier, separatorMode, {
        trackName,
        startSec,
        endSec,
      });

      const matchedTrack = trackName
        ? turn.context.tracks.find(
            (t) =>
              t.id.toLowerCase() === trackName.toLowerCase() ||
              t.name.toLowerCase() === trackName.toLowerCase(),
          )
        : undefined;

      transition(turn.state, 'confirming');
      const action: EditAction = {
        type: 'prepare_edit',
        branchId: turn.state.branchId,
        staged: true,
        task: rawTask,
        ...(startSec !== undefined ? { startSec } : {}),
        ...(endSec !== undefined ? { endSec } : {}),
        prompt: prompt.slice(0, 320),
        ...(trackName ? { trackName } : {}),
        ...(matchedTrack ? { trackId: matchedTrack.id } : {}),
        qualityTier,
        ...(separatorMode ? { separatorMode } : {}),
        estimatedCredits,
        priceUsd,
        requiresConfirmation: true,
      };
      turn.state.actions.push(action);

      return {
        id,
        name,
        response: {
          output: {
            ok: true,
            staged: true,
            requiresConfirmation: true,
            action,
          },
        },
      };
    }

    default:
      return {
        id,
        name,
        response: { error: `Unknown tool "${name}".` },
      };
  }
}
