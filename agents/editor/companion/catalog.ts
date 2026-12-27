import {
  creditsFromAtomics,
  priceEdit,
  priceExtract,
  priceIsolate,
  priceVoiceSwap,
} from '../../../broker/pricing.js';
import {
  isSeparableExtractRequest,
  resolveSeparatorChoice,
  type SeparatorMode,
} from '../../../editing/dispatch.js';
import {
  COMPLETE_PRESETS,
  EDIT_PRESETS,
  EXTEND_DELTAS,
  QUALITY_TIERS,
  REMIX_MODES,
  SEPARATOR_MODES,
  TRACK_OPTIONS,
} from '../../../options/catalog.js';
import { TARGETS } from '../../mix/schema.js';
import {
  DEVICES,
  EQ_BAND_TYPES,
  GROUP_BUS_IDS,
  MAX_MOD_ROUTES,
  MAX_MOD_SOURCES,
  MOD_ROUTE_ACTIONS,
  MOD_SOURCE_KINDS,
  operationSchema,
  type Device,
} from '../schema.js';
import {
  CLIPPER_PARAM_BOUNDS,
  EXCITER_PARAM_BOUNDS,
  formatWclapWritableParams,
  listWclapPlugins,
  resolveWclapPlugin,
  type WclapPluginSpec,
} from '../tools.js';
import type { Domain, EditTask, Tier } from './types.js';

export const DOMAINS: readonly Domain[] = [
  'transport',
  'mixing',
  'devices',
  'plugins',
  'routing',
  'mastering',
  'spatial',
  'ai_edit',
] as const;

export const EDIT_TASKS: readonly EditTask[] = [
  'edit',
  'layer',
  'extend',
  'accompany',
  'remix',
  'extract',
  'isolate',
] as const;

export interface FieldSpec {
  type: string;
  required: boolean;
  min?: number;
  max?: number;
  values?: readonly (string | number)[];
}

export interface OpSpec {
  op: string;
  fields: Record<string, FieldSpec>;
}

function unwrapZod(schema: any): { inner: any; required: boolean } {
  let cur = schema;
  let required = true;
  while (cur && typeof cur === 'object') {
    const typeName = cur.type ?? cur._def?.type;
    if (typeName === 'optional' || typeName === 'default' || typeName === 'nullable') {
      if (typeName === 'optional' || typeName === 'default') required = false;
      cur = typeof cur.unwrap === 'function' ? cur.unwrap() : cur._def?.innerType;
      continue;
    }
    break;
  }
  return { inner: cur, required };
}

function describeField(schema: any): FieldSpec {
  const { inner, required } = unwrapZod(schema);
  const typeName = String(inner?.type ?? inner?._def?.type ?? 'unknown');
  const spec: FieldSpec = { type: typeName, required };
  if (typeName === 'number') {
    if (typeof inner.minValue === 'number' && Number.isFinite(inner.minValue)) {
      spec.min = inner.minValue;
    }
    if (typeof inner.maxValue === 'number' && Number.isFinite(inner.maxValue)) {
      spec.max = inner.maxValue;
    }
  } else if (typeName === 'enum' && Array.isArray(inner.options)) {
    spec.values = inner.options;
  } else if (typeName === 'literal' && inner.value !== undefined) {
    spec.values = [inner.value];
  }
  return spec;
}

let cachedOpSpecs: ReadonlyMap<string, OpSpec> | null = null;

/**
 * Introspects `operationSchema.options` directly so operation catalogs remain 100% synced
 * with the live Zod discriminated union without hardcoded field tables.
 */
export function listOperationSpecs(): ReadonlyMap<string, OpSpec> {
  if (cachedOpSpecs) return cachedOpSpecs;
  const map = new Map<string, OpSpec>();
  for (const option of operationSchema.options) {
    const shape = option.shape as Record<string, any>;
    const opLiteral = shape.op?.value ?? shape.op?._def?.value;
    if (typeof opLiteral !== 'string') continue;
    const fields: Record<string, FieldSpec> = {};
    for (const [key, fieldSchema] of Object.entries(shape)) {
      if (key === 'op' || key === 'label' || key === 'summary') continue;
      fields[key] = describeField(fieldSchema);
    }
    map.set(opLiteral, { op: opLiteral, fields });
  }
  cachedOpSpecs = map;
  return map;
}

export function listOperationNames(): string[] {
  return Array.from(listOperationSpecs().keys());
}

function pickOps(names: readonly string[]): OpSpec[] {
  const specs = listOperationSpecs();
  const out: OpSpec[] = [];
  for (const name of names) {
    const hit = specs.get(name);
    if (hit) out.push(hit);
  }
  return out;
}

function formatPluginCompact(plugin: WclapPluginSpec) {
  return {
    id: plugin.id,
    name: plugin.name,
    category: plugin.category,
    ...(plugin.hasSidechain ? { sidechain: true } : {}),
    writableParams: formatWclapWritableParams(plugin),
  };
}

function formatPluginDetail(plugin: WclapPluginSpec) {
  return {
    id: plugin.id,
    name: plugin.name,
    category: plugin.category,
    summary: plugin.summary,
    hasSidechain: plugin.hasSidechain,
    params: plugin.params
      .filter((p) => !p.readonly)
      .map((p) => ({
        key: p.key,
        name: p.name,
        min: p.min,
        max: p.max,
        default: p.default,
        ...(p.unit ? { unit: p.unit } : {}),
        ...(p.stepped ? { stepped: true } : {}),
        ...(p.labels?.length ? { labels: p.labels } : {}),
      })),
  };
}

export function creditsFromAmountWei(amountWei: string): number {
  return Math.max(1, creditsFromAtomics(amountWei));
}

export function estimateEditCost(
  task: EditTask,
  qualityTier: Tier = 'balanced',
  separatorMode?: string,
  options?: { trackName?: string; startSec?: number; endSec?: number; remixMode?: string },
): {
  estimatedCredits: number;
  priceUsd: number;
} {
  if (task === 'isolate') {
    const cleanMode =
      separatorMode === '6stem' ||
      separatorMode === 'drum_kit' ||
      separatorMode === 'dereverb' ||
      separatorMode === 'debleed'
        ? (separatorMode as SeparatorMode)
        : '6stem';
    const { workerModel } = resolveSeparatorChoice(cleanMode, undefined, options?.trackName);
    const cfg = priceIsolate({
      stemType: options?.trackName,
      separatorMode: cleanMode,
      separatorModel: workerModel,
    });
    return {
      estimatedCredits: creditsFromAmountWei(cfg.amountWei),
      priceUsd: cfg.priceUsd,
    };
  }
  if (task === 'extract') {
    const cleanMode =
      separatorMode === '6stem' ||
      separatorMode === 'drum_kit' ||
      separatorMode === 'dereverb' ||
      separatorMode === 'debleed'
        ? (separatorMode as SeparatorMode)
        : undefined;
    const separable = isSeparableExtractRequest({
      task: 'extract',
      trackName: options?.trackName,
      editStart: options?.startSec,
      editEnd: options?.endSec,
      separatorMode: cleanMode,
    });
    const workerModel = separable
      ? resolveSeparatorChoice(cleanMode, undefined, options?.trackName || 'all').workerModel
      : undefined;
    const cfg = priceExtract({
      separable,
      stemType: options?.trackName,
      separatorMode: cleanMode,
      separatorModel: workerModel,
      qualityTier,
      action: 'edit-extract',
    });
    return {
      estimatedCredits: creditsFromAmountWei(cfg.amountWei),
      priceUsd: cfg.priceUsd,
    };
  }
  if (task === 'remix' && options?.remixMode === 'voice') {
    const cfg = priceVoiceSwap();
    return {
      estimatedCredits: creditsFromAmountWei(cfg.amountWei),
      priceUsd: cfg.priceUsd,
    };
  }
  const cfg = priceEdit({ qualityTier, action: task });
  return {
    estimatedCredits: creditsFromAmountWei(cfg.amountWei),
    priceUsd: cfg.priceUsd,
  };
}

export function getDomainSlice(domain: Domain): Record<string, unknown> {
  switch (domain) {
    case 'transport':
      return {
        domain,
        commands: ['play', 'pause', 'stop', 'seek', 'loop', 'select_range'],
        sectionAware: true,
      };
    case 'mixing':
      return {
        domain,
        ops: pickOps(['set_mixer', 'add_automation']),
      };
    case 'devices':
      return {
        domain,
        devices: [...DEVICES],
        eqBandTypes: [...EQ_BAND_TYPES],
        exciterBounds: EXCITER_PARAM_BOUNDS,
        clipperBounds: CLIPPER_PARAM_BOUNDS,
        ops: pickOps(['add_device', 'set_device_param']),
      };
    case 'plugins':
      return {
        domain,
        count: listWclapPlugins().length,
        ops: pickOps(['set_wclap_device', 'set_wclap_param']),
        plugins: listWclapPlugins().map(formatPluginCompact),
      };
    case 'routing':
      return {
        domain,
        groupBuses: [...GROUP_BUS_IDS],
        maxModRoutes: MAX_MOD_ROUTES,
        maxModSources: MAX_MOD_SOURCES,
        modSourceKinds: [...MOD_SOURCE_KINDS],
        modRouteActions: [...MOD_ROUTE_ACTIONS],
        ops: pickOps(['set_bus_routing', 'set_aux_bus', 'set_vca', 'set_tempo_map', 'set_control_room', 'set_mod_routes']),
      };
    case 'mastering':
      return {
        domain,
        targets: Object.values(TARGETS).map((t) => ({
          id: t.id,
          label: t.label,
          targetLufs: t.targetLufs,
          ceilingDbtp: t.ceilingDbtp,
          hpfHz: t.hpfHz,
        })),
        ops: pickOps(['set_master_eq', 'match_lufs']),
      };
    case 'spatial':
      return {
        domain,
        ops: pickOps(['set_spatial']),
      };
    case 'ai_edit':
      return {
        domain,
        tasks: [...EDIT_TASKS],
        qualityTiers: QUALITY_TIERS.map((tier) => ({
          id: tier.id,
          label: tier.label,
          ...estimateEditCost('edit', tier.id),
        })),
        trackOptions: TRACK_OPTIONS.map((t) => t.id),
        separatorModes: SEPARATOR_MODES.map((m) => ({
          id: m.id,
          label: m.label,
          ...estimateEditCost('isolate', 'fast', m.id),
        })),
        editPresets: EDIT_PRESETS.map((p) => p.id),
        remixModes: REMIX_MODES.map((m) => m.id),
        extendDeltasSec: [...EXTEND_DELTAS],
        accompanyPresets: COMPLETE_PRESETS.map((p) => p.id),
        requiresConfirmation: true,
      };
  }
}

const DEVICE_SET = new Set<string>(DEVICES);

export function discoverDomain(domainOrTarget: string, targetId?: string): Record<string, unknown> {
  const cleanDomain = domainOrTarget.trim().toLowerCase();
  const cleanTarget = targetId?.trim().toLowerCase() ?? '';

  if (cleanTarget) {
    const plugin = resolveWclapPlugin(cleanTarget);
    if (plugin) {
      return {
        kind: 'plugin',
        plugin: formatPluginDetail(plugin),
        ops: pickOps(['set_wclap_device', 'set_wclap_param']),
      };
    }
    if (DEVICE_SET.has(cleanTarget)) {
      const device = cleanTarget as Device;
      return {
        kind: 'device',
        device,
        ...(device === 'eq' ? { eqBandTypes: [...EQ_BAND_TYPES] } : {}),
        ...(device === 'exciter' ? { bounds: EXCITER_PARAM_BOUNDS } : {}),
        ...(device === 'clipper' ? { bounds: CLIPPER_PARAM_BOUNDS } : {}),
        ops: pickOps(['add_device', 'set_device_param']),
      };
    }
    const opSpec = listOperationSpecs().get(cleanTarget);
    if (opSpec) {
      return { kind: 'operation', spec: opSpec };
    }
  }

  const directPlugin = resolveWclapPlugin(cleanDomain);
  if (directPlugin) {
    return {
      kind: 'plugin',
      plugin: formatPluginDetail(directPlugin),
      ops: pickOps(['set_wclap_device', 'set_wclap_param']),
    };
  }

  if (cleanDomain === 'all') {
    return {
      kind: 'index',
      domains: [...DOMAINS],
      devices: [...DEVICES],
      operations: listOperationNames(),
      plugins: listWclapPlugins().map((p) => ({ id: p.id, name: p.name, category: p.category })),
    };
  }

  if ((DOMAINS as readonly string[]).includes(cleanDomain)) {
    const domain = cleanDomain as Domain;
    if (domain === 'plugins') {
      return {
        domain,
        count: listWclapPlugins().length,
        ops: pickOps(['set_wclap_device', 'set_wclap_param']),
        plugins: listWclapPlugins().map(formatPluginDetail),
      };
    }
    return getDomainSlice(domain);
  }

  return {
    error: `Unknown domain "${domainOrTarget}". Available domains: ${DOMAINS.join(', ')}.`,
    domains: [...DOMAINS],
  };
}
