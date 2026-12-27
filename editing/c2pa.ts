import {
  C2PA_SPEC_VERSION,
  COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI,
  DIGITAL_CAPTURE_URI,
  DIGITAL_CREATION_URI,
  TRAINED_ALGORITHMIC_MEDIA_URI,
  classifyDagProvenance,
  type DagProvenanceInput,
  type DisclosureCategory,
  type StemOrigin,
} from '../generation/provenance.js';

export interface TemporalRegion {
  startSec: number;
  endSec: number;
  origin: StemOrigin;
  digitalSourceType: string;
  action: 'c2pa.created' | 'c2pa.edited' | 'c2pa.transcoded';
  role: DisclosureCategory;
  description: string;
  takeId: string | null;
  trackId: string | null;
  model: string | null;
}

export interface C2paRegionOfInterest {
  region: Array<{
    type: 'temporal';
    time: {
      start: string;
      end: string;
    };
  }>;
  role: string;
  description: string;
}

export interface C2paActionEntry {
  action: 'c2pa.created' | 'c2pa.edited' | 'c2pa.transcoded';
  digitalSourceType: string;
  softwareAgent: { name: string; version: string };
  when: string;
  regionsOfInterest?: C2paRegionOfInterest[];
}

export interface C2paActionsAssertion {
  label: 'c2pa.actions.v2';
  specVersion: string;
  data: {
    actions: C2paActionEntry[];
  };
}

export interface TemporalTakeRecord {
  id: string;
  stem_id?: string | null;
  task?: string | null;
  model?: string | null;
  url?: string | null;
  is_active?: boolean | null;
  editing_start?: number | null;
  editing_end?: number | null;
  created_at?: Date | string | null;
  provenance?: {
    layerName?: string;
    region?: { start?: number; end?: number } | null;
    sourceDuration?: number | null;
    outputDuration?: number | null;
    parameters?: Record<string, unknown>;
  } | null;
}

export interface C2paBuildInput extends Omit<DagProvenanceInput, 'takes'> {
  takes?: ReadonlyArray<TemporalTakeRecord>;
  totalDurationSec?: number | null;
  exportedAt?: string;
}

const AI_EDIT_TASKS = new Set([
  'edit',
  'repaint',
  'extend',
  'lego',
  'layer',
  'complete',
  'accompany',
  'remix',
  'cover',
  'extract',
]);
const AI_CREATE_TASKS = new Set(['text2music']);
const VOCAL_ROLES = new Set(['vocals', 'vocal', 'lead', 'backing', 'backing_vocals', 'choir', 'voice']);
const HUMAN_LANE_KINDS = new Set(['midi', 'synth', 'drums', 'sampler', 'pattern']);

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

function formatTemporalSeconds(sec: number): string {
  return `${round3(Math.max(0, sec)).toFixed(3)}s`;
}

function inferRole(label: string): DisclosureCategory {
  const lower = label.trim().toLowerCase();
  if (VOCAL_ROLES.has(lower)) return 'vocals';
  return 'instrumentation';
}

function sourceTypeForOrigin(origin: StemOrigin, laneKind?: string): string {
  if (origin === 'human') {
    return laneKind && HUMAN_LANE_KINDS.has(laneKind) ? DIGITAL_CREATION_URI : DIGITAL_CAPTURE_URI;
  }
  if (origin === 'composite') {
    return COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI;
  }
  return TRAINED_ALGORITHMIC_MEDIA_URI;
}

function readPositiveNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
}

/**
 * Extracts deterministic temporal segments `[startSec, endSec]` from Neon Merkle-DAG
 * takes and lanes so C2PA v2.5 `regionsOfInterest` identify exact AI-edited vs human bars.
 */
export function extractTemporalRegions(input: C2paBuildInput): TemporalRegion[] {
  const takes = input.takes ?? [];
  const lanes = input.lanes ?? [];
  const regions: TemporalRegion[] = [];

  for (const take of takes) {
    const prov = take.provenance;
    const params = prov?.parameters && typeof prov.parameters === 'object' ? prov.parameters : undefined;
    const regionStart = readPositiveNumber(prov?.region?.start ?? params?.editStart ?? params?.start ?? take.editing_start);
    const regionEnd = readPositiveNumber(prov?.region?.end ?? params?.editEnd ?? params?.end ?? take.editing_end);
    const task = (take.task ?? '').trim().toLowerCase();
    const isSliceTake = (take.model ?? '').trim().toLowerCase() === 'slice';
    const isAiEdit = !isSliceTake && AI_EDIT_TASKS.has(task);
    const isAiCreate = !isSliceTake && AI_CREATE_TASKS.has(task);

    if (regionStart !== null && regionEnd !== null && regionEnd > regionStart) {
      const origin: StemOrigin = isAiEdit || isAiCreate ? 'ai' : 'human';
      const label = prov?.layerName || take.task || 'segment';
      const role = inferRole(label);
      regions.push({
        startSec: round3(regionStart),
        endSec: round3(regionEnd),
        origin,
        digitalSourceType: sourceTypeForOrigin(origin),
        action: isAiCreate ? 'c2pa.created' : 'c2pa.edited',
        role,
        description:
          origin === 'ai'
            ? `AI ${task || 'edit'} region (${formatTemporalSeconds(regionStart)}–${formatTemporalSeconds(regionEnd)})`
            : `Human edit region (${formatTemporalSeconds(regionStart)}–${formatTemporalSeconds(regionEnd)})`,
        takeId: take.id,
        trackId: take.stem_id ?? null,
        model: take.model ?? null,
      });
      continue;
    }

    const duration = readPositiveNumber(prov?.outputDuration ?? prov?.sourceDuration ?? input.totalDurationSec);
    if (duration !== null && duration > 0 && (isAiCreate || isAiEdit)) {
      const origin: StemOrigin = 'ai';
      const label = prov?.layerName || take.task || 'track';
      regions.push({
        startSec: 0,
        endSec: round3(duration),
        origin,
        digitalSourceType: sourceTypeForOrigin(origin),
        action: isAiCreate ? 'c2pa.created' : 'c2pa.edited',
        role: inferRole(label),
        description: `AI ${task} span (0.000s–${formatTemporalSeconds(duration)})`,
        takeId: take.id,
        trackId: take.stem_id ?? null,
        model: take.model ?? null,
      });
    }
  }

  for (const lane of lanes) {
    const cfg = lane.config && typeof lane.config === 'object' ? lane.config : {};
    const clipStart = readPositiveNumber(cfg.startSec ?? cfg.regionStartSec);
    const clipEnd = readPositiveNumber(cfg.endSec ?? cfg.regionEndSec);
    if (clipStart === null || clipEnd === null || clipEnd <= clipStart) continue;

    const explicitOrigin =
      cfg.origin === 'human' || cfg.origin === 'composite' || cfg.origin === 'ai'
        ? cfg.origin
        : lane.kind && HUMAN_LANE_KINDS.has(lane.kind)
          ? 'human'
          : input.songOrigin === 'uploaded' || input.songOrigin === 'recorded'
            ? 'human'
            : 'ai';

    regions.push({
      startSec: round3(clipStart),
      endSec: round3(clipEnd),
      origin: explicitOrigin,
      digitalSourceType: sourceTypeForOrigin(explicitOrigin, lane.kind),
      action: explicitOrigin === 'human' ? 'c2pa.created' : 'c2pa.edited',
      role: inferRole(lane.name),
      description:
        explicitOrigin === 'human'
          ? `Human ${lane.name} clip (${formatTemporalSeconds(clipStart)}–${formatTemporalSeconds(clipEnd)})`
          : `AI ${lane.name} clip (${formatTemporalSeconds(clipStart)}–${formatTemporalSeconds(clipEnd)})`,
      takeId: null,
      trackId: lane.track_id ?? lane.id,
      model: null,
    });
  }

  regions.sort((a, b) => a.startSec - b.startSec || a.endSec - b.endSec);
  return regions;
}

/**
 * Builds a C2PA v2.5 `c2pa.actions.v2` assertion containing temporal `regionsOfInterest`
 * derived from Neon Merkle-DAG edit segments and lane provenance.
 */
export function buildC2paActions(input: C2paBuildInput): C2paActionsAssertion {
  const dag = classifyDagProvenance(input);
  const when = input.exportedAt ?? new Date().toISOString();
  const regions = extractTemporalRegions(input);
  const softwareAgent = { name: 'Rawchunks', version: '2.5.0' };

  const actions: C2paActionEntry[] = [];

  if (regions.length === 0) {
    actions.push({
      action: 'c2pa.created',
      digitalSourceType: dag.digitalSourceType,
      softwareAgent,
      when,
    });
  } else {
    const grouped = new Map<string, TemporalRegion[]>();
    for (const seg of regions) {
      const key = `${seg.action}|${seg.digitalSourceType}`;
      const list = grouped.get(key) ?? [];
      list.push(seg);
      grouped.set(key, list);
    }

    for (const segs of grouped.values()) {
      const first = segs[0];
      actions.push({
        action: first.action,
        digitalSourceType: first.digitalSourceType,
        softwareAgent,
        when,
        regionsOfInterest: segs.map((seg) => ({
          region: [
            {
              type: 'temporal',
              time: {
                start: formatTemporalSeconds(seg.startSec),
                end: formatTemporalSeconds(seg.endSec),
              },
            },
          ],
          role: seg.origin === 'human' ? 'c2pa.captured' : 'c2pa.edited',
          description: seg.description,
        })),
      });
    }
  }

  return {
    label: 'c2pa.actions.v2',
    specVersion: C2PA_SPEC_VERSION,
    data: { actions },
  };
}
