import type {
  LiveConnectParameters,
  LiveSendClientContentParameters,
  LiveSendRealtimeInputParameters,
  LiveSendToolResponseParameters,
} from '@google/genai';
import type { Score } from '../../director/types.js';
import type { LiveSessionInput, Plan } from '../schema.js';

export type Stage =
  | 'idle'
  | 'ready'
  | 'inspecting'
  | 'staging'
  | 'confirming'
  | 'done'
  | 'error';

export type Domain =
  | 'transport'
  | 'mixing'
  | 'devices'
  | 'plugins'
  | 'routing'
  | 'mastering'
  | 'spatial'
  | 'ai_edit';

export type Intent =
  | 'transport'
  | 'inspect'
  | 'mix'
  | 'master'
  | 'route'
  | 'spatial'
  | 'edit'
  | 'multi';

export type ToolName =
  | 'discover_domain'
  | 'inspect_mix'
  | 'inspect_section'
  | 'transport'
  | 'stage_graph'
  | 'prepare_edit';

export type EditTask =
  | 'edit'
  | 'layer'
  | 'extend'
  | 'accompany'
  | 'remix'
  | 'extract'
  | 'isolate';

export type Tier = 'fast' | 'balanced' | 'master';

export type TransportCommand =
  | 'play'
  | 'pause'
  | 'stop'
  | 'seek'
  | 'loop'
  | 'select_range';

export interface LyricLine {
  text: string;
  startSec?: number;
  endSec?: number;
  words?: Array<{ text: string; startMs: number; endMs: number }>;
}

export interface Section {
  id: string;
  label: string;
  startSec: number;
  endSec: number;
  energy?: number;
  tags?: string[];
  chords?: string[];
  lyrics: LyricLine[];
}

export interface TrackDevice {
  id?: string;
  device: string;
  pluginId?: string;
  enabled: boolean;
  preset?: string;
  params?: Record<string, unknown>;
}

export interface Track {
  id: string;
  name: string;
  role: string;
  volumeDb?: number;
  pan?: number;
  width?: number;
  trimDb?: number;
  hpfHz?: number;
  muted?: boolean;
  solo?: boolean;
  devices: TrackDevice[];
}

export interface Masking {
  zone?: string;
  primaryTrackId: string;
  primaryName: string;
  maskerTrackId: string;
  maskerName: string;
  freqRangeHz: readonly [number, number];
  overlapDb: number;
  summary: string;
}

export interface Headroom {
  trackId: string;
  name: string;
  peakDbfs: number;
  recommendedTrimDb: number;
  recommendedHpfHz: number | null;
}

export interface Meters {
  measuredLufs: number;
  targetLufs: number;
  lufsDeltaDb: number;
  truePeakDbtp: number;
  headroomDb: number;
  crestDb: number;
  correlation: number | null;
  bands: number[] | null;
  warnings: string[];
  masking: Masking[];
  headroom: Headroom[];
}

export interface Song {
  id: string;
  title?: string;
  prompt?: string;
  genres: string[];
  mood: string[];
  production: string[];
  vocal: string[];
  tags: string[];
  bpm?: number;
  pulseBpm?: number;
  keyScale?: string;
  meter?: string;
  durationSec?: number;
  chords?: string[];
  activeSection?: string;
  sections: Section[];
}

export interface Selection {
  start: number;
  end: number;
  trackId?: string;
}

export interface Context {
  song: Song;
  score: Score | null;
  playheadSec: number;
  selectedTrackId?: string;
  selection: Selection | null;
  targetLufs: number;
  tracks: Track[];
  meters: Meters | null;
  rawMeters?: LiveSessionInput['meterSnapshot'];
  rawTracks: NonNullable<LiveSessionInput['tracks']>;
}

export interface Node {
  id: Domain;
  reason: string;
  slice: Record<string, unknown>;
  tools: ToolName[];
}

export interface Graph {
  intent: Intent;
  domains: Domain[];
  nodes: Node[];
  tools: ToolName[];
  estimatedTokens: number;
  resolveMs: number;
}

export interface TransportAction {
  type: 'transport';
  branchId: string;
  staged: true;
  command: TransportCommand;
  positionSec?: number;
  startSec?: number;
  endSec?: number;
  sectionLabel?: string;
  trackId?: string;
}

export interface StageAction {
  type: 'stage_graph';
  branchId: string;
  staged: true;
  title: string;
  rationale?: string;
  operations: Plan['operations'];
  compensationDb: number;
  targetLufs: number;
}

export type SeparatorMode = '6stem' | 'drum_kit' | 'dereverb' | 'debleed';

export interface EditAction {
  type: 'prepare_edit';
  branchId: string;
  staged: true;
  task: EditTask;
  startSec?: number;
  endSec?: number;
  prompt: string;
  trackName?: string;
  trackId?: string;
  qualityTier: Tier;
  separatorMode?: SeparatorMode;
  estimatedCredits: number;
  priceUsd: number;
  requiresConfirmation: true;
}

export type Action = TransportAction | StageAction | EditAction;

export interface State {
  sessionId: string;
  songId: string;
  branchId: string;
  branchRecordId?: string;
  stage: Stage;
  history: Stage[];
  elapsedSec: number;
  remainingSec: number;
  maxDurationSec: number;
  stagedCount: number;
  actions: Action[];
  error?: string;
}

export interface SessionHandle {
  sendClientContent(params: LiveSendClientContentParameters): void;
  sendRealtimeInput(params: LiveSendRealtimeInputParameters): void;
  sendToolResponse(params: LiveSendToolResponseParameters): void;
  close(): void;
}

export interface Client {
  live: {
    connect(params: LiveConnectParameters): Promise<SessionHandle>;
  };
}

export interface Usage {
  promptTokens?: number;
  responseTokens?: number;
  totalTokens?: number;
}

export interface Turn {
  input: LiveSessionInput;
  state: State;
  context: Context;
  graph: Graph;
}

export interface BranchPersistence {
  listBranches(songId: string): Promise<Array<{ id: string; name: string }>>;
  createBranch(params: {
    songId: string;
    name: string;
    author: string;
    isPreview?: boolean;
    activate?: boolean;
  }): Promise<{ branch: { id: string; name: string } }>;
}

export interface Options {
  client?: Client;
  userAddress?: string;
  branchStore?: BranchPersistence;
  timeoutMs?: number;
  onUsage?: (usage: Usage) => void;
  signal?: AbortSignal;
  precomputed?: {
    context: Context;
    graph: Graph;
  };
}

export interface Result {
  sessionId: string;
  branchId: string;
  branchRecordId?: string;
  stage: Stage;
  reply: string;
  maxDurationSec: number;
  remainingSec: number;
  actions: Action[];
  proposedDiff?: {
    branchId: string;
    staged: true;
    operationCount: number;
    compensationDb?: number;
  };
  audioBase64?: string;
  mimeType?: string;
  capabilities: {
    fullDuplexAudio: boolean;
    isolatedPreviewBranch: true;
    maxDurationSec: number;
  };
}
