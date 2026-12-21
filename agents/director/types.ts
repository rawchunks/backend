import type { Bar, Beat, Hit } from '../../editing/analysis.js';

export type { Bar, Beat, Hit };

export const FPS = 24;
export const MAX_ASSETS = 6;
export const MAX_TAKES = 3;
export const MAX_CONCEPT_FREE_EDITS = 3;
export const CANCEL_TTL_SECONDS = 600;

export type Stage =
  | 'idle'
  | 'concepts'
  | 'planning'
  | 'review'
  | 'rendering'
  | 'assembling'
  | 'ready'
  | 'saved'
  | 'error';

export type Quality = '544p' | '720p' | '1080p';
export type Resolution = Quality | '4k';
export type Edit = 'restyle' | 'retake' | 'day_to_night' | 'clean_plate' | 'refine';
export type Continuity = 'continue' | 'cut';
export type Track = 'vocals' | 'drums' | 'bass' | 'other' | 'guitar' | 'piano' | 'instrumental' | 'mix' | 'none';
export type Mode = 'image' | 'refs' | 'text';
export type Transition =
  | 'cut'
  | 'flash'
  | 'whip'
  | 'punch'
  | 'dissolve'
  | 'fade'
  | 'blur'
  | 'iris'
  | 'radial'
  | 'zoom';
export type Accent = 'none' | 'pulse' | 'ramp' | 'strobe';
export type Status = 'draft' | 'queued' | 'rendering' | 'checking' | 'ready' | 'failed';

export type Gender = 'male' | 'female' | 'ensemble';
export type Role = 'lead' | 'backing' | 'chorus';

export interface Vocalist {
  id: string;
  gender: 'male' | 'female';
  confidence: number;
  f0MedianHz?: number | null;
  f0RangeHz?: [number, number] | null;
  register?: string;
  lineCount: number;
  isPrimary: boolean;
}

export interface Cast {
  mode: 'instrumental' | 'solo' | 'duet';
  vocalists: Vocalist[];
}

export interface Lyric {
  text: string;
  startSec: number;
  endSec: number;
  words?: Array<{ text: string; start: number; end: number }>;
  vocalistId?: string;
  gender?: Gender;
  role?: Role;
  ensemble?: boolean;
  f0MedianHz?: number;
  polyphonyPct?: number;
  lyricHint?: 'backing';
}

export interface Vocal {
  text: string;
  songStartMs: number;
  songEndMs: number;
  localStartMs: number;
  localEndMs: number;
  startFrame: number;
  endFrame: number;
}

export interface Cue {
  tag: string;
  t: number;
  bar: number;
}

export interface Structure {
  id: string;
  label: string;
  tags: string[];
  cues: Cue[];
  startSec: number;
  endSec: number;
  startBar: number;
  endBar: number;
  energy: number;
  lyrics: Lyric[];
}

export interface Score {
  songId: string;
  title: string;
  prompt: string;
  genres: string[];
  mood: string[];
  production: string[];
  vocal: string[];
  bpm: number;
  pulseBpm: number;
  meter: number;
  keyScale: string;
  vocalLanguage: string;
  durationSec: number;
  beats: Beat[];
  bars: Bar[];
  hits: Hit[];
  segments: number[];
  sections: Structure[];
  tags: string[];
  vocalStemUrl?: string | null;
  stems?: Record<string, string>;
  vocalCast?: Cast;
  synthetic?: boolean;
}

export interface BBox {
  id: string;
  bbox?: [number, number, number, number];
  from?: string;
  src_bbox?: [number, number, number, number] | null;
  tgt_bbox?: [number, number, number, number] | null;
  desc?: string;
}

export interface Asset {
  id: string;
  label: string;
  role: 'character' | 'world' | 'style' | 'prop';
  url: string;
  key: string;
  prompt?: string;
  source: 'generated' | 'uploaded';
  userProvided?: boolean;
}

export interface Frame {
  url: string;
  key: string;
  prompt: string;
  source: 'generated' | 'uploaded';
  assetIds?: string[];
  promptHash?: string;
  bboxes?: BBox[];
}

export interface Review {
  passed: boolean;
  frozen: boolean;
  motionMean: number;
  motionPeakSec: number;
  durationSec: number;
  hasMotion?: number;
  followsDirection?: number;
  matchesReferences?: number;
  artifactFree?: number;
  anatomyIntact?: number;
  physicsPlausible?: number;
  energyFit?: number;
  lipSyncScore?: number;
  alignedTrimSec?: number;
  syncOffsetMs?: number;
  score?: number;
  notes?: string;
  gateBStatus?: 'ok' | 'skipped' | 'error';
  gateBError?: string;
}

export interface Take {
  id: string;
  url: string;
  key: string;
  resolution: Resolution;
  seed?: number;
  trimInSec?: number;
  syncOffsetMs?: number;
  motionPeakSec?: number;
  durationSec?: number;
  meanLuma?: number;
  qa?: Review | null;
  createdAt: number;
}

export interface Grade {
  brightness: number;
  contrast: number;
  saturation: number;
  shadows?: [number, number, number];
  midtones?: [number, number, number];
  highlights?: [number, number, number];
  vignette?: boolean;
  grain?: number;
}

export interface Cut {
  shotId: string;
  trimInSec: number;
  speedFactor: number;
  transition: Transition;
  transitionFrames: number;
  accent: Accent;
  grade?: Grade;
  note?: string;
}

export interface Edl {
  rev: number;
  createdAt: number;
  summary: string;
  cuts: Cut[];
}

export interface Job {
  id: string;
  type: 'concepts' | 'plan' | 'sketch' | 'frame' | 'render' | 'edit' | 'assemble' | 'upscale';
  status: 'running' | 'done' | 'cancelled' | 'error';
  label: string;
  detail?: string;
  targetIds?: string[];
  startedAt: number;
  updatedAt: number;
}

export interface Shot {
  id: string;
  sectionId: string;
  index: number;
  startSec: number;
  endSec: number;
  startFrameIdx: number;
  endFrameIdx: number;
  renderSec: number;
  primaryHitSec: number | null;
  prompt: string;
  camera: string;
  motion: string;
  vocals: Vocal[];
  lipSync: boolean;
  vocalCue?: string;
  continuity?: Continuity;
  chainedFromPrev?: boolean;
  audioTrack?: Track;
  mode: Mode;
  transition: Transition;
  accent: Accent;
  startFramePrompt?: string;
  startFrameBboxes?: BBox[];
  endFramePrompt?: string;
  endFrameBboxes?: BBox[];
  startFrame?: Frame | null;
  endFrame?: Frame | null;
  assetIds: string[];
  status: Status;
  resolution: Resolution;
  clipUrl?: string | null;
  clipKey?: string | null;
  seed?: number;
  editTurns: number;
  trimInSec?: number;
  syncOffsetMs?: number;
  syncNudgeMs?: number;
  motionPeakSec?: number;
  qa?: Review | null;
  error?: string | null;
  approved?: boolean;
  takes?: Take[];
  activeTakeId?: string;
}

export interface Section {
  id: string;
  label: string;
  tags: string[];
  startSec: number;
  endSec: number;
  energy: number;
  location?: string;
  notes: string;
  entryVisual?: string;
  exitBridge?: string;
  shots: Shot[];
}

export interface Bible {
  concept: string;
  look: string;
  palette: string;
  lens: string;
  lighting: string;
  motif: string;
  assets: Asset[];
}

export interface Message {
  id: string;
  role: 'user' | 'director';
  text: string;
  createdAt: number;
}

export interface Plan {
  bible: Bible;
  sections: Section[];
}

export interface Spec {
  label: string;
  role: Asset['role'];
  prompt: string;
}

export interface Concept {
  id: string;
  title: string;
  tagline: string;
  style?: string;
  bible: Omit<Bible, 'assets'>;
  sectionArcs: Array<{
    sectionId: string;
    arc: string;
    location?: string;
    entryVisual?: string;
    exitBridge?: string;
  }>;
  assets: Asset[];
  plannedRefs?: Spec[];
  useExistingAssetIds?: string[];
  openingPrompt: string;
  openingBboxes?: BBox[];
  openingFrame: Frame | null;
}

export interface Board {
  options: Concept[];
  selectedId?: string;
  approvedId?: string;
  editsUsed: number;
  maxFreeEdits: number;
  messages: Message[];
}

export interface Wip {
  songId: string;
  rev: number;
  stage: Stage;
  quality: Quality;
  style?: string;
  styles?: string[];
  updatedAt: number;
  concepts?: Board | null;
  sketchPromptPending?: boolean;
  plan: Plan | null;
  messages: Message[];
  previewUrl?: string | null;
  previewKey?: string | null;
  previewRev: number;
  masterResolution?: Resolution | null;
  durationSec?: number;
  edl?: Edl | null;
  assemblyStale?: boolean;
  jobs: Job[];
  error?: string | null;
}
