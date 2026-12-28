import { createHash, timingSafeEqual } from 'node:crypto';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { basename, dirname, extname, join } from 'node:path';
import { isMainThread } from 'node:worker_threads';
import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { sanitizeClientError } from '../broker/errors.js';
import { readSong, readUser } from '../databases/guard.js';
import { isPublishedState } from '../databases/schema/songs.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong } from '../databases/takes.js';
import { readAudio } from '../storage/r2.js';
import { matchChromaToChord, type ScoreChord } from './analysis.js';
import { decodeWave, readSample, readWave } from './audio.js';
import { resamplePcm } from './codec.js';
import { assertSongAudioAllowed } from './dispatch.js';
import { canonicalUrl } from './lineage.js';
import { runDspTask } from './pool.js';
import { audioUrlSchema } from './schema.js';

export interface TranscribedNote {
  midi: number;
  pitchName: string;
  frequencyHz: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  velocity: number;
  confidence: number;
  instrument: string;
}

export interface TranscriptionTrack {
  instrument: string;
  midiProgram: number;
  channel: number;
  notes: TranscribedNote[];
}

export interface TranscriptionResult {
  engine: 'muscriptor-clean';
  bpm: number;
  keyScale: string;
  meter: number;
  durationSec: number;
  notes: TranscribedNote[];
  chords: ScoreChord[];
  tracks: TranscriptionTrack[];
  midiBase64?: string;
  musicXml?: string;
}

export interface Options {
  bpm?: number;
  keyScale?: string;
  meter?: number;
  minNoteMs?: number;
  stemRole?: string;
  instruments?: string[];
  formats?: Array<'notes' | 'chords' | 'midi' | 'musicxml'>;
}

export interface Runtime {
  modelPath?: string;
  session?: Session;
  tensorFactory?: (type: 'float32' | 'int64', data: Float32Array | BigInt64Array, dims: number[]) => unknown;
  nMels?: number;
}

export interface Digest {
  verified: boolean;
  sha256: string;
  expected: string | null;
}

export interface Spectrogram {
  data: Float32Array;
  frames: number;
  bins: number;
}

export interface Tensor {
  data: Float32Array | BigInt64Array;
  dims: readonly number[];
}

export interface Session {
  inputNames?: readonly string[];
  outputNames?: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, Tensor>>;
}

export interface Roll {
  onset: Float32Array;
  frame: Float32Array;
  offset: Float32Array;
  velocity: Float32Array;
  frames: number;
}

export interface Span {
  startSec: number;
  endSec: number;
}

export interface Polyphony {
  polyphonyPct: number;
  meanVoices: number;
  f0MedianHz: number | null;
  f0RangeHz: [number, number] | null;
  voicedRatio: number;
}

export interface Grid {
  frameProbs: Float32Array;
  totalFrames: number;
}

export const MUSCRIPTOR_SAMPLE_RATE = 24_000;
export const MUSCRIPTOR_N_FFT = 2048;
export const MUSCRIPTOR_HOP = 480;
export const MUSCRIPTOR_FPS = MUSCRIPTOR_SAMPLE_RATE / MUSCRIPTOR_HOP;
export const MUSCRIPTOR_N_MELS = 288;
export const MUSCRIPTOR_WINDOW_FRAMES = 500;
export const MUSCRIPTOR_MIDI_MIN = 21;
export const MUSCRIPTOR_MIDI_MAX = 108;
export const MUSCRIPTOR_NUM_KEYS = 88;
export const DEFAULT_MUSCRIPTOR_MODEL_PATH = '/app/models/muscriptor-clean.onnx';
export const PINNED_MUSCRIPTOR_SHA256 =
  '4ae9846c1fa2a8f0198b4d49b19663821c858c28519ddb7324f75184fbf1d66f';

export const MUSCRIPTOR_INSTRUMENTS = [
  'mix',
  'piano',
  'guitar',
  'bass',
  'strings',
  'brass',
  'winds',
  'synth',
  'vocals',
] as const;

const MUSCRIPTOR_INSTRUMENT_IDS: Record<string, number> = {
  mix: 0,
  all: 0,
  full: 0,
  piano: 1,
  keyboard: 1,
  keys: 1,
  guitar: 2,
  bass: 3,
  strings: 4,
  brass: 5,
  winds: 6,
  woodwinds: 6,
  synth: 7,
  vocals: 8,
  voice: 8,
  lead: 8,
  backing: 8,
  backing_vocals: 8,
};

export function resolveMuscriptorInstrumentId(instrument?: string): number {
  if (!instrument) return 0;
  const key = instrument.trim().toLowerCase();
  return MUSCRIPTOR_INSTRUMENT_IDS[key] ?? 0;
}

const NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'] as const;
const XML_STEPS: Array<{ step: string; alter: number }> = [
  { step: 'C', alter: 0 },
  { step: 'C', alter: 1 },
  { step: 'D', alter: 0 },
  { step: 'E', alter: -1 },
  { step: 'E', alter: 0 },
  { step: 'F', alter: 0 },
  { step: 'F', alter: 1 },
  { step: 'G', alter: 0 },
  { step: 'A', alter: -1 },
  { step: 'A', alter: 0 },
  { step: 'B', alter: -1 },
  { step: 'B', alter: 0 },
];

const INSTRUMENT_PROGRAMS: Record<string, number> = {
  piano: 0,
  keyboard: 0,
  bass: 33,
  guitar: 25,
  strings: 48,
  vocals: 52,
  synth: 81,
  brass: 61,
  winds: 73,
  woodwinds: 73,
  drums: 0,
};

interface Filterbank {
  starts: Int32Array;
  lengths: Int32Array;
  weights: Float32Array;
  offsets: Int32Array;
}

const melFilterbankCache = new Map<string, Filterbank>();
let fftBitRev2048: Uint16Array | null = null;
let fftHann2048: Float32Array | null = null;
let fftCosTables2048: Float64Array[] | null = null;
let fftSinTables2048: Float64Array[] | null = null;

function ensureFftTables2048(): void {
  if (fftBitRev2048 && fftHann2048 && fftCosTables2048 && fftSinTables2048) return;
  const n = MUSCRIPTOR_N_FFT;
  const bits = 11; // 2^11 = 2048
  const bitRev = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = r;
  }
  const hann = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
  }
  const cosTables: Float64Array[] = [];
  const sinTables: Float64Array[] = [];
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const cosT = new Float64Array(half);
    const sinT = new Float64Array(half);
    const step = (-2 * Math.PI) / len;
    for (let j = 0; j < half; j++) {
      cosT[j] = Math.cos(step * j);
      sinT[j] = Math.sin(step * j);
    }
    cosTables.push(cosT);
    sinTables.push(sinT);
  }
  fftBitRev2048 = bitRev;
  fftHann2048 = hann;
  fftCosTables2048 = cosTables;
  fftSinTables2048 = sinTables;
}

function computeRfftPower2048(
  padded: Float32Array,
  frameStart: number,
  re: Float64Array,
  im: Float64Array,
  mag2: Float32Array,
): void {
  ensureFftTables2048();
  const n = MUSCRIPTOR_N_FFT;
  const bitRev = fftBitRev2048!;
  const hann = fftHann2048!;
  const cosTables = fftCosTables2048!;
  const sinTables = fftSinTables2048!;

  for (let i = 0; i < n; i++) {
    re[bitRev[i]] = padded[frameStart + i] * hann[i];
    im[bitRev[i]] = 0;
  }

  for (let stage = 0, len = 2; len <= n; stage++, len <<= 1) {
    const half = len >> 1;
    const cosT = cosTables[stage];
    const sinT = sinTables[stage];
    for (let i = 0; i < n; i += len) {
      for (let j = 0; j < half; j++) {
        const uIdx = i + j;
        const vIdx = uIdx + half;
        const c = cosT[j];
        const s = sinT[j];
        const vr = re[vIdx];
        const vi = im[vIdx];
        const tr = vr * c - vi * s;
        const ti = vr * s + vi * c;
        const ur = re[uIdx];
        const ui = im[uIdx];
        re[uIdx] = ur + tr;
        im[uIdx] = ui + ti;
        re[vIdx] = ur - tr;
        im[vIdx] = ui - ti;
      }
    }
  }

  const bins = (n >> 1) + 1;
  for (let k = 0; k < bins; k++) {
    const rk = re[k];
    const ik = im[k];
    mag2[k] = rk * rk + ik * ik;
  }
}

function getMuscriptorMelFilterbank(
  sr = MUSCRIPTOR_SAMPLE_RATE,
  nFft = MUSCRIPTOR_N_FFT,
  nMels = MUSCRIPTOR_N_MELS,
): Filterbank {
  const key = `${sr}:${nFft}:${nMels}`;
  const cached = melFilterbankCache.get(key);
  if (cached) return cached;

  const nBins = (nFft >> 1) + 1;
  const freqs = new Float64Array(nBins);
  const binHz = sr / nFft;
  for (let k = 0; k < nBins; k++) {
    freqs[k] = k * binHz;
  }

  const hiHz = Math.min(sr * 0.48, 11_500.0);
  const loMel = 2595.0 * Math.log10(1.0 + 27.5 / 700.0);
  const hiMel = 2595.0 * Math.log10(1.0 + hiHz / 700.0);
  const hz = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    const melPt = loMel + ((hiMel - loMel) * i) / (nMels + 1);
    hz[i] = 700.0 * (Math.pow(10.0, melPt / 2595.0) - 1.0);
  }

  const starts = new Int32Array(nMels);
  const lengths = new Int32Array(nMels);
  const offsets = new Int32Array(nMels);
  const flatWeights: number[] = [];
  const row = new Float64Array(nBins);

  for (let m = 0; m < nMels; m++) {
    const lo = hz[m];
    const c = hz[m + 1];
    const hi = hz[m + 2];
    const upDen = Math.max(c - lo, 1e-6);
    const dnDen = Math.max(hi - c, 1e-6);
    let sum = 0;
    for (let k = 0; k < nBins; k++) {
      const f = freqs[k];
      const w = Math.max(0.0, Math.min((f - lo) / upDen, (hi - f) / dnDen));
      row[k] = w;
      sum += w;
    }
    if (sum <= 0.0) {
      let bestK = 0;
      let bestDist = Infinity;
      for (let k = 0; k < nBins; k++) {
        const d = Math.abs(freqs[k] - c);
        if (d < bestDist) {
          bestDist = d;
          bestK = k;
        }
      }
      row[bestK] = 1.0;
    }
    const slaney = 2.0 / Math.max(hi - lo, 1e-6);
    let first = -1;
    let last = -1;
    for (let k = 0; k < nBins; k++) {
      if (row[k] > 0.0) {
        if (first < 0) first = k;
        last = k;
      }
    }
    starts[m] = first < 0 ? 0 : first;
    lengths[m] = first < 0 ? 0 : last - first + 1;
    offsets[m] = flatWeights.length;
    if (first >= 0) {
      for (let k = first; k <= last; k++) {
        flatWeights.push(Math.fround(row[k] * slaney));
      }
    }
  }

  const fb: Filterbank = {
    starts,
    lengths,
    weights: Float32Array.from(flatWeights),
    offsets,
  };
  melFilterbankCache.set(key, fb);
  return fb;
}

/** Bit-exact centered 288-bin Slaney log-mel spectrogram at 50 Hz (`n_fft=2048, hop=480 @ 24 kHz`). */
export function computeMuscriptorLogMel(
  mono: Float32Array,
  sampleRate: number,
  nMels = MUSCRIPTOR_N_MELS,
): Spectrogram {
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new Error(`Invalid sample rate for MuScriptor preprocessing: ${sampleRate}`);
  }
  const arr =
    sampleRate === MUSCRIPTOR_SAMPLE_RATE
      ? mono
      : resamplePcm({ left: mono, right: mono, channels: 1, sampleRate }, MUSCRIPTOR_SAMPLE_RATE).left;

  const halfWin = MUSCRIPTOR_N_FFT >> 1;
  const padded = new Float32Array(arr.length + MUSCRIPTOR_N_FFT);
  padded.set(arr, halfWin);

  const frames = Math.floor((padded.length - MUSCRIPTOR_N_FFT) / MUSCRIPTOR_HOP) + 1;
  const data = new Float32Array(frames * nMels);
  const fb = getMuscriptorMelFilterbank(MUSCRIPTOR_SAMPLE_RATE, MUSCRIPTOR_N_FFT, nMels);
  const re = new Float64Array(MUSCRIPTOR_N_FFT);
  const im = new Float64Array(MUSCRIPTOR_N_FFT);
  const mag2 = new Float32Array((MUSCRIPTOR_N_FFT >> 1) + 1);

  for (let fi = 0; fi < frames; fi++) {
    computeRfftPower2048(padded, fi * MUSCRIPTOR_HOP, re, im, mag2);
    const outBase = fi * nMels;
    for (let m = 0; m < nMels; m++) {
      const startBin = fb.starts[m];
      const len = fb.lengths[m];
      const wOff = fb.offsets[m];
      let acc = 0;
      for (let j = 0; j < len; j++) {
        acc += mag2[startBin + j] * fb.weights[wOff + j];
      }
      data[outBase + m] = Math.log1p(1000.0 * Math.max(acc, 0.0));
    }
  }

  return { data, frames, bins: nMels };
}

function isHex64(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== 64) return false;
  const lower = value.toLowerCase();
  for (let i = 0; i < 64; i++) {
    const code = lower.charCodeAt(i);
    const isDigit = code >= 48 && code <= 57;
    const isHexAlpha = code >= 97 && code <= 102;
    if (!isDigit && !isHexAlpha) return false;
  }
  return true;
}

function extractSha256Entry(doc: Record<string, unknown>, filename: string): string | null {
  const filesMap = doc.files;
  let entry: unknown;
  if (filesMap && typeof filesMap === 'object' && !Array.isArray(filesMap) && filename in filesMap) {
    entry = (filesMap as Record<string, unknown>)[filename];
  } else if (filename in doc) {
    entry = doc[filename];
  } else {
    const modelsMap = doc.models;
    if (modelsMap && typeof modelsMap === 'object' && !Array.isArray(modelsMap) && filename in modelsMap) {
      entry = (modelsMap as Record<string, unknown>)[filename];
    }
  }
  if (typeof entry === 'string') return entry.trim().toLowerCase();
  if (entry && typeof entry === 'object' && !Array.isArray(entry)) {
    const cand = (entry as Record<string, unknown>).sha256;
    if (typeof cand === 'string') return cand.trim().toLowerCase();
  }
  return null;
}

function unavailable(message: string): Error {
  return Object.assign(new Error(message), { statusCode: 503 });
}

const verifiedModelDigests = new Map<string, Digest>();

/** Verify ONNX model SHA-256 against configured digest, sidecar sha256.json, or pinned digest (strictly fail closed). */
export function verifyModelSha256(modelPath: string, expectedSha256?: string): Digest {
  if (!existsSync(modelPath)) {
    throw unavailable(`ONNX model not found: ${modelPath}`);
  }
  const fileName = basename(modelPath);
  const envDigest = process.env.MUSCRIPTOR_MODEL_SHA256?.trim().toLowerCase();
  const configured = expectedSha256?.trim().toLowerCase() || envDigest || null;
  const st = statSync(modelPath);
  const dir = dirname(modelPath);
  const ext = extname(fileName);
  const stem = ext ? fileName.slice(0, fileName.length - ext.length) : fileName;
  const sidecarPath = join(dir, `${stem}.sha256.json`);
  const sharedPath = join(dir, 'sha256.json');
  const manifestPath = configured === null ? (existsSync(sidecarPath) ? sidecarPath : existsSync(sharedPath) ? sharedPath : null) : null;
  const manifestStamp = manifestPath ? (() => { const ms = statSync(manifestPath); return `${manifestPath}:${ms.size}:${ms.mtimeMs}`; })() : 'none';
  const digestCacheKey = `${modelPath}|${st.size}|${st.mtimeMs}|${configured ?? ''}|${manifestStamp}`;
  const cachedDigest = verifiedModelDigests.get(digestCacheKey);
  if (cachedDigest) {
    return cachedDigest;
  }

  const actual = createHash('sha256').update(readFileSync(modelPath)).digest('hex');

  if (configured !== null) {
    if (!isHex64(configured)) {
      throw unavailable(`Invalid configured SHA-256 digest for ${fileName}`);
    }
    const ok = timingSafeEqual(Buffer.from(actual, 'hex'), Buffer.from(configured, 'hex'));
    if (!ok) {
      throw unavailable(`SHA-256 mismatch for ${fileName}: expected ${configured.slice(0, 12)}, got ${actual.slice(0, 12)}`);
    }
    const result: Digest = { verified: true, sha256: actual, expected: configured };
    verifiedModelDigests.set(digestCacheKey, result);
    return result;
  }

  if (!manifestPath) {
    const ok = timingSafeEqual(Buffer.from(actual, 'hex'), Buffer.from(PINNED_MUSCRIPTOR_SHA256, 'hex'));
    if (!ok) {
      throw unavailable(
        `SHA-256 mismatch for ${fileName}: expected ${PINNED_MUSCRIPTOR_SHA256.slice(0, 12)}, got ${actual.slice(0, 12)}`,
      );
    }
    const result: Digest = { verified: true, sha256: actual, expected: PINNED_MUSCRIPTOR_SHA256 };
    verifiedModelDigests.set(digestCacheKey, result);
    return result;
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(readFileSync(manifestPath, 'utf8'));
  } catch (err) {
    throw unavailable(
      `Failed to parse SHA-256 manifest ${basename(manifestPath)}: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw unavailable(`Invalid SHA-256 manifest ${basename(manifestPath)}: expected JSON object`);
  }

  const expected = extractSha256Entry(parsed as Record<string, unknown>, fileName);
  if (!isHex64(expected)) {
    throw unavailable(`SHA-256 manifest ${basename(manifestPath)} missing valid digest for ${fileName}`);
  }
  const ok = timingSafeEqual(Buffer.from(actual, 'hex'), Buffer.from(expected, 'hex'));
  if (!ok) {
    throw unavailable(`SHA-256 mismatch for ${fileName}: expected ${expected.slice(0, 12)}, got ${actual.slice(0, 12)}`);
  }
  const result: Digest = { verified: true, sha256: actual, expected };
  verifiedModelDigests.set(digestCacheKey, result);
  return result;
}

function sigmoidClamped(x: number): number {
  const c = x < -40 ? -40 : x > 40 ? 40 : x;
  return 1 / (1 + Math.exp(-c));
}

interface OrtRuntime {
  Tensor: new (type: 'float32' | 'int64', data: Float32Array | BigInt64Array, dims: number[]) => unknown;
  InferenceSession: {
    create(path: string, options: Record<string, unknown>): Promise<Session>;
  };
}

interface CachedSession {
  fingerprint: string;
  session: Session;
  tensorFactory: (type: 'float32' | 'int64', data: Float32Array | BigInt64Array, dims: number[]) => unknown;
}

const muscriptorSessionCache = new Map<string, CachedSession>();

export function resetMuscriptorSessionCache(): void {
  muscriptorSessionCache.clear();
  verifiedModelDigests.clear();
}

export function resolveMuscriptorModelPath(): string | null {
  const envPath = process.env.MUSCRIPTOR_MODEL_PATH?.trim();
  if (envPath) return envPath;
  if (existsSync(DEFAULT_MUSCRIPTOR_MODEL_PATH)) return DEFAULT_MUSCRIPTOR_MODEL_PATH;
  return null;
}

function resolveOrtThreads(): number {
  const envVal = process.env.ORT_NUM_THREADS?.trim();
  if (envVal) {
    const parsed = Number(envVal);
    if (Number.isInteger(parsed) && parsed >= 1) return parsed;
  }
  return Math.min(4, Math.max(2, Math.floor(availableParallelism() / 2)));
}

function buildModelFingerprint(modelPath: string): string {
  const st = statSync(modelPath);
  const dir = dirname(modelPath);
  const fileName = basename(modelPath);
  const ext = extname(fileName);
  const stem = ext ? fileName.slice(0, fileName.length - ext.length) : fileName;
  const parts = [
    String(st.mtimeMs),
    String(st.size),
    process.env.MUSCRIPTOR_MODEL_SHA256?.trim().toLowerCase() ?? '',
    String(resolveOrtThreads()),
  ];
  for (const cand of [join(dir, `${stem}.sha256.json`), join(dir, 'sha256.json')]) {
    if (existsSync(cand)) {
      const cst = statSync(cand);
      parts.push(`${basename(cand)}:${cst.mtimeMs}:${cst.size}`);
    } else {
      parts.push(`${basename(cand)}:none`);
    }
  }
  return parts.join('|');
}

async function loadMuscriptorSession(modelPath: string): Promise<CachedSession> {
  if (!existsSync(modelPath)) {
    throw unavailable(`Configured MuScriptor ONNX model not found: ${modelPath}`);
  }
  const fingerprint = buildModelFingerprint(modelPath);
  const cached = muscriptorSessionCache.get(modelPath);
  if (cached && cached.fingerprint === fingerprint) {
    return cached;
  }

  verifyModelSha256(modelPath);

  const threads = resolveOrtThreads();

  const ortModuleName = 'onnxruntime-node';
  let ort: OrtRuntime;
  try {
    ort = (await import(ortModuleName)) as OrtRuntime;
  } catch (err) {
    throw unavailable(
      `onnxruntime-node is required to execute ${basename(modelPath)}: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  let session: Session;
  try {
    session = await ort.InferenceSession.create(modelPath, {
      executionProviders: ['cpu'],
      intraOpNumThreads: threads,
      interOpNumThreads: 1,
    });
  } catch (err) {
    throw unavailable(
      `Failed to initialize ONNX session for ${basename(modelPath)}: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  const entry: CachedSession = {
    fingerprint,
    session,
    tensorFactory: (type, data, dims) => new ort.Tensor(type, data, dims),
  };
  muscriptorSessionCache.set(modelPath, entry);
  return entry;
}

/** Run bounded sliding-window overlap-add ONNX inference within the trained 10 s (500-frame) RoPE horizon. */
export async function inferMuscriptorChunked(
  session: Session,
  mel: Spectrogram,
  options: {
    instrumentId?: number;
    windowFrames?: number;
    hopFrames?: number;
    tensorFactory?: (type: 'float32' | 'int64', data: Float32Array | BigInt64Array, dims: number[]) => unknown;
  } = {},
): Promise<Roll> {
  const totalFrames = mel.frames;
  const win = Math.max(16, Math.floor(options.windowFrames ?? MUSCRIPTOR_WINDOW_FRAMES));
  const hop = Math.max(1, Math.min(win - 1, Math.floor(options.hopFrames ?? Math.floor(win / 2))));
  const instId = Math.max(
    0,
    Math.min(MUSCRIPTOR_INSTRUMENTS.length - 1, Math.floor(options.instrumentId ?? 0)),
  );
  const makeTensor =
    options.tensorFactory ?? ((_type, data, dims) => ({ data, dims }));

  const disposeTensor = (tensor: unknown): void => {
    if (tensor && typeof tensor === 'object' && 'dispose' in tensor) {
      const fn = (tensor as { dispose?: unknown }).dispose;
      if (typeof fn === 'function') {
        fn.call(tensor);
      }
    }
  };

  const runChunk = async (s0: number, e0: number): Promise<Roll> => {
    const chunkFrames = e0 - s0;
    const chunkMel = mel.data.slice(s0 * mel.bins, e0 * mel.bins);
    const instArr = new BigInt64Array([BigInt(instId)]);
    const melTensor = makeTensor('float32', chunkMel, [1, chunkFrames, mel.bins]);
    const instTensor = makeTensor('int64', instArr, [1]);
    let outputs: Record<string, Tensor> | null = null;
    try {
      outputs = await session.run({
        log_mel: melTensor,
        instrument_id: instTensor,
      });

      const onTensor = outputs.onset_logits;
      const frTensor = outputs.frame_logits;
      const offTensor = outputs.offset_logits;
      const velTensor = outputs.velocity_pred;
      if (!onTensor || !frTensor || !offTensor || !velTensor) {
        throw new Error('MuScriptor ONNX outputs must include onset_logits, frame_logits, offset_logits, velocity_pred');
      }
      const expectedLen = chunkFrames * MUSCRIPTOR_NUM_KEYS;
      const onRaw = onTensor.data as Float32Array;
      const frRaw = frTensor.data as Float32Array;
      const offRaw = offTensor.data as Float32Array;
      const velRaw = velTensor.data as Float32Array;
      if (
        onRaw.length !== expectedLen ||
        frRaw.length !== expectedLen ||
        offRaw.length !== expectedLen ||
        velRaw.length !== expectedLen
      ) {
        throw new Error(`Unexpected MuScriptor ONNX output size: expected ${expectedLen} values per head`);
      }

      const onset = new Float32Array(expectedLen);
      const frame = new Float32Array(expectedLen);
      const offset = new Float32Array(expectedLen);
      const velocity = new Float32Array(expectedLen);
      for (let i = 0; i < expectedLen; i++) {
        onset[i] = sigmoidClamped(onRaw[i]);
        frame[i] = sigmoidClamped(frRaw[i]);
        offset[i] = sigmoidClamped(offRaw[i]);
        const v = velRaw[i];
        velocity[i] = v < 0 ? 0 : v > 1 ? 1 : v;
      }
      return { onset, frame, offset, velocity, frames: chunkFrames };
    } finally {
      disposeTensor(melTensor);
      disposeTensor(instTensor);
      if (outputs) {
        for (const tensor of Object.values(outputs)) {
          disposeTensor(tensor);
        }
      }
    }
  };

  if (totalFrames <= win) {
    return runChunk(0, totalFrames);
  }

  const starts: number[] = [];
  let pos = 0;
  while (pos + win < totalFrames) {
    starts.push(pos);
    pos += hop;
  }
  const tailStart = Math.max(0, totalFrames - win);
  if (starts.length === 0 || starts[starts.length - 1] !== tailStart) {
    starts.push(tailStart);
  }

  const totalSize = totalFrames * MUSCRIPTOR_NUM_KEYS;
  const outOn = new Float32Array(totalSize);
  const outFr = new Float32Array(totalSize);
  const outOff = new Float32Array(totalSize);
  const outVel = new Float32Array(totalSize);
  let prevEnd = 0;

  for (const s0 of starts) {
    const e0 = Math.min(totalFrames, s0 + win);
    const chunk = await runChunk(s0, e0);
    if (prevEnd === 0) {
      outOn.set(chunk.onset, s0 * MUSCRIPTOR_NUM_KEYS);
      outFr.set(chunk.frame, s0 * MUSCRIPTOR_NUM_KEYS);
      outOff.set(chunk.offset, s0 * MUSCRIPTOR_NUM_KEYS);
      outVel.set(chunk.velocity, s0 * MUSCRIPTOR_NUM_KEYS);
      prevEnd = e0;
      continue;
    }
    const ov = prevEnd - s0;
    if (ov > 0) {
      for (let fi = 0; fi < ov; fi++) {
        const alpha = 0.5 * (1 - Math.cos((Math.PI * (fi + 0.5)) / ov));
        const invA = 1 - alpha;
        const dstBase = (s0 + fi) * MUSCRIPTOR_NUM_KEYS;
        const srcBase = fi * MUSCRIPTOR_NUM_KEYS;
        for (let k = 0; k < MUSCRIPTOR_NUM_KEYS; k++) {
          outOn[dstBase + k] = invA * outOn[dstBase + k] + alpha * chunk.onset[srcBase + k];
          outFr[dstBase + k] = invA * outFr[dstBase + k] + alpha * chunk.frame[srcBase + k];
          outOff[dstBase + k] = invA * outOff[dstBase + k] + alpha * chunk.offset[srcBase + k];
          outVel[dstBase + k] = invA * outVel[dstBase + k] + alpha * chunk.velocity[srcBase + k];
        }
      }
    }
    if (e0 > prevEnd) {
      const srcOff = Math.max(0, ov) * MUSCRIPTOR_NUM_KEYS;
      const dstOff = prevEnd * MUSCRIPTOR_NUM_KEYS;
      outOn.set(chunk.onset.subarray(srcOff), dstOff);
      outFr.set(chunk.frame.subarray(srcOff), dstOff);
      outOff.set(chunk.offset.subarray(srcOff), dstOff);
      outVel.set(chunk.velocity.subarray(srcOff), dstOff);
    }
    prevEnd = e0;
  }

  return { onset: outOn, frame: outFr, offset: outOff, velocity: outVel, frames: totalFrames };
}

/** Decode `[T, 88]` onset/frame/offset/velocity predictions into sorted 88-key (A0..C8) MIDI notes. */
export function decodeMuscriptorPianoRoll(
  roll: Roll,
  options: {
    frameSec?: number;
    onsetThresh?: number;
    frameThresh?: number;
    offsetThresh?: number;
    minNoteSec?: number;
    instrument?: string;
    stemRole?: string;
  } = {},
): TranscribedNote[] {
  const tLen = roll.frames;
  const frameSec = options.frameSec ?? 1 / MUSCRIPTOR_FPS;
  const onsetThresh = options.onsetThresh ?? 0.5;
  const frameThresh = options.frameThresh ?? 0.4;
  const offsetThresh = options.offsetThresh ?? 0.5;
  const minNoteSec = options.minNoteSec ?? 0;
  const defaultInstrument = (options.stemRole || options.instrument || 'piano').toLowerCase();
  const stride = MUSCRIPTOR_NUM_KEYS;
  const notes: TranscribedNote[] = [];

  for (let k = 0; k < MUSCRIPTOR_NUM_KEYS; k++) {
    const midi = MUSCRIPTOR_MIDI_MIN + k;
    let t = 0;
    while (t < tLen) {
      const onCur = roll.onset[t * stride + k];
      const isOnset =
        onCur >= onsetThresh &&
        (t === 0 || onCur >= roll.onset[(t - 1) * stride + k]) &&
        (t === tLen - 1 || onCur > roll.onset[(t + 1) * stride + k]);
      if (!isOnset) {
        t++;
        continue;
      }
      const startF = t;
      const onsetConf = onCur;
      const vel = Math.max(1, Math.min(127, Math.round(roll.velocity[t * stride + k] * 127)));
      t++;
      while (t < tLen && roll.frame[t * stride + k] >= frameThresh) {
        const offCur = roll.offset[t * stride + k];
        if (offCur >= offsetThresh && (t === tLen - 1 || offCur >= roll.offset[(t + 1) * stride + k])) {
          t++;
          break;
        }
        const reOn = roll.onset[t * stride + k];
        if (
          reOn >= onsetThresh &&
          reOn > roll.onset[(t - 1) * stride + k] &&
          (t === tLen - 1 || reOn > roll.onset[(t + 1) * stride + k])
        ) {
          break;
        }
        t++;
      }
      const endF = Math.max(startF + 1, t);
      const startSec = startF * frameSec;
      const endSec = endF * frameSec;
      const durationSec = endSec - startSec;
      if (durationSec + 1e-6 >= minNoteSec) {
        const instrument = options.stemRole
          ? options.stemRole.toLowerCase()
          : midi < 48 && defaultInstrument === 'mix'
            ? 'bass'
            : defaultInstrument;
        notes.push({
          midi,
          pitchName: midiToPitchName(midi),
          frequencyHz: round3(midiToFreq(midi)),
          startSec: round3(startSec),
          endSec: round3(endSec),
          durationSec: round3(durationSec),
          velocity: vel,
          confidence: round3(Math.max(0, Math.min(1, onsetConf))),
          instrument,
        });
      }
    }
  }

  notes.sort((a, b) => a.startSec - b.startSec || a.midi - b.midi);
  return notes;
}

const transcribeRequestSchema = z.object({
  songId: z.string().min(1).optional(),
  audioUrl: audioUrlSchema.optional(),
  wavBase64: z.string().min(1).optional(),
  stemRole: z.string().min(1).max(32).optional(),
  instruments: z.array(z.string().min(1).max(32)).max(8).optional(),
  bpm: z.number().finite().min(30).max(300).optional(),
  keyScale: z.string().max(32).optional(),
  meter: z.number().int().min(2).max(7).default(4),
  minNoteMs: z.number().finite().min(25).max(1000).default(70),
  formats: z.array(z.enum(['notes', 'chords', 'midi', 'musicxml'])).default(['notes', 'chords', 'midi', 'musicxml']),
});

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

export function midiToPitchName(midi: number): string {
  const m = Math.max(0, Math.min(127, Math.round(midi)));
  const octave = Math.floor(m / 12) - 1;
  return `${NOTE_NAMES[m % 12]}${octave}`;
}

export function midiToFreq(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

function encodeVlq(value: number): number[] {
  let v = Math.max(0, Math.floor(value));
  const bytes = [v & 0x7f];
  v >>= 7;
  while (v > 0) {
    bytes.unshift((v & 0x7f) | 0x80);
    v >>= 7;
  }
  return bytes;
}

function writeUint32BE(val: number): Buffer {
  const b = Buffer.alloc(4);
  b.writeUInt32BE(val >>> 0, 0);
  return b;
}

function writeUint16BE(val: number): Buffer {
  const b = Buffer.alloc(2);
  b.writeUInt16BE(val & 0xffff, 0);
  return b;
}

function buildMidiTrackChunk(events: Array<{ tick: number; bytes: number[] }>): Buffer {
  events.sort((a, b) => a.tick - b.tick);
  const body: number[] = [];
  let lastTick = 0;
  for (const ev of events) {
    const delta = Math.max(0, ev.tick - lastTick);
    lastTick = ev.tick;
    body.push(...encodeVlq(delta), ...ev.bytes);
  }
  body.push(0x00, 0xff, 0x2f, 0x00); // End of track
  const data = Buffer.from(body);
  return Buffer.concat([Buffer.from('MTrk', 'ascii'), writeUint32BE(data.length), data]);
}

/** Encode structured multi-track notes into a valid Standard MIDI File (SMF Format 1). */
export function encodeStandardMidi(
  tracks: TranscriptionTrack[],
  options: { bpm: number; meter: number },
): Buffer {
  const ppqn = 480;
  const bpm = Math.max(30, Math.min(300, options.bpm || 120));
  const usPerBeat = Math.round(60_000_000 / bpm);
  const secToTick = (sec: number) => Math.max(0, Math.round((sec * bpm * ppqn) / 60));

  const metaTrack = buildMidiTrackChunk([
    { tick: 0, bytes: [0xff, 0x51, 0x03, (usPerBeat >> 16) & 0xff, (usPerBeat >> 8) & 0xff, usPerBeat & 0xff] },
    { tick: 0, bytes: [0xff, 0x58, 0x04, Math.max(2, Math.min(7, options.meter || 4)), 0x02, 0x18, 0x08] },
  ]);

  const instrumentTracks = tracks.map((track) => {
    const ch = track.channel & 0x0f;
    const events: Array<{ tick: number; bytes: number[] }> = [
      { tick: 0, bytes: [0xc0 | ch, track.midiProgram & 0x7f] },
    ];
    for (const note of track.notes) {
      const startTick = secToTick(note.startSec);
      const endTick = Math.max(startTick + 1, secToTick(note.endSec));
      const velocity = Math.max(1, Math.min(127, Math.round(note.velocity)));
      const pitch = Math.max(0, Math.min(127, Math.round(note.midi)));
      events.push({ tick: startTick, bytes: [0x90 | ch, pitch, velocity] });
      events.push({ tick: endTick, bytes: [0x80 | ch, pitch, 0] });
    }
    return buildMidiTrackChunk(events);
  });

  const totalTracks = 1 + instrumentTracks.length;
  const header = Buffer.concat([
    Buffer.from('MThd', 'ascii'),
    writeUint32BE(6),
    writeUint16BE(1), // SMF Format 1
    writeUint16BE(totalTracks),
    writeUint16BE(ppqn),
  ]);

  return Buffer.concat([header, metaTrack, ...instrumentTracks]);
}

function xmlEscape(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function durationType(divisions: number, durDivs: number): string {
  const beats = durDivs / divisions;
  if (beats >= 3.5) return 'whole';
  if (beats >= 1.75) return 'half';
  if (beats >= 0.85) return 'quarter';
  if (beats >= 0.4) return 'eighth';
  return '16th';
}

/** Generate valid MusicXML 4.0 score-partwise with measures, harmony chords, and pitched notes. */
export function encodeMusicXml(
  tracks: TranscriptionTrack[],
  chords: ScoreChord[],
  options: { bpm: number; meter: number; keyScale: string; durationSec: number; title?: string },
): string {
  const divisions = 4; // quarter note = 4 divisions (16th grid)
  const bpm = Math.max(30, Math.min(300, options.bpm || 120));
  const meter = Math.max(2, Math.min(7, options.meter || 4));
  const beatSec = 60 / bpm;
  const barSec = beatSec * meter;
  const measureCount = Math.max(1, Math.ceil(Math.max(options.durationSec, barSec) / barSec));

  const partList = tracks
    .map(
      (t, idx) =>
        `    <score-part id="P${idx + 1}"><part-name>${xmlEscape(t.instrument)}</part-name></score-part>`,
    )
    .join('\n');

  const partsXml = tracks
    .map((track, idx) => {
      const measures: string[] = [];
      for (let m = 0; m < measureCount; m++) {
        const mStart = m * barSec;
        const mEnd = (m + 1) * barSec;
        const mNotes = track.notes
          .filter((n) => n.startSec >= mStart - 0.01 && n.startSec < mEnd - 0.01)
          .sort((a, b) => a.startSec - b.startSec);
        const mChord = idx === 0 ? chords.find((c) => c.startSec < mEnd && c.endSec > mStart) : undefined;
        const items: string[] = [];
        if (m === 0) {
          items.push(
            `      <attributes><divisions>${divisions}</divisions><key><fifths>0</fifths></key><time><beats>${meter}</beats><beat-type>4</beat-type></time><clef><sign>${track.instrument === 'bass' ? 'F' : 'G'}</sign><line>${track.instrument === 'bass' ? '4' : '2'}</line></clef></attributes>`,
          );
          items.push(
            `      <direction placement="above"><sound tempo="${Math.round(bpm)}"/></direction>`,
          );
        }
        if (mChord) {
          const rootStep = mChord.root[0] || 'C';
          const rootAlter = mChord.root.includes('#') ? 1 : mChord.root.includes('b') ? -1 : 0;
          const kindMap: Record<ScoreChord['quality'], string> = {
            maj: 'major',
            min: 'minor',
            '7': 'dominant',
            m7: 'minor-seventh',
            maj7: 'major-seventh',
          };
          items.push(
            `      <harmony><root><root-step>${rootStep}</root-step>${rootAlter !== 0 ? `<root-alter>${rootAlter}</root-alter>` : ''}</root><kind>${kindMap[mChord.quality]}</kind></harmony>`,
          );
        }
        if (mNotes.length === 0) {
          items.push(`      <note><rest/><duration>${meter * divisions}</duration><type>whole</type></note>`);
        } else {
          for (const note of mNotes) {
            const pc = ((Math.round(note.midi) % 12) + 12) % 12;
            const octave = Math.floor(Math.round(note.midi) / 12) - 1;
            const xmlPitch = XML_STEPS[pc];
            const durDivs = Math.max(1, Math.min(meter * divisions, Math.round((note.durationSec / beatSec) * divisions)));
            items.push(
              `      <note><pitch><step>${xmlPitch.step}</step>${xmlPitch.alter !== 0 ? `<alter>${xmlPitch.alter}</alter>` : ''}<octave>${octave}</octave></pitch><duration>${durDivs}</duration><type>${durationType(divisions, durDivs)}</type></note>`,
            );
          }
        }
        measures.push(`    <measure number="${m + 1}">\n${items.join('\n')}\n    </measure>`);
      }
      return `  <part id="P${idx + 1}">\n${measures.join('\n')}\n  </part>`;
    })
    .join('\n');

  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<score-partwise version="4.0">',
    `  <work><work-title>${xmlEscape(options.title || 'Transcribed Score')}</work-title></work>`,
    '  <part-list>',
    partList,
    '  </part-list>',
    partsXml,
    '</score-partwise>',
  ].join('\n');
}

/** Derive bar-aligned chords and global key/scale strictly from decoded MuScriptor MIDI notes. */
export function detectKeyAndChordsFromNotes(
  notes: TranscribedNote[],
  durationSec: number,
  bpm: number,
  meter: number,
  overrideKeyScale?: string,
): { chords: ScoreChord[]; keyScale: string } {
  const safeBpm = Math.max(30, Math.min(300, bpm || 120));
  const safeMeter = Math.max(2, Math.min(7, meter || 4));
  const barSec = (60 / safeBpm) * safeMeter;
  const chords: ScoreChord[] = [];
  const totalChroma = new Array<number>(12).fill(0);
  const chordStepSec = Math.min(barSec, Math.max(0.5, durationSec));

  for (let t = 0; t < durationSec - 0.05; t += chordStepSec) {
    const end = Math.min(durationSec, t + chordStepSec);
    const chroma = new Array<number>(12).fill(0);
    for (const note of notes) {
      const overlap = Math.min(end, note.endSec) - Math.max(t, note.startSec);
      if (overlap <= 0) continue;
      const pc = ((Math.round(note.midi) % 12) + 12) % 12;
      const velWeight = Math.max(0.05, Math.min(1, note.velocity / 127));
      const confWeight = Math.max(0.05, Math.min(1, note.confidence));
      const weight = overlap * velWeight * confWeight;
      chroma[pc] += weight;
      totalChroma[pc] += weight;
    }
    const matched = matchChromaToChord(chroma);
    if (!matched) continue;
    const prev = chords[chords.length - 1];
    if (prev && prev.chord === matched.chord && Math.abs(prev.endSec - t) <= 0.1) {
      prev.endSec = round3(end);
    } else {
      chords.push({
        chord: matched.chord,
        root: matched.root,
        quality: matched.quality,
        startSec: round3(t),
        endSec: round3(end),
        confidence: matched.confidence,
      });
    }
  }

  if (totalChroma.every((v) => v === 0)) {
    for (const note of notes) {
      const dur = Math.max(0.01, note.durationSec || note.endSec - note.startSec);
      const pc = ((Math.round(note.midi) % 12) + 12) % 12;
      totalChroma[pc] += dur * Math.max(0.05, note.velocity / 127) * Math.max(0.05, note.confidence);
    }
  }

  const keyMatch = matchChromaToChord(totalChroma);
  const keyScale =
    overrideKeyScale ||
    (keyMatch ? `${keyMatch.root} ${keyMatch.quality === 'min' || keyMatch.quality === 'm7' ? 'minor' : 'major'}` : 'C major');
  return { chords, keyScale };
}

function assembleTranscriptionResult(params: {
  engine: TranscriptionResult['engine'];
  bpm: number;
  meter: number;
  keyScale: string;
  durationSec: number;
  defaultInstrument: string;
  stemRole?: string;
  notes: TranscribedNote[];
  chords: ScoreChord[];
  formats: Set<'notes' | 'chords' | 'midi' | 'musicxml'>;
}): TranscriptionResult {
  const byInstrument = new Map<string, TranscribedNote[]>();
  for (const n of params.notes) {
    const list = byInstrument.get(n.instrument) ?? [];
    list.push(n);
    byInstrument.set(n.instrument, list);
  }
  if (byInstrument.size === 0) {
    byInstrument.set(params.defaultInstrument, []);
  }
  let nextChannel = 0;
  const tracks: TranscriptionTrack[] = [...byInstrument.entries()].map(([instrument, trackNotes]) => {
    if (nextChannel === 9) nextChannel++; // reserve MIDI ch 10 for drums
    const channel = instrument === 'drums' ? 9 : nextChannel++ % 16;
    return {
      instrument,
      midiProgram: INSTRUMENT_PROGRAMS[instrument] ?? 0,
      channel,
      notes: trackNotes,
    };
  });

  const result: TranscriptionResult = {
    engine: params.engine,
    bpm: round3(params.bpm),
    keyScale: params.keyScale,
    meter: params.meter,
    durationSec: round3(params.durationSec),
    notes: params.formats.has('notes') ? params.notes : [],
    chords: params.formats.has('chords') ? params.chords : [],
    tracks,
  };
  if (params.formats.has('midi')) {
    result.midiBase64 = encodeStandardMidi(tracks, { bpm: params.bpm, meter: params.meter }).toString('base64');
  }
  if (params.formats.has('musicxml')) {
    result.musicXml = encodeMusicXml(tracks, params.chords, {
      bpm: params.bpm,
      meter: params.meter,
      keyScale: params.keyScale,
      durationSec: params.durationSec,
      title: params.stemRole ? `${params.stemRole} transcription` : 'Transcribed Score',
    });
  }
  return result;
}

export const TRANSCRIBE_WORKER_TIMEOUT_MS = 45_000;

/** Run clean-room `muscriptor-clean.onnx` 88-key polyphonic multi-instrument AMT over PCM WAV audio (strictly fail closed). */
export async function transcribeAudioBuffer(
  wavBuffer: Buffer,
  options: Options = {},
  runtime: Runtime = {},
): Promise<TranscriptionResult> {
  const wave = readWave(wavBuffer);
  const mono = new Float32Array(wave.frames);
  const invCh = 1 / wave.channels;
  for (let f = 0; f < wave.frames; f++) {
    let sum = 0;
    for (let ch = 0; ch < wave.channels; ch++) sum += readSample(wave, f, ch);
    mono[f] = sum * invCh;
  }

  const bpm = options.bpm ?? 120;
  const meter = options.meter ?? 4;
  const minNoteSec = (options.minNoteMs ?? 70) / 1000;
  const formats = new Set<'notes' | 'chords' | 'midi' | 'musicxml'>(options.formats ?? ['notes', 'chords', 'midi', 'musicxml']);
  const requestedInstrument = options.stemRole || options.instruments?.[0];
  const defaultInstrument = (requestedInstrument || 'piano').toLowerCase();
  const instrumentId = resolveMuscriptorInstrumentId(requestedInstrument);

  let session: Session;
  let tensorFactory = runtime.tensorFactory;
  if (runtime.session) {
    session = runtime.session;
  } else {
    const modelPath = runtime.modelPath ?? resolveMuscriptorModelPath();
    if (!modelPath) {
      throw unavailable('MuScriptor ONNX model is unavailable: muscriptor-clean.onnx not configured');
    }
    const loaded = await loadMuscriptorSession(modelPath);
    session = loaded.session;
    tensorFactory = tensorFactory ?? loaded.tensorFactory;
  }

  const mono24k =
    wave.rate === MUSCRIPTOR_SAMPLE_RATE
      ? mono
      : resamplePcm({ left: mono, right: mono, channels: 1, sampleRate: wave.rate }, MUSCRIPTOR_SAMPLE_RATE).left;

  const mel = computeMuscriptorLogMel(mono24k, MUSCRIPTOR_SAMPLE_RATE, runtime.nMels ?? MUSCRIPTOR_N_MELS);
  const roll = await inferMuscriptorChunked(session, mel, {
    instrumentId,
    tensorFactory,
  });
  const notes = decodeMuscriptorPianoRoll(roll, {
    frameSec: 1 / MUSCRIPTOR_FPS,
    minNoteSec,
    instrument: defaultInstrument,
    stemRole: options.stemRole,
  });

  const { chords, keyScale } = detectKeyAndChordsFromNotes(
    notes,
    wave.duration,
    bpm,
    meter,
    options.keyScale,
  );

  return assembleTranscriptionResult({
    engine: 'muscriptor-clean',
    bpm,
    meter,
    keyScale,
    durationSec: wave.duration,
    defaultInstrument,
    stemRole: options.stemRole,
    notes,
    chords,
    formats,
  });
}

function phaseSafeMonoFromWave(wave: ReturnType<typeof readWave>): Float32Array {
  const n = wave.frames;
  const mono = new Float32Array(n);
  if (wave.channels <= 1) {
    for (let f = 0; f < n; f++) mono[f] = readSample(wave, f, 0);
    return mono;
  }
  const step = Math.max(256, wave.rate);
  for (let start = 0; start < n; start += step) {
    const end = Math.min(n, start + step);
    let ll = 0;
    let rr = 0;
    let lr = 0;
    for (let f = start; f < end; f++) {
      const l = readSample(wave, f, 0);
      const r = readSample(wave, f, 1);
      ll += l * l;
      rr += r * r;
      lr += l * r;
    }
    const denom = Math.sqrt(ll * rr + 1e-15);
    const corr = denom > 1e-12 ? lr / denom : 1.0;
    if (corr >= 0.25) {
      for (let f = start; f < end; f++) {
        mono[f] = 0.5 * (readSample(wave, f, 0) + readSample(wave, f, 1));
      }
    } else {
      const ch = ll >= rr ? 0 : 1;
      for (let f = start; f < end; f++) {
        mono[f] = readSample(wave, f, ch);
      }
    }
  }
  return mono;
}

function percentileSorted(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.max(0, Math.min(sorted.length - 1, (sorted.length - 1) * p));
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

const VOCAL_CHUNK_PAD_FRAMES = 25;
const VOCAL_SILENCE_RMS = 0.001;

function buildVocalChunkWindows(
  mono24k: Float32Array,
  totalFrames: number,
  spans?: readonly Span[],
): Array<{ s0: number; e0: number }> {
  const win = MUSCRIPTOR_WINDOW_FRAMES;
  if (totalFrames <= 0) return [];

  if (spans && spans.length > 0) {
    const boundsByChunk = new Map<number, { minF: number; maxF: number }>();
    for (const sp of spans) {
      const f0 = Math.max(0, Math.floor(sp.startSec * MUSCRIPTOR_FPS));
      const f1 = Math.min(totalFrames, Math.ceil(sp.endSec * MUSCRIPTOR_FPS));
      if (f1 <= f0) continue;
      const c0 = Math.floor(f0 / win);
      const c1 = Math.floor(Math.max(f0, f1 - 1) / win);
      for (let c = c0; c <= c1; c++) {
        const chunkStart = c * win;
        const chunkEnd = Math.min(totalFrames, chunkStart + win);
        const lo = Math.max(chunkStart, f0 - VOCAL_CHUNK_PAD_FRAMES);
        const hi = Math.min(chunkEnd, f1 + VOCAL_CHUNK_PAD_FRAMES);
        const cur = boundsByChunk.get(c);
        if (!cur) {
          boundsByChunk.set(c, { minF: lo, maxF: hi });
        } else {
          if (lo < cur.minF) cur.minF = lo;
          if (hi > cur.maxF) cur.maxF = hi;
        }
      }
    }
    return Array.from(boundsByChunk.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([, b]) => ({ s0: b.minF, e0: b.maxF }))
      .filter((w) => w.e0 > w.s0);
  }

  // Span-free prewarm mode: run only over chunks containing vocal energy (> -60 dBFS),
  // trimming silent leading/trailing edges inside each 10 s chunk with 0.5 s margin.
  const out: Array<{ s0: number; e0: number }> = [];
  const totalChunks = Math.ceil(totalFrames / win);
  for (let c = 0; c < totalChunks; c++) {
    const chunkStart = c * win;
    const chunkEnd = Math.min(totalFrames, chunkStart + win);
    let firstActive = -1;
    let lastActive = -1;
    for (let fr = chunkStart; fr < chunkEnd; fr++) {
      const sampleStart = fr * MUSCRIPTOR_HOP;
      const sampleEnd = Math.min(mono24k.length, sampleStart + MUSCRIPTOR_HOP);
      if (sampleEnd <= sampleStart) continue;
      let sumSq = 0;
      for (let s = sampleStart; s < sampleEnd; s++) {
        const v = mono24k[s];
        sumSq += v * v;
      }
      const rms = Math.sqrt(sumSq / (sampleEnd - sampleStart));
      if (rms >= VOCAL_SILENCE_RMS) {
        if (firstActive < 0) firstActive = fr;
        lastActive = fr + 1;
      }
    }
    if (firstActive >= 0 && lastActive > firstActive) {
      const s0 = Math.max(chunkStart, firstActive - VOCAL_CHUNK_PAD_FRAMES);
      const e0 = Math.min(chunkEnd, lastActive + VOCAL_CHUNK_PAD_FRAMES);
      if (e0 > s0) out.push({ s0, e0 });
    }
  }
  return out;
}

/**
 * Pure aggregation of a precomputed MuScriptor vocal `Grid` (`frameProbs`) over exact lyric spans.
 */
export function summarizeVocalPolyphony(grid: Grid, spans: readonly Span[]): Polyphony[] {
  if (spans.length === 0) return [];
  const { frameProbs, totalFrames } = grid;
  const thr = 0.35;
  return spans.map((sp) => {
    const f0 = Math.max(0, Math.round(sp.startSec * MUSCRIPTOR_FPS));
    const f1 = Math.min(totalFrames, Math.round(sp.endSec * MUSCRIPTOR_FPS));
    if (f1 <= f0) {
      return { polyphonyPct: 0, meanVoices: 0, f0MedianHz: null, f0RangeHz: null, voicedRatio: 0 };
    }
    const spanFrames = f1 - f0;
    let voiced = 0;
    let poly = 0;
    let voiceSum = 0;
    const pitchesHz: number[] = [];

    for (let fr = f0; fr < f1; fr++) {
      const rowOff = fr * MUSCRIPTOR_NUM_KEYS;
      const peaks: number[] = [];
      let curStart = -1;
      let curBest = -1;
      let curBestProb = -1;

      for (let k = 0; k < MUSCRIPTOR_NUM_KEYS; k++) {
        const p = frameProbs[rowOff + k];
        if (p < thr) continue;
        if (curStart < 0) {
          curStart = k;
          curBest = k;
          curBestProb = p;
        } else if (k - curStart <= 2) {
          if (p > curBestProb) {
            curBest = k;
            curBestProb = p;
          }
          curStart = k;
        } else {
          peaks.push(curBest);
          curStart = k;
          curBest = k;
          curBestProb = p;
        }
      }
      if (curBest >= 0) peaks.push(curBest);
      if (peaks.length === 0) continue;

      voiced += 1;
      const distinct: number[] = [peaks[0]];
      for (let i = 1; i < peaks.length; i++) {
        if (peaks[i] - distinct[distinct.length - 1] >= 2) {
          distinct.push(peaks[i]);
        }
      }
      voiceSum += distinct.length;
      if (distinct.length >= 2) poly += 1;

      let dominantKey = distinct[0];
      let dominantProb = frameProbs[rowOff + dominantKey];
      for (let i = 1; i < distinct.length; i++) {
        const pr = frameProbs[rowOff + distinct[i]];
        if (pr > dominantProb) {
          dominantProb = pr;
          dominantKey = distinct[i];
        }
      }
      const midi = MUSCRIPTOR_MIDI_MIN + dominantKey;
      pitchesHz.push(440 * Math.pow(2, (midi - 69) / 12));
    }

    pitchesHz.sort((a, b) => a - b);
    const f0MedianHz = pitchesHz.length > 0 ? Math.round(percentileSorted(pitchesHz, 0.5) * 10) / 10 : null;
    const f0RangeHz: [number, number] | null =
      pitchesHz.length >= 2
        ? [
            Math.round(percentileSorted(pitchesHz, 0.1) * 10) / 10,
            Math.round(percentileSorted(pitchesHz, 0.9) * 10) / 10,
          ]
        : null;

    return {
      polyphonyPct: voiced > 0 ? Math.round((1000 * poly) / voiced) / 10 : 0,
      meanVoices: voiced > 0 ? Math.round((100 * voiceSum) / voiced) / 100 : 0,
      f0MedianHz,
      f0RangeHz,
      voicedRatio: Math.round((1000 * voiced) / spanFrames) / 1000,
    };
  });
}

/**
 * Inline ONNX execution computing per-frame 88-key vocal probabilities (`muscriptor-clean.onnx`,
 * `vocals` FiLM ID 8) across span-bounded or energy-active windows inside the 10 s RoPE horizon.
 */
export async function computeVocalPolyphonyGridInline(
  wavBuffer: Buffer,
  spans?: readonly Span[],
  runtime: Runtime = {},
): Promise<Grid> {
  const wave = readWave(wavBuffer);
  const mono = phaseSafeMonoFromWave(wave);

  let session: Session;
  let tensorFactory = runtime.tensorFactory;
  if (runtime.session) {
    session = runtime.session;
  } else {
    const modelPath = runtime.modelPath ?? resolveMuscriptorModelPath();
    if (!modelPath) {
      throw unavailable('MuScriptor ONNX model is unavailable: muscriptor-clean.onnx not configured');
    }
    const loaded = await loadMuscriptorSession(modelPath);
    session = loaded.session;
    tensorFactory = tensorFactory ?? loaded.tensorFactory;
  }

  const mono24k =
    wave.rate === MUSCRIPTOR_SAMPLE_RATE
      ? mono
      : resamplePcm({ left: mono, right: mono, channels: 1, sampleRate: wave.rate }, MUSCRIPTOR_SAMPLE_RATE).left;

  const mel = computeMuscriptorLogMel(mono24k, MUSCRIPTOR_SAMPLE_RATE, runtime.nMels ?? MUSCRIPTOR_N_MELS);
  const totalFrames = mel.frames;
  const instId = resolveMuscriptorInstrumentId('vocals');
  const makeTensor = tensorFactory ?? ((_type, data, dims) => ({ data, dims }));

  const frameProbs = new Float32Array(totalFrames * MUSCRIPTOR_NUM_KEYS);
  const windows = buildVocalChunkWindows(mono24k, totalFrames, spans);

  const disposeTensor = (tensor: unknown): void => {
    if (tensor && typeof tensor === 'object' && 'dispose' in tensor) {
      const fn = (tensor as { dispose?: unknown }).dispose;
      if (typeof fn === 'function') fn.call(tensor);
    }
  };

  for (const { s0, e0 } of windows) {
    const chunkFrames = e0 - s0;
    if (chunkFrames <= 0) continue;
    const chunkMel = mel.data.slice(s0 * mel.bins, e0 * mel.bins);
    const instArr = new BigInt64Array([BigInt(instId)]);
    const melTensor = makeTensor('float32', chunkMel, [1, chunkFrames, mel.bins]);
    const instTensor = makeTensor('int64', instArr, [1]);
    let outputs: Record<string, Tensor> | null = null;
    try {
      outputs = await session.run({ log_mel: melTensor, instrument_id: instTensor });
      const frTensor = outputs.frame_logits;
      if (!frTensor) {
        throw new Error('MuScriptor ONNX outputs missing frame_logits');
      }
      const frRaw = frTensor.data as Float32Array;
      const base = s0 * MUSCRIPTOR_NUM_KEYS;
      const expectedLen = chunkFrames * MUSCRIPTOR_NUM_KEYS;
      if (frRaw.length !== expectedLen) {
        throw new Error(`Unexpected MuScriptor frame_logits size: expected ${expectedLen}, got ${frRaw.length}`);
      }
      for (let i = 0; i < expectedLen; i++) {
        frameProbs[base + i] = sigmoidClamped(frRaw[i]);
      }
    } finally {
      disposeTensor(melTensor);
      disposeTensor(instTensor);
      if (outputs) {
        for (const out of Object.values(outputs)) disposeTensor(out);
      }
    }
  }

  return { frameProbs, totalFrames };
}

/**
 * Offload vocal polyphony grid computation to the dedicated warm ONNX worker thread so it can
 * overlap cleanly with ElevenLabs Cue forced alignment.
 */
export async function computeVocalPolyphonyGrid(
  wavBuffer: Buffer,
  spans?: readonly Span[],
  runtime: Runtime = {},
): Promise<Grid> {
  if (runtime.session || !isMainThread) {
    return computeVocalPolyphonyGridInline(wavBuffer, spans, runtime);
  }
  return runDspTask<Grid>(
    'polyphonyGrid',
    {
      wav: wavBuffer,
      ...(spans ? { spans } : {}),
      options: {
        ...(runtime.modelPath ? { modelPath: runtime.modelPath } : {}),
        ...(typeof runtime.nMels === 'number' ? { nMels: runtime.nMels } : {}),
      },
    },
    () => computeVocalPolyphonyGridInline(wavBuffer, spans, runtime),
    90_000,
  );
}

/**
 * Inline implementation executed inside the dedicated ONNX worker thread (or directly in unit tests
 * when an injected `runtime.session` is provided).
 */
export async function analyzeVocalPolyphonyInline(
  wavBuffer: Buffer,
  spans: readonly Span[],
  runtime: Runtime = {},
): Promise<Polyphony[]> {
  if (spans.length === 0) return [];
  const grid = await computeVocalPolyphonyGridInline(wavBuffer, spans, runtime);
  return summarizeVocalPolyphony(grid, spans);
}

/**
 * Reuse loaded `muscriptor-clean.onnx` (`vocals` FiLM ID 8) with non-overlapping 10 s chunks
 * over active vocal spans to measure per-span polyphony, mean simultaneous voices, and singing F0.
 * Offloads ONNX inference to the dedicated single-slot worker in `editing/pool.ts` so the main
 * Fastify event loop never blocks.
 */
export async function analyzeVocalPolyphony(
  wavBuffer: Buffer,
  spans: readonly Span[],
  runtime: Runtime = {},
): Promise<Polyphony[]> {
  if (spans.length === 0) return [];
  if (runtime.session || !isMainThread) {
    return analyzeVocalPolyphonyInline(wavBuffer, spans, runtime);
  }
  return runDspTask<Polyphony[]>(
    'polyphony',
    {
      wav: wavBuffer,
      spans,
      options: {
        ...(runtime.modelPath ? { modelPath: runtime.modelPath } : {}),
        ...(typeof runtime.nMels === 'number' ? { nMels: runtime.nMels } : {}),
      },
    },
    () => analyzeVocalPolyphonyInline(wavBuffer, spans, runtime),
    90_000,
  );
}

export const transcribeEditingRoutes: FastifyPluginAsync = async (fastify) => {
  fastify.post('/transcribe', { config: { rateLimit: { max: 30, timeWindow: '1 minute' } } }, async (request, reply) => {
    try {
      readUser(request);
      const body = transcribeRequestSchema.parse(request.body);
      if (!body.songId) {
        return reply.status(400).send({
          error: 'songId is required for audio transcription',
        });
      }

      const { song } = await readSong(request, body.songId, { allowRole: 'editor' });
      if (isPublishedState(song)) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }

      let resolvedUrl = body.audioUrl ? canonicalUrl(body.audioUrl) : undefined;
      if (!resolvedUrl) {
        resolvedUrl = song.url ? canonicalUrl(song.url) : undefined;
      } else {
        const [stems, takes] = await Promise.all([
          listStemsBySong(song.id),
          listTakesBySong(song.id),
        ]);
        const knownUrls = new Set<string>(
          [song.url, ...stems.map((s) => s.url), ...takes.map((t) => t.url)]
            .filter((u): u is string => typeof u === 'string' && u.length > 0)
            .map(canonicalUrl),
        );
        resolvedUrl = await assertSongAudioAllowed({
          rawUrl: resolvedUrl,
          songId: song.id,
          knownUrls,
          purpose: 'mix',
        });
      }

      if (!body.wavBase64 && !resolvedUrl) {
        return reply.status(400).send({ error: 'Audio source (songId, audioUrl, or wavBase64) is required' });
      }

      const wavBuffer = body.wavBase64
        ? await decodeWave(Buffer.from(body.wavBase64, 'base64'))
        : await decodeWave((await readAudio(resolvedUrl!)).buffer);

      const result = await transcribeAudioBuffer(wavBuffer, {
        bpm: body.bpm,
        keyScale: body.keyScale,
        meter: body.meter,
        minNoteMs: body.minNoteMs,
        stemRole: body.stemRole,
        instruments: body.instruments,
        formats: body.formats,
      });
      return reply.send(result);
    } catch (err: any) {
      if (reply.sent) return;
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Audio transcription failed'),
      });
    }
  });
};
