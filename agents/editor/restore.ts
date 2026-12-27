import { readWave } from '../../editing/audio.js';
import { BANDS, clamp, round1, round2, type Role } from '../mix/schema.js';
import type { EqBand, Operation, Plan } from './schema.js';
import { listWclapPlugins, resolveWclapPlugin, validateStagedOperations } from './tools.js';

export interface StereoPcm {
  left: Float32Array;
  right: Float32Array;
  sampleRate: number;
  channels: number;
  durationSec: number;
}

export interface DegradationMetrics {
  sampleRate: number;
  durationSec: number;
  peakDbfs: number;
  rmsDbfs: number;
  crestDb: number;
  clippedSamples: number;
  clippedRatio: number;
  humFreqHz: 50 | 60 | null;
  humProminenceDb: number;
  clicksPerSec: number;
  plosiveBursts: number;
  noiseFloorDbfs: number;
  hissRatioDb: number;
  mudExcessDb: number;
  sibilanceExcessDb: number;
  stereoCorrelation: number;
  stereoWidth: number;
  bandDbfs: number[];
}

export interface DegradationFinding {
  kind: 'clipping' | 'hum' | 'clicks' | 'plosives' | 'noise_hiss' | 'mud' | 'sibilance' | 'dynamics';
  severity: 'low' | 'medium' | 'high';
  measured: number;
  unit: string;
  summary: string;
}

export interface RestorationPlan {
  trackId: string;
  role: Role;
  metrics: DegradationMetrics;
  degradations: DegradationFinding[];
  lane1Ops: Plan['operations'];
  lane2Ops: Plan['operations'];
  operations: Plan['operations'];
}

export interface FxInversionResult {
  mode: 'paired' | 'blind';
  trackId: string;
  role: Role;
  analysis: {
    wetBandDbfs: number[];
    dryBandDbfs?: number[];
    bandDeltaDb: number[];
    wetCrestDb: number;
    dryCrestDb?: number;
    estimatedCompRatio: number;
    estimatedThresholdDb: number;
    estimatedMakeupDb: number;
    estimatedHpfHz: number | null;
    estimatedWidth: number;
    estimatedCorrelation: number;
    estimatedRt60Sec: number;
    estimatedReverbWet: number;
    estimatedSaturationDrive: number;
    harmonicTiltDb: number;
  };
  estimatedParams: {
    eqBands: EqBand[];
    hpfHz: number | null;
    comp: { thresholdDb: number; ratio: number; attackMs: number; releaseMs: number; makeupDb: number } | null;
    clipper: { driveDb: number; ceilingDb: number; mix: number } | null;
    saturator: { drive: number; mix: number } | null;
    exciter: { cutoffHz: number; drive: number; airMix: number; wet: number } | null;
    reverb: { wet: number; decaySec: number } | null;
    width: number;
    wclapPlugins: Array<{ pluginId: string; params: Record<string, number> }>;
  };
  operations: Plan['operations'];
}

const EPS = 1e-12;
const OCTAVE_CENTERS_HZ = [40, 100, 250, 630, 1600, 3500, 7500, 13000] as const;

const ROLE_REFERENCE_TILT_DB: Record<Role, readonly number[]> = {
  vocals: [-32, -16, -8, -4, -3, -4, -8, -14],
  drums: [-6, -2, -5, -7, -6, -5, -7, -11],
  bass: [-2, 0, -4, -10, -16, -22, -28, -34],
  keys: [-18, -8, -4, -3, -4, -7, -12, -18],
  guitar: [-24, -10, -4, -2, -3, -5, -10, -17],
  synth: [-10, -4, -4, -4, -4, -6, -9, -13],
  fx: [-18, -10, -7, -5, -4, -5, -7, -10],
  other: [-14, -6, -4, -4, -5, -6, -9, -14],
};

function linearToDb(amp: number): number {
  return 20 * Math.log10(Math.max(EPS, amp));
}

export function decodeWavToStereoPcm(wavBuffer: Buffer): StereoPcm {
  const wave = readWave(wavBuffer);
  const { channels, rate, bits, format, frames, samples, frameBytes } = wave;
  const left = new Float32Array(frames);
  const right = new Float32Array(frames);
  const bytesPerSample = bits / 8;

  for (let i = 0; i < frames; i++) {
    const base = i * frameBytes;
    const readCh = (ch: number): number => {
      const off = base + ch * bytesPerSample;
      if (format === 3) {
        return bits === 64 ? samples.readDoubleLE(off) : samples.readFloatLE(off);
      }
      if (bits === 8) return (samples[off] - 128) / 128;
      if (bits === 16) return samples.readInt16LE(off) / 32768;
      if (bits === 24) return samples.readIntLE(off, 3) / 8388608;
      return samples.readInt32LE(off) / 2147483648;
    };
    const l = readCh(0);
    const r = channels > 1 ? readCh(1) : l;
    left[i] = Number.isFinite(l) ? clamp(l, -4, 4) : 0;
    right[i] = Number.isFinite(r) ? clamp(r, -4, 4) : 0;
  }

  return { left, right, sampleRate: rate, channels, durationSec: frames / rate };
}

function toStereoPcm(input: Buffer | StereoPcm | Float32Array, sampleRate = 48000): StereoPcm {
  if (Buffer.isBuffer(input)) {
    return decodeWavToStereoPcm(input);
  }
  if (input instanceof Float32Array) {
    return {
      left: input,
      right: input,
      sampleRate,
      channels: 1,
      durationSec: input.length / Math.max(1, sampleRate),
    };
  }
  return input;
}

function buildMonoMix(pcm: StereoPcm): Float32Array {
  const n = pcm.left.length;
  const mono = new Float32Array(n);
  if (pcm.channels <= 1) {
    mono.set(pcm.left);
    return mono;
  }
  for (let i = 0; i < n; i++) {
    mono[i] = 0.5 * (pcm.left[i] + pcm.right[i]);
  }
  return mono;
}

/**
 * Exact windowed Goertzel DFT amplitude at frequency `freqHz` averaged across bounded frames.
 */
function measureToneAmplitude(mono: Float32Array, sampleRate: number, freqHz: number, maxSamples = 96000): number {
  const nyquist = sampleRate * 0.49;
  if (freqHz <= 1 || freqHz >= nyquist || mono.length < 32) return 0;
  const total = Math.min(mono.length, maxSamples);
  const blockLen = Math.min(total, Math.max(512, Math.min(24000, Math.round(sampleRate * 0.5))));
  const hop = Math.max(1, blockLen >> 1);
  const omega = (2 * Math.PI * freqHz) / sampleRate;
  const coeff = 2 * Math.cos(omega);

  let sumPower = 0;
  let blocks = 0;
  for (let start = 0; start + blockLen <= total; start += hop) {
    let s1 = 0;
    let s2 = 0;
    for (let n = 0; n < blockLen; n++) {
      const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (blockLen - 1));
      const s0 = mono[start + n] * w + coeff * s1 - s2;
      s2 = s1;
      s1 = s0;
    }
    const power = Math.max(0, s1 * s1 + s2 * s2 - coeff * s1 * s2);
    const amp = (2 * Math.sqrt(power)) / (blockLen * 0.5);
    sumPower += amp * amp;
    blocks++;
    if (blocks >= 16) break;
  }
  return blocks > 0 ? Math.sqrt(sumPower / blocks) : 0;
}

/**
 * Measures 8-band octave RMS spectrum in dBFS using 3 probe frequencies per octave band.
 */
function measureOctaveSpectrumDb(mono: Float32Array, sampleRate: number): number[] {
  const nyquist = sampleRate * 0.48;
  const out: number[] = [];
  for (const center of OCTAVE_CENTERS_HZ) {
    const probes = [center * 0.78, center, center * 1.26].filter((f) => f > 12 && f < nyquist);
    if (probes.length === 0) {
      out.push(-96);
      continue;
    }
    let acc = 0;
    for (const freq of probes) {
      const a = measureToneAmplitude(mono, sampleRate, freq);
      acc += a * a;
    }
    out.push(round1(clamp(linearToDb(Math.sqrt(acc / probes.length)), -96, 0)));
  }
  return out;
}

function measureFrameRmsDb(mono: Float32Array, sampleRate: number, frameMs = 50): number[] {
  const hop = Math.max(64, Math.round((sampleRate * frameMs) / 1000));
  const out: number[] = [];
  for (let start = 0; start + hop <= mono.length; start += hop) {
    let sumSq = 0;
    for (let i = 0; i < hop; i++) {
      const s = mono[start + i];
      sumSq += s * s;
    }
    out.push(linearToDb(Math.sqrt(sumSq / hop)));
  }
  return out;
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return -96;
  const idx = clamp(Math.floor(p * (sorted.length - 1)), 0, sorted.length - 1);
  return sorted[idx];
}

function measureStereoStats(pcm: StereoPcm): { correlation: number; width: number } {
  const n = Math.min(pcm.left.length, 192000);
  if (n === 0 || pcm.channels <= 1) return { correlation: 1, width: 0 };
  let sumLR = 0;
  let sumLL = 0;
  let sumRR = 0;
  let sumMid = 0;
  let sumSide = 0;
  for (let i = 0; i < n; i++) {
    const l = pcm.left[i];
    const r = pcm.right[i];
    sumLR += l * r;
    sumLL += l * l;
    sumRR += r * r;
    const m = 0.5 * (l + r);
    const s = 0.5 * (l - r);
    sumMid += m * m;
    sumSide += s * s;
  }
  const denom = Math.sqrt(sumLL * sumRR);
  const correlation = denom > EPS ? clamp(sumLR / denom, -1, 1) : 1;
  const rmsM = Math.sqrt(sumMid / n);
  const rmsS = Math.sqrt(sumSide / n);
  const width = rmsM + rmsS > EPS ? clamp((2 * rmsS) / (rmsM + rmsS), 0, 2) : 0;
  return { correlation: round2(correlation), width: round2(width) };
}

function estimateRt60AndReverbWet(mono: Float32Array, sampleRate: number): { rt60Sec: number; wet: number } {
  const framesDb = measureFrameRmsDb(mono, sampleRate, 25);
  if (framesDb.length < 8) return { rt60Sec: 0.4, wet: 0 };
  let maxIdx = 0;
  for (let i = 1; i < framesDb.length; i++) {
    if (framesDb[i] > framesDb[maxIdx]) maxIdx = i;
  }
  const peakDb = framesDb[maxIdx];
  if (peakDb < -45) return { rt60Sec: 0.4, wet: 0 };

  // Measure linear dB decay slope across post-peak tail up to 1.5s
  const maxSpan = Math.min(framesDb.length - 1 - maxIdx, 60);
  if (maxSpan < 4) return { rt60Sec: 0.4, wet: 0 };

  let lastAboveFloor = maxIdx;
  for (let k = 1; k <= maxSpan; k++) {
    if (framesDb[maxIdx + k] >= peakDb - 35) lastAboveFloor = maxIdx + k;
  }
  const dt = (lastAboveFloor - maxIdx) * 0.025;
  const dropDb = peakDb - framesDb[lastAboveFloor];
  if (dt <= 0.05 || dropDb < 3) {
    return { rt60Sec: 0.6, wet: 0.05 };
  }
  const rt60Sec = round2(clamp((60 / dropDb) * dt, 0.25, 6.0));
  // Compare late tail energy (100-400ms after peak) vs peak frame
  const lateStart = Math.min(framesDb.length - 1, maxIdx + 4);
  const lateEnd = Math.min(framesDb.length, maxIdx + 16);
  let lateAvg = -96;
  if (lateEnd > lateStart) {
    let s = 0;
    for (let i = lateStart; i < lateEnd; i++) s += framesDb[i];
    lateAvg = s / (lateEnd - lateStart);
  }
  const tailGapDb = peakDb - lateAvg;
  const wet = tailGapDb < 26 ? round2(clamp((26 - tailGapDb) / 40, 0.05, 0.65)) : 0;
  return { rt60Sec, wet };
}

function makeWclapOpIfAvailable(
  trackId: string,
  shortSlug: string,
  rawParams: Record<string, number>,
  summary: string,
): Operation | null {
  const plugin = resolveWclapPlugin(`space.rawchunks.${shortSlug}`) ?? resolveWclapPlugin(shortSlug);
  if (!plugin) return null;
  const params: Record<string, number> = {};
  for (const [name, val] of Object.entries(rawParams)) {
    const lower = name.trim().toLowerCase();
    const spec = plugin.params.find(
      (p) => !p.readonly && (p.key === name || p.name.trim().toLowerCase() === lower),
    );
    if (spec) {
      params[spec.name] = clamp(val, spec.min, spec.max);
    }
  }
  return {
    op: 'set_wclap_device',
    trackId,
    pluginId: plugin.id,
    ...(Object.keys(params).length > 0 ? { params } : {}),
    summary,
  };
}

/**
 * Real deterministic acoustic degradation analyzer operating directly on decoded stereo PCM.
 * Measures clipping, 50/60 Hz mains hum, clicks/pops, vocal plosives, noise floor/hiss,
 * low-mid mud, sibilance, and crest factor, then builds an ordered Lane-1 (repair/cleanup)
 * + Lane-2 (tone/dynamics) restoration chain validated against the live DAW schema.
 */
export function analyzeDegradations(
  audio: Buffer | StereoPcm | Float32Array,
  options?: { sampleRate?: number; trackId?: string; role?: Role },
): RestorationPlan {
  const pcm = toStereoPcm(audio, options?.sampleRate ?? 48000);
  const trackId = options?.trackId?.trim() || 'master';
  const role: Role = options?.role ?? 'other';
  const mono = buildMonoMix(pcm);
  const n = mono.length;
  const sr = pcm.sampleRate;

  // 1. Peak, RMS, crest, and consecutive clipping run detector
  let peak = 0;
  let sumSq = 0;
  let clippedSamples = 0;
  let consecutiveHot = 0;
  for (let i = 0; i < n; i++) {
    const aL = Math.abs(pcm.left[i]);
    const aR = Math.abs(pcm.right[i]);
    const a = aL > aR ? aL : aR;
    if (a > peak) peak = a;
    sumSq += mono[i] * mono[i];
    if (a >= 0.995) {
      consecutiveHot++;
      if (consecutiveHot >= 2) clippedSamples++;
    } else {
      consecutiveHot = 0;
    }
  }
  const peakDbfs = round1(clamp(linearToDb(peak), -96, 0));
  const rmsDbfs = round1(clamp(linearToDb(Math.sqrt(sumSq / Math.max(1, n))), -96, 0));
  const crestDb = round1(Math.max(0, peakDbfs - rmsDbfs));
  const clippedRatio = n > 0 ? clippedSamples / n : 0;

  // 2. Mains hum detector (50 Hz vs 60 Hz fundamental + 2nd/3rd harmonics vs neighbor bins)
  const hum50 =
    measureToneAmplitude(mono, sr, 50) +
    0.5 * measureToneAmplitude(mono, sr, 100) +
    0.25 * measureToneAmplitude(mono, sr, 150);
  const hum60 =
    measureToneAmplitude(mono, sr, 60) +
    0.5 * measureToneAmplitude(mono, sr, 120) +
    0.25 * measureToneAmplitude(mono, sr, 180);
  const humRef =
    (measureToneAmplitude(mono, sr, 42) +
      measureToneAmplitude(mono, sr, 76) +
      measureToneAmplitude(mono, sr, 136)) /
    3;
  const hum50Db = linearToDb(hum50 / Math.max(EPS, humRef * 1.75));
  const hum60Db = linearToDb(hum60 / Math.max(EPS, humRef * 1.75));
  let humFreqHz: 50 | 60 | null = null;
  let humProminenceDb = 0;
  if (hum50Db >= 10 && hum50Db >= hum60Db && linearToDb(hum50) > -52) {
    humFreqHz = 50;
    humProminenceDb = round1(hum50Db);
  } else if (hum60Db >= 10 && hum60Db > hum50Db && linearToDb(hum60) > -52) {
    humFreqHz = 60;
    humProminenceDb = round1(hum60Db);
  }

  // 3. Impulsive click/pop detector via 2nd-difference MAD outlier threshold
  const scanLen = Math.min(n, sr * 12);
  let clickCount = 0;
  if (scanLen >= 64) {
    const d2 = new Float32Array(scanLen - 2);
    for (let i = 1; i < scanLen - 1; i++) {
      d2[i - 1] = Math.abs(mono[i + 1] - 2 * mono[i] + mono[i - 1]);
    }
    const stride = Math.max(1, Math.floor(d2.length / 2048));
    const sampleBuf: number[] = [];
    for (let i = 0; i < d2.length; i += stride) sampleBuf.push(d2[i]);
    sampleBuf.sort((a, b) => a - b);
    const mad = Math.max(1e-5, percentile(sampleBuf, 0.5));
    const clickThreshold = Math.max(0.08, mad * 14);
    const minGap = Math.max(8, Math.round(sr * 0.005));
    let lastClick = -minGap;
    for (let i = 0; i < d2.length; i++) {
      if (d2[i] > clickThreshold && i - lastClick >= minGap) {
        clickCount++;
        lastClick = i;
      }
    }
  }
  const clicksPerSec = round2(clickCount / Math.max(0.1, scanLen / sr));

  // 4. Vocal plosive burst detector (20 ms sub-110 Hz transient bursts above mid body)
  let plosiveBursts = 0;
  const win20 = Math.max(64, Math.round(sr * 0.02));
  const lpAlpha = 1 - Math.exp((-2 * Math.PI * 110) / sr);
  let lpState = 0;
  let lastPlosive = -10;
  for (let start = 0, idx = 0; start + win20 <= scanLen; start += win20, idx++) {
    let lowSq = 0;
    let totalSq = 0;
    for (let i = 0; i < win20; i++) {
      const s = mono[start + i];
      lpState += lpAlpha * (s - lpState);
      lowSq += lpState * lpState;
      totalSq += s * s;
    }
    const lowRms = Math.sqrt(lowSq / win20);
    const highRms = Math.sqrt(Math.max(0, totalSq - lowSq) / win20);
    if (linearToDb(lowRms) > -24 && lowRms > highRms * 2.2 && idx - lastPlosive >= 5) {
      plosiveBursts++;
      lastPlosive = idx;
    }
  }

  // 5. Noise floor, 8-band spectrum, hiss, mud, sibilance, and stereo stats
  const frameRms = measureFrameRmsDb(mono, sr, 50);
  const sortedFrames = [...frameRms].sort((a, b) => a - b);
  const noiseFloorDbfs = round1(percentile(sortedFrames, 0.1));
  const bandDbfs = measureOctaveSpectrumDb(mono, sr);
  const midBodyDb = (bandDbfs[3] + bandDbfs[4]) * 0.5;
  const hissRatioDb = round1(Math.max(bandDbfs[6], bandDbfs[7]) - midBodyDb);
  const mudExcessDb = round1(bandDbfs[2] - midBodyDb);
  const sibilanceExcessDb = round1(bandDbfs[6] - bandDbfs[4]);
  const { correlation: stereoCorrelation, width: stereoWidth } = measureStereoStats(pcm);

  const metrics: DegradationMetrics = {
    sampleRate: sr,
    durationSec: round2(pcm.durationSec),
    peakDbfs,
    rmsDbfs,
    crestDb,
    clippedSamples,
    clippedRatio: Number(clippedRatio.toFixed(6)),
    humFreqHz,
    humProminenceDb,
    clicksPerSec,
    plosiveBursts,
    noiseFloorDbfs,
    hissRatioDb,
    mudExcessDb,
    sibilanceExcessDb,
    stereoCorrelation,
    stereoWidth,
    bandDbfs,
  };

  // Build degradation findings and ordered Lane-1 (Repair/Cleanup) + Lane-2 (Tone/Dynamics) chains
  const degradations: DegradationFinding[] = [];
  const rawLane1: Operation[] = [];
  const rawLane2: Operation[] = [];

  if (clippedSamples >= 4 || peakDbfs >= -0.1) {
    const severity = clippedRatio > 0.002 ? 'high' : clippedRatio > 0.0003 ? 'medium' : 'low';
    degradations.push({
      kind: 'clipping',
      severity,
      measured: clippedSamples,
      unit: 'samples',
      summary: `Detected ${clippedSamples} clipped samples (${peakDbfs} dBFS peak).`,
    });
  }

  if (clicksPerSec >= 1.0) {
    const severity = clicksPerSec >= 6 ? 'high' : clicksPerSec >= 2.5 ? 'medium' : 'low';
    degradations.push({
      kind: 'clicks',
      severity,
      measured: clicksPerSec,
      unit: 'clicks/s',
      summary: `Detected impulsive clicks/pops (${clicksPerSec}/s).`,
    });
  }

  if (plosiveBursts >= 2 && (role === 'vocals' || role === 'other')) {
    const severity = plosiveBursts >= 6 ? 'high' : plosiveBursts >= 3 ? 'medium' : 'low';
    degradations.push({
      kind: 'plosives',
      severity,
      measured: plosiveBursts,
      unit: 'bursts',
      summary: `Detected ${plosiveBursts} low-frequency plosive bursts (<110 Hz).`,
    });
  }

  if (
    clippedSamples >= 4 ||
    clicksPerSec >= 1.0 ||
    humFreqHz !== null ||
    (plosiveBursts >= 2 && role === 'vocals')
  ) {
    const repairOp = makeWclapOpIfAvailable(
      trackId,
      'repair',
      {
        'De-Click': clicksPerSec >= 1.0 ? clamp(clicksPerSec / 10, 0.25, 0.85) : 0,
        'De-Clip': clippedSamples >= 4 ? clamp(0.35 + clippedRatio * 80, 0.35, 0.9) : 0,
        'De-Plosive': plosiveBursts >= 2 ? clamp(plosiveBursts / 8, 0.3, 0.85) : 0,
        ...(humFreqHz !== null
          ? {
              'Hum Freq': humFreqHz === 60 ? 1 : 0,
              'De-Hum': clamp(0.45 + (humProminenceDb - 10) / 30, 0.45, 0.9),
            }
          : {}),
        Mix: 1,
      },
      'Lane 1 repair: de-click, de-clip, de-hum, and plosive suppression',
    );
    if (repairOp) rawLane1.push(repairOp);
  }

  if (noiseFloorDbfs > -54 && rmsDbfs - noiseFloorDbfs < 34) {
    const severity = noiseFloorDbfs > -40 ? 'high' : noiseFloorDbfs > -48 ? 'medium' : 'low';
    degradations.push({
      kind: 'noise_hiss',
      severity,
      measured: noiseFloorDbfs,
      unit: 'dBFS',
      summary: `Elevated background noise floor (${noiseFloorDbfs} dBFS, high-band tilt ${hissRatioDb} dB).`,
    });
    const denoiseOp = makeWclapOpIfAvailable(
      trackId,
      'denoise',
      {
        Reduction: severity === 'high' ? 0.65 : severity === 'medium' ? 0.45 : 0.25,
        Mix: 1,
      },
      `Lane 1 noise reduction for ${noiseFloorDbfs} dBFS floor`,
    );
    if (denoiseOp) rawLane1.push(denoiseOp);
  }

  const lane1EqBands: EqBand[] = [];
  if (humFreqHz !== null) {
    const severity = humProminenceDb >= 18 ? 'high' : humProminenceDb >= 13 ? 'medium' : 'low';
    degradations.push({
      kind: 'hum',
      severity,
      measured: humFreqHz,
      unit: 'Hz',
      summary: `Detected ${humFreqHz} Hz mains hum (+${humProminenceDb} dB prominence with harmonics).`,
    });
    lane1EqBands.push(
      { freqHz: humFreqHz, gainDb: -12, q: 12, type: 'notch' },
      { freqHz: humFreqHz * 2, gainDb: -8, q: 10, type: 'notch' },
      { freqHz: humFreqHz * 3, gainDb: -5, q: 10, type: 'notch' },
    );
  }
  if (role === 'vocals' || plosiveBursts >= 2 || (bandDbfs[0] > bandDbfs[2] + 6 && role !== 'bass' && role !== 'drums')) {
    const hpfHz = role === 'vocals' ? 85 : 40;
    lane1EqBands.push({ freqHz: hpfHz, gainDb: 0, q: 0.71, type: 'hpf' });
  }
  if (lane1EqBands.length > 0) {
    rawLane1.push({
      op: 'set_device_param',
      trackId,
      device: 'eq',
      bands: lane1EqBands.slice(0, 6),
      summary: humFreqHz ? `Lane 1 surgical ${humFreqHz} Hz hum notch & rumble HPF` : 'Lane 1 sub-rumble HPF',
    });
  }

  if (sibilanceExcessDb > 3.5 && (role === 'vocals' || role === 'other')) {
    const severity = sibilanceExcessDb > 8 ? 'high' : sibilanceExcessDb > 5.5 ? 'medium' : 'low';
    degradations.push({
      kind: 'sibilance',
      severity,
      measured: sibilanceExcessDb,
      unit: 'dB',
      summary: `Harsh upper-mid sibilance spike (+${sibilanceExcessDb} dB around 7.5 kHz).`,
    });
    const deessOp = makeWclapOpIfAvailable(
      trackId,
      'deess',
      { Threshold: severity === 'high' ? -26 : -20, Range: severity === 'high' ? 8 : 5, Center: 7200 },
      `Lane 1 de-esser targeting +${sibilanceExcessDb} dB sibilance`,
    );
    if (deessOp) rawLane1.push(deessOp);
  }

  // Lane 2: Corrective tonal balance & dynamics stabilization
  if (mudExcessDb > 4.5) {
    const severity = mudExcessDb > 9 ? 'high' : mudExcessDb > 6.5 ? 'medium' : 'low';
    degradations.push({
      kind: 'mud',
      severity,
      measured: mudExcessDb,
      unit: 'dB',
      summary: `Low-mid mud buildup (+${mudExcessDb} dB around 250 Hz).`,
    });
    const cutDb = -round1(clamp((mudExcessDb - 3) * 0.55, 1.5, 5.5));
    rawLane2.push({
      op: 'set_device_param',
      trackId,
      device: 'eq',
      bands: [{ freqHz: 260, gainDb: cutDb, q: 1.8, type: 'bell' }],
      summary: `Lane 2 corrective low-mid cut (${cutDb} dB @ 260 Hz)`,
    });
  }

  if (crestDb > 18 || crestDb < 4.5) {
    const spiky = crestDb > 18;
    degradations.push({
      kind: 'dynamics',
      severity: crestDb > 23 || crestDb < 3.0 ? 'high' : 'medium',
      measured: crestDb,
      unit: 'dB',
      summary: spiky
        ? `Wide uncontrolled transient peaks (crest ${crestDb} dB).`
        : `Over-compressed dynamics (crest ${crestDb} dB).`,
    });
    if (spiky) {
      rawLane2.push({
        op: 'add_device',
        trackId,
        device: 'comp',
        params: {
          thresholdDb: round1(clamp(rmsDbfs + 4, -30, -8)),
          ratio: 3.0,
          attackMs: 12,
          releaseMs: 120,
          makeupDb: 1.5,
        },
        summary: `Lane 2 gentle leveling compression (crest ${crestDb} dB)`,
      });
      rawLane2.push({
        op: 'add_device',
        trackId,
        device: 'clipper',
        params: {
          driveDb: 1.5,
          ceilingDb: -1.0,
          knee: 0.4,
          mix: 1.0,
          mode: 'knee',
        },
        summary: 'Lane 2 soft-knee peak containment before limiter',
      });
    }
  }

  if (peakDbfs > -1.0 || clippedSamples > 0 || rawLane2.length > 0) {
    rawLane2.push({
      op: 'add_device',
      trackId,
      device: 'limiter',
      params: { ceilingDb: -1.0, driveDb: 0 },
      summary: 'Lane 2 protective true-peak ceiling (-1.0 dBTP)',
    });
  }

  const tracks = trackId === 'master' ? [] : [{ id: trackId, name: trackId, role }];
  const validateBucket = (ops: Operation[]): Plan['operations'] => {
    if (ops.length === 0) return [];
    const checked = validateStagedOperations(ops.slice(0, 8), tracks);
    return checked.valid ? checked.operations : [];
  };

  const lane1Ops = validateBucket(rawLane1);
  const lane2Ops = validateBucket(rawLane2);
  const combined = [...lane1Ops, ...lane2Ops].slice(0, 8);

  return {
    trackId,
    role,
    metrics,
    degradations,
    lane1Ops,
    lane2Ops,
    operations: combined,
  };
}

/**
 * Real deterministic FX inversion estimating editable native DAW rack + `.wclap`
 * parameters from either a dry/wet audio pair (`mode: 'paired'`) or a single
 * reference stem (`mode: 'blind'`).
 */
export function estimateRackFromAudio(params: {
  wetAudio: Buffer | StereoPcm | Float32Array;
  dryAudio?: Buffer | StereoPcm | Float32Array;
  sampleRate?: number;
  trackId?: string;
  role?: Role;
}): FxInversionResult {
  const wetPcm = toStereoPcm(params.wetAudio, params.sampleRate ?? 48000);
  const dryPcm = params.dryAudio ? toStereoPcm(params.dryAudio, params.sampleRate ?? wetPcm.sampleRate) : null;
  const mode: 'paired' | 'blind' = dryPcm ? 'paired' : 'blind';
  const trackId = params.trackId?.trim() || 'master';
  const role: Role = params.role ?? 'other';

  const wetMono = buildMonoMix(wetPcm);
  const wetBandDbfs = measureOctaveSpectrumDb(wetMono, wetPcm.sampleRate);
  const wetFrames = measureFrameRmsDb(wetMono, wetPcm.sampleRate, 30);
  const wetSorted = [...wetFrames].sort((a, b) => a - b);
  const wetP90 = percentile(wetSorted, 0.9);
  const wetP20 = percentile(wetSorted, 0.2);
  const wetDr = Math.max(1, wetP90 - wetP20);

  let wetPeak = 0;
  let wetSumSq = 0;
  for (let i = 0; i < wetMono.length; i++) {
    const a = Math.abs(wetMono[i]);
    if (a > wetPeak) wetPeak = a;
    wetSumSq += wetMono[i] * wetMono[i];
  }
  const wetPeakDb = linearToDb(wetPeak);
  const wetRmsDb = linearToDb(Math.sqrt(wetSumSq / Math.max(1, wetMono.length)));
  const wetCrestDb = round1(Math.max(0, wetPeakDb - wetRmsDb));

  let dryBandDbfs: number[] | undefined;
  let dryCrestDb: number | undefined;
  let bandDeltaDb: number[];
  let estimatedCompRatio = 1.0;
  let estimatedThresholdDb = -18.0;
  let estimatedMakeupDb = 0.0;

  if (dryPcm) {
    const dryMono = buildMonoMix(dryPcm);
    dryBandDbfs = measureOctaveSpectrumDb(dryMono, dryPcm.sampleRate);
    const wetMean = wetBandDbfs.slice(1, 7).reduce((a, b) => a + b, 0) / 6;
    const dryMean = dryBandDbfs.slice(1, 7).reduce((a, b) => a + b, 0) / 6;
    const levelOffset = wetMean - dryMean;
    bandDeltaDb = wetBandDbfs.map((w, idx) => round1(clamp(w - dryBandDbfs![idx] - levelOffset, -12, 12)));

    const dryFrames = measureFrameRmsDb(dryMono, dryPcm.sampleRate, 30);
    const drySorted = [...dryFrames].sort((a, b) => a - b);
    const dryP90 = percentile(drySorted, 0.9);
    const dryP20 = percentile(drySorted, 0.2);
    const dryDr = Math.max(1, dryP90 - dryP20);

    let dryPeak = 0;
    let drySumSq = 0;
    for (let i = 0; i < dryMono.length; i++) {
      const a = Math.abs(dryMono[i]);
      if (a > dryPeak) dryPeak = a;
      drySumSq += dryMono[i] * dryMono[i];
    }
    const dryRmsDb = linearToDb(Math.sqrt(drySumSq / Math.max(1, dryMono.length)));
    dryCrestDb = round1(Math.max(0, linearToDb(dryPeak) - dryRmsDb));

    estimatedCompRatio = round2(clamp(dryDr / Math.max(1, wetDr), 1.0, 12.0));
    estimatedThresholdDb = round1(clamp(dryP20 + dryDr * 0.35, -36, -4));
    estimatedMakeupDb = round1(clamp(wetRmsDb - dryRmsDb, -6, 12));
  } else {
    const refCurve = ROLE_REFERENCE_TILT_DB[role];
    const wetMean = wetBandDbfs.slice(1, 7).reduce((a, b) => a + b, 0) / 6;
    const refMean = refCurve.slice(1, 7).reduce((a, b) => a + b, 0) / 6;
    bandDeltaDb = wetBandDbfs.map((w, idx) => round1(clamp((refCurve[idx] - refMean) - (w - wetMean), -9, 9)));

    const targetCrest = role === 'drums' ? 12 : role === 'bass' ? 9 : 10;
    if (wetCrestDb > targetCrest + 2) {
      estimatedCompRatio = round2(clamp(1.5 + (wetCrestDb - targetCrest) * 0.25, 1.5, 6.0));
      estimatedThresholdDb = round1(clamp(wetRmsDb + 3, -30, -8));
      estimatedMakeupDb = round1(clamp((wetCrestDb - targetCrest) * 0.35, 0, 6));
    }
  }

  // Fit HPF + parametric EQ bands from spectral transfer delta
  const estimatedHpfHz =
    bandDeltaDb[0] <= -7.5 ? (bandDeltaDb[1] <= -6 ? 110 : 65) : null;
  const eqBands: EqBand[] = [];
  if (estimatedHpfHz !== null) {
    eqBands.push({ freqHz: estimatedHpfHz, gainDb: 0, q: 0.71, type: 'hpf' });
  }
  for (let i = 1; i < OCTAVE_CENTERS_HZ.length; i++) {
    const delta = bandDeltaDb[i];
    if (Math.abs(delta) < 1.5) continue;
    const type: EqBand['type'] =
      i === 1 ? 'lowshelf' : i === OCTAVE_CENTERS_HZ.length - 1 ? 'highshelf' : 'bell';
    eqBands.push({
      freqHz: OCTAVE_CENTERS_HZ[i],
      gainDb: round1(clamp(delta, -10, 10)),
      q: type === 'bell' ? 1.4 : 0.71,
      type,
    });
  }

  // Stereo width, spatial decay, and harmonic saturation signatures
  const { correlation: estimatedCorrelation, width: estimatedWidth } = measureStereoStats(wetPcm);
  const { rt60Sec: estimatedRt60Sec, wet: estimatedReverbWet } = estimateRt60AndReverbWet(wetMono, wetPcm.sampleRate);
  const highHarmonicAvg = (wetBandDbfs[5] + wetBandDbfs[6] + wetBandDbfs[7]) / 3;
  const midFundamentalAvg = (wetBandDbfs[2] + wetBandDbfs[3]) / 2;
  const harmonicTiltDb = round1(highHarmonicAvg - midFundamentalAvg);
  const crestDrop = dryCrestDb !== undefined ? Math.max(0, dryCrestDb - wetCrestDb) : Math.max(0, 11 - wetCrestDb);
  const estimatedSaturationDrive = round2(
    clamp((crestDrop / 10) * 0.6 + Math.max(0, harmonicTiltDb + 10) * 0.025, 0, 1),
  );

  // Assemble editable native rack + .wclap operations
  const rawOps: Operation[] = [];
  if (eqBands.length > 0) {
    rawOps.push({
      op: 'set_device_param',
      trackId,
      device: 'eq',
      bands: eqBands.slice(0, 6),
      summary: `${mode === 'paired' ? 'Matched' : 'Estimated'} parametric EQ transfer (${eqBands.length} bands)`,
    });
  }

  let compSpec: FxInversionResult['estimatedParams']['comp'] = null;
  if (estimatedCompRatio >= 1.35) {
    compSpec = {
      thresholdDb: estimatedThresholdDb,
      ratio: estimatedCompRatio,
      attackMs: role === 'drums' ? 15 : 8,
      releaseMs: role === 'bass' ? 90 : 120,
      makeupDb: Math.max(0, estimatedMakeupDb),
    };
    rawOps.push({
      op: 'add_device',
      trackId,
      device: 'comp',
      params: compSpec,
      summary: `Inverted dynamics (${estimatedCompRatio}:1 @ ${estimatedThresholdDb} dB)`,
    });
  }

  let clipperSpec: FxInversionResult['estimatedParams']['clipper'] = null;
  if (wetCrestDb < 7.0 && wetPeakDb > -2.5) {
    clipperSpec = {
      driveDb: round1(clamp((7.5 - wetCrestDb) * 1.4, 1.0, 9.0)),
      ceilingDb: round1(clamp(wetPeakDb, -6.0, -0.3)),
      mix: 1.0,
    };
    rawOps.push({
      op: 'add_device',
      trackId,
      device: 'clipper',
      params: { ...clipperSpec, mode: 'knee' },
      summary: `Estimated peak clipper (+${clipperSpec.driveDb} dB drive, ${clipperSpec.ceilingDb} dB ceiling)`,
    });
  }

  let saturatorSpec: FxInversionResult['estimatedParams']['saturator'] = null;
  let exciterSpec: FxInversionResult['estimatedParams']['exciter'] = null;
  if (estimatedSaturationDrive >= 0.25) {
    if (harmonicTiltDb > -2 && (role === 'vocals' || role === 'synth')) {
      exciterSpec = {
        cutoffHz: 5500,
        drive: round2(clamp(estimatedSaturationDrive * 0.7, 0.15, 0.85)),
        airMix: round2(clamp(estimatedSaturationDrive * 0.55, 0.15, 0.75)),
        wet: 0.65,
      };
      rawOps.push({
        op: 'add_device',
        trackId,
        device: 'exciter',
        params: exciterSpec,
        summary: `Estimated harmonic exciter (drive ${exciterSpec.drive}, air ${exciterSpec.airMix})`,
      });
    } else {
      saturatorSpec = {
        drive: estimatedSaturationDrive,
        mix: round2(clamp(0.35 + estimatedSaturationDrive * 0.5, 0.35, 0.9)),
      };
      rawOps.push({
        op: 'add_device',
        trackId,
        device: 'saturator',
        params: saturatorSpec,
        summary: `Estimated harmonic saturation (drive ${saturatorSpec.drive})`,
      });
    }
  }

  let reverbSpec: FxInversionResult['estimatedParams']['reverb'] = null;
  if (estimatedReverbWet >= 0.12) {
    reverbSpec = { wet: estimatedReverbWet, decaySec: estimatedRt60Sec };
    rawOps.push({
      op: 'add_device',
      trackId,
      device: 'reverb',
      params: reverbSpec,
      summary: `Estimated spatial decay (${estimatedRt60Sec}s RT60, ${Math.round(estimatedReverbWet * 100)}% wet)`,
    });
  }

  if (Math.abs(estimatedWidth - 1.0) >= 0.2 && wetPcm.channels > 1) {
    rawOps.push({
      op: 'set_mixer',
      trackId,
      width: estimatedWidth,
      summary: `Matched stereo width (${Math.round(estimatedWidth * 100)}%, corr ${estimatedCorrelation})`,
    });
  }

  // Optional specialized .wclap plugin match derived dynamically from shelf.json
  const wclapPlugins: Array<{ pluginId: string; params: Record<string, number> }> = [];
  if (role === 'guitar' && estimatedSaturationDrive >= 0.45 && listWclapPlugins().length > 0) {
    const ampOp = makeWclapOpIfAvailable(
      trackId,
      'amp',
      { Input: round1(clamp(estimatedSaturationDrive * 10, 0, 12)), Model: 1 },
      'Matched neural guitar amp harmonic profile',
    );
    if (ampOp && ampOp.op === 'set_wclap_device') {
      rawOps.push(ampOp);
      wclapPlugins.push({ pluginId: ampOp.pluginId, params: ampOp.params ?? {} });
    }
  } else if (role === 'drums' && wetCrestDb >= 13 && listWclapPlugins().length > 0) {
    const mtransOp = makeWclapOpIfAvailable(
      trackId,
      'mtrans',
      { 'Low Attack': 0.25, 'Mid Attack': 0.2, Mix: 0.75 },
      'Matched multiband drum transient punch',
    );
    if (mtransOp && mtransOp.op === 'set_wclap_device') {
      rawOps.push(mtransOp);
      wclapPlugins.push({ pluginId: mtransOp.pluginId, params: mtransOp.params ?? {} });
    }
  }

  const tracks = trackId === 'master' ? [] : [{ id: trackId, name: trackId, role }];
  const validated = validateStagedOperations(rawOps.slice(0, 8), tracks);

  return {
    mode,
    trackId,
    role,
    analysis: {
      wetBandDbfs,
      ...(dryBandDbfs ? { dryBandDbfs } : {}),
      bandDeltaDb,
      wetCrestDb,
      ...(dryCrestDb !== undefined ? { dryCrestDb } : {}),
      estimatedCompRatio,
      estimatedThresholdDb,
      estimatedMakeupDb,
      estimatedHpfHz,
      estimatedWidth,
      estimatedCorrelation,
      estimatedRt60Sec,
      estimatedReverbWet,
      estimatedSaturationDrive,
      harmonicTiltDb,
    },
    estimatedParams: {
      eqBands: eqBands.slice(0, 6),
      hpfHz: estimatedHpfHz,
      comp: compSpec,
      clipper: clipperSpec,
      saturator: saturatorSpec,
      exciter: exciterSpec,
      reverb: reverbSpec,
      width: estimatedWidth,
      wclapPlugins,
    },
    operations: validated.valid ? validated.operations : [],
  };
}
