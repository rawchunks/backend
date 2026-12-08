import { decodeWave, readSample, readWave, type Wave } from '../../editing/audio.js';
import { ROOT_NOTES } from '../../options/catalog.js';

export interface Acoustic {
  durationSec: number;
  bpm: number;
  keyScale: string;
  keyConfidence: number;
  pitchRangeSemitones: number;
  contour: 'arch' | 'ascending' | 'descending' | 'steady' | 'undulating';
  onsetRatePerSec: number;
  energyLevel: 'quiet' | 'moderate' | 'loud';
  energyTrend: 'building' | 'steady' | 'fading';
}

// Krumhansl-Kessler key profiles (C, C#, D, D#, E, F, F#, G, G#, A, A#, B)
const MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

const MIN_BPM = 30;
const MAX_BPM = 300;
const SILENCE_PEAK_THRESHOLD = 0.005;
const SILENCE_RMS_THRESHOLD = 0.002;

async function loadWave(buffer: Buffer): Promise<Wave | null> {
  if (!buffer || buffer.length < 32) return null;
  try {
    return readWave(buffer);
  } catch {
    try {
      const decoded = await decodeWave(buffer);
      return readWave(decoded);
    } catch {
      return null;
    }
  }
}

function extractMonoSamples(wave: Wave): { samples: Float32Array; sampleRate: number; durationSec: number } | null {
  if (wave.frames <= 0 || wave.channels <= 0 || wave.rate <= 0) return null;
  const durationSec = Number((wave.frames / wave.rate).toFixed(2));
  if (!Number.isFinite(durationSec) || durationSec < 0.25) return null;

  const decimate = wave.rate > 22050 ? Math.max(1, Math.round(wave.rate / 16000)) : 1;
  const outFrames = Math.floor(wave.frames / decimate);
  if (outFrames < 400) return null;

  const samples = new Float32Array(outFrames);
  const invChannels = 1 / wave.channels;
  const invDecimate = 1 / decimate;

  for (let outIdx = 0; outIdx < outFrames; outIdx++) {
    let blockSum = 0;
    const base = outIdx * decimate;
    for (let k = 0; k < decimate; k++) {
      let monoSum = 0;
      for (let ch = 0; ch < wave.channels; ch++) {
        monoSum += readSample(wave, base + k, ch);
      }
      blockSum += monoSum * invChannels;
    }
    const value = blockSum * invDecimate;
    samples[outIdx] = value < -1 ? -1 : value > 1 ? 1 : value;
  }

  return { samples, sampleRate: Math.max(8000, wave.rate / decimate), durationSec };
}

function estimateFramePitchYin(frame: Float32Array, sampleRate: number): { f0: number; clarity: number } {
  const minTau = Math.max(2, Math.floor(sampleRate / 700));
  const maxTau = Math.min(Math.floor(frame.length / 2), Math.floor(sampleRate / 75));
  if (maxTau <= minTau) return { f0: 0, clarity: 0 };

  const windowSize = maxTau;
  const cmnd = new Float32Array(maxTau + 1);
  cmnd[0] = 1;

  let runningSum = 0;
  for (let tau = 1; tau <= maxTau; tau++) {
    let sum = 0;
    for (let i = 0; i < windowSize; i++) {
      const delta = frame[i] - frame[i + tau];
      sum += delta * delta;
    }
    runningSum += sum;
    cmnd[tau] = runningSum > 0 ? (sum * tau) / runningSum : 1;
  }

  const threshold = 0.22;
  let bestTau = -1;
  for (let tau = minTau; tau <= maxTau; tau++) {
    if (cmnd[tau] < threshold) {
      while (tau + 1 <= maxTau && cmnd[tau + 1] < cmnd[tau]) {
        tau++;
      }
      bestTau = tau;
      break;
    }
  }

  if (bestTau < 0) {
    let minVal = Infinity;
    for (let tau = minTau; tau <= maxTau; tau++) {
      if (cmnd[tau] < minVal) {
        minVal = cmnd[tau];
        bestTau = tau;
      }
    }
    if (minVal > 0.42) return { f0: 0, clarity: 0 };
  }

  let refinedTau = bestTau;
  if (bestTau > minTau && bestTau < maxTau) {
    const s0 = cmnd[bestTau - 1];
    const s1 = cmnd[bestTau];
    const s2 = cmnd[bestTau + 1];
    const denom = 2 * (2 * s1 - s2 - s0);
    if (Math.abs(denom) > 1e-6) {
      refinedTau = bestTau + (s2 - s0) / denom;
    }
  }

  const clarity = Math.max(0, Math.min(1, 1 - cmnd[bestTau]));
  return { f0: sampleRate / refinedTau, clarity };
}

function correlateChroma(chroma: number[], profile: number[], shift: number): number {
  let meanX = 0;
  let meanY = 0;
  for (let i = 0; i < 12; i++) {
    meanX += chroma[i];
    meanY += profile[i];
  }
  meanX /= 12;
  meanY /= 12;

  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < 12; i++) {
    const x = chroma[(i + shift) % 12] - meanX;
    const y = profile[i] - meanY;
    num += x * y;
    denX += x * x;
    denY += y * y;
  }
  const denom = Math.sqrt(denX * denY);
  return denom > 1e-9 ? num / denom : 0;
}

/**
 * Extracts structured mathematical acoustic features (duration, BPM, key/scale + correlation confidence,
 * pitch range, melodic contour, onset density, energy level & trend) from WAV or container audio.
 * Returns null if the buffer is unreadable, too short, or silent.
 */
export async function extractAcousticFeatures(
  buffer: Buffer,
  _mimeType?: string,
): Promise<Acoustic | null> {
  const wave = await loadWave(buffer);
  if (!wave) return null;

  const mono = extractMonoSamples(wave);
  if (!mono) return null;

  const { samples, sampleRate, durationSec } = mono;

  let peakAbs = 0;
  let totalSq = 0;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    const a = Math.abs(s);
    if (a > peakAbs) peakAbs = a;
    totalSq += s * s;
  }
  const overallRms = Math.sqrt(totalSq / samples.length);
  if (peakAbs < SILENCE_PEAK_THRESHOLD || overallRms < SILENCE_RMS_THRESHOLD) {
    return null;
  }

  const normGain = 0.85 / peakAbs;
  const frameSize = Math.max(128, Math.floor(sampleRate * 0.032));
  const hopSize = Math.max(64, Math.floor(sampleRate * 0.016));
  const numFrames = Math.floor((samples.length - frameSize) / hopSize);
  if (numFrames < 4) return null;

  const rmsEnv = new Float32Array(numFrames);
  const chroma = new Array<number>(12).fill(0);
  const voicedMidiNotes: { frameIdx: number; midi: number; weight: number }[] = [];
  const frameBuf = new Float32Array(frameSize);

  for (let f = 0; f < numFrames; f++) {
    const start = f * hopSize;
    let sumSq = 0;
    for (let i = 0; i < frameSize; i++) {
      const s = samples[start + i] * normGain;
      frameBuf[i] = s;
      sumSq += s * s;
    }

    const rms = Math.sqrt(sumSq / frameSize);
    rmsEnv[f] = rms;

    if (rms > 0.045 && f % 2 === 0) {
      const { f0, clarity } = estimateFramePitchYin(frameBuf, sampleRate);
      if (f0 >= 75 && f0 <= 700 && clarity >= 0.58) {
        const midi = 69 + 12 * Math.log2(f0 / 440);
        const pitchClass = ((Math.round(midi) % 12) + 12) % 12;
        const weight = rms * clarity;
        chroma[pitchClass] += weight;
        voicedMidiNotes.push({ frameIdx: f, midi, weight });
      }
    }
  }

  const onsetEnv = new Float32Array(numFrames);
  for (let f = 1; f < numFrames; f++) {
    const diff = rmsEnv[f] - rmsEnv[f - 1];
    onsetEnv[f] = diff > 0 ? diff : 0;
  }

  const smoothOnset = new Float32Array(numFrames);
  let maxOnset = 0;
  for (let f = 1; f < numFrames - 1; f++) {
    const v = (onsetEnv[f - 1] + onsetEnv[f] * 2 + onsetEnv[f + 1]) / 4;
    smoothOnset[f] = v;
    if (v > maxOnset) maxOnset = v;
  }

  const fps = sampleRate / hopSize;
  const minPeakGapFrames = Math.max(2, Math.floor(0.11 * fps));
  const onsetFrames: number[] = [];
  const peakThreshold = Math.max(0.015, maxOnset * 0.26);
  let lastPeakFrame = -minPeakGapFrames;

  for (let f = 1; f < numFrames - 1; f++) {
    if (
      smoothOnset[f] >= peakThreshold &&
      smoothOnset[f] >= smoothOnset[f - 1] &&
      smoothOnset[f] >= smoothOnset[f + 1] &&
      f - lastPeakFrame >= minPeakGapFrames
    ) {
      onsetFrames.push(f);
      lastPeakFrame = f;
    }
  }

  const onsetRatePerSec = Number((onsetFrames.length / durationSec).toFixed(2));
  const minLag = Math.max(2, Math.floor((fps * 60) / 180));
  const maxLag = Math.min(numFrames - 2, Math.ceil((fps * 60) / 60));

  let bestBpm = 0;
  let bestScore = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let ac = 0;
    for (let f = 0; f + lag < numFrames; f++) {
      ac += smoothOnset[f] * smoothOnset[f + lag];
    }
    const candidateBpm = (fps * 60) / lag;
    const logDist = Math.log2(candidateBpm / 112);
    const perceptualWeight = Math.exp(-0.5 * (logDist / 0.65) * (logDist / 0.65));
    const score = ac * perceptualWeight;
    if (score > bestScore) {
      bestScore = score;
      bestBpm = Math.round(candidateBpm);
    }
  }
  const bpm = bestScore > 0 ? Math.max(MIN_BPM, Math.min(MAX_BPM, bestBpm)) : 0;

  let keyScale = '';
  let keyConfidence = 0;
  const totalChromaWeight = chroma.reduce((a, b) => a + b, 0);

  if (totalChromaWeight > 1e-4) {
    let bestKeyRoot = '';
    let bestScaleMode: 'major' | 'minor' = 'minor';
    let maxCorr = -Infinity;

    for (let rootIdx = 0; rootIdx < 12; rootIdx++) {
      const majCorr = correlateChroma(chroma, MAJOR_PROFILE, rootIdx);
      if (majCorr > maxCorr) {
        maxCorr = majCorr;
        bestKeyRoot = ROOT_NOTES[rootIdx];
        bestScaleMode = 'major';
      }
      const minCorr = correlateChroma(chroma, MINOR_PROFILE, rootIdx);
      if (minCorr > maxCorr) {
        maxCorr = minCorr;
        bestKeyRoot = ROOT_NOTES[rootIdx];
        bestScaleMode = 'minor';
      }
    }

    if (Number.isFinite(maxCorr) && maxCorr > 0 && bestKeyRoot) {
      keyConfidence = Number(Math.max(0, Math.min(1, maxCorr)).toFixed(3));
      keyScale = `${bestKeyRoot} ${bestScaleMode}`;
    }
  }

  let pitchRangeSemitones = 0;
  let contour: Acoustic['contour'] = 'steady';

  if (voicedMidiNotes.length >= 2) {
    const sortedMidis = voicedMidiNotes.map((n) => n.midi).sort((a, b) => a - b);
    const p10 = sortedMidis[Math.floor(sortedMidis.length * 0.1)];
    const p90 = sortedMidis[Math.floor(sortedMidis.length * 0.9)];
    pitchRangeSemitones = Math.max(0, Math.round(p90 - p10));
  }

  if (voicedMidiNotes.length >= 3) {
    const third = Math.max(1, Math.floor(voicedMidiNotes.length / 3));
    const startMidi = voicedMidiNotes.slice(0, third).reduce((a, b) => a + b.midi, 0) / third;
    const midSlice = voicedMidiNotes.slice(third, third * 2);
    const midMidi = midSlice.reduce((a, b) => a + b.midi, 0) / Math.max(1, midSlice.length);
    const endMidi = voicedMidiNotes.slice(-third).reduce((a, b) => a + b.midi, 0) / third;

    const deltaStartMid = midMidi - startMidi;
    const deltaMidEnd = endMidi - midMidi;
    const deltaTotal = endMidi - startMidi;

    if (deltaStartMid > 1.2 && deltaMidEnd < -1.2) {
      contour = 'arch';
    } else if (deltaStartMid < -1.2 && deltaMidEnd > 1.2) {
      contour = 'undulating';
    } else if (deltaTotal > 1.5) {
      contour = 'ascending';
    } else if (deltaTotal < -1.5) {
      contour = 'descending';
    } else if (pitchRangeSemitones > 3) {
      contour = 'undulating';
    } else {
      contour = 'steady';
    }
  }

  let rawRmsSum = 0;
  for (let f = 0; f < numFrames; f++) {
    rawRmsSum += rmsEnv[f] / normGain;
  }
  const avgRawRms = rawRmsSum / numFrames;

  const energyLevel: Acoustic['energyLevel'] =
    avgRawRms < 0.045 ? 'quiet' : avgRawRms > 0.14 ? 'loud' : 'moderate';

  const halfFrames = Math.max(1, Math.floor(numFrames / 2));
  let firstHalfRms = 0;
  let secondHalfRms = 0;
  for (let f = 0; f < halfFrames; f++) firstHalfRms += rmsEnv[f];
  for (let f = halfFrames; f < numFrames; f++) secondHalfRms += rmsEnv[f];
  firstHalfRms /= halfFrames;
  secondHalfRms /= Math.max(1, numFrames - halfFrames);

  const energyTrend: Acoustic['energyTrend'] =
    secondHalfRms > firstHalfRms * 1.22
      ? 'building'
      : secondHalfRms < firstHalfRms * 0.78
        ? 'fading'
        : 'steady';

  return {
    durationSec,
    bpm,
    keyScale,
    keyConfidence,
    pitchRangeSemitones,
    contour,
    onsetRatePerSec,
    energyLevel,
    energyTrend,
  };
}
