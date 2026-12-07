import { readSample, readWave } from '../../editing/audio.js';
import { ROOT_NOTES, normalizeBpm, normalizeKeyScale } from './parameters.js';

export interface Features {
  durationSec: number;
  bpm: number;
  keyScale: string;
  scaleMode: 'major' | 'minor';
  meanPitchHz: number;
  pitchRangeSemitones: number;
  contour: string;
  groove: string;
  onsetRatePerSec: number;
  energyLevel: 'soft' | 'moderate' | 'high';
  energyTrend: 'steady' | 'building' | 'fading';
  vocalTone: string;
  mood: string;
}

// Krumhansl-Kessler key profiles (C, C#, D, D#, E, F, F#, G, G#, A, A#, B)
const MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

function parseWavBuffer(buffer: Buffer): { samples: Float32Array; sampleRate: number } | null {
  let wave;
  try {
    wave = readWave(buffer);
  } catch {
    return null;
  }
  if (wave.frames <= 0) return null;

  const samples = new Float32Array(wave.frames);
  for (let i = 0; i < wave.frames; i++) {
    let monoSum = 0;
    for (let ch = 0; ch < wave.channels; ch++) {
      monoSum += readSample(wave, i, ch);
    }
    samples[i] = Math.max(-1, Math.min(1, monoSum / wave.channels));
  }
  return { samples, sampleRate: Math.max(8000, wave.rate) };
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
 * Extracts musical & paralinguistic features (BPM, Key/Scale, Melodic Contour, Groove, Energy, Vocal Timbre, Mood)
 * from a WAV buffer in <15ms with zero external binary dependencies.
 */
export function extractAudioFeaturesFromWav(buffer: Buffer): Features {
  const parsed = parseWavBuffer(buffer);
  if (!parsed || parsed.samples.length < 400) {
    return {
      durationSec: 4,
      bpm: 115,
      keyScale: 'A minor',
      scaleMode: 'minor',
      meanPitchHz: 220,
      pitchRangeSemitones: 5,
      contour: 'flowing melodic motif',
      groove: 'steady rhythmic pulse',
      onsetRatePerSec: 1.8,
      energyLevel: 'moderate',
      energyTrend: 'steady',
      vocalTone: 'natural, expressive vocal delivery',
      mood: 'reflective, emotional and atmospheric',
    };
  }

  const { samples, sampleRate } = parsed;
  const durationSec = Math.max(0.5, Number((samples.length / sampleRate).toFixed(2)));

  let peakAbs = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peakAbs) peakAbs = a;
  }
  const normGain = peakAbs > 0.01 ? 0.85 / peakAbs : 1;

  const frameSize = Math.floor(sampleRate * 0.032);
  const hopSize = Math.floor(sampleRate * 0.016);
  const numFrames = Math.max(1, Math.floor((samples.length - frameSize) / hopSize));

  const rmsEnv = new Float32Array(numFrames);
  const zcrEnv = new Float32Array(numFrames);
  const hfRatioEnv = new Float32Array(numFrames);
  const chroma = new Array(12).fill(0);
  const voicedMidiNotes: { frameIdx: number; midi: number; hz: number; weight: number }[] = [];
  const frameBuf = new Float32Array(frameSize);

  for (let f = 0; f < numFrames; f++) {
    const start = f * hopSize;
    let sumSq = 0;
    let diffSq = 0;
    let zeroCrossings = 0;

    for (let i = 0; i < frameSize; i++) {
      const s = samples[start + i] * normGain;
      frameBuf[i] = s;
      sumSq += s * s;
      if (i > 0) {
        const prev = frameBuf[i - 1];
        const d = s - prev;
        diffSq += d * d;
        if ((s >= 0 && prev < 0) || (s < 0 && prev >= 0)) {
          zeroCrossings++;
        }
      }
    }

    const rms = Math.sqrt(sumSq / frameSize);
    rmsEnv[f] = rms;
    zcrEnv[f] = zeroCrossings / frameSize;
    hfRatioEnv[f] = sumSq > 1e-7 ? Math.sqrt(diffSq / Math.max(1e-7, sumSq)) : 0;

    if (rms > 0.045 && f % 2 === 0) {
      const { f0, clarity } = estimateFramePitchYin(frameBuf, sampleRate);
      if (f0 >= 75 && f0 <= 700 && clarity >= 0.58) {
        const midi = 69 + 12 * Math.log2(f0 / 440);
        const pitchClass = ((Math.round(midi) % 12) + 12) % 12;
        const weight = rms * clarity;
        chroma[pitchClass] += weight;
        voicedMidiNotes.push({ frameIdx: f, midi, hz: f0, weight });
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

  const minPeakGapFrames = Math.max(2, Math.floor(0.11 / 0.016));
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
  const fps = sampleRate / hopSize;
  const minLag = Math.max(2, Math.floor((fps * 60) / 180));
  const maxLag = Math.min(numFrames - 2, Math.ceil((fps * 60) / 60));
  let bestBpm = 110;
  let bestScore = -1;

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

  if (onsetRatePerSec < 1.1 && bestBpm > 108) {
    bestBpm = Math.round(bestBpm * 0.75);
  } else if (onsetRatePerSec > 3.2 && bestBpm < 105) {
    bestBpm = Math.round(bestBpm * 1.35);
  }
  const bpm = normalizeBpm(bestBpm) || 115;

  let ioiCv = 0.25;
  if (onsetFrames.length >= 3) {
    const iois: number[] = [];
    for (let i = 1; i < onsetFrames.length; i++) {
      iois.push((onsetFrames[i] - onsetFrames[i - 1]) / fps);
    }
    const meanIoi = iois.reduce((a, b) => a + b, 0) / iois.length;
    const variance = iois.reduce((a, b) => a + (b - meanIoi) ** 2, 0) / iois.length;
    ioiCv = meanIoi > 0 ? Math.sqrt(variance) / meanIoi : 0.25;
  }

  const groove =
    onsetRatePerSec < 1.1
      ? 'slow, spacious legato phrasing with sustained notes'
      : ioiCv > 0.38
        ? 'syncopated, bouncy rhythmic cadence with expressive swing'
        : onsetRatePerSec > 2.8
          ? 'fast, driving, punchy rhythmic pulse'
          : 'steady, locked-in rhythmic groove';

  let bestKeyRoot = 'A';
  let bestScaleMode: 'major' | 'minor' = 'minor';
  const totalChromaWeight = chroma.reduce((a, b) => a + b, 0);

  if (totalChromaWeight > 1e-4) {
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
  }
  const keyScale = normalizeKeyScale(`${bestKeyRoot} ${bestScaleMode}`) || 'A minor';

  let meanPitchHz = 220;
  let pitchRangeSemitones = 5;
  let contour = 'flowing melodic motif';

  if (voicedMidiNotes.length >= 3) {
    const sortedMidis = voicedMidiNotes.map((n) => n.midi).sort((a, b) => a - b);
    const p10 = sortedMidis[Math.floor(sortedMidis.length * 0.1)];
    const p90 = sortedMidis[Math.floor(sortedMidis.length * 0.9)];
    pitchRangeSemitones = Math.max(1, Math.round(p90 - p10));
    meanPitchHz = Math.round(
      voicedMidiNotes.reduce((acc, n) => acc + n.hz, 0) / voicedMidiNotes.length,
    );

    const third = Math.max(1, Math.floor(voicedMidiNotes.length / 3));
    const startMidi =
      voicedMidiNotes.slice(0, third).reduce((a, b) => a + b.midi, 0) / third;
    const midMidi =
      voicedMidiNotes.slice(third, third * 2).reduce((a, b) => a + b.midi, 0) /
      Math.max(1, voicedMidiNotes.slice(third, third * 2).length);
    const endMidi =
      voicedMidiNotes.slice(-third).reduce((a, b) => a + b.midi, 0) / third;

    const deltaStartMid = midMidi - startMidi;
    const deltaMidEnd = endMidi - midMidi;
    const deltaTotal = endMidi - startMidi;

    if (deltaStartMid > 1.2 && deltaMidEnd < -1.2) {
      contour = 'arch-shaped melodic motif (rising to a peak then resolving downward)';
    } else if (deltaStartMid < -1.2 && deltaMidEnd > 1.2) {
      contour = 'dipping wave motif (falling then lifting upward at the end)';
    } else if (deltaTotal > 1.5) {
      contour = 'ascending, uplifting melodic line building in pitch';
    } else if (deltaTotal < -1.5) {
      contour = 'descending, sighing melodic line resolving lower';
    } else {
      contour =
        pitchRangeSemitones <= 3
          ? 'hypnotic, chant-like motif centered on a tight pitch anchor'
          : 'rolling, balanced melodic hook';
    }
  }

  let rawRmsSum = 0;
  let voicedZcrSum = 0;
  let voicedHfSum = 0;
  let voicedCount = 0;

  for (let f = 0; f < numFrames; f++) {
    rawRmsSum += rmsEnv[f] / normGain;
    if (rmsEnv[f] > 0.05) {
      voicedZcrSum += zcrEnv[f];
      voicedHfSum += hfRatioEnv[f];
      voicedCount++;
    }
  }

  const avgRawRms = rawRmsSum / numFrames;
  const avgZcr = voicedCount > 0 ? voicedZcrSum / voicedCount : 0.06;
  const avgHf = voicedCount > 0 ? voicedHfSum / voicedCount : 0.35;

  const energyLevel: 'soft' | 'moderate' | 'high' =
    avgRawRms < 0.045 && onsetRatePerSec < 1.6
      ? 'soft'
      : avgRawRms > 0.14 || onsetRatePerSec > 2.6
        ? 'high'
        : 'moderate';

  const halfFrames = Math.max(1, Math.floor(numFrames / 2));
  let firstHalfRms = 0;
  let secondHalfRms = 0;
  for (let f = 0; f < halfFrames; f++) firstHalfRms += rmsEnv[f];
  for (let f = halfFrames; f < numFrames; f++) secondHalfRms += rmsEnv[f];
  firstHalfRms /= halfFrames;
  secondHalfRms /= Math.max(1, numFrames - halfFrames);

  const energyTrend: 'steady' | 'building' | 'fading' =
    secondHalfRms > firstHalfRms * 1.22
      ? 'building'
      : secondHalfRms < firstHalfRms * 0.78
        ? 'fading'
        : 'steady';

  const isBright = avgHf > 0.42 || meanPitchHz > 260;
  const isBreathy = avgZcr > 0.085 || energyLevel === 'soft';

  const vocalTone = [
    energyLevel === 'soft' ? 'soft, intimate' : energyLevel === 'high' ? 'energetic, projected' : 'warm, natural',
    isBreathy ? 'breathy' : 'focused',
    isBright ? 'bright-toned' : 'mellow, low-mid rich',
  ].join(', ');

  let mood = 'reflective, atmospheric and emotional';
  if (bestScaleMode === 'minor') {
    if (bpm < 100 || energyLevel === 'soft') {
      mood = 'melancholic, wistful, intimate and nocturnal';
    } else if (energyLevel === 'high' || bpm >= 122) {
      mood = 'dark, driving, urgent and hypnotic';
    } else {
      mood = 'moody, introspective, soulful and bittersweet';
    }
  } else if (bpm >= 116 || energyLevel === 'high') {
    mood = 'upbeat, cheerful, energetic and carefree';
  } else if (energyLevel === 'soft') {
    mood = 'tender, dreamy, warm and serene';
  } else {
    mood = 'uplifting, hopeful, warm and melodic';
  }

  return {
    durationSec,
    bpm,
    keyScale,
    scaleMode: bestScaleMode,
    meanPitchHz,
    pitchRangeSemitones,
    contour,
    groove,
    onsetRatePerSec,
    energyLevel,
    energyTrend,
    vocalTone,
    mood,
  };
}
