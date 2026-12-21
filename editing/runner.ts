import { parentPort } from 'node:worker_threads';
import { extractAcousticFeatures } from '../agents/vibe/dsp.js';
import { prepareVocalStemWavForElevenLabs } from '../scribe/client.js';
import {
  encodeMono16Wave,
  extractPeaks,
  extractWavBipolarPeaks,
  readSample,
  readWave,
} from './audio.js';
import {
  decodePcm,
  encodeFlacFromPcmInline,
  encodeMp3FromPcm,
  encodeWaveFromPcm,
  resamplePcm,
  sliceAndFadePcm,
  tilePcmToDuration,
} from './codec.js';
import { alignVocalEnvelope, estimateCoherentBeatGrid } from './envelope.js';
import type { Task } from './pool.js';

interface Request {
  id: number;
  task: Task;
  payload: any;
}

function toBuffer(input: Uint8Array | ArrayBuffer | Buffer): Buffer {
  if (Buffer.isBuffer(input)) return input;
  if (input instanceof ArrayBuffer) return Buffer.from(input);
  return Buffer.from(input.buffer, input.byteOffset, input.byteLength);
}

function toFloat32(input: Float32Array | ArrayBuffer | Uint8Array): Float32Array {
  if (input instanceof Float32Array) return input;
  if (input instanceof ArrayBuffer) return new Float32Array(input);
  const aligned = new Uint8Array(input.byteLength);
  aligned.set(input);
  return new Float32Array(aligned.buffer);
}

/**
 * Pure zero-I/O 22,050 Hz mono 16-bit PCM downsampler for analysis payloads.
 * Kept local to the worker so DSP threads never import database/Valkey/dotenv modules.
 */
function compactWaveLocal(audioBuffer: Buffer): Buffer {
  if (
    audioBuffer.length < 44 ||
    audioBuffer.toString('ascii', 0, 4) !== 'RIFF' ||
    audioBuffer.toString('ascii', 8, 12) !== 'WAVE'
  ) {
    return audioBuffer;
  }
  try {
    const w = readWave(audioBuffer);
    const targetRate = Math.min(w.rate, 22050);
    if (w.channels === 1 && w.bits === 16 && w.format === 1 && w.rate <= targetRate) {
      return audioBuffer;
    }
    const outFrames = Math.max(1, Math.round((w.frames * targetRate) / w.rate));
    const pcm = Buffer.alloc(outFrames * 2);
    const fastPcm16 = w.format === 1 && w.bits === 16;
    const invInt16 = 1 / 32768;
    const readMono = (frame: number): number => {
      const f = frame < 0 ? 0 : frame >= w.frames ? w.frames - 1 : frame;
      if (fastPcm16) {
        const base = f * w.frameBytes;
        if (w.channels === 1) return w.samples.readInt16LE(base) * invInt16;
        if (w.channels === 2) {
          return (w.samples.readInt16LE(base) + w.samples.readInt16LE(base + 2)) * 0.5 * invInt16;
        }
      }
      let sum = 0;
      for (let ch = 0; ch < w.channels; ch++) {
        sum += readSample(w, f, ch);
      }
      return sum / w.channels;
    };
    const ratio = w.rate / targetRate;
    const halfTaps = 8;
    const taps = halfTaps * 2 + 1;
    const phases = 64;
    const fc = Math.min(0.45, 0.45 / ratio);
    const kernel = new Float64Array(phases * taps);
    for (let p = 0; p < phases; p++) {
      const frac = p / (phases - 1);
      let sum = 0;
      const base = p * taps;
      for (let k = -halfTaps; k <= halfTaps; k++) {
        const d = k - frac;
        const u = (k + halfTaps - frac) / (taps - 1);
        const win =
          u >= 0 && u <= 1
            ? 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u)
            : 0;
        const x = 2 * fc * d;
        const sinc = Math.abs(x) < 1e-8 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
        const weight = sinc * win;
        kernel[base + k + halfTaps] = weight;
        sum += weight;
      }
      if (sum !== 0) {
        for (let idx = 0; idx < taps; idx++) kernel[base + idx] /= sum;
      }
    }
    for (let i = 0; i < outFrames; i++) {
      const pos = i * ratio;
      const f0 = Math.floor(pos);
      const frac = pos - f0;
      const phaseBase = Math.round(frac * (phases - 1)) * taps;
      let s = 0;
      for (let k = -halfTaps; k <= halfTaps; k++) {
        s += readMono(f0 + k) * kernel[phaseBase + k + halfTaps];
      }
      const clamped = s < -1 ? -1 : s > 1 ? 1 : s;
      pcm.writeInt16LE(Math.round(clamped * 32767), i * 2);
    }
    return encodeMono16Wave(pcm, targetRate);
  } catch (err) {
    console.warn('[DspRunner] compactWave fallback to original buffer:', err instanceof Error ? err.message : err);
    return audioBuffer;
  }
}

function collectTransferList(value: unknown): ArrayBuffer[] {
  if (value instanceof Uint8Array) {
    if (value.byteOffset === 0 && value.byteLength === value.buffer.byteLength && value.buffer instanceof ArrayBuffer) {
      return [value.buffer];
    }
    return [];
  }
  if (value && typeof value === 'object' && 'buffer' in value) {
    const inner = (value as { buffer?: unknown }).buffer;
    if (
      inner instanceof Uint8Array &&
      inner.byteOffset === 0 &&
      inner.byteLength === inner.buffer.byteLength &&
      inner.buffer instanceof ArrayBuffer
    ) {
      return [inner.buffer];
    }
  }
  if (value && typeof value === 'object' && 'alignedWav' in value) {
    const inner = (value as { alignedWav?: unknown }).alignedWav;
    if (
      inner instanceof Uint8Array &&
      inner.byteOffset === 0 &&
      inner.byteLength === inner.buffer.byteLength &&
      inner.buffer instanceof ArrayBuffer
    ) {
      return [inner.buffer];
    }
  }
  if (value && typeof value === 'object' && 'frameProbs' in value) {
    const inner = (value as { frameProbs?: unknown }).frameProbs;
    if (
      inner instanceof Float32Array &&
      inner.byteOffset === 0 &&
      inner.byteLength === inner.buffer.byteLength &&
      inner.buffer instanceof ArrayBuffer
    ) {
      return [inner.buffer];
    }
  }
  return [];
}

async function executeTask(task: Task, payload: any): Promise<unknown> {
  if (task === 'transcribe') {
    const { transcribeAudioBuffer } = await import('./transcribe.js');
    return transcribeAudioBuffer(toBuffer(payload.wav), payload.options);
  }
  if (task === 'polyphony') {
    const { analyzeVocalPolyphonyInline } = await import('./transcribe.js');
    return analyzeVocalPolyphonyInline(toBuffer(payload.wav), payload.spans, payload.options);
  }
  if (task === 'polyphonyGrid') {
    const { computeVocalPolyphonyGridInline } = await import('./transcribe.js');
    return computeVocalPolyphonyGridInline(toBuffer(payload.wav), payload.spans, payload.options);
  }
  if (task === 'acoustic') {
    return extractAcousticFeatures(toBuffer(payload.wav), payload.mimeType);
  }
  if (task === 'downsample') {
    return prepareVocalStemWavForElevenLabs(toBuffer(payload.wav));
  }
  if (task === 'compactWave') {
    return compactWaveLocal(toBuffer(payload.wav));
  }
  if (task === 'mp3') {
    const buf = toBuffer(payload.audio);
    let pcm = await decodePcm(buf);
    if (payload.slice) {
      const { startSec, durationSec, totalSec } = payload.slice;
      pcm = sliceAndFadePcm(pcm, startSec, durationSec, totalSec);
    }
    if (typeof payload.tileSec === 'number' && payload.tileSec > 0) {
      pcm = tilePcmToDuration(pcm, payload.tileSec);
    }
    const id3 = payload.id3
      ? {
          ...payload.id3,
          ...(payload.id3.coverJpeg ? { coverJpeg: toBuffer(payload.id3.coverJpeg) } : {}),
        }
      : undefined;
    return encodeMp3FromPcm(pcm, {
      sampleRate: payload.sampleRate,
      kbps: payload.kbps,
      ...(id3 ? { id3 } : {}),
    });
  }
  if (task === 'mp3Pcm') {
    const id3 = payload.id3
      ? {
          ...payload.id3,
          ...(payload.id3.coverJpeg ? { coverJpeg: toBuffer(payload.id3.coverJpeg) } : {}),
        }
      : undefined;
    return encodeMp3FromPcm(
      {
        left: toFloat32(payload.left),
        right: toFloat32(payload.right),
        channels: payload.channels,
        sampleRate: payload.sampleRate,
      },
      {
        sampleRate: payload.targetRate,
        kbps: payload.kbps,
        ...(id3 ? { id3 } : {}),
      },
    );
  }
  if (task === 'flac') {
    const pcm = await decodePcm(toBuffer(payload.audio));
    const bitDepth: 16 | 24 = payload.bitDepth === 24 ? 24 : 16;
    return encodeFlacFromPcmInline(pcm, bitDepth);
  }
  if (task === 'decodeWave') {
    const pcm = await decodePcm(toBuffer(payload.audio));
    return encodeWaveFromPcm(pcm, payload.target);
  }
  if (task === 'resample') {
    const pcm = await decodePcm(toBuffer(payload.audio));
    const resampled = resamplePcm(pcm, payload.toRate);
    return encodeWaveFromPcm(resampled, payload.target);
  }
  if (task === 'peaks') {
    const buf = toBuffer(payload.audio);
    const numBins = typeof payload.numBins === 'number' ? payload.numBins : 512;
    if (buf.length >= 44 && buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WAVE') {
      return extractWavBipolarPeaks(buf, numBins);
    }
    return extractPeaks(buf, numBins);
  }
  if (task === 'c2pa') {
    const { signAudioProvenance } = await import('../generation/provenance.js');
    const materials = payload.materials
      ? {
          certChainPem: toBuffer(payload.materials.certChainPem),
          privateKeyPem: toBuffer(payload.materials.privateKeyPem),
          rootCertPem: toBuffer(payload.materials.rootCertPem),
          tsaUrl: payload.materials.tsaUrl,
        }
      : payload.materials === null
        ? null
        : undefined;
    const signed = await signAudioProvenance(
      toBuffer(payload.audio),
      payload.mimeType,
      payload.meta,
      materials,
    );
    return {
      buffer: signed.buffer,
      signed: signed.signed,
      ...(signed.manifestBytes !== undefined ? { manifestBytes: signed.manifestBytes } : {}),
    };
  }
  if (task === 'alignLag') {
    return alignVocalEnvelope(toBuffer(payload.referenceWav), toBuffer(payload.targetWav), payload.options);
  }
  if (task === 'alignGrid') {
    return estimateCoherentBeatGrid(toBuffer(payload.wav), payload.options);
  }
  throw new Error(`Unsupported audio processing task: ${String(task)}`);
}

if (parentPort) {
  let chain: Promise<void> = Promise.resolve();
  parentPort.on('message', (msg: Request) => {
    chain = chain
      .then(async () => {
        try {
          const result = await executeTask(msg.task, msg.payload);
          const transfer = collectTransferList(result);
          parentPort?.postMessage({ id: msg.id, ok: true, result }, transfer);
        } catch (err: any) {
          parentPort?.postMessage({
            id: msg.id,
            ok: false,
            error: err?.message || String(err),
          });
        }
      })
      .catch((fatal) => {
        console.error('[DspRunner] Unhandled worker message error:', fatal);
      });
  });
}
