import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import decodeAiff from '@audio/decode-aiff';
import { stbVorbisGetFrameFloat, stbVorbisOpenMemory } from '@modplayjs/stb-vorbis';
import { encodeFlac, encodeMp3, type Mp3BitrateKbps } from '@rawchunks/dsp/encode';
import { parseBuffer } from 'music-metadata';
import { runDspTask, type Options as PoolOptions } from './pool.js';

const require = createRequire(import.meta.url);

export interface Pcm {
  left: Float32Array;
  right: Float32Array;
  channels: number;
  sampleRate: number;
}

export interface Target {
  format?: number;
  channels?: number;
  rate?: number;
  bits?: number;
}

export interface Tags {
  title?: string;
  artist?: string;
  album?: string;
  coverJpeg?: Buffer;
}

let cachedDspWasm: Buffer | null = null;
let cachedLibFlac: any = null;
let libFlacReadyPromise: Promise<any> | null = null;
let cachedMinimp3: { decodeSync: (input: Uint8Array) => { format: { sampleRate: number; channels: number; bitDepth: number } | null; pcm: Buffer } } | null = null;

function getDspWasm(): Buffer {
  if (!cachedDspWasm) {
    const wasmPath = require.resolve('@rawchunks/dsp/engine.wasm');
    cachedDspWasm = readFileSync(wasmPath);
  }
  return cachedDspWasm;
}

function getMinimp3() {
  if (!cachedMinimp3) {
    const mod = require('minimp3');
    cachedMinimp3 = mod.Decoder ?? mod;
  }
  return cachedMinimp3!;
}

async function getLibFlac(): Promise<any> {
  if (cachedLibFlac?.isReady?.()) return cachedLibFlac;
  if (!libFlacReadyPromise) {
    libFlacReadyPromise = new Promise((resolve) => {
      // Node 22+ exposes globalThis.fetch, which causes Emscripten's libflac.min.wasm.js
      // to call fetch('/abs/path/libflac.min.wasm.wasm') instead of fs.readFileSync.
      // Temporarily hiding globalThis.fetch during synchronous require() selects the
      // native Node fs WASM loader (~3.8x faster than asm.js libflac.js).
      const prevFetch = globalThis.fetch;
      let flac: any;
      try {
        (globalThis as Record<string, unknown>).fetch = undefined;
        flac = require('libflacjs/dist/libflac.min.wasm.js');
      } finally {
        globalThis.fetch = prevFetch;
      }
      cachedLibFlac = flac;
      if (flac.isReady()) {
        resolve(flac);
      } else {
        flac.on('ready', () => resolve(flac));
      }
    });
  }
  return libFlacReadyPromise;
}

function clampSample(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < -1 ? -1 : v > 1 ? 1 : v;
}

function isWavBuffer(data: Buffer): boolean {
  return data.length >= 44 && data.toString('ascii', 0, 4) === 'RIFF' && data.toString('ascii', 8, 12) === 'WAVE';
}

function isFlacBuffer(data: Buffer): boolean {
  return data.length >= 4 && data.toString('ascii', 0, 4) === 'fLaC';
}

function isOggBuffer(data: Buffer): boolean {
  return data.length >= 4 && data.toString('ascii', 0, 4) === 'OggS';
}

function isAiffBuffer(data: Buffer): boolean {
  if (data.length < 12 || data.toString('ascii', 0, 4) !== 'FORM') return false;
  const kind = data.toString('ascii', 8, 12);
  return kind === 'AIFF' || kind === 'AIFC';
}

function isMp3Buffer(data: Buffer): boolean {
  if (data.length >= 3 && data.toString('ascii', 0, 3) === 'ID3') return true;
  for (let i = 0; i < Math.min(data.length - 1, 4096); i++) {
    if (data[i] === 0xff && (data[i + 1] & 0xe0) === 0xe0 && (data[i + 1] & 0x06) !== 0) {
      return true;
    }
  }
  return false;
}

function decodeWavToPcm(data: Buffer): Pcm {
  let formatChunk: Buffer | undefined;
  let samples: Buffer | undefined;
  for (let offset = 12; offset + 8 <= data.length; ) {
    const name = data.toString('ascii', offset, offset + 4);
    const length = data.readUInt32LE(offset + 4);
    const end = offset + 8 + length;
    if (end > data.length) throw new Error('Truncated WAV chunk');
    if (name === 'fmt ') formatChunk = data.subarray(offset + 8, end);
    if (name === 'data') samples = data.subarray(offset + 8, end);
    offset = end + (length % 2);
  }
  if (!formatChunk || formatChunk.length < 16 || !samples?.length) {
    throw new Error('WAV format and samples are required');
  }
  let format = formatChunk.readUInt16LE(0);
  if (format === 0xfffe && formatChunk.length >= 40) format = formatChunk.readUInt16LE(24);
  const channels = formatChunk.readUInt16LE(2);
  const sampleRate = formatChunk.readUInt32LE(4);
  const bits = formatChunk.readUInt16LE(14);
  const bytesPerSample = bits / 8;
  const frameBytes = channels * bytesPerSample;
  if (!channels || !sampleRate || !Number.isInteger(bytesPerSample) || !frameBytes) {
    throw new Error('Invalid WAV header');
  }
  const frames = Math.floor(samples.length / frameBytes);
  const left = new Float32Array(frames);
  const right = new Float32Array(frames);

  if (format === 1 && bits === 16) {
    const inv = 1 / 32768;
    if (channels >= 2) {
      for (let i = 0, off = 0; i < frames; i++, off += frameBytes) {
        left[i] = samples.readInt16LE(off) * inv;
        right[i] = samples.readInt16LE(off + 2) * inv;
      }
    } else {
      for (let i = 0, off = 0; i < frames; i++, off += frameBytes) {
        const l = samples.readInt16LE(off) * inv;
        left[i] = l;
        right[i] = l;
      }
    }
    return { left, right, channels, sampleRate };
  }

  if (format === 3 && bits === 32) {
    if (channels >= 2) {
      for (let i = 0, off = 0; i < frames; i++, off += frameBytes) {
        left[i] = samples.readFloatLE(off);
        right[i] = samples.readFloatLE(off + 4);
      }
    } else {
      for (let i = 0, off = 0; i < frames; i++, off += frameBytes) {
        const l = samples.readFloatLE(off);
        left[i] = l;
        right[i] = l;
      }
    }
    return { left, right, channels, sampleRate };
  }

  const readAt = (frame: number, ch: number): number => {
    const off = frame * frameBytes + ch * bytesPerSample;
    if (format === 3) {
      return bits === 64 ? samples!.readDoubleLE(off) : samples!.readFloatLE(off);
    }
    if (bits === 8) return (samples!.readUInt8(off) - 128) / 128;
    if (bits === 16) return samples!.readInt16LE(off) / 32768;
    if (bits === 24) return samples!.readIntLE(off, 3) / 8388608;
    if (bits === 32) return samples!.readInt32LE(off) / 2147483648;
    throw new Error(`Unsupported WAV bit depth ${bits}`);
  };

  for (let i = 0; i < frames; i++) {
    const l = readAt(i, 0);
    left[i] = l;
    right[i] = channels >= 2 ? readAt(i, 1) : l;
  }
  return { left, right, channels, sampleRate };
}

function decodeMp3ToPcm(data: Buffer): Pcm {
  const { format, pcm } = getMinimp3().decodeSync(data);
  if (!format || !pcm.length || !format.sampleRate || !format.channels) {
    throw new Error('Audio decoding failed: invalid MP3 stream');
  }
  const channels = format.channels;
  const frames = Math.floor(pcm.length / (channels * 2));
  const left = new Float32Array(frames);
  const right = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    const base = i * channels * 2;
    const l = pcm.readInt16LE(base) / 32768;
    left[i] = l;
    right[i] = channels >= 2 ? pcm.readInt16LE(base + 2) / 32768 : l;
  }
  return { left, right, channels, sampleRate: format.sampleRate };
}

async function decodeFlacToPcm(data: Buffer): Promise<Pcm> {
  const flac = await getLibFlac();
  const decoder = flac.create_libflac_decoder(true);
  if (!decoder) throw new Error('Failed to create FLAC decoder');
  let pos = 0;
  let sampleRate = 0;
  let channels = 0;
  let bits = 16;
  let decodeError: string | null = null;
  const leftChunks: Float32Array[] = [];
  const rightChunks: Float32Array[] = [];
  let totalFrames = 0;

  try {
    const ok = flac.init_decoder_stream(
      decoder,
      (bufSize: number) => {
        const end = Math.min(data.length, pos + bufSize);
        const slice = data.subarray(pos, end);
        pos = end;
        return { buffer: slice, readDataLength: slice.length, error: false };
      },
      (buffers: Uint8Array[], frameInfo: { sampleRate: number; channels: number; bitsPerSample: number; blocksize: number }) => {
        sampleRate = frameInfo.sampleRate;
        channels = frameInfo.channels;
        bits = frameInfo.bitsPerSample;
        const n = frameInfo.blocksize;
        const b0 = buffers[0];
        const b1 = channels >= 2 ? buffers[1] : null;
        const l = new Float32Array(n);
        const r = new Float32Array(n);
        const bytesPerSample = Math.max(1, Math.floor(b0.byteLength / Math.max(1, n)));
        const invScale =
          bits === 8 ? 1 / 128 : bits === 16 ? 1 / 32768 : bits === 24 ? 1 / 8388608 : 1 / 2147483648;

        if (bytesPerSample === 2 && (b0.byteOffset & 1) === 0 && (!b1 || (b1.byteOffset & 1) === 0)) {
          const v0 = new Int16Array(b0.buffer, b0.byteOffset, n);
          if (b1) {
            const v1 = new Int16Array(b1.buffer, b1.byteOffset, n);
            for (let i = 0; i < n; i++) {
              l[i] = v0[i] * invScale;
              r[i] = v1[i] * invScale;
            }
          } else {
            for (let i = 0; i < n; i++) {
              const lv = v0[i] * invScale;
              l[i] = lv;
              r[i] = lv;
            }
          }
        } else if (bytesPerSample === 3) {
          if (b1) {
            for (let i = 0, off = 0; i < n; i++, off += 3) {
              l[i] = (((b0[off] | (b0[off + 1] << 8) | (b0[off + 2] << 16)) << 8) >> 8) * invScale;
              r[i] = (((b1[off] | (b1[off + 1] << 8) | (b1[off + 2] << 16)) << 8) >> 8) * invScale;
            }
          } else {
            for (let i = 0, off = 0; i < n; i++, off += 3) {
              const lv = (((b0[off] | (b0[off + 1] << 8) | (b0[off + 2] << 16)) << 8) >> 8) * invScale;
              l[i] = lv;
              r[i] = lv;
            }
          }
        } else if (bytesPerSample === 4 && (b0.byteOffset & 3) === 0 && (!b1 || (b1.byteOffset & 3) === 0)) {
          const v0 = new Int32Array(b0.buffer, b0.byteOffset, n);
          if (b1) {
            const v1 = new Int32Array(b1.buffer, b1.byteOffset, n);
            for (let i = 0; i < n; i++) {
              l[i] = v0[i] * invScale;
              r[i] = v1[i] * invScale;
            }
          } else {
            for (let i = 0; i < n; i++) {
              const lv = v0[i] * invScale;
              l[i] = lv;
              r[i] = lv;
            }
          }
        } else {
          const ch0 = Buffer.from(b0.buffer, b0.byteOffset, b0.byteLength);
          const ch1 = b1 ? Buffer.from(b1.buffer, b1.byteOffset, b1.byteLength) : null;
          for (let i = 0, off = 0; i < n; i++, off += bytesPerSample) {
            const lv =
              (bytesPerSample === 1
                ? ch0.readInt8(off)
                : bytesPerSample === 2
                  ? ch0.readInt16LE(off)
                  : ch0.readInt32LE(off)) * invScale;
            l[i] = lv;
            r[i] = ch1
              ? (bytesPerSample === 1
                  ? ch1.readInt8(off)
                  : bytesPerSample === 2
                    ? ch1.readInt16LE(off)
                    : ch1.readInt32LE(off)) * invScale
              : lv;
          }
        }
        leftChunks.push(l);
        rightChunks.push(r);
        totalFrames += n;
      },
      (err: unknown) => {
        decodeError = String(err);
      },
      undefined,
      false,
    );
    if (ok !== 0) throw new Error(`FLAC decoder init failed (${ok})`);
    flac.FLAC__stream_decoder_process_until_end_of_stream(decoder);
    flac.FLAC__stream_decoder_finish(decoder);
  } finally {
    flac.FLAC__stream_decoder_delete(decoder);
  }

  if (decodeError || totalFrames === 0 || !sampleRate) {
    throw new Error(`Audio decoding failed: ${decodeError || 'invalid FLAC stream'}`);
  }
  const left = new Float32Array(totalFrames);
  const right = new Float32Array(totalFrames);
  let offset = 0;
  for (let i = 0; i < leftChunks.length; i++) {
    left.set(leftChunks[i], offset);
    right.set(rightChunks[i], offset);
    offset += leftChunks[i].length;
  }
  return { left, right, channels: channels || 2, sampleRate };
}

function decodeOggVorbisToPcm(data: Buffer): Pcm {
  const errOut = { v: 0 };
  const vorb = stbVorbisOpenMemory(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), errOut);
  if (!vorb || !vorb.sampleRate || !vorb.channels) {
    throw new Error(`Audio decoding failed: invalid Ogg Vorbis stream (${errOut.v})`);
  }
  const leftChunks: Float32Array[] = [];
  const rightChunks: Float32Array[] = [];
  let totalFrames = 0;
  const lenOut = { v: 0 };
  while (true) {
    const frame = stbVorbisGetFrameFloat(vorb, lenOut);
    if (!frame || lenOut.v <= 0) break;
    const n = lenOut.v;
    const l = new Float32Array(n);
    const r = new Float32Array(n);
    l.set(frame[0].subarray(0, n));
    r.set((vorb.channels >= 2 && frame[1] ? frame[1] : frame[0]).subarray(0, n));
    leftChunks.push(l);
    rightChunks.push(r);
    totalFrames += n;
  }
  if (totalFrames === 0) {
    throw new Error('Audio decoding failed: empty Ogg Vorbis stream');
  }
  const left = new Float32Array(totalFrames);
  const right = new Float32Array(totalFrames);
  let offset = 0;
  for (let i = 0; i < leftChunks.length; i++) {
    left.set(leftChunks[i], offset);
    right.set(rightChunks[i], offset);
    offset += leftChunks[i].length;
  }
  return { left, right, channels: vorb.channels, sampleRate: vorb.sampleRate };
}

function decodeAiffToPcm(data: Buffer): Pcm {
  const decoded = decodeAiff(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  if (!decoded?.channelData?.length || !decoded.sampleRate) {
    throw new Error('Audio decoding failed: invalid AIFF stream');
  }
  const left = new Float32Array(decoded.channelData[0]);
  const right =
    decoded.channelData.length >= 2
      ? new Float32Array(decoded.channelData[1])
      : new Float32Array(left);
  return {
    left,
    right,
    channels: decoded.channelData.length,
    sampleRate: decoded.sampleRate,
  };
}

export async function decodePcm(data: Buffer): Promise<Pcm> {
  if (!Buffer.isBuffer(data) || data.length === 0) {
    throw new Error('Audio decoding failed: empty input');
  }
  if (isWavBuffer(data)) return decodeWavToPcm(data);
  if (isFlacBuffer(data)) return decodeFlacToPcm(data);
  if (isOggBuffer(data)) return decodeOggVorbisToPcm(data);
  if (isAiffBuffer(data)) return decodeAiffToPcm(data);
  if (isMp3Buffer(data)) return decodeMp3ToPcm(data);
  throw new Error('Audio decoding failed: unsupported audio format');
}

/**
 * Windowed-sinc anti-aliased resampler (16-tap Blackman-windowed sinc with precomputed polyphase table).
 */
export function resampleChannel(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate || input.length === 0) return input;
  const ratio = toRate / fromRate;
  const outLen = Math.max(1, Math.round(input.length * ratio));
  const out = new Float32Array(outLen);
  const cutoff = Math.min(1, ratio) * 0.96;
  const halfTaps = 8;
  const windowSpan = halfTaps / Math.max(0.25, cutoff);
  const halfSpan = Math.ceil(windowSpan);
  const taps = halfSpan * 2 + 1;
  const phases = 128;
  const table = new Float32Array(phases * taps);

  for (let p = 0; p < phases; p++) {
    const frac = p / (phases - 1);
    const base = p * taps;
    let weightSum = 0;
    for (let k = -halfSpan; k <= halfSpan; k++) {
      const dx = k - frac;
      if (Math.abs(dx) > windowSpan) continue;
      const x = dx * cutoff;
      const sinc = Math.abs(x) < 1e-7 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
      const u = (dx / windowSpan + 1) * 0.5;
      const win = 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u);
      const w = sinc * win;
      table[base + k + halfSpan] = w;
      weightSum += w;
    }
    if (weightSum > 1e-9) {
      const inv = 1 / weightSum;
      for (let t = 0; t < taps; t++) {
        table[base + t] *= inv;
      }
    }
  }

  const invRatio = 1 / ratio;
  const maxPhase = phases - 1;
  const lastIn = input.length - 1;

  for (let i = 0; i < outLen; i++) {
    const srcPos = i * invRatio;
    const center = Math.floor(srcPos);
    const frac = srcPos - center;
    const phaseBase = Math.round(frac * maxPhase) * taps;
    const firstIdx = center - halfSpan;
    const lastIdx = center + halfSpan;
    if (firstIdx >= 0 && lastIdx <= lastIn) {
      let sum = 0;
      for (let t = 0; t < taps; t++) {
        sum += input[firstIdx + t] * table[phaseBase + t];
      }
      out[i] = sum;
    } else {
      let sum = 0;
      let weightSum = 0;
      const startT = firstIdx < 0 ? -firstIdx : 0;
      const endT = lastIdx > lastIn ? taps - 1 - (lastIdx - lastIn) : taps - 1;
      for (let t = startT; t <= endT; t++) {
        const w = table[phaseBase + t];
        sum += input[firstIdx + t] * w;
        weightSum += w;
      }
      out[i] = weightSum > 1e-9 ? sum / weightSum : input[Math.min(lastIn, Math.max(0, center))];
    }
  }
  return out;
}

export function resamplePcm(pcm: Pcm, toRate: number): Pcm {
  if (pcm.sampleRate === toRate) return pcm;
  const left = resampleChannel(pcm.left, pcm.sampleRate, toRate);
  const right = pcm.channels === 1 ? left : resampleChannel(pcm.right, pcm.sampleRate, toRate);
  return { left, right, channels: pcm.channels, sampleRate: toRate };
}

export function encodeWaveFromPcm(pcm: Pcm, target?: Target): Buffer {
  const rate = target?.rate ?? pcm.sampleRate;
  const channels = target?.channels ?? Math.min(2, Math.max(1, pcm.channels));
  const format = target?.format ?? 3;
  const bits = target?.bits ?? (format === 3 ? 32 : 16);
  const resampled = resamplePcm(pcm, rate);
  const frames = resampled.left.length;
  const bytesPerSample = bits / 8;
  const frameBytes = channels * bytesPerSample;
  const dataSize = frames * frameBytes;
  const buf = Buffer.alloc(44 + dataSize);

  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(format, 20);
  buf.writeUInt16LE(channels, 22);
  buf.writeUInt32LE(rate, 24);
  buf.writeUInt32LE(rate * frameBytes, 28);
  buf.writeUInt16LE(frameBytes, 32);
  buf.writeUInt16LE(bits, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataSize, 40);

  if (format === 1 && bits === 16) {
    if (channels === 1) {
      const stereoIn = pcm.channels >= 2;
      for (let i = 0, base = 44; i < frames; i++, base += 2) {
        const mono = stereoIn ? 0.5 * (resampled.left[i] + resampled.right[i]) : resampled.left[i];
        const s = clampSample(mono);
        buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(s * 32767))), base);
      }
    } else {
      for (let i = 0, base = 44; i < frames; i++, base += 4) {
        const l = clampSample(resampled.left[i]);
        const r = clampSample(resampled.right[i]);
        buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(l * 32767))), base);
        buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(r * 32767))), base + 2);
      }
    }
    return buf;
  }

  if (format === 3 && bits === 32) {
    if (channels === 1) {
      const stereoIn = pcm.channels >= 2;
      for (let i = 0, base = 44; i < frames; i++, base += 4) {
        const mono = stereoIn ? 0.5 * (resampled.left[i] + resampled.right[i]) : resampled.left[i];
        buf.writeFloatLE(mono, base);
      }
    } else {
      for (let i = 0, base = 44; i < frames; i++, base += 8) {
        buf.writeFloatLE(resampled.left[i], base);
        buf.writeFloatLE(resampled.right[i], base + 4);
      }
    }
    return buf;
  }

  const writeSample = (off: number, val: number) => {
    if (format === 3) {
      if (bits === 64) buf.writeDoubleLE(val, off);
      else buf.writeFloatLE(val, off);
      return;
    }
    const clamped = clampSample(val);
    if (bits === 8) buf.writeUInt8(Math.max(0, Math.min(255, Math.round(clamped * 128 + 128))), off);
    else if (bits === 16) buf.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(clamped * 32767))), off);
    else if (bits === 24) buf.writeIntLE(Math.max(-8388608, Math.min(8388607, Math.round(clamped * 8388607))), off, 3);
    else if (bits === 32) buf.writeInt32LE(Math.max(-2147483648, Math.min(2147483647, Math.round(clamped * 2147483647))), off);
  };

  for (let i = 0; i < frames; i++) {
    const base = 44 + i * frameBytes;
    if (channels === 1) {
      const mono = pcm.channels >= 2 ? 0.5 * (resampled.left[i] + resampled.right[i]) : resampled.left[i];
      writeSample(base, mono);
    } else {
      writeSample(base, resampled.left[i]);
      writeSample(base + bytesPerSample, resampled.right[i]);
    }
  }
  return buf;
}

const DECODE_WORKER_TIMEOUT_MS = 60_000;

export async function decodeToWave(
  data: Buffer,
  target?: Target,
  poolOptions?: PoolOptions,
): Promise<Buffer> {
  const result = await runDspTask<Uint8Array | Buffer>(
    'decodeWave',
    { audio: data, ...(target ? { target } : {}) },
    async () => {
      const pcm = await decodePcm(data);
      return encodeWaveFromPcm(pcm, target);
    },
    DECODE_WORKER_TIMEOUT_MS,
    poolOptions,
  );
  return Buffer.isBuffer(result) ? result : Buffer.from(result.buffer, result.byteOffset, result.byteLength);
}

export async function resampleWaveBuffer(
  data: Buffer,
  toRate: number,
  target?: Target,
  poolOptions?: PoolOptions,
): Promise<Buffer> {
  const result = await runDspTask<Uint8Array | Buffer>(
    'resample',
    { audio: data, toRate, ...(target ? { target } : {}) },
    async () => {
      const pcm = await decodePcm(data);
      const resampled = resamplePcm(pcm, toRate);
      return encodeWaveFromPcm(resampled, target);
    },
    DECODE_WORKER_TIMEOUT_MS,
    poolOptions,
  );
  return Buffer.isBuffer(result) ? result : Buffer.from(result.buffer, result.byteOffset, result.byteLength);
}

export interface Peaks {
  mins: number[];
  maxs: number[];
  duration: number;
}

export async function extractAudioPeaks(
  data: Buffer,
  numBins = 512,
  poolOptions?: PoolOptions,
): Promise<Peaks> {
  return runDspTask<Peaks>(
    'peaks',
    { audio: data, numBins },
    async () => {
      const { extractPeaks, extractWavBipolarPeaks } = await import('./audio.js');
      if (isWavBuffer(data)) return extractWavBipolarPeaks(data, numBins);
      return extractPeaks(data, numBins);
    },
    DECODE_WORKER_TIMEOUT_MS,
    poolOptions,
  );
}

function syncsafeSize(n: number): Buffer {
  const b = Buffer.alloc(4);
  b[0] = (n >>> 21) & 0x7f;
  b[1] = (n >>> 14) & 0x7f;
  b[2] = (n >>> 7) & 0x7f;
  b[3] = n & 0x7f;
  return b;
}

function id3TextFrame(id: string, text: string): Buffer {
  // ID3v2.3 UTF-16 with BOM (encoding = 0x01)
  const payload = Buffer.concat([Buffer.from([0x01, 0xff, 0xfe]), Buffer.from(text, 'utf16le')]);
  const header = Buffer.alloc(10);
  header.write(id, 0, 4, 'ascii');
  header.writeUInt32BE(payload.length, 4);
  return Buffer.concat([header, payload]);
}

function id3ApicFrame(jpeg: Buffer): Buffer {
  const mime = Buffer.from('image/jpeg\0', 'ascii');
  const payload = Buffer.concat([
    Buffer.from([0x00]), // ISO-8859-1 description encoding
    mime,
    Buffer.from([0x03]), // Picture type: Cover (front)
    Buffer.from([0x00]), // Empty description terminator
    jpeg,
  ]);
  const header = Buffer.alloc(10);
  header.write('APIC', 0, 4, 'ascii');
  header.writeUInt32BE(payload.length, 4);
  return Buffer.concat([header, payload]);
}

export function buildId3v2Tag(tags: Tags): Buffer {
  const frames: Buffer[] = [];
  if (tags.title) frames.push(id3TextFrame('TIT2', tags.title));
  if (tags.artist) frames.push(id3TextFrame('TPE1', tags.artist));
  if (tags.album) frames.push(id3TextFrame('TALB', tags.album));
  if (tags.coverJpeg?.length) frames.push(id3ApicFrame(tags.coverJpeg));
  if (!frames.length) return Buffer.alloc(0);
  const body = Buffer.concat(frames);
  const header = Buffer.concat([
    Buffer.from('ID3', 'ascii'),
    Buffer.from([0x03, 0x00, 0x00]), // ID3v2.3.0, flags=0
    syncsafeSize(body.length),
  ]);
  return Buffer.concat([header, body]);
}

async function encodeMp3Inline(
  pcm: Pcm,
  options: { sampleRate?: 32000 | 44100 | 48000; kbps?: Mp3BitrateKbps; id3?: Tags } = {},
): Promise<Buffer> {
  const sampleRate = options.sampleRate ?? 44100;
  const kbps = options.kbps ?? 128;
  const resampled = resamplePcm(pcm, sampleRate);
  const raw = await encodeMp3(resampled.left, resampled.right, sampleRate, kbps, getDspWasm());
  const mp3Buf = Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength);
  if (options.id3) {
    const tag = buildId3v2Tag(options.id3);
    if (tag.length > 0) return Buffer.concat([tag, mp3Buf]);
  }
  return mp3Buf;
}

const MP3_WORKER_TIMEOUT_MS = 60_000;

export async function encodeFlacFromPcmInline(pcm: Pcm, bitDepth: 16 | 24 = 16): Promise<Buffer> {
  const raw = await encodeFlac(pcm.left, pcm.right, pcm.sampleRate, bitDepth, getDspWasm());
  return Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength);
}

export async function encodeAudioToFlac(
  buffer: Buffer,
  bitDepth: 16 | 24 = 16,
  poolOptions?: PoolOptions,
): Promise<Buffer> {
  if (isFlacBuffer(buffer)) return buffer;
  const result = await runDspTask<Uint8Array | Buffer>(
    'flac',
    { audio: buffer, bitDepth },
    async () => {
      const pcm = await decodePcm(buffer);
      return encodeFlacFromPcmInline(pcm, bitDepth);
    },
    MP3_WORKER_TIMEOUT_MS,
    poolOptions,
  );
  return Buffer.isBuffer(result) ? result : Buffer.from(result.buffer, result.byteOffset, result.byteLength);
}

export async function encodeMp3FromPcm(
  pcm: Pcm,
  options: { sampleRate?: 32000 | 44100 | 48000; kbps?: Mp3BitrateKbps; id3?: Tags } = {},
  poolOptions?: PoolOptions,
): Promise<Buffer> {
  const result = await runDspTask<Uint8Array | Buffer>(
    'mp3Pcm',
    {
      left: pcm.left,
      right: pcm.right,
      channels: pcm.channels,
      sampleRate: pcm.sampleRate,
      targetRate: options.sampleRate,
      kbps: options.kbps,
      ...(options.id3 ? { id3: options.id3 } : {}),
    },
    () => encodeMp3Inline(pcm, options),
    MP3_WORKER_TIMEOUT_MS,
    poolOptions,
  );
  return Buffer.isBuffer(result) ? result : Buffer.from(result.buffer, result.byteOffset, result.byteLength);
}

export async function transcodeAudioToMp3(
  buffer: Buffer,
  options: { sampleRate?: 32000 | 44100 | 48000; kbps?: Mp3BitrateKbps } = {},
  poolOptions?: PoolOptions,
): Promise<Buffer> {
  const result = await runDspTask<Uint8Array | Buffer>(
    'mp3',
    {
      audio: buffer,
      sampleRate: options.sampleRate,
      kbps: options.kbps,
    },
    async () => {
      const pcm = await decodePcm(buffer);
      return encodeMp3Inline(pcm, options);
    },
    MP3_WORKER_TIMEOUT_MS,
    poolOptions,
  );
  return Buffer.isBuffer(result) ? result : Buffer.from(result.buffer, result.byteOffset, result.byteLength);
}

export async function encodeSliceToMp3(
  buffer: Buffer,
  options: {
    startSec: number;
    durationSec: number;
    totalSec: number;
    sampleRate?: 32000 | 44100 | 48000;
    kbps?: Mp3BitrateKbps;
    id3?: Tags;
  },
  poolOptions?: PoolOptions,
): Promise<Buffer> {
  const result = await runDspTask<Uint8Array | Buffer>(
    'mp3',
    {
      audio: buffer,
      slice: {
        startSec: options.startSec,
        durationSec: options.durationSec,
        totalSec: options.totalSec,
      },
      sampleRate: options.sampleRate,
      kbps: options.kbps,
      ...(options.id3 ? { id3: options.id3 } : {}),
    },
    async () => {
      const pcm = await decodePcm(buffer);
      const sliced = sliceAndFadePcm(pcm, options.startSec, options.durationSec, options.totalSec);
      return encodeMp3Inline(sliced, {
        sampleRate: options.sampleRate,
        kbps: options.kbps,
        ...(options.id3 ? { id3: options.id3 } : {}),
      });
    },
    MP3_WORKER_TIMEOUT_MS,
    poolOptions,
  );
  return Buffer.isBuffer(result) ? result : Buffer.from(result.buffer, result.byteOffset, result.byteLength);
}

export async function prepareSampleToMp3(
  buffer: Buffer,
  options: { tileSec?: number | null; sampleRate?: 32000 | 44100 | 48000; kbps?: Mp3BitrateKbps } = {},
  poolOptions?: PoolOptions,
): Promise<Buffer> {
  const result = await runDspTask<Uint8Array | Buffer>(
    'mp3',
    {
      audio: buffer,
      ...(options.tileSec ? { tileSec: options.tileSec } : {}),
      sampleRate: options.sampleRate,
      kbps: options.kbps,
    },
    async () => {
      const pcm = await decodePcm(buffer);
      const prepared = options.tileSec ? tilePcmToDuration(pcm, options.tileSec) : pcm;
      return encodeMp3Inline(prepared, { sampleRate: options.sampleRate, kbps: options.kbps });
    },
    MP3_WORKER_TIMEOUT_MS,
    poolOptions,
  );
  return Buffer.isBuffer(result) ? result : Buffer.from(result.buffer, result.byteOffset, result.byteLength);
}

export function tilePcmToDuration(pcm: Pcm, targetSec: number): Pcm {
  const srcFrames = pcm.left.length;
  const targetFrames = Math.max(srcFrames, Math.ceil(targetSec * pcm.sampleRate));
  if (srcFrames === 0 || targetFrames <= srcFrames) return pcm;
  const left = new Float32Array(targetFrames);
  const right = new Float32Array(targetFrames);
  let written = 0;
  while (written < targetFrames) {
    const count = Math.min(srcFrames, targetFrames - written);
    left.set(pcm.left.subarray(0, count), written);
    right.set(pcm.right.subarray(0, count), written);
    written += count;
  }
  return { left, right, channels: pcm.channels, sampleRate: pcm.sampleRate };
}

export function sliceAndFadePcm(pcm: Pcm, startSec: number, durationSec: number, totalSec: number): Pcm {
  const sr = pcm.sampleRate;
  const startFrame = Math.max(0, Math.min(pcm.left.length, Math.floor(startSec * sr)));
  const wantedFrames = Math.max(1, Math.round(durationSec * sr));
  const endFrame = Math.min(pcm.left.length, startFrame + wantedFrames);
  const len = Math.max(0, endFrame - startFrame);
  const left = new Float32Array(len);
  const right = new Float32Array(len);
  left.set(pcm.left.subarray(startFrame, endFrame));
  right.set(pcm.right.subarray(startFrame, endFrame));

  const actualDur = len / sr;
  if (startSec > 0.2 && actualDur > 1.0) {
    const fadeInFrames = Math.min(len, Math.round(0.15 * sr));
    for (let i = 0; i < fadeInFrames; i++) {
      const g = i / fadeInFrames;
      left[i] *= g;
      right[i] *= g;
    }
  }
  if (startSec + actualDur < totalSec - 0.2 && actualDur > 1.5) {
    const fadeOutDur = Math.min(0.6, actualDur * 0.2);
    const fadeOutFrames = Math.min(len, Math.round(fadeOutDur * sr));
    const fadeStart = len - fadeOutFrames;
    for (let i = 0; i < fadeOutFrames; i++) {
      const t = i / fadeOutFrames;
      // Exponential curve matching studio fade-out
      const g = Math.pow(1 - t, 2.2);
      left[fadeStart + i] *= g;
      right[fadeStart + i] *= g;
    }
  }
  return { left, right, channels: pcm.channels, sampleRate: sr };
}

export async function probeAudioDurationSec(buffer: Buffer, contentType?: string): Promise<number> {
  if (!Buffer.isBuffer(buffer) || buffer.length === 0) {
    throw Object.assign(new Error('Audio file is empty'), { statusCode: 400 });
  }
  try {
    const mime = typeof contentType === 'string' ? contentType.split(';')[0].trim().toLowerCase() : undefined;
    const meta = await parseBuffer(buffer, mime ? { mimeType: mime } : undefined, { duration: true });
    const dur = meta.format.duration;
    if (typeof dur === 'number' && Number.isFinite(dur) && dur > 0) {
      return Math.round(dur * 1000) / 1000;
    }
  } catch (err) {
    console.warn('[Codec] Metadata duration probe failed, decoding audio:', err instanceof Error ? err.message : err);
  }
  try {
    const pcm = await decodePcm(buffer);
    const dur = pcm.left.length / pcm.sampleRate;
    if (Number.isFinite(dur) && dur > 0) {
      return Math.round(dur * 1000) / 1000;
    }
  } catch (err) {
    console.warn('[Codec] PCM duration inspection failed:', err instanceof Error ? err.message : err);
  }
  throw Object.assign(new Error('Audio file could not be inspected'), { statusCode: 400 });
}
