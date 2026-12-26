import { execFile, execFileSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { existsSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { readFile, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { z } from 'zod';

const execFileAsync = promisify(execFile);

export const IAMF_VERSION = '2.0.0' as const;
export const OAR_VERSION = '1.0' as const;

export const IAMF_PROFILES = ['Base-Advanced', 'Advanced-2'] as const;
export type IamfProfile = (typeof IAMF_PROFILES)[number];

export const IAMF_CODECS = ['lpcm', 'flac', 'opus'] as const;
export type IamfCodec = (typeof IAMF_CODECS)[number];

export const EXPORT_FORMATS = ['iamf-opus', 'iamf-flac', 'iamf-lpcm', 'adm-bwf', 'binaural-wav'] as const;
export type Format = (typeof EXPORT_FORMATS)[number];

export const ADM_CONTAINERS = ['rf64', 'bw64', 'riff'] as const;
export type Container = (typeof ADM_CONTAINERS)[number];

export const BINAURAL_FILTERS = ['direct', 'ambient', 'reverberant'] as const;
export type Filter = (typeof BINAURAL_FILTERS)[number];

export const PROFILE_MAX_CHANNELS: Record<IamfProfile, number> = {
  'Base-Advanced': 18,
  'Advanced-2': 28,
};

export const IAMF_MAX_OBJECTS = 26 as const;
export const ADM_MAX_CHANNELS = 128 as const;
export const ADM_MAX_OBJECTS = 126 as const;

const MAX_SCENE_DURATION_SEC = 600;
const NATIVE_TIMEOUT_MS = 120_000;
const NATIVE_MAX_STDOUT_BYTES = 1024 * 1024;

export const iamfProfileSchema = z.enum(IAMF_PROFILES);
export const iamfCodecSchema = z.enum(IAMF_CODECS);

export const oarKeyframeSchema = z.object({
  timeSec: z.number().finite().min(0).max(MAX_SCENE_DURATION_SEC),
  azimuthDeg: z.number().finite().min(-180).max(180),
  elevationDeg: z.number().finite().min(-90).max(90),
  distance: z.number().finite().min(0.2).max(10).default(1.0),
  spread: z.number().finite().min(0).max(1).default(0),
  interpolation: z.enum(['INTER_BEZIER', 'LINEAR', 'STEP']).default('INTER_BEZIER'),
  controlPointTime: z.number().finite().min(0).max(1).default(0.5),
  controlPointAzimuthDeg: z.number().finite().min(-180).max(180).optional(),
  controlPointElevationDeg: z.number().finite().min(-90).max(90).optional(),
});

export type OarKeyframe = z.infer<typeof oarKeyframeSchema>;

export const iamfBedSchema = z
  .object({
    kind: z.enum(['stereo', '5.1', '7.1.4', 'hoa']).default('stereo'),
    order: z.union([z.literal(1), z.literal(2), z.literal(3)]).optional(),
    label: z.string().min(1).max(64).default('Bed'),
    gainDb: z.number().finite().min(-60).max(12).default(0),
    audioBase64: z.string().min(1).optional(),
  })
  .superRefine((bed, ctx) => {
    if (bed.kind === 'hoa' && bed.order === undefined) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['order'],
        message: 'HOA bed requires ambisonic order 1, 2, or 3 (ACN/SN3D)',
      });
    }
    if (bed.kind !== 'hoa' && bed.order !== undefined) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['order'],
        message: 'Ambisonic order is only valid when bed.kind is "hoa"',
      });
    }
  });

export type IamfBed = z.infer<typeof iamfBedSchema>;

export const iamfObjectSchema = z.object({
  id: z.string().min(1).max(64),
  name: z.string().min(1).max(64),
  gainDb: z.number().finite().min(-60).max(12).default(0),
  azimuthDeg: z.number().finite().min(-180).max(180).default(0),
  elevationDeg: z.number().finite().min(-90).max(90).default(0),
  distance: z.number().finite().min(0.2).max(10).default(1.0),
  spread: z.number().finite().min(0).max(1).default(0),
  keyframes: z.array(oarKeyframeSchema).max(512).default([]),
  audioBase64: z.string().min(1).optional(),
});

export type IamfObject = z.infer<typeof iamfObjectSchema>;

export const iamfLoudnessSchema = z.object({
  integratedLufs: z.number().finite().min(-70).max(0).default(-14.0),
  digitalPeakDbfs: z.number().finite().min(-70).max(0).default(-1.0),
  truePeakDbtp: z.number().finite().min(-70).max(3).default(-1.0),
});

function validateSceneChannels(
  scene: { bed: Pick<IamfBed, 'kind' | 'order'>; objects: Array<{ id: string }>; profile?: IamfProfile },
  ctx: z.RefinementCtx,
  mode: 'iamf' | 'adm' | 'binaural' = 'iamf',
): void {
  const bedCh = bedChannelCount(scene.bed);
  const totalCh = bedCh + scene.objects.length;
  if (mode === 'adm') {
    if (totalCh > ADM_MAX_CHANNELS) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['objects'],
        message: `Total channel count (${totalCh}) exceeds ADM BWF limit of ${ADM_MAX_CHANNELS} channels`,
      });
    }
  } else {
    if (totalCh > PROFILE_MAX_CHANNELS['Advanced-2']) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['objects'],
        message: `Total channel count (${totalCh}) exceeds IAMF v2.0.0 Advanced-2 limit of 28 channels`,
      });
    }
    if (scene.profile && totalCh > PROFILE_MAX_CHANNELS[scene.profile]) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['profile'],
        message: `Total channel count (${totalCh}) exceeds ${scene.profile} limit of ${PROFILE_MAX_CHANNELS[scene.profile]} channels`,
      });
    }
  }
  const seenIds = new Set<string>();
  for (let i = 0; i < scene.objects.length; i++) {
    const obj = scene.objects[i];
    if (seenIds.has(obj.id)) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['objects', i, 'id'],
        message: `Duplicate spatial object id "${obj.id}"`,
      });
    }
    seenIds.add(obj.id);
  }
}

export const iamfSceneSchema = z
  .object({
    title: z.string().min(1).max(128).default('Spatial Mix'),
    profile: iamfProfileSchema.optional(),
    codec: iamfCodecSchema.default('lpcm'),
    sampleRate: z.union([z.literal(44100), z.literal(48000), z.literal(96000)]).default(48000),
    bitDepth: z.union([z.literal(16), z.literal(24)]).default(24),
    opusBitrateBps: z.number().int().min(32000).max(510000).optional(),
    filterProfile: z.enum(BINAURAL_FILTERS).default('direct'),
    durationSec: z.number().finite().positive().max(MAX_SCENE_DURATION_SEC).optional(),
    bed: iamfBedSchema.default({ kind: 'stereo', label: 'Stereo Bed', gainDb: 0 }),
    objects: z.array(iamfObjectSchema).max(IAMF_MAX_OBJECTS).default([]),
    loudness: iamfLoudnessSchema.optional(),
  })
  .superRefine((scene, ctx) => {
    if (scene.codec === 'opus' && scene.sampleRate !== 48000) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['sampleRate'],
        message: 'Opus IAMF encoding requires 48000 Hz sampleRate',
      });
    }
    validateSceneChannels(scene, ctx, 'iamf');
  });

export type IamfSceneInput = z.input<typeof iamfSceneSchema>;
export type IamfScene = z.infer<typeof iamfSceneSchema>;

export const admSceneSchema = z
  .object({
    title: z.string().min(1).max(128).default('Spatial Mix'),
    sampleRate: z.union([z.literal(44100), z.literal(48000), z.literal(96000)]).default(48000),
    bitDepth: z.union([z.literal(16), z.literal(24), z.literal(32)]).default(24),
    container: z.enum(ADM_CONTAINERS).default('riff'),
    filterProfile: z.enum(BINAURAL_FILTERS).default('direct'),
    durationSec: z.number().finite().positive().max(MAX_SCENE_DURATION_SEC).optional(),
    bed: iamfBedSchema.default({ kind: 'stereo', label: 'Stereo Bed', gainDb: 0 }),
    objects: z.array(iamfObjectSchema).max(ADM_MAX_OBJECTS).default([]),
    loudness: iamfLoudnessSchema.optional(),
  })
  .superRefine((scene, ctx) => {
    validateSceneChannels(scene, ctx, 'adm');
  });

export type AdmInput = z.input<typeof admSceneSchema>;
export type AdmScene = z.infer<typeof admSceneSchema>;

export const binauralSceneSchema = z
  .object({
    title: z.string().min(1).max(128).default('Binaural Preview'),
    sampleRate: z.union([z.literal(44100), z.literal(48000), z.literal(96000)]).default(48000),
    bitDepth: z.union([z.literal(16), z.literal(24), z.literal(32)]).default(24),
    filterProfile: z.enum(BINAURAL_FILTERS).default('direct'),
    ceilingDbtp: z.number().finite().min(-12).max(0).default(-1.0),
    durationSec: z.number().finite().positive().max(MAX_SCENE_DURATION_SEC).optional(),
    bed: iamfBedSchema.default({ kind: 'stereo', label: 'Stereo Bed', gainDb: 0 }),
    objects: z.array(iamfObjectSchema).max(IAMF_MAX_OBJECTS).default([]),
  })
  .superRefine((scene, ctx) => {
    validateSceneChannels(scene, ctx, 'binaural');
  });

export type BinauralInput = z.input<typeof binauralSceneSchema>;
export type BinauralScene = z.infer<typeof binauralSceneSchema>;

export interface IamfEncodeResult {
  buffer: Buffer;
  format: 'iamf-v2.0.0';
  profile: IamfProfile;
  codec: IamfCodec;
  channels: number;
  bedChannels: number;
  objectCount: number;
  sampleRate: number;
  bitDepth: 16 | 24;
  durationSec: number;
  temporalUnits: number;
  bytes: number;
  sha256: string;
  integratedLufs: number;
  digitalPeakDbfs: number;
  truePeakDbtp: number;
}

export interface AdmResult {
  buffer: Buffer;
  format: 'adm-bwf';
  container: Container;
  channels: number;
  bedChannels: number;
  objectCount: number;
  sampleRate: number;
  bitDepth: 16 | 24 | 32;
  durationSec: number;
  bytes: number;
  sha256: string;
  axmlBytes: number;
  chnaTracks: number;
  integratedLufs: number;
  digitalPeakDbfs: number;
  truePeakDbtp: number;
}

export interface BinauralResult {
  buffer: Buffer;
  format: 'binaural-wav';
  channels: 2;
  sampleRate: number;
  bitDepth: 16 | 24 | 32;
  durationSec: number;
  bytes: number;
  sha256: string;
  integratedLufs: number;
  digitalPeakDbfs: number;
  truePeakDbtp: number;
}

export interface ParsedIamfInfo {
  majorBrand: string;
  compatibleBrands: string[];
  topLevelBoxes: string[];
  hasIacb: boolean;
  iacbConfigurationVersion: number;
  descriptorObuTypes: number[];
  mdatBytes: number;
  sampleCount: number;
}

export interface ParsedAdm {
  magic: string;
  hasDs64: boolean;
  hasBext: boolean;
  bextBytes: number;
  hasFmt: boolean;
  hasChna: boolean;
  hasAxml: boolean;
  hasData: boolean;
  chnaTracks: number;
  chnaUids: number;
  axml: string;
}

export function bedChannelCount(bed: Pick<IamfBed, 'kind' | 'order'>): number {
  if (bed.kind === 'hoa') {
    const order = bed.order ?? 1;
    return (order + 1) * (order + 1);
  }
  if (bed.kind === '5.1') return 6;
  if (bed.kind === '7.1.4') return 12;
  return 2;
}

export function resolveIamfProfile(totalChannels: number, requested?: IamfProfile): IamfProfile {
  if (requested) {
    if (totalChannels > PROFILE_MAX_CHANNELS[requested]) {
      throw new Error(`Channel count ${totalChannels} exceeds ${requested} maximum (${PROFILE_MAX_CHANNELS[requested]})`);
    }
    return requested;
  }
  if (totalChannels <= PROFILE_MAX_CHANNELS['Base-Advanced']) return 'Base-Advanced';
  if (totalChannels <= PROFILE_MAX_CHANNELS['Advanced-2']) return 'Advanced-2';
  throw new Error(`Channel count ${totalChannels} exceeds IAMF v2.0.0 maximum (28)`);
}

export function resolveMasterBinary(): string {
  const configured = process.env.EXPORT_NATIVE_BIN?.trim();
  if (configured) {
    if (!existsSync(configured)) {
      throw Object.assign(new Error(`Spatial mastering binary not found at EXPORT_NATIVE_BIN=${configured}`), {
        statusCode: 503,
      });
    }
    return configured;
  }
  const here = dirname(fileURLToPath(import.meta.url));
  const exportRoot = basename(here) === 'dist' ? dirname(here) : here;
  const localBin = join(exportRoot, 'native', 'target', 'release', 'master');
  if (!existsSync(localBin)) {
    throw Object.assign(
      new Error(`Spatial mastering binary not compiled at ${localBin}; run cargo build --release in export/native`),
      { statusCode: 503 },
    );
  }
  return localBin;
}

function extractStderrError(err: unknown, label: string): Error {
  const stderr =
    typeof (err as { stderr?: unknown })?.stderr === 'string'
      ? (err as { stderr: string }).stderr.trim()
      : Buffer.isBuffer((err as { stderr?: unknown })?.stderr)
        ? (err as { stderr: Buffer }).stderr.toString('utf8').trim()
        : '';
  const message = stderr || (err instanceof Error ? err.message : `${label} failed`);
  return Object.assign(new Error(message), { statusCode: 422 });
}

function runNativeSync<TMeta>(command: 'iamf' | 'adm' | 'binaural', payload: unknown): { meta: TMeta; buffer: Buffer } {
  const bin = resolveMasterBinary();
  const id = randomUUID();
  const inPath = join(tmpdir(), `master-in-${id}.json`);
  const outPath = join(tmpdir(), `master-out-${id}.bin`);
  try {
    writeFileSync(inPath, JSON.stringify(payload), 'utf8');
    const stdout = execFileSync(bin, [command, '--in', inPath, '--out', outPath], {
      encoding: 'utf8',
      timeout: NATIVE_TIMEOUT_MS,
      maxBuffer: NATIVE_MAX_STDOUT_BYTES,
    });
    const meta = JSON.parse(stdout.trim()) as TMeta;
    const buffer = readFileSync(outPath);
    return { meta, buffer };
  } catch (err: unknown) {
    throw extractStderrError(err, `Native ${command} mastering`);
  } finally {
    try {
      unlinkSync(inPath);
    } catch {
      // Ignore cleanup error
    }
    try {
      unlinkSync(outPath);
    } catch {
      // Ignore cleanup error
    }
  }
}

async function runNativeAsync<TMeta>(
  command: 'iamf' | 'adm' | 'binaural',
  payload: unknown,
): Promise<{ meta: TMeta; buffer: Buffer }> {
  const bin = resolveMasterBinary();
  const id = randomUUID();
  const inPath = join(tmpdir(), `master-in-${id}.json`);
  const outPath = join(tmpdir(), `master-out-${id}.bin`);
  try {
    await writeFile(inPath, JSON.stringify(payload), 'utf8');
    const { stdout } = await execFileAsync(bin, [command, '--in', inPath, '--out', outPath], {
      encoding: 'utf8',
      timeout: NATIVE_TIMEOUT_MS,
      maxBuffer: NATIVE_MAX_STDOUT_BYTES,
    });
    const meta = JSON.parse(stdout.trim()) as TMeta;
    const buffer = await readFile(outPath);
    return { meta, buffer };
  } catch (err: unknown) {
    throw extractStderrError(err, `Native ${command} mastering`);
  } finally {
    await unlink(inPath).catch(() => {});
    await unlink(outPath).catch(() => {});
  }
}

type NativeIamfMeta = Omit<IamfEncodeResult, 'buffer'>;
type NativeAdmMeta = Omit<AdmResult, 'buffer'>;
type NativeBinauralMeta = Omit<BinauralResult, 'buffer'>;

/**
 * Encodes a validated spatial scene into a spec-compliant ISO-BMFF IAMF v2.0.0 MP4 container
 * via the compiled zero-GPL Rust spatial mastering binary (real RFC-6716 Opus, compressed LPC FLAC, LPCM).
 */
export function encodeIamfMp4(rawScene: IamfSceneInput): IamfEncodeResult {
  const scene = iamfSceneSchema.parse(rawScene);
  const { meta, buffer } = runNativeSync<NativeIamfMeta>('iamf', scene);
  return { ...meta, buffer };
}

export async function encodeIamfAsync(rawScene: IamfSceneInput): Promise<IamfEncodeResult> {
  const scene = iamfSceneSchema.parse(rawScene);
  const { meta, buffer } = await runNativeAsync<NativeIamfMeta>('iamf', scene);
  return { ...meta, buffer };
}

export function encodeAdmWav(rawScene: AdmInput): AdmResult {
  const scene = admSceneSchema.parse(rawScene);
  const { meta, buffer } = runNativeSync<NativeAdmMeta>('adm', scene);
  return { ...meta, buffer };
}

export async function encodeAdmAsync(rawScene: AdmInput): Promise<AdmResult> {
  const scene = admSceneSchema.parse(rawScene);
  const { meta, buffer } = await runNativeAsync<NativeAdmMeta>('adm', scene);
  return { ...meta, buffer };
}

export function renderBinauralWav(rawScene: BinauralInput): BinauralResult {
  const scene = binauralSceneSchema.parse(rawScene);
  const { meta, buffer } = runNativeSync<NativeBinauralMeta>('binaural', scene);
  return { ...meta, buffer };
}

export async function renderBinauralAsync(rawScene: BinauralInput): Promise<BinauralResult> {
  const scene = binauralSceneSchema.parse(rawScene);
  const { meta, buffer } = await runNativeAsync<NativeBinauralMeta>('binaural', scene);
  return { ...meta, buffer };
}

function readUleb128(buf: Buffer, offset: number): { value: number; nextOffset: number } {
  let value = 0;
  let shift = 0;
  let pos = offset;
  while (pos < buf.length && shift < 35) {
    const byte = buf[pos++];
    value |= (byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) {
      return { value: value >>> 0, nextOffset: pos };
    }
    shift += 7;
  }
  throw new Error('Malformed ULEB128 in IAMF stream');
}

/**
 * Inspects an ISO-BMFF IAMF v2.0.0 MP4 container and extracts box hierarchy and descriptor OBUs.
 */
export function parseIamfMp4(buffer: Buffer): ParsedIamfInfo {
  const topLevelBoxes: string[] = [];
  let majorBrand = '';
  const compatibleBrands: string[] = [];
  let hasIacb = false;
  let iacbConfigurationVersion = 0;
  const descriptorObuTypes: number[] = [];
  let mdatBytes = 0;
  let sampleCount = 0;

  const findChild = (buf: Buffer, start: number, end: number, target: string): { start: number; end: number } | null => {
    for (let pos = start; pos + 8 <= end; ) {
      const size = buf.readUInt32BE(pos);
      if (size < 8 || pos + size > end) break;
      const type = buf.toString('ascii', pos + 4, pos + 8);
      if (type === target) return { start: pos + 8, end: pos + size };
      pos += size;
    }
    return null;
  };

  for (let pos = 0; pos + 8 <= buffer.length; ) {
    const size = buffer.readUInt32BE(pos);
    if (size < 8 || pos + size > buffer.length) break;
    const type = buffer.toString('ascii', pos + 4, pos + 8);
    topLevelBoxes.push(type);
    const bodyStart = pos + 8;
    const bodyEnd = pos + size;

    if (type === 'ftyp' && bodyEnd - bodyStart >= 8) {
      majorBrand = buffer.toString('ascii', bodyStart, bodyStart + 4);
      for (let b = bodyStart + 8; b + 4 <= bodyEnd; b += 4) {
        compatibleBrands.push(buffer.toString('ascii', b, b + 4));
      }
    } else if (type === 'mdat') {
      mdatBytes = bodyEnd - bodyStart;
    } else if (type === 'moov') {
      const trak = findChild(buffer, bodyStart, bodyEnd, 'trak');
      const mdia = trak ? findChild(buffer, trak.start, trak.end, 'mdia') : null;
      const minf = mdia ? findChild(buffer, mdia.start, mdia.end, 'minf') : null;
      const stbl = minf ? findChild(buffer, minf.start, minf.end, 'stbl') : null;
      if (stbl) {
        const stsz = findChild(buffer, stbl.start, stbl.end, 'stsz');
        if (stsz && stsz.end - stsz.start >= 12) {
          sampleCount = buffer.readUInt32BE(stsz.start + 8);
        }
        const stsd = findChild(buffer, stbl.start, stbl.end, 'stsd');
        if (stsd && stsd.end - stsd.start >= 8) {
          const iamf = findChild(buffer, stsd.start + 8, stsd.end, 'iamf');
          if (iamf && iamf.end - iamf.start >= 28) {
            const iacb = findChild(buffer, iamf.start + 28, iamf.end, 'iacb');
            if (iacb && iacb.end - iacb.start >= 2) {
              hasIacb = true;
              iacbConfigurationVersion = buffer[iacb.start];
              const { value: obuSize, nextOffset } = readUleb128(buffer, iacb.start + 1);
              let cursor = nextOffset;
              const obuEnd = Math.min(iacb.end, nextOffset + obuSize);
              while (cursor < obuEnd) {
                const obuType = (buffer[cursor++] >> 3) & 0x1f;
                descriptorObuTypes.push(obuType);
                const len = readUleb128(buffer, cursor);
                cursor = len.nextOffset + len.value;
              }
            }
          }
        }
      }
    }
    pos += size;
  }

  return {
    majorBrand,
    compatibleBrands,
    topLevelBoxes,
    hasIacb,
    iacbConfigurationVersion,
    descriptorObuTypes,
    mdatBytes,
    sampleCount,
  };
}

/**
 * Inspects an ITU-R BS.2076 ADM BWF container (RF64/BW64/RIFF) and extracts ds64, chna, and axml chunks.
 */
export function parseAdmWav(buffer: Buffer): ParsedAdm {
  if (buffer.length < 12) {
    throw new Error('ADM BWF buffer is truncated');
  }
  const magic = buffer.toString('ascii', 0, 4);
  let hasDs64 = false;
  let hasBext = false;
  let bextBytes = 0;
  let hasFmt = false;
  let hasChna = false;
  let hasAxml = false;
  let hasData = false;
  let chnaTracks = 0;
  let chnaUids = 0;
  let axml = '';
  let ds64DataSize = 0;

  for (let off = 12; off + 8 <= buffer.length; ) {
    const id = buffer.toString('ascii', off, off + 4);
    const rawSize = buffer.readUInt32LE(off + 4);
    const size = id === 'data' && rawSize === 0xffffffff ? ds64DataSize : rawSize;
    const bodyStart = off + 8;
    const bodyEnd = bodyStart + size;
    if (bodyEnd > buffer.length) break;

    if (id === 'ds64' && size >= 24) {
      hasDs64 = true;
      ds64DataSize = Number(buffer.readBigUInt64LE(bodyStart + 8));
    } else if (id === 'bext') {
      hasBext = true;
      bextBytes = size;
    } else if (id === 'fmt ') {
      hasFmt = true;
    } else if (id === 'chna' && size >= 4) {
      hasChna = true;
      chnaTracks = buffer.readUInt16LE(bodyStart);
      chnaUids = buffer.readUInt16LE(bodyStart + 2);
    } else if (id === 'data') {
      hasData = true;
    } else if (id === 'axml') {
      hasAxml = true;
      axml = buffer.toString('utf8', bodyStart, bodyEnd);
    }
    off = bodyEnd + (size % 2);
  }

  return {
    magic,
    hasDs64,
    hasBext,
    bextBytes,
    hasFmt,
    hasChna,
    hasAxml,
    hasData,
    chnaTracks,
    chnaUids,
    axml,
  };
}
