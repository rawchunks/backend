import { createHash } from 'node:crypto';
import type { FastifyPluginAsync, FastifyReply, FastifyRequest } from 'fastify';
import { z } from 'zod';
import { runtime } from '../config.js';
import { sanitizeClientError } from '../broker/errors.js';
import { setCachedPeaks } from '../broker/wip.js';
import { startSampleScan } from '../checks/samples.js';
import { readSong, readUser } from '../databases/guard.js';
import { listLanes } from '../databases/dag.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong } from '../databases/takes.js';
import {
  classifyDagProvenance,
  isProvenanceConfigured,
  loadProvenanceMaterials,
  signAudioProvenance,
  type ProvenanceMetadata,
  type SignResult,
  type TemporalRegionOfInterest,
} from '../generation/provenance.js';
import {
  ADM_CONTAINERS,
  ADM_MAX_OBJECTS,
  BINAURAL_FILTERS,
  IAMF_MAX_OBJECTS,
  admSceneSchema,
  bedChannelCount,
  encodeAdmAsync,
  encodeIamfAsync,
  iamfCodecSchema,
  iamfLoudnessSchema,
  iamfProfileSchema,
  iamfSceneSchema,
  oarKeyframeSchema,
  resolveIamfProfile,
  type AdmInput,
  type Container,
  type IamfCodec,
  type IamfProfile,
  type IamfSceneInput,
} from '../export/iamf.js';
import { deriveWatermarkCode } from '../voice/service.js';
import { readAudio, uploadToR2 } from '../storage/r2.js';
import { decodeWave, extractPeaks, setInMemoryPeaks } from './audio.js';
import { buildC2paActions } from './c2pa.js';
import { assertSongAudioAllowed } from './dispatch.js';
import { canonicalUrl } from './lineage.js';
import { runDspTask } from './pool.js';
import { audioUrlSchema } from './schema.js';

const REMOTE_EXPORT_TIMEOUT_MS = 60_000;
const C2PA_WORKER_TIMEOUT_MS = 30_000;

async function signAudioProvenanceAsync(
  buffer: Buffer,
  mimeType: 'audio/wav' | 'audio/mp4',
  meta: ProvenanceMetadata,
): Promise<SignResult> {
  const materials = loadProvenanceMaterials();
  if (!materials) {
    throw Object.assign(new Error('Content provenance signing is not configured'), { statusCode: 503 });
  }
  const raw = await runDspTask<SignResult>(
    'c2pa',
    { audio: buffer, mimeType, meta, materials },
    () => signAudioProvenance(buffer, mimeType, meta, materials),
    C2PA_WORKER_TIMEOUT_MS,
  );
  if (!raw.signed) {
    throw Object.assign(new Error('Content provenance signing failed'), { statusCode: 503 });
  }
  const signedBuffer = Buffer.isBuffer(raw.buffer)
    ? raw.buffer
    : Buffer.from(
        (raw.buffer as Uint8Array).buffer,
        (raw.buffer as Uint8Array).byteOffset,
        (raw.buffer as Uint8Array).byteLength,
      );
  return {
    buffer: signedBuffer,
    signed: true,
    ...(raw.mode ? { mode: raw.mode } : {}),
    ...(raw.manifestBytes !== undefined ? { manifestBytes: raw.manifestBytes } : {}),
  };
}

const exportBedInputSchema = z
  .object({
    kind: z.enum(['stereo', '5.1', '7.1.4', 'hoa']).default('stereo'),
    order: z.union([z.literal(1), z.literal(2), z.literal(3)]).optional(),
    label: z.string().min(1).max(64).default('Bed'),
    gainDb: z.number().finite().min(-60).max(12).default(0),
    audioUrl: audioUrlSchema.optional(),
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

const exportObjectInputSchema = z.object({
  id: z.string().min(1).max(64),
  name: z.string().min(1).max(64),
  gainDb: z.number().finite().min(-60).max(12).default(0),
  azimuthDeg: z.number().finite().min(-180).max(180).default(0),
  elevationDeg: z.number().finite().min(-90).max(90).default(0),
  distance: z.number().finite().min(0.2).max(10).default(1.0),
  spread: z.number().finite().min(0).max(1).default(0),
  keyframes: z.array(oarKeyframeSchema).max(512).default([]),
  audioUrl: audioUrlSchema.optional(),
  audioBase64: z.string().min(1).optional(),
});

export const iamfExportRequestSchema = z
  .object({
    songId: z.string().min(1),
    title: z.string().min(1).max(128).optional(),
    format: z.enum(['iamf', 'adm-bwf']).default('iamf'),
    profile: iamfProfileSchema.optional(),
    codec: iamfCodecSchema.default('lpcm'),
    container: z.enum(ADM_CONTAINERS).default('riff'),
    filterProfile: z.enum(BINAURAL_FILTERS).default('direct'),
    sampleRate: z.union([z.literal(44100), z.literal(48000), z.literal(96000)]).default(48000),
    bitDepth: z.union([z.literal(16), z.literal(24), z.literal(32)]).default(24),
    durationSec: z.number().finite().positive().max(600).optional(),
    bed: exportBedInputSchema.default({ kind: 'stereo', label: 'Stereo Bed', gainDb: 0 }),
    objects: z.array(exportObjectInputSchema).max(ADM_MAX_OBJECTS).default([]),
    loudness: iamfLoudnessSchema.optional(),
  })
  .superRefine((req, ctx) => {
    if (req.format === 'iamf' && req.bitDepth === 32) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['bitDepth'],
        message: 'IAMF export supports 16 or 24 bitDepth',
      });
    }
    if (req.format === 'iamf' && req.objects.length > IAMF_MAX_OBJECTS) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['objects'],
        message: `IAMF export supports at most ${IAMF_MAX_OBJECTS} spatial objects (28 channels total)`,
      });
    }
  });

export const admExportRequestSchema = z.object({
  songId: z.string().min(1),
  title: z.string().min(1).max(128).optional(),
  sampleRate: z.union([z.literal(44100), z.literal(48000), z.literal(96000)]).default(48000),
  bitDepth: z.union([z.literal(16), z.literal(24), z.literal(32)]).default(24),
  container: z.enum(ADM_CONTAINERS).default('riff'),
  filterProfile: z.enum(BINAURAL_FILTERS).default('direct'),
  durationSec: z.number().finite().positive().max(600).optional(),
  bed: exportBedInputSchema.default({ kind: 'stereo', label: 'Stereo Bed', gainDb: 0 }),
  objects: z.array(exportObjectInputSchema).max(ADM_MAX_OBJECTS).default([]),
  loudness: iamfLoudnessSchema.optional(),
});

export type IamfExportRequest = z.infer<typeof iamfExportRequestSchema>;
export type AdmExportRequest = z.infer<typeof admExportRequestSchema>;

export interface IamfExportResponse {
  url: string;
  format: 'iamf-v2.0.0';
  profile: IamfProfile;
  codec: IamfCodec;
  channels: number;
  objectCount: number;
  bytes: number;
  durationSec: number;
  sha256: string;
  c2paSigned: boolean;
}

export interface AdmExportResponse {
  url: string;
  format: 'adm-bwf';
  container: Container;
  channels: number;
  objectCount: number;
  bitDepth: 16 | 24 | 32;
  bytes: number;
  durationSec: number;
  axmlBytes: number;
  chnaTracks: number;
  sha256: string;
  c2paSigned: boolean;
}

function isWavBuffer(buf: Buffer): boolean {
  if (buf.length < 12) return false;
  const magic = buf.toString('ascii', 0, 4);
  return (magic === 'RIFF' || magic === 'RF64' || magic === 'BW64') && buf.toString('ascii', 8, 12) === 'WAVE';
}

function collectExportRegions(params: {
  songOrigin: string | null;
  lanes: Awaited<ReturnType<typeof listLanes>>;
  takes: Awaited<ReturnType<typeof listTakesBySong>>;
  durationSec: number;
}): TemporalRegionOfInterest[] {
  const assertion = buildC2paActions({
    songOrigin: params.songOrigin,
    lanes: params.lanes,
    takes: params.takes,
    totalDurationSec: params.durationSec > 0 ? params.durationSec : null,
  });
  const out: TemporalRegionOfInterest[] = [];
  for (const act of assertion.data.actions) {
    if (!Array.isArray(act.regionsOfInterest)) continue;
    for (const roi of act.regionsOfInterest) {
      out.push({
        region: roi.region.map((rng) => ({
          type: 'temporal',
          time: { type: 'npt', start: rng.time.start, end: rng.time.end },
        })),
        role: roi.role,
        type: roi.role,
        description: roi.description,
      });
    }
  }
  return out;
}

async function resolveStemWavBase64(params: {
  rawUrl?: string;
  audioBase64?: string;
  songId: string;
  userAddress: string;
  knownUrls: ReadonlySet<string>;
}): Promise<string | undefined> {
  if (params.rawUrl) {
    const allowedUrl = await assertSongAudioAllowed({
      rawUrl: params.rawUrl,
      songId: params.songId,
      knownUrls: params.knownUrls,
      purpose: 'mix',
    });
    const { buffer } = await readAudio(allowedUrl);
    const wav = isWavBuffer(buffer) ? buffer : await decodeWave(buffer);
    return wav.toString('base64');
  }
  if (params.audioBase64) {
    const rawBuffer = Buffer.from(params.audioBase64, 'base64');
    if (rawBuffer.byteLength < 44) {
      throw Object.assign(new Error('Inline audioBase64 must contain valid audio bytes'), { statusCode: 400 });
    }
    const { scan } = await startSampleScan({
      kind: 'chunk',
      creator: params.userAddress,
      songId: params.songId,
      buffer: rawBuffer,
      contentType: isWavBuffer(rawBuffer) ? 'audio/wav' : 'application/octet-stream',
    });
    if (scan.status === 'pending' || scan.status === 'processing') {
      throw Object.assign(new Error('Inline audio copyright scan is still processing'), { statusCode: 202 });
    }
    if (scan.status !== 'ready' || (scan.risk !== 'clear' && scan.risk !== 'exempt')) {
      throw Object.assign(new Error('Inline audio did not clear copyright verification'), { statusCode: 403 });
    }
    const wav = isWavBuffer(rawBuffer) ? rawBuffer : await decodeWave(rawBuffer);
    return wav.toString('base64');
  }
  return undefined;
}

async function encodeViaRemoteService(
  exportApiUrl: string,
  scene: IamfSceneInput,
): Promise<{
  buffer: Buffer;
  profile: IamfProfile;
  codec: IamfCodec;
  channels: number;
  objectCount: number;
  durationSec: number;
  sha256: string;
}> {
  const apiKey = process.env.ACESTEP_API_KEY?.trim() || '';
  if (!apiKey) {
    throw Object.assign(new Error('Spatial export service authentication is not configured'), { statusCode: 503 });
  }

  const parsedScene = iamfSceneSchema.parse(scene);
  const channels = bedChannelCount(parsedScene.bed) + parsedScene.objects.length;
  const fallbackProfile = resolveIamfProfile(channels, parsedScene.profile);

  const response = await fetch(`${exportApiUrl}/v1/export/iamf`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify(parsedScene),
    signal: AbortSignal.timeout(REMOTE_EXPORT_TIMEOUT_MS),
  });

  if (!response.ok) {
    let detail = `Spatial export service returned HTTP ${response.status}`;
    try {
      const errJson = (await response.json()) as { error?: unknown };
      if (typeof errJson?.error === 'string' && errJson.error.trim()) {
        detail = errJson.error.trim();
      }
    } catch (parseErr) {
      console.warn('[ExportEditingRoutes] Non-JSON error response from spatial export service:', parseErr);
    }
    throw Object.assign(new Error(detail), {
      statusCode: response.status >= 400 && response.status < 500 ? response.status : 502,
    });
  }

  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length < 12 || buffer.toString('ascii', 4, 8) !== 'ftyp') {
    throw Object.assign(new Error('Spatial export service returned invalid MP4 container'), { statusCode: 502 });
  }

  const headerProfile = response.headers.get('x-iamf-profile');
  const profile: IamfProfile =
    headerProfile === 'Base-Advanced' || headerProfile === 'Advanced-2' ? headerProfile : fallbackProfile;
  const headerCodec = response.headers.get('x-iamf-codec');
  const codec: IamfCodec =
    headerCodec === 'lpcm' || headerCodec === 'flac' || headerCodec === 'opus' ? headerCodec : parsedScene.codec;
  const headerDuration = Number(response.headers.get('x-iamf-duration'));
  const durationSec = Number.isFinite(headerDuration) && headerDuration > 0 ? headerDuration : parsedScene.durationSec ?? 0;
  const sha256 = createHash('sha256').update(buffer).digest('hex');

  return {
    buffer,
    profile,
    codec,
    channels,
    objectCount: parsedScene.objects.length,
    durationSec,
    sha256,
  };
}

async function encodeAdmViaRemoteService(
  exportApiUrl: string,
  scene: AdmInput,
): Promise<{
  buffer: Buffer;
  container: Container;
  channels: number;
  objectCount: number;
  bitDepth: 16 | 24 | 32;
  durationSec: number;
  axmlBytes: number;
  chnaTracks: number;
  sha256: string;
}> {
  const apiKey = process.env.ACESTEP_API_KEY?.trim() || '';
  if (!apiKey) {
    throw Object.assign(new Error('Spatial export service authentication is not configured'), { statusCode: 503 });
  }

  const parsedScene = admSceneSchema.parse(scene);
  const channels = bedChannelCount(parsedScene.bed) + parsedScene.objects.length;

  const response = await fetch(`${exportApiUrl}/v1/export/adm`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify(parsedScene),
    signal: AbortSignal.timeout(REMOTE_EXPORT_TIMEOUT_MS),
  });

  if (!response.ok) {
    let detail = `Spatial export service returned HTTP ${response.status}`;
    try {
      const errJson = (await response.json()) as { error?: unknown };
      if (typeof errJson?.error === 'string' && errJson.error.trim()) {
        detail = errJson.error.trim();
      }
    } catch (parseErr) {
      console.warn('[ExportEditingRoutes] Non-JSON error response from ADM export service:', parseErr);
    }
    throw Object.assign(new Error(detail), {
      statusCode: response.status >= 400 && response.status < 500 ? response.status : 502,
    });
  }

  const buffer = Buffer.from(await response.arrayBuffer());
  if (!isWavBuffer(buffer)) {
    throw Object.assign(new Error('Spatial export service returned invalid ADM BWF WAV container'), { statusCode: 502 });
  }

  const headerContainer = response.headers.get('x-adm-container');
  const container: Container =
    headerContainer === 'rf64' || headerContainer === 'bw64' || headerContainer === 'riff'
      ? headerContainer
      : parsedScene.container;
  const headerDuration = Number(response.headers.get('x-adm-duration'));
  const durationSec = Number.isFinite(headerDuration) && headerDuration > 0 ? headerDuration : parsedScene.durationSec ?? 0;
  const headerAxmlBytes = Number(response.headers.get('x-adm-axml-bytes'));
  const axmlBytes = Number.isFinite(headerAxmlBytes) && headerAxmlBytes >= 0 ? headerAxmlBytes : 0;
  const headerChnaTracks = Number(response.headers.get('x-adm-chna-tracks'));
  const chnaTracks = Number.isFinite(headerChnaTracks) && headerChnaTracks > 0 ? headerChnaTracks : channels;
  const sha256 = createHash('sha256').update(buffer).digest('hex');

  return {
    buffer,
    container,
    channels,
    objectCount: parsedScene.objects.length,
    bitDepth: parsedScene.bitDepth,
    durationSec,
    axmlBytes,
    chnaTracks,
    sha256,
  };
}

export const exportEditingRoutes: FastifyPluginAsync = async (fastify) => {
  const executeAdmExport = async (
    request: FastifyRequest,
    reply: FastifyReply,
    parsed: AdmExportRequest,
  ): Promise<FastifyReply> => {
    const { song, userAddress } = await readSong(request, parsed.songId, { allowRole: 'viewer' });

    // Validate spatial channel constraints BEFORE loading audio
    admSceneSchema.parse({
      title: parsed.title || song.title || 'Spatial Mix',
      sampleRate: parsed.sampleRate,
      bitDepth: parsed.bitDepth,
      container: parsed.container,
      filterProfile: parsed.filterProfile,
      durationSec: parsed.durationSec,
      loudness: parsed.loudness,
      bed: {
        kind: parsed.bed.kind,
        ...(parsed.bed.order !== undefined ? { order: parsed.bed.order } : {}),
        label: parsed.bed.label,
        gainDb: parsed.bed.gainDb,
      },
      objects: parsed.objects.map((obj) => ({
        id: obj.id,
        name: obj.name,
        gainDb: obj.gainDb,
        azimuthDeg: obj.azimuthDeg,
        elevationDeg: obj.elevationDeg,
        distance: obj.distance,
        spread: obj.spread,
        keyframes: obj.keyframes,
      })),
    });

    const [stems, takes] = await Promise.all([
      listStemsBySong(song.id),
      listTakesBySong(song.id),
    ]);
    const knownUrls = new Set<string>(
      [song.url, ...stems.map((s) => s.url), ...takes.map((t) => t.url)]
        .filter((u): u is string => typeof u === 'string' && u.length > 0)
        .map(canonicalUrl),
    );

    const bedSourceUrl =
      parsed.bed.audioUrl ?? (!parsed.bed.audioBase64 && parsed.objects.length === 0 && song.url ? song.url : undefined);

    const [bedAudioBase64, objectAudioBase64s] = await Promise.all([
      resolveStemWavBase64({
        rawUrl: bedSourceUrl,
        audioBase64: parsed.bed.audioBase64,
        songId: song.id,
        userAddress,
        knownUrls,
      }),
      Promise.all(
        parsed.objects.map((obj) =>
          resolveStemWavBase64({
            rawUrl: obj.audioUrl,
            audioBase64: obj.audioBase64,
            songId: song.id,
            userAddress,
            knownUrls,
          }),
        ),
      ),
    ]);

    const validatedScene = admSceneSchema.parse({
      title: parsed.title || song.title || 'Spatial Mix',
      sampleRate: parsed.sampleRate,
      bitDepth: parsed.bitDepth,
      container: parsed.container,
      filterProfile: parsed.filterProfile,
      durationSec: parsed.durationSec,
      loudness: parsed.loudness,
      bed: {
        kind: parsed.bed.kind,
        ...(parsed.bed.order !== undefined ? { order: parsed.bed.order } : {}),
        label: parsed.bed.label,
        gainDb: parsed.bed.gainDb,
        ...(bedAudioBase64 ? { audioBase64: bedAudioBase64 } : {}),
      },
      objects: parsed.objects.map((obj, idx) => ({
        id: obj.id,
        name: obj.name,
        gainDb: obj.gainDb,
        azimuthDeg: obj.azimuthDeg,
        elevationDeg: obj.elevationDeg,
        distance: obj.distance,
        spread: obj.spread,
        keyframes: obj.keyframes,
        ...(objectAudioBase64s[idx] ? { audioBase64: objectAudioBase64s[idx] } : {}),
      })),
    });

    const exportApiUrl = process.env.EXPORT_API_URL?.trim().replace(/\/+$/, '');
    const encoded = exportApiUrl
      ? await encodeAdmViaRemoteService(exportApiUrl, validatedScene)
      : await encodeAdmAsync(validatedScene);

    let finalBuffer = encoded.buffer;
    let finalSha256 = encoded.sha256;
    let c2paSigned = false;
    if (!isProvenanceConfigured() && runtime.requireProvenanceSigning) {
      throw Object.assign(new Error('Content provenance signing is not configured'), { statusCode: 503 });
    }
    if (isProvenanceConfigured()) {
      const lanes = await listLanes(song.id);
      const songOrigin = (song as { origin?: string | null }).origin ?? null;
      const dag = classifyDagProvenance({ songOrigin, lanes, takes });
      const regionsOfInterest = collectExportRegions({
        songOrigin,
        lanes,
        takes,
        durationSec: encoded.durationSec,
      });
      const exportWatermarkCode =
        dag.classification === 'human'
          ? null
          : dag.ingredients.find((ing) => ing.origin !== 'human' && typeof ing.watermarkCode === 'number')
              ?.watermarkCode ?? deriveWatermarkCode(song.id);
      try {
        const signed = await signAudioProvenanceAsync(finalBuffer, 'audio/wav', {
          songId: song.id,
          title: validatedScene.title,
          origin: 'exported',
          watermarkCode: exportWatermarkCode,
          digitalSourceType: dag.digitalSourceType,
          ingredients: dag.ingredients,
          ...(regionsOfInterest.length > 0 ? { regionsOfInterest } : {}),
          action: 'c2pa.transcoded',
        });
        finalBuffer = signed.buffer;
        finalSha256 = createHash('sha256').update(finalBuffer).digest('hex');
        c2paSigned = true;
      } catch (signErr) {
        request.log.error({ err: signErr, songId: song.id }, '[ExportEditingRoutes] C2PA signing failed for ADM BWF WAV container');
        throw signErr;
      }
    }

    const hash = finalSha256.slice(0, 32);
    const url = await uploadToR2('versions', `exports/${song.id}/${hash}.wav`, finalBuffer, 'audio/wav');
    void extractPeaks(finalBuffer, 512)
      .then(async (peaks) => {
        setInMemoryPeaks(url, peaks, 512);
        await setCachedPeaks(url, peaks, 512);
      })
      .catch((peaksErr) => {
        request.log.warn(
          { err: peaksErr, songId: song.id, url },
          '[ExportEditingRoutes] Failed to pre-warm export waveform peaks',
        );
      });

    const response: AdmExportResponse = {
      url,
      format: 'adm-bwf',
      container: encoded.container,
      channels: encoded.channels,
      objectCount: encoded.objectCount,
      bitDepth: encoded.bitDepth,
      bytes: finalBuffer.length,
      durationSec: encoded.durationSec,
      axmlBytes: encoded.axmlBytes,
      chnaTracks: encoded.chnaTracks,
      sha256: finalSha256,
      c2paSigned,
    };
    return reply.status(200).send(response);
  };

  fastify.post('/export/adm', { config: { rateLimit: { max: 20, timeWindow: '1 minute' } } }, async (request, reply) => {
    try {
      readUser(request);
      const parsed = admExportRequestSchema.parse(request.body);
      return await executeAdmExport(request, reply, parsed);
    } catch (err: unknown) {
      if (reply.sent) return;
      if (err instanceof z.ZodError) {
        return reply.status(400).send({
          error: err.issues[0]?.message || 'Invalid ADM BWF spatial export request',
        });
      }
      const status =
        typeof (err as { statusCode?: unknown })?.statusCode === 'number'
          ? (err as { statusCode: number }).statusCode
          : 500;
      if (status >= 500) {
        request.log.error(err, '[ExportEditingRoutes] ADM BWF export failed');
      }
      return reply.status(status).send({
        error: sanitizeClientError(err, 'Spatial ADM BWF export failed'),
      });
    }
  });

  fastify.post('/export/iamf', { config: { rateLimit: { max: 20, timeWindow: '1 minute' } } }, async (request, reply) => {
    try {
      readUser(request);
      const parsed = iamfExportRequestSchema.parse(request.body);
      if (parsed.format === 'adm-bwf') {
        return await executeAdmExport(request, reply, {
          songId: parsed.songId,
          title: parsed.title,
          sampleRate: parsed.sampleRate,
          bitDepth: parsed.bitDepth,
          container: parsed.container,
          filterProfile: parsed.filterProfile,
          durationSec: parsed.durationSec,
          bed: parsed.bed,
          objects: parsed.objects,
          loudness: parsed.loudness,
        });
      }

      const { song, userAddress } = await readSong(request, parsed.songId, { allowRole: 'viewer' });

      // Validate channel limits & profile constraints BEFORE loading audio
      iamfSceneSchema.parse({
        title: parsed.title || song.title || 'Spatial Mix',
        profile: parsed.profile,
        codec: parsed.codec,
        sampleRate: parsed.sampleRate,
        bitDepth: parsed.bitDepth as 16 | 24,
        durationSec: parsed.durationSec,
        loudness: parsed.loudness,
        bed: {
          kind: parsed.bed.kind,
          ...(parsed.bed.order !== undefined ? { order: parsed.bed.order } : {}),
          label: parsed.bed.label,
          gainDb: parsed.bed.gainDb,
        },
        objects: parsed.objects.map((obj) => ({
          id: obj.id,
          name: obj.name,
          gainDb: obj.gainDb,
          azimuthDeg: obj.azimuthDeg,
          elevationDeg: obj.elevationDeg,
          distance: obj.distance,
          spread: obj.spread,
          keyframes: obj.keyframes,
        })),
      });

      const [stems, takes] = await Promise.all([
        listStemsBySong(song.id),
        listTakesBySong(song.id),
      ]);
      const knownUrls = new Set<string>(
        [song.url, ...stems.map((s) => s.url), ...takes.map((t) => t.url)]
          .filter((u): u is string => typeof u === 'string' && u.length > 0)
          .map(canonicalUrl),
      );

      const bedSourceUrl =
        parsed.bed.audioUrl ?? (!parsed.bed.audioBase64 && parsed.objects.length === 0 && song.url ? song.url : undefined);

      const [bedAudioBase64, objectAudioBase64s] = await Promise.all([
        resolveStemWavBase64({
          rawUrl: bedSourceUrl,
          audioBase64: parsed.bed.audioBase64,
          songId: song.id,
          userAddress,
          knownUrls,
        }),
        Promise.all(
          parsed.objects.map((obj) =>
            resolveStemWavBase64({
              rawUrl: obj.audioUrl,
              audioBase64: obj.audioBase64,
              songId: song.id,
              userAddress,
              knownUrls,
            }),
          ),
        ),
      ]);

      const sceneInput: IamfSceneInput = {
        title: parsed.title || song.title || 'Spatial Mix',
        profile: parsed.profile,
        codec: parsed.codec,
        sampleRate: parsed.sampleRate,
        bitDepth: parsed.bitDepth as 16 | 24,
        durationSec: parsed.durationSec,
        loudness: parsed.loudness,
        bed: {
          kind: parsed.bed.kind,
          ...(parsed.bed.order !== undefined ? { order: parsed.bed.order } : {}),
          label: parsed.bed.label,
          gainDb: parsed.bed.gainDb,
          ...(bedAudioBase64 ? { audioBase64: bedAudioBase64 } : {}),
        },
        objects: parsed.objects.map((obj, idx) => ({
          id: obj.id,
          name: obj.name,
          gainDb: obj.gainDb,
          azimuthDeg: obj.azimuthDeg,
          elevationDeg: obj.elevationDeg,
          distance: obj.distance,
          spread: obj.spread,
          keyframes: obj.keyframes,
          ...(objectAudioBase64s[idx] ? { audioBase64: objectAudioBase64s[idx] } : {}),
        })),
      };

      const validatedScene = iamfSceneSchema.parse(sceneInput);

      const exportApiUrl = process.env.EXPORT_API_URL?.trim().replace(/\/+$/, '');

      const encoded = exportApiUrl
        ? await encodeViaRemoteService(exportApiUrl, validatedScene)
        : await encodeIamfAsync(validatedScene);

      let finalBuffer = encoded.buffer;
      let finalSha256 = encoded.sha256;
      let c2paSigned = false;
      if (!isProvenanceConfigured() && runtime.requireProvenanceSigning) {
        throw Object.assign(new Error('Content provenance signing is not configured'), { statusCode: 503 });
      }
      if (isProvenanceConfigured()) {
        const lanes = await listLanes(song.id);
        const songOrigin = (song as { origin?: string | null }).origin ?? null;
        const dag = classifyDagProvenance({ songOrigin, lanes, takes });
        const regionsOfInterest = collectExportRegions({
          songOrigin,
          lanes,
          takes,
          durationSec: encoded.durationSec,
        });
        const exportWatermarkCode =
          dag.classification === 'human'
            ? null
            : dag.ingredients.find((ing) => ing.origin !== 'human' && typeof ing.watermarkCode === 'number')
                ?.watermarkCode ?? deriveWatermarkCode(song.id);
        try {
          const signed = await signAudioProvenanceAsync(finalBuffer, 'audio/mp4', {
            songId: song.id,
            title: validatedScene.title,
            origin: 'exported',
            watermarkCode: exportWatermarkCode,
            digitalSourceType: dag.digitalSourceType,
            ingredients: dag.ingredients,
            ...(regionsOfInterest.length > 0 ? { regionsOfInterest } : {}),
            action: 'c2pa.transcoded',
          });
          finalBuffer = signed.buffer;
          finalSha256 = createHash('sha256').update(finalBuffer).digest('hex');
          c2paSigned = true;
        } catch (signErr) {
          request.log.error({ err: signErr, songId: song.id }, '[ExportEditingRoutes] C2PA signing failed for IAMF MP4 container');
          throw signErr;
        }
      }

      const hash = finalSha256.slice(0, 32);
      const url = await uploadToR2('versions', `exports/${song.id}/${hash}.mp4`, finalBuffer, 'audio/mp4');

      const response: IamfExportResponse = {
        url,
        format: 'iamf-v2.0.0',
        profile: encoded.profile,
        codec: encoded.codec,
        channels: encoded.channels,
        objectCount: encoded.objectCount,
        bytes: finalBuffer.length,
        durationSec: encoded.durationSec,
        sha256: finalSha256,
        c2paSigned,
      };
      return reply.status(200).send(response);
    } catch (err: unknown) {
      if (reply.sent) return;
      if (err instanceof z.ZodError) {
        return reply.status(400).send({
          error: err.issues[0]?.message || 'Invalid IAMF spatial export request',
        });
      }
      const status =
        typeof (err as { statusCode?: unknown })?.statusCode === 'number'
          ? (err as { statusCode: number }).statusCode
          : 500;
      if (status >= 500) {
        request.log.error(err, '[ExportEditingRoutes] IAMF export failed');
      }
      return reply.status(status).send({
        error: sanitizeClientError(err, 'Spatial IAMF export failed'),
      });
    }
  });
};
