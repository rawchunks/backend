import { createHash } from 'node:crypto';
import type { FastifyPluginAsync } from 'fastify';
import type { MultipartFile } from '@fastify/multipart';
import { z } from 'zod';
import { sanitizeClientError } from '../broker/errors.js';
import { getBlob, hasSongBlob, listBranches, listLanes, listSnapshots } from '../databases/dag.js';
import { readSong, readUser } from '../databases/guard.js';
import { isPublicInMode } from '../databases/market.js';
import { getSongById } from '../databases/songs.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong } from '../databases/takes.js';
import {
  classifyDagProvenance,
  getRootCertPem,
  isEmbeddableAudioMime,
  loadProvenanceMaterials,
  readProvenance,
  signAudioProvenance,
  type ProvenanceMetadata,
  type ProvenanceReading,
  type SignMode,
  type SignResult,
  type TemporalRegionOfInterest,
} from '../generation/provenance.js';
import { blake3Hex, getChunk } from '../storage/chunks.js';
import { readAudio } from '../storage/r2.js';
import { detectWatermark, isVerifyConfigured, type WatermarkResult } from '../voice/client.js';
import { deriveWatermarkCode } from '../voice/service.js';
import { buildC2paActions } from './c2pa.js';
import { buildDisclosure, renderDisclosureJsonLd, renderDisclosureXml } from './disclosure.js';
import { canonicalUrl } from './lineage.js';
import { runDspTask } from './pool.js';

const MAX_VERIFY_AUDIO_BYTES = 64 * 1024 * 1024;
const MAX_VERIFY_SIDECAR_BYTES = 2 * 1024 * 1024;
const MAX_EXPORT_SIGN_BYTES = 250 * 1024 * 1024;
const MAX_CONCURRENT_VERIFY = 4;
const MAX_CONCURRENT_VERIFY_QUEUE = 8;
const C2PA_VERIFY_TIMEOUT_MS = 30_000;
const C2PA_SIGN_TIMEOUT_MS = 45_000;

const EXT_TO_MIME: Readonly<Record<string, string>> = {
  wav: 'audio/wav',
  flac: 'audio/flac',
  mp3: 'audio/mpeg',
  mp4: 'audio/mp4',
  m4a: 'audio/m4a',
  aac: 'audio/aac',
  opus: 'audio/opus',
  ogg: 'audio/ogg',
  webm: 'audio/webm',
};

const MIME_TO_EXT: Readonly<Record<string, string>> = {
  'audio/wav': 'wav',
  'audio/x-wav': 'wav',
  'audio/wave': 'wav',
  'audio/flac': 'flac',
  'audio/x-flac': 'flac',
  'audio/mpeg': 'mp3',
  'audio/mp3': 'mp3',
  'audio/mp4': 'm4a',
  'audio/m4a': 'm4a',
  'audio/aac': 'm4a',
  'audio/ogg': 'ogg',
  'audio/opus': 'ogg',
  'audio/webm': 'webm',
};

export function detectAudioContainer(buf: Buffer | null | undefined): { mime: string; ext: string } | null {
  if (!buf || buf.byteLength < 4) return null;
  if (
    buf.byteLength >= 12 &&
    buf.toString('ascii', 0, 4) === 'RIFF' &&
    buf.toString('ascii', 8, 12) === 'WAVE'
  ) {
    return { mime: 'audio/wav', ext: 'wav' };
  }
  if (buf.toString('ascii', 0, 4) === 'fLaC') {
    return { mime: 'audio/flac', ext: 'flac' };
  }
  if (buf.byteLength >= 3 && buf[0] === 0x49 && buf[1] === 0x44 && buf[2] === 0x33) {
    if (buf.byteLength >= 10 && ((buf[6] | buf[7] | buf[8] | buf[9]) & 0x80) === 0) {
      const id3Len =
        10 +
        (((buf[6] & 0x7f) << 21) |
          ((buf[7] & 0x7f) << 14) |
          ((buf[8] & 0x7f) << 7) |
          (buf[9] & 0x7f)) +
        (buf[5] & 0x10 ? 10 : 0);
      if (buf.byteLength >= id3Len + 4 && buf.subarray(id3Len, id3Len + 4).toString('ascii') === 'fLaC') {
        return { mime: 'audio/flac', ext: 'flac' };
      }
    }
    return { mime: 'audio/mpeg', ext: 'mp3' };
  }
  if (
    buf[0] === 0xff &&
    (buf[1] & 0xe0) === 0xe0 &&
    (buf[1] & 0x06) !== 0 &&
    (buf[2] & 0xf0) !== 0xf0 &&
    (buf[2] & 0x0c) !== 0x0c
  ) {
    return { mime: 'audio/mpeg', ext: 'mp3' };
  }
  if (buf.byteLength >= 12 && buf.toString('ascii', 4, 8) === 'ftyp') {
    return { mime: 'audio/mp4', ext: 'm4a' };
  }
  if (buf.toString('ascii', 0, 4) === 'OggS') {
    return { mime: 'audio/ogg', ext: 'ogg' };
  }
  if (buf.readUInt32BE(0) === 0x1a45dfa3) {
    return { mime: 'audio/webm', ext: 'webm' };
  }
  return null;
}

function mimeToExtension(mimeType: string): string {
  const clean = mimeType.split(';')[0]?.trim().toLowerCase() ?? '';
  return MIME_TO_EXT[clean] ?? 'wav';
}

const verifyJsonSchema = z.object({
  audioBase64: z.string().min(1),
  mimeType: z.string().min(1).max(128).optional(),
  sidecarBase64: z.string().min(1).optional(),
});

const signJsonSchema = z.object({
  songId: z.string().min(1),
  blobHash: z.string().regex(/^[a-f0-9]{64}$/i).optional(),
  sourceUrl: z.string().url().optional(),
  title: z.string().max(200).optional(),
  format: z.string().max(16).optional(),
  mode: z.enum(['auto', 'embedded', 'sidecar']).default('auto'),
});

const disclosureQuerySchema = z.object({
  format: z.enum(['json', 'xml', 'jsonld']).default('json'),
  branchId: z.string().min(1).optional(),
});

class ConcurrencyGate {
  private active = 0;
  private readonly queue: Array<() => void> = [];

  constructor(
    private readonly limit: number,
    private readonly maxQueue: number,
  ) {}

  async run<T>(fn: () => Promise<T>): Promise<T> {
    if (this.active >= this.limit) {
      if (this.queue.length >= this.maxQueue) {
        throw Object.assign(new Error('Verification service is busy; retry shortly'), { statusCode: 503 });
      }
      await new Promise<void>((resolve) => {
        this.queue.push(resolve);
      });
    }
    this.active += 1;
    try {
      return await fn();
    } finally {
      this.active -= 1;
      const next = this.queue.shift();
      if (next) next();
    }
  }
}

const verifyGate = new ConcurrencyGate(MAX_CONCURRENT_VERIFY, MAX_CONCURRENT_VERIFY_QUEUE);

function inferAudioMime(mimeType?: string, filename?: string, buffer?: Buffer | null): string {
  const detected = detectAudioContainer(buffer);
  if (detected) return detected.mime;
  const cleanMime = mimeType?.split(';')[0]?.trim().toLowerCase();
  if (cleanMime && cleanMime.startsWith('audio/')) {
    return cleanMime;
  }
  if (filename) {
    const dot = filename.lastIndexOf('.');
    if (dot >= 0) {
      const ext = filename.slice(dot + 1).toLowerCase();
      if (EXT_TO_MIME[ext]) return EXT_TO_MIME[ext];
    }
  }
  return cleanMime || 'audio/wav';
}

function safeDownloadStem(value: string): string {
  let out = '';
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    const ok =
      (c >= 48 && c <= 57) ||
      (c >= 65 && c <= 90) ||
      (c >= 97 && c <= 122) ||
      c === 45 ||
      c === 46 ||
      c === 95;
    out += ok ? value[i] : '_';
  }
  return out.slice(0, 96) || 'export';
}

function decodeBase64Payload(raw: string, maxBytes: number, label: string): Buffer {
  const trimmed = raw.trim();
  const comma = trimmed.startsWith('data:') ? trimmed.indexOf(',') : -1;
  const b64 = comma >= 0 ? trimmed.slice(comma + 1).trim() : trimmed;
  if (!b64) {
    throw Object.assign(new Error(`${label} payload is empty`), { statusCode: 400 });
  }
  if (Math.floor((b64.length * 3) / 4) > maxBytes + 4) {
    throw Object.assign(new Error(`${label} exceeds maximum allowed size`), { statusCode: 413 });
  }
  const buf = Buffer.from(b64, 'base64');
  if (!buf.byteLength) {
    throw Object.assign(new Error(`${label} payload is empty`), { statusCode: 400 });
  }
  if (buf.byteLength > maxBytes) {
    throw Object.assign(new Error(`${label} exceeds maximum allowed size`), { statusCode: 413 });
  }
  return buf;
}

function toNodeBuffer(value: Buffer | Uint8Array): Buffer {
  if (Buffer.isBuffer(value)) return value;
  return Buffer.from(value.buffer, value.byteOffset, value.byteLength);
}

async function verifyProvenanceOffThread(
  audio: Buffer,
  mimeType: string,
  sidecar: Buffer | null,
): Promise<ProvenanceReading | null> {
  const rootCertPem = getRootCertPem();
  return runDspTask<ProvenanceReading | null>(
    'c2paVerify',
    {
      audio,
      mimeType,
      rootCertPem,
      ...(sidecar ? { sidecar } : {}),
    },
    () => readProvenance(audio, mimeType, rootCertPem, sidecar),
    C2PA_VERIFY_TIMEOUT_MS,
  );
}

async function signExportOffThread(
  audio: Buffer,
  mimeType: string,
  meta: ProvenanceMetadata,
  mode: SignMode,
): Promise<SignResult> {
  const materials = loadProvenanceMaterials();
  if (!materials) {
    throw Object.assign(new Error('Content provenance signing is not configured'), { statusCode: 503 });
  }
  const raw = await runDspTask<SignResult>(
    'c2pa',
    { audio, mimeType, meta, materials, mode },
    () => signAudioProvenance(audio, mimeType, meta, materials, { mode }),
    C2PA_SIGN_TIMEOUT_MS,
  );
  if (!raw.signed) {
    throw Object.assign(new Error('Content provenance signing did not produce a signed manifest'), {
      statusCode: 503,
    });
  }
  return {
    buffer: toNodeBuffer(raw.buffer),
    signed: true,
    mode: raw.mode ?? (raw.sidecar ? 'sidecar' : 'embedded'),
    ...(raw.sidecar ? { sidecar: toNodeBuffer(raw.sidecar) } : {}),
    ...(raw.manifestBytes !== undefined ? { manifestBytes: raw.manifestBytes } : {}),
  };
}

async function assembleSongDisclosure(songId: string, song: NonNullable<Awaited<ReturnType<typeof getSongById>>>, branchId?: string) {
  const branches = await listBranches(songId);
  const activeBranch =
    (branchId ? branches.find((b) => b.id === branchId) : null) ??
    branches.find((b) => b.is_active) ??
    branches[0] ??
    null;

  const [snapshots, lanes, takes] = await Promise.all([
    listSnapshots(songId, { branchId: activeBranch?.id, limit: 30 }),
    listLanes(songId, activeBranch?.id),
    listTakesBySong(songId),
  ]);

  const headSnapshot =
    (activeBranch?.head_snapshot_id
      ? snapshots.find((s) => s.id === activeBranch.head_snapshot_id)
      : null) ??
    snapshots[0] ??
    null;

  const uniqueHashes = Array.from(
    new Set(lanes.map((lane) => lane.blob_hash).filter((h): h is string => typeof h === 'string' && h.length > 0)),
  );
  const blobRows = await Promise.all(uniqueHashes.map((hash) => getBlob(hash)));
  const blobs = new Map(
    blobRows
      .filter((row): row is NonNullable<typeof row> => Boolean(row))
      .map((row) => [row.hash, row]),
  );

  return buildDisclosure({
    song,
    branch: activeBranch,
    snapshot: headSnapshot,
    snapshots,
    lanes,
    takes,
    blobs,
  });
}

function collectRegionsForSign(params: {
  songOrigin: string | null;
  lanes: Awaited<ReturnType<typeof listLanes>>;
  takes: Awaited<ReturnType<typeof listTakesBySong>>;
  durationSec?: number | null;
}): TemporalRegionOfInterest[] {
  const assertion = buildC2paActions({
    songOrigin: params.songOrigin,
    lanes: params.lanes,
    takes: params.takes,
    totalDurationSec: params.durationSec ?? null,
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

function extractRecordedHashes(
  lanes: Awaited<ReturnType<typeof listLanes>>,
  takes: Awaited<ReturnType<typeof listTakesBySong>>,
  snapshots: Awaited<ReturnType<typeof listSnapshots>>,
): { blake3Hashes: Set<string>; sha256Hashes: Set<string> } {
  const blake3Hashes = new Set<string>();
  const sha256Hashes = new Set<string>();
  for (const lane of lanes) {
    if (typeof lane.blob_hash === 'string' && /^[a-f0-9]{64}$/i.test(lane.blob_hash)) {
      blake3Hashes.add(lane.blob_hash.toLowerCase());
    }
  }
  for (const take of takes) {
    const prov = take.provenance as Record<string, unknown> | null | undefined;
    const params = prov?.parameters as Record<string, unknown> | undefined;
    for (const candidate of [prov?.audioSha256, params?.audioSha256]) {
      if (typeof candidate === 'string' && /^[a-f0-9]{64}$/i.test(candidate)) {
        sha256Hashes.add(candidate.toLowerCase());
      }
    }
    for (const candidate of [prov?.blake3, prov?.blobHash, params?.blake3, params?.blobHash]) {
      if (typeof candidate === 'string' && /^[a-f0-9]{64}$/i.test(candidate)) {
        blake3Hashes.add(candidate.toLowerCase());
      }
    }
  }
  for (const snap of snapshots) {
    const state = snap.state as Record<string, unknown> | null | undefined;
    const sha = state?.audioSha256;
    if (typeof sha === 'string' && /^[a-f0-9]{64}$/i.test(sha)) {
      sha256Hashes.add(sha.toLowerCase());
    }
    const b3 = state?.audioBlake3 ?? state?.blobHash;
    if (typeof b3 === 'string' && /^[a-f0-9]{64}$/i.test(b3)) {
      blake3Hashes.add(b3.toLowerCase());
    }
  }
  return { blake3Hashes, sha256Hashes };
}

export interface ProvenanceRouteOptions {
  detectWatermark?: typeof detectWatermark;
  isVerifyConfigured?: typeof isVerifyConfigured;
}

/**
 * Public Content Credentials & Disclosure routes mounted at `/api/provenance`:
 * - `POST /api/provenance/verify` (<=64 MiB, rate-limited, bounded concurrency, off-thread C2PA v2.5 + AudioSeal watermark detector)
 * - `GET /api/provenance/:songId` (published-only disclosure, 404 on drafts; JSON / ERN 4.3.2 XML / JSON-LD)
 */
export const provenanceRoutes: FastifyPluginAsync<ProvenanceRouteOptions> = async (fastify, opts) => {
  const watermarkDetector = opts?.detectWatermark ?? detectWatermark;
  const verifyConfigured = opts?.isVerifyConfigured ?? isVerifyConfigured;

  fastify.post(
    '/verify',
    {
      bodyLimit: MAX_VERIFY_AUDIO_BYTES + MAX_VERIFY_SIDECAR_BYTES,
      config: { rateLimit: { max: 30, timeWindow: '1 minute' } },
    },
    async (request, reply) => {
      try {
        const contentLen = Number.parseInt(String(request.headers['content-length'] ?? ''), 10);
        if (Number.isFinite(contentLen) && contentLen > MAX_VERIFY_AUDIO_BYTES + MAX_VERIFY_SIDECAR_BYTES + 65_536) {
          return reply.status(413).send({ error: 'Audio file exceeds 64 MB verification limit' });
        }

        let audioBuffer: Buffer | null = null;
        let sidecarBuffer: Buffer | null = null;
        let mimeType = 'audio/wav';
        let audioFilename = 'audio.wav';

        if (request.isMultipart()) {
          for await (const part of request.parts({ limits: { files: 2, fileSize: MAX_VERIFY_AUDIO_BYTES } })) {
            if (part.type !== 'file') continue;
            const filePart = part as MultipartFile;
            const buf = await filePart.toBuffer();
            if (filePart.fieldname === 'sidecar' || filePart.filename?.toLowerCase().endsWith('.c2pa')) {
              if (buf.byteLength > MAX_VERIFY_SIDECAR_BYTES) {
                return reply.status(413).send({ error: 'Provenance sidecar exceeds 2 MB limit' });
              }
              sidecarBuffer = buf;
            } else if (!audioBuffer) {
              if (buf.byteLength > MAX_VERIFY_AUDIO_BYTES) {
                return reply.status(413).send({ error: 'Audio file exceeds 64 MB verification limit' });
              }
              audioBuffer = buf;
              audioFilename = filePart.filename || audioFilename;
              mimeType = inferAudioMime(filePart.mimetype, filePart.filename, buf);
            }
          }
          if (!audioBuffer || audioBuffer.byteLength === 0) {
            return reply.status(400).send({ error: 'Upload an audio file to verify' });
          }
        } else {
          const parsed = verifyJsonSchema.parse(request.body ?? {});
          audioBuffer = decodeBase64Payload(parsed.audioBase64, MAX_VERIFY_AUDIO_BYTES, 'Audio');
          mimeType = inferAudioMime(parsed.mimeType, undefined, audioBuffer);
          if (parsed.sidecarBase64) {
            sidecarBuffer = decodeBase64Payload(parsed.sidecarBase64, MAX_VERIFY_SIDECAR_BYTES, 'Sidecar');
          }
        }

        const verifiedAudio = audioBuffer;
        const sha256 = createHash('sha256').update(verifiedAudio).digest('hex');

        const { reading, watermark } = await verifyGate.run(async () => {
          const wmPromise: Promise<WatermarkResult | null> =
            opts?.detectWatermark || verifyConfigured()
              ? watermarkDetector(verifiedAudio, audioFilename).catch((wmErr) => {
                  request.log.warn(
                    { err: wmErr instanceof Error ? wmErr.message : String(wmErr) },
                    '[ProvenanceRoutes] AudioSeal watermark check failed',
                  );
                  return null;
                })
              : Promise.resolve(null);

          const [c2paReading, wmResult] = await Promise.all([
            verifyProvenanceOffThread(verifiedAudio, mimeType, sidecarBuffer),
            wmPromise,
          ]);
          return { reading: c2paReading, watermark: wmResult };
        });

        const wmDetected = Boolean(watermark?.detected);
        const wmCode = wmDetected && typeof watermark?.code === 'number' ? watermark.code : null;
        const wmProb = watermark ? watermark.probability : null;

        if (!reading) {
          return reply.status(200).send({
            verified: false,
            hasManifest: false,
            mode: 'none' as const,
            songId: null,
            takeId: null,
            voiceId: null,
            origin: wmDetected ? 'ai' : null,
            attestationId: null,
            watermarkCode: wmCode,
            watermarkDetected: wmDetected,
            watermarkProbability: wmProb,
            activeLabel: null,
            claimGenerator: null,
            digitalSourceType: null,
            specVersion: null,
            merkleRoot: null,
            ingredientCount: 0,
            softBindingAlg: wmDetected ? 'audioseal.0.2.1' : null,
            regionsOfInterest: [],
            validationCodes: [],
            sha256,
            mimeType,
          });
        }

        return reply.status(200).send({
          ...reading,
          watermarkCode: reading.watermarkCode ?? wmCode,
          watermarkDetected: watermark ? wmDetected : reading.watermarkCode !== null,
          watermarkProbability: wmProb,
          softBindingAlg: reading.softBindingAlg ?? (wmDetected ? 'audioseal.0.2.1' : null),
          hasManifest: true,
          mode: sidecarBuffer ? ('sidecar' as const) : ('embedded' as const),
          sha256,
          mimeType,
        });
      } catch (err: unknown) {
        if (err instanceof z.ZodError) {
          return reply.status(400).send({ error: err.issues[0]?.message || 'Invalid verification payload' });
        }
        const code = (err as { code?: unknown })?.code;
        if (code === 'FST_REQ_FILE_TOO_LARGE') {
          return reply.status(413).send({ error: 'Uploaded file exceeds verification size limit' });
        }
        const status = typeof (err as { statusCode?: unknown })?.statusCode === 'number'
          ? (err as { statusCode: number }).statusCode
          : 500;
        if (status >= 500) {
          request.log.error(err, '[ProvenanceRoutes] C2PA verification failed');
        }
        return reply.status(status).send({
          error: sanitizeClientError(err, 'Failed to verify audio provenance'),
        });
      }
    },
  );

  fastify.get(
    '/:songId',
    { config: { rateLimit: { max: 120, timeWindow: '1 minute' } } },
    async (request, reply) => {
      try {
        const { songId } = z.object({ songId: z.string().min(1) }).parse(request.params);
        const query = disclosureQuerySchema.parse(request.query ?? {});
        const song = await getSongById(songId);
        // Published-only public provenance endpoint: never expose drafts or private songs.
        if (!song || !isPublicInMode(song)) {
          return reply.status(404).send({ error: 'Published song provenance not found' });
        }

        const disclosure = await assembleSongDisclosure(songId, song, query.branchId);
        reply.header('Cache-Control', 'public, max-age=60, stale-while-revalidate=300');

        if (query.format === 'xml') {
          const xml = renderDisclosureXml(disclosure);
          reply.header('Content-Type', 'application/xml; charset=utf-8');
          reply.header('Content-Disposition', `attachment; filename="${safeDownloadStem(songId)}-ern432.xml"`);
          return reply.send(xml);
        }

        if (query.format === 'jsonld') {
          reply.header('Content-Type', 'application/ld+json; charset=utf-8');
          return reply.send(renderDisclosureJsonLd(disclosure));
        }

        return reply.send(disclosure);
      } catch (err: unknown) {
        if (err instanceof z.ZodError) {
          return reply.status(400).send({ error: err.issues[0]?.message || 'Invalid provenance request' });
        }
        const status = typeof (err as { statusCode?: unknown })?.statusCode === 'number'
          ? (err as { statusCode: number }).statusCode
          : 500;
        if (status >= 500) {
          request.log.error(err, '[ProvenanceRoutes] Failed to load public song provenance');
        }
        return reply.status(status).send({
          error: sanitizeClientError(err, 'Failed to load song provenance'),
        });
      }
    },
  );
};

/**
 * Authenticated export signing route mounted under `/api/editing`:
 * - `POST /api/editing/export/sign` (pre-buffer auth + `'owner'|'editor'` RBAC + verified stored song/CAS hash binding + off-thread C2PA v2.5 signing)
 */
export const exportSignRoutes: FastifyPluginAsync = async (fastify) => {
  fastify.post(
    '/export/sign',
    {
      bodyLimit: MAX_EXPORT_SIGN_BYTES,
      config: { rateLimit: { max: 30, timeWindow: '1 minute' } },
    },
    async (request, reply) => {
      try {
        // 1. Authenticate caller strictly BEFORE buffering any multipart or body bytes (zero unauth OOM DoS)
        readUser(request);

        const contentLen = Number.parseInt(String(request.headers['content-length'] ?? ''), 10);
        if (Number.isFinite(contentLen) && contentLen > MAX_EXPORT_SIGN_BYTES + 65_536) {
          return reply.status(413).send({ error: 'Export file exceeds signing size limit' });
        }

        // If caller provides songId in x-song-id header or query string, enforce owner/editor RBAC BEFORE buffering multipart!
        const querySongId =
          request.query && typeof (request.query as Record<string, unknown>).songId === 'string'
            ? String((request.query as Record<string, unknown>).songId).trim()
            : '';
        const headerSongId =
          typeof request.headers['x-song-id'] === 'string' ? request.headers['x-song-id'].trim() : '';
        const hintSongId = headerSongId || querySongId;
        let authorized: Awaited<ReturnType<typeof readSong>> | null = null;
        if (hintSongId) {
          authorized = await readSong(request, hintSongId, { allowRole: 'editor' });
        }

        let audioBuffer: Buffer | null = null;
        let filename = 'export.wav';
        let rawMime = '';
        let songId = hintSongId;
        let mode: SignMode = 'auto';
        let titleOverride = '';
        let formatOverride = '';
        let requestedBlobHash = '';
        let requestedSourceUrl = '';
        let audioFetchedFromVerifiedStore = false;

        if (request.isMultipart()) {
          const fields: Record<string, string> = {};
          for await (const part of request.parts({ limits: { files: 1, fileSize: MAX_EXPORT_SIGN_BYTES } })) {
            if (part.type === 'file') {
              // If songId was already received before the file part, authorize editor role BEFORE buffering file bytes!
              const knownSongId = fields.songId || songId;
              if (knownSongId && !authorized) {
                authorized = await readSong(request, knownSongId, { allowRole: 'editor' });
              }
              audioBuffer = await part.toBuffer();
              filename = part.filename || filename;
              rawMime = part.mimetype || '';
            } else if (typeof part.value === 'string') {
              fields[part.fieldname] = part.value.trim();
            }
          }
          songId = fields.songId || songId;
          titleOverride = fields.title || '';
          formatOverride = fields.format || '';
          requestedBlobHash = (fields.blobHash || '').toLowerCase();
          requestedSourceUrl = fields.sourceUrl || '';
          const rawMode = fields.mode || 'auto';
          if (rawMode !== 'auto' && rawMode !== 'embedded' && rawMode !== 'sidecar') {
            return reply.status(400).send({ error: 'Invalid signing mode' });
          }
          mode = rawMode;
        } else {
          const parsed = signJsonSchema.parse(request.body ?? {});
          songId = parsed.songId;
          titleOverride = parsed.title?.trim() || '';
          formatOverride = parsed.format?.trim() || '';
          requestedBlobHash = parsed.blobHash?.toLowerCase() || '';
          requestedSourceUrl = parsed.sourceUrl || '';
          mode = parsed.mode;
        }

        if (!songId) {
          return reply.status(400).send({ error: 'songId is required' });
        }
        if (!authorized || authorized.song.id !== songId) {
          authorized = await readSong(request, songId, { allowRole: 'editor' });
        }
        const { song } = authorized;

        const branches = await listBranches(song.id);
        const activeBranch = branches.find((b) => b.is_active) ?? branches[0] ?? null;
        const [snapshots, lanes, takes, stems] = await Promise.all([
          listSnapshots(song.id, { branchId: activeBranch?.id, limit: 30 }),
          listLanes(song.id, activeBranch?.id),
          listTakesBySong(song.id),
          listStemsBySong(song.id),
        ]);
        const headSnapshot =
          (activeBranch?.head_snapshot_id
            ? snapshots.find((s) => s.id === activeBranch.head_snapshot_id)
            : null) ??
          snapshots[0] ??
          null;

        const { blake3Hashes, sha256Hashes } = extractRecordedHashes(lanes, takes, snapshots);
        const ownedUrls = new Set<string>(
          [song.url, ...stems.map((s) => s.url), ...takes.map((t) => t.url)]
            .filter((u): u is string => typeof u === 'string' && u.length > 0)
            .map(canonicalUrl),
        );

        // If no multipart buffer was provided, read verified stored CAS blob or owned song audio directly from R2
        if (!audioBuffer) {
          if (requestedBlobHash) {
            const linked =
              blake3Hashes.has(requestedBlobHash) ||
              (await hasSongBlob(song.id, requestedBlobHash));
            if (!linked) {
              return reply.status(403).send({ error: 'Requested audio blob does not belong to this song' });
            }
            const chunk = await getChunk(requestedBlobHash, 'versions');
            if (!chunk) {
              return reply.status(404).send({ error: 'Stored audio blob was not found' });
            }
            audioBuffer = chunk.buffer;
            rawMime = chunk.contentType;
            filename = `${safeDownloadStem(song.title || song.id)}.wav`;
            audioFetchedFromVerifiedStore = true;
          } else {
            const targetUrl = requestedSourceUrl ? canonicalUrl(requestedSourceUrl) : canonicalUrl(song.url || '');
            if (!targetUrl || !ownedUrls.has(targetUrl)) {
              return reply.status(403).send({ error: 'Requested audio source does not belong to this song' });
            }
            const stored = await readAudio(targetUrl);
            audioBuffer = stored.buffer;
            rawMime = stored.contentType;
            filename = `${safeDownloadStem(song.title || song.id)}.wav`;
            audioFetchedFromVerifiedStore = true;
          }
        }

        if (!audioBuffer || audioBuffer.byteLength === 0) {
          return reply.status(400).send({ error: 'Audio file is required' });
        }

        // Strict anti-oracle binding: uploaded bytes MUST match a verified CAS blob or stored audio hash for this songId
        if (!audioFetchedFromVerifiedStore) {
          const uploadedBlake3 = blake3Hex(audioBuffer);
          const uploadedSha256 = createHash('sha256').update(audioBuffer).digest('hex');

          let hashVerified =
            blake3Hashes.has(uploadedBlake3) ||
            sha256Hashes.has(uploadedSha256) ||
            (await hasSongBlob(song.id, uploadedBlake3));

          if (!hashVerified) {
            const candidateUrl = requestedSourceUrl ? canonicalUrl(requestedSourceUrl) : canonicalUrl(song.url || '');
            if (candidateUrl && ownedUrls.has(candidateUrl)) {
              const stored = await readAudio(candidateUrl).catch(() => null);
              if (stored?.buffer.byteLength) {
                const storedSha256 = createHash('sha256').update(stored.buffer).digest('hex');
                if (storedSha256 === uploadedSha256) {
                  hashVerified = true;
                }
              }
            }
          }

          if (!hashVerified) {
            return reply.status(409).send({
              error: 'Uploaded audio does not match verified stored audio for this song',
            });
          }
        }

        const detectedContainer = detectAudioContainer(audioBuffer);
        const mimeType = detectedContainer?.mime ?? inferAudioMime(rawMime, filename);
        const actualExt = detectedContainer?.ext ?? mimeToExtension(mimeType);
        void formatOverride;
        const songOrigin = (song as { origin?: string | null }).origin ?? null;
        const dag = classifyDagProvenance({
          songOrigin,
          merkleRoot: headSnapshot?.merkle_root ?? null,
          lanes,
          takes,
          snapshots,
        });
        const regionsOfInterest = collectRegionsForSign({
          songOrigin,
          lanes,
          takes,
          durationSec: song.duration ?? null,
        });
        const exportWatermarkCode =
          dag.classification === 'human'
            ? null
            : dag.ingredients.find((ing) => ing.origin !== 'human' && typeof ing.watermarkCode === 'number')
                ?.watermarkCode ?? deriveWatermarkCode(song.id);

        const signed = await signExportOffThread(
          audioBuffer,
          mimeType,
          {
            songId: song.id,
            title: titleOverride || song.title || song.id,
            origin: 'exported',
            watermarkCode: exportWatermarkCode,
            digitalSourceType: dag.digitalSourceType,
            merkleRoot: dag.merkleRoot,
            branchId: activeBranch?.id ?? null,
            snapshotId: headSnapshot?.id ?? null,
            ingredients: dag.ingredients,
            ...(regionsOfInterest.length > 0 ? { regionsOfInterest } : {}),
            action: 'c2pa.transcoded',
          },
          mode,
        );

        const effectiveMode = signed.mode ?? (isEmbeddableAudioMime(mimeType) && mode !== 'sidecar' ? 'embedded' : 'sidecar');
        const sha256 = createHash('sha256')
          .update(effectiveMode === 'embedded' ? signed.buffer : audioBuffer)
          .digest('hex');

        reply.header('X-Provenance-Signed', 'true');
        reply.header('X-Provenance-Mode', effectiveMode);
        reply.header('X-Provenance-SHA256', sha256);
        reply.header('X-Provenance-Manifest-Bytes', String(signed.manifestBytes ?? 0));
        reply.header('X-Provenance-Digital-Source-Type', dag.digitalSourceType);
        reply.header('X-Provenance-Extension', actualExt);

        if (effectiveMode === 'sidecar' && signed.sidecar) {
          const baseStem = safeDownloadStem(filename.replace(/\.[^.]+$/, '') || song.title || song.id);
          reply.header('Content-Type', 'application/c2pa');
          reply.header('X-Provenance-Sidecar-Filename', `${baseStem}.c2pa`);
          reply.header('Content-Disposition', `attachment; filename="${baseStem}.c2pa"`);
          return reply.status(200).send(signed.sidecar);
        }

        reply.header('Content-Type', mimeType);
        return reply.status(200).send(signed.buffer);
      } catch (err: unknown) {
        if (err instanceof z.ZodError) {
          return reply.status(400).send({ error: err.issues[0]?.message || 'Invalid export signing payload' });
        }
        const code = (err as { code?: unknown })?.code;
        if (code === 'FST_REQ_FILE_TOO_LARGE') {
          return reply.status(413).send({ error: 'Export file exceeds signing size limit' });
        }
        const status = typeof (err as { statusCode?: unknown })?.statusCode === 'number'
          ? (err as { statusCode: number }).statusCode
          : 500;
        if (status >= 500) {
          request.log.error(err, '[ExportSignRoutes] Export provenance signing failed');
        }
        return reply.status(status).send({
          error: sanitizeClientError(err, 'Export provenance signing failed'),
        });
      }
    },
  );
};
