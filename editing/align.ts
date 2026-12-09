import { randomUUID } from 'node:crypto';
import type { FastifyPluginAsync } from 'fastify';
import { z } from 'zod';
import { sanitizeClientError } from '../broker/errors.js';
import { startSampleScan } from '../checks/samples.js';
import { readSong, readUser } from '../databases/guard.js';
import { listStemsBySong } from '../databases/stems.js';
import { listTakesBySong } from '../databases/takes.js';
import { readAudio, stageToR2 } from '../storage/r2.js';
import { analyzeRhythm, snapToGrid } from './analysis.js';
import { decodeWave } from './audio.js';
import { assertSongAudioAllowed } from './dispatch.js';
import {
  alignVocalEnvelope,
  estimateCoherentBeatGrid,
  extractMonoFloat,
  shiftWaveSamples,
  type BeatGridAlignmentResult,
  type BeatTrackerEngine,
  type DownbeatMarker,
  type VocalLagResult,
} from './envelope.js';
import { canonicalUrl } from './lineage.js';
import { runDspTask, type Options as PoolOptions } from './pool.js';
import { audioUrlSchema } from './schema.js';

export {
  alignVocalEnvelope,
  estimateCoherentBeatGrid,
  extractMonoFloat,
  shiftWaveSamples,
  type BeatGridAlignmentResult,
  type BeatTrackerEngine,
  type DownbeatMarker,
  type VocalLagResult,
};

const ALIGN_WORKER_TIMEOUT_MS = 30_000;

export const alignLagSchema = z.object({
  songId: z.string().min(1),
  referenceAudioUrl: audioUrlSchema.optional(),
  targetAudioUrl: audioUrlSchema.optional(),
  referenceWavBase64: z.string().min(1).optional(),
  targetWavBase64: z.string().min(1).optional(),
  maxLagMs: z.number().finite().min(20).max(2000).default(500),
  renderAligned: z.boolean().default(false),
});

export const alignGridSchema = z.object({
  songId: z.string().min(1),
  tracker: z.enum(['librosa', 'onset']).default('onset'),
  targetAudioUrl: audioUrlSchema.optional(),
  targetWavBase64: z.string().min(1).optional(),
  hintBpm: z.number().finite().min(30).max(300).optional(),
  meter: z.number().int().min(2).max(7).default(4),
  markersSec: z.array(z.number().finite().min(0)).max(256).optional(),
});

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

export async function alignVocalEnvelopeAsync(
  referenceWav: Buffer,
  targetWav: Buffer,
  options: { maxLagMs?: number; hopMs?: number; windowMs?: number; renderAligned?: boolean } = {},
  poolOptions?: PoolOptions,
): Promise<VocalLagResult & { alignedWav?: Buffer }> {
  const raw = await runDspTask<VocalLagResult & { alignedWav?: Buffer | Uint8Array }>(
    'alignLag',
    { referenceWav, targetWav, options },
    () => alignVocalEnvelope(referenceWav, targetWav, options),
    ALIGN_WORKER_TIMEOUT_MS,
    poolOptions,
  );
  if (!raw.alignedWav) {
    return raw as VocalLagResult;
  }
  const alignedWav = Buffer.isBuffer(raw.alignedWav)
    ? raw.alignedWav
    : Buffer.from(raw.alignedWav.buffer, raw.alignedWav.byteOffset, raw.alignedWav.byteLength);
  return { ...raw, alignedWav };
}

export async function alignBeatGrid(
  wavBuffer: Buffer,
  options: {
    tracker?: BeatTrackerEngine;
    hintBpm?: number;
    meter?: number;
    markersSec?: number[];
    cacheUrl?: string;
  } = {},
  poolOptions?: PoolOptions,
): Promise<BeatGridAlignmentResult> {
  const tracker = options.tracker ?? 'onset';
  const meter = options.meter ?? 4;
  if (tracker === 'librosa') {
    const rhythm = await analyzeRhythm(wavBuffer, {
      bpm: options.hintBpm,
      meter,
      cacheUrl: options.cacheUrl,
    });
    const downbeats: DownbeatMarker[] = rhythm.bars.map((bar) => ({
      bar: bar.index,
      t: bar.startSec,
      strength: bar.energy,
      isDownbeat: true,
    }));
    const snappedMarkers = options.markersSec?.map((inputSec) => {
      const snappedSec = snapToGrid(inputSec, rhythm.bars, rhythm.beats, rhythm.durationSec);
      return {
        inputSec: round3(inputSec),
        snappedSec,
        deltaMs: round3((snappedSec - inputSec) * 1000),
      };
    });
    return {
      tracker: 'librosa',
      bpm: rhythm.bpm,
      meter: rhythm.meter,
      durationSec: rhythm.durationSec,
      downbeatPhase: 0,
      confidence: 0.9,
      driftMs: 0,
      beats: rhythm.beats,
      downbeats,
      ...(snappedMarkers ? { snappedMarkers } : {}),
    };
  }
  return runDspTask<BeatGridAlignmentResult>(
    'alignGrid',
    {
      wav: wavBuffer,
      options: {
        tracker,
        hintBpm: options.hintBpm,
        meter,
        markersSec: options.markersSec,
      },
    },
    () =>
      estimateCoherentBeatGrid(wavBuffer, {
        tracker,
        hintBpm: options.hintBpm,
        meter,
        markersSec: options.markersSec,
      }),
    ALIGN_WORKER_TIMEOUT_MS,
    poolOptions,
  );
}

async function buildKnownSongUrls(song: { id: string; url?: string | null }): Promise<Set<string>> {
  const [stems, takes] = await Promise.all([
    listStemsBySong(song.id),
    listTakesBySong(song.id),
  ]);
  return new Set<string>(
    [song.url, ...stems.map((s) => s.url), ...takes.map((t) => t.url)]
      .filter((u): u is string => typeof u === 'string' && u.length > 0)
      .map(canonicalUrl),
  );
}

type Source =
  | { kind: 'inline'; b64: string; requireScan: boolean }
  | { kind: 'url'; url: string };

async function resolveAlignSource(input: {
  b64?: string;
  url?: string;
  songId: string;
  requireScanForInline: boolean;
  knownUrls: ReadonlySet<string>;
  isUserUrl: boolean;
}): Promise<Source | null> {
  if (input.b64) {
    return { kind: 'inline', b64: input.b64, requireScan: input.requireScanForInline };
  }
  if (input.url) {
    const resolved = input.isUserUrl
      ? await assertSongAudioAllowed({
          rawUrl: input.url,
          songId: input.songId,
          knownUrls: input.knownUrls,
          purpose: 'mix',
        })
      : canonicalUrl(input.url);
    return { kind: 'url', url: resolved };
  }
  return null;
}

async function loadAlignWav(
  source: Source,
  input: { songId: string; userAddress: string },
): Promise<Buffer> {
  if (source.kind === 'inline') {
    const raw = Buffer.from(source.b64, 'base64');
    if (source.requireScan) {
      const { scan } = await startSampleScan({
        kind: 'chunk',
        creator: input.userAddress,
        songId: input.songId,
        buffer: raw,
        contentType: 'audio/wav',
      });
      if (scan.status === 'pending' || scan.status === 'processing') {
        throw Object.assign(new Error('Inline audio copyright scan is still processing'), { statusCode: 202 });
      }
      if (scan.status !== 'ready' || (scan.risk !== 'clear' && scan.risk !== 'exempt')) {
        throw Object.assign(new Error('Inline audio did not clear copyright verification'), { statusCode: 403 });
      }
    }
    return decodeWave(raw);
  }
  return decodeWave((await readAudio(source.url)).buffer);
}

export const alignEditingRoutes: FastifyPluginAsync = async (fastify) => {
  fastify.post('/align/lag', { config: { rateLimit: { max: 30, timeWindow: '1 minute' } } }, async (request, reply) => {
    try {
      readUser(request);
      const body = alignLagSchema.parse(request.body);
      const { song, userAddress } = await readSong(request, body.songId, { allowRole: 'editor' });
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const songUrl = song.url || undefined;
      const knownUrls = await buildKnownSongUrls(song);

      const targetSource = await resolveAlignSource({
        b64: body.targetWavBase64,
        url: body.targetAudioUrl || songUrl,
        songId: song.id,
        requireScanForInline: Boolean(body.renderAligned),
        knownUrls,
        isUserUrl: Boolean(body.targetAudioUrl),
      });
      if (!targetSource) {
        return reply.status(400).send({ error: 'Target audio (targetAudioUrl, targetWavBase64, or songId) is required' });
      }
      const refUrl = body.referenceAudioUrl || (body.targetAudioUrl ? songUrl : undefined);
      const refSource = await resolveAlignSource({
        b64: body.referenceWavBase64,
        url: refUrl,
        songId: song.id,
        requireScanForInline: Boolean(body.renderAligned),
        knownUrls,
        isUserUrl: Boolean(body.referenceAudioUrl),
      });
      if (!refSource) {
        return reply.status(400).send({ error: 'Reference audio is required for vocal/layer lag alignment' });
      }

      const [refBuf, targetBuf] = await Promise.all([
        loadAlignWav(refSource, { songId: song.id, userAddress }),
        loadAlignWav(targetSource, { songId: song.id, userAddress }),
      ]);

      const computed = await alignVocalEnvelopeAsync(refBuf, targetBuf, {
        maxLagMs: body.maxLagMs,
        renderAligned: body.renderAligned,
      });
      let alignedAudioUrl: string | undefined;
      if (computed.alignedWav) {
        alignedAudioUrl = await stageToR2(
          'versions',
          `edits/aligned-${song.id}-${randomUUID()}.wav`,
          computed.alignedWav,
          'audio/wav',
        );
      }
      const lag: VocalLagResult = {
        lagMs: computed.lagMs,
        lagSamples: computed.lagSamples,
        sampleRate: computed.sampleRate,
        correlation: computed.correlation,
        confidence: computed.confidence,
        appliedShiftSec: computed.appliedShiftSec,
        ...(alignedAudioUrl ? { alignedAudioUrl } : {}),
      };
      return reply.send(lag);
    } catch (err: any) {
      if (reply.sent) return;
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Vocal/layer lag alignment failed'),
      });
    }
  });

  fastify.post('/align/grid', { config: { rateLimit: { max: 30, timeWindow: '1 minute' } } }, async (request, reply) => {
    try {
      readUser(request);
      const body = alignGridSchema.parse(request.body);
      const { song, userAddress } = await readSong(request, body.songId, { allowRole: 'editor' });
      if (song?.metadata_cid) {
        return reply.status(409).send({ error: 'Open an editable version before changing this song' });
      }
      const songUrl = song.url || undefined;
      const knownUrls = await buildKnownSongUrls(song);

      const targetSource = await resolveAlignSource({
        b64: body.targetWavBase64,
        url: body.targetAudioUrl || songUrl,
        songId: song.id,
        requireScanForInline: false,
        knownUrls,
        isUserUrl: Boolean(body.targetAudioUrl),
      });
      if (!targetSource) {
        return reply.status(400).send({ error: 'Target audio (targetAudioUrl, targetWavBase64, or songId) is required' });
      }

      const targetBuf = await loadAlignWav(targetSource, { songId: song.id, userAddress });

      const beatGrid = await alignBeatGrid(targetBuf, {
        tracker: body.tracker,
        hintBpm: body.hintBpm,
        meter: body.meter,
        markersSec: body.markersSec,
        cacheUrl: body.targetAudioUrl || songUrl,
      });
      return reply.send(beatGrid);
    } catch (err: any) {
      if (reply.sent) return;
      if ((err?.statusCode ?? 500) >= 500) request.log.error(err);
      return reply.status(err instanceof z.ZodError ? 400 : err.statusCode || 500).send({
        error: sanitizeClientError(err, 'Beat-grid alignment failed'),
      });
    }
  });
};
