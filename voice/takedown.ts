import type { FastifyPluginAsync, FastifyRequest } from 'fastify';
import { resolveSession } from '../auth/session.js';
import { settleTaskPayment } from '../broker/payment.js';
import { publishVoice } from '../broker/valkey.js';
import {
  getAttestationByVoice,
  insertRevocation,
  markRevocationPurged,
} from '../databases/attestations.js';
import { RequestError } from '../databases/error.js';
import { checkUserOrPair, readUser } from '../databases/guard.js';
import type { Reason } from '../databases/schema/attestations.js';
import { getVerification } from '../databases/verifications.js';
import {
  deleteVoice,
  findVoicesByWatermarkCode,
  getVoiceById,
  listAdaptersByGroup,
  listVoicesByCreator,
  listVoicesByTrainingGroup,
  updateVoice,
  updateVoiceAdapter,
} from '../databases/voices.js';
import { readProvenance } from '../generation/provenance.js';
import { deleteFromR2, parseR2Url } from '../storage/bucket.js';
import { readAudio } from '../storage/r2.js';
import { enrollArtistOptOut } from './artists.js';
import { detectWatermark, embedAudio, isVerifyConfigured } from './client.js';
import { validateVoiceFormat, VoiceInputError } from './format.js';
import { cancelTrainingExecution } from './train.js';

const WATERMARK_DISAMBIGUATION_COSINE = 0.65;
const WATERMARK_DISAMBIGUATION_CONCURRENCY = 4;

const VALID_REASONS = new Set<Reason>(['self', 'takedown', 'dsa', 'gdpr', 'legal']);

const ADAPTER_FILES = ['manifest.json', 'model.pth', 'model.index'] as const;

export interface RevokeResult {
  ok: true;
  voiceId: string;
  revocationId: string;
  attestationId: string | null;
  status: 'purged';
  deletedR2Keys: string[];
  deletedAdapters: string[];
  cancelledExecutions: string[];
  voiceDeleted: boolean;
}

export interface RevokeDeps {
  getVoiceById: typeof getVoiceById;
  listVoicesByCreator: typeof listVoicesByCreator;
  listVoicesByTrainingGroup: typeof listVoicesByTrainingGroup;
  listAdaptersByGroup: typeof listAdaptersByGroup;
  updateVoiceAdapter: typeof updateVoiceAdapter;
  updateVoice: typeof updateVoice;
  deleteVoice: typeof deleteVoice;
  getVerification: typeof getVerification;
  getAttestationByVoice: typeof getAttestationByVoice;
  insertRevocation: typeof insertRevocation;
  markRevocationPurged: typeof markRevocationPurged;
  deleteFromR2: typeof deleteFromR2;
  publishVoice: typeof publishVoice;
  cancelTrainingExecution: typeof cancelTrainingExecution;
  settleTaskPayment: typeof settleTaskPayment;
}

const defaultDeps: RevokeDeps = {
  getVoiceById,
  listVoicesByCreator,
  listVoicesByTrainingGroup,
  listAdaptersByGroup,
  updateVoiceAdapter,
  updateVoice,
  deleteVoice,
  getVerification,
  getAttestationByVoice,
  insertRevocation,
  markRevocationPurged,
  deleteFromR2,
  publishVoice,
  cancelTrainingExecution,
  settleTaskPayment,
};

export async function revokeVoice(
  voiceId: string,
  reason: Reason,
  reporter?: string | null,
  statement?: string | null,
  deps: Partial<RevokeDeps> = {},
): Promise<RevokeResult> {
  if (!voiceId || !voiceId.trim()) {
    throw new RequestError('Voice identifier is required', 400);
  }
  if (!VALID_REASONS.has(reason)) {
    throw new RequestError('Invalid revocation reason', 400);
  }

  const d: RevokeDeps = { ...defaultDeps, ...deps };
  const voice = await d.getVoiceById(voiceId);
  const attestation = await d.getAttestationByVoice(voiceId).catch(() => null);
  const attestationId = attestation?.id ?? voice?.attestation_id ?? null;

  const revocation = await d.insertRevocation({
    voice_id: voiceId,
    attestation_id: attestationId,
    reason,
    reporter: reporter?.trim() || null,
    statement: statement?.trim() || null,
    status: 'open',
  });

  const deletedR2Keys: string[] = [];
  const deletedAdapters: string[] = [];
  const cancelledExecutions: string[] = [];
  let voiceDeleted = false;

  if (voice) {
    const r2Targets = new Map<string, { bucket: 'songs' | 'versions' | 'loras'; key: string }>();
    const enqueueUrl = (url?: string | null) => {
      if (!url) return;
      const parsed = parseR2Url(url);
      if (parsed) {
        r2Targets.set(`${parsed.bucket}:${parsed.key}`, parsed);
      }
    };

    enqueueUrl(voice.sample_url);
    if (typeof voice.metadata?.clean_sample_url === 'string') {
      enqueueUrl(voice.metadata.clean_sample_url);
    }
    if (Array.isArray(voice.metadata?.clips)) {
      for (const clip of voice.metadata.clips) {
        if (clip && typeof clip === 'object' && typeof (clip as { url?: unknown }).url === 'string') {
          enqueueUrl((clip as { url: string }).url);
        }
      }
    }

    if (voice.verification_id) {
      const verification = await d.getVerification(voice.verification_id).catch(() => null);
      enqueueUrl(verification?.staging_url);
      if (Array.isArray(voice.metadata?.staged_clips)) {
        for (const item of voice.metadata.staged_clips) {
          if (item && typeof item === 'object' && typeof (item as { url?: unknown }).url === 'string') {
            enqueueUrl((item as { url: string }).url);
          }
        }
      }
    }

    const groupVoices = await d.listVoicesByTrainingGroup(voice.training_group).catch(() => []);
    const sharedByOtherTenant = groupVoices.some(
      (candidate) => candidate.id !== voice.id && candidate.canonical_id !== voice.id,
    );
    const adapters = sharedByOtherTenant
      ? []
      : await d.listAdaptersByGroup(voice.training_group).catch(() => []);
    for (const adapter of adapters) {
      const executionName =
        (typeof adapter.execution_name === 'string' && adapter.execution_name.trim()) ||
        (typeof adapter.metrics?.execution_name === 'string' && adapter.metrics.execution_name.trim()) ||
        null;
      if (executionName) {
        const res = await d.cancelTrainingExecution(executionName).catch(() => ({ cancelled: false, statusCode: 0 }));
        if (res.cancelled) {
          cancelledExecutions.push(executionName);
        }
      }
      if (adapter.status === 'queued' || adapter.status === 'training') {
        await d.settleTaskPayment(adapter.task_id, false, { reason: 'Voice revoked' }).catch(() => null);
      }

      for (const filename of ADAPTER_FILES) {
        const key = `voices/${adapter.id}/${filename}`;
        r2Targets.set(`loras:${key}`, { bucket: 'loras', key });
      }
      if (typeof adapter.index_key === 'string' && adapter.index_key.trim()) {
        const indexKey = adapter.index_key.trim();
        r2Targets.set(`loras:${indexKey}`, { bucket: 'loras', key: indexKey });
      }
      enqueueUrl(adapter.artifact_url);
      await d
        .updateVoiceAdapter(adapter.id, {
          status: 'error',
          artifact_url: null,
          artifact_digest: null,
          index_key: null,
          error: 'Revoked',
        })
        .catch(() => {});
      deletedAdapters.push(adapter.id);
    }

    for (const [idKey, target] of r2Targets.entries()) {
      await d.deleteFromR2(target.bucket, target.key).catch(() => false);
      deletedR2Keys.push(idKey);
    }

    // Clear any same-owner alias rows pointing at this canonical voice before hard deletion.
    const creatorVoices = await d.listVoicesByCreator(voice.creator).catch(() => []);
    for (const alias of creatorVoices) {
      if (alias.id !== voice.id && alias.canonical_id === voice.id) {
        await d.deleteVoice(alias.id).catch(async () => {
          await d.updateVoice(alias.id, {
            status: 'error',
            sample_url: null,
            error: 'Revoked',
          });
        });
      }
    }

    try {
      voiceDeleted = await d.deleteVoice(voice.id);
    } catch {
      await d
        .updateVoice(voice.id, {
          status: 'error',
          sample_url: null,
          error: 'Revoked',
        })
        .catch(() => {});
      voiceDeleted = false;
    }

    await d.publishVoice(voice.id).catch(() => {});
  }

  await d.markRevocationPurged(revocation.id, new Date());

  return {
    ok: true,
    voiceId,
    revocationId: revocation.id,
    attestationId,
    status: 'purged',
    deletedR2Keys,
    deletedAdapters,
    cancelledExecutions,
    voiceDeleted,
  };
}

function cosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return -1;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : -1;
}

function averageEmbedding(vectors: number[][]): number[] | null {
  if (!vectors.length || !vectors[0]?.length) return null;
  const dim = vectors[0].length;
  const out = new Array<number>(dim).fill(0);
  for (const vec of vectors) {
    for (let i = 0; i < dim; i++) out[i] += vec[i] ?? 0;
  }
  const norm = Math.sqrt(out.reduce((acc, val) => acc + val * val, 0));
  if (norm <= 0) return null;
  return out.map((val) => val / norm);
}

interface TraceResult {
  voiceId: string | null;
  attestationId: string | null;
  songId: string | null;
  source: 'c2pa' | 'watermark' | 'explicit' | null;
  watermarkCode: number | null;
  verified: boolean;
}

async function traceAudioProvenance(
  buffer: Buffer,
  filename: string,
  mimeType: string,
): Promise<TraceResult> {
  const c2pa = await readProvenance(buffer, mimeType).catch(() => null);
  if (c2pa?.voiceId && c2pa.verified) {
    return {
      voiceId: c2pa.voiceId,
      attestationId: c2pa.attestationId,
      songId: c2pa.songId,
      source: 'c2pa',
      watermarkCode: c2pa.watermarkCode,
      verified: true,
    };
  }

  if (isVerifyConfigured()) {
    const wm = await detectWatermark(buffer, filename).catch(() => null);
    if (wm?.detected && wm.code !== null) {
      const code12 = wm.code & 0x0fff;
      let matches = await findVoicesByWatermarkCode(wm.code);
      if (matches.length === 0 && code12 !== wm.code) {
        matches = await findVoicesByWatermarkCode(code12);
      }
      if (matches.length === 1) {
        return {
          voiceId: matches[0].id,
          attestationId: matches[0].attestation_id ?? null,
          songId: c2pa?.verified ? c2pa.songId : null,
          source: 'watermark',
          watermarkCode: wm.code,
          verified: true,
        };
      }
      if (matches.length > 1) {
        const probe = await embedAudio(buffer, filename).catch(() => null);
        const probeVec = probe ? averageEmbedding(probe.embeddings) : null;
        if (probeVec) {
          const scores = new Array<number>(matches.length).fill(-1);
          let nextIdx = 0;
          const workers = Math.min(WATERMARK_DISAMBIGUATION_CONCURRENCY, matches.length);
          await Promise.all(
            Array.from({ length: workers }, async () => {
              while (true) {
                const idx = nextIdx++;
                if (idx >= matches.length) break;
                const candidate = matches[idx];
                if (!candidate.sample_url) continue;
                const sample = await readAudio(candidate.sample_url).catch(() => null);
                if (!sample) continue;
                try {
                  const candEmbed = await embedAudio(sample.buffer, `${candidate.id}.wav`).catch(() => null);
                  const candVec = candEmbed ? averageEmbedding(candEmbed.embeddings) : null;
                  if (!candVec) continue;
                  scores[idx] = cosineSimilarity(probeVec, candVec);
                } finally {
                  sample.buffer.fill(0);
                }
              }
            }),
          );
          let bestMatch: (typeof matches)[number] | null = null;
          let bestCosine = -1;
          for (let i = 0; i < matches.length; i++) {
            if (scores[i] > bestCosine) {
              bestCosine = scores[i];
              bestMatch = matches[i];
            }
          }
          if (bestMatch && bestCosine >= WATERMARK_DISAMBIGUATION_COSINE) {
            return {
              voiceId: bestMatch.id,
              attestationId: bestMatch.attestation_id ?? null,
              songId: c2pa?.verified ? c2pa.songId : null,
              source: 'watermark',
              watermarkCode: wm.code,
              verified: true,
            };
          }
        }
      }
    }
  }

  return {
    voiceId: null,
    attestationId: c2pa?.verified ? c2pa.attestationId : null,
    songId: c2pa?.verified ? c2pa.songId : null,
    source: null,
    watermarkCode: c2pa?.verified ? c2pa.watermarkCode : null,
    verified: false,
  };
}

async function isAdminRequest(request: FastifyRequest): Promise<boolean> {
  const session = await resolveSession(request).catch(() => null);
  return Boolean(session?.pair.isAdmin);
}

export const takedownRoutes: FastifyPluginAsync = async (app) => {
  app.post('/takedown', async (request, reply) => {
    let audioBuffer: Buffer | undefined;
    try {
      let filename = 'reported.wav';
      let mimeType = 'audio/wav';
      let explicitVoiceId: string | undefined;
      let reasonRaw: string | undefined;
      let reporter: string | undefined;
      let statement: string | undefined;
      let enrollOptOut = false;
      let artistName: string | undefined;

      if (request.isMultipart()) {
        const fields: Record<string, string> = {};
        let fileCount = 0;
        for await (const part of request.parts({ limits: { files: 1 } })) {
          if (part.type === 'file') {
            fileCount += 1;
            if (fileCount > 1) {
              throw Object.assign(new Error('Upload one audio file'), { code: 'FST_FILES_LIMIT' });
            }
            audioBuffer = await part.toBuffer();
            filename = part.filename || filename;
            mimeType = part.mimetype || mimeType;
          } else if (typeof part.value === 'string') {
            const trimmed = part.value.trim();
            if (trimmed.length) fields[part.fieldname] = trimmed;
          }
        }
        explicitVoiceId = fields.voiceId;
        reasonRaw = fields.reason;
        reporter = fields.reporter;
        statement = fields.statement;
        enrollOptOut = fields.enrollOptOut === 'true';
        artistName = fields.artistName;
        if (audioBuffer) {
          validateVoiceFormat(audioBuffer, filename, mimeType);
        }
      } else {
        const body = (request.body ?? {}) as Record<string, unknown>;
        explicitVoiceId = typeof body.voiceId === 'string' && body.voiceId.trim() ? body.voiceId.trim() : undefined;
        reasonRaw = typeof body.reason === 'string' ? body.reason.trim() : undefined;
        reporter = typeof body.reporter === 'string' && body.reporter.trim() ? body.reporter.trim() : undefined;
        statement = typeof body.statement === 'string' && body.statement.trim() ? body.statement.trim() : undefined;
        enrollOptOut = body.enrollOptOut === true;
        artistName = typeof body.artistName === 'string' && body.artistName.trim() ? body.artistName.trim() : undefined;
      }

      const reason: Reason =
        reasonRaw && VALID_REASONS.has(reasonRaw as Reason) ? (reasonRaw as Reason) : 'takedown';

      const userAddress = readUser(request);
      const admin = await isAdminRequest(request);

      let traced: TraceResult = {
        voiceId: null,
        attestationId: null,
        songId: null,
        source: null,
        watermarkCode: null,
        verified: false,
      };
      if (audioBuffer) {
        traced = await traceAudioProvenance(audioBuffer, filename, mimeType);
      }

      const resolvedVoiceId = traced.voiceId ?? explicitVoiceId ?? null;
      if (!resolvedVoiceId) {
        return reply.status(404).send({
          error: 'No matching voice provenance was found for this request',
        });
      }

      const voice = await getVoiceById(resolvedVoiceId);
      const isOwner = voice
        ? await checkUserOrPair(userAddress, voice.creator).then(
            () => true,
            () => false,
          )
        : false;

      if (!admin && !isOwner) {
        if (!traced.voiceId || !traced.verified) {
          return reply.status(403).send({
            error: 'Account is not authorized to revoke this voice',
          });
        }
        if (!statement || statement.length < 10) {
          return reply.status(400).send({
            error: 'A detailed statement of reasons is required for takedown requests',
          });
        }
        if (voice && voice.origin !== 'other') {
          return reply.status(403).send({
            error: 'Only an administrator can revoke a verified personal voice',
          });
        }
      }

      const result = await revokeVoice(
        resolvedVoiceId,
        reason,
        reporter ?? userAddress,
        statement ?? null,
      );

      let optOutArtistId: string | null = null;
      let optOutReviewId: string | null = null;
      if (enrollOptOut && audioBuffer && artistName) {
        if (admin) {
          const enrolled = await enrollArtistOptOut({
            name: artistName,
            audioBuffer,
            filename,
            source: 'optout',
          }).catch(() => null);
          optOutArtistId = enrolled?.artist.id ?? null;
        } else {
          const ticket = await insertRevocation({
            voice_id: resolvedVoiceId,
            attestation_id: result.attestationId,
            reason,
            reporter: reporter ?? userAddress,
            statement: `Opt-out review requested for artist "${artistName}": ${statement ?? ''}`.trim(),
            status: 'open',
          }).catch(() => null);
          optOutReviewId = ticket?.id ?? null;
        }
      }

      return reply.status(200).send({
        ...result,
        tracedFrom: traced.source ?? 'explicit',
        songId: traced.songId,
        ...(optOutArtistId ? { optOutArtistId } : {}),
        ...(optOutReviewId ? { optOutReviewId } : {}),
      });
    } catch (err: any) {
      if (err instanceof RequestError) {
        return reply.status(err.statusCode).send({ error: err.message });
      }
      if (err instanceof VoiceInputError) {
        return reply.status(400).send({ error: err.message });
      }
      if (err?.code === 'FST_FILES_LIMIT') {
        return reply.status(400).send({ error: 'Upload one audio file' });
      }
      request.log.error(err);
      return reply.status(500).send({ error: 'Failed to process takedown request' });
    } finally {
      if (audioBuffer) audioBuffer.fill(0);
    }
  });
};
