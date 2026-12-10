import { createHash, randomBytes, randomUUID } from 'node:crypto';
import type { FastifyPluginAsync, FastifyRequest } from 'fastify';
import type { MultipartFile } from '@fastify/multipart';
import { verifyWalletSignature } from '../auth/challenge.js';
import type { Payload } from '../auth/token.js';
import { sanitizeClientError, sanitizeTaskError } from '../broker/errors.js';
import { stateStreams } from '../broker/stream.js';
import { subscribeChannel, valkey, withJobLock } from '../broker/valkey.js';
import {
  getSampleScanStatus,
  reconcileSampleScan,
  startSampleScan,
  subscribeScan,
} from '../checks/samples.js';
import { parseAddress } from '../databases/address.js';
import { listCohortEmbeddings } from '../databases/artists.js';
import { insertAttestation } from '../databases/attestations.js';
import { RequestError } from '../databases/error.js';
import { checkUserOrPair, readUser } from '../databases/guard.js';
import type { Scan } from '../databases/schema/scans.js';
import type { Verification, Stage } from '../databases/schema/verifications.js';
import {
  createVerification,
  getVerification,
  incrementVerificationAttempts,
  listExpiredVerifications,
  markVerificationsExpired,
  updateVerification,
} from '../databases/verifications.js';
import { deleteVoice, findVoiceByHash, getVoiceById, updateVoice } from '../databases/voices.js';
import { client as workerClient } from '../generation/client.js';
import { deleteFromR2, parseR2Url } from '../storage/bucket.js';
import { readAudio, uploadToR2 } from '../storage/r2.js';
import { artistMatcher, l2Normalize, type Matcher } from './artists.js';
import { checkLiveness, embedAudio, type EmbedResult } from './client.js';
import { validateVoiceFormat, VoiceInputError } from './format.js';
import { deriveWatermarkCode, MAX_TRAINING_CLIPS, voiceService } from './service.js';
import {
  generateChallengePhrase,
  matchChallengePhrase,
  transcribeChallenge,
  VOICE_POLICY,
} from './stt.js';
import { revokeVoice } from './takedown.js';

export { deriveWatermarkCode, VOICE_POLICY };

export const ATTESTATION_CLAUSES: readonly string[] = [
  'I have explicit permission from the voice owner to clone and use this voice.',
  'This audio does not belong to a protected public artist or commercial recording without authorization.',
  'I accept full personal legal and financial responsibility for this voice and its generated outputs.',
];

export const ATTESTATION_POLICY_HASH = createHash('sha256')
  .update(`${VOICE_POLICY.policyVersion}\n${ATTESTATION_CLAUSES.join('\n')}`, 'utf8')
  .digest('hex');

const TERMINAL_EVENT_STAGES = new Set<Stage>([
  'challenge',
  'attesting',
  'verified',
  'blocked',
  'expired',
]);

const DEFAULT_INSTRUCTION = 'Read aloud, then hum one steady note';
const SUNG_RETRY_INSTRUCTION = 'Sing or hum the phrase near the pitch of your vocal sample';
const EXTRA_CLIP_MIN_SPEAKER_COSINE = 0.55;

const sha256 = (value: Buffer | string) => createHash('sha256').update(value).digest('hex');

function warnVerify(context: string, err: unknown): void {
  console.warn(`[VoiceVerify] ${context}:`, err instanceof Error ? err.message : String(err));
}

function maxPairwiseCosine(reference: readonly number[][], probe: readonly number[][]): number {
  const refNorm = reference.map((v) => l2Normalize(v));
  const probeNorm = probe.map((v) => l2Normalize(v));
  let best = -1;
  for (const r of refNorm) {
    for (const p of probeNorm) {
      const len = Math.min(r.length, p.length);
      let acc = 0;
      for (let i = 0; i < len; i++) acc += r[i] * p[i];
      if (acc > best) best = acc;
    }
  }
  return best;
}

export interface ChallengePayload {
  phrase: string;
  expiresAt: string;
  instruction: string;
  remainingAttempts: number;
  maxAttempts: number;
  band?: 'pass' | 'borderline' | 'fail';
}

export interface AttestationPayload {
  verificationId: string;
  policyVersion: string;
  policyHash: string;
  nonce: string;
  message: string;
  clauses: string[];
  expiresAt: string;
}

interface StoredChallenge {
  phrase: string;
  expiresAt: string;
  instruction: string;
  encoder: string;
  referenceEmbeddings: number[][];
}

interface StoredReference {
  encoder: string;
  referenceEmbeddings: number[][];
  extension: string;
  mimeType: string;
}

interface StoredAttestation {
  verificationId: string;
  sampleHash: string;
  policyVersion: string;
  policyHash: string;
  nonce: string;
  issuedAt: string;
  expiresAt: string;
  userAddress: string;
  expectedMessage: string;
  extension: string;
  mimeType: string;
}

export function buildAttestationMessage(input: {
  verificationId: string;
  sampleHash: string;
  policyVersion: string;
  policyHash: string;
  address: string;
  nonce: string;
  issuedAt: string;
}): string {
  return [
    'RawChunks Voice Rights Attestation',
    `Verification: ${input.verificationId}`,
    `Sample SHA-256: ${input.sampleHash}`,
    `Policy Version: ${input.policyVersion}`,
    `Policy SHA-256: ${input.policyHash}`,
    `Signer: ${input.address}`,
    `Nonce: ${input.nonce}`,
    `Issued: ${input.issuedAt}`,
    '',
    ...ATTESTATION_CLAUSES,
  ].join('\n');
}

function challengeKey(id: string): string {
  return `verify:challenge:${id}`;
}

function referenceKey(id: string): string {
  return `verify:ref:${id}`;
}

function attestKey(id: string): string {
  return `verify:attest:${id}`;
}

function extraClipsKey(id: string): string {
  return `verify:clips:${id}`;
}

interface StagedExtraClip {
  stagingUrl: string;
  hash: string;
  filename: string;
  extension: string;
  mimeType: string;
  byteLength: number;
  scanId: string;
}

function verifyChannel(id: string): string {
  return `verify:events:${id}`;
}

async function publishVerification(id: string): Promise<void> {
  await valkey
    .publish(verifyChannel(id), JSON.stringify({ verification_id: id }))
    .catch((err) => warnVerify(`publishVerification(${id})`, err));
}

function serializeVerification(
  row: Verification,
  extra?: { challenge?: ChallengePayload | null; attestation?: AttestationPayload | null },
) {
  const remainingAttempts = Math.max(0, VOICE_POLICY.maxAttempts - (row.attempts ?? 0));
  return {
    id: row.id,
    creator: row.creator,
    name: row.name,
    mode: row.mode,
    stage: row.stage,
    sample_hash: row.sample_hash,
    duration_sec: row.duration_sec ?? null,
    scan_id: row.scan_id ?? null,
    artist_score: row.artist_score ?? null,
    artist_band: row.artist_band ?? null,
    attempts: row.attempts ?? 0,
    remaining_attempts: remainingAttempts,
    liveness_score: row.liveness_score ?? null,
    speaker_score: row.speaker_score ?? null,
    biometric_consent_at:
      row.biometric_consent_at instanceof Date
        ? row.biometric_consent_at.toISOString()
        : row.biometric_consent_at ?? null,
    voice_id: row.voice_id ?? null,
    error: row.error ?? null,
    expires_at:
      row.expires_at instanceof Date ? row.expires_at.toISOString() : row.expires_at ?? null,
    created_at:
      row.created_at instanceof Date ? row.created_at.toISOString() : String(row.created_at),
    updated_at:
      row.updated_at instanceof Date ? row.updated_at.toISOString() : row.updated_at ?? undefined,
    ...(extra?.challenge !== undefined ? { challenge: extra.challenge } : {}),
    ...(extra?.attestation !== undefined ? { attestation: extra.attestation } : {}),
  };
}

function multipartText(fields: MultipartFile['fields'], key: string): string | undefined {
  const field = fields[key];
  if (field === undefined) return undefined;
  if (!field || typeof field !== 'object' || Array.isArray(field) || !('value' in field) || typeof field.value !== 'string') {
    throw new VoiceInputError('Multipart text fields must be supplied once');
  }
  return field.value;
}

function inferExtensionFromUrl(url: string, fallback = 'wav'): string {
  const parsed = parseR2Url(url);
  const path = parsed?.key ?? url;
  const lastDot = path.lastIndexOf('.');
  if (lastDot < 0) return fallback;
  const ext = path.slice(lastDot + 1).toLowerCase();
  if (ext.length >= 2 && ext.length <= 5 && /^[a-z0-9]+$/.test(ext)) {
    return ext;
  }
  return fallback;
}

function mimeForExtension(ext: string): string {
  switch (ext.toLowerCase()) {
    case 'mp3':
      return 'audio/mpeg';
    case 'flac':
      return 'audio/flac';
    case 'ogg':
      return 'audio/ogg';
    case 'aac':
      return 'audio/aac';
    case 'm4a':
      return 'audio/mp4';
    case 'webm':
      return 'audio/webm';
    default:
      return 'audio/wav';
  }
}

async function purgeStagingAsset(stagingUrl?: string | null): Promise<void> {
  if (!stagingUrl) return;
  const parsed = parseR2Url(stagingUrl);
  if (parsed && parsed.bucket === 'versions' && parsed.key.startsWith('staging/voices/')) {
    await deleteFromR2('versions', parsed.key).catch((err) => {
      warnVerify(`purgeStagingAsset(${parsed.key})`, err);
      return false;
    });
  }
}

async function purgeExtraClips(id: string): Promise<void> {
  const raw = await valkey.get(extraClipsKey(id)).catch((err) => {
    warnVerify(`purgeExtraClips.get(${id})`, err);
    return null;
  });
  if (!raw) return;
  try {
    const items = JSON.parse(raw) as StagedExtraClip[];
    if (Array.isArray(items)) {
      for (const item of items) {
        await purgeStagingAsset(item?.stagingUrl);
      }
    }
  } catch (err) {
    warnVerify(`purgeExtraClips.parse(${id})`, err);
  }
  await valkey.del(extraClipsKey(id)).catch((err) => {
    warnVerify(`purgeExtraClips.del(${id})`, err);
    return 0;
  });
}

async function promoteExtraClips(
  verificationId: string,
  voiceId: string,
  deps: VerifyDeps,
): Promise<Array<{ url: string; hash: string; filename: string; mime_type: string; byte_length: number }>> {
  const raw = await valkey.get(extraClipsKey(verificationId)).catch((err) => {
    warnVerify(`promoteExtraClips.get(${verificationId})`, err);
    return null;
  });
  if (!raw) return [];
  let items: StagedExtraClip[] = [];
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) items = parsed;
  } catch (err) {
    warnVerify(`promoteExtraClips.parse(${verificationId})`, err);
    return [];
  }
  const validItems = items.filter((item): item is StagedExtraClip => Boolean(item?.stagingUrl));
  if (validItems.length === 0) {
    await valkey.del(extraClipsKey(verificationId)).catch((err) => {
      warnVerify(`promoteExtraClips.delEmpty(${verificationId})`, err);
      return 0;
    });
    return [];
  }

  for (const item of validItems) {
    if (!item.scanId) {
      await purgeExtraClips(verificationId);
      throw new RequestError('Uploaded audio clip is missing copyright verification metadata.', 422);
    }
    let scan = await deps.getSampleScanStatus(item.scanId);
    if (!scan || scan.status === 'pending' || scan.status === 'processing') {
      scan =
        (await deps.reconcileSampleScan(item.scanId).catch((err) => {
          warnVerify(`promoteExtraClips.reconcile(${item.scanId})`, err);
          return scan;
        })) ?? scan;
    }
    if (!scan || scan.status === 'pending' || scan.status === 'processing') {
      throw new RequestError(
        'Additional voice clip copyright verification is still pending. Please retry shortly.',
        409,
      );
    }
    if (scan.status !== 'ready' || (scan.risk !== 'clear' && scan.risk !== 'exempt')) {
      await purgeExtraClips(verificationId);
      throw new RequestError(
        'One of the uploaded clips did not clear copyright verification and cannot be used.',
        422,
      );
    }
  }

  const promoted: Array<{ url: string; hash: string; filename: string; mime_type: string; byte_length: number }> = [];
  for (let i = 0; i < validItems.length; i++) {
    const item = validItems[i];
    const loaded = await deps.readAudio(item.stagingUrl);
    try {
      const destKey = `uploads/${voiceId}-clip-${i + 1}.${item.extension}`;
      const url = await deps.uploadToR2('versions', destKey, loaded.buffer, item.mimeType);
      promoted.push({
        url,
        hash: item.hash,
        filename: item.filename,
        mime_type: item.mimeType,
        byte_length: loaded.buffer.byteLength,
      });
    } finally {
      loaded.buffer.fill(0);
    }
    await purgeStagingAsset(item.stagingUrl);
  }
  await valkey.del(extraClipsKey(verificationId)).catch((err) => {
    warnVerify(`promoteExtraClips.del(${verificationId})`, err);
    return 0;
  });
  return promoted;
}