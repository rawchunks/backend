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
import { requestRfc3161Timestamp } from '../generation/provenance.js';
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

async function clearEphemeralState(id: string): Promise<void> {
  await purgeExtraClips(id);
  await valkey.del(challengeKey(id), referenceKey(id), attestKey(id), extraClipsKey(id)).catch((err) => {
    warnVerify(`clearEphemeralState(${id})`, err);
    return 0;
  });
}

async function isolateIfNeeded(
  verification: Verification,
  buffer: Buffer,
  filename: string,
  embed: EmbedResult,
  deps: VerifyDeps,
): Promise<EmbedResult> {
  if (!embed.needs_isolation) return embed;

  const taskId = `verify-iso-${verification.id}`;
  const separated = await deps.worker.separate(
    {
      src_audio_path: verification.staging_url,
      stem_type: 'lead',
      model: '6stem',
      wait: true,
    },
    { idempotencyKey: taskId },
  );

  let vocalUrl = separated.stems?.lead ?? separated.stems?.vocals;
  if (!vocalUrl && (separated.status === 'pending' || separated.status === 'processing')) {
    const { subscribeTask } = await import('../broker/valkey.js');
    const deadline = Date.now() + 18_000;
    let wake: (() => void) | null = null;
    const triggerWake = () => {
      const fn = wake;
      wake = null;
      fn?.();
    };
    const stopSub = await subscribeTask(
      separated.task_id,
      () => triggerWake(),
      () => triggerWake(),
    ).catch((err) => {
      warnVerify(`isolateIfNeeded.subscribe(${separated.task_id})`, err);
      return null;
    });
    try {
      while (Date.now() < deadline) {
        const queried = await deps.worker.queryResult([separated.task_id], 'acestep-v15-xl-base');
        const item = queried.results[separated.task_id];
        const stemUrl = item?.stems?.lead ?? item?.stems?.vocals;
        if (item?.status === 'ready' && stemUrl) {
          vocalUrl = stemUrl;
          break;
        }
        if (item?.status === 'error') break;
        const remaining = deadline - Date.now();
        if (remaining <= 0) break;
        await new Promise<void>((resolve) => {
          let settled = false;
          const finish = () => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            if (wake === finish) wake = null;
            resolve();
          };
          wake = finish;
          const timer = setTimeout(finish, Math.min(1500, remaining));
          timer.unref?.();
        });
      }
    } finally {
      await stopSub?.().catch((err) => warnVerify(`isolateIfNeeded.stopSub(${separated.task_id})`, err));
    }
  }

  if (!vocalUrl || vocalUrl === verification.staging_url) {
    return embed;
  }

  const isolated = await deps.readAudio(vocalUrl);
  try {
    return await deps.embedAudio(isolated.buffer, filename, {
      minActiveSec: VOICE_POLICY.minActiveSec,
    });
  } finally {
    isolated.buffer.fill(0);
  }
}

async function mintChallenge(
  id: string,
  input: {
    encoder: string;
    referenceEmbeddings: number[][];
    extension: string;
    mimeType: string;
    attempts: number;
    instruction?: string;
    band?: 'pass' | 'borderline' | 'fail';
  },
): Promise<{ challenge: ChallengePayload; challengeHash: string }> {
  const phrase = generateChallengePhrase(6);
  const expiresAt = new Date(Date.now() + VOICE_POLICY.challengeTtlSec * 1000).toISOString();
  const instruction = input.instruction ?? DEFAULT_INSTRUCTION;
  const stored: StoredChallenge = {
    phrase,
    expiresAt,
    instruction,
    encoder: input.encoder,
    referenceEmbeddings: input.referenceEmbeddings,
  };
  const ref: StoredReference = {
    encoder: input.encoder,
    referenceEmbeddings: input.referenceEmbeddings,
    extension: input.extension,
    mimeType: input.mimeType,
  };
  await Promise.all([
    valkey.set(challengeKey(id), JSON.stringify(stored), 'EX', VOICE_POLICY.challengeTtlSec),
    valkey.set(referenceKey(id), JSON.stringify(ref), 'EX', 600),
  ]);
  return {
    challenge: {
      phrase,
      expiresAt,
      instruction,
      remainingAttempts: Math.max(0, VOICE_POLICY.maxAttempts - input.attempts),
      maxAttempts: VOICE_POLICY.maxAttempts,
      ...(input.band ? { band: input.band } : {}),
    },
    challengeHash: sha256(phrase),
  };
}

async function mintAttestation(
  verification: Verification,
  userAddress: string,
  extension: string,
  mimeType: string,
): Promise<AttestationPayload> {
  const nonce = randomBytes(16).toString('hex');
  const issuedAt = new Date().toISOString();
  const expiresAt = new Date(Date.now() + VOICE_POLICY.attestTtlSec * 1000).toISOString();
  const message = buildAttestationMessage({
    verificationId: verification.id,
    sampleHash: verification.sample_hash,
    policyVersion: VOICE_POLICY.policyVersion,
    policyHash: ATTESTATION_POLICY_HASH,
    address: userAddress,
    nonce,
    issuedAt,
  });
  const stored: StoredAttestation = {
    verificationId: verification.id,
    sampleHash: verification.sample_hash,
    policyVersion: VOICE_POLICY.policyVersion,
    policyHash: ATTESTATION_POLICY_HASH,
    nonce,
    issuedAt,
    expiresAt,
    userAddress,
    expectedMessage: message,
    extension,
    mimeType,
  };
  await valkey.set(attestKey(verification.id), JSON.stringify(stored), 'EX', VOICE_POLICY.attestTtlSec);
  return {
    verificationId: verification.id,
    policyVersion: VOICE_POLICY.policyVersion,
    policyHash: ATTESTATION_POLICY_HASH,
    nonce,
    message,
    clauses: [...ATTESTATION_CLAUSES],
    expiresAt,
  };
}

export interface VerifyDeps {
  startSampleScan: typeof startSampleScan;
  getSampleScanStatus: typeof getSampleScanStatus;
  reconcileSampleScan: typeof reconcileSampleScan;
  embedAudio: typeof embedAudio;
  checkLiveness: typeof checkLiveness;
  transcribeChallenge: typeof transcribeChallenge;
  matcher: Matcher;
  listCohortEmbeddings: typeof listCohortEmbeddings;
  worker: Pick<typeof workerClient, 'separate' | 'queryResult'>;
  uploadToR2: typeof uploadToR2;
  readAudio: typeof readAudio;
  deleteFromR2: typeof deleteFromR2;
  verifyWalletSignature: typeof verifyWalletSignature;
  insertAttestation: typeof insertAttestation;
  requestTimestampToken: typeof requestRfc3161Timestamp;
  revokeVoice: typeof revokeVoice;
  promoteVoice: typeof voiceService.promoteVerifiedVoice;
}

const defaultVerifyDeps: VerifyDeps = {
  startSampleScan,
  getSampleScanStatus,
  reconcileSampleScan,
  embedAudio,
  checkLiveness,
  transcribeChallenge,
  matcher: artistMatcher,
  listCohortEmbeddings,
  worker: workerClient,
  uploadToR2,
  readAudio,
  deleteFromR2,
  verifyWalletSignature,
  insertAttestation,
  requestTimestampToken: requestRfc3161Timestamp,
  revokeVoice,
  promoteVoice: (input) => voiceService.promoteVerifiedVoice(input),
};

interface AdvanceOutcome {
  verification: Verification;
  challenge?: ChallengePayload | null;
  attestation?: AttestationPayload | null;
  error?: string;
}

async function advanceAfterClearScan(
  verification: Verification,
  buffer: Buffer,
  filename: string,
  extension: string,
  mimeType: string,
  userAddress: string,
  deps: VerifyDeps,
  precomputedEmbed?: EmbedResult,
): Promise<AdvanceOutcome> {
  const initialEmbed =
    precomputedEmbed ??
    (await deps.embedAudio(buffer, filename, {
      minActiveSec: VOICE_POLICY.minActiveSec,
    }));
  const embed = await isolateIfNeeded(verification, buffer, filename, initialEmbed, deps);

  if (embed.active_sec < VOICE_POLICY.minActiveSec || embed.embeddings.length === 0) {
    const error = `Audio must contain at least ${VOICE_POLICY.minActiveSec} seconds of clear vocals.`;
    await purgeStagingAsset(verification.staging_url);
    await clearEphemeralState(verification.id);
    const blocked =
      (await updateVerification(verification.id, {
        stage: 'blocked',
        duration_sec: embed.total_sec,
        error,
      })) ?? { ...verification, stage: 'blocked' as const, duration_sec: embed.total_sec, error };
    await publishVerification(verification.id);
    return { verification: blocked, error };
  }

  if (verification.mode === 'self') {
    const { challenge, challengeHash } = await mintChallenge(verification.id, {
      encoder: embed.encoder,
      referenceEmbeddings: embed.embeddings,
      extension,
      mimeType,
      attempts: verification.attempts,
    });
    const updated =
      (await updateVerification(verification.id, {
        stage: 'challenge',
        duration_sec: embed.total_sec,
        challenge_hash: challengeHash,
        error: null,
      })) ?? {
        ...verification,
        stage: 'challenge' as const,
        duration_sec: embed.total_sec,
        challenge_hash: challengeHash,
        error: null,
      };
    await publishVerification(verification.id);
    return { verification: updated, challenge };
  }

  const artistMatch = await deps.matcher.match(embed.embeddings, { encoder: embed.encoder });
  if (artistMatch.band === 'blocked') {
    const error = 'Matches a protected recording or public artist and cannot be cloned.';
    await purgeStagingAsset(verification.staging_url);
    await clearEphemeralState(verification.id);
    const blocked =
      (await updateVerification(verification.id, {
        stage: 'blocked',
        duration_sec: embed.total_sec,
        artist_score: artistMatch.score,
        artist_band: 'blocked',
        error,
      })) ?? {
        ...verification,
        stage: 'blocked' as const,
        duration_sec: embed.total_sec,
        artist_score: artistMatch.score,
        artist_band: 'blocked' as const,
        error,
      };
    await publishVerification(verification.id);
    return { verification: blocked, error };
  }

  const attestation = await mintAttestation(verification, userAddress, extension, mimeType);
  const updated =
    (await updateVerification(verification.id, {
      stage: 'attesting',
      duration_sec: embed.total_sec,
      artist_score: artistMatch.score,
      artist_band: artistMatch.band,
      error: null,
    })) ?? {
      ...verification,
      stage: 'attesting' as const,
      duration_sec: embed.total_sec,
      artist_score: artistMatch.score,
      artist_band: artistMatch.band,
      error: null,
    };
  await publishVerification(verification.id);
  return { verification: updated, attestation };
}

async function applyScanResultToVerification(
  verification: Verification,
  scan: Scan,
  userAddress: string,
  deps: VerifyDeps,
  inlineAudio?: {
    buffer: Buffer;
    filename: string;
    extension: string;
    mimeType: string;
    precomputedEmbed?: EmbedResult;
  },
): Promise<AdvanceOutcome> {
  if (scan.status === 'error') {
    const error = 'Voice screening failed. Please try again.';
    await purgeStagingAsset(verification.staging_url);
    await clearEphemeralState(verification.id);
    const blocked =
      (await updateVerification(verification.id, {
        stage: 'blocked',
        scan_id: scan.id,
        error,
      })) ?? { ...verification, stage: 'blocked' as const, scan_id: scan.id, error };
    await publishVerification(verification.id);
    return { verification: blocked, error };
  }

  if (scan.status !== 'ready') {
    return { verification };
  }

  if (scan.risk === 'match' || scan.risk === 'caution') {
    const error = 'Matches a protected recording or public artist and cannot be cloned.';
    await purgeStagingAsset(verification.staging_url);
    await clearEphemeralState(verification.id);
    const blocked =
      (await updateVerification(verification.id, {
        stage: 'blocked',
        scan_id: scan.id,
        duration_sec: scan.duration_sec ?? verification.duration_sec,
        error,
      })) ?? { ...verification, stage: 'blocked' as const, scan_id: scan.id, error };
    await publishVerification(verification.id);
    return { verification: blocked, error };
  }

  let audioBuffer: Buffer;
  let filename: string;
  let extension: string;
  let mimeType: string;
  let ownsBuffer = false;

  if (inlineAudio) {
    audioBuffer = inlineAudio.buffer;
    filename = inlineAudio.filename;
    extension = inlineAudio.extension;
    mimeType = inlineAudio.mimeType;
  } else {
    const fetched = await deps.readAudio(verification.staging_url);
    audioBuffer = fetched.buffer;
    extension = inferExtensionFromUrl(verification.staging_url, 'wav');
    filename = `staged.${extension}`;
    mimeType = fetched.contentType || mimeForExtension(extension);
    ownsBuffer = true;
  }

  try {
    return await advanceAfterClearScan(
      verification,
      audioBuffer,
      filename,
      extension,
      mimeType,
      userAddress,
      deps,
      inlineAudio?.precomputedEmbed,
    );
  } finally {
    if (ownsBuffer) audioBuffer.fill(0);
  }
}

async function readStoredChallenge(id: string): Promise<ChallengePayload | null> {
  const raw = await valkey.get(challengeKey(id)).catch((err) => {
    warnVerify(`readStoredChallenge.get(${id})`, err);
    return null;
  });
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as StoredChallenge;
    const verification = await getVerification(id);
    return {
      phrase: parsed.phrase,
      expiresAt: parsed.expiresAt,
      instruction: parsed.instruction,
      remainingAttempts: Math.max(0, VOICE_POLICY.maxAttempts - (verification?.attempts ?? 0)),
      maxAttempts: VOICE_POLICY.maxAttempts,
    };
  } catch (err) {
    warnVerify(`readStoredChallenge.parse(${id})`, err);
    return null;
  }
}

async function readStoredAttestation(id: string): Promise<AttestationPayload | null> {
  const raw = await valkey.get(attestKey(id)).catch((err) => {
    warnVerify(`readStoredAttestation.get(${id})`, err);
    return null;
  });
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as StoredAttestation;
    return {
      verificationId: parsed.verificationId,
      policyVersion: parsed.policyVersion,
      policyHash: parsed.policyHash,
      nonce: parsed.nonce,
      message: parsed.expectedMessage,
      clauses: [...ATTESTATION_CLAUSES],
      expiresAt: parsed.expiresAt,
    };
  } catch (err) {
    warnVerify(`readStoredAttestation.parse(${id})`, err);
    return null;
  }
}

function errorReply(reply: any, error: any, fallback: string) {
  if (error instanceof RequestError) {
    return reply.status(error.statusCode).send({ error: sanitizeClientError(error, fallback) });
  }
  if (error instanceof VoiceInputError) {
    return reply.status(400).send({ error: sanitizeClientError(error, 'Invalid audio input') });
  }
  if (error?.code === 'FST_REQ_FILE_TOO_LARGE') {
    return reply.status(413).send({ error: 'Audio file exceeds upload limit' });
  }
  if (error?.code === 'FST_FILES_LIMIT') {
    return reply.status(400).send({ error: `Upload at most ${MAX_TRAINING_CLIPS} audio files` });
  }
  if (error?.statusCode === 400) {
    return reply.status(400).send({ error: 'Invalid upload request' });
  }
  return reply.status(500).send({ error: sanitizeClientError(error, fallback) });
}

export async function stageVerificationFromBuffer(
  input: {
    userAddress: string;
    buffer: Buffer;
    filename: string;
    mimeType: string;
    mode: 'self' | 'other';
    name?: string;
    biometricConsent?: boolean;
  },
  overrides: Partial<VerifyDeps> = {},
): Promise<{
  statusCode: number;
  payload: Record<string, unknown>;
}> {
  const deps: VerifyDeps = { ...defaultVerifyDeps, ...overrides };
  if (!input.biometricConsent) {
    throw new RequestError('Biometric comparison consent is required before voice verification', 400);
  }
  const extension = validateVoiceFormat(input.buffer, input.filename, input.mimeType);
  const sampleHash = sha256(input.buffer);
  const fallbackName = input.filename.includes('.')
    ? input.filename.slice(0, input.filename.lastIndexOf('.'))
    : input.filename;
  const voiceName = (input.name?.trim() || fallbackName || 'Custom Voice').slice(0, 80);

  const id = `ver-${randomUUID()}`;
  const stagingKey = `staging/voices/${id}.${extension}`;
  const stagingUrl = await deps.uploadToR2('versions', stagingKey, input.buffer, input.mimeType);

  let verification = await createVerification({
    id,
    creator: input.userAddress,
    name: voiceName,
    mode: input.mode,
    stage: 'scanning',
    staging_url: stagingUrl,
    sample_hash: sampleHash,
    biometric_consent_at: new Date(),
    expires_at: new Date(Date.now() + VOICE_POLICY.stagingTtlSec * 1000),
  });

  const { scan } = await deps.startSampleScan({
    kind: 'voice',
    creator: input.userAddress,
    buffer: input.buffer,
    filename: input.filename,
    contentType: input.mimeType,
  });

  verification =
    (await updateVerification(verification.id, {
      scan_id: scan.id,
      duration_sec: scan.duration_sec ?? null,
    })) ?? { ...verification, scan_id: scan.id };

  if (scan.status === 'pending' || scan.status === 'processing') {
    return {
      statusCode: 202,
      payload: {
        verification: serializeVerification(verification),
        scan,
      },
    };
  }

  const outcome = await applyScanResultToVerification(
    verification,
    scan,
    input.userAddress,
    deps,
    { buffer: input.buffer, filename: input.filename, extension, mimeType: input.mimeType },
  );

  const payload = {
    verification: serializeVerification(outcome.verification, {
      challenge: outcome.challenge,
      attestation: outcome.attestation,
    }),
    ...(outcome.challenge ? { challenge: outcome.challenge } : {}),
    ...(outcome.attestation ? { attestation: outcome.attestation } : {}),
    scan,
    ...(outcome.error ? { error: outcome.error } : {}),
  };

  return {
    statusCode: outcome.verification.stage === 'blocked' ? 422 : 200,
    payload,
  };
}

export async function purgeExpiredVerifications(): Promise<number> {
  const expired = await listExpiredVerifications(new Date(), 100);
  if (expired.length === 0) return 0;
  for (const row of expired) {
    await purgeStagingAsset(row.staging_url);
    await clearEphemeralState(row.id);
  }
  const marked = await markVerificationsExpired(expired.map((r) => r.id));
  return marked.length;
}

export function createVerifyVoiceRoutes(
  overrides: Partial<VerifyDeps> = {},
): FastifyPluginAsync {
  const deps: VerifyDeps = { ...defaultVerifyDeps, ...overrides };

  return async (app) => {
    const streamState = stateStreams(app);

    // Flows 0–2 intake: stage audio (1..10 clips), run Stage 0 commercial scan, then Flow 1 challenge or Flow 2->3 attestation
    app.post('/verify', async (req, reply) => {
      const uploadedClips: Array<{ file: MultipartFile; buffer: Buffer }> = [];
      try {
        const userAddress = readUser(req);
        for await (const file of req.files({ limits: { files: MAX_TRAINING_CLIPS } })) {
          const buf = await file.toBuffer();
          uploadedClips.push({ file, buffer: buf });
        }
        if (uploadedClips.length === 0) {
          return reply.status(400).send({ error: 'Audio file is required' });
        }
        const primary = uploadedClips[0];
        const data = primary.file;
        const buffer = primary.buffer;

        const modeRaw = multipartText(data.fields, 'mode')?.trim();
        if (modeRaw !== 'self' && modeRaw !== 'other') {
          return reply.status(400).send({ error: 'Choose whose voice this is before continuing' });
        }
        const nameRaw = multipartText(data.fields, 'name')?.trim();
        const biometricRaw = multipartText(data.fields, 'biometricConsent')?.trim().toLowerCase();
        const biometricConsent = biometricRaw === 'true' || biometricRaw === '1';

        if (!biometricConsent) {
          return reply.status(400).send({
            error: 'Biometric comparison consent is required before voice verification',
          });
        }

        const mimeType = data.mimetype || 'audio/wav';
        const extension = validateVoiceFormat(buffer, data.filename, mimeType);
        const extraValidated: Array<{ buffer: Buffer; filename: string; mimeType: string; extension: string; hash: string }> = [];
        for (let i = 1; i < uploadedClips.length; i++) {
          const clip = uploadedClips[i];
          const clipMime = clip.file.mimetype || 'audio/wav';
          const clipExt = validateVoiceFormat(clip.buffer, clip.file.filename, clipMime);
          extraValidated.push({
            buffer: clip.buffer,
            filename: clip.file.filename,
            mimeType: clipMime,
            extension: clipExt,
            hash: sha256(clip.buffer),
          });
        }

        const sampleHash = sha256(buffer);
        const fallbackName = data.filename.includes('.')
          ? data.filename.slice(0, data.filename.lastIndexOf('.'))
          : data.filename;
        const voiceName = (nameRaw || fallbackName || 'Custom Voice').slice(0, 80);

        const id = `ver-${randomUUID()}`;
        const stagingKey = `staging/voices/${id}.${extension}`;
        const stagingUrl = await deps.uploadToR2('versions', stagingKey, buffer, mimeType);

        // Screen (copyright + speaker-embedding + protected/opt-out artist check) and stage any additional clips.
        const stagedExtras: StagedExtraClip[] = [];
        let primaryEmbedForExtras: EmbedResult | null = null;
        if (extraValidated.length > 0) {
          primaryEmbedForExtras = await deps.embedAudio(buffer, data.filename, {
            minActiveSec: VOICE_POLICY.minActiveSec,
          });
        }
        const cleanupStagedClips = async () => {
          await purgeStagingAsset(stagingUrl);
          for (const item of stagedExtras) await purgeStagingAsset(item.stagingUrl);
        };
        for (let i = 0; i < extraValidated.length; i++) {
          const clip = extraValidated[i];
          const extraScan = await deps.startSampleScan({
            kind: 'voice',
            creator: userAddress,
            buffer: clip.buffer,
            filename: clip.filename,
            contentType: clip.mimeType,
          });
          const extraReady = extraScan.scan.status === 'ready';
          const extraCleared = extraReady && (extraScan.scan.risk === 'clear' || extraScan.scan.risk === 'exempt');
          const extraPending = extraScan.scan.status === 'pending' || extraScan.scan.status === 'processing';
          if (!extraCleared && !extraPending) {
            await cleanupStagedClips();
            return reply.status(422).send({
              error: 'One of the uploaded clips did not clear copyright verification and cannot be used.',
              scan: extraScan.scan,
            });
          }

          const clipEmbed = await deps.embedAudio(clip.buffer, clip.filename, {
            minActiveSec: VOICE_POLICY.minActiveSec,
          });
          if (!clipEmbed || clipEmbed.active_sec < VOICE_POLICY.minActiveSec || !Array.isArray(clipEmbed.embeddings) || clipEmbed.embeddings.length === 0) {
            await cleanupStagedClips();
            return reply.status(422).send({
              error: `Every uploaded clip must contain at least ${VOICE_POLICY.minActiveSec} seconds of clear vocals.`,
            });
          }

          const clipArtistMatch = await deps.matcher.match(clipEmbed.embeddings, {
            encoder: clipEmbed.encoder,
          });
          if (clipArtistMatch.band === 'blocked') {
            await cleanupStagedClips();
            return reply.status(422).send({
              error: 'One of the uploaded clips matches a protected recording or public artist and cannot be cloned.',
            });
          }

          if (primaryEmbedForExtras && primaryEmbedForExtras.embeddings.length > 0) {
            const similarity = maxPairwiseCosine(primaryEmbedForExtras.embeddings, clipEmbed.embeddings);
            if (similarity < EXTRA_CLIP_MIN_SPEAKER_COSINE) {
              await cleanupStagedClips();
              return reply.status(422).send({
                error: 'All uploaded voice clips must belong to the same speaker.',
              });
            }
          }

          const extraKey = `staging/voices/${id}-clip-${i + 1}.${clip.extension}`;
          const extraUrl = await deps.uploadToR2('versions', extraKey, clip.buffer, clip.mimeType);
          stagedExtras.push({
            stagingUrl: extraUrl,
            hash: clip.hash,
            filename: clip.filename,
            extension: clip.extension,
            mimeType: clip.mimeType,
            byteLength: clip.buffer.byteLength,
            scanId: extraScan.scan.id,
          });
        }
        if (stagedExtras.length > 0) {
          await valkey
            .set(extraClipsKey(id), JSON.stringify(stagedExtras), 'EX', VOICE_POLICY.stagingTtlSec)
            .catch((err) => {
              console.warn(
                '[VoiceVerify] Failed to persist staged extra clips in Valkey:',
                id,
                err instanceof Error ? err.message : String(err),
              );
            });
        }

        let verification = await createVerification({
          id,
          creator: userAddress,
          name: voiceName,
          mode: modeRaw,
          stage: 'scanning',
          staging_url: stagingUrl,
          sample_hash: sampleHash,
          biometric_consent_at: modeRaw === 'self' ? new Date() : null,
          expires_at: new Date(Date.now() + VOICE_POLICY.stagingTtlSec * 1000),
        });

        const { scan } = await deps.startSampleScan({
          kind: 'voice',
          creator: userAddress,
          buffer,
          filename: data.filename,
          contentType: mimeType,
        });

        verification =
          (await updateVerification(verification.id, {
            scan_id: scan.id,
            duration_sec: scan.duration_sec ?? null,
          })) ?? { ...verification, scan_id: scan.id };

        if (scan.status === 'pending' || scan.status === 'processing') {
          return reply.status(202).send({
            verification: serializeVerification(verification),
            scan,
          });
        }

        const outcome = await applyScanResultToVerification(
          verification,
          scan,
          userAddress,
          deps,
          {
            buffer,
            filename: data.filename,
            extension,
            mimeType,
            ...(primaryEmbedForExtras ? { precomputedEmbed: primaryEmbedForExtras } : {}),
          },
        );

        const payload = {
          verification: serializeVerification(outcome.verification, {
            challenge: outcome.challenge,
            attestation: outcome.attestation,
          }),
          ...(outcome.challenge ? { challenge: outcome.challenge } : {}),
          ...(outcome.attestation ? { attestation: outcome.attestation } : {}),
          scan,
          ...(outcome.error ? { error: outcome.error } : {}),
        };

        if (outcome.verification.stage === 'blocked') {
          await purgeExtraClips(verification.id);
          return reply.status(422).send(payload);
        }
        return reply.status(200).send(payload);
      } catch (err: any) {
        req.log.error(err);
        return errorReply(reply, err, 'Could not submit audio sample for verification');
      } finally {
        for (const clip of uploadedClips) clip.buffer.fill(0);
      }
    });

    // Live NDJSON event stream for Flows 0–2 async screening transitions
    app.get<{ Params: { id: string } }>('/verify/:id/events', async (req, reply) => {
      try {
        const userAddress = readUser(req);
        const initial = await getVerification(req.params.id);
        if (!initial) {
          return reply.status(404).send({ error: 'Verification not found' });
        }
        await checkUserOrPair(userAddress, initial.creator);

        return streamState(req, reply, {
          read: async () => {
            let current = await getVerification(req.params.id);
            if (!current) throw new Error('Verification not found');
            await checkUserOrPair(userAddress, current.creator);

            let scan: Scan | null = null;
            let challenge: ChallengePayload | null = null;
            let attestation: AttestationPayload | null = null;

            if (current.stage === 'scanning' && current.scan_id) {
              scan =
                (await deps.getSampleScanStatus(current.scan_id)) ??
                (await deps.reconcileSampleScan(current.scan_id).catch((err) => {
                  warnVerify(`stream.reconcileInitial(${current!.scan_id})`, err);
                  return null;
                }));
              if (scan && (scan.status === 'pending' || scan.status === 'processing')) {
                scan =
                  (await deps.reconcileSampleScan(current.scan_id).catch((err) => {
                    warnVerify(`stream.reconcilePending(${current!.scan_id})`, err);
                    return scan;
                  })) ?? scan;
              }
              if (scan && (scan.status === 'ready' || scan.status === 'error')) {
                const outcome = await withJobLock(`verify:advance:${current.id}`, async () => {
                  const latest = await getVerification(current!.id);
                  if (!latest || latest.stage !== 'scanning') {
                    return { verification: latest ?? current! };
                  }
                  return applyScanResultToVerification(latest, scan!, userAddress, deps);
                });
                current = outcome.verification;
                challenge = outcome.challenge ?? null;
                attestation = outcome.attestation ?? null;
              }
            } else if (current.scan_id) {
              scan = await deps.getSampleScanStatus(current.scan_id).catch((err) => {
                warnVerify(`stream.getSampleScanStatus(${current!.scan_id})`, err);
                return null;
              });
            }

            if (current.stage === 'challenge' && !challenge) {
              challenge = await readStoredChallenge(current.id);
            }
            if (current.stage === 'attesting' && !attestation) {
              attestation = await readStoredAttestation(current.id);
            }

            const rawVoice =
              current.stage === 'verified' && current.voice_id
                ? await voiceService.getVoice(current.voice_id).catch((err) => {
                    warnVerify(`stream.getVoice(${current!.voice_id})`, err);
                    return null;
                  })
                : null;
            const voice =
              rawVoice && rawVoice.creator !== userAddress
                ? { ...rawVoice, creator: userAddress }
                : rawVoice;

            const type =
              current.stage === 'challenge'
                ? 'challenge'
                : current.stage === 'attesting'
                  ? 'attestation'
                  : current.stage === 'verified'
                    ? 'complete'
                    : current.stage === 'blocked'
                      ? 'blocked'
                      : 'status';

            return {
              type,
              verification: serializeVerification(current, {
                ...(challenge ? { challenge } : {}),
                ...(attestation ? { attestation } : {}),
              }),
              ...(challenge ? { challenge } : {}),
              ...(attestation ? { attestation } : {}),
              ...(voice ? { voice } : {}),
              ...(scan ? { scan } : {}),
              ...(current.error && current.stage !== 'expired'
                ? { error: sanitizeTaskError(current.error, 'Voice verification failed. Please try again.') }
                : {}),
            };
          },
          terminal: (state) => TERMINAL_EVENT_STAGES.has(state.verification.stage),
          subscribe: async (message, error) => {
            const stops: Array<() => Promise<void>> = [];
            stops.push(await subscribeChannel(verifyChannel(req.params.id), message, error));
            if (initial.scan_id) {
              stops.push(await subscribeScan(initial.scan_id, message, error));
            }
            return async () => {
              await Promise.allSettled(stops.map((fn) => fn()));
            };
          },
          intervalMs: 3000,
        });
      } catch (err: any) {
        req.log.error(err);
        return errorReply(reply, err, 'Could not follow voice verification');
      }
    });

    // Flow 1: Live microphone challenge-response verification
    app.post<{ Params: { id: string } }>('/verify/:id/live', async (req, reply) => {
      let liveBuffer: Buffer | undefined;
      try {
        const userAddress = readUser(req);
        const verification = await getVerification(req.params.id);
        if (!verification) {
          return reply.status(404).send({ error: 'Verification not found' });
        }
        await checkUserOrPair(userAddress, verification.creator);

        if (verification.mode !== 'self') {
          return reply.status(400).send({ error: 'Live check applies only to personal voices' });
        }
        if (verification.stage !== 'challenge') {
          return reply.status(409).send({ error: 'Verification is not awaiting a live recording' });
        }
        if (verification.expires_at.getTime() <= Date.now()) {
          await purgeStagingAsset(verification.staging_url);
          await clearEphemeralState(verification.id);
          const [expired] = await markVerificationsExpired([verification.id]);
          const expiredRow = expired ?? { ...verification, stage: 'expired' as const };
          await publishVerification(verification.id);
          return reply.status(409).send({
            verification: serializeVerification(expiredRow),
            error: 'Verification expired. Please upload again.',
          });
        }
        if (verification.attempts >= VOICE_POLICY.maxAttempts) {
          return reply.status(422).send({
            verification: serializeVerification(verification),
            band: 'fail',
            remainingAttempts: 0,
            error: 'Maximum verification attempts reached. Please upload again.',
          });
        }

        let filePart: MultipartFile | undefined;
        for await (const file of req.files({ limits: { files: 1 } })) {
          filePart = file;
          liveBuffer = await file.toBuffer();
        }
        if (!filePart || !liveBuffer) {
          return reply.status(400).send({ error: 'Live audio recording is required' });
        }
        const liveMime = filePart.mimetype || 'audio/wav';
        validateVoiceFormat(liveBuffer, filePart.filename || 'challenge.wav', liveMime);

        const result = await withJobLock(`verify:live:${verification.id}`, async () => {
          const current = await getVerification(verification.id);
          if (!current || current.stage !== 'challenge') {
            throw new RequestError('Verification is not awaiting a live recording', 409);
          }

          const rawChallenge = await valkey.get(challengeKey(current.id));
          if (!rawChallenge) {
            // Challenge TTL expired; refresh phrase from cached reference embeddings if attempts remain.
            const rawRef = await valkey.get(referenceKey(current.id));
            let ref: StoredReference | null = rawRef ? (JSON.parse(rawRef) as StoredReference) : null;
            if (!ref) {
              const staged = await deps.readAudio(current.staging_url);
              try {
                const ext = inferExtensionFromUrl(current.staging_url, 'wav');
                const emb = await deps.embedAudio(staged.buffer, `staged.${ext}`, {
                  minActiveSec: VOICE_POLICY.minActiveSec,
                });
                ref = {
                  encoder: emb.encoder,
                  referenceEmbeddings: emb.embeddings,
                  extension: ext,
                  mimeType: staged.contentType || mimeForExtension(ext),
                };
              } finally {
                staged.buffer.fill(0);
              }
            }
            const refreshed = await mintChallenge(current.id, {
              encoder: ref.encoder,
              referenceEmbeddings: ref.referenceEmbeddings,
              extension: ref.extension,
              mimeType: ref.mimeType,
              attempts: current.attempts,
            });
            await updateVerification(current.id, { challenge_hash: refreshed.challengeHash });
            return {
              status: 409,
              body: {
                verification: serializeVerification(current, { challenge: refreshed.challenge }),
                band: 'fail' as const,
                remainingAttempts: Math.max(0, VOICE_POLICY.maxAttempts - current.attempts),
                challenge: refreshed.challenge,
                error: 'Phrase expired. Read the new phrase aloud.',
              },
            };
          }

          // Consume single-use challenge immediately so each phrase can never be replayed.
          await valkey.del(challengeKey(current.id));
          const stored = JSON.parse(rawChallenge) as StoredChallenge;
          const rawRef = await valkey.get(referenceKey(current.id));
          const ref: StoredReference = rawRef
            ? (JSON.parse(rawRef) as StoredReference)
            : {
                encoder: stored.encoder,
                referenceEmbeddings: stored.referenceEmbeddings,
                extension: inferExtensionFromUrl(current.staging_url, 'wav'),
                mimeType: mimeForExtension(inferExtensionFromUrl(current.staging_url, 'wav')),
              };

          const [transcript, cohortRows] = await Promise.all([
            deps.transcribeChallenge(liveBuffer!, {
              filename: filePart!.filename || 'challenge.wav',
              mimeType: liveMime,
            }),
            deps.listCohortEmbeddings({ encoder: stored.encoder }),
          ]);

          const phraseCheck = matchChallengePhrase(
            stored.phrase,
            transcript,
            VOICE_POLICY.minWordOverlap,
          );

          if (!phraseCheck.matched) {
            const incremented = (await incrementVerificationAttempts(current.id)) ?? current;
            const remaining = Math.max(0, VOICE_POLICY.maxAttempts - incremented.attempts);
            if (remaining <= 0) {
              const error = 'Phrase could not be confirmed. Please upload again.';
              await purgeStagingAsset(current.staging_url);
              await clearEphemeralState(current.id);
              const blocked =
                (await updateVerification(current.id, { stage: 'blocked', error })) ?? incremented;
              await publishVerification(current.id);
              return {
                status: 422,
                body: {
                  verification: serializeVerification(blocked),
                  band: 'fail' as const,
                  remainingAttempts: 0,
                  error,
                },
              };
            }
            const next = await mintChallenge(current.id, {
              encoder: ref.encoder,
              referenceEmbeddings: ref.referenceEmbeddings,
              extension: ref.extension,
              mimeType: ref.mimeType,
              attempts: incremented.attempts,
            });
            await updateVerification(current.id, { challenge_hash: next.challengeHash });
            return {
              status: 422,
              body: {
                verification: serializeVerification(incremented, { challenge: next.challenge }),
                band: 'fail' as const,
                remainingAttempts: remaining,
                challenge: next.challenge,
                error: 'Phrase did not match. Read every word clearly and try again.',
              },
            };
          }

          const liveness = await deps.checkLiveness({
            buffer: liveBuffer!,
            filename: filePart!.filename || 'challenge.wav',
            referenceEmbeddings: stored.referenceEmbeddings,
            cohortEmbeddings: cohortRows.map((c) => c.embedding),
          });

          if (liveness.bona_fide && liveness.band === 'pass') {
            const voiceId = `voi-${randomUUID()}`;
            const extraClips = await promoteExtraClips(current.id, voiceId, deps);
            await clearEphemeralState(current.id);
            const stagedAudio = await deps.readAudio(current.staging_url);
            let voice;
            try {
              const destKey = `uploads/${voiceId}.${ref.extension}`;
              const sampleUrl = await deps.uploadToR2(
                'versions',
                destKey,
                stagedAudio.buffer,
                ref.mimeType,
              );
              const watermarkCode = deriveWatermarkCode(voiceId);
              voice = await deps.promoteVoice({
                id: voiceId,
                creator: current.creator,
                name: current.name,
                sampleUrl,
                sampleHash: current.sample_hash,
                origin: 'self',
                verificationId: current.id,
                attestationId: null,
                watermarkCode,
                metadata: {
                  source: 'upload',
                  verification_id: current.id,
                  mime_type: ref.mimeType,
                  byte_length: stagedAudio.buffer.byteLength,
                  ...(extraClips.length ? { clips: extraClips } : {}),
                },
              });
            } finally {
              stagedAudio.buffer.fill(0);
            }

            await purgeStagingAsset(current.staging_url);
            const verified =
              (await updateVerification(current.id, {
                stage: 'verified',
                liveness_score: liveness.spoof_score,
                speaker_score: liveness.speaker_score,
                voice_id: voice.id,
                error: null,
              })) ?? current;
            await publishVerification(current.id);

            const projectedVoice =
              voice.creator === userAddress ? voice : { ...voice, creator: userAddress };

            return {
              status: 201,
              body: {
                voice: projectedVoice,
                verification: serializeVerification(verified),
                band: 'pass' as const,
              },
            };
          }

          const incremented = (await incrementVerificationAttempts(current.id)) ?? current;
          const remaining = Math.max(0, VOICE_POLICY.maxAttempts - incremented.attempts);

          if (remaining <= 0) {
            const error = 'Live voice did not match the uploaded sample. Please upload again.';
            await purgeStagingAsset(current.staging_url);
            await clearEphemeralState(current.id);
            const blocked =
              (await updateVerification(current.id, {
                stage: 'blocked',
                liveness_score: liveness.spoof_score,
                speaker_score: liveness.speaker_score,
                error,
              })) ?? incremented;
            await publishVerification(current.id);
            return {
              status: 422,
              body: {
                verification: serializeVerification(blocked),
                band: 'fail' as const,
                remainingAttempts: 0,
                error,
              },
            };
          }

          const isBorderline = liveness.bona_fide && liveness.band === 'borderline';
          const next = await mintChallenge(current.id, {
            encoder: ref.encoder,
            referenceEmbeddings: ref.referenceEmbeddings,
            extension: ref.extension,
            mimeType: ref.mimeType,
            attempts: incremented.attempts,
            instruction: isBorderline ? SUNG_RETRY_INSTRUCTION : DEFAULT_INSTRUCTION,
            band: isBorderline ? 'borderline' : 'fail',
          });
          const updated =
            (await updateVerification(current.id, {
              liveness_score: liveness.spoof_score,
              speaker_score: liveness.speaker_score,
              challenge_hash: next.challengeHash,
            })) ?? incremented;

          const error = isBorderline
            ? 'Almost matched. Sing or hum the new phrase closer to your vocal pitch.'
            : 'Live recording did not match the uploaded voice. Speak clearly into your microphone and try again.';

          return {
            status: isBorderline ? 200 : 422,
            body: {
              verification: serializeVerification(updated, { challenge: next.challenge }),
              band: isBorderline ? ('borderline' as const) : ('fail' as const),
              remainingAttempts: remaining,
              challenge: next.challenge,
              error,
            },
          };
        });

        return reply.status(result.status).send(result.body);
      } catch (err: any) {
        req.log.error(err);
        return errorReply(reply, err, 'Could not verify live recording');
      } finally {
        // Immediately purge live biometric recording bytes from RAM.
        if (liveBuffer) liveBuffer.fill(0);
      }
    });

    // Flow 3: $0.00 in-house cryptographic wallet-signed rights & liability attestation
    app.post<{
      Params: { id: string };
      Body: { address?: string; signature?: string; message?: string };
    }>('/verify/:id/attest', async (req, reply) => {
      try {
        const userAddress = readUser(req);
        const verification = await getVerification(req.params.id);
        if (!verification) {
          return reply.status(404).send({ error: 'Verification not found' });
        }
        await checkUserOrPair(userAddress, verification.creator);

        if (verification.mode !== 'other') {
          return reply.status(400).send({ error: 'Signed attestation applies only to third-party voices' });
        }
        if (verification.stage !== 'attesting') {
          return reply.status(409).send({ error: 'Verification is not ready for signing' });
        }
        if (verification.expires_at.getTime() <= Date.now()) {
          await purgeStagingAsset(verification.staging_url);
          await clearEphemeralState(verification.id);
          const [expired] = await markVerificationsExpired([verification.id]);
          const expiredRow = expired ?? { ...verification, stage: 'expired' as const };
          await publishVerification(verification.id);
          return reply.status(409).send({
            verification: serializeVerification(expiredRow),
            error: 'Verification expired. Please upload again.',
          });
        }

        const body = req.body ?? {};
        if (
          typeof body.address !== 'string' ||
          !body.address.trim() ||
          typeof body.signature !== 'string' ||
          !body.signature.trim() ||
          typeof body.message !== 'string' ||
          !body.message.trim()
        ) {
          return reply.status(400).send({ error: 'address, signature, and message are required' });
        }

        let signerAddress: string;
        try {
          signerAddress = parseAddress(body.address).value;
        } catch (addrErr) {
          warnVerify('attest.parseAddress', addrErr);
          return reply.status(400).send({ error: 'Invalid signing wallet address' });
        }
        await checkUserOrPair(userAddress, signerAddress);

        const session = (req as FastifyRequest & { verifiedSession?: Payload }).verifiedSession;

        const outcome = await withJobLock(`verify:attest:${verification.id}`, async () => {
          const current = await getVerification(verification.id);
          if (!current || current.stage !== 'attesting') {
            throw new RequestError('Verification is not ready for signing', 409);
          }

          const rawAttest = await valkey.get(attestKey(current.id));
          if (!rawAttest) {
            throw new RequestError('Signing window expired. Please submit the sample again.', 409);
          }
          const stored = JSON.parse(rawAttest) as StoredAttestation;

          const canonicalForSigner = buildAttestationMessage({
            verificationId: stored.verificationId,
            sampleHash: stored.sampleHash,
            policyVersion: stored.policyVersion,
            policyHash: stored.policyHash,
            address: signerAddress,
            nonce: stored.nonce,
            issuedAt: stored.issuedAt,
          });

          if (body.message !== stored.expectedMessage && body.message !== canonicalForSigner) {
            throw new RequestError('Signed message does not match verification attestation', 400);
          }

          await deps.verifyWalletSignature({
            address: signerAddress,
            message: body.message,
            signature: body.signature!,
          });

          const voiceId = `voi-${randomUUID()}`;
          const attestationId = `att-${randomUUID()}`;
          const watermarkCode = deriveWatermarkCode(voiceId);
          const previousVoice = await findVoiceByHash(current.creator, current.sample_hash).catch((err) => {
            warnVerify(`attest.findVoiceByHash(${current.id})`, err);
            return null;
          });
          const extraClips = await promoteExtraClips(current.id, voiceId, deps);

          const stagedAudio = await deps.readAudio(current.staging_url);
          const destKey = `uploads/${voiceId}.${stored.extension}`;
          let sampleUrl: string;
          let voice;
          try {
            const byteLength = stagedAudio.buffer.byteLength;
            sampleUrl = await deps.uploadToR2(
              'versions',
              destKey,
              stagedAudio.buffer,
              stored.mimeType,
            );
            try {
              voice = await deps.promoteVoice({
                id: voiceId,
                creator: current.creator,
                name: current.name,
                sampleUrl,
                sampleHash: current.sample_hash,
                origin: 'other',
                verificationId: current.id,
                attestationId: null,
                watermarkCode,
                metadata: {
                  source: 'upload',
                  verification_id: current.id,
                  mime_type: stored.mimeType,
                  byte_length: byteLength,
                  ...(extraClips.length ? { clips: extraClips } : {}),
                },
              });
            } catch (promoteErr) {
              const created = await getVoiceById(voiceId).catch((err) => {
                warnVerify(`attest.rollbackGetVoice(${voiceId})`, err);
                return null;
              });
              if (!created) {
                await deps.deleteFromR2('versions', destKey).catch((err) => {
                  warnVerify(`attest.rollbackDeleteR2(${destKey})`, err);
                  return false;
                });
              }
              throw promoteErr;
            }
          } finally {
            stagedAudio.buffer.fill(0);
          }

          const createdNewVoice = voice.id === voiceId;
          if (!createdNewVoice && voice.sample_url !== sampleUrl) {
            await deps.deleteFromR2('versions', destKey).catch((err) => {
              warnVerify(`attest.cleanupDuplicateR2(${destKey})`, err);
              return false;
            });
          }

          let attestation;
          try {
            const tsaDigest = createHash('sha256')
              .update(
                [attestationId, current.sample_hash, stored.policyHash, body.signature!].join('|'),
                'utf8',
              )
              .digest();
            const tsaToken = await deps.requestTimestampToken(tsaDigest);
            attestation = await deps.insertAttestation({
              id: attestationId,
              voice_id: voice.id,
              verification_id: current.id,
              sample_hash: current.sample_hash,
              signer_address: signerAddress,
              policy_version: stored.policyVersion,
              policy_hash: stored.policyHash,
              nonce: stored.nonce,
              message: body.message,
              signature: body.signature!,
              tsa_token: tsaToken,
              metadata: {
                ipHash: req.ip ? sha256(req.ip) : undefined,
                userAgent:
                  typeof req.headers['user-agent'] === 'string'
                    ? req.headers['user-agent'].slice(0, 256)
                    : undefined,
                locale:
                  typeof req.headers['accept-language'] === 'string'
                    ? req.headers['accept-language'].slice(0, 64)
                    : undefined,
                scanId: current.scan_id,
                artistScore: current.artist_score,
              },
            });
          } catch (attestErr) {
            if (createdNewVoice) {
              await deleteVoice(voice.id).catch((err) => {
                warnVerify(`attest.rollbackDeleteVoice(${voice.id})`, err);
                return false;
              });
              await deps.deleteFromR2('versions', destKey).catch((err) => {
                warnVerify(`attest.rollbackDeleteAsset(${destKey})`, err);
                return false;
              });
            } else if (previousVoice && previousVoice.id === voice.id) {
              await updateVoice(previousVoice.id, {
                name: previousVoice.name,
                origin: previousVoice.origin,
                verification_id: previousVoice.verification_id,
                attestation_id: previousVoice.attestation_id,
                watermark_code: previousVoice.watermark_code,
                status: previousVoice.status,
                error: previousVoice.error,
                metadata: previousVoice.metadata,
              }).catch((err) => {
                warnVerify(`attest.restorePreviousVoice(${previousVoice.id})`, err);
                return null;
              });
            }
            throw attestErr;
          }

          const canonicalWatermarkCode = deriveWatermarkCode(voice.id);
          const linkedMetadata = { ...voice.metadata, attestation_id: attestation.id };
          await updateVoice(voice.id, {
            attestation_id: attestation.id,
            watermark_code: canonicalWatermarkCode,
            metadata: linkedMetadata,
          });
          const finalVoice = {
            ...voice,
            attestation_id: attestation.id,
            watermark_code: canonicalWatermarkCode,
            metadata: linkedMetadata,
          };

          // Consume single-use attestation nonce only after voice & attestation persistence succeed.
          await valkey.del(attestKey(current.id));

          await purgeStagingAsset(current.staging_url);
          await updateVerification(current.id, {
            stage: 'verified',
            voice_id: finalVoice.id,
            error: null,
          });
          await publishVerification(current.id);

          const projectedVoice =
            finalVoice.creator === userAddress ? finalVoice : { ...finalVoice, creator: userAddress };
          return { voice: projectedVoice, attestationId: attestation.id };
        });

        return reply.status(201).send(outcome);
      } catch (err: any) {
        req.log.error(err);
        return errorReply(reply, err, 'Could not record signed confirmation');
      }
    });

    // Owner self-revocation (GDPR Art. 17 hard delete of vocal WAV + LoRA bundle)
    app.delete<{ Params: { id: string } }>('/:id', async (req, reply) => {
      try {
        const userAddress = readUser(req);
        const voice = await getVoiceById(req.params.id);
        if (!voice) {
          return reply.status(404).send({ error: 'Voice not found' });
        }
        await checkUserOrPair(userAddress, voice.creator);
        const result = await deps.revokeVoice(voice.id, 'self', userAddress, 'Owner revoked voice');
        return reply.status(200).send({
          ok: true,
          id: voice.id,
          revocationId: result.revocationId,
        });
      } catch (err: any) {
        req.log.error(err);
        return errorReply(reply, err, 'Could not delete voice');
      }
    });
  };
}

export const verifyVoiceRoutes: FastifyPluginAsync = createVerifyVoiceRoutes();
