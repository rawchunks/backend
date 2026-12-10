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
      model: 'bs_roformer',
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
  if (input.mode === 'self' && !input.biometricConsent) {
    throw new RequestError('Biometric comparison consent is required to verify your voice', 400);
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
    biometric_consent_at: input.mode === 'self' ? new Date() : null,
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