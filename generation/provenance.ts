import { execFile } from 'node:child_process';
import { createPrivateKey, createSign, randomBytes } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { Builder, CallbackSigner, Context, Reader } from '@contentauth/c2pa-node';
import type { ManifestDefinition } from '@contentauth/c2pa-types';

const execFileAsync = promisify(execFile);

export const DEFAULT_C2PA_SECRET_DIR = '/var/run/secrets/c2pa';
export const DEFAULT_C2PA_TSA_URL = 'https://timestamp.sigstore.dev/api/v1/timestamp';
export const VOICE_ASSERTION_LABEL = 'space.rawchunks.voice';
export const PROVENANCE_ASSERTION_LABEL = 'space.rawchunks.provenance';
export const SOFT_BINDING_ASSERTION_LABEL = 'c2pa.soft-binding';
export const C2PA_SPEC_VERSION = '2.5';

export const DIGITAL_CAPTURE_URI =
  'http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture';
export const DIGITAL_CREATION_URI =
  'http://cv.iptc.org/newscodes/digitalsourcetype/digitalCreation';
export const COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI =
  'http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia';
export const TRAINED_ALGORITHMIC_MEDIA_URI =
  'http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia';

export type StemOrigin = 'human' | 'composite' | 'ai';
export type DisclosureCategory = 'vocals' | 'instrumentation' | 'composition' | 'postProduction';
export type CategoryOrigin = 'human' | 'ai-assisted' | 'ai-generated' | 'none';

export interface StemIngredient {
  id: string;
  title: string;
  role: DisclosureCategory;
  kind: string;
  origin: StemOrigin;
  digitalSourceType: string;
  blobHash?: string | null;
  format?: string;
  watermarkCode?: number | null;
  model?: string | null;
}

export interface DagClassification {
  classification: StemOrigin;
  digitalSourceType: string;
  merkleRoot: string | null;
  ingredients: StemIngredient[];
  categories: Record<DisclosureCategory, CategoryOrigin>;
  hasHumanStems: boolean;
  hasAiStems: boolean;
}

export interface TemporalRegionOfInterest {
  region: Array<{
    type: 'temporal';
    time: {
      type?: 'npt';
      start: string;
      end: string;
    };
  }>;
  role?: string;
  type?: string;
  description?: string;
  name?: string;
}

export interface ProvenanceMetadata {
  songId: string;
  title?: string;
  takeId?: string | null;
  voiceId?: string | null;
  origin?: string;
  attestationId?: string | null;
  watermarkCode?: number | null;
  createdAt?: string;
  digitalSourceType?: string;
  merkleRoot?: string | null;
  branchId?: string | null;
  snapshotId?: string | null;
  ingredients?: StemIngredient[];
  regionsOfInterest?: TemporalRegionOfInterest[];
  action?: 'c2pa.created' | 'c2pa.edited' | 'c2pa.transcoded';
}

export interface ProvenanceReading {
  songId: string | null;
  takeId: string | null;
  voiceId: string | null;
  origin: string | null;
  attestationId: string | null;
  watermarkCode: number | null;
  activeLabel: string | null;
  claimGenerator: string | null;
  digitalSourceType: string | null;
  specVersion: string | null;
  merkleRoot: string | null;
  ingredientCount: number;
  softBindingAlg: string | null;
  regionsOfInterest: TemporalRegionOfInterest[];
  verified: boolean;
  validationCodes: string[];
}

export interface ProvenanceMaterials {
  certChainPem: Buffer;
  privateKeyPem: Buffer;
  rootCertPem: Buffer;
  tsaUrl?: string | null;
}

export type SignMode = 'auto' | 'embedded' | 'sidecar';

export interface SignOptions {
  mode?: SignMode;
}

export interface SignResult {
  buffer: Buffer;
  signed: boolean;
  mode?: 'embedded' | 'sidecar';
  sidecar?: Buffer;
  manifestBytes?: number;
}

interface CachedMaterials {
  dir: string;
  materials: ProvenanceMaterials;
}

let cachedMaterials: CachedMaterials | null = null;
let overrideMaterials: ProvenanceMaterials | null = null;

function resolveSecretDir(): string {
  return DEFAULT_C2PA_SECRET_DIR;
}

function readMaterialsFromDir(dir: string): ProvenanceMaterials | null {
  const certPath = join(dir, 'cert.pem');
  const keyPath = join(dir, 'key.pem');
  const rootPath = join(dir, 'root.pem');
  if (!existsSync(certPath) || !existsSync(keyPath)) {
    return null;
  }
  const certChainPem = readFileSync(certPath);
  const privateKeyPem = readFileSync(keyPath);
  const rootCertPem = existsSync(rootPath) ? readFileSync(rootPath) : certChainPem;
  if (!certChainPem.byteLength || !privateKeyPem.byteLength) {
    return null;
  }
  return {
    certChainPem,
    privateKeyPem,
    rootCertPem,
    tsaUrl: DEFAULT_C2PA_TSA_URL,
  };
}

/** Explicit programmatic configuration hook for tests or operator-provided PKI material. */
export function configureProvenance(materials: ProvenanceMaterials | null): void {
  overrideMaterials = materials;
  cachedMaterials = null;
}

export function loadProvenanceMaterials(dir = resolveSecretDir()): ProvenanceMaterials | null {
  if (overrideMaterials) return overrideMaterials;
  if (cachedMaterials && cachedMaterials.dir === dir) {
    return cachedMaterials.materials;
  }
  const loaded = readMaterialsFromDir(dir);
  if (loaded) {
    cachedMaterials = { dir, materials: loaded };
  }
  return loaded;
}

export function isProvenanceConfigured(dir = resolveSecretDir()): boolean {
  return loadProvenanceMaterials(dir) !== null;
}

export function getRootCertPem(dir = resolveSecretDir()): Buffer | null {
  const materials = loadProvenanceMaterials(dir);
  return materials ? materials.rootCertPem : null;
}

/**
 * Generates a C2PA v2.5-compliant 2-cert ECDSA P-256 chain (Root CA -> Leaf signing cert with
 * AuthorityKeyIdentifier, keyUsage=digitalSignature, extendedKeyUsage=1.3.6.1.5.5.7.3.36 c2pa-kp-claimSigning).
 * Intended ONLY for explicit operator setup or test suites — never invoked implicitly as a fallback.
 */
export async function generateSelfSignedChain(options?: {
  organization?: string;
  commonName?: string;
  rootDays?: number;
  leafDays?: number;
}): Promise<ProvenanceMaterials> {
  const org = options?.organization ?? 'RawChunks';
  const cn = options?.commonName ?? 'RawChunks Content Credentials';
  const rootDays = options?.rootDays ?? 3650;
  const leafDays = options?.leafDays ?? 365;

  const workDir = await mkdtemp(join(tmpdir(), 'c2pa-pki-'));
  try {
    const rootKey = join(workDir, 'root.key');
    const rootCert = join(workDir, 'root.pem');
    const leafKey = join(workDir, 'leaf.key');
    const leafCsr = join(workDir, 'leaf.csr');
    const leafCert = join(workDir, 'leaf.pem');
    const rootExt = join(workDir, 'root.ext');
    const leafExt = join(workDir, 'leaf.ext');

    await writeFile(
      rootExt,
      [
        '[req]',
        'distinguished_name = dn',
        'x509_extensions = v3_ca',
        'prompt = no',
        '[dn]',
        `O = ${org}`,
        `CN = ${cn} Root CA`,
        '[v3_ca]',
        'basicConstraints = critical, CA:TRUE, pathlen:0',
        'keyUsage = critical, keyCertSign, cRLSign',
        'subjectKeyIdentifier = hash',
        'authorityKeyIdentifier = keyid:always',
      ].join('\n'),
      'utf8',
    );

    await writeFile(
      leafExt,
      [
        'basicConstraints = critical, CA:FALSE',
        'keyUsage = critical, digitalSignature',
        'extendedKeyUsage = 1.3.6.1.5.5.7.3.36',
        'subjectKeyIdentifier = hash',
        'authorityKeyIdentifier = keyid:always,issuer',
      ].join('\n'),
      'utf8',
    );

    await execFileAsync('openssl', ['ecparam', '-name', 'prime256v1', '-genkey', '-noout', '-out', rootKey]);
    await execFileAsync('openssl', [
      'req', '-new', '-x509', '-sha256',
      '-key', rootKey,
      '-out', rootCert,
      '-days', String(rootDays),
      '-config', rootExt,
    ]);

    await execFileAsync('openssl', ['ecparam', '-name', 'prime256v1', '-genkey', '-noout', '-out', leafKey]);
    await execFileAsync('openssl', [
      'req', '-new', '-sha256',
      '-key', leafKey,
      '-out', leafCsr,
      '-subj', `/O=${org}/CN=${cn}`,
    ]);
    await execFileAsync('openssl', [
      'x509', '-req', '-sha256',
      '-in', leafCsr,
      '-CA', rootCert,
      '-CAkey', rootKey,
      '-CAcreateserial',
      '-out', leafCert,
      '-days', String(leafDays),
      '-extfile', leafExt,
    ]);

    // Convert leaf EC key to PKCS#8 PEM expected by c2pa-rs LocalSigner.
    const leafPkcs8 = join(workDir, 'leaf-pkcs8.key');
    await execFileAsync('openssl', ['pkcs8', '-topk8', '-nocrypt', '-in', leafKey, '-out', leafPkcs8]);

    const [rootPem, leafPem, privateKeyPem] = await Promise.all([
      readFile(rootCert),
      readFile(leafCert),
      readFile(leafPkcs8),
    ]);
    const certChainPem = Buffer.concat([leafPem, Buffer.from('\n'), rootPem]);
    return {
      certChainPem,
      privateKeyPem,
      rootCertPem: rootPem,
      tsaUrl: null,
    };
  } finally {
    await rm(workDir, { recursive: true, force: true });
  }
}

function normalizeAudioMime(mimeType: string): string {
  const base = mimeType.split(';')[0].trim().toLowerCase();
  if (base === 'audio/x-wav' || base === 'audio/wave') return 'audio/wav';
  if (base === 'audio/mp3') return 'audio/mpeg';
  if (base === 'audio/x-flac') return 'audio/flac';
  if (base === 'audio/x-m4a') return 'audio/m4a';
  if (base === 'audio/x-aac') return 'audio/aac';
  return base;
}

const PEM_CERT_BEGIN = '-----BEGIN CERTIFICATE-----';
const PEM_CERT_END = '-----END CERTIFICATE-----';
const CALLBACK_SIGNER_RESERVE_BYTES = 20_480;
const RFC3161_TIMEOUT_MS = 10_000;
const SHA256_ALG_ID_DER = Buffer.from([
  0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01, 0x05, 0x00,
]);

function encodeDerLength(len: number): Buffer {
  if (len < 0x80) return Buffer.from([len]);
  const bytes: number[] = [];
  let remaining = len;
  while (remaining > 0) {
    bytes.unshift(remaining & 0xff);
    remaining >>= 8;
  }
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}

function encodeDerTag(tag: number, content: Buffer): Buffer {
  return Buffer.concat([Buffer.from([tag]), encodeDerLength(content.length), content]);
}

function readDerElement(buf: Buffer, offset: number): { tag: number; contentStart: number; contentEnd: number } | null {
  if (offset + 2 > buf.length) return null;
  const tag = buf[offset];
  const firstLen = buf[offset + 1];
  if (firstLen < 0x80) {
    const contentStart = offset + 2;
    const contentEnd = contentStart + firstLen;
    return contentEnd <= buf.length ? { tag, contentStart, contentEnd } : null;
  }
  const numBytes = firstLen & 0x7f;
  if (numBytes === 0 || numBytes > 4 || offset + 2 + numBytes > buf.length) return null;
  let len = 0;
  for (let i = 0; i < numBytes; i++) {
    len = (len << 8) | buf[offset + 2 + i];
  }
  const contentStart = offset + 2 + numBytes;
  const contentEnd = contentStart + len;
  return contentEnd <= buf.length ? { tag, contentStart, contentEnd } : null;
}

/** Builds a DER-encoded RFC 3161 TimeStampReq for a 32-byte SHA-256 digest. */
export function buildRfc3161TimeStampReq(digest: Buffer): Buffer {
  if (!Buffer.isBuffer(digest) || digest.byteLength !== 32) {
    throw new Error('RFC 3161 timestamp request requires a 32-byte SHA-256 digest');
  }
  const version = Buffer.from([0x02, 0x01, 0x01]);
  const messageImprint = encodeDerTag(0x30, Buffer.concat([SHA256_ALG_ID_DER, encodeDerTag(0x04, digest)]));
  const nonceBytes = randomBytes(8);
  nonceBytes[0] &= 0x7f;
  if (nonceBytes[0] === 0) nonceBytes[0] = 1;
  const nonce = encodeDerTag(0x02, nonceBytes);
  const certReq = Buffer.from([0x01, 0x01, 0xff]);
  return encodeDerTag(0x30, Buffer.concat([version, messageImprint, nonce, certReq]));
}

/** Extracts RFC 3161 PKIStatus integer (0 = granted, 1 = grantedWithMods) from a DER TimeStampResp. */
export function parseRfc3161ResponseStatus(der: Buffer): number | null {
  const root = readDerElement(der, 0);
  if (!root || root.tag !== 0x30) return null;
  const statusInfo = readDerElement(der, root.contentStart);
  if (!statusInfo || statusInfo.tag !== 0x30) return null;
  const statusInt = readDerElement(der, statusInfo.contentStart);
  if (!statusInt || statusInt.tag !== 0x02 || statusInt.contentEnd - statusInt.contentStart !== 1) {
    return null;
  }
  return der[statusInt.contentStart];
}

/** Requests a real RFC 3161 DER TimeStampResp from the configured TSA (default Sigstore TSA). */
export async function requestRfc3161Timestamp(
  digest: Buffer,
  options?: { tsaUrl?: string; fetch?: typeof fetch; timeoutMs?: number },
): Promise<Buffer> {
  const tsaUrl = options?.tsaUrl?.trim() || DEFAULT_C2PA_TSA_URL;
  const fetchFn = options?.fetch ?? fetch;
  const timeoutMs = options?.timeoutMs ?? RFC3161_TIMEOUT_MS;
  const reqDer = buildRfc3161TimeStampReq(digest);
  const res = await fetchFn(tsaUrl, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/timestamp-query',
      Accept: 'application/timestamp-reply',
    },
    body: new Uint8Array(reqDer),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) {
    throw Object.assign(new Error(`RFC 3161 timestamp request failed (${res.status})`), { statusCode: 502 });
  }
  const reply = Buffer.from(await res.arrayBuffer());
  const status = parseRfc3161ResponseStatus(reply);
  if (status !== 0 && status !== 1) {
    throw Object.assign(new Error(`RFC 3161 timestamp authority rejected request (status=${status ?? 'malformed'})`), {
      statusCode: 502,
    });
  }
  return reply;
}

function splitPemCertificates(chainPem: Buffer): Buffer[] {
  const text = chainPem.toString('utf8');
  const certs: Buffer[] = [];
  let cursor = 0;
  while (cursor < text.length) {
    const start = text.indexOf(PEM_CERT_BEGIN, cursor);
    if (start === -1) break;
    const end = text.indexOf(PEM_CERT_END, start);
    if (end === -1) break;
    const stop = end + PEM_CERT_END.length;
    certs.push(Buffer.from(`${text.slice(start, stop)}\n`, 'utf8'));
    cursor = stop;
  }
  if (certs.length === 0) {
    throw new Error('C2PA certificate chain PEM contains no certificates');
  }
  return certs;
}

const EMBEDDABLE_AUDIO_MIMES = new Set(['audio/wav', 'audio/flac', 'audio/mpeg', 'audio/mp4', 'audio/m4a']);

export function isEmbeddableAudioMime(mimeType: string): boolean {
  return EMBEDDABLE_AUDIO_MIMES.has(normalizeAudioMime(mimeType));
}

const AI_GENERATION_TASKS = new Set([
  'text2music',
  'repaint',
  'edit',
  'extend',
  'lego',
  'layer',
  'complete',
  'accompany',
  'remix',
  'cover',
  'extract',
]);
const HUMAN_LANE_KINDS = new Set(['midi', 'synth', 'drums', 'sampler', 'pattern']);
const VOCAL_ROLE_NAMES = new Set(['vocals', 'vocal', 'lead', 'backing', 'backing_vocals', 'choir', 'voice']);
const AI_POST_MODELS = new Set(['dereverb', 'debleed', 'msst-dereverb', 'msst-debleed', 'hsvc-48k']);

function isHumanSourceType(uri: string): boolean {
  return uri === DIGITAL_CAPTURE_URI || uri === DIGITAL_CREATION_URI;
}

function digitalSourceTypeForOrigin(origin: StemOrigin, kind?: string): string {
  if (origin === 'human') {
    return kind && HUMAN_LANE_KINDS.has(kind) ? DIGITAL_CREATION_URI : DIGITAL_CAPTURE_URI;
  }
  if (origin === 'composite') {
    return COMPOSITE_WITH_TRAINED_ALGORITHMIC_MEDIA_URI;
  }
  return TRAINED_ALGORITHMIC_MEDIA_URI;
}

function inferRole(name: string, kind?: string): DisclosureCategory {
  const lower = name.trim().toLowerCase();
  if (VOCAL_ROLE_NAMES.has(lower)) return 'vocals';
  if (kind === 'bus') return 'postProduction';
  return 'instrumentation';
}

function isAiModel(model?: string | null): boolean {
  if (!model) return false;
  const lower = model.trim().toLowerCase();
  return lower.startsWith('acestep') || lower.startsWith('hsvc') || lower.startsWith('msst');
}

function isAiTake(take: { task?: string | null; model?: string | null }): boolean {
  if ((take.model ?? '').trim().toLowerCase() === 'slice') return false;
  const task = (take.task ?? '').trim().toLowerCase();
  return AI_GENERATION_TASKS.has(task) || isAiModel(take.model);
}

function combineCategoryOrigin(origins: StemOrigin[]): CategoryOrigin {
  if (origins.length === 0) return 'none';
  const hasHuman = origins.includes('human');
  const hasAi = origins.includes('ai');
  const hasComposite = origins.includes('composite');
  if (hasComposite || (hasHuman && hasAi)) return 'ai-assisted';
  if (hasAi) return 'ai-generated';
  return 'human';
}

export interface DagProvenanceInput {
  songOrigin?: string | null;
  merkleRoot?: string | null;
  lanes?: ReadonlyArray<{
    id: string;
    track_id?: string;
    name: string;
    kind?: string;
    blob_hash?: string | null;
    audio_url?: string | null;
    config?: Record<string, unknown> | null;
  }>;
  takes?: ReadonlyArray<{
    id: string;
    stem_id?: string | null;
    task?: string | null;
    model?: string | null;
    url?: string | null;
    is_active?: boolean | null;
    provenance?: {
      layerName?: string;
      parameters?: Record<string, unknown>;
    } | null;
  }>;
  blobs?: ReadonlyMap<
    string,
    {
      hash: string;
      content_type?: string | null;
      scan_id?: string | null;
      scan_status?: string | null;
      ai_allowed?: boolean | null;
    }
  >;
  snapshots?: ReadonlyArray<{
    provenance?: string | null;
  }>;
}

/**
 * Classifies per-stem and song-level provenance strictly from Neon Merkle-DAG
 * records (`lanes`, `blobs`, `takes`, `snapshots`) for C2PA v2.5 and DDEX ERN 4.3.
 */
export function classifyDagProvenance(input: DagProvenanceInput): DagClassification {
  const lanes = input.lanes ?? [];
  const takes = input.takes ?? [];
  const blobs = input.blobs ?? new Map();
  const snapshots = input.snapshots ?? [];

  const takesByUrl = new Map<string, (typeof takes)[number]>();
  const takesByStem = new Map<string, (typeof takes)[number]>();
  for (const take of takes) {
    if (take.url && (!takesByUrl.has(take.url) || take.is_active)) {
      takesByUrl.set(take.url, take);
    }
    if (take.stem_id && (!takesByStem.has(take.stem_id) || take.is_active)) {
      takesByStem.set(take.stem_id, take);
    }
  }

  const ingredients: StemIngredient[] = [];
  const vocalOrigins: StemOrigin[] = [];
  const instOrigins: StemOrigin[] = [];
  const matchedTakeIds = new Set<string>();

  for (const lane of lanes) {
    const kind = lane.kind ?? 'audio';
    const config = lane.config && typeof lane.config === 'object' ? lane.config : {};
    const explicitOrigin = config.origin === 'human' || config.origin === 'composite' || config.origin === 'ai'
      ? config.origin
      : null;
    const blob = lane.blob_hash ? blobs.get(lane.blob_hash) : undefined;
    const matchedTake =
      (lane.audio_url ? takesByUrl.get(lane.audio_url) : undefined) ??
      (lane.track_id ? takesByStem.get(lane.track_id) : undefined);
    if (matchedTake) {
      matchedTakeIds.add(matchedTake.id);
    }

    let origin: StemOrigin;
    if (explicitOrigin) {
      origin = explicitOrigin;
    } else if (matchedTake && isAiTake(matchedTake)) {
      origin = blob?.scan_id ? 'composite' : 'ai';
    } else if (HUMAN_LANE_KINDS.has(kind)) {
      origin = 'human';
    } else if (blob && (blob.scan_id || blob.scan_status === 'exempt')) {
      origin = 'human';
    } else if (input.songOrigin === 'uploaded' || input.songOrigin === 'recorded') {
      origin = 'human';
    } else {
      origin = 'ai';
    }

    const role = inferRole(lane.name, kind);
    const params = matchedTake?.provenance?.parameters as Record<string, unknown> | undefined;
    const wmRaw = params?.watermarkCode ?? params?.watermark_code ?? config.watermarkCode;
    const watermarkCode =
      origin !== 'human' && typeof wmRaw === 'number' && Number.isInteger(wmRaw) ? wmRaw : null;

    const ingredient: StemIngredient = {
      id: lane.id,
      title: lane.name,
      role,
      kind,
      origin,
      digitalSourceType: digitalSourceTypeForOrigin(origin, kind),
      blobHash: lane.blob_hash ?? null,
      format: blob?.content_type ?? 'audio/wav',
      watermarkCode,
      model: matchedTake?.model ?? null,
    };
    ingredients.push(ingredient);
    if (role === 'vocals') vocalOrigins.push(origin);
    else if (role === 'instrumentation') instOrigins.push(origin);
  }

  if (ingredients.length === 0 && takes.length > 0) {
    for (const take of takes) {
      const isAi = isAiTake(take);
      const origin: StemOrigin = isAi
        ? 'ai'
        : input.songOrigin === 'uploaded' || input.songOrigin === 'recorded'
          ? 'human'
          : 'ai';
      const title = take.provenance?.layerName || take.task || take.id;
      const role = inferRole(title);
      const params = take.provenance?.parameters as Record<string, unknown> | undefined;
      const wmRaw = params?.watermarkCode ?? params?.watermark_code;
      const watermarkCode =
        origin !== 'human' && typeof wmRaw === 'number' && Number.isInteger(wmRaw) ? wmRaw : null;
      ingredients.push({
        id: take.id,
        title,
        role,
        kind: 'audio',
        origin,
        digitalSourceType: digitalSourceTypeForOrigin(origin),
        blobHash: null,
        format: 'audio/wav',
        watermarkCode,
        model: take.model ?? null,
      });
      if (role === 'vocals') vocalOrigins.push(origin);
      else if (role === 'instrumentation') instOrigins.push(origin);
    }
  } else if (takes.length > 0) {
    for (const take of takes) {
      if (matchedTakeIds.has(take.id) || !isAiTake(take)) continue;
      const title = take.provenance?.layerName || take.task || take.id;
      const role = inferRole(title);
      const params = take.provenance?.parameters as Record<string, unknown> | undefined;
      const wmRaw = params?.watermarkCode ?? params?.watermark_code;
      const watermarkCode =
        typeof wmRaw === 'number' && Number.isInteger(wmRaw) ? wmRaw : null;
      ingredients.push({
        id: take.id,
        title,
        role,
        kind: 'audio',
        origin: 'ai',
        digitalSourceType: digitalSourceTypeForOrigin('ai'),
        blobHash: null,
        format: 'audio/wav',
        watermarkCode,
        model: take.model ?? null,
      });
      if (role === 'vocals') vocalOrigins.push('ai');
      else if (role === 'instrumentation') instOrigins.push('ai');
    }
  }

  const hasHumanStems = ingredients.some((item) => item.origin === 'human' || item.origin === 'composite');
  const hasAiStems = ingredients.some((item) => item.origin === 'ai' || item.origin === 'composite');

  let classification: StemOrigin;
  if (hasHumanStems && hasAiStems) {
    classification = 'composite';
  } else if (hasHumanStems && !hasAiStems) {
    classification = 'human';
  } else if (!hasHumanStems && hasAiStems) {
    classification = 'ai';
  } else {
    classification = input.songOrigin === 'uploaded' || input.songOrigin === 'recorded' ? 'human' : 'ai';
  }

  const hasAiCompositionTake = takes.some((t) => t.task === 'text2music' || t.task === 'complete');
  const hasAiEditTake = takes.some((t) => t.task === 'edit' || t.task === 'repaint' || t.task === 'extend' || t.task === 'lego' || t.task === 'remix');
  const composition: CategoryOrigin =
    hasAiCompositionTake && !hasHumanStems
      ? 'ai-generated'
      : hasAiCompositionTake || hasAiEditTake || hasAiStems
        ? (hasHumanStems ? 'ai-assisted' : 'ai-generated')
        : 'human';

  const hasCopilotSnapshot = snapshots.some((s) => s.provenance === 'copilot');
  const hasAiPostTake = takes.some((t) => AI_POST_MODELS.has((t.model ?? '').toLowerCase()));
  const postProduction: CategoryOrigin = hasCopilotSnapshot || hasAiPostTake ? 'ai-assisted' : 'human';

  return {
    classification,
    digitalSourceType: digitalSourceTypeForOrigin(classification),
    merkleRoot: input.merkleRoot ?? null,
    ingredients,
    categories: {
      vocals: combineCategoryOrigin(vocalOrigins),
      instrumentation: combineCategoryOrigin(instOrigins),
      composition,
      postProduction,
    },
    hasHumanStems,
    hasAiStems,
  };
}

export async function signAudioProvenance(
  buffer: Buffer,
  mimeType: string,
  meta: ProvenanceMetadata,
  explicitMaterials?: ProvenanceMaterials | null,
  options?: SignOptions,
): Promise<SignResult> {
  const materials = explicitMaterials === undefined ? loadProvenanceMaterials() : explicitMaterials;
  if (!materials) {
    throw Object.assign(new Error('Content provenance signing is not configured'), { statusCode: 503 });
  }

  const normalizedMime = normalizeAudioMime(mimeType);
  const requestedMode: SignMode = options?.mode ?? 'auto';
  const canEmbed = EMBEDDABLE_AUDIO_MIMES.has(normalizedMime);
  if (requestedMode === 'embedded' && !canEmbed) {
    throw Object.assign(new Error('Embedded provenance signing is not supported for this audio format'), {
      statusCode: 415,
    });
  }
  const resolvedMode: 'embedded' | 'sidecar' =
    requestedMode === 'sidecar' ? 'sidecar' : canEmbed ? 'embedded' : 'sidecar';

  const resolvedDst = meta.digitalSourceType || TRAINED_ALGORITHMIC_MEDIA_URI;
  const when = meta.createdAt ?? new Date().toISOString();
  const softwareAgent = { name: 'RawChunks', version: '2.5.0' };
  const normalizedRegions: TemporalRegionOfInterest[] = (meta.regionsOfInterest ?? [])
    .filter((roi) => Array.isArray(roi?.region) && roi.region.length > 0)
    .map((roi) => {
      const resolvedType = roi.type ?? roi.role;
      return {
        region: roi.region.map((rng) => ({
          type: 'temporal' as const,
          time: {
            type: 'npt' as const,
            start: rng.time.start,
            end: rng.time.end,
          },
        })),
        ...(roi.name ? { name: roi.name } : {}),
        ...(resolvedType ? { type: resolvedType } : {}),
        ...(roi.description ? { description: roi.description } : {}),
      };
    });

  const requestedAction = meta.action ?? 'c2pa.created';
  const c2paActions: Array<Record<string, unknown>> =
    requestedAction === 'c2pa.created'
      ? [
          {
            action: 'c2pa.created',
            digitalSourceType: resolvedDst,
            softwareAgent,
            when,
            ...(normalizedRegions.length > 0 ? { changes: normalizedRegions } : {}),
          },
        ]
      : [
          {
            action: 'c2pa.created',
            digitalSourceType: resolvedDst,
            softwareAgent,
            when,
          },
          {
            action: requestedAction,
            digitalSourceType: resolvedDst,
            softwareAgent,
            when,
            ...(normalizedRegions.length > 0 ? { changes: normalizedRegions } : {}),
          },
        ];

  const assertions: NonNullable<ManifestDefinition['assertions']> = [
    {
      label: 'c2pa.actions.v2',
      data: {
        actions: c2paActions,
      },
    },
    {
      label: VOICE_ASSERTION_LABEL,
      data: {
        songId: meta.songId,
        takeId: meta.takeId ?? null,
        voiceId: meta.voiceId ?? null,
        origin: meta.origin ?? 'generated',
        attestationId: meta.attestationId ?? null,
        watermarkCode: meta.watermarkCode ?? null,
      },
    },
  ];

  // Soft-bind AudioSeal 0.2.1 payload on AI / composite assets only (never human-only recordings).
  if (
    typeof meta.watermarkCode === 'number' &&
    Number.isInteger(meta.watermarkCode) &&
    !isHumanSourceType(resolvedDst)
  ) {
    const codeBytes = Buffer.from([(meta.watermarkCode >> 8) & 0xff, meta.watermarkCode & 0xff]);
    assertions.push({
      label: SOFT_BINDING_ASSERTION_LABEL,
      data: {
        alg: 'audioseal.0.2.1',
        blocks: [
          {
            scope: {},
            value: codeBytes.toString('base64'),
          },
        ],
      },
    });
  }

  if (
    meta.merkleRoot ||
    meta.branchId ||
    meta.snapshotId ||
    (meta.ingredients && meta.ingredients.length > 0) ||
    normalizedRegions.length > 0
  ) {
    assertions.push({
      label: PROVENANCE_ASSERTION_LABEL,
      data: {
        specVersion: C2PA_SPEC_VERSION,
        songId: meta.songId,
        merkleRoot: meta.merkleRoot ?? null,
        branchId: meta.branchId ?? null,
        snapshotId: meta.snapshotId ?? null,
        digitalSourceType: resolvedDst,
        ingredients: (meta.ingredients ?? []).map((ing) => ({
          id: ing.id,
          title: ing.title,
          role: ing.role,
          origin: ing.origin,
          digitalSourceType: ing.digitalSourceType,
          blobHash: ing.blobHash ?? null,
          watermarkCode: ing.origin !== 'human' ? (ing.watermarkCode ?? null) : null,
        })),
        ...(normalizedRegions.length > 0 ? { regionsOfInterest: normalizedRegions } : {}),
      },
    });
  }

  const ingredients: NonNullable<ManifestDefinition['ingredients']> | undefined =
    meta.ingredients && meta.ingredients.length > 0
      ? meta.ingredients.map((ing) => ({
          title: ing.title,
          format: ing.format ?? 'audio/wav',
          instance_id: ing.id,
          relationship: 'componentOf',
          digital_source_type: ing.digitalSourceType,
          ...(ing.blobHash ? { hash: ing.blobHash } : {}),
          description: `${ing.role}:${ing.origin}`,
        }))
      : undefined;

  const manifest: ManifestDefinition = {
    claim_version: 2,
    claim_generator_info: [{ name: 'RawChunks', version: '2.5.0', specVersion: C2PA_SPEC_VERSION }],
    title: meta.title || meta.songId,
    format: normalizedMime,
    ...(ingredients ? { ingredients } : {}),
    assertions,
  };

  const tsaUrl = materials.tsaUrl === undefined ? DEFAULT_C2PA_TSA_URL : materials.tsaUrl || undefined;
  const certs = splitPemCertificates(materials.certChainPem);
  const privateKey = createPrivateKey({ key: materials.privateKeyPem, format: 'pem' });
  const builder = await Builder.withJsonAsync(manifest);
  const signer = CallbackSigner.newSigner(
    {
      alg: 'es256',
      certs,
      reserveSize: CALLBACK_SIGNER_RESERVE_BYTES,
      tsaUrl,
      directCoseHandling: false,
    },
    async (data) => {
      const sign = createSign('SHA256');
      sign.update(data);
      sign.end();
      return sign.sign(privateKey);
    },
  );

  const output: { buffer: Buffer | null } = { buffer: null };
  if (resolvedMode === 'sidecar') {
    builder.setNoEmbed(true);
    const sidecarBuf = await builder.signAsync(
      signer,
      { buffer, mimeType: 'application/octet-stream' },
      output,
    );
    if (!sidecarBuf || !sidecarBuf.byteLength) {
      throw new Error('C2PA sidecar signing produced an empty manifest');
    }
    return {
      buffer,
      signed: true,
      mode: 'sidecar',
      sidecar: sidecarBuf,
      manifestBytes: sidecarBuf.byteLength,
    };
  }

  const manifestBuf = await builder.signAsync(signer, { buffer, mimeType: normalizedMime }, output);
  if (!output.buffer || !output.buffer.byteLength) {
    throw new Error('C2PA signing produced an empty audio buffer');
  }
  return {
    buffer: output.buffer,
    signed: true,
    mode: 'embedded',
    manifestBytes: manifestBuf.byteLength,
  };
}

const UNTRUSTED_VALIDATION_SUFFIXES = [
  '.mismatch',
  '.untrusted',
  '.expired',
  '.revoked',
] as const;

function evaluateValidation(
  storeJson: Record<string, any>,
  hasTrustAnchor: boolean,
): { verified: boolean; validationCodes: string[] } {
  const statusEntries = Array.isArray(storeJson.validation_status) ? storeJson.validation_status : [];
  const activeResults = storeJson.validation_results?.activeManifest;
  const successEntries = Array.isArray(activeResults?.success) ? activeResults.success : [];
  const infoEntries = Array.isArray(activeResults?.informational) ? activeResults.informational : [];
  const failureEntries = Array.isArray(activeResults?.failure) ? activeResults.failure : [];

  const toCodes = (entries: unknown[]): string[] =>
    entries
      .map((entry) => (entry && typeof entry === 'object' ? (entry as { code?: unknown }).code : null))
      .filter((code): code is string => typeof code === 'string' && code.length > 0);

  const statusCodes = toCodes(statusEntries);
  const successCodes = toCodes(successEntries);
  const infoCodes = toCodes(infoEntries);
  const failureCodes = toCodes(failureEntries);
  const allCodes = Array.from(new Set([...statusCodes, ...successCodes, ...infoCodes, ...failureCodes]));

  if (!hasTrustAnchor) {
    return { verified: false, validationCodes: allCodes };
  }

  const hasInvalidCode = (code: string): boolean => {
    const lower = code.toLowerCase();
    if (lower === 'signingcredential.untrusted') return true;
    return UNTRUSTED_VALIDATION_SUFFIXES.some((suffix) => lower.endsWith(suffix));
  };

  if (failureCodes.length > 0) {
    return { verified: false, validationCodes: allCodes };
  }
  if (statusCodes.some(hasInvalidCode) || infoCodes.some(hasInvalidCode)) {
    return { verified: false, validationCodes: allCodes };
  }
  const hasTrustedCredential =
    successCodes.includes('signingCredential.trusted') ||
    (successCodes.length === 0 && statusCodes.length === 0 && storeJson.validation_state === 'Trusted');

  return { verified: hasTrustedCredential, validationCodes: allCodes };
}

export async function readProvenance(
  buffer: Buffer,
  mimeType?: string,
  explicitRootCertPem?: Buffer | null,
  sidecar?: Buffer | null,
): Promise<ProvenanceReading | null> {
  if (!Buffer.isBuffer(buffer) || buffer.byteLength === 0) {
    return null;
  }
  const normalizedMime = mimeType ? normalizeAudioMime(mimeType) : undefined;
  const rootPem = explicitRootCertPem === undefined ? getRootCertPem() : explicitRootCertPem;
  const context = rootPem?.byteLength
    ? new Context({
        trust: { trustAnchors: rootPem.toString('utf8') },
        verify: { verifyTrust: true },
      })
    : new Context({ verify: { verifyTrust: true } });

  let reader: Reader | null;
  try {
    if (sidecar && Buffer.isBuffer(sidecar) && sidecar.byteLength > 0) {
      reader = await Reader.fromManifestDataAndAsset(
        sidecar,
        { buffer, mimeType: 'application/octet-stream' },
        context,
      );
    } else {
      reader = await Reader.fromAsset(
        {
          buffer,
          ...(normalizedMime ? { mimeType: normalizedMime } : {}),
        },
        context,
      );
    }
  } catch {
    return null;
  }
  if (!reader) return null;

  const storeJson = reader.json() as Record<string, any>;
  const active = reader.getActive();
  if (!active) return null;

  const { verified, validationCodes } = evaluateValidation(storeJson, Boolean(rootPem?.byteLength));

  const assertions = Array.isArray(active.assertions) ? active.assertions : [];
  const voiceAssertion = assertions.find((item) => item?.label === VOICE_ASSERTION_LABEL);
  const voiceData =
    voiceAssertion && voiceAssertion.data && typeof voiceAssertion.data === 'object'
      ? (voiceAssertion.data as Record<string, unknown>)
      : null;

  let digitalSourceType: string | null = null;
  const regionsOfInterest: TemporalRegionOfInterest[] = [];
  const actionsAssertion = assertions.find(
    (item) => item?.label === 'c2pa.actions.v2' || item?.label === 'c2pa.actions',
  );
  if (actionsAssertion && actionsAssertion.data && typeof actionsAssertion.data === 'object') {
    const actions = (actionsAssertion.data as { actions?: unknown }).actions;
    if (Array.isArray(actions)) {
      if (actions[0] && typeof actions[0] === 'object') {
        const dst = (actions[0] as { digitalSourceType?: unknown }).digitalSourceType;
        if (typeof dst === 'string') digitalSourceType = dst;
      }
      for (const act of actions) {
        if (!act || typeof act !== 'object') continue;
        const rawChanges =
          (act as { changes?: unknown; regionsOfInterest?: unknown }).changes ??
          (act as { regionsOfInterest?: unknown }).regionsOfInterest;
        if (!Array.isArray(rawChanges)) continue;
        for (const roi of rawChanges) {
          if (!roi || typeof roi !== 'object') continue;
          const r = roi as Record<string, unknown>;
          const rawRegions = Array.isArray(r.region) ? r.region : [];
          const temporalRanges = rawRegions
            .filter(
              (rng): rng is { type: 'temporal'; time: { type?: 'npt'; start: string; end: string } } =>
                Boolean(
                  rng &&
                    typeof rng === 'object' &&
                    (rng as { type?: unknown }).type === 'temporal' &&
                    (rng as { time?: unknown }).time &&
                    typeof ((rng as { time?: { start?: unknown } }).time?.start) === 'string' &&
                    typeof ((rng as { time?: { end?: unknown } }).time?.end) === 'string',
                ),
            )
            .map((rng) => ({
              type: 'temporal' as const,
              time: {
                ...(rng.time.type === 'npt' ? { type: 'npt' as const } : {}),
                start: rng.time.start,
                end: rng.time.end,
              },
            }));
          if (temporalRanges.length > 0) {
            const roleOrType = typeof r.type === 'string' ? r.type : typeof r.role === 'string' ? r.role : undefined;
            regionsOfInterest.push({
              region: temporalRanges,
              ...(typeof r.name === 'string' ? { name: r.name } : {}),
              ...(roleOrType ? { type: roleOrType, role: roleOrType } : {}),
              ...(typeof r.description === 'string' ? { description: r.description } : {}),
            });
          }
        }
      }
    }
  }

  const provenanceAssertion = assertions.find((item) => item?.label === PROVENANCE_ASSERTION_LABEL);
  const provenanceData =
    provenanceAssertion && provenanceAssertion.data && typeof provenanceAssertion.data === 'object'
      ? (provenanceAssertion.data as Record<string, unknown>)
      : null;

  const softBindingAssertion = assertions.find((item) => item?.label === SOFT_BINDING_ASSERTION_LABEL);
  const softBindingData =
    softBindingAssertion && softBindingAssertion.data && typeof softBindingAssertion.data === 'object'
      ? (softBindingAssertion.data as Record<string, unknown>)
      : null;

  const generatorInfo = Array.isArray(active.claim_generator_info) ? active.claim_generator_info[0] : null;
  const specVersion =
    typeof provenanceData?.specVersion === 'string'
      ? provenanceData.specVersion
      : typeof (generatorInfo as { specVersion?: unknown } | null)?.specVersion === 'string'
        ? String((generatorInfo as { specVersion?: unknown }).specVersion)
        : null;

  const activeIngredients = Array.isArray(active.ingredients) ? active.ingredients : [];

  return {
    songId: typeof voiceData?.songId === 'string' ? voiceData.songId : null,
    takeId: typeof voiceData?.takeId === 'string' ? voiceData.takeId : null,
    voiceId: typeof voiceData?.voiceId === 'string' ? voiceData.voiceId : null,
    origin: typeof voiceData?.origin === 'string' ? voiceData.origin : null,
    attestationId: typeof voiceData?.attestationId === 'string' ? voiceData.attestationId : null,
    watermarkCode:
      typeof voiceData?.watermarkCode === 'number' && Number.isInteger(voiceData.watermarkCode)
        ? voiceData.watermarkCode
        : null,
    activeLabel: reader.activeLabel() ?? null,
    claimGenerator: typeof active.claim_generator === 'string' ? active.claim_generator : null,
    digitalSourceType,
    specVersion,
    merkleRoot: typeof provenanceData?.merkleRoot === 'string' ? provenanceData.merkleRoot : null,
    ingredientCount: activeIngredients.length,
    softBindingAlg: typeof softBindingData?.alg === 'string' ? softBindingData.alg : null,
    regionsOfInterest,
    verified,
    validationCodes,
  };
}
