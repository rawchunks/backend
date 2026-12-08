import { execFile } from 'node:child_process';
import { createPrivateKey, createSign } from 'node:crypto';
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

export interface SignResult {
  buffer: Buffer;
  signed: boolean;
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
 * Generates a C2PA-compliant 2-cert ECDSA P-256 chain (Root CA -> Leaf signing cert with
 * AuthorityKeyIdentifier, keyUsage=digitalSignature, extendedKeyUsage=emailProtection).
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
        'extendedKeyUsage = emailProtection',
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
  return base;
}

const PEM_CERT_BEGIN = '-----BEGIN CERTIFICATE-----';
const PEM_CERT_END = '-----END CERTIFICATE-----';
const CALLBACK_SIGNER_RESERVE_BYTES = 20_480;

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

const SIGNABLE_AUDIO_MIMES = new Set(['audio/wav', 'audio/mpeg', 'audio/mp4', 'audio/m4a']);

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
const AI_POST_MODELS = new Set(['dereverb', 'debleed', 'hsvc-48k']);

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
  return lower.startsWith('acestep') || lower.startsWith('hsvc') || lower.startsWith('demucs') || lower.startsWith('bs-roformer') || lower.startsWith('duality');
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