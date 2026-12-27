import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseEnv } from 'node:util';
import { parse as parseYaml } from 'yaml';

const root = fileURLToPath(new URL('.', import.meta.url));
const project = process.env.GOOGLE_CLOUD_PROJECT_ID ?? 'gen-lang-client-0035632562';
const region = 'us-central1';

const k8sTargets = {
  api: { manifest: 'k8s/backend.yaml', source: '.', config: 'cloudbuild.yaml' },
  analyze: { manifest: 'k8s/analyze.yaml', source: 'editing', config: 'editing/cloudbuild.yaml' },
  verify: { manifest: 'k8s/verify.yaml', source: 'verify' },
  export: { manifest: 'k8s/export.yaml', source: 'export' },
  video: {
    manifest: 'k8s/video.yaml',
    source: 'video',
    config: 'video/cloudbuild.yaml',
    context: `gke_${project}_${region}_render`,
    dsp: true,
  },
};

const ACESTEP_LM_MODEL = 'acestep-5Hz-lm-4B';
const ACESTEP_GCS_BUCKET = 'rawchunks-acestep-us-central1';

const cloudRunGpuRequiredEnv = [
  'ACESTEP_GCS_TRANSPORT=https',
  'ACESTEP_GCS_WORKERS=48',
  `ACESTEP_COMPILE_CACHE_GCS=gs://${ACESTEP_GCS_BUCKET}/cache/sm_120_compile.tar`,
  'ACESTEP_COMPILE_MODEL=true',
  'TORCHINDUCTOR_FX_GRAPH_CACHE=1',
  'TORCHINDUCTOR_AUTOGRAD_CACHE=1',
  'TORCHINDUCTOR_CACHE_DIR=/tmp/.cache/compile/sm_120/inductor',
  'TRITON_CACHE_DIR=/tmp/.cache/compile/sm_120/triton',
  'HF_HUB_OFFLINE=1',
  'ACESTEP_CACHE_STEMS_IN_REDIS=true',
  'ACESTEP_VALKEY_UPLOAD_TIMEOUT_SEC=15.0',
  'ACESTEP_LM_BACKEND=vllm',
  'ACESTEP_LM_GPU_MEMORY_UTILIZATION=0.50',
  'ACESTEP_VAE_CHECKPOINT=scragvae',
  'ACESTEP_VAE_DECODE_CHUNK_SIZE=1536',
  'TORCH_CUDA_ARCH_LIST=12.0',
  'ACESTEP_ATTENTION_BACKEND=flash_attn_2',
  'ACESTEP_MSST_BATCH_SIZE=8',
  'ACESTEP_LM_KV_DTYPE=fp8_e4m3',
  'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
  'ACESTEP_CLEAN_ROOM_ONLY=true',
  'ACESTEP_LEASE_MS=180000',
  'ACESTEP_INIT_SWAPPER=true',
  'ACESTEP_INIT_ISOLATOR=true',
  'ACESTEP_HTTP_WORKERS=8',
  'ACESTEP_GEN_LANE_LIMIT=4',
  'ACESTEP_UTILITY_LANE_LIMIT=4',
  `HSVC_BASE_GCS=gs://${ACESTEP_GCS_BUCKET}/hsvc-clean/checkpoints/latest/`,
  `HSVC_REF_ENC_GCS=gs://${ACESTEP_GCS_BUCKET}/hsvc-clean/ref_enc/latest/`,
  `ACESTEP_LM_MODEL_PATH=${ACESTEP_LM_MODEL}`,
  `DEFAULT_LM_MODEL=${ACESTEP_LM_MODEL}`,
];

const cloudRunGpuRequiredSecrets = [
  'VALKEY_REQUESTS_PASSWORD=VALKEY_REQUESTS_PASSWORD:latest',
  'HF_TOKEN=hf-token:latest',
];

export function readCloudRunServiceConfig(manifestRelPath = 'deploy/gpu.yaml') {
  const manifestUrl = new URL(manifestRelPath, import.meta.url);
  const doc = parseYaml(readFileSync(manifestUrl, 'utf8'));
  const podSpec = doc?.spec?.template?.spec;
  const container = podSpec?.containers?.[0];
  if (!podSpec || !container || !Array.isArray(container.env)) {
    throw new Error(`Invalid Cloud Run service manifest: ${manifestRelPath}`);
  }
  const envMap = {};
  const secretMap = {};
  for (const entry of container.env) {
    if (!entry || typeof entry.name !== 'string' || !entry.name.trim()) continue;
    if (entry.value !== undefined) {
      envMap[entry.name] = String(entry.value);
    } else if (entry.valueFrom?.secretKeyRef?.name && entry.valueFrom?.secretKeyRef?.key) {
      secretMap[entry.name] = `${entry.valueFrom.secretKeyRef.name}:${entry.valueFrom.secretKeyRef.key}`;
    }
  }
  const envEntries = Object.entries(envMap).map(([k, v]) => `${k}=${v}`);
  const secretEntries = Object.entries(secretMap).map(([k, v]) => `${k}=${v}`);
  const annotations = doc?.spec?.template?.metadata?.annotations ?? {};
  const minScale = annotations['autoscaling.knative.dev/minScale'] !== undefined
    ? Number(annotations['autoscaling.knative.dev/minScale'])
    : undefined;
  const maxScale = annotations['autoscaling.knative.dev/maxScale'] !== undefined
    ? Number(annotations['autoscaling.knative.dev/maxScale'])
    : undefined;
  const startupProbe = container.startupProbe ?? undefined;
  const livenessProbe = container.livenessProbe ?? undefined;
  const concurrency = podSpec.containerConcurrency !== undefined ? Number(podSpec.containerConcurrency) : undefined;
  const timeoutSeconds = podSpec.timeoutSeconds !== undefined ? Number(podSpec.timeoutSeconds) : undefined;
  return {
    envMap,
    secretMap,
    envEntries,
    secretEntries,
    concurrency,
    timeoutSeconds,
    minScale,
    maxScale,
    startupProbe,
    livenessProbe,
  };
}

function formatCloudRunProbeFlag(probe) {
  if (!probe || typeof probe !== 'object') return null;
  const parts = [];
  if (probe.httpGet?.path) parts.push(`httpGet.path=${probe.httpGet.path}`);
  if (probe.httpGet?.port) parts.push(`httpGet.port=${probe.httpGet.port}`);
  if (Number.isInteger(probe.initialDelaySeconds)) parts.push(`initialDelaySeconds=${probe.initialDelaySeconds}`);
  if (Number.isInteger(probe.periodSeconds)) parts.push(`periodSeconds=${probe.periodSeconds}`);
  if (Number.isInteger(probe.failureThreshold)) parts.push(`failureThreshold=${probe.failureThreshold}`);
  if (Number.isInteger(probe.timeoutSeconds)) parts.push(`timeoutSeconds=${probe.timeoutSeconds}`);
  return parts.length > 0 ? parts.join(',') : null;
}

export function buildCloudRunServiceUpdateArgs({ name, image, manifest, projectId = project, regionName = region }) {
  const cfg = readCloudRunServiceConfig(manifest);
  for (const spec of cloudRunGpuRequiredEnv) {
    const eq = spec.indexOf('=');
    const key = spec.slice(0, eq);
    const expected = spec.slice(eq + 1);
    if (cfg.envMap[key] !== expected) {
      throw new Error(`Manifest ${manifest} drift for ${key}: expected ${expected}, found ${cfg.envMap[key] ?? '<unset>'}`);
    }
  }
  for (const spec of cloudRunGpuRequiredSecrets) {
    const eq = spec.indexOf('=');
    const key = spec.slice(0, eq);
    const expected = spec.slice(eq + 1);
    if (cfg.secretMap[key] !== expected) {
      throw new Error(`Manifest ${manifest} secret drift for ${key}: expected ${expected}, found ${cfg.secretMap[key] ?? '<unset>'}`);
    }
  }
  const hasComma = cfg.envEntries.some((item) => item.includes(','));
  const envArg = hasComma ? `^@^${cfg.envEntries.join('@')}` : cfg.envEntries.join(',');
  const args = [
    'run',
    'services',
    'update',
    name,
    '--project',
    projectId,
    '--region',
    regionName,
    '--image',
    image,
    '--set-env-vars',
    envArg,
    '--set-secrets',
    cfg.secretEntries.join(','),
  ];
  if (Number.isInteger(cfg.concurrency) && cfg.concurrency > 0) {
    args.push('--concurrency', String(cfg.concurrency));
  }
  if (Number.isInteger(cfg.timeoutSeconds) && cfg.timeoutSeconds > 0) {
    args.push('--timeout', `${cfg.timeoutSeconds}s`);
  }
  if (Number.isInteger(cfg.minScale) && cfg.minScale >= 0) {
    args.push('--min-instances', String(cfg.minScale));
  }
  if (Number.isInteger(cfg.maxScale) && cfg.maxScale > 0) {
    args.push('--max-instances', String(cfg.maxScale));
  }
  const startupSpec = formatCloudRunProbeFlag(cfg.startupProbe);
  if (startupSpec) {
    args.push('--startup-probe', startupSpec);
  }
  const livenessSpec = formatCloudRunProbeFlag(cfg.livenessProbe);
  if (livenessSpec) {
    args.push('--liveness-probe', livenessSpec);
  }
  return args;
}

const cloudRunTargets = {
  acestep: {
    kind: 'service',
    name: 'acestep',
    source: 'worker',
    config: 'worker/cloudbuild.yaml',
    manifest: 'deploy/gpu.yaml',
    gcsRequiredPrefix: `gs://${ACESTEP_GCS_BUCKET}/${ACESTEP_LM_MODEL}/`,
    repository: `${region}-docker.pkg.dev/${project}/rawchunks/acestep`,
    dsp: true,
  },
  train: {
    kind: 'job',
    name: 'voice-train',
    source: 'worker/train',
    config: 'worker/train/cloudbuild.yaml',
    taskTimeout: '900s',
    repository: `${region}-docker.pkg.dev/${project}/rawchunks/voice-train`,
    beta: true,
    dsp: true,
  },
};

export const BACKEND_SECRET_KEYS = [
  'FIREWORKS_API_KEY',
  'STRIPE_PUBLISHABLE_KEY',
  'STRIPE_SECRET_KEY',
  'STRIPE_WEBHOOK_SECRET',
  'STRIPE_TESTNET_PUBLISHABLE_KEY',
  'STRIPE_TESTNET_SECRET_KEY',
  'STRIPE_TESTNET_WEBHOOK_SECRET',
];

export const STRIPE_SECRET_KEYS = BACKEND_SECRET_KEYS.filter((k) => k.startsWith('STRIPE_'));

export function readStripeSecretEntries(envPath = resolve(root, '.env'), env = process.env) {
  const fileVars = existsSync(envPath) ? parseEnv(readFileSync(envPath, 'utf8')) : {};
  const entries = {};
  const missing = [];
  for (const key of BACKEND_SECRET_KEYS) {
    const raw = fileVars[key] ?? env[key] ?? '';
    const value = typeof raw === 'string' ? raw.trim() : '';
    if (!value) {
      missing.push(key);
    } else {
      entries[key] = value;
    }
  }
  if (missing.length > 0) {
    throw new Error(`Missing required credentials for backend-secrets sync: ${missing.join(', ')}`);
  }
  return entries;
}

export function buildStripeSecretPatch(entries) {
  const data = {};
  for (const key of BACKEND_SECRET_KEYS) {
    const value = typeof entries?.[key] === 'string' ? entries[key].trim() : '';
    if (!value) {
      throw new Error(`Missing required credential in secret patch: ${key}`);
    }
    data[key] = Buffer.from(value, 'utf8').toString('base64');
  }
  return { data };
}

export function syncBackendStripeSecrets({
  context,
  namespace = 'rawchunks',
  secretName = 'backend-secrets',
  envPath = resolve(root, '.env'),
  env = process.env,
  exec = execFileSync,
}) {
  const entries = readStripeSecretEntries(envPath, env);
  const patch = buildStripeSecretPatch(entries);
  const tempDir = mkdtempSync(join(tmpdir(), 'rawchunks-secrets-'));
  const patchPath = join(tempDir, 'patch.json');
  try {
    writeFileSync(patchPath, JSON.stringify(patch), { mode: 0o600 });
    exec(
      'kubectl',
      [
        '--context',
        context,
        'patch',
        'secret',
        secretName,
        '-n',
        namespace,
        '--type=merge',
        '--patch-file',
        patchPath,
        '-o',
        'name',
      ],
      { cwd: root, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] },
    );
  } finally {
    rmSync(tempDir, { recursive: true, force: true });
  }
  console.log(`Synced ${BACKEND_SECRET_KEYS.length} secret keys into ${namespace}/${secretName}`);
  return { syncedKeys: [...BACKEND_SECRET_KEYS], namespace, secretName };
}

function isExactSemver(raw) {
  if (typeof raw !== 'string') return false;
  const parts = raw.trim().split('.');
  return parts.length === 3 && parts.every((p) => p.length > 0 && [...p].every((c) => c >= '0' && c <= '9'));
}

export function readDspVersion(
  lockPath = resolve(root, 'package-lock.json'),
  pkgPath = resolve(root, 'package.json'),
) {
  const pkg = JSON.parse(readFileSync(pkgPath, 'utf8'));
  const declared = pkg?.dependencies?.['@rawchunks/dsp'];
  if (typeof declared !== 'string' || !declared.trim()) {
    throw new Error(`Missing @rawchunks/dsp dependency in ${pkgPath}`);
  }
  const lock = JSON.parse(readFileSync(lockPath, 'utf8'));
  const version = lock?.packages?.['node_modules/@rawchunks/dsp']?.version;
  if (!isExactSemver(version)) {
    throw new Error(`Missing or non-semver @rawchunks/dsp version in ${lockPath}: ${String(version)}`);
  }
  return version.trim();
}

export function ensureDspWheel({
  version = readDspVersion(),
  projectId = project,
  regionName = region,
  repo = 'dsp',
  sourceDir = resolve(root, 'node_modules/@rawchunks/dsp'),
  config = 'deploy/wheel.yaml',
  exec = execFileSync,
} = {}) {
  if (!isExactSemver(version)) {
    throw new Error(`Invalid dsp wheel version: ${String(version)}`);
  }
  const describeArgs = [
    'artifacts',
    'versions',
    'describe',
    version,
    '--package=dsp',
    `--repository=${repo}`,
    `--location=${regionName}`,
    '--project',
    projectId,
    '--format=value(name)',
  ];
  try {
    const existing = exec('gcloud', describeArgs, {
      cwd: root,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    }).trim();
    if (existing) {
      return { version, uploaded: false, resource: existing };
    }
  } catch {
    // Missing in Artifact Registry — build & upload from installed @rawchunks/dsp below.
  }

  const installedPkgPath = join(sourceDir, 'package.json');
  if (!existsSync(installedPkgPath)) {
    throw new Error(`Cannot build missing dsp==${version} wheel: ${installedPkgPath} not found. Run npm ci.`);
  }
  const installedPkg = JSON.parse(readFileSync(installedPkgPath, 'utf8'));
  if (installedPkg?.version !== version) {
    throw new Error(
      `Installed node_modules/@rawchunks/dsp (${installedPkg?.version}) does not match package-lock.json (${version}). Run npm ci.`,
    );
  }
  for (const reqFile of ['pyproject.toml', 'python/Dockerfile.wheel', 'crates/python/Cargo.toml', 'crates/python/Cargo.lock', 'dist/assets/hrir.bin']) {
    if (!existsSync(join(sourceDir, reqFile))) {
      throw new Error(
        `Installed @rawchunks/dsp@${version} is missing ${reqFile}; publish @rawchunks/dsp with PyO3 build sources included in package.json "files" to enable automatic wheel builds.`,
      );
    }
  }

  console.log(`Building and uploading missing Python wheel dsp==${version} from ${sourceDir}...`);
  exec(
    'gcloud',
    [
      'builds',
      'submit',
      '--project',
      projectId,
      '--config',
      config,
      '--substitutions',
      `_DSP_VERSION=${version},_AR_LOCATION=${regionName},_AR_REPO=${repo}`,
      sourceDir,
    ],
    { cwd: root, encoding: 'utf8', stdio: 'inherit' },
  );

  const verified = exec('gcloud', describeArgs, {
    cwd: root,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  }).trim();
  if (!verified) {
    throw new Error(`Wheel upload completed but dsp==${version} was not found in Artifact Registry`);
  }
  return { version, uploaded: true, resource: verified };
}

const run = (command, args, capture = false) => execFileSync(command, args, {
  cwd: root, encoding: 'utf8', stdio: capture ? ['ignore', 'pipe', 'inherit'] : 'inherit',
});

const buildAndDigest = (repository, source, config = null, { dspVersion = null } = {}) => {
  const tag = `${repository}:build-${Date.now()}-${randomUUID().slice(0, 8)}`;
  if (config) {
    const substitutions = dspVersion ? `_IMAGE_TAG=${tag},_DSP_VERSION=${dspVersion}` : `_IMAGE_TAG=${tag}`;
    run('gcloud', ['builds', 'submit', '--project', project, '--config', config, '--substitutions', substitutions, source]);
  } else {
    run('gcloud', ['builds', 'submit', '--project', project, '--tag', tag, source]);
  }
  const digest = run('gcloud', ['artifacts', 'docker', 'images', 'describe', tag, '--project', project, '--format=value(image_summary.digest)'], true).trim();
  if (!/^sha256:[a-f0-9]{64}$/.test(digest)) throw new Error('Registry returned no immutable image digest');
  return `${repository}@${digest}`;
};

const updateManifestImage = (manifest, repository, image) => {
  const specPath = new URL(manifest, import.meta.url);
  const specLines = readFileSync(specPath, 'utf8').split('\n');
  const prefixes = [`${repository}@sha256:`, `${repository}:`];
  let changed = false;
  const updatedLines = specLines.map(line => {
    for (const prefix of prefixes) {
      const idx = line.indexOf(prefix);
      if (idx !== -1) {
        changed = true;
        return `${line.slice(0, idx)}${image}`;
      }
    }
    return line;
  });
  if (changed) writeFileSync(specPath, updatedLines.join('\n'));
};

function main() {
  const rawTargetArg = process.argv.slice(2).find(arg => !arg.startsWith('--'))
    ?? process.argv.slice(2).find(arg => arg.startsWith('--target='))?.slice('--target='.length)
    ?? 'api';
  const targetName = rawTargetArg === 'cloudrun' ? 'acestep' : rawTargetArg;

  if (targetName === 'wheel') {
    const result = ensureDspWheel({ version: readDspVersion() });
    console.log(`dsp==${result.version}: ${result.uploaded ? 'built & uploaded' : 'already in Artifact Registry'} (${result.resource})`);
    process.exit(0);
  }

  if (cloudRunTargets[targetName]) {
    const target = cloudRunTargets[targetName];
    if (target.gcsRequiredPrefix) {
      const listed = run('gcloud', ['storage', 'ls', target.gcsRequiredPrefix, '--project', project], true).trim();
      if (!listed) {
        throw new Error(`Required GCS model weights prefix is empty or missing: ${target.gcsRequiredPrefix}`);
      }
    }
    const dspVersion = target.dsp ? ensureDspWheel({ version: readDspVersion() }).version : null;
    const image = buildAndDigest(target.repository, target.source, target.config ?? null, { dspVersion });
    if (target.kind === 'service') {
      const updateArgs = buildCloudRunServiceUpdateArgs({
        name: target.name,
        image,
        manifest: target.manifest,
        projectId: project,
        regionName: region,
      });
      run('gcloud', updateArgs);
      run('gcloud', ['run', 'services', 'update-traffic', target.name, '--project', project, '--region', region, '--to-latest']);
    } else {
      const prefix = target.beta ? ['beta', 'run'] : ['run'];
      const jobArgs = [...prefix, 'jobs', 'update', target.name, '--project', project, '--region', region, '--image', image];
      if (target.taskTimeout) jobArgs.push('--task-timeout', target.taskTimeout);
      run('gcloud', jobArgs);
    }
    if (target.manifest) updateManifestImage(target.manifest, target.repository, image);
    console.log(`${target.name}: ${image}`);
    process.exit(0);
  }

  const target = k8sTargets[targetName];
  if (!target) throw new Error('Expected deployment target: api, verify, export, analyze, video, acestep, train, or wheel');
  const context = process.env.RAWCHUNKS_CONTEXT ?? target.context ?? run('kubectl', ['config', 'current-context'], true).trim();
  const kubectl = (args, capture = false) => run('kubectl', ['--context', context, ...args], capture);
  const resources = kubectl(['create', '--dry-run=client', '-f', target.manifest, '-o',
    'jsonpath={.kind}|{.metadata.name}|{.metadata.namespace}|{.spec.template.spec.containers[*].image}|{.spec.template.spec.containers[*].name}{"\\n"}',
  ], true).trim().split('\n').map(line => line.split('|'));
  const deployments = resources.filter(resource => resource[0] === 'Deployment');
  if (!deployments.length) throw new Error('No deployment in target manifest');
  for (const [, name, namespace, image, containerName] of deployments) {
    if (!name || !namespace || !image || image.includes(' ') || !containerName || containerName.includes(' ')) throw new Error('Expected one intended container per deployment');
  }
  const repositoryOf = (image) => {
    const withoutDigest = image.split('@')[0];
    const lastSlash = withoutDigest.lastIndexOf('/');
    const tagSep = withoutDigest.indexOf(':', lastSlash + 1);
    return tagSep === -1 ? withoutDigest : withoutDigest.slice(0, tagSep);
  };
  const repository = repositoryOf(deployments[0][3]);
  if (deployments.some(resource => repositoryOf(resource[3]) !== repository)) throw new Error('Intended deployments must share the built image repository');
  for (const [, name, namespace] of deployments) kubectl(['get', 'deployment', name, '-n', namespace, '--ignore-not-found']);
  if (targetName === 'api') {
    syncBackendStripeSecrets({ context, namespace: deployments[0][2] });
  }
  const dspVersion = target.dsp ? ensureDspWheel({ version: readDspVersion() }).version : null;
  const image = buildAndDigest(repository, target.source, target.config ?? null, { dspVersion });
  const path = new URL(target.manifest, import.meta.url);
  const manifest = readFileSync(path, 'utf8');
  let updated = manifest;
  for (const current of new Set(deployments.map(resource => resource[3]))) {
    const expected = deployments.filter(resource => resource[3] === current).length;
    if (updated.split(current).length - 1 !== expected) throw new Error('Image occurrences must match the intended deployment containers');
    updated = updated.replaceAll(current, image);
  }
  writeFileSync(path, updated);
  kubectl(['apply', '-f', target.manifest]);
  for (const [, name, namespace, , containerName] of deployments) {
    kubectl(['rollout', 'status', `deployment/${name}`, '-n', namespace, '--timeout=20m']);
    const running = JSON.parse(kubectl(['get', 'deployment', name, '-n', namespace, '-o', 'json'], true));
    if (running.spec.template.spec.containers.find(item => item.name === containerName)?.image !== image) throw new Error('Deployment image changed during rollout');
    console.log(`${name}: ${image}`);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
