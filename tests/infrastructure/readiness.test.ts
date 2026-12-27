import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parse } from 'yaml';
import { resources, deployments, containers } from './manifests';

describe('Deployment configuration', () => {
  it('has a single unambiguous resource definition per kind/namespace/name', () => {
    const identities = resources.map(x => `${x.kind}/${x.metadata.namespace}/${x.metadata.name}`);
    expect(new Set(identities).size).toBe(identities.length);
  });
  it.each(containers.map(x => [x.deployment.sourceFile, x]))('%s avoids mutable latest tags', (_, { container }) => {
    expect(container.image).not.toMatch(/:latest$/);
    expect(container.image).toMatch(/[@:]/);
  });
  it.each(containers.map(x => [x.deployment.sourceFile, x]))('%s supplies probes, requests and limits', (_, { container }) => {
    expect(container.readinessProbe).toBeTruthy();
    expect(container.livenessProbe).toBeTruthy();
    expect(container.resources?.requests?.memory).toBeTruthy();
    expect(container.resources?.limits?.memory).toBeTruthy();
  });
  it('gives slow model initialization a startup probe', () => {
    for (const { deployment, container } of containers.filter(x => x.deployment.metadata.name.startsWith('acestep'))) expect(container.startupProbe, deployment.sourceFile).toBeTruthy();
  });
  it('sets matchLabelKeys: [pod-template-hash] on every deployment topologySpreadConstraint to prevent rolling-update deadlocks', () => {
    const spreadDeployments = deployments.filter(
      (d) => Array.isArray(d.spec?.template?.spec?.topologySpreadConstraints) && d.spec.template.spec.topologySpreadConstraints.length > 0,
    );
    expect(spreadDeployments.length).toBeGreaterThanOrEqual(5);
    for (const dep of spreadDeployments) {
      for (const constraint of dep.spec.template.spec.topologySpreadConstraints) {
        expect(constraint.matchLabelKeys, dep.sourceFile).toContain('pod-template-hash');
      }
    }
  });
  it('removes stale GKE acestep deployments and syncs live Cloud Run RTX PRO 6000 env and secret refs', () => {
    expect(existsSync(fileURLToPath(new URL('../../k8s/acestep-xl-15.yaml', import.meta.url)))).toBe(false);
    expect(deployments.find(x => x.metadata.name === 'acestep-xl-15')).toBeUndefined();
    expect(deployments.find(x => x.metadata.name === 'acestep-base')).toBeUndefined();
    expect(deployments.find(x => x.metadata.name === 'acestep-training')).toBeUndefined();
    expect(resources.find(x => x.kind === 'Service' && x.metadata.name === 'acestep-base-service')).toBeUndefined();
    expect(resources.filter(x => x.kind === 'ScaledObject')).toHaveLength(0);

    const crGpu = parse(readFileSync(new URL('../../deploy/gpu.yaml', import.meta.url), 'utf8'));
    expect(crGpu.spec.template.spec.containerConcurrency).toBe(12);
    const container = crGpu.spec.template.spec.containers[0];
    const envEntries: any[] = container.env;
    const env = Object.fromEntries(envEntries.filter(e => e.value !== undefined).map(e => [e.name, e.value]));
    const secrets = Object.fromEntries(
      envEntries.filter(e => e.valueFrom?.secretKeyRef).map(e => [e.name, e.valueFrom.secretKeyRef]),
    );
    expect(env.ACESTEP_ROFORMER_FP16).toBeUndefined();
    expect(env.ACESTEP_MSST_BATCH_SIZE).toBe('8');
    expect(env.ACESTEP_COMPILE_CACHE_GCS).toBe('gs://rawchunks-acestep-us-central1/cache/sm_120_compile.tar');
    expect(env.ACESTEP_COMPILE_MODEL).toBe('true');
    expect(env.TORCHINDUCTOR_FX_GRAPH_CACHE).toBe('1');
    expect(env.TORCHINDUCTOR_AUTOGRAD_CACHE).toBe('1');
    expect(env.TORCHINDUCTOR_CACHE_DIR).toBe('/tmp/.cache/compile/sm_120/inductor');
    expect(env.TRITON_CACHE_DIR).toBe('/tmp/.cache/compile/sm_120/triton');
    expect(env.HF_HUB_OFFLINE).toBe('1');
    expect(env.ACESTEP_CACHE_STEMS_IN_REDIS).toBe('true');
    expect(env.ACESTEP_LM_BACKEND).toBe('vllm');
    expect(env.ACESTEP_VAE_DECODE_CHUNK_SIZE).toBe('1536');
    expect(env.ACESTEP_GCS_WORKERS).toBe('48');
    expect(secrets.VALKEY_REQUESTS_PASSWORD).toEqual({ name: 'VALKEY_REQUESTS_PASSWORD', key: 'latest' });
    expect(secrets.HF_TOKEN).toEqual({ name: 'hf-token', key: 'latest' });
    expect(env.ACESTEP_INIT_DEMUCS).toBeUndefined();
    expect(env.ACESTEP_TRAINING_URL).toBeUndefined();
    expect(env.GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS).toBeUndefined();
  });
  it('retires detached trainweights disk and keeps zero dead generation/L4 disks', () => {
    expect(resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === 'checkpoints-base')).toBeUndefined();
    expect(resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === 'genweights')).toBeUndefined();
    expect(resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === 'weights')).toBeUndefined();
    expect(resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === 'trainweights')).toBeUndefined();
    expect(resources.find(x => x.kind === 'PersistentVolumeClaim' && x.metadata.name === 'trainweights')).toBeUndefined();
    const storageClass = resources.find(x => x.kind === 'StorageClass' && x.metadata.name === 'hyperdisk');
    expect(storageClass).toBeTruthy();
  });
  it('disables container privilege escalation and runs the API as non-root', () => {
    for (const { deployment, container } of containers.filter(x => x.deployment.metadata.namespace === 'rawchunks')) {
      if (container.name === 'api') expect(container.securityContext?.runAsNonRoot).toBe(true);
      expect(container.securityContext?.allowPrivilegeEscalation, deployment.sourceFile).toBe(false);
      expect(container.securityContext?.capabilities?.drop, deployment.sourceFile).toContain('ALL');
    }
  });
  it('declares API availability across two replicas and disruption protection', () => {
    for (const d of deployments.filter(x => x.metadata.name === 'api')) expect(d.spec.replicas).toBeGreaterThanOrEqual(2);
    expect(resources.some(x => x.kind === 'PodDisruptionBudget')).toBe(true);
  });
  it('isolates the worker and keeps API replication bounded', () => {
    expect(resources.some(x => x.kind === 'NetworkPolicy')).toBe(true);
    expect(deployments.find(x => x.metadata.name === 'api')?.spec.replicas).toBe(2);
    expect(deployments.find(x => x.metadata.name === 'acestep-training')).toBeUndefined();
    expect(deployments.find(x => x.metadata.name === 'api')?.spec.template.spec.nodeSelector?.role).toBe('system');
  });
  it('loads API runtime credentials via explicit secretKeyRef without broad envFrom secret dumps', () => {
    const api = deployments.find(d => d.metadata.name === 'api')!;
    const container = api.spec.template.spec.containers[0];
    expect(container.envFrom).toBeUndefined();
    const secretRefs = (container.env ?? [])
      .filter((e: any) => e?.valueFrom?.secretKeyRef?.name === 'backend-secrets')
      .map((e: any) => e.valueFrom.secretKeyRef.key);
    for (const requiredKey of [
      'SONG_DATABASE_URL',
      'USER_DATABASE_URL',
      'ACESTEP_API_KEY',
      'STRIPE_SECRET_KEY',
      'STRIPE_TESTNET_SECRET_KEY',
      'STRIPE_WEBHOOK_SECRET',
      'STRIPE_TESTNET_WEBHOOK_SECRET',
      'VALKEY_REQUESTS_SERVICE_URI',
      'VALKEY_WIPS_SERVICE_URI',
      'VALKEY_CACHE_SERVICE_URI',
    ]) {
      expect(secretRefs).toContain(requiredKey);
    }
    for (const excludedKey of [
      'TESTER_PRIVATE_KEY',
      'GHCR_TOKEN',
      'HF_TOKEN',
      'COINFLOW_SANDBOX_API_KEY',
      'BASISTHEORY_TEST_API_KEY',
    ]) {
      expect(secretRefs).not.toContain(excludedKey);
    }
    const c2paVol = api.spec.template.spec.volumes.find((v: any) => v.name === 'c2pa-signing');
    expect(c2paVol?.secret?.secretName).toBe('c2pa-signing');
    expect(c2paVol?.secret?.optional).toBeUndefined();
  });
  it('starts the GPU worker without installing packages', () => {
    for (const d of deployments.filter(d => d.metadata.name.startsWith('acestep'))) {
      const c = d.spec.template.spec.containers[0];
      expect([...(c.command || []), ...(c.args || [])].join(' ')).not.toMatch(/pip install|git clone|apt-get/);
      expect(c.command).toContain('--no-sync');
    }
  });
  it('builds both stages with npm ci from the committed lockfile and pins every base image by digest', () => {
    const dockerfile = readFileSync(new URL('../../Dockerfile', import.meta.url), 'utf8');
    expect(dockerfile.match(/RUN npm ci/g)?.length).toBe(2);
    const fromLines = dockerfile.split('\n').map((l) => l.trim()).filter((l) => l.startsWith('FROM '));
    expect(fromLines.length).toBe(3);
    for (const line of fromLines) {
      expect(line).toMatch(/@sha256:[a-f0-9]{64}\b/);
    }
  });
  it('autoscales the API deployment between 2 and 8 replicas at 75% CPU', () => {
    const hpa = resources.find((x) => x.kind === 'HorizontalPodAutoscaler' && x.metadata.name === 'api')!;
    expect(hpa).toBeTruthy();
    expect(hpa.apiVersion).toBe('autoscaling/v2');
    expect(hpa.metadata.namespace).toBe('rawchunks');
    expect(hpa.spec.scaleTargetRef).toMatchObject({ apiVersion: 'apps/v1', kind: 'Deployment', name: 'api' });
    expect(hpa.spec.minReplicas).toBe(2);
    expect(hpa.spec.maxReplicas).toBe(8);
    expect(hpa.spec.metrics).toContainEqual({
      type: 'Resource',
      resource: { name: 'cpu', target: { type: 'Utilization', averageUtilization: 75 } },
    });
  });
  it('retires standalone MoQ deployment and keeps deploy.mjs/worker env parity', () => {
    expect(deployments.find((d) => d.metadata.name === 'moq')).toBeUndefined();
    expect(existsSync(fileURLToPath(new URL('../../k8s/moq.yaml', import.meta.url)))).toBe(false);

    const deployMjs = readFileSync(new URL('../../deploy.mjs', import.meta.url), 'utf8');
    expect(deployMjs).toContain('ACESTEP_VAE_CHECKPOINT=scragvae');
    expect(deployMjs).toContain('HSVC_BASE_GCS=gs://${ACESTEP_GCS_BUCKET}/hsvc-clean/checkpoints/latest/');
    expect(deployMjs).toContain('HSVC_REF_ENC_GCS=gs://${ACESTEP_GCS_BUCKET}/hsvc-clean/ref_enc/latest/');

    const workerDockerfile = readFileSync(new URL('../../worker/Dockerfile', import.meta.url), 'utf8');
    expect(workerDockerfile).toContain('ACESTEP_GCS_TRANSPORT="https"');
    expect(workerDockerfile).not.toContain('GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS');
  });
});
