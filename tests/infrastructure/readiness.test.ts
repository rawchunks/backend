import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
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
  it('loads the worker at startup and reads checkpoint shards in parallel', () => {
    const worker = deployments.find(x => x.metadata.name === 'acestep-xl-15')!;
    const env = Object.fromEntries(worker.spec.template.spec.containers[0].env.map((entry: any) => [entry.name, entry.value]));
    expect(env.ACESTEP_NO_INIT).toBe('false');
    expect(env.HF_ENABLE_PARALLEL_LOADING).toBe('true');
  });
  it('keeps Turbo, SFT, Base, Demucs, and 1.7B 5Hz LM resident on a single always-on A100 with zero L4 deployments and persistent Inductor cache', () => {
    const worker = deployments.find(x => x.metadata.name === 'acestep-xl-15')!;
    expect(worker).toBeTruthy();
    expect(deployments.find(x => x.metadata.name === 'acestep-base')).toBeUndefined();
    const pod = worker.spec.template.spec;
    const env = Object.fromEntries(pod.containers[0].env.map((entry: any) => [entry.name, entry.value]));
    expect(env.DEFAULT_DIT_MODEL).toBe('acestep-v15-xl-turbo');
    expect(env.ACESTEP_CONFIG_PATH).toBe('acestep-v15-xl-turbo');
    expect(env.ACESTEP_CONFIG_PATH2).toBe('acestep-v15-xl-sft');
    expect(env.ACESTEP_CONFIG_PATH3).toBe('acestep-v15-xl-base');
    expect(env.ACESTEP_LM_MODEL_PATH).toBe('acestep-5Hz-lm-1.7B');
    expect(env.ACESTEP_VAE_CHECKPOINT).toBe('scragvae');
    expect(env.ACESTEP_INIT_DEMUCS).toBe('true');
    expect(env.ACESTEP_OFFLOAD_TO_CPU).toBe('false');
    expect(env.ACESTEP_OFFLOAD_DIT_TO_CPU).toBe('false');
    expect(env.ACESTEP_LM_OFFLOAD_TO_CPU).toBe('false');
    expect(env.ACESTEP_SAVE_MEMORY).toBe('true');
    expect(env.ACESTEP_VAE_DECODE_CHUNK_SIZE).toBe('768');
    expect(env.PYTORCH_CUDA_ALLOC_CONF).toBe('expandable_segments:True');
    expect(env.ACESTEP_COMPILE_MODEL).toBe('true');
    expect(env.TORCHINDUCTOR_FX_GRAPH_CACHE).toBe('1');
    expect(env.TORCHINDUCTOR_CACHE_DIR).toBe('/checkpoints/.cache/compile/sm_80/inductor');
    expect(env.ACESTEP_LORA_HOT_CACHE).toBe('true');
    expect(env.ACESTEP_ON_DEMAND_MODEL_LOAD).toBe('false');
    expect(env.ACESTEP_MAX_EXECUTORS).toBe('32');
    expect(env.ACESTEP_QUEUE_NAMESPACE).toBe('worker');
    expect(pod.nodeSelector['role']).toBe('generation');
    expect(pod.nodeSelector['cloud.google.com/gke-accelerator']).toBe('nvidia-tesla-a100');
    expect(pod.volumes.find((v: any) => v.name === 'checkpoints')?.persistentVolumeClaim?.claimName).toBe('genweights');
    const baseSvc = resources.find(x => x.kind === 'Service' && x.metadata.name === 'acestep-base-service')!;
    expect(baseSvc.spec.selector.app).toBe('acestep-xl-15');
    const scalers = resources.filter(x => x.kind === 'ScaledObject');
    expect(scalers.map(x => x.spec.scaleTargetRef.name)).toEqual([
      'acestep-xl-15',
      'acestep-training',
    ]);
  });
  it('retains zone-matched checkpoint storage for A100 and G4 training nodes with zero L4 disks', () => {
    const expected: Record<string, { zone: string; sc: string }> = {
      genweights: { zone: 'us-central1-f', sc: 'premium-rwo' },
      trainweights: { zone: 'us-central1-b', sc: 'hyperdisk' },
    };
    expect(resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === 'checkpoints-base')).toBeUndefined();
    for (const [name, cfg] of Object.entries(expected)) {
      const volume = resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === name)!;
      const claim = resources.find(x => x.kind === 'PersistentVolumeClaim' && x.metadata.name === name)!;
      const zone = volume.spec.nodeAffinity.required.nodeSelectorTerms[0].matchExpressions[0].values[0];
      expect(zone).toBe(cfg.zone);
      expect(volume.spec.storageClassName).toBe(cfg.sc);
      expect(volume.spec.persistentVolumeReclaimPolicy).toBe('Retain');
      expect(volume.spec.csi.volumeHandle).toContain(`/zones/${zone}/disks/`);
      expect(claim.spec.volumeName).toBe(volume.metadata.name);
    }
  });
  it('disables container privilege escalation and runs the API as non-root', () => {
    for (const { container } of containers) {
      if (container.name === 'api') expect(container.securityContext?.runAsNonRoot).toBe(true);
      expect(container.securityContext?.allowPrivilegeEscalation).toBe(false);
      expect(container.securityContext?.capabilities?.drop).toContain('ALL');
    }
  });
  it('declares API availability across two replicas and disruption protection', () => {
    for (const d of deployments.filter(x => x.metadata.name === 'api')) expect(d.spec.replicas).toBeGreaterThanOrEqual(2);
    expect(resources.some(x => x.kind === 'PodDisruptionBudget')).toBe(true);
  });
  it('isolates the worker and keeps API replication bounded', () => {
    expect(resources.some(x => x.kind === 'NetworkPolicy')).toBe(true);
    expect(deployments.find(x => x.metadata.name === 'api')?.spec.replicas).toBe(2);
    expect(deployments.find(x => x.metadata.name === 'acestep-xl-15')?.spec.replicas).toBe(1);
    expect(deployments.find(x => x.metadata.name === 'api')?.spec.template.spec.nodeSelector?.role).toBe('system');
  });
  it('loads API runtime credentials from the deployment secret', () => {
    const api = deployments.find(d => d.metadata.name === 'api')!;
    expect(api.spec.template.spec.containers[0].envFrom).toContainEqual({ secretRef: { name: 'backend-secrets' } });
  });
  it('starts the GPU worker without installing packages', () => {
    for (const d of deployments.filter(d => d.metadata.name.startsWith('acestep'))) {
      const c = d.spec.template.spec.containers[0];
      expect([...(c.command || []), ...(c.args || [])].join(' ')).not.toMatch(/pip install|git clone|apt-get/);
      expect(c.command).toContain('--no-sync');
    }
  });
  it('builds both stages with npm ci from the committed lockfile', () => {
    const dockerfile = readFileSync(new URL('../../Dockerfile', import.meta.url), 'utf8');
    expect(dockerfile.match(/RUN npm ci/g)?.length).toBe(2);
  });
});
