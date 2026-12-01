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
  it('configures GKE training worker on RTX Pro 6000 with persistent Inductor cache and zero dead GKE inference deployments', () => {
    expect(deployments.find(x => x.metadata.name === 'acestep-xl-15')).toBeUndefined();
    expect(deployments.find(x => x.metadata.name === 'acestep-base')).toBeUndefined();
    const training = deployments.find(x => x.metadata.name === 'acestep-training')!;
    expect(training).toBeTruthy();
    const pod = training.spec.template.spec;
    const env = Object.fromEntries(pod.containers[0].env.map((entry: any) => [entry.name, entry.value]));
    expect(env.ACESTEP_ROLE).toBe('training');
    expect(env.ACESTEP_NO_INIT).toBe('true');
    expect(env.HF_ENABLE_PARALLEL_LOADING).toBe('true');
    expect(env.DEFAULT_DIT_MODEL).toBe('acestep-v15-xl-sft');
    expect(env.ACESTEP_CONFIG_PATH).toBe('acestep-v15-xl-sft');
    expect(env.DEFAULT_LM_MODEL).toBe('acestep-5Hz-lm-4B');
    expect(env.ACESTEP_LM_MODEL_PATH).toBe('acestep-5Hz-lm-4B');
    expect(env.ACESTEP_OFFLOAD_TO_CPU).toBe('false');
    expect(env.ACESTEP_OFFLOAD_DIT_TO_CPU).toBe('false');
    expect(env.ACESTEP_LM_OFFLOAD_TO_CPU).toBe('false');
    expect(env.ACESTEP_ON_DEMAND_MODEL_LOAD).toBe('false');
    expect(env.TORCHINDUCTOR_FX_GRAPH_CACHE).toBe('1');
    expect(env.TORCHINDUCTOR_CACHE_DIR).toBe('/checkpoints/.cache/compile/sm_120/inductor');
    expect(env.ACESTEP_QUEUE_NAMESPACE).toBe('training');
    expect(pod.nodeSelector['role']).toBe('training');
    expect(pod.nodeSelector['cloud.google.com/gke-accelerator']).toBe('nvidia-rtx-pro-6000');
    expect(pod.volumes.find((v: any) => v.name === 'checkpoints')?.persistentVolumeClaim?.claimName).toBe('trainweights');
    const trainingSvc = resources.find(x => x.kind === 'Service' && x.metadata.name === 'acestep-training')!;
    expect(trainingSvc.spec.selector.app).toBe('acestep-training');
    expect(resources.find(x => x.kind === 'Service' && x.metadata.name === 'acestep-base-service')).toBeUndefined();
    const scalers = resources.filter(x => x.kind === 'ScaledObject');
    expect(scalers.map(x => x.spec.scaleTargetRef.name)).toEqual(['acestep-training']);
  });
  it('retains zone-matched hyperdisk storage for G4 training nodes with zero dead generation/L4 disks', () => {
    expect(resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === 'checkpoints-base')).toBeUndefined();
    expect(resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === 'genweights')).toBeUndefined();
    expect(resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === 'weights')).toBeUndefined();
    const volume = resources.find(x => x.kind === 'PersistentVolume' && x.metadata.name === 'trainweights')!;
    const claim = resources.find(x => x.kind === 'PersistentVolumeClaim' && x.metadata.name === 'trainweights')!;
    const zone = volume.spec.nodeAffinity.required.nodeSelectorTerms[0].matchExpressions[0].values[0];
    expect(zone).toBe('us-central1-b');
    expect(volume.spec.storageClassName).toBe('hyperdisk');
    expect(volume.spec.persistentVolumeReclaimPolicy).toBe('Retain');
    expect(volume.spec.csi.volumeHandle).toContain(`/zones/${zone}/disks/`);
    expect(claim.spec.volumeName).toBe(volume.metadata.name);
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
    expect(deployments.find(x => x.metadata.name === 'acestep-training')?.spec.replicas).toBe(0);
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
