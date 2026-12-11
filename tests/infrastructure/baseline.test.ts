import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { parse } from 'yaml';
import { resources, deployments } from './manifests';

describe('Kubernetes manifest reference and resource baseline', () => {
  it('parses all manifests as structured YAML resources', () => {
    expect(resources.length).toBeGreaterThan(0);
    const clusterScoped = new Set(['PersistentVolume', 'StorageClass', 'Namespace']);
    for (const resource of resources) {
      expect(resource.apiVersion).toBeTruthy();
      expect(resource.metadata.name).toBeTruthy();
      if (clusterScoped.has(resource.kind)) expect(resource.metadata.namespace).toBeUndefined();
      else expect(resource.metadata.namespace).toBe(resource.sourceFile === 'video.yaml' ? 'video' : 'rawchunks');
    }
  });
  it.each(deployments.map(d => [d.sourceFile, d]))('%s selector matches its own pod labels', (_, d) => {
    expect(d.spec.template.metadata.labels).toMatchObject(d.spec.selector.matchLabels);
  });
  it('every PVC volume references a declared claim and every mount has a volume', () => {
    const pvcs = resources.filter(x => x.kind === 'PersistentVolumeClaim').map(x => x.metadata.name);
    for (const deployment of deployments) {
      const volumes = deployment.spec.template.spec.volumes || [];
      for (const volume of volumes) if (volume.persistentVolumeClaim) expect(pvcs).toContain(volume.persistentVolumeClaim.claimName);
      for (const container of deployment.spec.template.spec.containers) for (const mount of container.volumeMounts || []) expect(volumes.map((v: any) => v.name)).toContain(mount.name);
    }
  });
  it('removes stale GKE acestep-xl-15.yaml and pins GPU inference baseline on Cloud Run RTX PRO 6000', () => {
    expect(existsSync(fileURLToPath(new URL('../../k8s/acestep-xl-15.yaml', import.meta.url)))).toBe(false);
    expect(deployments.filter(d => d.metadata.name.startsWith('acestep'))).toHaveLength(0);
    const crGpu = parse(readFileSync(new URL('../../deploy/gpu.yaml', import.meta.url), 'utf8'));
    const podSpec = crGpu.spec.template.spec;
    expect(podSpec.nodeSelector['run.googleapis.com/accelerator']).toBe('nvidia-rtx-pro-6000');
    expect(podSpec.containers[0].resources.limits['nvidia.com/gpu']).toBe('1');
  });
  it('ingress targets a declared service port and certificate with matching domain', () => {
    const ingress = resources.find(x => x.kind === 'Ingress')!;
    const backend = ingress.spec.rules[0].http.paths[0].backend.service;
    expect(resources.filter(x => x.kind === 'Service').some(x => x.metadata.name === backend.name && x.spec.ports.some((p: any) => p.port === backend.port.number))).toBe(true);
    const cert = resources.find(x => x.kind === 'ManagedCertificate' && x.metadata.name === ingress.metadata.annotations['networking.gke.io/managed-certificates']);
    expect(cert?.spec.domains).toContain(ingress.spec.rules[0].host);
  });
  it('configured Cloud Run primary and language models match ACE-Step XL 1.5 baseline', () => {
    const crGpu = parse(readFileSync(new URL('../../deploy/gpu.yaml', import.meta.url), 'utf8'));
    const envMap = new Map(crGpu.spec.template.spec.containers[0].env.map((x: any) => [x.name, x.value]));
    expect(envMap.get('ACESTEP_CONFIG_PATH')).toBe('acestep-v15-xl-turbo');
    expect(envMap.get('ACESTEP_LM_MODEL_PATH')).toBe(envMap.get('DEFAULT_LM_MODEL'));
    expect(String(envMap.get('DEFAULT_LM_MODEL')).startsWith('acestep-5Hz-lm-')).toBe(true);
  });
});
