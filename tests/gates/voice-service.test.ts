import { beforeEach, describe, expect, it, vi } from 'vitest';
vi.mock('../../broker/valkey.js', () => ({}));
vi.mock('../../generation/client.js', () => ({ client: {} }));
import { VoiceService } from '../../voice/service.js';
import { audio, creator, seedArtifacts, sha, voiceFixture } from '../unit/voice-fixture.js';

let f: ReturnType<typeof voiceFixture>;
let service: VoiceService;

beforeEach(() => {
  f = voiceFixture();
  service = new VoiceService(f.deps as any);
});

describe('voice artifact and inventory gates', () => {
  it('verified HSVC-48k direct presigned R2 uploads become ready across all runtime models with SHA-256 provenance', async () => {
    const voice = (await service.cloneVoiceFromAudio(audio)).voice;
    const started = await service.startTraining(voice.id, creator);
    const weights = Buffer.from('real-hsvc-fp16-weights');
    const indexBytes = Buffer.from('real-hsvc-faiss-index');
    const manifest = Buffer.from(JSON.stringify({ model: 'hsvc-48k', epochs: 50 }));

    await seedArtifacts(service, f, started.jobId, [
      { file: 'model.pth', data: weights },
      { file: 'model.index', data: indexBytes },
      { file: 'manifest.json', data: manifest },
    ]);
    await expect(
      service.completeTrainingJob(started.jobId, {
        status: 'ready',
        artifact_digest: '0'.repeat(64),
        files: { 'model.pth': { sha256: sha(weights), bytes: weights.byteLength } },
      }),
    ).rejects.toThrow(/digest mismatch/i);

    f.deps.headObject.mockClear();
    await service.completeTrainingJob(started.jobId, {
      status: 'ready',
      artifact_digest: sha(weights),
      files: {
        'model.pth': { sha256: sha(weights), bytes: weights.byteLength },
        'model.index': { sha256: sha(indexBytes), bytes: indexBytes.byteLength },
        'manifest.json': { sha256: sha(manifest), bytes: manifest.byteLength },
      },
      metrics: { epochs: 50, steps: 150, median_f0_hz: 224.0 },
    });

    expect(f.rows.get(voice.id).status).toBe('saved');
    const updated = await service.getVoice(voice.id);
    expect(updated?.instant_ready).toBe(true);
    expect(updated?.trained_ready).toBe(true);
    expect(updated?.availability.hsvc.status).toBe('ready');
    const resolved = await service.resolveVoice(voice.id, 'acestep-v15-xl-turbo', 'trained', 0.7, creator);
    expect(resolved.artifactUrl).toMatch(/model\.pth$/);
    expect(resolved.indexUrl).toMatch(/model\.index$/);
    expect(resolved.artifactDigest).toBe(sha(weights));
    expect(resolved.provenance).toHaveProperty('settings_digest');
    expect(f.deps.presignPut.mock.calls.filter((c: any[]) => c[0]?.bucket === 'loras')).toHaveLength(3);
    expect(f.deps.headObject.mock.calls.filter((c: any[]) => c[0] === 'loras')).toHaveLength(3);
  });

  it('explicit inventory repair consolidates identical bytes while preserving old IDs and owner boundaries', async () => {
    const a = (await service.cloneVoiceFromAudio(audio)).voice;
    f.rows.set('old', { ...f.rows.get(a.id), id: 'old', hash: null, training_group: 'old-group' });
    f.rows.set('other', {
      ...f.rows.get(a.id),
      id: 'other',
      hash: null,
      training_group: 'other-group',
      creator: `0x${'b'.repeat(40)}`,
    });
    const result = await service.reconcileInventory();
    expect(result.errors).toEqual([]);
    expect(f.rows.get('old').canonical_id).toBe(a.id);
    expect(f.rows.get('other').canonical_id).toBeUndefined();
    expect((await service.getVoice('old'))?.canonical_id).toBe(a.id);
  });

  it('worker ready without named vocals fails durably without persisting a source mix', async () => {
    const r = await service.cloneVoiceFromSong({ songId: 'song', creator });
    f.deps.worker.queryResult.mockResolvedValue({
      results: {
        [r.voice.task_id!]: { task_id: r.voice.task_id!, status: 'ready', audio_urls: ['https://r2.test/mix.wav'] },
      },
    } as any);
    await service.reconcile();
    expect(f.rows.get(r.voice.id).status).toBe('error');
    expect(f.deps.read).not.toHaveBeenCalled();
    expect(f.deps.upload).not.toHaveBeenCalled();
  });
});
