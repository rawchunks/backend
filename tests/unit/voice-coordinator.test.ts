import { beforeEach, describe, expect, it, vi } from 'vitest';
vi.mock('../../broker/valkey.js', () => ({}));
vi.mock('../../generation/client.js', () => ({ client: {} }));
import { VOICE_MODEL, VoiceService } from '../../voice/service.js';
import { audio, creator, seedArtifacts, sha, voiceFixture } from './voice-fixture.js';

let f: ReturnType<typeof voiceFixture>;
let service: VoiceService;

beforeEach(() => {
  f = voiceFixture();
  service = new VoiceService(f.deps as any);
});

describe('durable voice coordinator (HSVC-48k + Duality Kara2)', () => {
  it('returns a saved instant voice immediately without launching paid GPU training', async () => {
    const result = await service.cloneVoiceFromAudio(audio);
    expect(result.voice.status).toBe('saved');
    expect(result.voice.instant_ready).toBe(true);
    expect(result.voice.trained_ready).toBe(false);
    expect(result.voice.hash).toBe(sha(audio.audioBuffer));
    expect(result.voice.availability.hsvc.status).toBe('unavailable');
    expect(result.voice.availability.hsvc.model).toBe(VOICE_MODEL);
    expect(f.deps.launcher.launchTrainingJob).not.toHaveBeenCalled();
    expect((await service.resolveVoice(result.voice.id, 'acestep-v15-xl-turbo', 'instant', 0.5, creator)).sampleUrl).toContain('https://r2.test/');
  });

  it('concurrent duplicate upload resolves one canonical sample for the same owner', async () => {
    const result = await Promise.all(Array.from({ length: 30 }, () => service.cloneVoiceFromAudio(audio)));
    expect(new Set(result.map((r) => r.voice.id)).size).toBe(1);
    expect(f.rows.size).toBe(1);
  });

  it('identical bytes from different owners preserve separate tenant-scoped training input groups (S2)', async () => {
    const a = await service.cloneVoiceFromAudio(audio);
    const b = await service.cloneVoiceFromAudio({ ...audio, creator: `0x${'b'.repeat(40)}` });
    expect(a.voice.id).not.toBe(b.voice.id);
    expect(a.voice.creator).not.toBe(b.voice.creator);
    expect(a.voice.training_group).not.toBe(b.voice.training_group);
  });

  it('song save commits an extracting receipt and separates lead vocals via clean-room MSST 6stem', async () => {
    const r = await service.cloneVoiceFromSong({ songId: 'song', creator });
    expect(r.voice.status).toBe('extracting');
    expect(r.voice.sample_url).toBeNull();
    expect(r.voice.task_id).toBeTruthy();
    expect(f.deps.worker.separate).not.toHaveBeenCalled();
    await service.reconcile();
    expect(f.deps.worker.separate).toHaveBeenCalledWith(
      expect.objectContaining({ model: '6stem', stem_type: 'lead' }),
      expect.objectContaining({ idempotencyKey: r.voice.task_id }),
    );
    expect(f.rows.get(r.voice.id).status).toBe('extracting');
    expect(f.rows.get(r.voice.id).metadata.separator).toBe('msst-mimo-6stem');
  });

  it('persists isolated lead vocal as saved instant voice without auto-charging GPU training', async () => {
    const r = await service.cloneVoiceFromSong({ songId: 'song', creator });
    f.deps.worker.queryResult.mockImplementation(async () => ({
      results: {
        [r.voice.task_id!]: { task_id: r.voice.task_id!, status: 'ready', stems: { lead: '/api/audio?path=lead.wav' } },
      },
    }));
    await service.reconcile();
    expect(f.rows.get(r.voice.id).sample_url).toContain('https://r2.test/');
    expect(f.rows.get(r.voice.id).status).toBe('saved');
    expect(f.adapters.size).toBe(0);
    expect(f.deps.launcher.launchTrainingJob).not.toHaveBeenCalled();
  });

  it('launches Cloud Run HSVC-48k training on startTraining and tracks live epoch progress + completion without clobbering voices.status', async () => {
    const r = await service.cloneVoiceFromAudio(audio);
    const started = await service.startTraining(r.voice.id, creator);
    expect(started.voice.status).toBe('saved');
    expect(started.voice.instant_ready).toBe(true);
    expect(started.voice.availability.hsvc.status).toBe('queued');
    expect(started.executionName).toContain('/jobs/voice-train/executions/');
    expect(f.deps.launcher.launchTrainingJob).toHaveBeenCalledTimes(1);

    await expect(service.resolveVoice(r.voice.id, 'acestep-v15-xl-turbo', 'trained', 0.7, creator)).rejects.toThrow(/not ready/i);

    await service.recordTrainingProgress(started.jobId, { stage: 'training', epoch: 24, total_epochs: 50, step: 72, total_steps: 150 });
    const mid = await service.getVoice(r.voice.id);
    expect(mid?.status).toBe('saved');
    expect(mid?.instant_ready).toBe(true);
    expect(mid?.availability.hsvc.status).toBe('training');
    expect(mid?.availability.hsvc.progress_epoch).toBe(24);
    expect(mid?.availability.hsvc.total_epochs).toBe(50);

    const pth = Buffer.from('hsvc-model-weights-fp16');
    const idx = Buffer.from('hsvc-faiss-index');
    await seedArtifacts(service, f, started.jobId, [
      { file: 'model.pth', data: pth },
      { file: 'model.index', data: idx },
    ]);
    await service.completeTrainingJob(started.jobId, {
      status: 'ready',
      artifact_digest: sha(pth),
      files: {
        'model.pth': { sha256: sha(pth), bytes: pth.byteLength },
        'model.index': { sha256: sha(idx), bytes: idx.byteLength },
      },
      metrics: { median_f0_hz: 221.92, epochs: 50, steps: 150 },
    });

    expect(f.deps.settlePayment).toHaveBeenCalledWith(started.jobId, true);
    const readyVoice = await service.getVoice(r.voice.id);
    expect(readyVoice?.status).toBe('saved');
    expect(readyVoice?.instant_ready).toBe(true);
    expect(readyVoice?.trained_ready).toBe(true);
    expect(readyVoice?.availability.hsvc.status).toBe('ready');
    // Works decoupled across BOTH xl-turbo and xl-sft!
    const turboResolved = await service.resolveVoice(r.voice.id, 'acestep-v15-xl-turbo', 'trained', 0.75, creator);
    expect(turboResolved.mode).toBe('trained');
    expect(turboResolved.adapterModel).toBe('hsvc-48k');
    expect(turboResolved.artifactUrl).toContain('model.pth');
    expect(turboResolved.indexUrl).toContain('model.index');
    expect(turboResolved.medianF0Hz).toBeCloseTo(221.92);
  });

  it('refunds payment, formats raw errors cleanly, and preserves instant voice when training reports failed or times out', async () => {
    const r = await service.cloneVoiceFromAudio(audio);
    const started = await service.startTraining(r.voice.id, creator);
    await service.completeTrainingJob(started.jobId, { status: 'failed', error: 'CUDA OOM' });
    expect(f.deps.settlePayment).toHaveBeenCalledWith(started.jobId, false, {
      reason: 'Voice refinement ran out of processing capacity. Your credits were refunded — please try again.',
    });
    const after = await service.getVoice(r.voice.id);
    expect(after?.status).toBe('saved');
    expect(after?.instant_ready).toBe(true);
    expect(after?.availability.hsvc.status).toBe('error');
    expect(after?.availability.hsvc.error).toBe(
      'Voice refinement ran out of processing capacity. Your credits were refunded — please try again.',
    );
    expect(after?.availability.hsvc.error).not.toMatch(/CUDA|OOM/i);

    // Timeout sweep in reconcile() also refunds stalled executions without mutating voices.status
    const retry = await service.startTraining(r.voice.id, creator);
    const adapter = f.adapters.get(retry.adapterId);
    adapter.updated_at = new Date(Date.now() - 20 * 60_000);
    await service.reconcile();
    expect(f.deps.settlePayment).toHaveBeenCalledWith(retry.jobId, false, {
      reason: 'Voice refinement timed out. Your credits were refunded — please try again.',
    });
    expect(f.adapters.get(retry.adapterId).status).toBe('error');
    expect(f.rows.get(r.voice.id).status).toBe('saved');
  });

  it('aliases resolve canonical data but cannot bridge owners', async () => {
    const r = await service.cloneVoiceFromAudio(audio);
    f.rows.set('old', { ...f.rows.get(r.voice.id), id: 'old', canonical_id: r.voice.id });
    expect((await service.resolveVoice('old', 'acestep-v15-xl-turbo', 'instant', 0.5, creator)).canonicalId).toBe(r.voice.id);
    await expect(service.resolveVoice('old', 'acestep-v15-xl-turbo', 'instant', 0.5, `0x${'b'.repeat(40)}`)).rejects.toThrow(/own/i);
  });

  it('repeated song Save and response retries preserve one oldest extraction receipt', async () => {
    const result = await Promise.all(Array.from({ length: 10 }, () => service.cloneVoiceFromSong({ songId: 'song', creator })));
    expect(new Set(result.map((r) => r.voice.id)).size).toBe(1);
    expect(f.rows.size).toBe(1);
  });

  it('saves exact committed lyrics and musical metadata before extraction', async () => {
    f.deps.songMetadata = async () => ({
      lyrics: '[Verse 1]\nWords\n[Chorus]\nMore',
      raw_lyrics: '[Verse 1]\nWords\n[Chorus]\nMore',
      bpm: 122,
      keyscale: 'C major',
      language: 'en',
      source_take_id: 'take-exact',
    });
    service = new VoiceService(f.deps as any);
    const r = await service.cloneVoiceFromSong({ songId: 'song', creator });
    expect(r.voice.metadata).toMatchObject({
      lyrics: '[Verse 1]\nWords\n[Chorus]\nMore',
      source_take_id: 'take-exact',
      bpm: 122,
      keyscale: 'C major',
      language: 'en',
    });
  });
});
