import { vi } from 'vitest';
import { createHash } from 'node:crypto';
export const creator = `0x${'a'.repeat(40)}`;
export function makeAudibleWav(durationSec = 2.5, sampleRate = 8000, amplitude = 0.25): Buffer {
  const frames = Math.round(durationSec * sampleRate);
  const dataBytes = frames * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);
  const scale = Math.round(32767 * amplitude);
  for (let i = 0; i < frames; i++) {
    buf.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 220 * i) / sampleRate) * scale), 44 + i * 2);
  }
  return buf;
}
export const audio = { audioBuffer: makeAudibleWav(2.5), fileName: 'voice.wav', mimeType: 'audio/wav', creator, origin: 'self' as const, verificationId: 'ver-fixture' };
export const songUrl = 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/generated/fixture/1.wav';
export const sha = (bytes: Buffer | string) => createHash('sha256').update(bytes).digest('hex');
export function voiceFixture() {
  const rows = new Map<string, any>();
  const adapters = new Map<string, any>();
  const r2Objects = new Map<string, { key: string; size: number; lastModified: string; etag?: string }>();
  const deps = {
    store: {
      getVoiceById: vi.fn(async (id: string) => rows.get(id) ?? null),
      getCanonicalVoice: vi.fn(async (id: string) => {
        const v = rows.get(id);
        return v?.canonical_id ? rows.get(v.canonical_id) : v ?? null;
      }),
      listVoicesByCreator: vi.fn(async (owner: string) =>
        [...rows.values()].filter((v) => !owner || v.creator.toLowerCase() === owner.toLowerCase()),
      ),
      listVoicesByTrainingGroup: vi.fn(async (group: string) =>
        [...rows.values()].filter((v) => v.training_group === group),
      ),
      listPendingVoices: vi.fn(async (_limit?: number, statuses?: string[]) =>
        [...rows.values()].filter((v) =>
          statuses ? statuses.includes(v.status) : !v.canonical_id && !['ready', 'error'].includes(v.status),
        ),
      ),
      listVoiceInventory: vi.fn(async () => [...rows.values()]),
      findVoiceBySource: vi.fn(
        async (owner: string, songId: string, url: string) =>
          [...rows.values()].find(
            (v) => v.creator === owner && v.source_song_id === songId && v.metadata.source_url === url,
          ) ?? null,
      ),
      createVoiceFromSource: vi.fn(async (v: any) => {
        const old = [...rows.values()].find(
          (r) => r.creator === v.creator && r.source_song_id === v.source_song_id && r.metadata.source_url === v.metadata.source_url,
        );
        if (old) return old;
        rows.set(v.id, v);
        return v;
      }),
      findVoiceByHash: vi.fn(
        async (owner: string, hashValue: string) =>
          [...rows.values()].find((v) => v.creator === owner && v.hash === hashValue && !v.canonical_id) ?? null,
      ),
      createVoice: vi.fn(async (v: any) => {
        rows.set(v.id, v);
        return v;
      }),
      createVoiceDeduplicated: vi.fn(async (v: any) => {
        const old = v.canonical_id
          ? rows.get(v.id)
          : [...rows.values()].find((r) => r.creator === v.creator && r.hash === v.hash && !r.canonical_id);
        if (old) return old;
        rows.set(v.id, v);
        return v;
      }),
      updateVoice: vi.fn(async (id: string, patch: any) => {
        const v = { ...rows.get(id), ...patch };
        rows.set(id, v);
        return v;
      }),
      consolidateVoiceSample: vi.fn(async (id: string, patch: any) => {
        const current = rows.get(id);
        const existing = [...rows.values()].find(
          (r) => r.id !== id && r.creator === current.creator && r.hash === patch.hash && !r.canonical_id,
        );
        const v = {
          ...current,
          ...patch,
          status: 'saved',
          ...(existing ? { canonical_id: existing.id, training_group: existing.training_group } : {}),
        };
        rows.set(id, v);
        return existing ?? v;
      }),
      listAdaptersByGroup: vi.fn(async (group: string) =>
        [...adapters.values()].filter((a) => a.training_group === group),
      ),
      getVoiceAdapterById: vi.fn(async (id: string) => adapters.get(id) ?? null),
      getVoiceAdapterByTaskId: vi.fn(
        async (taskId: string) => [...adapters.values()].find((a) => a.task_id === taskId) ?? null,
      ),
      createVoiceAdapter: vi.fn(async (a: any) => {
        if (!adapters.has(a.id)) adapters.set(a.id, { ...a, created_at: new Date(), updated_at: new Date() });
        return adapters.get(a.id);
      }),
      updateVoiceAdapter: vi.fn(async (id: string, patch: any) => {
        const a = { ...adapters.get(id), ...patch, updated_at: new Date() };
        adapters.set(id, a);
        return a;
      }),
    },
    worker: {
      separate: vi.fn(async (_: any, o: any) => ({
        task_id: o?.idempotencyKey ?? 'sep-1',
        status: 'pending',
        stems: {},
      })),
      queryResult: vi.fn(async () => ({ results: {} })),
      voiceClean: vi.fn(async () => ({
        task_id: 'clean-1',
        status: 'ready',
        audio_url: 'https://r2.test/clean15.wav',
        metas: { duration_sec: 15, median_f0_hz: 221.9 },
      })),
    },
    launcher: {
      launchTrainingJob: vi.fn(async (input: any) => ({
        executionName: `projects/test-proj/locations/us-central1/jobs/voice-train/executions/exec-${input.jobId.slice(0, 8)}`,
        callbackBaseUrl: `https://api.test/api/voices/internal/train/${input.jobId}`,
        expiresAt: Date.now() + 900_000,
      })),
    },
    upload: vi.fn(async (_: any, key: string) => `https://r2.test/${key}`),
    headObject: vi.fn(async (bucket: string, key: string) => r2Objects.get(`${bucket}:${key}`) ?? null),
    presignPut: vi.fn(async (params: { bucket: string; key: string; contentType: string; contentLength: number; sha256Hex: string; expiresInSec?: number }) => {
      const b64 = Buffer.from(params.sha256Hex, 'hex').toString('base64');
      return {
        url: `https://r2-presign.test/${params.bucket}/${params.key}?X-Amz-Signature=test`,
        key: params.key,
        publicUrl: `https://r2.test/${params.bucket}/${params.key}`,
        headers: {
          'Content-Type': params.contentType,
          'Content-Length': String(params.contentLength),
          'x-amz-checksum-sha256': b64,
        },
        expiresIn: params.expiresInSec ?? 600,
      };
    }),
    read: vi.fn(async () => ({ buffer: audio.audioBuffer, contentType: 'audio/wav' })),
    remove: vi.fn(async () => true),
    getSong: vi.fn(async () => ({
      id: 'song',
      title: 'Song',
      url: songUrl,
      creator,
      origin: 'generated',
      is_remix: false,
      source: null,
    })),
    listTakes: vi.fn(async () => [
      {
        id: 'take-1',
        song_id: 'song',
        task: 'text2music',
        model: 'acestep-v15-xl-turbo',
        url: songUrl,
        is_active: true,
        provenance: { taskId: 'gen-1', parameters: { submitted: { instrumental: false } } },
      },
    ]),
    getActiveRevocation: vi.fn(async () => null),
    lock: vi.fn(async (_: string, run: any) => run(Object.assign(async () => {}, { save: async () => {} }))),
    publish: vi.fn(async () => {}),
    settlePayment: vi.fn(async () => null),
    songMetadata: async () => ({}),
  };
  return { rows, adapters, r2Objects, deps };
}

export async function seedArtifacts(
  service: { createTrainingUploadUrls: (jobId: string, files: any[]) => Promise<{ uploads: Record<string, any> }> },
  f: ReturnType<typeof voiceFixture>,
  jobId: string,
  files: Array<{ file: 'model.pth' | 'model.index' | 'manifest.json'; data: Buffer }>,
) {
  const specs = files.map(({ file, data }) => ({
    file,
    sha256: sha(data),
    bytes: data.byteLength,
    content_type: file.endsWith('.json') ? 'application/json' : 'application/octet-stream',
  }));
  const granted = await service.createTrainingUploadUrls(jobId, specs);
  for (const { file, data } of files) {
    const grant = granted.uploads[file];
    f.r2Objects.set(`loras:${grant.key}`, {
      key: grant.key,
      size: data.byteLength,
      lastModified: new Date().toISOString(),
    });
  }
  return granted;
}
