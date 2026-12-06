import { readFileSync } from 'node:fs';
import { neon } from '@neondatabase/serverless';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { fetchJobResult, isChecksConfigured, resetProviderCache, resolveContainer, submitAudio } from '../../checks/provider.js';

const enabled = process.env.RAWCHUNKS_LIVE === '1';
const API_BASE = process.env.RAWCHUNKS_API_URL || 'https://api.rawchunks.space';

function createSilentWav(durationSec = 12, sampleRate = 16000): Buffer {
  const numChannels = 1;
  const bitsPerSample = 16;
  const numSamples = durationSec * sampleRate;
  const dataSize = numSamples * numChannels * (bitsPerSample / 8);
  const buffer = Buffer.alloc(44 + dataSize);
  buffer.write('RIFF', 0);
  buffer.writeUInt32LE(36 + dataSize, 4);
  buffer.write('WAVE', 8);
  buffer.write('fmt ', 12);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(numChannels, 22);
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(sampleRate * numChannels * (bitsPerSample / 8), 28);
  buffer.writeUInt16LE(numChannels * (bitsPerSample / 8), 32);
  buffer.writeUInt16LE(bitsPerSample, 34);
  buffer.write('data', 36);
  buffer.writeUInt32LE(dataSize, 40);
  // Subtle synthetic sine wave so ACRCloud decodes valid non-empty audio cleanly
  for (let i = 0; i < numSamples; i++) {
    const sample = Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 4000);
    buffer.writeInt16LE(sample, 44 + i * 2);
  }
  return buffer;
}

describe.skipIf(!enabled)('live originality checks verification against production API, Neon, and ACRCloud', () => {
  beforeAll(async () => {
    const actual = await vi.importActual<typeof import('dotenv')>('dotenv');
    Object.assign(process.env, actual.parse(readFileSync(new URL('../../.env', import.meta.url))));
    resetProviderCache();
  });

  it('serves live /health and /api/options with checks enabled and live pricing/thresholds', async () => {
    const health = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(10_000) });
    expect(health.status).toBe(200);
    expect(((await health.json()) as any).status).toBe('healthy');

    const options = await fetch(`${API_BASE}/api/options`, { signal: AbortSignal.timeout(15_000) });
    expect(options.status).toBe(200);
    const body = (await options.json()) as any;
    expect(body.checks).toEqual({
      enabled: true,
      scopes: [
        {
          id: 'audio',
          label: 'AUDIO & MELODY',
          credits: 3,
          atomics: '30000',
          description: 'Scan recordings, pitch/tempo derivatives, and melodic covers.',
        },
      ],
      thresholds: { caution: 50, match: 80 },
    });
  }, 20_000);

  it('rejects unauthenticated check reads/starts and forged webhooks with 401', async () => {
    const getRes = await fetch(`${API_BASE}/api/checks/nonexistent-song-id`, { signal: AbortSignal.timeout(10_000) });
    expect(getRes.status).toBe(401);

    const postRes = await fetch(`${API_BASE}/api/checks`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ songId: 'nonexistent-song-id' }),
      signal: AbortSignal.timeout(10_000),
    });
    expect(postRes.status).toBe(401);

    const webhookRes = await fetch(`${API_BASE}/api/checks/webhook`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-acr-signature': 'forged-signature' },
      body: JSON.stringify({ file_id: 'fake-job', state: -1 }),
      signal: AbortSignal.timeout(10_000),
    });
    expect(webhookRes.status).toBe(401);
  }, 20_000);

  it('verifies checks table, constraints, and active dedup index exist in live Neon Postgres', async () => {
    const sql = neon(process.env.SONG_DATABASE_URL!, { fetchOptions: { signal: AbortSignal.timeout(10_000) } });
    const cols = await sql`
      SELECT column_name
      FROM information_schema.columns
      WHERE table_schema = 'public' AND table_name = 'checks'
      ORDER BY column_name
    `;
    expect(cols.map((r: any) => r.column_name)).toEqual([
      'audio_hash',
      'audio_url',
      'completed_at',
      'created_at',
      'creator',
      'duration_ms',
      'error',
      'id',
      'matches',
      'provider_job_id',
      'risk',
      'scope',
      'score',
      'song_id',
      'status',
    ]);

    const indexes = await sql`
      SELECT indexname
      FROM pg_indexes
      WHERE schemaname = 'public' AND tablename = 'checks'
      ORDER BY indexname
    `;
    const names = indexes.map((r: any) => r.indexname);
    expect(names).toEqual(
      expect.arrayContaining([
        'checks_song_created_idx',
        'checks_song_hash_scope_active_idx',
        'checks_provider_job_idx',
      ]),
    );
  }, 15_000);

  it('resolves the live ACRCloud checks container and completes a live scan cleanly', async () => {
    expect(isChecksConfigured()).toBe(true);
    const container = await resolveContainer();
    expect(container.id).toBeGreaterThan(0);
    expect(['eu-west-1', 'us-west-2', 'ap-southeast-1']).toContain(container.region);

    // Upload a compact synthetic sine WAV directly (skipping local ffmpeg when absent on dev host)
    const wav = createSilentWav(12, 16000);
    const checkId = `chk-live-probe-${Date.now()}`;
    const submission = await submitAudio(wav, 'audio/wav', checkId, {
      transcode: async (buf) => buf,
    });
    expect(submission.providerJobId).toBeTruthy();

    let scan = await fetchJobResult(submission.providerJobId);
    const deadline = Date.now() + 90_000;
    while (scan.state === 0 && Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 4_000));
      scan = await fetchJobResult(submission.providerJobId);
    }

    // Clean up probe file from ACRCloud container
    const pat = process.env.ACRCLOUD_PAT!.trim();
    await fetch(
      `https://api-${container.region}.acrcloud.com/api/fs-containers/${container.id}/files/${encodeURIComponent(submission.providerJobId)}`,
      { method: 'DELETE', headers: { Authorization: `Bearer ${pat}` } },
    ).catch(() => {});

    expect(scan.state).toBe(-1);
    expect(scan.risk).toBe('clear');
    expect(scan.matches).toEqual([]);
  }, 120_000);
});
