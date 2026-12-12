import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import Fastify, { type FastifyInstance } from 'fastify';
import multipart from '@fastify/multipart';
import { createHash } from 'node:crypto';
import { RequestError } from '../../databases/error.js';

const guard = vi.hoisted(() => ({
  readUser: vi.fn(),
  readSong: vi.fn(),
  checkUserOrPair: vi.fn(),
}));
const provider = vi.hoisted(() => ({ upload: vi.fn(), create: vi.fn() }));
vi.mock('../../databases/guard.js', async (original) => ({
  ...(await original<any>()),
  readUser: guard.readUser,
  readSong: guard.readSong,
  checkUserOrPair: guard.checkUserOrPair,
}));
vi.mock('../../storage/r2.js', () => ({ uploadToR2: provider.upload, persistAudioToR2: vi.fn() }));
vi.mock('../../databases/voices.js', () => ({
  createVoiceDeduplicated: provider.create,
  getVoiceById: vi.fn(),
  findVoiceByHash: vi.fn(async () => null),
  listAdaptersByGroup: vi.fn(async () => []),
  listVoicesByCreator: vi.fn(),
  updateVoice: vi.fn(),
}));
vi.mock('../../broker/valkey.js', () => ({
  withJobLock: async (_: string, run: any) => run(async () => {}),
  publishVoice: async () => {},
  subscribeVoice: async () => async () => {},
}));
vi.mock('../../databases/songs.js', () => ({ getSongById: vi.fn() }));
vi.mock('../../generation/client.js', () => ({ client: { releaseTask: vi.fn(), queryResult: vi.fn() } }));

import { voiceRouter as voiceRoutes } from '../../voice/router.js';
import { validateVoiceFormat } from '../../voice/format.js';

function syntheticMp3(tag: number): Buffer {
  // Valid ID3v2.3 header + MPEG1 Layer 3 frame sync (0xFF 0xFB)
  const body = Buffer.alloc(2048, tag & 0xff);
  body[0] = 0xff;
  body[1] = 0xfb;
  body[2] = 0x90;
  body[3] = 0x00;
  return Buffer.concat([Buffer.from([0x49, 0x44, 0x33, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]), body]);
}

const samples = Array.from({ length: 4 }, (_, i) => ({
  file: `sample-${i + 1}.mp3`,
  bytes: syntheticMp3(i + 1),
}));
const digest = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');
const creator = `0x${'aB'.repeat(20)}`;
let app: FastifyInstance;

beforeEach(async () => {
  guard.readUser.mockReset().mockReturnValue(creator.toLowerCase());
  guard.readSong.mockReset().mockResolvedValue({ userAddress: creator.toLowerCase(), song: { id: 'song-1', creator: creator.toLowerCase() } });
  guard.checkUserOrPair.mockReset().mockResolvedValue(undefined);
  provider.upload.mockReset().mockImplementation(async (_bucket, key) => `https://versions.invalid/${key}`);
  provider.create.mockReset().mockImplementation(async (row) => row);
  app = Fastify({ logger: false });
  await app.register(multipart, { limits: { fileSize: 50 * 1024 * 1024 } });
  await app.register(voiceRoutes, { prefix: '/api/voices' });
  await app.ready();
});

afterEach(async () => {
  await app.close();
});

function upload(sample: (typeof samples)[number], fieldsAfterFile = false) {
  const boundary = `sample-${digest(sample.bytes).slice(0, 24)}`;
  const fields = Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="creator"\r\n\r\n${creator}\r\n--${boundary}\r\nContent-Disposition: form-data; name="name"\r\n\r\n${sample.file}\r\n`,
  );
  const file = Buffer.concat([
    Buffer.from(
      `--${boundary}\r\nContent-Disposition: form-data; name="audio"; filename="${sample.file}"\r\nContent-Type: audio/mpeg\r\n\r\n`,
    ),
    sample.bytes,
    Buffer.from('\r\n'),
  ]);
  return app.inject({
    method: 'POST',
    url: '/api/voices/upload',
    headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
    payload: Buffer.concat([...(fieldsAfterFile ? [file, fields] : [fields, file]), Buffer.from(`--${boundary}--\r\n`)]),
  });
}

describe('Voice upload verification gate & MP3 format parser', () => {
  it('parses distinct valid MP3 payloads with audio/mpeg metadata', () => {
    for (const sample of samples) {
      expect(validateVoiceFormat(sample.bytes, sample.file, 'audio/mpeg')).toBe('mp3');
    }
    expect(new Set(samples.map((sample) => digest(sample.bytes))).size).toBe(samples.length);
  });

  it('closes unverified POST /api/voices/upload with 403 and performs zero storage or DB writes', async () => {
    const responses = await Promise.all(samples.map((sample, idx) => upload(sample, idx % 2 === 1)));
    for (const response of responses) {
      expect(response.statusCode).toBe(403);
      expect(response.json().error).toMatch(/\/api\/voices\/verify/);
    }
    expect(provider.upload).not.toHaveBeenCalled();
    expect(provider.create).not.toHaveBeenCalled();
  });

  it('rejects unauthenticated POST /api/voices/upload with 401', async () => {
    guard.readUser.mockImplementationOnce(() => {
      throw new RequestError('Verified session authentication is required', 401);
    });
    const response = await upload(samples[0]);
    expect(response.statusCode).toBe(401);
    expect(provider.upload).not.toHaveBeenCalled();
    expect(provider.create).not.toHaveBeenCalled();
  });
});
