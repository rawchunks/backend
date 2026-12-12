import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import Fastify from 'fastify';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { privateKeyToAccount } from 'viem/accounts';

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  getPlaylistById: vi.fn(),
  getPlaylistWithSongs: vi.fn(),
  createPlaylist: vi.fn(),
  updatePlaylist: vi.fn(),
  addSongToPlaylist: vi.fn(),
  listStemsBySong: vi.fn(),
  listTakesBySong: vi.fn(),
  getTakeById: vi.fn(),
  listCommitsBySong: vi.fn(),
  getWalletPair: vi.fn(),
  putUserConsent: vi.fn(),
  getUserConsent: vi.fn(),
  getMemberRole: vi.fn(),
  startSampleScan: vi.fn(),
  getSampleScanStatus: vi.fn(),
  reconcileSampleScan: vi.fn(),
  embedAudio: vi.fn(),
  matcherMatch: vi.fn(),
  uploadToR2: vi.fn(),
  stageToR2: vi.fn(),
  readAudio: vi.fn(),
  deleteFromR2: vi.fn(),
  headChunk: vi.fn(),
  putChunk: vi.fn(),
  songDbSelect: vi.fn(),
  songDbInsert: vi.fn(),
  getTaskContext: vi.fn(),
  setTaskContext: vi.fn(),
  withJobLock: vi.fn(),
  queryResult: vi.fn(),
  settleTaskPayment: vi.fn(),
  createVerification: vi.fn(),
  updateVerification: vi.fn(),
  getVerification: vi.fn(),
  valkeySet: vi.fn(),
  valkeyGet: vi.fn(),
  valkeyDel: vi.fn(),
  valkeyPublish: vi.fn(),
}));

vi.mock('../../databases/songs.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/songs.js')>()),
  getSongById: (...args: unknown[]) => mocks.getSongById(...args),
}));

vi.mock('../../databases/market.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../databases/market.js')>();
  return {
    ...actual,
    projectSongs: async <T>(rows: T[]) => rows,
  };
});

vi.mock('../../databases/playlists.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/playlists.js')>()),
  getPlaylistById: (...args: unknown[]) => mocks.getPlaylistById(...args),
  getPlaylistWithSongs: (...args: unknown[]) => mocks.getPlaylistWithSongs(...args),
  createPlaylist: (...args: unknown[]) => mocks.createPlaylist(...args),
  updatePlaylist: (...args: unknown[]) => mocks.updatePlaylist(...args),
  addSongToPlaylist: (...args: unknown[]) => mocks.addSongToPlaylist(...args),
}));

vi.mock('../../databases/stems.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/stems.js')>()),
  listStemsBySong: (...args: unknown[]) => mocks.listStemsBySong(...args),
}));

vi.mock('../../databases/takes.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/takes.js')>()),
  listTakesBySong: (...args: unknown[]) => mocks.listTakesBySong(...args),
  getTakeById: (...args: unknown[]) => mocks.getTakeById(...args),
}));

vi.mock('../../databases/commits.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/commits.js')>()),
  listCommitsBySong: (...args: unknown[]) => mocks.listCommitsBySong(...args),
}));

vi.mock('../../databases/users.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/users.js')>()),
  getWalletPair: (...args: unknown[]) => mocks.getWalletPair(...args),
  putUserConsent: (...args: unknown[]) => mocks.putUserConsent(...args),
  getUserConsent: (...args: unknown[]) => mocks.getUserConsent(...args),
}));

vi.mock('../../databases/dag.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/dag.js')>()),
  getMemberRole: (...args: unknown[]) => mocks.getMemberRole(...args),
}));

vi.mock('../../databases/client.js', () => ({
  songDb: {
    select: () => ({
      from: () => ({
        where: () => ({
          limit: () => mocks.songDbSelect(),
        }),
      }),
    }),
    insert: () => ({
      values: (row: unknown) => ({
        onConflictDoNothing: () => mocks.songDbInsert(row),
      }),
    }),
  },
}));

vi.mock('../../checks/samples.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../checks/samples.js')>()),
  startSampleScan: (...args: unknown[]) => mocks.startSampleScan(...args),
  getSampleScanStatus: (...args: unknown[]) => mocks.getSampleScanStatus(...args),
  reconcileSampleScan: (...args: unknown[]) => mocks.reconcileSampleScan(...args),
}));

vi.mock('../../storage/r2.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../storage/r2.js')>()),
  uploadToR2: (...args: unknown[]) => mocks.uploadToR2(...args),
  stageToR2: (...args: unknown[]) => mocks.stageToR2(...args),
  readAudio: (...args: unknown[]) => mocks.readAudio(...args),
  filterInFlightUrls: async () => new Set<string>(),
}));

vi.mock('../../storage/chunks.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../storage/chunks.js')>()),
  headChunk: (...args: unknown[]) => mocks.headChunk(...args),
  putChunk: (...args: unknown[]) => mocks.putChunk(...args),
}));

vi.mock('../../broker/valkey.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../broker/valkey.js')>()),
  valkey: {
    set: (...args: unknown[]) => mocks.valkeySet(...args),
    get: (...args: unknown[]) => mocks.valkeyGet(...args),
    del: (...args: unknown[]) => mocks.valkeyDel(...args),
    publish: (...args: unknown[]) => mocks.valkeyPublish(...args),
  },
  getTaskContext: (...args: unknown[]) => mocks.getTaskContext(...args),
  setTaskContext: (...args: unknown[]) => mocks.setTaskContext(...args),
  withJobLock: (...args: unknown[]) => mocks.withJobLock(...args),
}));

vi.mock('../../generation/client.js', () => ({
  client: {
    queryResult: (...args: unknown[]) => mocks.queryResult(...args),
    separate: vi.fn(),
  },
}));

vi.mock('../../broker/payment.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../broker/payment.js')>()),
  settleTaskPayment: (...args: unknown[]) => mocks.settleTaskPayment(...args),
}));

vi.mock('../../databases/verifications.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../databases/verifications.js')>()),
  createVerification: (...args: unknown[]) => mocks.createVerification(...args),
  updateVerification: (...args: unknown[]) => mocks.updateVerification(...args),
  getVerification: (...args: unknown[]) => mocks.getVerification(...args),
}));

import { createSessionToken } from '../../auth/token.js';
import { buildStudioMessages, formatErb32Summary } from '../../agents/editor/service.js';
import { runSession } from '../../agents/editor/companion/session.js';
import type { Client, Turn } from '../../agents/editor/companion/types.js';
import {
  MODE_UNAVAILABLE_MESSAGE,
  containsInternalErrorDetail,
  sanitizeClientError,
  sanitizeTaskError,
} from '../../broker/errors.js';
import { playlistRoutes } from '../../databases/routes/playlists.js';
import { userRoutes } from '../../databases/routes/users.js';
import { finalizeEditResult } from '../../editing/finalize.js';
import { applySchema, editSectionSchema } from '../../editing/schema.js';
import { musicOptions } from '../../options/router.js';
import { blake3Hex } from '../../storage/chunks.js';
import { storageRouter } from '../../storage/router.js';
import { getR2Url } from '../../storage/bucket.js';
import { createVerifyVoiceRoutes, type VerifyDeps } from '../../voice/verify.js';
import type { Song } from '../../databases/schema/songs.js';

const BACKEND_ROOT = resolve(import.meta.dirname, '..', '..');

const ownerAccount = privateKeyToAccount(`0x${'11'.repeat(32)}`);
const strangerAccount = privateKeyToAccount(`0x${'22'.repeat(32)}`);
const ownerAddress = ownerAccount.address.toLowerCase();
const strangerAddress = strangerAccount.address.toLowerCase();

function makeSong(overrides: Partial<Song> & { id: string; creator: string }): Song {
  return {
    title: 'Track',
    version: 1,
    source: null,
    is_remix: false,
    origin: 'generated',
    url: 'https://r2.test/songs/track.wav',
    licenses: 0,
    stream_price: 0.02,
    license_price: 25,
    duration: 30,
    tags: [],
    genres: [],
    production: [],
    mood: [],
    vocal: [],
    image: '',
    video: null,
    metadata_cid: null,
    testnet: null,
    mainnet: null,
    chain_song_id: null,
    public: false,
    plays: 0,
    created_at: new Date(),
    updated_at: new Date(),
    ...overrides,
  } as Song;
}

function makePcmWav(durationSec = 1): Buffer {
  const sampleRate = 16000;
  const numSamples = Math.floor(sampleRate * durationSec);
  const dataBytes = numSamples * 2;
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
  for (let i = 0; i < numSamples; i++) {
    buf.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 8000), 44 + i * 2);
  }
  return buf;
}

function buildMultipart(
  boundary: string,
  parts: Array<
    | { name: string; value: string }
    | { name: string; filename: string; mime: string; buffer: Buffer }
  >,
): Buffer {
  const chunks: Buffer[] = [];
  for (const part of parts) {
    if ('value' in part) {
      chunks.push(
        Buffer.from(
          `--${boundary}\r\nContent-Disposition: form-data; name="${part.name}"\r\n\r\n${part.value}\r\n`,
          'utf8',
        ),
      );
    } else {
      chunks.push(
        Buffer.from(
          `--${boundary}\r\nContent-Disposition: form-data; name="${part.name}"; filename="${part.filename}"\r\nContent-Type: ${part.mime}\r\n\r\n`,
          'utf8',
        ),
      );
      chunks.push(part.buffer);
      chunks.push(Buffer.from('\r\n', 'utf8'));
    }
  }
  chunks.push(Buffer.from(`--${boundary}--\r\n`, 'utf8'));
  return Buffer.concat(chunks);
}

function unitVec(seed: number, dim = 192): number[] {
  const out = new Array<number>(dim);
  let normSq = 0;
  for (let i = 0; i < dim; i++) {
    const v = Math.sin((seed + 1) * 13.37 + i * 0.73);
    out[i] = v;
    normSq += v * v;
  }
  const inv = 1 / Math.sqrt(normSq);
  return out.map((v) => v * inv);
}

function buildConsentMessage(signer: string, timestamp = new Date().toISOString(), version = '1.0.0'): string {
  return [
    '=== RawChunks GENERATION DISCLAIMER & TERMS ===',
    `Policy Version: ${version} (2026-09-22)`,
    `Signer Address: ${signer}`,
    `Timestamp: ${timestamp}`,
    'I accept the RawChunks generation terms.',
  ].join('\n');
}

describe('Wave 2 Backend Security, AI, Companion, Sanitizer & Infra Regressions', () => {
  beforeEach(() => {
    process.env.THIRDWEB_WEBHOOK_SECRET = 'wave2-test-session-secret';
    process.env.NETWORK_MODE = 'testnet';
    for (const fn of Object.values(mocks)) {
      fn.mockReset();
    }
    mocks.getWalletPair.mockResolvedValue(null);
    mocks.getMemberRole.mockResolvedValue(null);
    mocks.listStemsBySong.mockResolvedValue([]);
    mocks.listTakesBySong.mockResolvedValue([]);
    mocks.listCommitsBySong.mockResolvedValue([]);
    mocks.songDbSelect.mockResolvedValue([]);
    mocks.songDbInsert.mockResolvedValue(undefined);
    mocks.settleTaskPayment.mockResolvedValue(undefined);
    mocks.valkeySet.mockResolvedValue('OK');
    mocks.valkeyGet.mockResolvedValue(null);
    mocks.valkeyDel.mockResolvedValue(1);
    mocks.valkeyPublish.mockResolvedValue(1);
    mocks.withJobLock.mockImplementation(async (_key: string, fn: (lease: { save: (id: string, ctx: unknown, opts?: unknown) => Promise<void> } & (() => Promise<void>)) => Promise<unknown>) => {
      const lease = Object.assign(async () => {}, {
        save: async (id: string, ctx: unknown, opts?: unknown) => {
          await mocks.setTaskContext(id, ctx, opts);
        },
      });
      return fn(lease);
    });
  });

  it('[Fix #6] blocks cross-tenant private song exfiltration via POST/PUT/PATCH/POST-songs and filters GET /playlists/:id even for playlist owners', async () => {
    const publicSong = makeSong({ id: 'song-pub', creator: strangerAddress, public: true });
    const foreignPrivate = makeSong({ id: 'song-secret', creator: strangerAddress, public: false });
    const ownPrivate = makeSong({ id: 'song-mine', creator: ownerAddress, public: false });
    const songsById = new Map<string, Song>([
      [publicSong.id, publicSong],
      [foreignPrivate.id, foreignPrivate],
      [ownPrivate.id, ownPrivate],
    ]);
    mocks.getSongById.mockImplementation(async (id: string) => songsById.get(id) ?? null);
    mocks.createPlaylist.mockImplementation(async (row: unknown) => row);
    mocks.updatePlaylist.mockImplementation(async (_id: string, patch: unknown) => ({
      id: 'pl-1',
      creator: ownerAddress,
      title: 'Updated',
      public: false,
      ...(patch as Record<string, unknown>),
    }));
    mocks.addSongToPlaylist.mockResolvedValue({ id: 'pl-1', song_ids: ['song-pub'] });
    mocks.getPlaylistById.mockResolvedValue({
      id: 'pl-1',
      creator: ownerAddress,
      title: 'My Playlist',
      public: false,
      song_ids: ['song-pub', 'song-mine', 'song-secret'],
    });
    mocks.getPlaylistWithSongs.mockResolvedValue({
      playlist: {
        id: 'pl-1',
        creator: ownerAddress,
        title: 'My Playlist',
        public: false,
        song_ids: ['song-pub', 'song-mine', 'song-secret'],
      },
      songs: [publicSong, ownPrivate, foreignPrivate],
    });

    const ownerToken = createSessionToken({ evmAddress: ownerAddress, svmAddress: '' });
    const authHeaders = {
      'x-session-user-address': ownerAddress,
      'x-session-token': ownerToken,
    };

    const app = Fastify({ logger: false });
    await app.register(playlistRoutes, { prefix: '/api' });
    await app.ready();
    try {
      // POST /playlists with foreign private song -> 403
      const postForeign = await app.inject({
        method: 'POST',
        url: '/api/playlists',
        headers: authHeaders,
        payload: { title: 'Exfil', creator: ownerAddress, song_ids: [foreignPrivate.id] },
      });
      expect(postForeign.statusCode).toBe(403);
      expect(mocks.createPlaylist).not.toHaveBeenCalled();

      // PUT /playlists/:id adding foreign private song -> 403
      const putForeign = await app.inject({
        method: 'PUT',
        url: '/api/playlists/pl-1',
        headers: authHeaders,
        payload: { song_ids: [publicSong.id, foreignPrivate.id] },
      });
      expect(putForeign.statusCode).toBe(403);
      expect(mocks.updatePlaylist).not.toHaveBeenCalled();

      // PATCH /playlists/:id adding foreign private song -> 403
      const patchForeign = await app.inject({
        method: 'PATCH',
        url: '/api/playlists/pl-1',
        headers: authHeaders,
        payload: { song_ids: [foreignPrivate.id] },
      });
      expect(patchForeign.statusCode).toBe(403);

      // POST /playlists/:id/songs adding foreign private song -> 403
      const addForeign = await app.inject({
        method: 'POST',
        url: '/api/playlists/pl-1/songs',
        headers: authHeaders,
        payload: { songId: foreignPrivate.id },
      });
      expect(addForeign.statusCode).toBe(403);
      expect(mocks.addSongToPlaylist).not.toHaveBeenCalled();

      // POST /playlists with public + own private song -> 201
      const postAllowed = await app.inject({
        method: 'POST',
        url: '/api/playlists',
        headers: authHeaders,
        payload: { title: 'Legit', creator: ownerAddress, song_ids: [publicSong.id, ownPrivate.id] },
      });
      expect(postAllowed.statusCode).toBe(201);

      // GET /playlists/:id even as playlist owner filters out foreign private song
      const getRes = await app.inject({
        method: 'GET',
        url: '/api/playlists/pl-1',
        headers: authHeaders,
      });
      expect(getRes.statusCode).toBe(200);
      const returnedIds = (getRes.json().songs as Array<{ id: string }>).map((s) => s.id);
      expect(returnedIds).toEqual([publicSong.id, ownPrivate.id]);
      expect(returnedIds).not.toContain(foreignPrivate.id);
    } finally {
      await app.close();
    }
  });

  it('[Fix #7] blocks SSRF on sourceRepaintLatents in editSectionSchema and applySchema while accepting owned R2 URLs', () => {
    const ownedLatentsUrl = getR2Url('versions', 'latents/song-1.safetensors');
    const baseEdit = {
      songId: 'song-1',
      userAddress: ownerAddress,
      prompt: 'tighter chorus',
      start: 5,
      end: 15,
    };

    for (const evilUrl of [
      'http://169.254.169.254/latest/meta-data/iam/security-credentials',
      'http://127.0.0.1:8001/internal/secret',
      'https://evil.example.com/latents.safetensors',
      'file:///etc/passwd',
      getR2Url('versions', 'staging/voices/secret.wav'),
    ]) {
      expect(editSectionSchema.safeParse({ ...baseEdit, sourceRepaintLatents: evilUrl }).success).toBe(false);
      expect(
        applySchema.safeParse({
          songId: 'song-1',
          userAddress: ownerAddress,
          task: 'edit',
          sourceRepaintLatents: evilUrl,
        }).success,
      ).toBe(false);
    }

    expect(editSectionSchema.safeParse({ ...baseEdit, sourceRepaintLatents: ownedLatentsUrl }).success).toBe(true);
    expect(
      applySchema.safeParse({
        songId: 'song-1',
        userAddress: ownerAddress,
        task: 'edit',
        sourceRepaintLatents: ownedLatentsUrl,
      }).success,
    ).toBe(true);
  });

  it('[Fix #8] never marks non-sniffed audio/* uploads as exempt and fails closed when startSampleScan rejects unscannable audio', async () => {
    const rawNonMagicAudio = Buffer.from('RAW-NON-MAGIC-HEADERLESS-AUDIO-BYTES-1234567890');
    const hash = blake3Hex(rawNonMagicAudio);
    const ownerToken = createSessionToken({ evmAddress: ownerAddress, svmAddress: '' });

    mocks.getSongById.mockResolvedValue(makeSong({ id: 'song-audio-1', creator: ownerAddress, metadata_cid: null }));
    mocks.headChunk.mockResolvedValue(null);
    mocks.putChunk.mockResolvedValue({
      hash,
      key: `chunks/${hash.slice(0, 2)}/${hash}`,
      url: `https://r2.test/versions/chunks/${hash.slice(0, 2)}/${hash}`,
      size: rawNonMagicAudio.length,
      etag: `"${hash}"`,
    });

    const app = Fastify({ logger: false });
    await app.register(storageRouter, { prefix: '/api/storage' });
    await app.ready();
    try {
      // 1. Unscannable audio/* payload throws from startSampleScan -> fail closed 415, never stored or marked exempt
      mocks.startSampleScan.mockRejectedValueOnce(new Error('Unrecognized audio stream'));
      const failClosed = await app.inject({
        method: 'PUT',
        url: `/api/storage/chunks/${hash}?songId=song-audio-1`,
        headers: {
          'content-type': 'audio/mpeg',
          'x-session-user-address': ownerAddress,
          'x-session-token': ownerToken,
        },
        payload: rawNonMagicAudio,
      });
      expect([415, 422]).toContain(failClosed.statusCode);
      expect(mocks.startSampleScan).toHaveBeenCalledTimes(1);
      expect(mocks.putChunk).not.toHaveBeenCalled();

      // 2. When startSampleScan returns clear -> stored with scan_status: 'clear' (NEVER 'exempt')
      mocks.startSampleScan.mockResolvedValueOnce({
        scan: { id: 'scn-clear-1', status: 'ready', risk: 'clear', ai_allowed: true },
        cached: false,
      });
      const clearRes = await app.inject({
        method: 'PUT',
        url: `/api/storage/chunks/${hash}?songId=song-audio-1`,
        headers: {
          'content-type': 'audio/mpeg',
          'x-session-user-address': ownerAddress,
          'x-session-token': ownerToken,
        },
        payload: rawNonMagicAudio,
      });
      expect(clearRes.statusCode).toBe(201);
      expect(clearRes.json().scanStatus).toBe('clear');
      expect(clearRes.json().scanStatus).not.toBe('exempt');
      expect(mocks.putChunk).toHaveBeenCalledTimes(1);
    } finally {
      await app.close();
    }
  });

  it('[Fix #9] blocks consent signed-message replay (dummy message, wrong signer, stale timestamp, bad policy version) and accepts fresh structured consent', async () => {
    const ownerToken = createSessionToken({ evmAddress: ownerAddress, svmAddress: '' });
    const headers = {
      'x-session-user-address': ownerAddress,
      'x-session-token': ownerToken,
    };
    mocks.putUserConsent.mockImplementation(async (input: unknown) => input);

    const app = Fastify({ logger: false });
    await app.register(userRoutes, { prefix: '/api' });
    await app.ready();
    try {
      const dummyMsg = 'hello world';
      const dummySig = await ownerAccount.signMessage({ message: dummyMsg });
      expect(
        (
          await app.inject({
            method: 'POST',
            url: '/api/user/consent',
            headers,
            payload: { address: ownerAddress, message: dummyMsg, signature: dummySig },
          })
        ).statusCode,
      ).toBe(400);

      // Wrong signer address embedded in message
      const wrongSignerMsg = buildConsentMessage(strangerAddress);
      const wrongSignerSig = await ownerAccount.signMessage({ message: wrongSignerMsg });
      expect(
        (
          await app.inject({
            method: 'POST',
            url: '/api/user/consent',
            headers,
            payload: { address: ownerAddress, message: wrongSignerMsg, signature: wrongSignerSig },
          })
        ).statusCode,
      ).toBe(400);

      // Stale timestamp (> 15 minutes old)
      const staleTs = new Date(Date.now() - 20 * 60 * 1000).toISOString();
      const staleMsg = buildConsentMessage(ownerAddress, staleTs);
      const staleSig = await ownerAccount.signMessage({ message: staleMsg });
      expect(
        (
          await app.inject({
            method: 'POST',
            url: '/api/user/consent',
            headers,
            payload: { address: ownerAddress, message: staleMsg, signature: staleSig },
          })
        ).statusCode,
      ).toBe(400);

      // Mismatched Policy Version
      const badVerMsg = buildConsentMessage(ownerAddress, new Date().toISOString(), '2.0.0');
      const badVerSig = await ownerAccount.signMessage({ message: badVerMsg });
      expect(
        (
          await app.inject({
            method: 'POST',
            url: '/api/user/consent',
            headers,
            payload: { address: ownerAddress, message: badVerMsg, signature: badVerSig, policyVersion: '1.0.0' },
          })
        ).statusCode,
      ).toBe(400);

      // Fresh structured message -> 200
      const freshMsg = buildConsentMessage(ownerAddress);
      const freshSig = await ownerAccount.signMessage({ message: freshMsg });
      const okRes = await app.inject({
        method: 'POST',
        url: '/api/user/consent',
        headers,
        payload: { address: ownerAddress, message: freshMsg, signature: freshSig },
      });
      expect(okRes.statusCode).toBe(200);
      expect(mocks.putUserConsent).toHaveBeenCalledTimes(1);
    } finally {
      await app.close();
    }
  });

  it('[Fix #10] verifies speaker-embedding, protected artist block, and same-speaker consistency on extra voice clips', async () => {
    const primaryWav = makePcmWav(1);
    const extraWav = makePcmWav(1);
    const boundary = 'wave2-voice-boundary';
    const ownerToken = createSessionToken({ evmAddress: ownerAddress, svmAddress: '' });
    const prevVerifyUrl = process.env.VERIFY_API_URL;
    process.env.VERIFY_API_URL = 'http://verify.invalid';

    const deps: Partial<VerifyDeps> = {
      startSampleScan: mocks.startSampleScan,
      getSampleScanStatus: mocks.getSampleScanStatus,
      reconcileSampleScan: mocks.reconcileSampleScan,
      embedAudio: mocks.embedAudio,
      matcher: {
        match: mocks.matcherMatch,
      } as unknown as VerifyDeps['matcher'],
      uploadToR2: mocks.uploadToR2,
      readAudio: mocks.readAudio,
      deleteFromR2: mocks.deleteFromR2,
    };

    mocks.uploadToR2.mockResolvedValue('https://r2.test/versions/staging/voices/ver-1.wav');
    mocks.deleteFromR2.mockResolvedValue(undefined);

    const app = Fastify({ logger: false });
    await app.register((await import('@fastify/multipart')).default);
    await app.register(createVerifyVoiceRoutes(deps), { prefix: '/api/voices' });
    await app.ready();
    try {
      // 1. Extra clip matches protected / opted-out artist -> 422
      mocks.startSampleScan.mockResolvedValueOnce({
        scan: { id: 'scn-extra-1', status: 'ready', risk: 'clear', ai_allowed: true },
        cached: false,
      });
      mocks.embedAudio
        .mockResolvedValueOnce({ active_sec: 10, total_sec: 12, needs_isolation: false, encoder: 'redimnet2', embeddings: [unitVec(1)] })
        .mockResolvedValueOnce({ active_sec: 10, total_sec: 12, needs_isolation: false, encoder: 'redimnet2', embeddings: [unitVec(1)] });
      mocks.matcherMatch.mockResolvedValueOnce({ band: 'blocked', score: 0.92, artist: 'Protected Artist' });

      const blockedRes = await app.inject({
        method: 'POST',
        url: '/api/voices/verify',
        headers: {
          'content-type': `multipart/form-data; boundary=${boundary}`,
          'x-session-user-address': ownerAddress,
          'x-session-token': ownerToken,
        },
        payload: buildMultipart(boundary, [
          { name: 'mode', value: 'other' },
          { name: 'name', value: 'Multi Clip Test' },
          { name: 'file', filename: 'primary.wav', mime: 'audio/wav', buffer: primaryWav },
          { name: 'file', filename: 'extra-artist.wav', mime: 'audio/wav', buffer: extraWav },
        ]),
      });
      expect(blockedRes.statusCode).toBe(422);
      expect(blockedRes.json().error).toContain('protected recording or public artist');

      // 2. Extra clip belongs to a completely different speaker -> 422
      const v1 = new Array<number>(192).fill(0);
      v1[0] = 1;
      const v2 = new Array<number>(192).fill(0);
      v2[1] = 1; // orthogonal cosine = 0 < 0.55
      mocks.startSampleScan.mockResolvedValueOnce({
        scan: { id: 'scn-extra-2', status: 'ready', risk: 'clear', ai_allowed: true },
        cached: false,
      });
      mocks.embedAudio
        .mockResolvedValueOnce({ active_sec: 10, total_sec: 12, needs_isolation: false, encoder: 'redimnet2', embeddings: [v1] })
        .mockResolvedValueOnce({ active_sec: 10, total_sec: 12, needs_isolation: false, encoder: 'redimnet2', embeddings: [v2] });
      mocks.matcherMatch.mockResolvedValueOnce({ band: 'clear', score: 0.1 });

      const mismatchRes = await app.inject({
        method: 'POST',
        url: '/api/voices/verify',
        headers: {
          'content-type': `multipart/form-data; boundary=${boundary}`,
          'x-session-user-address': ownerAddress,
          'x-session-token': ownerToken,
        },
        payload: buildMultipart(boundary, [
          { name: 'mode', value: 'other' },
          { name: 'name', value: 'Speaker Mismatch Test' },
          { name: 'file', filename: 'primary.wav', mime: 'audio/wav', buffer: primaryWav },
          { name: 'file', filename: 'extra-other-speaker.wav', mime: 'audio/wav', buffer: extraWav },
        ]),
      });
      expect(mismatchRes.statusCode).toBe(422);
      expect(mismatchRes.json().error).toContain('same speaker');
    } finally {
      if (prevVerifyUrl === undefined) delete process.env.VERIFY_API_URL;
      else process.env.VERIFY_API_URL = prevVerifyUrl;
      await app.close();
    }
  });

  it('[Fix #11a] resolves companion/session.ts cleanly when sc.turnComplete arrives while inFlightTools > 0 (no timeout deadlock)', async () => {
    const callbacksRef: { onmessage?: (msg: unknown) => void } = {};
    const sendToolResponse = vi.fn();
    const close = vi.fn();

    const fakeClient: Client = {
      live: {
        connect: async (params) => {
          callbacksRef.onmessage = params.callbacks.onmessage as (msg: unknown) => void;
          return {
            sendClientContent: () => {
              queueMicrotask(() => {
                callbacksRef.onmessage?.({
                  toolCallCancellation: { ids: ['fc-cancelled'] },
                });
                callbacksRef.onmessage?.({
                  serverContent: {
                    outputTranscription: { text: 'Vocal EQ adjusted.' },
                  },
                });
                // Fire a toolCall whose id getter triggers a concurrent sc.turnComplete while inFlightTools === 1
                const reentrantCall = {
                  get id(): string {
                    callbacksRef.onmessage?.({ serverContent: { turnComplete: true } });
                    return 'fc-cancelled';
                  },
                  name: 'stage_graph',
                  args: {},
                };
                callbacksRef.onmessage?.({
                  toolCall: {
                    functionCalls: [reentrantCall],
                  },
                });
              });
            },
            sendRealtimeInput: () => {},
            sendToolResponse,
            close,
          };
        },
      },
    };

    const turn: Turn = {
      input: {
        songId: 'song-1',
        prompt: 'brighten vocals',
        sessionDurationSec: 5,
      },
      state: {
        sessionId: 'sess-wave-1',
        songId: 'song-1',
        branchId: 'preview-1',
        stage: 'ready',
        history: ['idle', 'ready'],
        elapsedSec: 0,
        remainingSec: 180,
        maxDurationSec: 180,
        stagedCount: 0,
        actions: [],
      },
      context: {
        song: {
          id: 'song-1',
          title: 'Wave Song',
          tags: [],
          genres: [],
          mood: [],
          production: [],
          vocal: [],
          sections: [],
        },
        score: null,
        playheadSec: 0,
        selection: null,
        targetLufs: -14,
        tracks: [],
        meters: null,
        rawTracks: [],
      },
      graph: {
        intent: 'mix',
        domains: ['mixing'],
        nodes: [],
        tools: ['stage_graph'],
        estimatedTokens: 100,
        resolveMs: 1,
      },
    };

    const startedAt = Date.now();
    const output = await runSession(turn, { client: fakeClient, timeoutMs: 2500 });
    expect(Date.now() - startedAt).toBeLessThan(1500);
    expect(output.reply).toContain('Vocal EQ adjusted.');
    expect(sendToolResponse).not.toHaveBeenCalled();
    expect(close).toHaveBeenCalledTimes(1);
  });

  it('[Fix #11b] includes structured 32-band ERB spectra in buildStudioMessages when present in meterSnapshot', () => {
    const erb32 = Array.from({ length: 32 }, (_, idx) => -30 + (idx % 6));
    const summary = formatErb32Summary(erb32);
    expect(summary).toContain('38Hz=');
    expect(summary).toContain('dB');

    const messages = buildStudioMessages({
      input: {
        songId: 'song-1',
        prompt: 'clean up mud',
        targetLufs: -14,
        tracks: [{ id: 'vox', name: 'Lead Vocal', role: 'vocals' }],
        activeDevices: [],
        meterSnapshot: {
          master: { lufs: -14.2, truePeakDbtp: -1.1, crestDb: 9.2, bands: [-20, -18, -15, -14, -16, -18, -22, -26], erb32 },
          tracks: [{ id: 'vox', name: 'Lead Vocal', muted: false, bands: [-30, -24, -18, -14, -12, -16, -20, -25], erb32 }],
        },
      } as unknown as Parameters<typeof buildStudioMessages>[0]['input'],
      analysis: {
        master: {
          measuredLufs: -14.2,
          targetLufs: -14.0,
          lufsDeltaDb: -0.2,
          truePeakDbtp: -1.1,
          crestDb: 9.2,
          correlation: 0.92,
          bands: [-20, -18, -15, -14, -16, -18, -22, -26],
        },
        masking: [],
        headroom: [],
        issues: [],
      } as unknown as NonNullable<Parameters<typeof buildStudioMessages>[0]['analysis']>,
      erbCollisions: [],
    });

    const userMsg = messages[1].content;
    expect(userMsg).toContain('MASTER 32-BAND ERB SPECTRUM:');
    expect(userMsg).toContain('TRACK 32-BAND ERB SPECTRA:');
  });

  it('[Fix #11c & #345] excludes base from generation modes in options/router.ts (FAST 5 CR & MASTER 10 CR only) and keeps SEPARATOR_MODES 100% intact', () => {
    const opts = musicOptions({
      models: [
        { name: 'acestep-v15-xl-turbo', supported_task_types: ['text2music'] },
        { name: 'acestep-v15-xl-sft', supported_task_types: ['text2music'] },
        { name: 'acestep-v15-xl-base', supported_task_types: ['text2music', 'lego', 'complete', 'extract'] },
      ],
      languages: ['en'],
      keys: ['C major'],
    });
    expect(opts.generation.modes).toEqual([
      { id: 'turbo', label: 'FAST', credits: 5, description: expect.any(String) },
      { id: 'sft', label: 'MASTER', credits: 10, description: expect.any(String) },
    ]);
    const sepIds = opts.editing.separatorModes.map((m) => m.id);
    for (const expectedMode of ['pro-vocals', 'hybrid', 'standard', '6stem', 'drum_kit', 'dereverb', 'debleed']) {
      expect(sepIds).toContain(expectedMode);
    }
  });

  it('[Fix #343/#345] sanitizes internal checkpoint/path/URL/SQL/vendor errors globally and inside editing/finalize.ts', async () => {
    const rawCheckpointLeak =
      'Clean-room weights missing for drum_kit: expected /tmp/checkpoints/msst/drum_kit/latest/msst_drumkit_5piece_clean.safetensors; run Gate 4 clean-room retrain (worker/retrain/msst.py) and publish to GCS';

    expect(containsInternalErrorDetail(rawCheckpointLeak)).toBe(true);
    expect(sanitizeClientError(new Error(rawCheckpointLeak), 'Edit failed')).toBe(MODE_UNAVAILABLE_MESSAGE);
    expect(sanitizeTaskError(rawCheckpointLeak, 'Edit failed')).toBe(MODE_UNAVAILABLE_MESSAGE);
    expect(sanitizeClientError(new Error('Failed to load gs://rawchunks-weights/msst/model.ckpt'), 'Edit failed')).toBe(
      MODE_UNAVAILABLE_MESSAGE,
    );

    for (const leak of [
      'Traceback (most recent call last):\n  File "/app/worker/api.py", line 42',
      'Failed to read gs://rawchunks-weights/uploads/audio.bin',
      'connect ECONNREFUSED http://10.128.0.97:8001/v1/generate',
      'Postgres SQLSTATE 23505 duplicate key value violates unique constraint',
      'Valkey R2 Cloudflare Cloud Run GKE pod error',
      'ACE-Step ElevenLabs Cartesia Nebius Gemini ACRCloud Deepgram Pinata',
      'Call `apply_model` on this.',
      "NotImplementedError: Call `apply_model` on this.",
      "AttributeError: 'NoneType' object has no attribute 'decode'",
    ]) {
      expect(containsInternalErrorDetail(leak)).toBe(true);
      expect(sanitizeClientError(Object.assign(new Error(leak), { statusCode: 400 }), 'Request failed')).toBe('Request failed');
      expect(sanitizeTaskError(leak, 'Task failed')).toBe('Task failed');
    }
    expect(sanitizeTaskError('unexpected_internal_token failed', 'Task failed')).toBe('Task failed');

    // Legitimate clean 4xx validation/permission messages pass through untouched
    const clean409 = Object.assign(new Error('Open an editable version before changing this song'), { statusCode: 409 });
    expect(sanitizeClientError(clean409, 'Fallback')).toBe('Open an editable version before changing this song');
    expect(sanitizeTaskError('Cancelled by user', 'Task failed')).toBe('Cancelled by user');

    // P0-040-01: finalizeEditResult sanitizes raw Python BagOfModels error both live and cached
    const pyErrCtx = {
      kind: 'edit',
      model: 'hybrid-roformer-htdemucs',
      params: { songId: 'song-1', userAddress: ownerAddress, task: 'extract' },
    };
    mocks.getTaskContext.mockResolvedValueOnce(pyErrCtx).mockResolvedValueOnce(pyErrCtx);
    mocks.getSongById.mockResolvedValueOnce(makeSong({ id: 'song-1', creator: ownerAddress }));
    mocks.queryResult.mockResolvedValueOnce({
      results: {
        'task-demucs-err': {
          status: 'error',
          progress: 0,
          error: 'Call `apply_model` on this.',
        },
      },
    });
    const pyErrFinalized = await finalizeEditResult({
      taskId: 'task-demucs-err',
      songId: 'song-1',
      userAddress: ownerAddress,
      task: 'extract',
    });
    expect(pyErrFinalized.status).toBe('error');
    expect(pyErrFinalized.error).toBe('Edit could not be completed. Please try again.');
    expect(pyErrFinalized.error).not.toContain('apply_model');

    // End-to-end check on finalizeEditResult: worker returns raw checkpoint path -> sanitized calm copy
    const ctx = {
      kind: 'edit',
      model: 'acestep-v15-xl-base',
      params: { songId: 'song-1', userAddress: ownerAddress, task: 'extract' },
    };
    mocks.getTaskContext.mockResolvedValue(ctx);
    mocks.getSongById.mockResolvedValue(makeSong({ id: 'song-1', creator: ownerAddress }));
    mocks.queryResult.mockResolvedValue({
      results: {
        'task-drum-1': {
          status: 'error',
          progress: 0,
          error: rawCheckpointLeak,
        },
      },
    });
    const finalized = await finalizeEditResult({
      taskId: 'task-drum-1',
      songId: 'song-1',
      userAddress: ownerAddress,
      task: 'extract',
    });
    expect(finalized.status).toBe('error');
    expect(finalized.error).toBe(MODE_UNAVAILABLE_MESSAGE);
    expect(finalized.error).not.toContain('/tmp/');
    expect(finalized.error).not.toContain('.safetensors');
    expect(finalized.error).not.toContain('Gate 4');
    expect(finalized.error).not.toContain('GCS');
  });

  it('[Fix #5, #13, #14, #15 & #339] enforces dead field purge, zero dead env fallbacks, video Rule 15, and hardened K8s/Docker/CloudRun manifests', () => {
    const read = (rel: string) => readFileSync(resolve(BACKEND_ROOT, rel), 'utf8');

    // Deleted /latent/codes & /latent/analysis routes stay purged while L7 URL authorization stays active
    const dispatchSrc = read('editing/dispatch.ts');
    expect(dispatchSrc).not.toContain('dispatchLatentCodes');
    expect(dispatchSrc).not.toContain('dispatchLatentAnalysis');
    expect(dispatchSrc).toContain('assertSongAudioAllowed');

    // Fix #13: PayPal webhook method & routes removed
    const paypalSrc = read('credits/paypal.ts');
    const swapSrc = read('credits/swap.ts');
    expect(paypalSrc).not.toContain('PAYPAL_WEBHOOK_ID');
    expect(paypalSrc).not.toContain('async webhook(');
    expect(swapSrc).not.toContain('/paypal/webhook');

    // Fix #14: zero dead non-.env fallback names in production modules & manifests
    const prodSources = [
      'broker/chains.ts',
      'broker/valkey.ts',
      'broker/compose.ts',
      'broker/rooms.ts',
      'credits/billing.ts',
      'credits/paypal.ts',
      'credits/store.ts',
      'databases/chain.ts',
      'databases/social.ts',
      'editing/dispatch.ts',
      'generation/client.ts',
      'scribe/service.ts',
      'storage/r2.ts',
      'verify/app.py',
      'video/config.py',
      'k8s/backend.yaml',
      'k8s/verify.yaml',
      'k8s/video.yaml',
    ];
    const bannedEnvNames = [
      'VALKEY_URI',
      'R2_SECRET_ACCESS_KEY',
      'COMPOSE_JWT_SECRET',
      'COMPOSE_SESSION_SECRET',
      'CREDITS_DATABASE_URL',
      'PAY_TO_ADDRESS',
      'PAYPAL_EMAIL',
      'PAYPAL_WEBHOOK_ID',
      'ACESTEP_TURBO_API_URL',
      'ACESTEP_SFT_API_URL',
      'ACESTEP_BASE_API_URL',
      'NAP_MATRIX_PATH',
      'LICENSE_FACTORY_ADDRESS',
      'VIDEO_API_KEY',
    ];
    for (const rel of prodSources) {
      const content = read(rel);
      for (const banned of bannedEnvNames) {
        expect(content, `${rel} must not reference dead env ${banned}`).not.toContain(banned);
      }
    }

    // #339 + BE-01: backend.yaml wires VIDEO_API_URL, CREDITS_IDENTITY_RPC_URL, STRIPE_* via secretKeyRef, purges dead PAYPAL_*, and mounts c2pa-signing required
    const k8sBackend = read('k8s/backend.yaml');
    expect(k8sBackend).not.toContain('http://10.128.0.97');
    expect(k8sBackend).toContain('key: VIDEO_API_URL');
    expect(k8sBackend).toContain('key: CREDITS_IDENTITY_RPC_URL');
    expect(k8sBackend).toContain('key: STRIPE_SECRET_KEY');
    expect(k8sBackend).not.toContain('PAYPAL_');
    expect(k8sBackend).not.toContain('optional: true');

    // #339: video/config.py & k8s/video.yaml use ACESTEP_API_KEY and leave flux-3-image-klein untouched
    const videoConfig = read('video/config.py');
    const k8sVideo = read('k8s/video.yaml');
    expect(videoConfig).toContain('ACESTEP_API_KEY');
    expect(k8sVideo).toContain('key: ACESTEP_API_KEY');
    expect(k8sVideo).toContain('flux-3-image-klein');
    expect(k8sVideo).toContain('KLEIN_ENABLED');

    // Fix #15: k8s/export.yaml, moq/Dockerfile, k8s/moq.yaml, deploy/gpu.yaml, deploy/retrain.yaml
    const k8sExport = read('k8s/export.yaml');
    expect(k8sExport).toContain('replicas: 2');
    expect(k8sExport).toContain('minReplicas: 2');
    expect(k8sExport).toContain('minAvailable: 1');

    const moqDocker = read('moq/Dockerfile');
    expect(moqDocker).toContain('FROM --platform=linux/amd64 debian:bookworm-slim@sha256:');

    const k8sMoq = read('k8s/moq.yaml');
    expect(k8sMoq).toContain('name: PROJECT_DOMAIN');
    expect(k8sMoq).toContain('key: PROJECT_DOMAIN');
    expect(k8sMoq).toContain('THIRDWEB_WEBHOOK_SECRET');
    expect(k8sMoq).not.toContain('ROOM_TICKET_SECRET');

    const crGpu = read('deploy/gpu.yaml');
    expect(crGpu).toContain('name: ACESTEP_LM_KV_DTYPE');
    expect(crGpu).toContain('value: bf16');
    expect(crGpu).toContain('name: ACESTEP_ROFORMER_FP16');
    expect(crGpu).toContain('name: PYTORCH_CUDA_ALLOC_CONF');
    expect(crGpu).toContain('expandable_segments:True');
    expect(crGpu).toContain('name: ACESTEP_CLEAN_ROOM_ONLY');
    expect(crGpu).not.toContain('GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS');
    for (const secretName of [
      'ACESTEP_API_KEY',
      'VALKEY_REQUESTS_SERVICE_URI',
      'CF_ACCOUNT_ID',
      'CF_API_TOKEN',
      'CF_GLOBAL_TOKEN',
    ]) {
      expect(crGpu).toContain(`secretKeyRef:\n                  name: ${secretName}\n                  key: latest`);
    }

    const crRetrain = read('deploy/retrain.yaml');
    expect(crRetrain).toContain(
      'us-central1-docker.pkg.dev/gen-lang-client-0035632562/rawchunks/clean-retrain@sha256:8659804885ea79ec1d6de001cbb1cd28e4cd6d88f424ea602b54b50eb580028a',
    );
    expect(crRetrain).not.toContain('GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS');
  });

  it('[Fix #1-#4] verifies worker Python fixes in overlay, train, retrain, and video', () => {
    const read = (rel: string) => readFileSync(resolve(BACKEND_ROOT, rel), 'utf8');

    const flowSource = read('worker/overlay/acestep/core/generation/handler/service_generate_flow_edit_source.py');
    expect(flowSource).toContain('def tokenize_source(');
    expect(flowSource).toContain('def embed_source(');

    const sourceJson = read('worker/source.json');
    expect(sourceJson).toContain('acestep/core/generation/handler/service_generate_flow_edit_source.py');

    const executePy = read('worker/overlay/acestep/core/generation/handler/service_generate_execute.py');
    expect(executePy).toContain('payload.get("target_latents")');
    expect(executePy).not.toContain('_fuse_layout_guidance_into_hints');

    const setupPy = read('worker/overlay/acestep/api/job_generation_setup.py');
    expect(setupPy).not.toContain('def build_layout_conditioning_tensor');

    const nanovllmPy = read('worker/overlay/acestep/api/nanovllm.py');
    expect(nanovllmPy).toContain('DEFAULT_KV_CACHE_DTYPE = "bf16"');

    const refencPy = read('worker/train/refenc.py');
    expect(refencPy).toContain('import os');

    const msstPy = read('worker/retrain/msst.py');
    expect(msstPy).toContain('step_mimo_rng = random.Random(step * 2654435761 + 0x9E3779B9)');
    expect(msstPy).toContain('step_mimo_rng.random() < mimo_2pass_prob');
    expect(msstPy).not.toContain('random.random() < mimo_2pass_prob');

    const trainingPy = read('worker/overlay/acestep/api/training.py');
    expect(trainingPy).toContain('os.getenv("ACESTEP_VAE_CHECKPOINT", "vae")');
  });
});
