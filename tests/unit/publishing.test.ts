import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Song } from '../../databases/schema/songs.js';

const mocks = vi.hoisted(() => ({
  getSongById: vi.fn(),
  updateSongSnippet: vi.fn(),
  listTakesBySong: vi.fn(),
  listStemsBySong: vi.fn(),
  getWalletPair: vi.fn(),
  getSongByTitleSlug: vi.fn(),
  readAudio: vi.fn(),
  uploadToR2: vi.fn(),
  deleteFromR2: vi.fn(),
  analyzeHighlight: vi.fn(),
  decodePcm: vi.fn(),
  sliceAndFadePcm: vi.fn(),
  encodeMp3FromPcm: vi.fn(),
  renderSnippetCard: vi.fn(),
}));

vi.mock('../../broker/valkey.js', () => ({
  withJobLock: async (_key: string, fn: () => Promise<unknown>) => fn(),
}));

vi.mock('../../databases/cache.js', () => ({
  cacheGet: vi.fn(async () => null),
  cacheSet: vi.fn(async () => undefined),
  singleFlight: async (_key: string, fn: () => Promise<unknown>) => fn(),
}));

vi.mock('../../databases/songs.js', () => ({
  getSongById: (...args: unknown[]) => mocks.getSongById(...args),
  updateSongSnippet: (...args: unknown[]) => mocks.updateSongSnippet(...args),
  listSongsNeedingSnippet: vi.fn(async () => []),
}));

vi.mock('../../databases/takes.js', () => ({
  listTakesBySong: (...args: unknown[]) => mocks.listTakesBySong(...args),
}));

vi.mock('../../databases/stems.js', () => ({
  listStemsBySong: (...args: unknown[]) => mocks.listStemsBySong(...args),
}));

vi.mock('../../databases/users.js', () => ({
  getWalletPair: (...args: unknown[]) => mocks.getWalletPair(...args),
}));

vi.mock('../../databases/market.js', () => ({
  getSongByTitleSlug: (...args: unknown[]) => mocks.getSongByTitleSlug(...args),
  isPublicInMode: (song: Partial<Song>) => Boolean(song.public),
}));

vi.mock('../../storage/r2.js', () => ({
  readAudio: (...args: unknown[]) => mocks.readAudio(...args),
  uploadToR2: (...args: unknown[]) => mocks.uploadToR2(...args),
}));

vi.mock('../../storage/bucket.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../storage/bucket.js')>();
  return {
    ...actual,
    deleteFromR2: (...args: unknown[]) => mocks.deleteFromR2(...args),
  };
});

vi.mock('../../editing/analysis.js', () => ({
  analyzeHighlight: (...args: unknown[]) => mocks.analyzeHighlight(...args),
}));

vi.mock('../../editing/codec.js', () => ({
  decodePcm: (...args: unknown[]) => mocks.decodePcm(...args),
  sliceAndFadePcm: (...args: unknown[]) => mocks.sliceAndFadePcm(...args),
  encodeMp3FromPcm: (...args: unknown[]) => mocks.encodeMp3FromPcm(...args),
}));

vi.mock('../../snippets/card.js', () => ({
  renderSnippetCard: (...args: unknown[]) => mocks.renderSnippetCard(...args),
}));

import { extractSnippet, snippetSourceHash } from '../../snippets/extract.js';
import { ensureSnippet, resolvePublicCard } from '../../snippets/service.js';

function makeSong(overrides: Partial<Song> = {}): Song {
  return {
    id: 'sng-snippet-test',
    title: 'Neon Pulse',
    version: 1,
    family: 'sng-snippet-test',
    basis: null,
    source: null,
    is_remix: false,
    origin: 'generated',
    parent_chain_song_id: null,
    creator: '0x1111111111111111111111111111111111111111',
    url: 'https://cdn.rawchunks.space/generated/abcdef/0.wav',
    licenses: 10,
    stream_price: 0.02,
    license_price: 5,
    duration: 120,
    tags: ['Electronic'],
    genres: ['Electronic'],
    production: [],
    mood: [],
    vocal: [],
    instruments: [],
    metadata_cid: 'bafy-test-cid',
    image: null,
    video: null,
    snippet: null,
    public: true,
    testnet: 'eip155:84532',
    mainnet: null,
    chain_song_id: { testnet: '7' },
    tx_hash: { testnet: '0xabc' },
    plays: 0,
    likes: 0,
    comments_count: 0,
    last_played_at: null,
    published_at: new Date('2026-06-01T00:00:00.000Z'),
    created_at: new Date('2026-06-01T00:00:00.000Z'),
    ...overrides,
  };
}

describe('extractSnippet & snippet service published-only public CDN enforcement', () => {
  beforeEach(() => {
    vi.resetAllMocks();
    mocks.listTakesBySong.mockResolvedValue([]);
    mocks.listStemsBySong.mockResolvedValue([]);
    mocks.getWalletPair.mockResolvedValue({ nickname: 'jabyl' });
    mocks.getSongByTitleSlug.mockResolvedValue(null);
    mocks.readAudio.mockResolvedValue({ buffer: Buffer.from('RIFFfakewav'), contentType: 'audio/wav' });
    mocks.analyzeHighlight.mockResolvedValue({
      startSec: 32,
      endSec: 50,
      durationSec: 18,
      peaks: Array.from({ length: 64 }, () => 0.5),
    });
    mocks.decodePcm.mockResolvedValue({ sampleRate: 44100, channels: 2, data: new Float32Array(16) });
    mocks.sliceAndFadePcm.mockReturnValue({ sampleRate: 44100, channels: 2, data: new Float32Array(16) });
    mocks.encodeMp3FromPcm.mockResolvedValue(Buffer.from('ID3fake-mp3-bytes'));
    mocks.renderSnippetCard.mockResolvedValue({
      png: Buffer.from('png-bytes'),
      jpg: Buffer.from('jpg-bytes'),
    });
    mocks.uploadToR2.mockImplementation(async (bucket: string, key: string) => {
      const origin = bucket === 'songs' ? 'https://cdn.rawchunks.space' : 'https://pub-3a179a8c0e6548aabadd91de1caee2cf.r2.dev';
      return `${origin}/${key}`;
    });
    mocks.updateSongSnippet.mockResolvedValue(null);
    mocks.deleteFromR2.mockResolvedValue(true);
  });

  it('returns null without reading audio, uploading to R2, or persisting when song is unpublished (public: false)', async () => {
    const draft = makeSong({
      id: 'sng-draft-1',
      public: false,
      metadata_cid: null,
      chain_song_id: null,
      tx_hash: null,
      licenses: null,
      stream_price: null,
      license_price: null,
    });
    mocks.getSongById.mockResolvedValue(draft);

    expect(await extractSnippet(draft.id)).toBeNull();
    expect(await extractSnippet(draft.id, { force: true })).toBeNull();
    expect(await ensureSnippet(draft)).toBeNull();
    expect(await resolvePublicCard({ id: draft.id })).toBeNull();

    expect(mocks.readAudio).not.toHaveBeenCalled();
    expect(mocks.uploadToR2).not.toHaveBeenCalled();
    expect(mocks.updateSongSnippet).not.toHaveBeenCalled();
  });

  it('returns null for minted songs that are not yet public (public: false)', async () => {
    const mintedNotPublic = makeSong({ id: 'sng-minted-private', public: false });
    mocks.getSongById.mockResolvedValue(mintedNotPublic);

    expect(await extractSnippet(mintedNotPublic.id)).toBeNull();
    expect(await ensureSnippet(mintedNotPublic)).toBeNull();
    expect(await resolvePublicCard({ id: mintedNotPublic.id })).toBeNull();
    expect(mocks.uploadToR2).not.toHaveBeenCalled();
    expect(mocks.updateSongSnippet).not.toHaveBeenCalled();
  });

  it('uploads published song snippets strictly to public R2 songs CDN (cdn.rawchunks.space) and never to private versions', async () => {
    const published = makeSong({ id: 'sng-pub-1', public: true });
    mocks.getSongById.mockResolvedValue(published);

    const expectedSource = snippetSourceHash(published);
    const snippet = await extractSnippet(published.id);

    expect(snippet).not.toBeNull();
    expect(snippet!.url).toBe(`https://cdn.rawchunks.space/snippets/sng-pub-1/${expectedSource}.mp3`);
    expect(snippet!.image).toBe(`https://cdn.rawchunks.space/snippets/sng-pub-1/${expectedSource}.jpg`);
    expect(snippet!.source).toBe(expectedSource);

    expect(mocks.uploadToR2).toHaveBeenCalled();
    for (const [bucket, key, _bytes, _ct, cacheControl] of mocks.uploadToR2.mock.calls) {
      expect(bucket).toBe('songs');
      expect(key).toMatch(new RegExp(`^snippets/sng-pub-1/${expectedSource}\\.(mp3|jpg|mp4)$`));
      expect(cacheControl).toBe('public, max-age=31536000, immutable');
    }
    expect(mocks.updateSongSnippet).toHaveBeenCalledWith('sng-pub-1', snippet);
  });
});
