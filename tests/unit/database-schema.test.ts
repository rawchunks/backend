import { beforeEach, describe, expect, it, vi } from 'vitest';
import { getTableColumns, getTableName } from 'drizzle-orm';
import { getTableConfig } from 'drizzle-orm/pg-core';
import { walletPairs, songs, stems, takes, snapshots, branches, voices, voiceAdapters, albums, albumSongs, checks, scans, verifications, attestations, revocations, artists, voiceprints, cohort, blobs } from '../../databases/schema/index.js';
const mocks = vi.hoisted(() => ({ userSql: vi.fn(), songSql: vi.fn() }));
vi.mock('../../databases/client.js', () => mocks);
import { consolidateLegacyToDag, runMigrations } from '../../databases/migrate.js';

beforeEach(() => { mocks.userSql.mockReset().mockResolvedValue([]); mocks.songSql.mockReset().mockResolvedValue([]); });
describe('all Drizzle table contracts', () => {
  it('exports the modular database public API without bootstrapping the backend server', async () => {
    const [songsApi, usersApi, takesApi, stemsApi, dagApi, schemaApi] = await Promise.all([
      import('../../databases/songs.js'),
      import('../../databases/users.js'),
      import('../../databases/takes.js'),
      import('../../databases/stems.js'),
      import('../../databases/dag.js'),
      import('../../databases/schema/index.js'),
    ]);
    const keys = [
      ...Object.keys(songsApi),
      ...Object.keys(usersApi),
      ...Object.keys(takesApi),
      ...Object.keys(stemsApi),
      ...Object.keys(dagApi),
      ...Object.keys(schemaApi),
    ];
    expect(keys).toEqual(expect.arrayContaining(['createSong', 'getFullSongProject', 'putUserConsent', 'createTake', 'activateTake', 'createStem', 'commitSnapshot', 'walletPairs', 'voices', 'snapshots', 'branches']));
  });
  it.each([songs, stems, takes, snapshots, branches, voices, checks, scans, verifications, revocations, artists, voiceprints, cohort])('has a primary key and timezone creation timestamp', (table) => {
    const columns = getTableColumns(table);
    expect(Object.values(columns).filter((column) => column.primary)).toHaveLength(1);
    expect(columns.created_at).toMatchObject({ notNull: true, hasDefault: true, withTimezone: true });
  });
  it('makes wallet pairs symmetric and one-to-one across both chain addresses', () => {
    const columns = getTableColumns(walletPairs);
    expect(columns.evm_address).toMatchObject({ notNull: false, isUnique: true });
    expect(columns.svm_address).toMatchObject({ notNull: false, isUnique: true });
    expect(columns.created_at).toMatchObject({ notNull: true, hasDefault: true, withTimezone: true });
  });
  it.each([[stems, 1], [takes, 3], [snapshots, 1], [branches, 1]])('declares parent foreign keys for %s', (table, count) => {
    expect(getTableConfig(table).foreignKeys).toHaveLength(count);
    const songKey = getTableConfig(table).foreignKeys.find((key) => key.reference().columns[0].name === 'song_id')!;
    expect(songKey.onDelete).toBe('cascade');
    expect(getTableName(songKey.reference().foreignTable)).toBe('songs');
  });
  it('sets deleted take stems to null', () => {
    const stemKey = getTableConfig(takes).foreignKeys.find((key) => key.reference().columns[0].name === 'stem_id')!;
    expect(stemKey.onDelete).toBe('set null');
    expect(getTableName(stemKey.reference().foreignTable)).toBe('stems');
  });
  it('retains nullable song duration and stores checkpoint adapters separately', () => {
    expect(songs.duration.notNull).toBe(false); expect(songs.duration.hasDefault).toBe(false);
    expect('url' in voices).toBe(false); expect(voiceAdapters.model.notNull).toBe(true); expect(voices.sample_url.notNull).toBe(false);
  });
  it('declares mixer and take defaults', () => {
    expect(stems.volume.default).toBe(1); expect(stems.pan.default).toBe(0);
    expect(stems.is_muted.default).toBe(false); expect(stems.is_solo.default).toBe(false);
    expect(takes.take_number.default).toBe(1); expect(takes.is_active.default).toBe(false);
  });
  it('declares nullable draft song commerce fields without defaults and required JSON fields', () => {
    expect(songs.version.default).toBe(1);
    expect(songs.licenses.notNull).toBe(false); expect(songs.licenses.hasDefault).toBe(false);
    expect(songs.stream_price.notNull).toBe(false); expect(songs.stream_price.hasDefault).toBe(false);
    expect(songs.license_price.notNull).toBe(false); expect(songs.license_price.hasDefault).toBe(false);
    expect(songs.tags.default).toEqual([]); expect(songs.tags.notNull).toBe(true);
    expect(songs.instruments.default).toEqual([]); expect(songs.instruments.notNull).toBe(true);
    expect('album_id' in songs).toBe(false);
    expect(snapshots.state.notNull).toBe(true);
  });
  it('declares many-to-many album_songs join table with cascade FKs and ordering indexes', () => {
    const config = getTableConfig(albumSongs);
    expect(config.primaryKeys).toHaveLength(1);
    expect(config.primaryKeys[0].columns.map((c) => c.name)).toEqual(['album_id', 'song_id']);
    expect(config.foreignKeys).toHaveLength(2);
    for (const fk of config.foreignKeys) {
      expect(fk.onDelete).toBe('cascade');
    }
    expect(config.foreignKeys.map((fk) => getTableName(fk.reference().foreignTable)).sort()).toEqual(['albums', 'songs']);
    expect(config.indexes.map((idx) => idx.config.name).sort()).toEqual(['album_songs_album_position_idx', 'album_songs_song_idx']);
    expect(albumSongs.position.default).toBe(0);
    expect(albumSongs.added_at).toMatchObject({ notNull: true, hasDefault: true, withTimezone: true });
    expect(getTableName(albums)).toBe('albums');
  });
  it('declares structured song/voice provenance, blob scan fields, pgvector HNSW index, and keeps checks 15-column contract intact', () => {
    expect(songs.origin.default).toBe('generated');
    expect(songs.origin.notNull).toBe(true);
    expect(voices.origin.default).toBe('song');
    expect(voices.origin.notNull).toBe(true);
    expect(voices.verification_id.notNull).toBe(false);
    expect(voices.attestation_id.notNull).toBe(false);
    expect(voices.watermark_code.notNull).toBe(false);
    expect(blobs.scan_status.default).toBe('pending');
    expect(blobs.ai_allowed.default).toBe(false);
    expect(Object.keys(getTableColumns(checks)).sort()).toEqual([
      'audio_hash', 'audio_url', 'completed_at', 'created_at', 'creator',
      'duration_ms', 'error', 'id', 'matches', 'provider_job_id',
      'risk', 'scope', 'score', 'song_id', 'status',
    ]);
    const vpConfig = getTableConfig(voiceprints);
    const hnsw = vpConfig.indexes.find((idx) => idx.config.name === 'voiceprints_embedding_hnsw_idx');
    expect(hnsw?.config.method).toBe('hnsw');
    expect(attestations.signed_at).toMatchObject({ notNull: true, hasDefault: true, withTimezone: true });
    expect(attestations.nonce.isUnique).toBe(true);
  });
});

describe('actual migration SQL emitted to isolated transports', () => {
  it('creates every table in its separate user/song database', async () => {
    await runMigrations();
    const userDdl = mocks.userSql.mock.calls.map(([chunks]) => chunks.join('')).join('\n');
    const songDdl = mocks.songSql.mock.calls.map(([chunks]) => chunks.join('')).join('\n');
    expect(mocks.userSql).toHaveBeenCalledTimes(16); expect(mocks.songSql.mock.calls.length).toBeGreaterThan(8);
    expect(userDdl).toContain('pg_advisory_lock');
    expect(userDdl).toContain('pg_advisory_unlock');
    expect(songDdl).toContain('pg_advisory_lock');
    expect(songDdl).toContain('pg_advisory_unlock');
    expect(userDdl).toContain('CREATE TABLE IF NOT EXISTS public.wallet_pairs');
    expect(userDdl).toContain('DROP TABLE IF EXISTS public.users');
    expect(userDdl).toContain('ADD COLUMN IF NOT EXISTS category TEXT');
    expect(userDdl).toContain('blog_posts_category_check');
    expect(userDdl).toContain('blog_posts_category_scheduled_idx');
    for (const table of ['albums', 'songs', 'album_songs', 'stems', 'takes', 'snapshots', 'branches', 'voices', 'checks', 'scans', 'verifications', 'attestations', 'revocations', 'artists', 'voiceprints', 'cohort']) expect(songDdl).toContain(`CREATE TABLE IF NOT EXISTS ${table}`);
    expect(songDdl).not.toContain('CREATE TABLE IF NOT EXISTS commits');
    expect(songDdl).not.toContain('commits_song_created_idx');
    expect(songDdl).not.toContain('commits_song_id_id_unique');
    expect(songDdl).not.toContain('commits_song_parent_fk');
    expect(songDdl).toContain('CREATE EXTENSION IF NOT EXISTS vector');
    expect(songDdl).toContain('voiceprints_embedding_hnsw_idx');
    expect(songDdl).toContain('attestations_immutable');
    expect(songDdl).toContain('2026_12_songs_origin');
    expect(songDdl).toContain('2026_12_nullify_draft_pricing');
    expect(songDdl).toContain('2026_12_partition_instruments');
    expect(songDdl).toContain('songs_published_pricing_check');
    expect(songDdl).toContain("instruments JSONB DEFAULT '[]'::jsonb NOT NULL");
    expect(songDdl).toContain('album_songs_album_position_idx');
    expect(songDdl).toContain('album_songs_song_idx');
    expect(songDdl).toContain('ALTER TABLE songs DROP COLUMN IF EXISTS album_id');
    expect(songDdl).toContain('CREATE TABLE IF NOT EXISTS song_blobs');
    expect(songDdl).toContain('CREATE INDEX IF NOT EXISTS song_blobs_hash_idx ON song_blobs (hash)');
    expect(songDdl).toContain('INSERT INTO song_blobs (song_id, hash)');
    expect(songDdl).toContain('FROM blobs');
    expect(songDdl).toContain('WHERE song_id IS NOT NULL');
    expect(songDdl).toContain('ON CONFLICT DO NOTHING');
    expect(songDdl.indexOf('INSERT INTO song_blobs (song_id, hash)')).toBeGreaterThan(
      songDdl.indexOf('CREATE INDEX IF NOT EXISTS song_blobs_hash_idx ON song_blobs (hash)'),
    );
    expect(userDdl).not.toContain('CREATE TABLE IF NOT EXISTS songs');
  });
  it('repeated runs emit idempotent CREATE/ADD IF NOT EXISTS statements', async () => {
    await runMigrations();
    const ddl = mocks.songSql.mock.calls.map(([chunks]) => chunks.join(''));
    mocks.songSql.mockClear();
    await runMigrations();
    expect(mocks.songSql.mock.calls.map(([chunks]) => chunks.join(''))).toEqual(ddl);
  });
  it('preserves cascade and set-null actions in emitted DDL', async () => {
    await runMigrations();
    const ddl = mocks.songSql.mock.calls.map(([chunks]) => chunks.join('')).join('\n');
    expect(ddl.match(/REFERENCES songs\(id\) ON DELETE CASCADE/g)).toHaveLength(7);
    expect(ddl).toContain('REFERENCES albums(id) ON DELETE CASCADE');
    expect(ddl).toContain('REFERENCES stems(id) ON DELETE SET NULL');
  });
  it('consolidateLegacyToDag guards legacy commits lookup via to_regclass and backfills snapshots/branches/lanes on fresh DBs without commits table', async () => {
    mocks.songSql.mockImplementation(async (chunks: TemplateStringsArray) => {
      const q = chunks.join('');
      if (q.includes('FROM songs s')) {
        return [{ id: 'sng-1', creator: '0x1111111111111111111111111111111111111111', title: 'Fresh Song', url: 'https://cdn.example/a.wav', duration: 90 }];
      }
      if (q.includes("to_regclass('public.commits')")) {
        return [{ rel: null }];
      }
      if (q.includes('FROM stems')) {
        return [{ id: 'stm-1', song_id: 'sng-1', name: 'vocals', url: 'https://cdn.example/vox.flac', waveform_peaks_url: null, volume: 1, pan: 0, is_muted: false, is_solo: false }];
      }
      if (q.includes('INSERT INTO snapshots') || q.includes('INSERT INTO branches') || q.includes('INSERT INTO lanes')) {
        return [{ id: 'ok' }];
      }
      return [];
    });
    const summary = await consolidateLegacyToDag();
    expect(summary).toEqual({ migratedSongs: 1, createdBranches: 1, createdSnapshots: 1, createdLanes: 1 });
    const queries = mocks.songSql.mock.calls.map(([chunks]) => chunks.join(''));
    expect(queries.some((q) => q.includes("to_regclass('public.commits')"))).toBe(true);
    expect(queries.some((q) => q.includes('FROM commits'))).toBe(false);
  });
  it('stops all subsequent migrations when the first user database call fails', async () => {
    mocks.userSql.mockRejectedValueOnce(new Error('user migration failed'));
    await expect(runMigrations()).rejects.toThrow('user migration failed');
    expect(mocks.userSql).toHaveBeenCalledTimes(1); expect(mocks.songSql).not.toHaveBeenCalled();
  });
  it('propagates song migration failures and stops later table creation', async () => {
    mocks.songSql.mockRejectedValueOnce(new Error('song migration failed'));
    await expect(runMigrations()).rejects.toThrow('song migration failed');
    expect(mocks.userSql).toHaveBeenCalledTimes(16); expect(mocks.songSql).toHaveBeenCalledTimes(1);
  });
});
