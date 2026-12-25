import { beforeEach, describe, expect, it, vi } from 'vitest';
import { getTableColumns, getTableName } from 'drizzle-orm';
import { getTableConfig } from 'drizzle-orm/pg-core';
import { walletPairs, songs, stems, takes, commits, voices, voiceAdapters, albums, albumSongs, checks, scans, verifications, attestations, revocations, artists, voiceprints, cohort, blobs } from '../../databases/schema/index.js';
const mocks = vi.hoisted(() => ({ userSql: vi.fn(), songSql: vi.fn() }));
vi.mock('../../databases/client.js', () => mocks);
import { runMigrations } from '../../databases/migrate.js';

beforeEach(() => { mocks.userSql.mockReset().mockResolvedValue([]); mocks.songSql.mockReset().mockResolvedValue([]); });
describe('all Drizzle table contracts', () => {
  it('exports the modular database public API without bootstrapping the backend server', async () => {
    const [songsApi, usersApi, takesApi, stemsApi, commitsApi, schemaApi] = await Promise.all([
      import('../../databases/songs.js'),
      import('../../databases/users.js'),
      import('../../databases/takes.js'),
      import('../../databases/stems.js'),
      import('../../databases/commits.js'),
      import('../../databases/schema/index.js'),
    ]);
    const keys = [
      ...Object.keys(songsApi),
      ...Object.keys(usersApi),
      ...Object.keys(takesApi),
      ...Object.keys(stemsApi),
      ...Object.keys(commitsApi),
      ...Object.keys(schemaApi),
    ];
    expect(keys).toEqual(expect.arrayContaining(['createSong', 'getFullSongProject', 'putUserConsent', 'createTake', 'activateTake', 'createStem', 'createCommit', 'walletPairs', 'voices']));
  });
  it.each([songs, stems, takes, commits, voices, checks, scans, verifications, revocations, artists, voiceprints, cohort])('has a primary key and timezone creation timestamp', (table) => {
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
  it.each([[stems, 1], [takes, 3], [commits, 2]])('declares parent foreign keys for %s', (table, count) => {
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
    expect(commits.timeline_snapshot.notNull).toBe(true);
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
    for (const table of ['albums', 'songs', 'album_songs', 'stems', 'takes', 'commits', 'voices', 'checks', 'scans', 'verifications', 'attestations', 'revocations', 'artists', 'voiceprints', 'cohort']) expect(songDdl).toContain(`CREATE TABLE IF NOT EXISTS ${table}`);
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
    expect(ddl.match(/REFERENCES songs\(id\) ON DELETE CASCADE/g)).toHaveLength(8);
    expect(ddl).toContain('REFERENCES albums(id) ON DELETE CASCADE');
    expect(ddl).toContain('REFERENCES stems(id) ON DELETE SET NULL');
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
