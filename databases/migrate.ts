import { blake3 } from '@noble/hashes/blake3.js';
import { userSql, songSql } from './client.js';
import { NON_GENRE_SLUGS, partitionSongTags } from '../options/tags.js';
import { STARTER_SONG_ID } from './starter.js';

async function migrateUsers(): Promise<void> {
  console.log('Migrating User Database...');
  await userSql`
    CREATE TABLE IF NOT EXISTS public.wallet_pairs (
      evm_address TEXT UNIQUE,
      svm_address TEXT UNIQUE,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      consented_at TIMESTAMPTZ,
      consent_version TEXT,
      consent_signature TEXT,
      consent_message TEXT,
      consent_metadata JSONB,
      nickname TEXT,
      avatar TEXT,
      bio TEXT,
      banner TEXT,
      socials JSONB DEFAULT '[]'::jsonb NOT NULL,
      guides_seen JSONB DEFAULT '[]'::jsonb NOT NULL,
      is_admin BOOLEAN DEFAULT FALSE NOT NULL,
      is_writer BOOLEAN DEFAULT FALSE NOT NULL,
      is_creator BOOLEAN DEFAULT FALSE NOT NULL
    );
  `;
  await userSql`DROP TABLE IF EXISTS public.users;`;
  await userSql`ALTER TABLE public.wallet_pairs ADD COLUMN IF NOT EXISTS nickname TEXT, ADD COLUMN IF NOT EXISTS avatar TEXT, ADD COLUMN IF NOT EXISTS bio TEXT, ADD COLUMN IF NOT EXISTS banner TEXT, ADD COLUMN IF NOT EXISTS socials JSONB DEFAULT '[]'::jsonb NOT NULL, ADD COLUMN IF NOT EXISTS guides_seen JSONB DEFAULT '[]'::jsonb NOT NULL, ADD COLUMN IF NOT EXISTS is_admin BOOLEAN DEFAULT FALSE NOT NULL, ADD COLUMN IF NOT EXISTS is_writer BOOLEAN DEFAULT FALSE NOT NULL, ADD COLUMN IF NOT EXISTS is_creator BOOLEAN DEFAULT FALSE NOT NULL;`;
  await userSql`UPDATE public.wallet_pairs SET svm_address = NULL WHERE svm_address LIKE 'svm_pending_%';`;
  await userSql`
    DO $$ BEGIN
      IF EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'wallet_pairs_pkey' AND conrelid = 'public.wallet_pairs'::regclass
      ) THEN
        ALTER TABLE public.wallet_pairs DROP CONSTRAINT wallet_pairs_pkey;
      END IF;
      ALTER TABLE public.wallet_pairs ALTER COLUMN evm_address DROP NOT NULL;
      ALTER TABLE public.wallet_pairs ALTER COLUMN svm_address DROP NOT NULL;
      IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'wallet_pairs_evm_address_key' AND conrelid = 'public.wallet_pairs'::regclass
      ) THEN
        ALTER TABLE public.wallet_pairs ADD CONSTRAINT wallet_pairs_evm_address_key UNIQUE (evm_address);
      END IF;
      IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'wallet_pairs_svm_address_key' AND conrelid = 'public.wallet_pairs'::regclass
      ) THEN
        ALTER TABLE public.wallet_pairs ADD CONSTRAINT wallet_pairs_svm_address_key UNIQUE (svm_address);
      END IF;
      IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'wallet_pairs_address_present_check' AND conrelid = 'public.wallet_pairs'::regclass
      ) THEN
        ALTER TABLE public.wallet_pairs ADD CONSTRAINT wallet_pairs_address_present_check CHECK (evm_address IS NOT NULL OR svm_address IS NOT NULL);
      END IF;
    END $$;
  `;
  await userSql`
    CREATE TABLE IF NOT EXISTS follows (
      follower_address TEXT NOT NULL,
      creator_address TEXT NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      PRIMARY KEY (follower_address, creator_address)
    );
  `;
  await userSql`CREATE INDEX IF NOT EXISTS follows_creator_idx ON follows (creator_address, created_at DESC);`;
  await userSql`CREATE INDEX IF NOT EXISTS follows_follower_idx ON follows (follower_address, created_at DESC);`;
  await userSql`
    CREATE TABLE IF NOT EXISTS public.blog_posts (
      id TEXT PRIMARY KEY,
      slug TEXT UNIQUE NOT NULL,
      title TEXT NOT NULL,
      description TEXT NOT NULL,
      tldr TEXT DEFAULT '' NOT NULL,
      body TEXT DEFAULT '' NOT NULL,
      cover TEXT,
      cover_alt TEXT,
      tags JSONB DEFAULT '[]'::jsonb NOT NULL,
      featured BOOLEAN DEFAULT FALSE NOT NULL,
      track TEXT,
      faqs JSONB DEFAULT '[]'::jsonb NOT NULL,
      canonical TEXT,
      category TEXT,
      scheduled_at TIMESTAMPTZ,
      video TEXT,
      status TEXT DEFAULT 'draft' NOT NULL CHECK (status IN ('draft', 'published')),
      author_address TEXT NOT NULL,
      published_at TIMESTAMPTZ,
      updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;
  await userSql`
    ALTER TABLE public.blog_posts
      ADD COLUMN IF NOT EXISTS category TEXT,
      ADD COLUMN IF NOT EXISTS scheduled_at TIMESTAMPTZ,
      ADD COLUMN IF NOT EXISTS video TEXT;
  `;
  await userSql`
    DO $$ BEGIN
      IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'blog_posts_category_check' AND conrelid = 'public.blog_posts'::regclass
      ) THEN
        ALTER TABLE public.blog_posts
          ADD CONSTRAINT blog_posts_category_check
          CHECK (category IS NULL OR category IN ('oped', 'research', 'devlog', 'feature', 'community', 'release'));
      END IF;
    END $$;
  `;
  await userSql`CREATE INDEX IF NOT EXISTS blog_posts_status_published_idx ON public.blog_posts (status, published_at DESC NULLS LAST);`;
  await userSql`CREATE INDEX IF NOT EXISTS blog_posts_category_scheduled_idx ON public.blog_posts (category, scheduled_at, published_at DESC NULLS LAST) WHERE status = 'published';`;
  await userSql`CREATE INDEX IF NOT EXISTS blog_posts_author_idx ON public.blog_posts (author_address);`;
  console.log('✓ User database schema verified (wallet_pairs, follows, blog_posts).');
}

async function migrateCatalog(): Promise<void> {
  console.log('Migrating Song Database (songs, stems, takes)...');
  await songSql`
    CREATE TABLE IF NOT EXISTS albums (
      id TEXT PRIMARY KEY,
      title TEXT NOT NULL,
      creator TEXT NOT NULL,
      description TEXT,
      concept TEXT,
      genre TEXT,
      cover TEXT,
      gallery JSONB DEFAULT '[]'::jsonb NOT NULL,
      release_config JSONB DEFAULT '{}'::jsonb NOT NULL,
      public BOOLEAN DEFAULT FALSE NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS albums_creator_created_idx ON albums (creator, created_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS albums_public_created_idx ON albums (created_at DESC) WHERE public = true;`;
  await songSql`
    CREATE TABLE IF NOT EXISTS songs (
      id TEXT PRIMARY KEY,
      title TEXT NOT NULL,
      version INTEGER DEFAULT 1 NOT NULL,
      family TEXT,
      basis TEXT,
      source TEXT,
      is_remix BOOLEAN DEFAULT FALSE NOT NULL,
      origin TEXT DEFAULT 'generated' NOT NULL,
      parent_chain_song_id TEXT,
      creator TEXT NOT NULL,
      url TEXT NOT NULL,
      licenses INTEGER,
      stream_price REAL,
      license_price REAL,
      duration REAL,
      tags JSONB DEFAULT '[]'::jsonb NOT NULL,
      genres JSONB DEFAULT '[]'::jsonb NOT NULL,
      production JSONB DEFAULT '[]'::jsonb NOT NULL,
      mood JSONB DEFAULT '[]'::jsonb NOT NULL,
      vocal JSONB DEFAULT '[]'::jsonb NOT NULL,
      instruments JSONB DEFAULT '[]'::jsonb NOT NULL,
      metadata_cid TEXT,
      image TEXT,
      video TEXT,
      snippet JSONB,
      public BOOLEAN DEFAULT FALSE NOT NULL,
      testnet TEXT,
      mainnet TEXT,
      chain_song_id JSONB,
      tx_hash JSONB,
      plays INTEGER DEFAULT 0 NOT NULL,
      likes INTEGER DEFAULT 0 NOT NULL,
      comments_count INTEGER DEFAULT 0 NOT NULL,
      last_played_at TIMESTAMPTZ,
      published_at TIMESTAMPTZ,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;

  await songSql`
    CREATE TABLE IF NOT EXISTS album_songs (
      album_id TEXT NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
      song_id TEXT NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
      position INTEGER NOT NULL DEFAULT 0,
      added_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      PRIMARY KEY (album_id, song_id)
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS album_songs_album_position_idx ON album_songs (album_id, position);`;
  await songSql`CREATE INDEX IF NOT EXISTS album_songs_song_idx ON album_songs (song_id);`;
  await songSql`
    DO $$ BEGIN
      IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'songs'
          AND column_name = 'album_id'
      ) THEN
        INSERT INTO album_songs (album_id, song_id, position, added_at)
        SELECT
          s.album_id,
          s.id,
          (ROW_NUMBER() OVER (PARTITION BY s.album_id ORDER BY s.created_at ASC, s.id ASC) - 1)::integer,
          s.created_at
        FROM songs s
        JOIN albums a ON a.id = s.album_id
        WHERE s.album_id IS NOT NULL
        ON CONFLICT (album_id, song_id) DO NOTHING;

        ALTER TABLE songs DROP COLUMN IF EXISTS album_id;
      END IF;
    END $$;
  `;

  await songSql`
    CREATE TABLE IF NOT EXISTS comments (
      id TEXT PRIMARY KEY,
      song_id TEXT NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
      author TEXT NOT NULL,
      body TEXT NOT NULL CHECK (char_length(body) BETWEEN 1 AND 280),
      timestamp_sec REAL DEFAULT 0 NOT NULL CHECK (timestamp_sec >= 0 AND timestamp_sec < 'Infinity'::real),
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS comments_song_timestamp_idx ON comments (song_id, timestamp_sec ASC);`;
  await songSql`CREATE INDEX IF NOT EXISTS comments_author_idx ON comments (author);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS likes (
      song_id TEXT NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
      user_address TEXT NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      PRIMARY KEY (song_id, user_address)
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS likes_user_created_idx ON likes (user_address, created_at DESC);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS song_earnings (
      id TEXT PRIMARY KEY,
      song_id TEXT NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
      creator TEXT NOT NULL,
      network TEXT NOT NULL,
      kind TEXT NOT NULL CHECK (kind IN ('license', 'stream')),
      gross_atomics BIGINT DEFAULT 0 NOT NULL,
      creator_atomics BIGINT DEFAULT 0 NOT NULL,
      streamed_ms BIGINT DEFAULT 0 NOT NULL,
      tx_hash TEXT,
      payer TEXT,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;
  await songSql`ALTER TABLE song_earnings ADD COLUMN IF NOT EXISTS streamed_ms BIGINT DEFAULT 0 NOT NULL;`;
  await songSql`CREATE INDEX IF NOT EXISTS song_earnings_song_idx ON song_earnings (song_id);`;
  await songSql`CREATE INDEX IF NOT EXISTS song_earnings_creator_idx ON song_earnings (creator, network);`;
  await songSql`CREATE INDEX IF NOT EXISTS song_earnings_created_idx ON song_earnings (created_at DESC);`;

  // Deduplicate x402 rows where a credit hold row already recorded the exact same on-chain settlement tx_hash
  await songSql`
    DELETE FROM song_earnings a
    USING song_earnings b
    WHERE a.song_id = b.song_id
      AND a.tx_hash IS NOT NULL
      AND a.tx_hash = b.tx_hash
      AND a.id LIKE 'x402:%'
      AND b.id LIKE 'crd:%';
  `;

  // Deduplicate historical per-remix-draft license rows keeping 1 row per (song_id, network, licensee)
  await songSql`
    DELETE FROM song_earnings a
    USING song_earnings b
    WHERE a.kind = 'license'
      AND b.kind = 'license'
      AND a.id LIKE 'lic:%'
      AND b.id LIKE 'lic:%'
      AND a.song_id = b.song_id
      AND a.network = b.network
      AND a.payer IS NOT NULL
      AND b.payer IS NOT NULL
      AND LOWER(a.payer) = LOWER(b.payer)
      AND (
        a.created_at > b.created_at
        OR (a.created_at = b.created_at AND a.id > b.id)
      );
  `;

  // Backfill exact streamed_ms on stream earnings from gross_atomics and song stream_price (atomics per 60,000 ms)
  await songSql`
    UPDATE song_earnings se
    SET streamed_ms = LEAST(
      GREATEST(COALESCE(s.duration, 180) * 1000, 60000)::bigint,
      GREATEST(
        1,
        ROUND((se.gross_atomics::numeric * 60000.0) / GREATEST(s.stream_price * 1000000.0, 1.0))
      )::bigint
    )
    FROM songs s
    WHERE se.song_id = s.id
      AND se.kind = 'stream'
      AND se.streamed_ms = 0
      AND se.gross_atomics > 0
      AND s.stream_price IS NOT NULL
      AND s.stream_price > 0;
  `;

  await songSql`
    CREATE TABLE IF NOT EXISTS playlists (
      id TEXT PRIMARY KEY,
      title TEXT NOT NULL,
      creator TEXT NOT NULL,
      description TEXT,
      cover TEXT,
      song_ids JSONB DEFAULT '[]'::jsonb NOT NULL,
      public BOOLEAN DEFAULT FALSE NOT NULL,
      plays INTEGER DEFAULT 0 NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;
  await songSql`ALTER TABLE playlists ALTER COLUMN public SET DEFAULT FALSE;`;

  await songSql`
    CREATE TABLE IF NOT EXISTS genre_covers (
      slug TEXT PRIMARY KEY,
      label TEXT NOT NULL,
      image_url TEXT,
      status TEXT DEFAULT 'pending' NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;
  await songSql`
    INSERT INTO genre_covers (slug, label, image_url, status)
    VALUES
      ('acid-techno', 'acid-techno', '/genres/acid-techno.jpeg', 'ready'),
      ('airy-lead-vocals', 'airy-lead-vocals', '/genres/airy-lead-vocals.jpeg', 'ready'),
      ('cinematic-strings', 'cinematic-strings', '/genres/cinematic-strings.jpeg', 'ready'),
      ('crisp-acoustic-drums', 'crisp-acoustic-drums', '/genres/crisp-acoustic-drums.jpeg', 'ready'),
      ('electronic', 'electronic', '/genres/electronic.jpeg', 'ready'),
      ('funky-electric-guitar', 'funky-electric-guitar', '/genres/funky-electric-guitar.jpeg', 'ready'),
      ('lo-fi-tape-saturation', 'lo-fi-tape-saturation', '/genres/lo-fi-tape-saturation.jpeg', 'ready'),
      ('lush-backing-harmonies', 'lush-backing-harmonies', '/genres/lush-backing-harmonies.jpeg', 'ready'),
      ('neural-glitch', 'neural-glitch', '/genres/neural-glitch.jpeg', 'ready'),
      ('punchy-808-bass', 'punchy-808-bass', '/genres/punchy-808-bass.jpeg', 'ready'),
      ('rock', 'rock', '/genres/rock.jpeg', 'ready'),
      ('warm-analog-synth', 'warm-analog-synth', '/genres/warm-analog-synth.jpeg', 'ready')
    ON CONFLICT (slug) DO NOTHING;
  `;

  await songSql`
    CREATE TABLE IF NOT EXISTS schema_migrations (
      id TEXT PRIMARY KEY,
      applied_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;

  const tagMigrationDone = await songSql`
    SELECT id FROM schema_migrations WHERE id = '2026_05_partition_song_tags' LIMIT 1;
  `;
  if (tagMigrationDone.length === 0) {
    const existingSongs = await songSql`
      SELECT id, tags, genres, production, mood, vocal FROM songs;
    `;
    for (const row of existingSongs) {
      const rawTags = Array.isArray(row.tags) ? row.tags : [];
      const rawGenres = Array.isArray(row.genres) ? row.genres : [];
      const rawProduction = Array.isArray(row.production) ? row.production : [];
      const rawMood = Array.isArray(row.mood) ? row.mood : [];
      const rawVocal = Array.isArray(row.vocal) ? row.vocal : [];
      const partitioned = partitionSongTags({
        genres: rawGenres,
        production: rawProduction,
        mood: rawMood,
        vocal: rawVocal,
        tags: rawTags,
      });
      const nextTagsJson = JSON.stringify(partitioned.genres);
      const nextGenresJson = JSON.stringify(partitioned.genres);
      const nextProductionJson = JSON.stringify(partitioned.production);
      const nextMoodJson = JSON.stringify(partitioned.mood);
      const nextVocalJson = JSON.stringify(partitioned.vocal);
      if (
        JSON.stringify(rawTags) !== nextTagsJson ||
        JSON.stringify(rawGenres) !== nextGenresJson ||
        JSON.stringify(rawProduction) !== nextProductionJson ||
        JSON.stringify(rawMood) !== nextMoodJson ||
        JSON.stringify(rawVocal) !== nextVocalJson
      ) {
        await songSql`
          UPDATE songs
          SET
            tags = ${nextTagsJson}::jsonb,
            genres = ${nextGenresJson}::jsonb,
            production = ${nextProductionJson}::jsonb,
            mood = ${nextMoodJson}::jsonb,
            vocal = ${nextVocalJson}::jsonb
          WHERE id = ${row.id};
        `;
      }
    }

    const nonGenreSlugs = Array.from(NON_GENRE_SLUGS);
    if (nonGenreSlugs.length > 0) {
      await songSql`DELETE FROM genre_covers WHERE slug = ANY(${nonGenreSlugs});`;
    }

    await songSql`
      INSERT INTO schema_migrations (id) VALUES ('2026_05_partition_song_tags')
      ON CONFLICT (id) DO NOTHING;
    `;
  }

  await songSql`ALTER TABLE songs ADD COLUMN IF NOT EXISTS origin TEXT DEFAULT 'generated' NOT NULL;`;
  await songSql`
    DO $$ BEGIN
      IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'songs_origin_check' AND conrelid = 'songs'::regclass
      ) THEN
        ALTER TABLE songs ADD CONSTRAINT songs_origin_check CHECK (origin IN ('generated', 'starter', 'remix'));
      END IF;
    END $$;
  `;

  const originMigrationDone = await songSql`
    SELECT id FROM schema_migrations WHERE id = '2026_12_songs_origin' LIMIT 1;
  `;
  if (originMigrationDone.length === 0) {
    await songSql`
      UPDATE songs
      SET origin = 'remix'
      WHERE (is_remix = true OR source IS NOT NULL)
        AND origin <> 'remix';
    `;
    await songSql`
      UPDATE songs
      SET origin = 'starter'
      WHERE id <> ${STARTER_SONG_ID}
        AND origin = 'generated'
        AND url = (SELECT url FROM songs WHERE id = ${STARTER_SONG_ID} LIMIT 1);
    `;
    await songSql`
      INSERT INTO schema_migrations (id) VALUES ('2026_12_songs_origin')
      ON CONFLICT (id) DO NOTHING;
    `;
  }

  await songSql`
    ALTER TABLE songs
      ALTER COLUMN licenses DROP NOT NULL,
      ALTER COLUMN licenses DROP DEFAULT,
      ALTER COLUMN stream_price DROP NOT NULL,
      ALTER COLUMN stream_price DROP DEFAULT,
      ALTER COLUMN license_price DROP NOT NULL,
      ALTER COLUMN license_price DROP DEFAULT;
  `;
  await songSql`ALTER TABLE songs ADD COLUMN IF NOT EXISTS instruments JSONB DEFAULT '[]'::jsonb NOT NULL;`;

  const draftPricingMigrationDone = await songSql`
    SELECT id FROM schema_migrations WHERE id = '2026_12_nullify_draft_pricing' LIMIT 1;
  `;
  if (draftPricingMigrationDone.length === 0) {
    await songSql`ALTER TABLE songs DROP CONSTRAINT IF EXISTS songs_values_check;`;
    await songSql`ALTER TABLE songs DROP CONSTRAINT IF EXISTS songs_published_pricing_check;`;
    await songSql`
      UPDATE songs
      SET licenses = NULL, stream_price = NULL, license_price = NULL
      WHERE public = false
        AND NULLIF(TRIM(metadata_cid), '') IS NULL
        AND (chain_song_id IS NULL OR jsonb_strip_nulls(chain_song_id) = '{}'::jsonb)
        AND (tx_hash IS NULL OR jsonb_strip_nulls(tx_hash) = '{}'::jsonb);
    `;
    await songSql`
      UPDATE songs
      SET licenses = 0, license_price = 0
      WHERE (is_remix = true OR source IS NOT NULL)
        AND (
          public = true
          OR NULLIF(TRIM(metadata_cid), '') IS NOT NULL
          OR (chain_song_id IS NOT NULL AND jsonb_strip_nulls(chain_song_id) <> '{}'::jsonb)
          OR (tx_hash IS NOT NULL AND jsonb_strip_nulls(tx_hash) <> '{}'::jsonb)
        )
        AND (licenses IS DISTINCT FROM 0 OR license_price IS DISTINCT FROM 0);
    `;
    await songSql`
      INSERT INTO schema_migrations (id) VALUES ('2026_12_nullify_draft_pricing')
      ON CONFLICT (id) DO NOTHING;
    `;
  }

  await songSql`
    DO $$ BEGIN
      ALTER TABLE songs DROP CONSTRAINT IF EXISTS songs_values_check;
      ALTER TABLE songs ADD CONSTRAINT songs_values_check CHECK (
        version > 0
        AND (licenses IS NULL OR licenses >= 0)
        AND (stream_price IS NULL OR (stream_price >= 0 AND stream_price < 'Infinity'::real))
        AND (license_price IS NULL OR (license_price >= 0 AND license_price < 'Infinity'::real))
        AND (duration IS NULL OR (duration >= 0 AND duration < 'Infinity'::real))
      );
      ALTER TABLE songs DROP CONSTRAINT IF EXISTS songs_published_pricing_check;
      ALTER TABLE songs ADD CONSTRAINT songs_published_pricing_check CHECK (
        (
          NOT (
            public = true
            OR NULLIF(TRIM(metadata_cid), '') IS NOT NULL
            OR (chain_song_id IS NOT NULL AND jsonb_strip_nulls(chain_song_id) <> '{}'::jsonb)
            OR (tx_hash IS NOT NULL AND jsonb_strip_nulls(tx_hash) <> '{}'::jsonb)
          )
          AND licenses IS NULL
          AND stream_price IS NULL
          AND license_price IS NULL
        )
        OR (
          (
            public = true
            OR NULLIF(TRIM(metadata_cid), '') IS NOT NULL
            OR (chain_song_id IS NOT NULL AND jsonb_strip_nulls(chain_song_id) <> '{}'::jsonb)
            OR (tx_hash IS NOT NULL AND jsonb_strip_nulls(tx_hash) <> '{}'::jsonb)
          )
          AND licenses IS NOT NULL
          AND stream_price IS NOT NULL
          AND license_price IS NOT NULL
          AND ((NOT is_remix AND source IS NULL) OR (licenses = 0 AND license_price = 0))
        )
      );
    END $$;
  `;

  const instrumentsMigrationDone = await songSql`
    SELECT id FROM schema_migrations WHERE id = '2026_12_partition_instruments' LIMIT 1;
  `;
  if (instrumentsMigrationDone.length === 0) {
    const existingSongs = await songSql`
      SELECT id, tags, genres, production, mood, vocal, instruments FROM songs;
    `;
    for (const row of existingSongs) {
      const rawTags = Array.isArray(row.tags) ? row.tags : [];
      const rawGenres = Array.isArray(row.genres) ? row.genres : [];
      const rawProduction = Array.isArray(row.production) ? row.production : [];
      const rawMood = Array.isArray(row.mood) ? row.mood : [];
      const rawVocal = Array.isArray(row.vocal) ? row.vocal : [];
      const rawInstruments = Array.isArray(row.instruments) ? row.instruments : [];
      const partitioned = partitionSongTags({
        genres: rawGenres,
        production: rawProduction,
        mood: rawMood,
        vocal: rawVocal,
        instruments: rawInstruments,
        tags: rawTags,
      });
      const nextTagsJson = JSON.stringify(partitioned.genres);
      const nextGenresJson = JSON.stringify(partitioned.genres);
      const nextProductionJson = JSON.stringify(partitioned.production);
      const nextMoodJson = JSON.stringify(partitioned.mood);
      const nextVocalJson = JSON.stringify(partitioned.vocal);
      const nextInstrumentsJson = JSON.stringify(partitioned.instruments);
      if (
        JSON.stringify(rawTags) !== nextTagsJson ||
        JSON.stringify(rawGenres) !== nextGenresJson ||
        JSON.stringify(rawProduction) !== nextProductionJson ||
        JSON.stringify(rawMood) !== nextMoodJson ||
        JSON.stringify(rawVocal) !== nextVocalJson ||
        JSON.stringify(rawInstruments) !== nextInstrumentsJson
      ) {
        await songSql`
          UPDATE songs
          SET
            tags = ${nextTagsJson}::jsonb,
            genres = ${nextGenresJson}::jsonb,
            production = ${nextProductionJson}::jsonb,
            mood = ${nextMoodJson}::jsonb,
            vocal = ${nextVocalJson}::jsonb,
            instruments = ${nextInstrumentsJson}::jsonb
          WHERE id = ${row.id};
        `;
      }
    }

    const nonGenreSlugs = Array.from(NON_GENRE_SLUGS);
    if (nonGenreSlugs.length > 0) {
      await songSql`DELETE FROM genre_covers WHERE slug = ANY(${nonGenreSlugs});`;
    }

    await songSql`
      INSERT INTO schema_migrations (id) VALUES ('2026_12_partition_instruments')
      ON CONFLICT (id) DO NOTHING;
    `;
  }
}

async function migrateStudio(): Promise<void> {
  await songSql`
    CREATE TABLE IF NOT EXISTS stems (
      id TEXT PRIMARY KEY,
      song_id TEXT NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
      name TEXT NOT NULL,
      url TEXT NOT NULL,
      waveform_peaks_url TEXT,
      volume REAL DEFAULT 1.0 NOT NULL,
      pan REAL DEFAULT 0.0 NOT NULL,
      is_muted BOOLEAN DEFAULT FALSE NOT NULL,
      is_solo BOOLEAN DEFAULT FALSE NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;

  await songSql`
    CREATE TABLE IF NOT EXISTS takes (
      id TEXT PRIMARY KEY,
      song_id TEXT NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
      stem_id TEXT REFERENCES stems(id) ON DELETE SET NULL,
      take_number INTEGER DEFAULT 1 NOT NULL,
      model TEXT NOT NULL,
      task TEXT NOT NULL,
      prompt TEXT,
      lyrics TEXT,
      editing_start REAL,
      editing_end REAL,
      url TEXT NOT NULL,
      waveform_url TEXT,
      is_active BOOLEAN DEFAULT FALSE NOT NULL,
      seed BIGINT,
      provenance JSONB,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;
  await songSql`ALTER TABLE takes ADD COLUMN IF NOT EXISTS provenance JSONB;`;

  await songSql`
    CREATE TABLE IF NOT EXISTS voices (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      creator TEXT NOT NULL,
      sample_url TEXT,
      hash TEXT,
      source_song_id TEXT,
      canonical_id TEXT,
      task_id TEXT,
      metadata JSONB DEFAULT '{}'::jsonb NOT NULL,
      training_group TEXT NOT NULL,
      error TEXT,
      status TEXT DEFAULT 'saved' NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;
  // Repair older installations as well as new CREATE TABLE definitions.
  await songSql`ALTER TABLE songs ALTER COLUMN duration DROP NOT NULL, ALTER COLUMN duration DROP DEFAULT;`;
  await songSql`ALTER TABLE songs ADD COLUMN IF NOT EXISTS video TEXT;`;
  await songSql`ALTER TABLE songs ADD COLUMN IF NOT EXISTS snippet JSONB;`;
  await songSql`ALTER TABLE voices ADD COLUMN IF NOT EXISTS sample_url TEXT, ADD COLUMN IF NOT EXISTS hash TEXT, ADD COLUMN IF NOT EXISTS source_song_id TEXT, ADD COLUMN IF NOT EXISTS canonical_id TEXT, ADD COLUMN IF NOT EXISTS task_id TEXT, ADD COLUMN IF NOT EXISTS metadata JSONB DEFAULT '{}'::jsonb NOT NULL, ADD COLUMN IF NOT EXISTS training_group TEXT, ADD COLUMN IF NOT EXISTS error TEXT;`;
  await songSql`
    DO $$ BEGIN
      -- A legacy weights URL has no checkpoint or settings identity. Preserve it
      -- for explicit inventory repair; never silently drop a nonempty value.
      IF EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' AND table_name = 'voices' AND column_name = 'url') THEN
        IF EXISTS (SELECT 1 FROM voices WHERE nullif(trim(url), '') IS NOT NULL) THEN
          RAISE EXCEPTION 'Legacy voice adapter URLs require explicit inventory migration before removing voices.url';
        END IF;
        ALTER TABLE voices DROP COLUMN url;
      END IF;
      ALTER TABLE voices DROP CONSTRAINT IF EXISTS voices_status_check;
      UPDATE voices SET training_group = 'vg-' || id WHERE training_group IS NULL;
      ALTER TABLE voices ALTER COLUMN training_group SET NOT NULL;
      ALTER TABLE voices ALTER COLUMN status SET DEFAULT 'saved';
      ALTER TABLE voices ADD CONSTRAINT voices_status_check CHECK (status IN ('saved', 'extracting', 'queued', 'training', 'ready', 'error'));
    END $$;
  `;
  await songSql`
    CREATE TABLE IF NOT EXISTS voice_adapters (
      id TEXT PRIMARY KEY,
      training_group TEXT NOT NULL,
      model TEXT NOT NULL,
      checkpoint_fingerprint TEXT NOT NULL,
      settings JSONB NOT NULL,
      settings_digest TEXT NOT NULL,
      task_id TEXT NOT NULL UNIQUE,
      execution_name TEXT,
      progress_epoch INTEGER,
      total_epochs INTEGER,
      status TEXT DEFAULT 'queued' NOT NULL,
      artifact_url TEXT,
      artifact_digest TEXT,
      index_key TEXT,
      metrics JSONB DEFAULT '{}'::jsonb NOT NULL,
      error TEXT,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT voice_adapters_status_check CHECK (status IN ('queued', 'training', 'ready', 'error')),
      CONSTRAINT voice_adapters_digest_check CHECK (settings_digest ~ '^[a-f0-9]{64}$' AND (artifact_digest IS NULL OR artifact_digest ~ '^[a-f0-9]{64}$')),
      CONSTRAINT voice_adapters_progress_check CHECK ((progress_epoch IS NULL OR progress_epoch >= 0) AND (total_epochs IS NULL OR total_epochs >= 1)),
      CONSTRAINT voice_adapters_ready_check CHECK (status <> 'ready' OR (nullif(trim(artifact_url), '') IS NOT NULL AND artifact_digest IS NOT NULL))
    );
  `;
  await songSql`
    ALTER TABLE voice_adapters
      ADD COLUMN IF NOT EXISTS execution_name TEXT,
      ADD COLUMN IF NOT EXISTS progress_epoch INTEGER,
      ADD COLUMN IF NOT EXISTS total_epochs INTEGER,
      ADD COLUMN IF NOT EXISTS index_key TEXT;
  `;
  await songSql`
    DO $$ BEGIN
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'voice_adapters_progress_check' AND conrelid = 'voice_adapters'::regclass) THEN
        ALTER TABLE voice_adapters ADD CONSTRAINT voice_adapters_progress_check CHECK ((progress_epoch IS NULL OR progress_epoch >= 0) AND (total_epochs IS NULL OR total_epochs >= 1));
      END IF;
    END $$;
  `;
  await songSql`
    UPDATE voices voice SET status = CASE WHEN nullif(trim(voice.sample_url), '') IS NOT NULL THEN 'saved' ELSE 'error' END,
      error = CASE WHEN nullif(trim(voice.sample_url), '') IS NULL THEN coalesce(voice.error, 'Voice has no saved sample') ELSE NULL END
    WHERE voice.status = 'ready' AND NOT EXISTS (
      SELECT 1 FROM voice_adapters a WHERE a.training_group = voice.training_group AND a.model = 'hsvc-48k' AND a.status = 'ready' AND nullif(trim(a.artifact_url), '') IS NOT NULL AND a.artifact_digest ~ '^[a-f0-9]{64}$'
    );
  `;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS voice_adapters_identity_idx ON voice_adapters (training_group, model, checkpoint_fingerprint, settings_digest);`;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS voice_adapters_task_idx ON voice_adapters (task_id);`;
  await songSql`CREATE INDEX IF NOT EXISTS voice_adapters_group_idx ON voice_adapters (training_group);`;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS voices_owner_hash_idx ON voices (creator, hash) WHERE canonical_id IS NULL AND hash IS NOT NULL;`;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS voices_id_creator_idx ON voices (id, creator);`;
  await songSql`CREATE INDEX IF NOT EXISTS voices_pending_idx ON voices (status) WHERE canonical_id IS NULL AND status NOT IN ('ready', 'error');`;
  await songSql`
    DO $$ BEGIN
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'voices_canonical_owner_fk' AND conrelid = 'voices'::regclass) THEN
        ALTER TABLE voices ADD CONSTRAINT voices_canonical_owner_fk FOREIGN KEY (canonical_id, creator) REFERENCES voices (id, creator);
      END IF;
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'voices_hash_check' AND conrelid = 'voices'::regclass) THEN
        ALTER TABLE voices ADD CONSTRAINT voices_hash_check CHECK (hash IS NULL OR hash ~ '^[a-f0-9]{64}$');
      END IF;
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'voices_alias_check' AND conrelid = 'voices'::regclass) THEN
        ALTER TABLE voices ADD CONSTRAINT voices_alias_check CHECK (canonical_id IS NULL OR canonical_id <> id);
      END IF;
    END $$;
  `;
  await songSql`CREATE INDEX IF NOT EXISTS songs_creator_created_idx ON songs (creator, created_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS songs_created_idx ON songs (created_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS songs_public_created_idx ON songs (created_at DESC) WHERE public = true;`;
  await songSql`CREATE INDEX IF NOT EXISTS songs_public_plays_idx ON songs (plays DESC, created_at DESC) WHERE public = true;`;
  await songSql`CREATE INDEX IF NOT EXISTS songs_testnet_public_idx ON songs (testnet, created_at DESC) WHERE public = true AND testnet IS NOT NULL;`;
  await songSql`CREATE INDEX IF NOT EXISTS songs_mainnet_public_idx ON songs (mainnet, created_at DESC) WHERE public = true AND mainnet IS NOT NULL;`;
  await songSql`CREATE INDEX IF NOT EXISTS songs_snippet_pending_idx ON songs (created_at DESC) WHERE public = true AND url <> '' AND snippet IS NULL;`;
  await songSql`CREATE INDEX IF NOT EXISTS playlists_creator_created_idx ON playlists (creator, created_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS playlists_public_created_idx ON playlists (created_at DESC) WHERE public = true;`;
  await songSql`CREATE INDEX IF NOT EXISTS playlists_public_plays_idx ON playlists (plays DESC, created_at DESC) WHERE public = true;`;
  await songSql`CREATE INDEX IF NOT EXISTS songs_family_idx ON songs (family, version);`;
  await songSql`CREATE INDEX IF NOT EXISTS songs_basis_idx ON songs (basis);`;
  await songSql`CREATE INDEX IF NOT EXISTS voices_creator_created_idx ON voices (creator, created_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS stems_song_idx ON stems (song_id);`;
  await songSql`CREATE INDEX IF NOT EXISTS takes_song_stem_idx ON takes (song_id, stem_id);`;
  await songSql`CREATE INDEX IF NOT EXISTS idx_songs_url ON songs (url);`;
  await songSql`CREATE INDEX IF NOT EXISTS idx_stems_url ON stems (url);`;
  await songSql`CREATE INDEX IF NOT EXISTS idx_takes_url ON takes (url);`;
  await songSql`CREATE INDEX IF NOT EXISTS idx_songs_metadata_cid ON songs (metadata_cid) WHERE metadata_cid IS NOT NULL;`;
  await songSql`CREATE INDEX IF NOT EXISTS idx_songs_public_published ON songs (COALESCE(published_at, created_at) DESC) WHERE public = true;`;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS stems_song_id_id_unique ON stems (song_id, id);`;
  await songSql`
    DO $$ BEGIN
      IF EXISTS (
        SELECT 1 FROM takes t JOIN songs song ON song.id = t.song_id
        LEFT JOIN stems stem ON stem.id = t.stem_id AND stem.song_id = t.song_id
        WHERE t.is_active GROUP BY t.song_id, t.stem_id
        HAVING count(*) > 1 AND count(*) FILTER (WHERE t.url = coalesce(stem.url, song.url)) <> 1
      ) THEN
        RAISE EXCEPTION 'Multiple active takes have no unique match to the current lane audio';
      END IF;
      UPDATE takes t SET is_active = false
      FROM (
        SELECT active.song_id, active.stem_id, coalesce(stem.url, song.url) AS current_url
        FROM takes active JOIN songs song ON song.id = active.song_id
        LEFT JOIN stems stem ON stem.id = active.stem_id AND stem.song_id = active.song_id
        WHERE active.is_active
        GROUP BY active.song_id, active.stem_id, stem.url, song.url HAVING count(*) > 1
      ) current
      WHERE t.song_id = current.song_id AND t.stem_id IS NOT DISTINCT FROM current.stem_id
        AND t.is_active AND t.url <> current.current_url;
    END $$;
  `;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS takes_active_stem_idx ON takes (song_id, stem_id) WHERE is_active AND stem_id IS NOT NULL;`;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS takes_active_master_idx ON takes (song_id) WHERE is_active AND stem_id IS NULL;`;
  await songSql`
    DO $$ BEGIN
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'takes_song_stem_fk' AND conrelid = 'takes'::regclass) THEN
        ALTER TABLE takes ADD CONSTRAINT takes_song_stem_fk FOREIGN KEY (song_id, stem_id) REFERENCES stems (song_id, id);
      END IF;
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'stems_mixer_check' AND conrelid = 'stems'::regclass) THEN
        ALTER TABLE stems ADD CONSTRAINT stems_mixer_check CHECK (volume >= 0 AND volume < 'Infinity'::real AND pan BETWEEN -1 AND 1);
      END IF;
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'takes_values_check' AND conrelid = 'takes'::regclass) THEN
        ALTER TABLE takes ADD CONSTRAINT takes_values_check CHECK (take_number > 0 AND (editing_start IS NULL OR (editing_start >= 0 AND editing_start < 'Infinity'::real)) AND (editing_end IS NULL OR (editing_end >= 0 AND editing_end < 'Infinity'::real)) AND (editing_start IS NULL OR editing_end IS NULL OR editing_end >= editing_start));
      END IF;
    END $$;
  `;
  await songSql`
    CREATE TABLE IF NOT EXISTS checks (
      id TEXT PRIMARY KEY,
      song_id TEXT NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
      creator TEXT NOT NULL,
      audio_url TEXT NOT NULL,
      audio_hash TEXT NOT NULL,
      scope TEXT DEFAULT 'audio' NOT NULL,
      status TEXT DEFAULT 'pending' NOT NULL,
      risk TEXT,
      score REAL,
      matches JSONB DEFAULT '[]'::jsonb NOT NULL,
      provider_job_id TEXT,
      error TEXT,
      duration_ms INTEGER,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      completed_at TIMESTAMPTZ,
      CONSTRAINT checks_hash_check CHECK (audio_hash ~ '^[a-f0-9]{64}$'),
      CONSTRAINT checks_score_check CHECK (score IS NULL OR (score >= 0 AND score <= 100)),
      CONSTRAINT checks_status_check CHECK (status IN ('pending', 'processing', 'ready', 'error'))
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS checks_song_created_idx ON checks (song_id, created_at DESC);`;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS checks_song_hash_scope_active_idx ON checks (song_id, audio_hash, scope) WHERE status IN ('pending', 'processing', 'ready');`;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS checks_provider_job_idx ON checks (provider_job_id) WHERE provider_job_id IS NOT NULL;`;
  console.log('✓ Song database schema verified (songs, stems, takes, voices, checks).');
}

export async function ensureDagSchema(): Promise<void> {
  await songSql`
    CREATE TABLE IF NOT EXISTS blobs (
      hash TEXT PRIMARY KEY,
      song_id TEXT REFERENCES public.songs(id) ON DELETE SET NULL,
      r2_bucket TEXT DEFAULT 'versions' NOT NULL,
      r2_key TEXT NOT NULL,
      content_type TEXT DEFAULT 'application/octet-stream' NOT NULL,
      byte_size INTEGER NOT NULL CHECK (byte_size > 0),
      duration_sec REAL,
      sample_rate INTEGER,
      channels INTEGER,
      scan_id TEXT,
      scan_status TEXT DEFAULT 'pending' NOT NULL,
      ai_allowed BOOLEAN DEFAULT FALSE NOT NULL,
      created_by TEXT NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT blobs_hash_check CHECK (hash ~ '^[a-f0-9]{64}$'),
      CONSTRAINT blobs_scan_status_check CHECK (scan_status IN ('pending', 'clear', 'caution', 'match', 'exempt'))
    );
  `;
  await songSql`
    ALTER TABLE blobs
      ADD COLUMN IF NOT EXISTS scan_id TEXT,
      ADD COLUMN IF NOT EXISTS scan_status TEXT DEFAULT 'pending' NOT NULL,
      ADD COLUMN IF NOT EXISTS ai_allowed BOOLEAN DEFAULT FALSE NOT NULL;
  `;
  await songSql`CREATE INDEX IF NOT EXISTS blobs_song_idx ON blobs (song_id);`;
  await songSql`CREATE INDEX IF NOT EXISTS blobs_scan_idx ON blobs (scan_id);`;
  await songSql`CREATE INDEX IF NOT EXISTS idx_blobs_bucket_key ON blobs (r2_bucket, r2_key);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS song_blobs (
      song_id TEXT NOT NULL REFERENCES public.songs(id) ON DELETE CASCADE,
      hash TEXT NOT NULL REFERENCES blobs(hash) ON DELETE CASCADE,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      PRIMARY KEY (song_id, hash)
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS song_blobs_hash_idx ON song_blobs (hash);`;
  await songSql`
    INSERT INTO song_blobs (song_id, hash)
    SELECT song_id, hash
    FROM blobs
    WHERE song_id IS NOT NULL
    ON CONFLICT DO NOTHING;
  `;

  await songSql`
    CREATE TABLE IF NOT EXISTS snapshots (
      id TEXT PRIMARY KEY,
      song_id TEXT NOT NULL REFERENCES public.songs(id) ON DELETE CASCADE,
      branch_id TEXT,
      parent_id TEXT,
      merge_parent_id TEXT,
      author TEXT NOT NULL,
      provenance TEXT DEFAULT 'human' NOT NULL CHECK (provenance IN ('human', 'copilot', 'gpu', 'merge', 'revert')),
      message TEXT NOT NULL,
      merkle_root TEXT NOT NULL CHECK (merkle_root ~ '^[a-f0-9]{64}$'),
      loro_frontier JSONB DEFAULT '[]'::jsonb NOT NULL,
      loro_snapshot_b64 TEXT,
      state JSONB NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS snapshots_song_created_idx ON snapshots (song_id, created_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS snapshots_branch_created_idx ON snapshots (branch_id, created_at DESC);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS branches (
      id TEXT PRIMARY KEY,
      song_id TEXT NOT NULL REFERENCES public.songs(id) ON DELETE CASCADE,
      name TEXT NOT NULL,
      head_snapshot_id TEXT,
      base_snapshot_id TEXT,
      is_default BOOLEAN DEFAULT FALSE NOT NULL,
      is_active BOOLEAN DEFAULT FALSE NOT NULL,
      is_preview BOOLEAN DEFAULT FALSE NOT NULL,
      created_by TEXT NOT NULL,
      updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT branches_song_name_unique UNIQUE (song_id, name)
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS branches_song_idx ON branches (song_id);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS lanes (
      id TEXT PRIMARY KEY,
      song_id TEXT NOT NULL REFERENCES public.songs(id) ON DELETE CASCADE,
      branch_id TEXT REFERENCES branches(id) ON DELETE CASCADE,
      track_id TEXT NOT NULL,
      name TEXT NOT NULL,
      kind TEXT DEFAULT 'audio' NOT NULL CHECK (kind IN ('audio', 'stem', 'midi', 'synth', 'drums', 'sampler', 'pattern', 'bus')),
      position INTEGER DEFAULT 0 NOT NULL,
      blob_hash TEXT REFERENCES blobs(hash) ON DELETE SET NULL,
      audio_url TEXT,
      is_active BOOLEAN DEFAULT TRUE NOT NULL,
      is_muted BOOLEAN DEFAULT FALSE NOT NULL,
      is_solo BOOLEAN DEFAULT FALSE NOT NULL,
      volume REAL DEFAULT 1.0 NOT NULL CHECK (volume >= 0 AND volume < 'Infinity'::real),
      pan REAL DEFAULT 0.0 NOT NULL CHECK (pan BETWEEN -1 AND 1),
      config JSONB DEFAULT '{}'::jsonb NOT NULL,
      updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT lanes_song_branch_track_unique UNIQUE (song_id, branch_id, track_id)
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS lanes_song_branch_idx ON lanes (song_id, branch_id, position);`;
  await songSql`CREATE INDEX IF NOT EXISTS idx_lanes_blob_hash ON lanes (blob_hash);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS members (
      song_id TEXT NOT NULL REFERENCES public.songs(id) ON DELETE CASCADE,
      user_address TEXT NOT NULL,
      role TEXT DEFAULT 'viewer' NOT NULL CHECK (role IN ('owner', 'editor', 'viewer')),
      invited_by TEXT,
      joined_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      PRIMARY KEY (song_id, user_address)
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS members_user_idx ON members (user_address);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS peer_leases (
      song_id TEXT NOT NULL REFERENCES public.songs(id) ON DELETE CASCADE,
      peer_id BIGINT NOT NULL,
      user_address TEXT NOT NULL,
      role TEXT NOT NULL CHECK (role IN ('owner', 'editor', 'viewer')),
      client_id TEXT,
      expires_at TIMESTAMPTZ NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      PRIMARY KEY (song_id, peer_id)
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS peer_leases_song_user_idx ON peer_leases (song_id, user_address);`;
  await songSql`CREATE INDEX IF NOT EXISTS peer_leases_expires_idx ON peer_leases (expires_at);`;
  console.log('✓ DAG schema verified (blobs, song_blobs, snapshots, branches, lanes, members, peer_leases).');
}

async function migrateVerification(): Promise<void> {
  console.log('Migrating Verification, Attestation, Artist Voiceprint & Scan Tables...');
  await songSql`CREATE EXTENSION IF NOT EXISTS vector;`;

  await songSql`
    CREATE TABLE IF NOT EXISTS scans (
      id TEXT PRIMARY KEY,
      kind TEXT NOT NULL,
      creator TEXT NOT NULL,
      song_id TEXT REFERENCES songs(id) ON DELETE SET NULL,
      audio_hash TEXT NOT NULL,
      duration_sec REAL,
      status TEXT DEFAULT 'pending' NOT NULL,
      risk TEXT,
      allowlisted BOOLEAN DEFAULT FALSE NOT NULL,
      shared_loop BOOLEAN DEFAULT FALSE NOT NULL,
      score REAL,
      matches JSONB DEFAULT '[]'::jsonb NOT NULL,
      provider_job_id TEXT,
      license_proof_url TEXT,
      license_source TEXT,
      ai_allowed BOOLEAN DEFAULT FALSE NOT NULL,
      error TEXT,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      completed_at TIMESTAMPTZ,
      CONSTRAINT scans_kind_check CHECK (kind IN ('voice', 'sample', 'chunk')),
      CONSTRAINT scans_hash_check CHECK (audio_hash ~ '^[a-f0-9]{64}$'),
      CONSTRAINT scans_duration_check CHECK (duration_sec IS NULL OR (duration_sec >= 0 AND duration_sec < 'Infinity'::real)),
      CONSTRAINT scans_status_check CHECK (status IN ('pending', 'processing', 'ready', 'error')),
      CONSTRAINT scans_risk_check CHECK (risk IS NULL OR risk IN ('clear', 'caution', 'match', 'exempt')),
      CONSTRAINT scans_score_check CHECK (score IS NULL OR (score >= 0 AND score <= 100)),
      CONSTRAINT scans_license_source_check CHECK (license_source IS NULL OR license_source IN ('tracklib', 'splice', 'loopcloud', 'original', 'other'))
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS scans_creator_created_idx ON scans (creator, created_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS scans_song_created_idx ON scans (song_id, created_at DESC);`;
  await songSql`DROP INDEX IF EXISTS scans_hash_kind_active_idx;`;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS scans_owner_song_hash_kind_active_idx ON scans (audio_hash, kind, creator, COALESCE(song_id, '')) WHERE status IN ('pending', 'processing', 'ready');`;
  await songSql`CREATE INDEX IF NOT EXISTS scans_hash_kind_active_lookup_idx ON scans (audio_hash, kind, created_at DESC) WHERE status IN ('pending', 'processing', 'ready');`;
  await songSql`
    DO $$ BEGIN
      IF EXISTS (
        SELECT 1
        FROM pg_index i
        JOIN pg_class c ON c.oid = i.indexrelid
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public'
          AND c.relname = 'scans_provider_job_idx'
          AND i.indisunique
      ) THEN
        DROP INDEX public.scans_provider_job_idx;
      END IF;
    END $$;
  `;
  await songSql`CREATE INDEX IF NOT EXISTS scans_provider_job_idx ON scans (provider_job_id) WHERE provider_job_id IS NOT NULL;`;

  await songSql`
    CREATE TABLE IF NOT EXISTS verifications (
      id TEXT PRIMARY KEY,
      creator TEXT NOT NULL,
      name TEXT NOT NULL,
      mode TEXT NOT NULL,
      stage TEXT DEFAULT 'staged' NOT NULL,
      staging_url TEXT NOT NULL,
      sample_hash TEXT NOT NULL,
      duration_sec REAL,
      scan_id TEXT REFERENCES scans(id) ON DELETE SET NULL,
      artist_score REAL,
      artist_band TEXT,
      challenge_hash TEXT,
      attempts INTEGER DEFAULT 0 NOT NULL,
      liveness_score REAL,
      speaker_score REAL,
      biometric_consent_at TIMESTAMPTZ,
      error TEXT,
      voice_id TEXT REFERENCES voices(id) ON DELETE SET NULL,
      expires_at TIMESTAMPTZ NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT verifications_mode_check CHECK (mode IN ('self', 'other')),
      CONSTRAINT verifications_stage_check CHECK (stage IN ('staged', 'scanning', 'challenge', 'screened', 'attesting', 'verified', 'blocked', 'expired')),
      CONSTRAINT verifications_hash_check CHECK (sample_hash ~ '^[a-f0-9]{64}$'),
      CONSTRAINT verifications_challenge_hash_check CHECK (challenge_hash IS NULL OR challenge_hash ~ '^[a-f0-9]{64}$'),
      CONSTRAINT verifications_duration_check CHECK (duration_sec IS NULL OR (duration_sec >= 0 AND duration_sec < 'Infinity'::real)),
      CONSTRAINT verifications_band_check CHECK (artist_band IS NULL OR artist_band IN ('clear', 'borderline', 'blocked')),
      CONSTRAINT verifications_attempts_check CHECK (attempts >= 0)
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS verifications_creator_created_idx ON verifications (creator, created_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS verifications_expires_idx ON verifications (expires_at) WHERE stage NOT IN ('verified', 'expired');`;
  await songSql`CREATE INDEX IF NOT EXISTS verifications_scan_idx ON verifications (scan_id) WHERE scan_id IS NOT NULL;`;

  await songSql`
    CREATE TABLE IF NOT EXISTS attestations (
      id TEXT PRIMARY KEY,
      voice_id TEXT NOT NULL,
      verification_id TEXT NOT NULL REFERENCES verifications(id) ON DELETE RESTRICT,
      sample_hash TEXT NOT NULL,
      signer_address TEXT NOT NULL,
      policy_version TEXT NOT NULL,
      policy_hash TEXT NOT NULL,
      nonce TEXT NOT NULL UNIQUE,
      message TEXT NOT NULL,
      signature TEXT NOT NULL,
      prev_hash TEXT,
      chain_hash TEXT NOT NULL,
      tsa_token BYTEA,
      metadata JSONB DEFAULT '{}'::jsonb NOT NULL,
      signed_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT attestations_hash_check CHECK (
        sample_hash ~ '^[a-f0-9]{64}$'
        AND policy_hash ~ '^[a-f0-9]{64}$'
        AND chain_hash ~ '^[a-f0-9]{64}$'
        AND (prev_hash IS NULL OR prev_hash ~ '^[a-f0-9]{64}$')
      )
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS attestations_voice_idx ON attestations (voice_id, signed_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS attestations_verification_idx ON attestations (verification_id);`;
  await songSql`CREATE INDEX IF NOT EXISTS attestations_signer_idx ON attestations (signer_address, signed_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS attestations_signed_idx ON attestations (signed_at DESC, id DESC);`;
  await songSql`
    CREATE OR REPLACE FUNCTION prevent_attestation_mutation()
    RETURNS trigger
    LANGUAGE plpgsql
    AS $$
    BEGIN
      RAISE EXCEPTION 'Attestations are immutable and cannot be modified or deleted'
        USING ERRCODE = '22000';
    END;
    $$;
  `;
  await songSql`
    DO $$ BEGIN
      IF NOT EXISTS (
        SELECT 1 FROM pg_trigger
        WHERE tgname = 'attestations_immutable'
          AND tgrelid = 'attestations'::regclass
      ) THEN
        CREATE TRIGGER attestations_immutable
          BEFORE UPDATE OR DELETE ON attestations
          FOR EACH ROW
          EXECUTE FUNCTION prevent_attestation_mutation();
      END IF;
    END $$;
  `;

  await songSql`
    CREATE TABLE IF NOT EXISTS revocations (
      id TEXT PRIMARY KEY,
      voice_id TEXT NOT NULL,
      attestation_id TEXT REFERENCES attestations(id) ON DELETE RESTRICT,
      reason TEXT NOT NULL,
      reporter TEXT,
      statement TEXT,
      status TEXT DEFAULT 'open' NOT NULL,
      purged_at TIMESTAMPTZ,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT revocations_reason_check CHECK (reason IN ('self', 'takedown', 'dsa', 'gdpr', 'legal')),
      CONSTRAINT revocations_status_check CHECK (status IN ('open', 'purged'))
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS revocations_voice_idx ON revocations (voice_id, created_at DESC);`;
  await songSql`CREATE INDEX IF NOT EXISTS revocations_attestation_idx ON revocations (attestation_id) WHERE attestation_id IS NOT NULL;`;

  await songSql`
    ALTER TABLE voices
      ADD COLUMN IF NOT EXISTS origin TEXT DEFAULT 'song' NOT NULL,
      ADD COLUMN IF NOT EXISTS verification_id TEXT,
      ADD COLUMN IF NOT EXISTS attestation_id TEXT,
      ADD COLUMN IF NOT EXISTS watermark_code INTEGER;
  `;
  await songSql`
    DO $$ BEGIN
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'voices_origin_check' AND conrelid = 'voices'::regclass) THEN
        ALTER TABLE voices ADD CONSTRAINT voices_origin_check CHECK (origin IN ('song', 'self', 'other'));
      END IF;
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'voices_watermark_code_check' AND conrelid = 'voices'::regclass) THEN
        ALTER TABLE voices ADD CONSTRAINT voices_watermark_code_check CHECK (watermark_code IS NULL OR (watermark_code >= 0 AND watermark_code <= 65535));
      END IF;
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'voices_verification_fk' AND conrelid = 'voices'::regclass) THEN
        ALTER TABLE voices ADD CONSTRAINT voices_verification_fk FOREIGN KEY (verification_id) REFERENCES verifications(id) ON DELETE SET NULL;
      END IF;
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'voices_attestation_fk' AND conrelid = 'voices'::regclass) THEN
        ALTER TABLE voices ADD CONSTRAINT voices_attestation_fk FOREIGN KEY (attestation_id) REFERENCES attestations(id) ON DELETE RESTRICT;
      END IF;
    END $$;
  `;
  await songSql`CREATE INDEX IF NOT EXISTS voices_watermark_code_idx ON voices (watermark_code) WHERE watermark_code IS NOT NULL;`;

  await songSql`
    ALTER TABLE blobs
      ADD COLUMN IF NOT EXISTS scan_id TEXT,
      ADD COLUMN IF NOT EXISTS scan_status TEXT DEFAULT 'pending' NOT NULL,
      ADD COLUMN IF NOT EXISTS ai_allowed BOOLEAN DEFAULT FALSE NOT NULL;
  `;
  await songSql`
    DO $$ BEGIN
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'blobs_scan_fk' AND conrelid = 'blobs'::regclass) THEN
        ALTER TABLE blobs ADD CONSTRAINT blobs_scan_fk FOREIGN KEY (scan_id) REFERENCES scans(id) ON DELETE SET NULL;
      END IF;
      IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'blobs_scan_status_check' AND conrelid = 'blobs'::regclass) THEN
        ALTER TABLE blobs ADD CONSTRAINT blobs_scan_status_check CHECK (scan_status IN ('pending', 'clear', 'caution', 'match', 'exempt'));
      END IF;
    END $$;
  `;
  await songSql`CREATE INDEX IF NOT EXISTS blobs_scan_idx ON blobs (scan_id);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS artists (
      id TEXT PRIMARY KEY,
      name TEXT NOT NULL,
      source TEXT DEFAULT 'optout' NOT NULL,
      status TEXT DEFAULT 'active' NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT artists_source_check CHECK (source IN ('catalog', 'optout')),
      CONSTRAINT artists_status_check CHECK (status IN ('active', 'disabled'))
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS artists_source_status_idx ON artists (source, status);`;
  await songSql`CREATE INDEX IF NOT EXISTS artists_name_idx ON artists (name);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS voiceprints (
      id TEXT PRIMARY KEY,
      artist_id TEXT NOT NULL REFERENCES artists(id) ON DELETE CASCADE,
      cluster SMALLINT DEFAULT 0 NOT NULL,
      encoder TEXT DEFAULT 'redimnet2-clean' NOT NULL,
      embedding vector(192) NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT voiceprints_cluster_check CHECK (cluster >= 0 AND cluster <= 7)
    );
  `;
  await songSql`CREATE UNIQUE INDEX IF NOT EXISTS voiceprints_artist_cluster_idx ON voiceprints (artist_id, encoder, cluster);`;
  await songSql`CREATE INDEX IF NOT EXISTS voiceprints_embedding_hnsw_idx ON voiceprints USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);`;

  await songSql`
    CREATE TABLE IF NOT EXISTS cohort (
      id TEXT PRIMARY KEY,
      kind TEXT NOT NULL,
      encoder TEXT DEFAULT 'redimnet2-clean' NOT NULL,
      embedding vector(192) NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
      CONSTRAINT cohort_kind_check CHECK (kind IN ('speech', 'singing'))
    );
  `;
  await songSql`CREATE INDEX IF NOT EXISTS cohort_kind_encoder_idx ON cohort (kind, encoder);`;
  console.log('✓ Verification schema verified (scans, verifications, attestations, revocations, artists, voiceprints, cohort).');
}

const USER_MIGRATION_LOCK_KEY = 729104201;
const SONG_MIGRATION_LOCK_KEY = 729104202;
const DAG_CONSOLIDATION_LOCK_KEY = 20261205;

function canonicalizeForHash(value: unknown): unknown {
  if (value === null || typeof value !== 'object') return value;
  if (Array.isArray(value)) return value.map(canonicalizeForHash);
  const out: Record<string, unknown> = {};
  for (const key of Object.keys(value as Record<string, unknown>).sort()) {
    const v = (value as Record<string, unknown>)[key];
    if (v !== undefined) out[key] = canonicalizeForHash(v);
  }
  return out;
}

function computeRootSnapshotHash(songId: string, state: Record<string, unknown>): string {
  const canonical = JSON.stringify(
    canonicalizeForHash({
      songId,
      parentId: null,
      mergeParentId: null,
      state,
      loroFrontier: [],
    }),
  );
  return Buffer.from(blake3(Buffer.from(canonical, 'utf8'))).toString('hex');
}

export interface DagConsolidationSummary {
  migratedSongs: number;
  createdBranches: number;
  createdSnapshots: number;
  createdLanes: number;
}

/**
 * One-time idempotent Merkle-DAG backfill guarded by pg_advisory_lock(20261205).
 * Backfills `main` branches, root `snapshots`, and `lanes` for any existing `songs`
 * lacking a `branches` row via ON CONFLICT DO NOTHING with zero destructive deletes.
 */
export async function consolidateLegacyToDag(): Promise<DagConsolidationSummary> {
  return withAdvisoryLock('SONG_DATABASE_URL', songSql, DAG_CONSOLIDATION_LOCK_KEY, async () => {
    const unmigratedSongs = await songSql`
      SELECT s.id, s.creator, s.title, s.url, s.duration, s.created_at
      FROM songs s
      WHERE NOT EXISTS (
        SELECT 1 FROM branches b WHERE b.song_id = s.id
      )
      ORDER BY s.created_at ASC, s.id ASC;
    `;
    if (!Array.isArray(unmigratedSongs) || unmigratedSongs.length === 0) {
      return { migratedSongs: 0, createdBranches: 0, createdSnapshots: 0, createdLanes: 0 };
    }

    const songIds = unmigratedSongs.map((row) => String(row.id));
    const [stemRows, commitsRelRows] = await Promise.all([
      songSql`
        SELECT id, song_id, name, url, waveform_peaks_url, volume, pan, is_muted, is_solo, created_at
        FROM stems
        WHERE song_id = ANY(${songIds})
        ORDER BY created_at ASC, id ASC;
      `,
      songSql`SELECT to_regclass('public.commits') AS rel;`,
    ]);
    const hasLegacyCommits = Array.isArray(commitsRelRows) && Boolean(commitsRelRows[0]?.rel);
    const latestCommitRows = hasLegacyCommits
      ? await songSql`
          SELECT DISTINCT ON (song_id)
            id, song_id, user_address, message, timeline_snapshot, created_at
          FROM commits
          WHERE song_id = ANY(${songIds})
          ORDER BY song_id, created_at DESC, id DESC;
        `
      : [];

    const stemsBySong = new Map<string, Array<Record<string, unknown>>>();
    if (Array.isArray(stemRows)) {
      for (const stem of stemRows) {
        const sid = String(stem.song_id);
        const list = stemsBySong.get(sid);
        if (list) list.push(stem);
        else stemsBySong.set(sid, [stem]);
      }
    }

    const commitBySong = new Map<string, Record<string, unknown>>();
    if (Array.isArray(latestCommitRows)) {
      for (const commit of latestCommitRows) {
        commitBySong.set(String(commit.song_id), commit);
      }
    }

    let migratedSongs = 0;
    let createdBranches = 0;
    let createdSnapshots = 0;
    let createdLanes = 0;

    for (const song of unmigratedSongs) {
      const songId = String(song.id);
      const creator = String(song.creator);
      const branchId = `br-main-${songId}`;
      const snapshotId = `snap-root-${songId}`;
      const songStems = stemsBySong.get(songId) ?? [];
      const latestCommit = commitBySong.get(songId);

      const laneEntries = songStems.map((stem, position) => {
        const stemId = String(stem.id);
        const stemName = String(stem.name || stemId);
        const kind = stemName.trim().toLowerCase() === 'master' ? 'audio' : 'stem';
        const rawVol = Number(stem.volume);
        const volume = Number.isFinite(rawVol) && rawVol >= 0 ? rawVol : 1.0;
        const rawPan = Number(stem.pan);
        const pan = Number.isFinite(rawPan) ? Math.max(-1, Math.min(1, rawPan)) : 0.0;
        const config: Record<string, unknown> = {
          stemId,
          ...(stem.waveform_peaks_url ? { waveformPeaksUrl: String(stem.waveform_peaks_url) } : {}),
        };
        return {
          id: `lane-mig-${stemId}`,
          trackId: stemId,
          name: stemName,
          kind,
          position,
          audioUrl: typeof stem.url === 'string' && stem.url ? stem.url : null,
          isActive: true,
          isMuted: Boolean(stem.is_muted),
          isSolo: Boolean(stem.is_solo),
          volume,
          pan,
          config,
        };
      });

      const rawCommitState = latestCommit?.timeline_snapshot;
      const initialState: Record<string, unknown> =
        rawCommitState && typeof rawCommitState === 'object' && !Array.isArray(rawCommitState)
          ? { ...(rawCommitState as Record<string, unknown>) }
          : {
              title: String(song.title ?? ''),
              url: String(song.url ?? ''),
              ...(song.duration != null && Number.isFinite(Number(song.duration))
                ? { duration: Number(song.duration) }
                : {}),
            };

      if (laneEntries.length > 0 && initialState.lanes === undefined) {
        initialState.lanes = laneEntries.map((l) => ({
          trackId: l.trackId,
          name: l.name,
          kind: l.kind,
          position: l.position,
          audioUrl: l.audioUrl,
          isActive: l.isActive,
          isMuted: l.isMuted,
          isSolo: l.isSolo,
          volume: l.volume,
          pan: l.pan,
          config: l.config,
        }));
      }

      const snapAuthor = String(latestCommit?.user_address || creator);
      const snapMessage = String(latestCommit?.message || '').trim() || 'Initial branch state';
      const merkleRoot = computeRootSnapshotHash(songId, initialState);
      const stateJson = JSON.stringify(initialState);

      const insertedSnap = await songSql`
        INSERT INTO snapshots (
          id, song_id, branch_id, parent_id, merge_parent_id,
          author, provenance, message, merkle_root, loro_frontier, state
        ) VALUES (
          ${snapshotId}, ${songId}, ${branchId}, NULL, NULL,
          ${snapAuthor}, 'human', ${snapMessage}, ${merkleRoot}, '[]'::jsonb, ${stateJson}::jsonb
        )
        ON CONFLICT (id) DO NOTHING
        RETURNING id;
      `;
      if (Array.isArray(insertedSnap) && insertedSnap.length > 0) {
        createdSnapshots += 1;
      }

      const insertedBranch = await songSql`
        INSERT INTO branches (
          id, song_id, name, head_snapshot_id, base_snapshot_id,
          is_default, is_active, is_preview, created_by
        ) VALUES (
          ${branchId}, ${songId}, 'main', ${snapshotId}, ${snapshotId},
          TRUE, TRUE, FALSE, ${creator}
        )
        ON CONFLICT (song_id, name) DO NOTHING
        RETURNING id;
      `;
      if (!Array.isArray(insertedBranch) || insertedBranch.length === 0) {
        continue;
      }

      createdBranches += 1;
      migratedSongs += 1;

      for (const lane of laneEntries) {
        const configJson = JSON.stringify(lane.config);
        const insertedLane = await songSql`
          INSERT INTO lanes (
            id, song_id, branch_id, track_id, name, kind, position,
            blob_hash, audio_url, is_active, is_muted, is_solo, volume, pan, config
          ) VALUES (
            ${lane.id}, ${songId}, ${branchId}, ${lane.trackId}, ${lane.name}, ${lane.kind}, ${lane.position},
            NULL, ${lane.audioUrl}, ${lane.isActive}, ${lane.isMuted}, ${lane.isSolo}, ${lane.volume}, ${lane.pan}, ${configJson}::jsonb
          )
          ON CONFLICT (song_id, branch_id, track_id) DO NOTHING
          RETURNING id;
        `;
        if (Array.isArray(insertedLane) && insertedLane.length > 0) {
          createdLanes += 1;
        }
      }
    }

    if (migratedSongs > 0) {
      console.log(
        `✓ Consolidated ${migratedSongs} songs to Merkle-DAG (${createdBranches} branches, ${createdSnapshots} snapshots, ${createdLanes} lanes).`,
      );
    }

    return { migratedSongs, createdBranches, createdSnapshots, createdLanes };
  });
}

function sanitizeDbUrl(url?: string): string {
  return (url || '').trim().replace(/^['"]|['"]$/g, '');
}

function isNeonPoolerHost(connectionString: string): boolean {
  try {
    return new URL(connectionString).hostname.includes('-pooler');
  } catch {
    return false;
  }
}

async function withAdvisoryLock<T>(
  envVar: 'USER_DATABASE_URL' | 'SONG_DATABASE_URL',
  sql: typeof userSql,
  lockKey: number,
  fn: () => Promise<T>,
): Promise<T> {
  const connectionString = sanitizeDbUrl(process.env[envVar]);
  // In production, Neon HTTP (`neon()`) is stateless per query; hold the Postgres advisory lock
  // on a dedicated WebSocket Client session so concurrent multi-pod boots strictly serialize DDL.
  if (connectionString && !process.env.VITEST) {
    const [{ Client, neonConfig }, { default: ws }] = await Promise.all([
      import('@neondatabase/serverless'),
      import('ws'),
    ]);
    neonConfig.webSocketConstructor = ws;
    const client = new Client({ connectionString });
    await client.connect();
    const pooled = isNeonPoolerHost(connectionString);
    let locked = false;
    try {
      if (pooled) {
        await client.query('BEGIN');
        await client.query('SELECT pg_advisory_xact_lock($1::bigint)', [lockKey]);
        locked = true;
      } else {
        await client.query('SELECT pg_advisory_lock($1::bigint)', [lockKey]);
        locked = true;
      }
      return await fn();
    } finally {
      if (locked) {
        if (pooled) {
          await client.query('COMMIT').catch(() => client.query('ROLLBACK').catch(() => {}));
        } else {
          await client.query('SELECT pg_advisory_unlock($1::bigint)', [lockKey]).catch(() => {});
        }
      }
      await client.end().catch(() => {});
    }
  }

  let locked = false;
  try {
    await sql`SELECT pg_advisory_lock(${lockKey}::bigint);`;
    locked = true;
    return await fn();
  } finally {
    if (locked) {
      await sql`SELECT pg_advisory_unlock(${lockKey}::bigint);`.catch(() => {});
    }
  }
}

export async function runMigrations() {
  console.log('--- Initializing Neon Databases ---');
  await withAdvisoryLock('USER_DATABASE_URL', userSql, USER_MIGRATION_LOCK_KEY, () => migrateUsers());
  await withAdvisoryLock('SONG_DATABASE_URL', songSql, SONG_MIGRATION_LOCK_KEY, async () => {
    await migrateCatalog();
    await migrateStudio();
    await ensureDagSchema();
    await migrateVerification();
  });
  await consolidateLegacyToDag();
  console.log('--- All Neon Databases successfully migrated ---');
}

// If invoked directly via CLI
if (import.meta.url === `file://${process.argv[1]}`) {
  runMigrations()
    .then(() => process.exit(0))
    .catch((err) => {
      console.error('Migration failed:', err);
      process.exit(1);
    });
}
