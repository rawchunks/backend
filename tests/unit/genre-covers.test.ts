import { beforeEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => ({
  songDb: {
    select: vi.fn(),
    insert: vi.fn(),
    update: vi.fn(),
  },
  invalidateMarketSongCache: vi.fn().mockResolvedValue(undefined),
}));

vi.mock('../../databases/client.js', () => ({
  songDb: mocks.songDb,
}));

vi.mock('../../databases/cache.js', () => ({
  invalidateMarketSongCache: mocks.invalidateMarketSongCache,
}));

import {
  ensureGenreCovers,
  extractGenreLabels,
  normalizeGenreSlug,
  __resetGenreCoverMemoryForTests,
} from '../../databases/genres.js';
import {
  GENRE_TAGS,
  INSTRUMENT_CATEGORIES,
  INSTRUMENT_TAGS,
  MOOD_TAGS,
  PRODUCTION_TAGS,
  STATIC_GENRE_COVERS,
  VOCAL_TAGS,
} from '../../options/catalog.js';
import {
  NON_GENRE_SLUGS,
  instrumentTagsSchema,
  partitionSongTags,
} from '../../options/tags.js';

describe('Genre Cover Art Pipeline', () => {
  beforeEach(() => {
    __resetGenreCoverMemoryForTests();
    mocks.invalidateMarketSongCache.mockClear();
    mocks.songDb.select.mockReset().mockReturnValue({
      from: () => ({
        where: vi.fn().mockResolvedValue([]),
      }),
    });
    mocks.songDb.insert.mockReset().mockReturnValue({
      values: () => ({
        onConflictDoUpdate: vi.fn().mockResolvedValue([]),
      }),
    });
    mocks.songDb.update.mockReset().mockReturnValue({
      set: () => ({
        where: vi.fn().mockResolvedValue([]),
      }),
    });
  });

  it('normalizes genre labels into canonical slugs and pairs static covers directly', async () => {
    expect(normalizeGenreSlug('Acid Techno')).toBe('acid-techno');
    expect(normalizeGenreSlug('#genre:Rock')).toBe('rock');
    expect(STATIC_GENRE_COVERS['rock']).toBe('/genres/rock.jpeg');

    const generateFn = vi.fn();
    const covers = await ensureGenreCovers(['Acid Techno', 'Rock'], { generateFn });

    expect(covers['acid-techno']).toEqual({
      slug: 'acid-techno',
      label: 'Acid Techno',
      imageUrl: '/genres/acid-techno.jpeg',
      status: 'ready',
    });
    expect(covers['rock']).toEqual({
      slug: 'rock',
      label: 'Rock',
      imageUrl: '/genres/rock.jpeg',
      status: 'ready',
    });
    expect(generateFn).not.toHaveBeenCalled();
  });

  it('prompts the cover-art agent with prompt=genre and kind=genre non-blockingly for unseen genres', async () => {
    let resolveGeneration!: (url: string) => void;
    const generateFn = vi.fn().mockImplementation(
      () =>
        new Promise<string>((resolve) => {
          resolveGeneration = resolve;
        }),
    );

    // 1. Initial call returns pending immediately without blocking
    const initial = await ensureGenreCovers(['Dark Synthwave'], { generateFn });
    expect(initial['dark-synthwave']).toEqual({
      slug: 'dark-synthwave',
      label: 'Dark Synthwave',
      imageUrl: null,
      status: 'pending',
    });
    expect(generateFn).toHaveBeenCalledTimes(1);
    expect(generateFn).toHaveBeenCalledWith({
      prompt: 'Dark Synthwave',
      kind: 'genre',
    });

    // 2. Concurrent poll while still generating does not duplicate agent invocation
    const whileGenerating = await ensureGenreCovers(['Dark Synthwave'], { generateFn });
    expect(whileGenerating['dark-synthwave'].status).toBe('pending');
    expect(generateFn).toHaveBeenCalledTimes(1);

    // 3. Once the agent resolves, subsequent poll returns ready + persisted R2 URL
    resolveGeneration('https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/covers/dark-synthwave.png');
    await new Promise((r) => setTimeout(r, 15));

    const afterReady = await ensureGenreCovers(['Dark Synthwave'], { generateFn });
    expect(afterReady['dark-synthwave']).toEqual({
      slug: 'dark-synthwave',
      label: 'Dark Synthwave',
      imageUrl: 'https://pub-62c17ba4ea004db3bee5152452c65d61.r2.dev/covers/dark-synthwave.png',
      status: 'ready',
    });
    expect(mocks.invalidateMarketSongCache).toHaveBeenCalled();
  });

  it('partitions mixed legacy tags into genres, production, mood, vocal, and instruments on the backend', () => {
    const partitioned = partitionSongTags({
      tags: [
        'Acid Techno',
        'Raw',
        'Live Room Recording',
        'Wide Stereo',
        'Retro 80s Synths',
        'Wistful',
        'Baritone',
        '808 Bass',
        'Brushed Drums',
        'Rhodes Piano',
        'ALT MIX',
        'Cyberpunk Industrial',
      ],
      instruments: ['Acoustic Guitar', 'Not An Instrument'],
    });

    expect(partitioned.genres).toEqual(['Acid Techno', 'Cyberpunk Industrial']);
    expect(partitioned.production).toEqual(['Raw', 'Live Room Recording', 'Wide Stereo', 'Retro 80s Synths']);
    expect(partitioned.mood).toEqual(['Wistful']);
    expect(partitioned.vocal).toEqual(['Baritone']);
    expect(partitioned.instruments).toEqual(['Acoustic Guitar', '808 Bass', 'Rhodes Piano']);
    expect(partitioned.allConditioningTags).toEqual([
      'Acid Techno',
      'Cyberpunk Industrial',
      'Raw',
      'Live Room Recording',
      'Wide Stereo',
      'Retro 80s Synths',
      'Wistful',
      'Baritone',
      'Acoustic Guitar',
      '808 Bass',
      'Rhodes Piano',
    ]);
    expect(
      extractGenreLabels([
        'Acid Techno',
        'Raw',
        'Live Room Recording',
        'Wide Stereo',
        'Retro 80s Synths',
        'Wistful',
        '808 Bass',
        'Rhodes Piano',
        'Acoustic Guitar',
        'Cyberpunk Industrial',
      ]),
    ).toEqual([
      { slug: 'acid-techno', label: 'Acid Techno' },
      { slug: 'cyberpunk-industrial', label: 'Cyberpunk Industrial' },
    ]);

    const instrumentalPartitioned = partitionSongTags({
      genres: ['Techno'],
      vocal: ['Baritone'],
      instruments: ['Four-on-the-Floor', 'Arpeggiated Synth', 'Unknown Cue'],
      instrumental: true,
    });
    expect(instrumentalPartitioned.genres).toEqual(['Techno']);
    expect(instrumentalPartitioned.vocal).toEqual([]);
    expect(instrumentalPartitioned.instruments).toEqual(['Four-on-the-Floor', 'Arpeggiated Synth']);
    expect(instrumentalPartitioned.allConditioningTags).toEqual([
      'Techno',
      'Four-on-the-Floor',
      'Arpeggiated Synth',
    ]);
  });

  it('excludes all 36 instrument tags from genre_covers and guarantees zero slug collisions across all 276 catalog tags', () => {
    expect(INSTRUMENT_TAGS).toHaveLength(36);
    expect(extractGenreLabels([...INSTRUMENT_TAGS])).toEqual([]);

    for (const tag of INSTRUMENT_TAGS) {
      const slug = normalizeGenreSlug(tag);
      expect(NON_GENRE_SLUGS.has(slug)).toBe(true);
      expect(STATIC_GENRE_COVERS[slug]).toBeUndefined();
    }

    const allCatalogTags = [
      ...GENRE_TAGS,
      ...PRODUCTION_TAGS,
      ...MOOD_TAGS,
      ...VOCAL_TAGS,
      ...INSTRUMENT_TAGS,
    ];
    expect(allCatalogTags).toHaveLength(276);
    const seenSlugs = new Set<string>();
    for (const tag of allCatalogTags) {
      const slug = normalizeGenreSlug(tag);
      expect(slug.length).toBeGreaterThan(0);
      expect(seenSlugs.has(slug)).toBe(false);
      seenSlugs.add(slug);
    }
  });

  it('validates instrumentTagsSchema fail-closed across canonical casing, unknown tags, duplicates, and per-slot caps', () => {
    expect(instrumentTagsSchema.parse([])).toEqual([]);
    expect(
      instrumentTagsSchema.parse(['808 bass', 'RHODES PIANO', 'Cello']),
    ).toEqual(['808 Bass', 'Rhodes Piano', 'Cello']);

    expect(instrumentTagsSchema.safeParse(['']).success).toBe(false);
    expect(instrumentTagsSchema.safeParse(['   ']).success).toBe(false);
    expect(instrumentTagsSchema.safeParse(['Unknown Instrument']).success).toBe(false);
    expect(instrumentTagsSchema.safeParse(['808 Bass', '808 Bass']).success).toBe(false);
    expect(instrumentTagsSchema.safeParse(['808 Bass', '808 bass']).success).toBe(false);

    // Same-slot rejection across each of rhythm, keys, and strings
    for (const cat of INSTRUMENT_CATEGORIES) {
      expect(instrumentTagsSchema.safeParse([cat.tags[0].id, cat.tags[1].id]).success).toBe(false);
    }

    // Exceeds MAX_INSTRUMENT_TAGS (3)
    expect(
      instrumentTagsSchema.safeParse([
        INSTRUMENT_CATEGORIES[0].tags[0].id,
        INSTRUMENT_CATEGORIES[1].tags[0].id,
        INSTRUMENT_CATEGORIES[2].tags[0].id,
        INSTRUMENT_CATEGORIES[0].tags[1].id,
      ]).success,
    ).toBe(false);
  });
});
