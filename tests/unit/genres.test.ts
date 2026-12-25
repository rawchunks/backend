import { describe, expect, it } from 'vitest';
import {
  GENRE_CATEGORIES,
  GENRE_TAGS,
  INSTRUMENT_CATEGORIES,
  INSTRUMENT_TAGS,
  MAX_INSTRUMENT_TAGS,
  MOOD_TAGS,
  PRODUCTION_CATEGORIES,
  PRODUCTION_TAGS,
  TIME_SIGNATURES,
  VOCAL_CATEGORIES,
  VOCAL_TAGS,
} from '../../options/catalog.js';
import {
  GENRES,
  GENRE_IDS,
  GENRE_INDEX,
  TAG_TO_GENRE,
  computeBudget,
  getGenre,
  renderAffinityHint,
  renderGenreCard,
} from '../../agents/vibe/genres.js';
import {
  PARAMETERS_LIBRARY,
  SUPPORTED_LANGUAGES,
  getParametersLibraryContext,
  normalizeBpm,
  normalizeDuration,
  normalizeKeyScale,
  normalizeLanguage,
  normalizeTimeSignature,
} from '../../agents/vibe/parameters.js';
import {
  TAG_CATALOG_PROMPT,
  buildTagResponseSchema,
  normalizeGenres,
  normalizeInstruments,
  normalizeMood,
  normalizeProduction,
  normalizeVocal,
  sanitizeTagSelection,
} from '../../agents/vibe/styles.js';

describe('Genre Library (backend/agents/vibe/genres.ts)', () => {
  it('defines 24 clean one-word Genre IDs with a 100% exhaustive disjoint partition of all 84 GENRE_TAGS', () => {
    expect(GENRE_IDS).toHaveLength(24);
    expect(GENRES.size).toBe(24);
    expect(GENRE_TAGS).toHaveLength(84);

    const seenTags = new Map<string, string>();
    for (const id of GENRE_IDS) {
      expect(id).toBe(id.toLowerCase());
      expect(id.includes(' ')).toBe(false);
      expect(id.includes('-')).toBe(false);
      expect(id.includes('_')).toBe(false);

      const profile = GENRES.get(id);
      expect(profile).toBeDefined();
      expect(Object.isFrozen(profile)).toBe(true);
      expect(profile!.tags.length).toBeGreaterThan(0);

      for (const tag of profile!.tags) {
        expect(seenTags.has(tag)).toBe(false);
        seenTags.set(tag, id);
        expect(TAG_TO_GENRE[tag]).toBe(id);
      }
    }

    expect(seenTags.size).toBe(GENRE_TAGS.length);
    for (const tag of GENRE_TAGS) {
      expect(seenTags.has(tag)).toBe(true);
      expect(GENRES.get(TAG_TO_GENRE[tag])?.tags).toContain(tag);
    }
  });

  it('aligns every profile affinity, pillar, meter, BPM/duration bound, and caption cue strictly with catalog.ts', () => {
    const validPillars = new Set<string>(GENRE_CATEGORIES.map((c) => c.id));
    const validProduction = new Set<string>(PRODUCTION_TAGS);
    const validMood = new Set<string>(MOOD_TAGS);
    const validVocal = new Set<string>(VOCAL_TAGS);
    const validMeters = new Set<string>(TIME_SIGNATURES.map((t) => t.id));

    expect(MAX_INSTRUMENT_TAGS).toBe(3);
    expect(INSTRUMENT_CATEGORIES.map((c) => c.id)).toEqual(['rhythm', 'keys', 'strings']);
    for (const cat of INSTRUMENT_CATEGORIES) {
      expect(cat.max).toBe(1);
      expect(cat.tags).toHaveLength(12);
    }
    expect(INSTRUMENT_TAGS).toHaveLength(36);
    expect(new Set(INSTRUMENT_TAGS).size).toBe(36);
    const validCues = new Set<string>(INSTRUMENT_TAGS);

    for (const profile of GENRES.values()) {
      expect(validPillars.has(profile.pillar)).toBe(true);
      expect(profile.bpm[0]).toBeGreaterThanOrEqual(30);
      expect(profile.bpm[1]).toBeLessThanOrEqual(300);
      expect(profile.bpm[0]).toBeLessThanOrEqual(profile.bpm[1]);
      expect(profile.duration).toBeGreaterThanOrEqual(5);
      expect(profile.duration).toBeLessThanOrEqual(300);
      expect(profile.meters.length).toBeGreaterThan(0);
      for (const m of profile.meters) expect(validMeters.has(m)).toBe(true);

      for (const tag of profile.production) expect(validProduction.has(tag)).toBe(true);
      for (const tag of profile.mood) expect(validMood.has(tag)).toBe(true);
      for (const tag of profile.vocal) expect(validVocal.has(tag)).toBe(true);
      expect(profile.caption.length).toBeGreaterThanOrEqual(4);
      for (const cue of profile.caption) expect(validCues.has(cue)).toBe(true);
    }
  });

  it('performs strict lookup in getGenre and renders compact index, genre cards, and fusion affinities', () => {
    expect(getGenre('synthpop')?.id).toBe('synthpop');
    expect(getGenre('synthpop')?.cadence.pocket).toContain('warm sustained');
    expect(getGenre('synthpop')?.cadence.pocket.toLowerCase()).not.toContain('glowing');
    expect(getGenre('  DNB  ')?.id).toBe('dnb');
    expect(getGenre('unknown-genre')).toBeUndefined();
    expect(getGenre('')).toBeUndefined();
    expect(getGenre(null)).toBeUndefined();

    for (const id of GENRE_IDS) {
      expect(GENRE_INDEX).toContain(`${id}(`);
    }
    for (const tag of GENRE_TAGS) {
      expect(GENRE_INDEX).toContain(tag);
    }

    const singleCard = renderGenreCard('pop');
    expect(singleCard).toContain('[GENRE: pop | straight feel | 108-132 BPM]');
    expect(singleCard).toContain('- Pocket:');
    expect(singleCard).toContain('- Syllables/Line:');
    expect(singleCard).toContain(
      '- Silent Sonic Reference (rhythm feel only, never sing instrument names):',
    );
    expect(singleCard).not.toContain('- Sonic Palette:');

    const fusionCard = renderGenreCard('synthpop', 'lofi');
    expect(fusionCard).toContain('[GENRE: synthpop × lofi |');
    expect(fusionCard).toContain('Brushed Drums');

    // Self-blend deduplicates cleanly
    expect(renderGenreCard('jazz', 'jazz')).toContain('[GENRE: jazz |');
    expect(renderGenreCard('jazz', 'jazz')).not.toContain('×');

    const singleHint = renderAffinityHint('boombap');
    expect(singleHint).toContain('Genre Affinity (boombap):');
    expect(singleHint).toContain('Boom Bap');
    expect(singleHint).toContain('- Instruments:');
    expect(singleHint).toContain(getGenre('boombap')!.caption[0]);

    const fusionHint = renderAffinityHint('bossa', 'lofi');
    expect(fusionHint).toContain('Genre Affinity (bossa + lofi):');
    expect(fusionHint).toContain('Bossa Nova');
    expect(fusionHint).toContain('Lo-Fi Hip-Hop');
    expect(fusionHint).toContain('- Instruments:');
    expect(fusionHint).toContain(getGenre('bossa')!.caption[0]);
    expect(fusionHint).toContain(getGenre('lofi')!.caption[0]);
  });

  it('computes deterministic bar and even-line section budgets across all 4 meters, durations, and representative genres', () => {
    // 4/4 at 120 BPM for 120s -> 60 bars exact (secPerBar = 2.0)
    const pop120 = computeBudget(120, '4', 120, getGenre('pop')!);
    expect(pop120.totalBars).toBe(60);
    expect(pop120.sungBars).toBe(Math.round(60 * (1 - getGenre('pop')!.timeline.instRatio)));
    expect(pop120.sections[0]).toEqual({ tag: '[Intro]', lines: 0, syllables: [0, 0] });
    expect(pop120.sections[pop120.sections.length - 1]).toEqual({ tag: '[Outro]', lines: 0, syllables: [0, 0] });

    // 3/4 waltz meter at 96 BPM for 180s -> secPerBar = (60/96)*3 = 1.875s -> 96 bars exact
    const folkWaltz = computeBudget(96, '3', 180, getGenre('folk')!);
    expect(folkWaltz.totalBars).toBe(96);
    expect(folkWaltz.sections.some((s) => s.tag === '[Bridge]' && s.lines > 0)).toBe(true);
    expect(folkWaltz.sections.some((s) => s.tag === '[Instrumental]' && s.lines === 0)).toBe(true);

    // 6/8 compound meter at 75 BPM for 60s -> secPerBar = (60/75)*3 = 2.4s -> 25 bars exact (short timeline)
    const rnbCompound = computeBudget(75, '6', 60, getGenre('rnb')!);
    expect(rnbCompound.totalBars).toBe(25);
    expect(rnbCompound.sections.map((s) => s.tag)).toEqual(getGenre('rnb')!.timeline.short);

    // 2/4 cut march meter at 120 BPM for 30s -> secPerBar = (60/120)*2 = 1.0s -> 30 bars exact (short timeline)
    const marchShort = computeBudget(120, '2', 30, getGenre('punk')!);
    expect(marchShort.totalBars).toBe(30);
    expect(marchShort.sections.map((s) => s.tag)).toEqual(getGenre('punk')!.timeline.short);

    // Extended 240s checks across diverse genres (house, dnb, boombap, metal, jazz)
    const cases: Array<[Parameters<typeof getGenre>[0], number, '2' | '3' | '4' | '6', number]> = [
      ['house', 126, '4', 180],
      ['dnb', 174, '4', 180],
      ['boombap', 90, '4', 240],
      ['metal', 160, '6', 240],
      ['jazz', 110, '3', 120],
    ];

    for (const [id, bpm, meter, dur] of cases) {
      const profile = getGenre(id)!;
      const budget = computeBudget(bpm, meter, dur, profile);
      expect(budget.totalBars).toBeGreaterThanOrEqual(4);
      expect(budget.sungBars).toBeGreaterThanOrEqual(2);
      expect(budget.sungBars).toBeLessThanOrEqual(budget.totalBars);

      for (const section of budget.sections) {
        if (section.lines === 0) {
          expect(section.syllables).toEqual([0, 0]);
        } else {
          expect(section.lines % 2).toBe(0);
          expect(section.lines).toBeGreaterThanOrEqual(2);
          expect(section.syllables[0]).toBeGreaterThan(0);
          expect(section.syllables[1]).toBeGreaterThanOrEqual(section.syllables[0]);
        }
      }
    }

    // House leaves far more instrumental headroom than Boom Bap at identical duration
    const house150 = computeBudget(126, '4', 150, getGenre('house')!);
    const boom150 = computeBudget(90, '4', 150, getGenre('boombap')!);
    const houseLines = house150.sections.reduce((acc, s) => acc + s.lines, 0);
    const boomLines = boom150.sections.reduce((acc, s) => acc + s.lines, 0);
    expect(houseLines).toBeLessThan(boomLines);

    // Vocal genres scale lyric volume proportionally to 120s/180s durations without artificial 6-line chorus caps
    const indie120 = computeBudget(112, '4', 120, getGenre('indie')!);
    const indie180 = computeBudget(112, '4', 180, getGenre('indie')!);
    expect(indie120.sections.reduce((acc, s) => acc + s.lines, 0)).toBeGreaterThanOrEqual(24);
    expect(indie180.sections.reduce((acc, s) => acc + s.lines, 0)).toBeGreaterThanOrEqual(34);
  });
});

describe('Tag Catalog & Strict Schema (backend/agents/vibe/styles.ts)', () => {
  it('embeds all 276 active catalog tags in byte-invariant TAG_CATALOG_PROMPT', () => {
    const all276 = [...GENRE_TAGS, ...PRODUCTION_TAGS, ...MOOD_TAGS, ...VOCAL_TAGS, ...INSTRUMENT_TAGS];
    expect(all276).toHaveLength(276);
    expect(TAG_CATALOG_PROMPT).toContain('INSTRUMENTS (rhythm, keys, strings):');
    for (const tag of all276) {
      expect(TAG_CATALOG_PROMPT).toContain(tag);
    }
  });

  it('builds strict json_schema with exact catalog enums, includes instruments in both schemas, and omits vocal when instrumental=true', () => {
    const vocalSchema = buildTagResponseSchema(false) as any;
    const instSchema = buildTagResponseSchema(true) as any;

    expect(vocalSchema.type).toBe('json_schema');
    expect(vocalSchema.json_schema.strict).toBe(true);
    expect(vocalSchema.json_schema.schema.required).toEqual([
      'genres',
      'production',
      'mood',
      'vocal',
      'instruments',
    ]);
    expect(vocalSchema.json_schema.schema.properties.genres.items.enum).toEqual([...GENRE_TAGS]);
    expect(vocalSchema.json_schema.schema.properties.mood.items.enum).toEqual([...MOOD_TAGS]);

    for (const cat of PRODUCTION_CATEGORIES) {
      const slot = vocalSchema.json_schema.schema.properties.production.properties[cat.id];
      expect(slot.anyOf[0].enum).toEqual(cat.tags.map((t) => t.id));
      expect(slot.anyOf[1]).toEqual({ type: 'null' });
    }
    for (const cat of VOCAL_CATEGORIES) {
      const slot = vocalSchema.json_schema.schema.properties.vocal.properties[cat.id];
      expect(slot.anyOf[0].enum).toEqual(cat.tags.map((t) => t.id));
      expect(slot.anyOf[1]).toEqual({ type: 'null' });
    }
    for (const cat of INSTRUMENT_CATEGORIES) {
      const vocalSlot = vocalSchema.json_schema.schema.properties.instruments.properties[cat.id];
      expect(vocalSlot.anyOf[0].enum).toEqual(cat.tags.map((t) => t.id));
      expect(vocalSlot.anyOf[1]).toEqual({ type: 'null' });

      const instSlot = instSchema.json_schema.schema.properties.instruments.properties[cat.id];
      expect(instSlot.anyOf[0].enum).toEqual(cat.tags.map((t) => t.id));
      expect(instSlot.anyOf[1]).toEqual({ type: 'null' });
    }

    expect(instSchema.json_schema.strict).toBe(true);
    expect(instSchema.json_schema.schema.required).toEqual([
      'genres',
      'production',
      'mood',
      'instruments',
    ]);
    expect(instSchema.json_schema.schema.properties.vocal).toBeUndefined();
  });

  it('sanitizes tags using exact case-insensitive lookup with zero substring guessing and enforces caps', () => {
    // Zero substring guessing: "Poppy" must NOT match "Pop", "Indie" must NOT match "Indie Pop"
    expect(normalizeGenres(['Poppy', 'Indie', 'synth-pop', 'SYNTH-POP'])).toEqual(['Synth-Pop']);
    expect(normalizeMood(['Darkness', 'Nocturnal', 'Moody', 'Sad', 'Dark'])).toEqual([
      'Nocturnal',
      'Moody',
      'Sad',
    ]);

    // Segmented max: 1 per category (Warm & Bright are both in `timbre`)
    expect(normalizeProduction(['Warm', 'Bright', 'Tape Saturation', 'FakeMix'])).toEqual([
      'Warm',
      'Tape Saturation',
    ]);
    expect(normalizeVocal(['Female Vocal', 'Male Vocal', 'Alto', 'Whispered'])).toEqual([
      'Female Vocal',
      'Alto',
      'Whispered',
    ]);
    expect(
      normalizeInstruments([
        '808',
        'Rhodes',
        'Guitar',
        '808 bass',
        'Brushed Drums',
        'rhodes piano',
        'Acoustic Guitar',
        'Cello',
      ]),
    ).toEqual(['808 Bass', 'Rhodes Piano', 'Acoustic Guitar']);

    // Structured object form from json_schema
    const vocalSel = sanitizeTagSelection(
      {
        genres: ['dream pop', 'Hallucinated Genre', 'Shoegaze'],
        production: { timbre: 'airy', production: 'Tape Saturation', mix: 'Deep Reverb', era: null },
        mood: ['Dreamy', 'NotAMood', 'Wistful'],
        vocal: { voice: 'Female Vocal', register: 'Soprano', vocal_timbre: 'Breathy', delivery: 'Legato' },
        instruments: { rhythm: 'brushed drums', keys: 'Analog Polysynth Pad', strings: 'FakeString' },
      },
      false,
    );
    expect(vocalSel).toEqual({
      genres: ['Dream Pop', 'Shoegaze'],
      production: ['Airy', 'Tape Saturation', 'Deep Reverb'],
      mood: ['Dreamy', 'Wistful'],
      vocal: ['Female Vocal', 'Soprano', 'Breathy', 'Legato'],
      instruments: ['Brushed Drums', 'Analog Polysynth Pad'],
    });

    // Instrumental strictly clears vocal while preserving instruments
    const instSel = sanitizeTagSelection(
      {
        genres: ['Techno'],
        production: { timbre: 'Crisp', production: null, mix: 'Sidechain', era: null },
        mood: ['Hypnotic'],
        vocal: { voice: 'Female Vocal', register: 'Alto', vocal_timbre: 'Breathy', delivery: 'Legato' },
        instruments: { rhythm: 'Four-on-the-Floor', keys: 'Arpeggiated Synth', strings: null },
      },
      true,
    );
    expect(instSel.vocal).toEqual([]);
    expect(instSel.genres).toEqual(['Techno']);
    expect(instSel.production).toEqual(['Crisp', 'Sidechain']);
    expect(instSel.instruments).toEqual(['Four-on-the-Floor', 'Arpeggiated Synth']);
  });
});

describe('Authoritative Parameters & Zero-Fallback Normalizers (backend/agents/vibe/parameters.ts)', () => {
  it('exposes authoritative 30-300 BPM, 5-300s duration, and all 51 ISO language codes', () => {
    expect(PARAMETERS_LIBRARY.bpm.min).toBe(30);
    expect(PARAMETERS_LIBRARY.bpm.max).toBe(300);
    expect(PARAMETERS_LIBRARY.keyScale.format).toBe('<Root> <major|minor>');
    expect(PARAMETERS_LIBRARY.audioDuration.min).toBe(5);
    expect(PARAMETERS_LIBRARY.audioDuration.max).toBe(300);
    expect(SUPPORTED_LANGUAGES).toHaveLength(51);

    for (const code of ['yue', 'uk', 'vi', 'th', 'id', 'he', 'el', 'en', 'ja', 'ko', 'zh']) {
      expect(SUPPORTED_LANGUAGES).toContain(code);
    }

    const ctx = getParametersLibraryContext();
    expect(ctx).toContain('30-300');
    expect(ctx).toContain('5-300');
    expect(ctx).toContain('yue');
  });

  it('normalizes keyScale without regex and returns undefined instead of falling back to minor', () => {
    expect(normalizeKeyScale('A minor')).toBe('A minor');
    expect(normalizeKeyScale('  f#   MAJOR  ')).toBe('F# major');
    expect(normalizeKeyScale('Eb minor')).toBe('D# minor');
    expect(normalizeKeyScale('Bb major')).toBe('A# major');
    expect(normalizeKeyScale('F♯ minor')).toBe('F# minor');
    expect(normalizeKeyScale('D♭ major')).toBe('C# major');

    // Zero silent fallback to 'minor'
    expect(normalizeKeyScale('C')).toBeUndefined();
    expect(normalizeKeyScale('C dorian')).toBeUndefined();
    expect(normalizeKeyScale('H minor')).toBeUndefined();
    expect(normalizeKeyScale('C major extra')).toBeUndefined();
    expect(normalizeKeyScale('')).toBeUndefined();
    expect(normalizeKeyScale(null)).toBeUndefined();
  });

  it('normalizes languages across all 51 ISO codes and returns undefined instead of falling back to en', () => {
    expect(normalizeLanguage('yue')).toBe('yue');
    expect(normalizeLanguage('UK')).toBe('uk');
    expect(normalizeLanguage('vi')).toBe('vi');
    expect(normalizeLanguage('th')).toBe('th');
    expect(normalizeLanguage('id')).toBe('id');
    expect(normalizeLanguage('he')).toBe('he');
    expect(normalizeLanguage('el')).toBe('el');
    expect(normalizeLanguage('en-US')).toBe('en');
    expect(normalizeLanguage('zh_CN')).toBe('zh');

    // Zero silent fallback to 'en'
    expect(normalizeLanguage('zz')).toBeUndefined();
    expect(normalizeLanguage('unknown')).toBeUndefined();
    expect(normalizeLanguage('')).toBeUndefined();
    expect(normalizeLanguage(undefined)).toBeUndefined();
  });

  it('normalizes BPM, duration, and timeSignature strictly within authoritative bounds', () => {
    expect(normalizeBpm(30)).toBe(30);
    expect(normalizeBpm(300)).toBe(300);
    expect(normalizeBpm(10)).toBe(30);
    expect(normalizeBpm(400)).toBe(300);
    expect(normalizeBpm(127.6)).toBe(128);
    expect(normalizeBpm(0)).toBeUndefined();
    expect(normalizeBpm(-50)).toBeUndefined();
    expect(normalizeBpm('abc')).toBeUndefined();
    expect(normalizeBpm('')).toBeUndefined();

    expect(normalizeDuration(5)).toBe(5);
    expect(normalizeDuration(300)).toBe(300);
    expect(normalizeDuration(2)).toBe(5);
    expect(normalizeDuration(350)).toBe(300);
    expect(normalizeDuration(123)).toBe(125);
    expect(normalizeDuration(0)).toBeUndefined();
    expect(normalizeDuration(NaN)).toBeUndefined();

    expect(normalizeTimeSignature('4')).toBe('4');
    expect(normalizeTimeSignature('6/8')).toBe('6');
    expect(normalizeTimeSignature('3/4')).toBe('3');
    expect(normalizeTimeSignature('2/4')).toBe('2');
    expect(normalizeTimeSignature('5/4')).toBeUndefined();
    expect(normalizeTimeSignature('7/8')).toBeUndefined();
  });
});
