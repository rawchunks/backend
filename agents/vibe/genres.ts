import type {
  GenreTag,
  InstrumentTag,
  Meter,
  MoodTag,
  Pillar,
  ProductionTag,
  VocalTag,
} from '../../options/catalog.js';

export type Genre =
  | 'pop'
  | 'synthpop'
  | 'dreampop'
  | 'house'
  | 'techno'
  | 'synthwave'
  | 'dnb'
  | 'dubstep'
  | 'trap'
  | 'boombap'
  | 'lofi'
  | 'hiphouse'
  | 'rock'
  | 'indie'
  | 'punk'
  | 'metal'
  | 'rnb'
  | 'soul'
  | 'funk'
  | 'jazz'
  | 'classical'
  | 'folk'
  | 'dembow'
  | 'bossa';

export interface Cadence {
  readonly feel: 'straight' | 'swung' | 'halftime' | 'doubletime' | 'syncopated' | 'rubato';
  readonly verse: readonly [number, number];
  readonly chorus: readonly [number, number];
  readonly bridge: readonly [number, number];
  readonly linesPerBar: number;
  readonly pocket: string;
}

export interface Timeline {
  readonly short: readonly string[];
  readonly standard: readonly string[];
  readonly extended: readonly string[];
  readonly instRatio: number;
}

export interface Profile {
  readonly id: Genre;
  readonly pillar: Pillar;
  readonly tags: readonly GenreTag[];
  readonly bpm: readonly [number, number];
  readonly meters: readonly Meter[];
  readonly keyBias: 'minor' | 'major' | 'balanced';
  readonly duration: number;
  readonly cadence: Cadence;
  readonly timeline: Timeline;
  readonly production: readonly ProductionTag[];
  readonly mood: readonly MoodTag[];
  readonly vocal: readonly VocalTag[];
  readonly caption: readonly InstrumentTag[];
  readonly cues: readonly string[];
}

export interface Budget {
  readonly totalBars: number;
  readonly sungBars: number;
  readonly sections: ReadonlyArray<{
    readonly tag: string;
    readonly lines: number;
    readonly syllables: readonly [number, number];
  }>;
}

const PROFILE_LIST: readonly Profile[] = [
  {
    id: 'pop',
    pillar: 'pop',
    tags: ['Pop', 'Dance-Pop', 'Anthemic Pop', 'K-Pop', 'Hyperpop'],
    bpm: [108, 132],
    meters: ['4'],
    keyBias: 'balanced',
    duration: 150,
    cadence: {
      feel: 'straight',
      verse: [7, 10],
      chorus: [5, 8],
      bridge: [5, 8],
      linesPerBar: 0.5,
      pocket: 'Tight crisp phrasing on beats 1 and 3 in verses; lift into open sustained vowels on the Chorus hook.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Pre-Chorus]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Pre-Chorus]', '[Chorus]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.16,
    },
    production: ['Bright', 'Polished', 'Studio-Polished', 'Wide Stereo', 'Compression'],
    mood: ['Uplifting', 'Energetic', 'Anthemic', 'Euphoric', 'Feel-Good'],
    vocal: ['Female Vocal', 'Male Vocal', 'Airy Pop Vocal', 'Polished Vocals', 'Stacked Harmonies'],
    caption: ['Punchy 808 Kick', 'Crisp Hi-Hats', 'Pluck Synth', 'Synth Pad', 'Electric Guitar'],
    cues: ['[Pre-Chorus]', '[Chorus]', '[building energy]', '[Breakdown]'],
  },
  {
    id: 'synthpop',
    pillar: 'pop',
    tags: ['Synth-Pop', 'Dark Pop', 'City Pop'],
    bpm: [98, 124],
    meters: ['4'],
    keyBias: 'minor',
    duration: 150,
    cadence: {
      feel: 'straight',
      verse: [6, 9],
      chorus: [5, 8],
      bridge: [5, 7],
      linesPerBar: 0.5,
      pocket: 'Sleek conversational pulse locked to the snare backbeat; glide into warm sustained chorus tails.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Pre-Chorus]', '[Chorus]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.22,
    },
    production: ['Warm', 'Analog Warmth', 'Wide Stereo', 'Delay', '80s Synth-Pop'],
    mood: ['Nocturnal', 'Moody', 'Bittersweet', 'Dark', 'Nostalgic'],
    vocal: ['Female Vocal', 'Male Vocal', 'Breathy', 'Silky Vocals', 'Layered Harmonies'],
    caption: ['Drum Machine', 'Analog Polysynth Pad', 'Arpeggiated Synth', 'Slap Bass', 'Rhodes Piano'],
    cues: ['[whispered]', '[Pre-Chorus]', '[Chorus]', '[Breakdown]'],
  },
  {
    id: 'dreampop',
    pillar: 'pop',
    tags: ['Indie Pop', 'Dream Pop', 'Bedroom Pop', 'Chamber Pop'],
    bpm: [76, 112],
    meters: ['4', '6'],
    keyBias: 'balanced',
    duration: 150,
    cadence: {
      feel: 'swung',
      verse: [5, 8],
      chorus: [4, 7],
      bridge: [4, 6],
      linesPerBar: 0.5,
      pocket: 'Unhurried, close-mic breath phrasing; float long open vowels across bar lines with gentle pauses.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.25,
    },
    production: ['Airy', 'Warm', 'Tape Saturation', 'Deep Reverb', 'Lo-Fi Processing'],
    mood: ['Dreamy', 'Wistful', 'Intimate', 'Ethereal', 'Nostalgic'],
    vocal: ['Female Vocal', 'Breathy', 'Whispered', 'Head-Voice', 'Layered Harmonies'],
    caption: ['Jangly Guitars', 'Acoustic Guitar', 'Synth Pad', 'Piano', 'Cinematic String Section'],
    cues: ['[whispered]', '[Bridge]', '[Piano Interlude]', '[Outro]'],
  },
  {
    id: 'house',
    pillar: 'electronic',
    tags: ['EDM', 'House', 'Electro House', 'French House', 'Trance'],
    bpm: [120, 136],
    meters: ['4'],
    keyBias: 'balanced',
    duration: 150,
    cadence: {
      feel: 'straight',
      verse: [4, 7],
      chorus: [3, 6],
      bridge: [3, 6],
      linesPerBar: 0.35,
      pocket: 'Sparse, hypnotic vocal hooks locked to the four-on-the-floor kick; leave open instrumental bars for the Drop.',
    },
    timeline: {
      short: ['[Intro]', '[Build]', '[Chorus]', '[Drop]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Build]', '[Chorus]', '[Drop]', '[Breakdown]', '[Build]', '[Chorus]', '[Drop]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Build]', '[Chorus]', '[Drop]', '[Breakdown]', '[Verse 2]', '[Build]', '[Chorus]', '[Drop]', '[Outro]'],
      instRatio: 0.48,
    },
    production: ['Punchy', 'Polished', 'Sidechain Pumping', 'Wide Stereo', '2010s EDM'],
    mood: ['Euphoric', 'Pumping', 'Uplifting', 'Driving', 'Hypnotic'],
    vocal: ['Female Vocal', 'Vocal Sample', 'Airy Pop Vocal', 'Soaring', 'Backing Vocals'],
    caption: ['Four-on-the-Floor', 'Crisp Hi-Hats', 'Supersaw Synth Lead', 'Pluck Synth', 'Synth Pad'],
    cues: ['[Build]', '[Drop]', '[Breakdown]', '[building energy]'],
  },
  {
    id: 'techno',
    pillar: 'electronic',
    tags: ['Techno', 'Eurobeat', 'Chiptune'],
    bpm: [130, 156],
    meters: ['4'],
    keyBias: 'minor',
    duration: 150,
    cadence: {
      feel: 'straight',
      verse: [3, 6],
      chorus: [3, 6],
      bridge: [2, 5],
      linesPerBar: 0.25,
      pocket: 'Minimal, percussive chant fragments riding the relentless 16th pulse; keep lyrics spare so the groove dominates.',
    },
    timeline: {
      short: ['[Intro]', '[Build]', '[Drop]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Build]', '[Drop]', '[Breakdown]', '[Chorus]', '[Drop]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Build]', '[Drop]', '[Breakdown]', '[Verse 2]', '[Build]', '[Chorus]', '[Drop]', '[Outro]'],
      instRatio: 0.56,
    },
    production: ['Crisp', 'Gritty', 'High-Fidelity', 'Sidechain', 'Distortion'],
    mood: ['Relentless', 'Hypnotic', 'Dark', 'High-Octane', 'Industrial'],
    vocal: ['Vocoder', 'Vocal Sample', 'Staccato', 'Pitched-Down', 'Rhythmic Vocals'],
    caption: ['Four-on-the-Floor', 'Drum Machine', 'Arpeggiated Synth', 'Synth Lead', 'Crisp Hi-Hats'],
    cues: ['[Build]', '[Drop]', '[Breakdown]', '[Drum Break]'],
  },
  {
    id: 'synthwave',
    pillar: 'electronic',
    tags: ['Synthwave'],
    bpm: [96, 122],
    meters: ['4'],
    keyBias: 'minor',
    duration: 150,
    cadence: {
      feel: 'straight',
      verse: [6, 9],
      chorus: [5, 8],
      bridge: [5, 7],
      linesPerBar: 0.5,
      pocket: 'Steady 8th-note forward drive against gated snare hits; deliver nostalgic widescreen hooks with sustained endings.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Instrumental]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.28,
    },
    production: ['Warm', 'Analog Warmth', 'Reverb', 'Retro 80s Synths', '80s Synth-Pop'],
    mood: ['Nostalgic', 'Nocturnal', 'Driving', 'Cinematic', 'Dramatic'],
    vocal: ['Male Vocal', 'Female Vocal', 'Tenor', 'Clean Vocals', 'Soaring'],
    caption: ['Drum Machine', 'Analog Polysynth Pad', 'Arpeggiated Synth', 'Synth Lead', 'Electric Guitar'],
    cues: ['[Pre-Chorus]', '[Chorus]', '[Instrumental]', '[building energy]'],
  },
  {
    id: 'dnb',
    pillar: 'electronic',
    tags: ['Drum and Bass'],
    bpm: [170, 176],
    meters: ['4'],
    keyBias: 'minor',
    duration: 150,
    cadence: {
      feel: 'halftime',
      verse: [6, 10],
      chorus: [4, 7],
      bridge: [4, 7],
      linesPerBar: 0.25,
      pocket: 'Ride the half-time ~87 BPM pulse over 174 BPM breakbeats (1 vocal line per 2 fast bars); legato soul glide or crisp MC bursts.',
    },
    timeline: {
      short: ['[Intro]', '[Build]', '[Chorus]', '[Drop]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Build]', '[Chorus]', '[Drop]', '[Breakdown]', '[Chorus]', '[Drop]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Build]', '[Chorus]', '[Drop]', '[Breakdown]', '[Verse 2]', '[Build]', '[Chorus]', '[Drop]', '[Outro]'],
      instRatio: 0.44,
    },
    production: ['Crisp', 'Punchy', 'High-Fidelity', 'Wide Stereo', 'Delay'],
    mood: ['High-Octane', 'Driving', 'Euphoric', 'Atmospheric', 'Energetic'],
    vocal: ['Female Vocal', 'Soulful', 'Soaring', 'Breathy', 'Legato'],
    caption: ['Amen Breaks', '808 Sub-Bass', 'Synth Pad', 'Rhodes Piano', 'Arpeggiated Synth'],
    cues: ['[Build]', '[Drop]', '[Breakdown]', '[Drum Break]'],
  },
  {
    id: 'dubstep',
    pillar: 'electronic',
    tags: ['Dubstep', 'Future Bass'],
    bpm: [138, 154],
    meters: ['4'],
    keyBias: 'minor',
    duration: 150,
    cadence: {
      feel: 'halftime',
      verse: [5, 8],
      chorus: [4, 7],
      bridge: [4, 6],
      linesPerBar: 0.25,
      pocket: 'Half-time snare lands on beat 3 (~72 BPM feel); build emotional tension into a clean pre-drop focal phrase, then clear space for the Drop.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Build]', '[Drop]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Build]', '[Chorus]', '[Drop]', '[Breakdown]', '[Build]', '[Chorus]', '[Drop]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Build]', '[Chorus]', '[Drop]', '[Breakdown]', '[Verse 2]', '[Build]', '[Chorus]', '[Drop]', '[Outro]'],
      instRatio: 0.46,
    },
    production: ['Punchy', 'Lush', 'Sidechain Pumping', 'High-Fidelity', 'Distortion'],
    mood: ['Explosive', 'Dramatic', 'Emotional', 'Dark', 'Euphoric'],
    vocal: ['Female Vocal', 'Emotional Delivery', 'Soaring', 'Vocal Sample', 'Stacked Harmonies'],
    caption: ['808 Sub-Bass', 'Punchy 808 Kick', 'Supersaw Synth Lead', 'Pluck Synth', 'Synth Pad'],
    cues: ['[Build]', '[Drop]', '[Breakdown]', '[Silence]'],
  },
  {
    id: 'trap',
    pillar: 'hiphop',
    tags: ['Trap', 'Modern Trap', 'Phonk', 'Latin Trap'],
    bpm: [130, 154],
    meters: ['4'],
    keyBias: 'minor',
    duration: 135,
    cadence: {
      feel: 'halftime',
      verse: [10, 15],
      chorus: [5, 9],
      bridge: [6, 10],
      linesPerBar: 0.5,
      pocket: 'Half-time 808 pocket (snare on beat 3): weave triplet bursts and bounce pauses across 2-bar phrases; leave room for (ad-lib) tails.',
    },
    timeline: {
      short: ['[Intro]', '[Chorus]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Chorus]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Chorus]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.18,
    },
    production: ['Punchy', 'Gritty', 'Studio-Polished', 'Compression', 'Distortion'],
    mood: ['Dark', 'Moody', 'Aggressive', 'Nocturnal', 'Brooding'],
    vocal: ['Male Vocal', 'Melodic Rap', 'Rhythmic Vocals', 'Ad-Lib', 'Pitched-Down'],
    caption: ['808 Sub-Bass', 'Punchy 808 Kick', 'Hi-Hat Rolls', 'Crisp Hi-Hats', 'Synth Pad'],
    cues: ['[Chorus]', '[Breakdown]', '[Drum Break]'],
  },
  {
    id: 'boombap',
    pillar: 'hiphop',
    tags: ['Hip-Hop', 'Boom Bap', 'Old School Rap', 'B-Boy Funk Rap'],
    bpm: [84, 102],
    meters: ['4'],
    keyBias: 'minor',
    duration: 150,
    cadence: {
      feel: 'swung',
      verse: [10, 14],
      chorus: [5, 9],
      bridge: [7, 11],
      linesPerBar: 0.85,
      pocket: 'Head-nodding swung kick-snare pocket; pack multisyllabic internal rhymes inside 4-bar thoughts with crisp breath drops on beat 4.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.16,
    },
    production: ['Warm', 'Gritty', 'Vinyl Crackle', 'Tape Saturation', 'Lo-Fi Processing'],
    mood: ['Moody', 'Nostalgic', 'Driving', 'Powerful', 'Laid-Back'],
    vocal: ['Male Vocal', 'Rhythmic Vocals', 'Raw Vocals', 'Spoken Word', 'Ad-Lib'],
    caption: ['Acoustic Drum Kit', '808 Bass', 'Rhodes Piano', 'Slap Bass', 'Piano'],
    cues: ['[Verse 1]', '[Chorus]', '[Drum Break]', '[raspy vocal]'],
  },
  {
    id: 'lofi',
    pillar: 'hiphop',
    tags: ['Lo-Fi Hip-Hop', 'Trip-Hop'],
    bpm: [70, 92],
    meters: ['4'],
    keyBias: 'minor',
    duration: 135,
    cadence: {
      feel: 'swung',
      verse: [6, 9],
      chorus: [4, 7],
      bridge: [4, 7],
      linesPerBar: 0.5,
      pocket: 'Behind-the-beat dusty swing; deliver low-volume, unhurried phrases with generous instrumental silence between couplets.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Chorus]', '[Instrumental]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Chorus]', '[Instrumental]', '[Verse 2]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.34,
    },
    production: ['Warm', 'Vinyl Crackle', 'Lo-Fi Processing', 'Tape Saturation', 'Reverb'],
    mood: ['Chill', 'Nocturnal', 'Cozy', 'Melancholic', 'Atmospheric'],
    vocal: ['Female Vocal', 'Breathy', 'Whispered', 'Spoken Word', 'Smooth Vocals'],
    caption: ['Brushed Drums', 'Rhodes Piano', 'Piano', 'Clean Jazz Guitar', 'Synth Pad'],
    cues: ['[whispered]', '[Instrumental]', '[Piano Interlude]', '[Breakdown]'],
  },
  {
    id: 'hiphouse',
    pillar: 'hiphop',
    tags: ['Electronic Rap', 'Hip-House'],
    bpm: [118, 130],
    meters: ['4'],
    keyBias: 'minor',
    duration: 135,
    cadence: {
      feel: 'straight',
      verse: [8, 12],
      chorus: [4, 8],
      bridge: [6, 9],
      linesPerBar: 0.65,
      pocket: 'Clipped, high-momentum rap syllables locked directly onto the four-on-the-floor club pulse with punchy chanted hooks.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Drop]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Build]', '[Chorus]', '[Drop]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Build]', '[Chorus]', '[Drop]', '[Breakdown]', '[Verse 2]', '[Chorus]', '[Drop]', '[Outro]'],
      instRatio: 0.3,
    },
    production: ['Punchy', 'Crisp', 'Sidechain', 'Compression', 'Studio-Polished'],
    mood: ['Energetic', 'Pumping', 'Driving', 'Fierce', 'Celebratory'],
    vocal: ['Male Vocal', 'Rhythmic Vocals', 'Melodic Rap', 'Call and Response', 'Ad-Lib'],
    caption: ['Four-on-the-Floor', '808 Bass', 'Drum Machine', 'Synth Lead', 'Piano'],
    cues: ['[Build]', '[Drop]', '[Drum Break]', '[building energy]'],
  },
  {
    id: 'rock',
    pillar: 'rock',
    tags: ['Rock', 'Classic Rock', 'Pop-Rock', 'Alternative Rock'],
    bpm: [100, 136],
    meters: ['4'],
    keyBias: 'balanced',
    duration: 180,
    cadence: {
      feel: 'straight',
      verse: [7, 10],
      chorus: [5, 8],
      bridge: [5, 8],
      linesPerBar: 0.5,
      pocket: 'Lean forward against the live snare backbeat; hold back in Verse 1 so the Chorus belt and Guitar Solo hit with lift.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Guitar Solo]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Pre-Chorus]', '[Chorus]', '[Guitar Solo]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.24,
    },
    production: ['Raw', 'Punchy', 'Live Room Recording', 'Distortion', 'Wide Stereo'],
    mood: ['Driving', 'Anthemic', 'Energetic', 'Powerful', 'Emotional'],
    vocal: ['Male Vocal', 'Raspy Vocal', 'Chest Voice', 'Powerful Belting', 'Raw Vocals'],
    caption: ['Acoustic Drum Kit', 'Electric Guitar', 'Distorted Electric Guitars', 'Hammond B3 Organ', 'Piano'],
    cues: ['[Pre-Chorus]', '[Chorus]', '[Guitar Solo]', '[raspy vocal]', '[building energy]'],
  },
  {
    id: 'indie',
    pillar: 'rock',
    tags: ['Indie Rock', 'Post-Punk', 'Shoegaze', 'Post-Rock'],
    bpm: [95, 142],
    meters: ['4'],
    keyBias: 'minor',
    duration: 165,
    cadence: {
      feel: 'straight',
      verse: [6, 9],
      chorus: [4, 8],
      bridge: [4, 7],
      linesPerBar: 0.5,
      pocket: 'Understated, slightly detached vocal phrasing riding motorik or jangly guitars; let reverb tails and instrumental swells breathe.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Instrumental]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Bridge]', '[Instrumental]', '[Chorus]', '[Outro]'],
      instRatio: 0.3,
    },
    production: ['Raw', 'Lush', 'Live Room Recording', 'Wall of Sound', 'Deep Reverb'],
    mood: ['Moody', 'Bittersweet', 'Brooding', 'Dreamy', 'Nostalgic'],
    vocal: ['Male Vocal', 'Baritone', 'Raw Vocals', 'Breathy', 'Emotional Delivery'],
    caption: ['Jangly Guitars', 'Acoustic Drum Kit', 'Electric Guitar', 'Synth Pad', 'Distorted Electric Guitars'],
    cues: ['[Instrumental]', '[Breakdown]', '[Bridge]', '[whispered]'],
  },
  {
    id: 'punk',
    pillar: 'rock',
    tags: ['Punk Rock', 'Grunge'],
    bpm: [115, 185],
    meters: ['4'],
    keyBias: 'minor',
    duration: 120,
    cadence: {
      feel: 'doubletime',
      verse: [5, 8],
      chorus: [4, 7],
      bridge: [4, 6],
      linesPerBar: 0.5,
      pocket: 'Urgent, snarling short bursts riding downstroke power chords; zero ornate filler — hit the Chorus fast and hard.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Bridge]', '[Chorus]', '[End]'],
      extended: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Breakdown]', '[Bridge]', '[Chorus]', '[End]'],
      instRatio: 0.16,
    },
    production: ['Raw', 'Gritty', 'Live Recording', 'High-Gain Distortion', '90s Grunge'],
    mood: ['Aggressive', 'Fierce', 'Frantic', 'Driving', 'Explosive'],
    vocal: ['Male Vocal', 'Raw Vocals', 'Raspy Vocal', 'Powerful Belting', 'Staccato'],
    caption: ['Distorted Electric Guitars', 'Palm Muting', 'Acoustic Drum Kit', 'Electric Guitar'],
    cues: ['[Chorus]', '[Breakdown]', '[raspy vocal]', '[End]'],
  },
  {
    id: 'metal',
    pillar: 'rock',
    tags: ['Heavy Metal', 'Symphonic Metal'],
    bpm: [120, 180],
    meters: ['4', '6'],
    keyBias: 'minor',
    duration: 180,
    cadence: {
      feel: 'doubletime',
      verse: [6, 10],
      chorus: [5, 8],
      bridge: [4, 7],
      linesPerBar: 0.4,
      pocket: 'Galloping riff-locked phrasing with stark dynamic contrast: clipped rhythmic verse attacks exploding into soaring sustained Chorus lines.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Guitar Solo]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Pre-Chorus]', '[Chorus]', '[Breakdown]', '[Guitar Solo]', '[Chorus]', '[Outro]'],
      instRatio: 0.3,
    },
    production: ['Punchy', 'High-Fidelity', 'High-Gain Distortion', 'Wall of Sound', 'Cathedral Reverb'],
    mood: ['Fierce', 'Heroic', 'Dramatic', 'Menacing', 'Powerful'],
    vocal: ['Powerful Belting', 'Screamed Vocals', 'Soaring', 'Operatic', 'Choir'],
    caption: ['Distorted Electric Guitars', 'Palm Muting', 'Acoustic Drum Kit', 'Cinematic String Section', 'French Horn Fanfare'],
    cues: ['[Pre-Chorus]', '[Chorus]', '[Breakdown]', '[Guitar Solo]', '[building energy]'],
  },
  {
    id: 'rnb',
    pillar: 'rnb',
    tags: ['R&B', 'Contemporary R&B', 'Slow Jam'],
    bpm: [64, 98],
    meters: ['4', '6'],
    keyBias: 'minor',
    duration: 165,
    cadence: {
      feel: 'syncopated',
      verse: [6, 10],
      chorus: [4, 8],
      bridge: [5, 8],
      linesPerBar: 0.55,
      pocket: 'Silky syncopated pocket tucked just behind the beat; leave open vowel room at line ends for melismatic runs and (harmony) echoes.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Pre-Chorus]', '[Chorus]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.18,
    },
    production: ['Smooth', 'Warm', 'Polished', 'Wide Stereo', 'Reverb'],
    mood: ['Intimate', 'Romantic', 'Moody', 'Nocturnal', 'Vulnerable'],
    vocal: ['Female Vocal', 'Male Vocal', 'Silky Vocals', 'Falsetto', 'Layered Harmonies'],
    caption: ['808 Sub-Bass', 'Rhodes Piano', 'Synth Pad', 'Crisp Hi-Hats', 'Clean Jazz Guitar'],
    cues: ['[whispered]', '[Pre-Chorus]', '[Chorus]', '[Bridge]'],
  },
  {
    id: 'soul',
    pillar: 'rnb',
    tags: ['Neo-Soul', 'Classic Soul', 'Vintage Soul', 'Soul', 'Gospel', 'Rhythm and Blues', 'Blues'],
    bpm: [72, 112],
    meters: ['4', '6'],
    keyBias: 'balanced',
    duration: 165,
    cadence: {
      feel: 'swung',
      verse: [6, 10],
      chorus: [4, 8],
      bridge: [5, 8],
      linesPerBar: 0.65,
      pocket: 'Loose, deeply felt behind-the-beat swing; build emotional testimony with call-and-response (backing) harmonies and dynamic swells.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Bridge]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Bridge]', '[Piano Interlude]', '[Chorus]', '[Outro]'],
      instRatio: 0.2,
    },
    production: ['Warm', 'Analog Warmth', 'Tape Saturation', 'Live Room Recording', 'Reverb'],
    mood: ['Heartfelt', 'Emotional', 'Uplifting', 'Bittersweet', 'Nostalgic'],
    vocal: ['Soulful', 'Warm Soulful Vocal', 'Gospel Choir', 'Call and Response', 'Vibrato'],
    caption: ['Hammond B3 Organ', 'Wurlitzer Electric Piano', 'Rhodes Piano', 'Acoustic Drum Kit', 'Clean Jazz Guitar'],
    cues: ['[Chorus]', '[Bridge]', '[building energy]', '[raspy vocal]'],
  },
  {
    id: 'funk',
    pillar: 'rnb',
    tags: ['Funk', 'Disco'],
    bpm: [104, 126],
    meters: ['4'],
    keyBias: 'major',
    duration: 150,
    cadence: {
      feel: 'syncopated',
      verse: [6, 9],
      chorus: [4, 7],
      bridge: [4, 7],
      linesPerBar: 0.5,
      pocket: 'Clipped 16th-note percussive syllables locked to the slap bass and hi-hat pocket; answer lead calls with tight (backing) chants.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Breakdown]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Pre-Chorus]', '[Chorus]', '[Drum Break]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.26,
    },
    production: ['Punchy', 'Crisp', 'Analog Warmth', 'Compression', 'Wide Stereo'],
    mood: ['Feel-Good', 'Upbeat', 'Celebratory', 'Playful', 'Vibrant'],
    vocal: ['Call and Response', 'Falsetto', 'Rhythmic Vocals', 'Backing Vocals', 'Soulful'],
    caption: ['Slap Bass', 'Electric Guitar', 'Acoustic Drum Kit', 'Wurlitzer Electric Piano', 'Cinematic String Section'],
    cues: ['[Chorus]', '[Breakdown]', '[Drum Break]'],
  },
  {
    id: 'jazz',
    pillar: 'jazz',
    tags: ['Jazz', 'Smooth Jazz', 'Bebop', 'Cool Jazz', 'Classic Jazz', 'Lo-Fi Jazz', 'Big Band', 'Swing'],
    bpm: [80, 160],
    meters: ['4', '3'],
    keyBias: 'balanced',
    duration: 165,
    cadence: {
      feel: 'swung',
      verse: [6, 9],
      chorus: [5, 8],
      bridge: [5, 8],
      linesPerBar: 0.5,
      pocket: 'Conversational triplet-swing phrasing floating across walking bass and brushed drums; leave open instrumental space for solos.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Chorus]', '[Piano Interlude]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Chorus]', '[Bridge]', '[Piano Interlude]', '[Verse 2]', '[Chorus]', '[Outro]'],
      instRatio: 0.36,
    },
    production: ['Warm', 'Smooth', 'Live Room Recording', 'Analog Warmth', 'Reverb'],
    mood: ['Relaxed', 'Cozy Cafe Atmosphere', 'Laid-Back', 'Romantic', 'Nocturnal'],
    vocal: ['Crooning Vocals', 'Alto', 'Baritone', 'Smooth Vocals', 'Legato'],
    caption: ['Brushed Drums', 'Clean Jazz Guitar', 'Concert Grand Piano', 'Rhodes Piano', 'Piano'],
    cues: ['[Piano Interlude]', '[Instrumental]', '[Bridge]', '[Outro]'],
  },
  {
    id: 'classical',
    pillar: 'jazz',
    tags: ['Classical', 'Chamber Music', 'Romantic Era', 'Orchestral'],
    bpm: [60, 120],
    meters: ['3', '4', '6'],
    keyBias: 'balanced',
    duration: 180,
    cadence: {
      feel: 'rubato',
      verse: [5, 8],
      chorus: [4, 7],
      bridge: [4, 7],
      linesPerBar: 0.4,
      pocket: 'Expansive legato vocal arcs aligned to orchestral swells and rubato phrasing; favor sustained pure vowels and spacious silence.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Instrumental]', '[Chorus]', '[Bridge]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Instrumental]', '[Chorus]', '[Piano Interlude]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.45,
    },
    production: ['Lush', 'Clean', 'High-Fidelity', 'Cathedral Reverb', 'Wide Stereo'],
    mood: ['Cinematic', 'Dramatic', 'Poignant', 'Heroic', 'Ethereal'],
    vocal: ['Choir', 'Ethereal Choir', 'Soprano', 'Operatic', 'Operatic Delivery'],
    caption: ['Cinematic String Section', 'Concert Grand Piano', 'Violin', 'Cello', 'French Horn Fanfare'],
    cues: ['[Instrumental]', '[Piano Interlude]', '[building energy]', '[Silence]'],
  },
  {
    id: 'folk',
    pillar: 'world',
    tags: ['Folk', 'Indie Folk', 'Americana', 'Country', 'Bluegrass'],
    bpm: [76, 134],
    meters: ['4', '3', '6'],
    keyBias: 'major',
    duration: 165,
    cadence: {
      feel: 'straight',
      verse: [7, 10],
      chorus: [5, 8],
      bridge: [5, 8],
      linesPerBar: 0.55,
      pocket: 'Clear, unhurried storytelling diction over acoustic picking or strumming; lock rhymes naturally to the guitar downstroke.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Bridge]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Instrumental]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.18,
    },
    production: ['Warm', 'Raw', 'Live Room Recording', 'Analog Warmth', 'Reverb'],
    mood: ['Heartfelt', 'Nostalgic', 'Wistful', 'Pastoral', 'Bittersweet'],
    vocal: ['Male Vocal', 'Female Vocal', 'Twangy Vocals', 'Clean Vocals', 'Backing Vocals'],
    caption: ['Acoustic Guitar', 'Fingerpicking', 'Violin', 'Honky-Tonk Piano', 'Acoustic Drum Kit'],
    cues: ['[Verse 1]', '[Chorus]', '[Bridge]', '[Instrumental]'],
  },
  {
    id: 'dembow',
    pillar: 'world',
    tags: ['Reggaeton', 'Latin Pop', 'Samba', 'Afrobeat', 'Reggae'],
    bpm: [88, 118],
    meters: ['4'],
    keyBias: 'balanced',
    duration: 150,
    cadence: {
      feel: 'syncopated',
      verse: [7, 10],
      chorus: [4, 8],
      bridge: [5, 8],
      linesPerBar: 0.55,
      pocket: 'Syncopated tresillo/dembow bounce; ride offbeat accents with rhythmic vowel bounce and catchy call-and-response hooks.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Chorus]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Chorus]', '[Verse 1]', '[Pre-Chorus]', '[Chorus]', '[Verse 2]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.2,
    },
    production: ['Punchy', 'Warm', 'Studio-Polished', 'Wide Stereo', 'Delay'],
    mood: ['Vibrant', 'Feel-Good', 'Upbeat', 'Celebratory', 'Romantic'],
    vocal: ['Male Vocal', 'Female Vocal', 'Rhythmic Vocals', 'Melodic Rap', 'Call and Response'],
    caption: ['808 Sub-Bass', 'Drum Machine', 'Nylon Guitar', 'Pluck Synth', 'Clean Jazz Guitar'],
    cues: ['[Chorus]', '[Pre-Chorus]', '[Breakdown]', '[Drum Break]'],
  },
  {
    id: 'bossa',
    pillar: 'world',
    tags: ['Bossa Nova', 'Flamenco'],
    bpm: [84, 132],
    meters: ['4', '3'],
    keyBias: 'balanced',
    duration: 150,
    cadence: {
      feel: 'syncopated',
      verse: [5, 8],
      chorus: [4, 7],
      bridge: [4, 7],
      linesPerBar: 0.5,
      pocket: 'Delicate syncopated nylon-guitar counter-rhythm; float intimate syllables lightly across the bar without pushing the tempo.',
    },
    timeline: {
      short: ['[Intro]', '[Verse 1]', '[Chorus]', '[Outro]'],
      standard: ['[Intro]', '[Verse 1]', '[Chorus]', '[Instrumental]', '[Verse 2]', '[Chorus]', '[Outro]'],
      extended: ['[Intro]', '[Verse 1]', '[Chorus]', '[Instrumental]', '[Verse 2]', '[Bridge]', '[Chorus]', '[Outro]'],
      instRatio: 0.3,
    },
    production: ['Warm', 'Airy', 'Live Room Recording', 'Analog Warmth', 'Reverb'],
    mood: ['Relaxed', 'Romantic', 'Intimate', 'Wistful', 'Cozy'],
    vocal: ['Female Vocal', 'Breathy', 'Smooth Vocals', 'Legato', 'Emotional Delivery'],
    caption: ['Nylon Guitar', 'Fingerpicking', 'Brushed Drums', 'Piano', 'Cello'],
    cues: ['[whispered]', '[Instrumental]', '[Bridge]', '[Outro]'],
  },
];

// Compile-time exhaustiveness guard: every single one of the 84 GENRE_TAGS in catalog.ts MUST map here.
export const TAG_TO_GENRE: Readonly<Record<GenreTag, Genre>> = Object.freeze({
  'Pop': 'pop',
  'Dance-Pop': 'pop',
  'Anthemic Pop': 'pop',
  'K-Pop': 'pop',
  'Hyperpop': 'pop',
  'Synth-Pop': 'synthpop',
  'Dark Pop': 'synthpop',
  'City Pop': 'synthpop',
  'Indie Pop': 'dreampop',
  'Dream Pop': 'dreampop',
  'Bedroom Pop': 'dreampop',
  'Chamber Pop': 'dreampop',
  'EDM': 'house',
  'House': 'house',
  'Electro House': 'house',
  'French House': 'house',
  'Trance': 'house',
  'Techno': 'techno',
  'Eurobeat': 'techno',
  'Chiptune': 'techno',
  'Synthwave': 'synthwave',
  'Drum and Bass': 'dnb',
  'Dubstep': 'dubstep',
  'Future Bass': 'dubstep',
  'Trap': 'trap',
  'Modern Trap': 'trap',
  'Phonk': 'trap',
  'Latin Trap': 'trap',
  'Hip-Hop': 'boombap',
  'Boom Bap': 'boombap',
  'Old School Rap': 'boombap',
  'B-Boy Funk Rap': 'boombap',
  'Lo-Fi Hip-Hop': 'lofi',
  'Trip-Hop': 'lofi',
  'Electronic Rap': 'hiphouse',
  'Hip-House': 'hiphouse',
  'Rock': 'rock',
  'Classic Rock': 'rock',
  'Pop-Rock': 'rock',
  'Alternative Rock': 'rock',
  'Indie Rock': 'indie',
  'Post-Punk': 'indie',
  'Shoegaze': 'indie',
  'Post-Rock': 'indie',
  'Punk Rock': 'punk',
  'Grunge': 'punk',
  'Heavy Metal': 'metal',
  'Symphonic Metal': 'metal',
  'R&B': 'rnb',
  'Contemporary R&B': 'rnb',
  'Slow Jam': 'rnb',
  'Neo-Soul': 'soul',
  'Classic Soul': 'soul',
  'Vintage Soul': 'soul',
  'Soul': 'soul',
  'Gospel': 'soul',
  'Rhythm and Blues': 'soul',
  'Blues': 'soul',
  'Funk': 'funk',
  'Disco': 'funk',
  'Jazz': 'jazz',
  'Smooth Jazz': 'jazz',
  'Bebop': 'jazz',
  'Cool Jazz': 'jazz',
  'Classic Jazz': 'jazz',
  'Lo-Fi Jazz': 'jazz',
  'Big Band': 'jazz',
  'Swing': 'jazz',
  'Classical': 'classical',
  'Chamber Music': 'classical',
  'Romantic Era': 'classical',
  'Orchestral': 'classical',
  'Folk': 'folk',
  'Indie Folk': 'folk',
  'Americana': 'folk',
  'Country': 'folk',
  'Bluegrass': 'folk',
  'Reggaeton': 'dembow',
  'Latin Pop': 'dembow',
  'Samba': 'dembow',
  'Afrobeat': 'dembow',
  'Reggae': 'dembow',
  'Bossa Nova': 'bossa',
  'Flamenco': 'bossa',
});

export const GENRE_IDS: readonly Genre[] = Object.freeze(PROFILE_LIST.map((p) => p.id));

export const GENRES: ReadonlyMap<Genre, Profile> = new Map(
  PROFILE_LIST.map((p) => [p.id, Object.freeze(p)]),
);

const METER_LABEL: Readonly<Record<Meter, string>> = Object.freeze({
  '4': '4/4',
  '3': '3/4',
  '6': '6/8',
  '2': '2/4',
});

export const GENRE_INDEX: string = [
  'GENRES (pick primary genre, optional blend; follow BPM/meter unless audio overrides):',
  ...PROFILE_LIST.map(
    (p) =>
      `${p.id}(${p.bpm[0]}-${p.bpm[1]},${p.meters.map((m) => METER_LABEL[m]).join('/')}): ${p.tags.join(',')}`,
  ),
].join('\n');

const INSTRUMENTAL_SECTION_TAGS = new Set<string>([
  '[Intro]',
  '[Outro]',
  '[End]',
  '[Drop]',
  '[Instrumental]',
  '[inst]',
  '[Guitar Solo]',
  '[Piano Interlude]',
  '[Drum Break]',
  '[Silence]',
]);

const PRE_CHORUS_TAGS = new Set<string>(['[Pre-Chorus]', '[Build]']);
const BRIDGE_TAGS = new Set<string>(['[Bridge]', '[Breakdown]']);
const CHORUS_TAGS = new Set<string>(['[Chorus]']);

function resolveProfile(input: Genre | Profile | undefined): Profile | undefined {
  if (!input) return undefined;
  return typeof input === 'string' ? GENRES.get(input) : input;
}

export function getGenre(id: unknown): Profile | undefined {
  if (typeof id !== 'string') return undefined;
  return GENRES.get(id.trim().toLowerCase() as Genre);
}

export function renderGenreCard(primary: Genre | Profile, blend?: Genre | Profile): string {
  const main = resolveProfile(primary);
  if (!main) return '';
  const secondary = resolveProfile(blend);
  const validBlend = secondary && secondary.id !== main.id ? secondary : undefined;

  const sonicCues = validBlend
    ? Array.from(new Set([...main.caption, ...validBlend.caption.slice(0, 2)]))
    : main.caption;

  return [
    `[GENRE: ${main.id}${validBlend ? ` × ${validBlend.id}` : ''} | ${main.cadence.feel} feel | ${main.bpm[0]}-${main.bpm[1]} BPM]`,
    `- Pocket: ${main.cadence.pocket}`,
    `- Syllables/Line: Verse ${main.cadence.verse[0]}-${main.cadence.verse[1]} | Chorus ${main.cadence.chorus[0]}-${main.cadence.chorus[1]} | Bridge ${main.cadence.bridge[0]}-${main.cadence.bridge[1]}`,
    `- Silent Sonic Reference (rhythm feel only, never sing instrument names): ${sonicCues.join(', ')}`,
    `- Idiomatic Cues: ${main.cues.join(', ')}`,
  ].join('\n');
}

export function renderAffinityHint(primary: Genre | Profile, blend?: Genre | Profile): string {
  const main = resolveProfile(primary);
  if (!main) return '';
  const secondary = resolveProfile(blend);
  const validBlend = secondary && secondary.id !== main.id ? secondary : undefined;

  const genres = validBlend
    ? Array.from(new Set([...main.tags, ...validBlend.tags]))
    : main.tags;
  const production = validBlend
    ? Array.from(new Set([...main.production, ...validBlend.production.slice(0, 2)]))
    : main.production;
  const mood = validBlend
    ? Array.from(new Set([...main.mood, ...validBlend.mood.slice(0, 2)]))
    : main.mood;
  const vocal = validBlend
    ? Array.from(new Set([...main.vocal, ...validBlend.vocal.slice(0, 2)]))
    : main.vocal;
  const instruments = validBlend
    ? Array.from(new Set([...main.caption, ...validBlend.caption.slice(0, 2)]))
    : main.caption;

  return [
    `Genre Affinity (${main.id}${validBlend ? ` + ${validBlend.id}` : ''}):`,
    `- Genres: ${genres.join(', ')}`,
    `- Production: ${production.join(', ')}`,
    `- Mood: ${mood.join(', ')}`,
    `- Vocal: ${vocal.join(', ')}`,
    `- Instruments: ${instruments.join(', ')}`,
  ].join('\n');
}

export function computeBudget(
  bpm: number,
  meter: Meter,
  durationSec: number,
  profile: Profile,
): Budget {
  const safeBpm = Math.max(30, Math.min(300, bpm));
  const safeDuration = Math.max(5, Math.min(300, durationSec));
  const quarterBeatsPerBar = meter === '3' ? 3 : meter === '2' ? 2 : meter === '6' ? 3 : 4;
  const secPerBar = (60 / safeBpm) * quarterBeatsPerBar;

  const totalBars = Math.max(4, Math.round(safeDuration / secPerBar));
  const sungBars = Math.max(2, Math.round(totalBars * (1 - profile.timeline.instRatio)));

  const template =
    safeDuration <= 65
      ? profile.timeline.short
      : safeDuration <= 155
        ? profile.timeline.standard
        : profile.timeline.extended;

  const weights: number[] = template.map((tag) => {
    if (INSTRUMENTAL_SECTION_TAGS.has(tag)) return 0;
    if (PRE_CHORUS_TAGS.has(tag)) return 0.5;
    if (BRIDGE_TAGS.has(tag)) return 0.65;
    return 1.0;
  });

  const weightSum = weights.reduce<number>((acc, w) => acc + w, 0);
  const sungCount = weights.filter((w) => w > 0).length;
  const sungSeconds = safeDuration * (1 - profile.timeline.instRatio);
  const barDrivenLines = Math.round(sungBars * profile.cadence.linesPerBar);
  const vocalFloorLines =
    profile.timeline.instRatio < 0.35 ? Math.round(sungSeconds / 3.8) : 0;
  const totalLines = Math.max(sungCount * 2, barDrivenLines, vocalFloorLines);

  const sections = template.map((tag, idx) => {
    const w = weights[idx];
    if (w === 0 || weightSum === 0) {
      return { tag, lines: 0, syllables: [0, 0] as const };
    }
    const rawLines = Math.max(2, Math.round((totalLines * w) / weightSum));
    const isPre = PRE_CHORUS_TAGS.has(tag);
    const isBridge = BRIDGE_TAGS.has(tag);
    const isChorus = CHORUS_TAGS.has(tag);

    const lines = rawLines % 2 === 1 ? rawLines + 1 : rawLines;

    const syllables = isChorus
      ? profile.cadence.chorus
      : isPre || isBridge
        ? profile.cadence.bridge
        : profile.cadence.verse;

    return { tag, lines, syllables };
  });

  return { totalBars, sungBars, sections };
}
