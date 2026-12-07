import { extractAudioFeaturesFromWav, type Features } from './dsp.js';

export interface Transcript {
  text: string;
  language: string;
  isLexical: boolean;
  flaggedAs?: 'lexical_speech_or_lyrics' | 'non_lexical_hum_or_indiscernible';
  provider: 'cartesia' | 'elevenlabs' | 'none';
}

export interface Analysis {
  prompt: string;
  features: Features;
  stt: Transcript;
}

const NON_LEXICAL_VOCABLES = new Set([
  'm', 'mm', 'mmm', 'mmmm', 'hm', 'hmm', 'hmmm', 'hmmmm', 'mhm', 'mhmm', 'mmhm', 'mmhmm',
  'uh', 'uhh', 'uhhh', 'um', 'umm', 'ummm', 'uhm', 'huh', 'uhhuh', 'nuh', 'nuhuh',
  'eh', 'ehh', 'ah', 'ahh', 'ahhh', 'oh', 'ohh', 'ohhh', 'ooh', 'oo', 'ooo', 'aww', 'aw', 'ew',
  'hmph', 'mph', 'mmph', 'hem', 'em',
  'pum', 'pom', 'pam', 'pim', 'pem', 'pumm', 'pumpum',
  'bum', 'bom', 'bam', 'bim', 'bem', 'bumm', 'bambam', 'bumbum',
  'dum', 'dom', 'dam', 'dim', 'dem', 'dumm', 'dumdum', 'badum', 'badaboom',
  'tum', 'tom', 'tam', 'tim', 'tem', 'tumm', 'tumtum', 'tamtam',
  'num', 'nom', 'nam', 'nim', 'nem', 'rum', 'rom', 'ram', 'lum', 'lom', 'lam',
  'pap', 'pep', 'pip', 'pop', 'pup', 'bap', 'bep', 'bip', 'bop', 'bup', 'boop',
  'dap', 'dep', 'dip', 'dop', 'dup', 'tap', 'tep', 'tip', 'tup', 'kap', 'kep', 'kip', 'kop', 'kup',
  'la', 'lala', 'lalala', 'lalalala', 'lo', 'lolo', 'lu', 'lulu', 'le', 'lele', 'li', 'lili',
  'da', 'dada', 'dadada', 'dodo', 'doo', 'doodoo', 'du', 'dudu', 'de', 'dede', 'di', 'didi',
  'ba', 'baba', 'bada', 'bah', 'bo', 'bobo', 'boo', 'booboo', 'bu', 'bubu', 'bebe', 'bi', 'bibi',
  'na', 'nana', 'nanana', 'nah', 'noo', 'nu', 'nunu', 'ne', 'nene', 'ni', 'nini',
  'pa', 'papa', 'papapa', 'pah', 'po', 'popo', 'poo', 'pu', 'pupu', 'pe', 'pepe', 'pi', 'pipi',
  'ma', 'mama', 'mah', 'mo', 'momo', 'moo', 'mu', 'mumu', 'mi', 'mimi',
  'ta', 'tata', 'tah', 'toto', 'tu', 'tutu', 'te', 'tete', 'ti', 'titi',
  'ka', 'kaka', 'kah', 'ko', 'koko', 'ku', 'kuku', 'ke', 'keke', 'ki', 'kiki',
  'ga', 'gaga', 'gah', 'gogo', 'gu', 'gugu', 'ge', 'gege', 'gi', 'gigi',
  'ha', 'haha', 'hahaha', 'hah', 'hehe', 'hee', 'hihi', 'ho', 'hoho', 'hu', 'huhu',
  'ya', 'yaya', 'yah', 'yo', 'yoyo', 'yu', 'ye', 'wa', 'wawa', 'wah', 'wo', 'wowo', 'woah', 'whoa', 'wu',
  'sha', 'sho', 'shu', 'shh', 'shhh', 'psh', 'tss', 'tsss', 'chk', 'chka', 'brr', 'brrr', 'grr', 'zzz',
  'boom', 'boomboom', 'kaboom', 'zoom', 'ding', 'dong', 'bing', 'bong', 'ping', 'pong', 'ting', 'tong',
]);

const WHISPER_NON_SPEECH_HALLUCINATIONS = new Set([
  'thank you',
  'thank you very much',
  'thanks for watching',
  'thanks for listening',
  'thank you for watching',
  'subtitles by',
  'you',
  'bye',
  'bye bye',
  'the end',
  'music',
  'humming',
  'singing',
]);

const SHORT_FUNCTION_WORDS = new Set([
  'i', 'a', 'an', 'to', 'in', 'on', 'at', 'of', 'or', 'so', 'by', 'is', 'it', 'be', 'do', 'go', 'no', 'we', 'us', 'my', 'me', 'he', 'up', 'if', 'as',
]);

export function decodeAudioDataUrl(audioInput: string): { buffer: Buffer; mimeType: string; ext: string } {
  const trimmed = audioInput.trim();
  const match = trimmed.match(/^data:(audio\/[a-zA-Z0-9.+_-]+)(?:;[^,]*)?;base64,(.+)$/s);
  if (match) {
    const mimeType = match[1].toLowerCase();
    const buffer = Buffer.from(match[2], 'base64');
    const ext = mimeType.includes('webm')
      ? 'webm'
      : mimeType.includes('ogg')
        ? 'ogg'
        : mimeType.includes('mp4') || mimeType.includes('m4a')
          ? 'm4a'
          : mimeType.includes('mp3') || mimeType.includes('mpeg')
            ? 'mp3'
            : 'wav';
    return { buffer, mimeType, ext };
  }
  return { buffer: Buffer.from(trimmed, 'base64'), mimeType: 'audio/wav', ext: 'wav' };
}

function isVocableWord(rawWord: string): boolean {
  const w = rawWord.toLowerCase().replace(/[^a-z0-9']/g, '');
  if (!w) return true;
  if (w === 'a' || w === 'i') return false;
  if (NON_LEXICAL_VOCABLES.has(w)) return true;
  if (w.length === 1) return true;
  if (/^[mhn]+$/.test(w)) return true;
  if (/(.)\1\1/.test(w)) return true;
  if (
    /^(?:la|lo|lu|da|do|du|ba|bo|bu|na|no|nu|pa|po|pu|ta|to|tu|ka|ko|ku|ha|ho|hu|hm|mm|uh|um|pum|pom|pam|bum|bom|bam|dum|dom|dam|tum|tom|tam|bap|bop|bip|pap|pop|pup){2,}$/.test(
      w,
    )
  ) {
    return true;
  }
  return false;
}

export function isLexicalTranscript(text: string): boolean {
  const strippedTags = text
    .toLowerCase()
    .replace(/\([^)]*\)|\[[^\]]*\]|\*[^*]*\*|[♪♫]+/g, ' ')
    .replace(/\b(?:m\s+h\s+m|m\s+m\s+h\s+m|h\s+m\s+m|m\s+m+)\b/g, ' mhm ')
    .replace(/[^a-z0-9\s']/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  if (!strippedTags) return false;
  if (WHISPER_NON_SPEECH_HALLUCINATIONS.has(strippedTags)) return false;

  const words = strippedTags.split(/\s+/).filter(Boolean);
  if (words.length === 0) return false;

  let vocableCount = 0;
  const meaningfulWords: string[] = [];

  for (const w of words) {
    if (isVocableWord(w)) {
      vocableCount++;
      continue;
    }
    if (SHORT_FUNCTION_WORDS.has(w) || w.length <= 2) {
      continue;
    }
    meaningfulWords.push(w);
  }

  const uniqueMeaningful = new Set(meaningfulWords);
  if (vocableCount / words.length >= 0.5 && uniqueMeaningful.size < 3) {
    return false;
  }

  return (
    (meaningfulWords.length >= 2 && uniqueMeaningful.size >= 2) ||
    (words.length === 1 && vocableCount === 0 && meaningfulWords.length === 1 && meaningfulWords[0].length >= 5)
  );
}

export function sanitizeLexicalTranscript(text: string): string {
  const withoutTags = text
    .replace(/\([^)]*\)|\[[^\]]*\]|\*[^*]*\*|[♪♫]+/g, ' ')
    .replace(/\b(?:[Mm]\s+[Hh]\s+[Mm]|[Mm]\s+[Mm]\s+[Hh]\s+[Mm]|[Hh]\s+[Mm]\s+[Mm])\b/g, ' ');

  const tokens = withoutTags.split(/\s+/).filter(Boolean);
  const kept = tokens.filter((tok) => {
    const clean = tok.toLowerCase().replace(/[^a-z0-9']/g, '');
    if (!clean) return false;
    return !isVocableWord(clean);
  });

  return kept
    .join(' ')
    .replace(/^[,.;:!?\-\s]+|[,.;:!?\-\s]+$/g, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function buildTranscript(rawText: string, language: string, provider: 'cartesia' | 'elevenlabs'): Transcript {
  const lexical = isLexicalTranscript(rawText);
  const sanitized = lexical ? sanitizeLexicalTranscript(rawText) : '';
  const finalLexical = lexical && Boolean(sanitized);
  return {
    text: finalLexical ? sanitized : '',
    language: finalLexical ? language : 'en',
    isLexical: finalLexical,
    flaggedAs: finalLexical ? 'lexical_speech_or_lyrics' : 'non_lexical_hum_or_indiscernible',
    provider,
  };
}

export async function transcribeAudioFast(
  buffer: Buffer,
  mimeType: string,
  ext: string,
  signal?: AbortSignal,
): Promise<Transcript> {
  const cartesiaKey = process.env.CARTESIA_API_KEY?.trim();
  const elevenKey = process.env.ELEVENLABS_API_KEY?.trim();

  if (cartesiaKey) {
    try {
      const form = new FormData();
      form.append('model', 'ink-whisper');
      form.append('file', new Blob([new Uint8Array(buffer)], { type: mimeType }), `vibe.${ext}`);

      const res = await fetch('https://api.cartesia.ai/stt', {
        method: 'POST',
        headers: {
          'X-API-Key': cartesiaKey,
          'Cartesia-Version': '2025-04-16',
        },
        body: form,
        signal,
      });

      if (res.ok) {
        const data: any = await res.json();
        const rawText = String(data?.text || '').trim();
        const rawLang = String(data?.language || 'en').slice(0, 2).toLowerCase();
        return buildTranscript(rawText, rawLang, 'cartesia');
      }
    } catch (err) {
      console.warn('[VibeAudio] Cartesia STT warning, falling back to ElevenLabs:', err);
    }
  }

  if (elevenKey) {
    try {
      const form = new FormData();
      form.append('model_id', 'scribe_v3');
      form.append('tag_audio_events', 'true');
      form.append('file', new Blob([new Uint8Array(buffer)], { type: mimeType }), `vibe.${ext}`);

      const res = await fetch('https://api.elevenlabs.io/v1/speech-to-text', {
        method: 'POST',
        headers: { 'xi-api-key': elevenKey },
        body: form,
        signal,
      });

      if (res.ok) {
        const data: any = await res.json();
        const rawText = String(data?.text || '').trim();
        const rawLang = String(data?.language_code || 'en').toLowerCase();
        const language = rawLang.startsWith('eng') ? 'en' : rawLang.slice(0, 2);
        return buildTranscript(rawText, language, 'elevenlabs');
      }
    } catch (err) {
      console.warn('[VibeAudio] ElevenLabs STT warning:', err);
    }
  }

  return {
    text: '',
    language: 'en',
    isLexical: false,
    flaggedAs: 'non_lexical_hum_or_indiscernible',
    provider: 'none',
  };
}

export async function analyzeAudioVibe(params: {
  audio: string;
  userPrompt?: string;
  signal?: AbortSignal;
}): Promise<Analysis> {
  const { buffer, mimeType, ext } = decodeAudioDataUrl(params.audio);

  const [features, stt] = await Promise.all([
    Promise.resolve().then(() => extractAudioFeaturesFromWav(buffer)),
    transcribeAudioFast(buffer, mimeType, ext, params.signal),
  ]);

  const extraText = params.userPrompt?.trim() || '';
  const cleanTranscript = stt.isLexical ? stt.text.trim() : '';

  const synthesizedPrompt =
    stt.isLexical && cleanTranscript
      ? [
          extraText ? `${extraText} —` : '',
          `Voice / sung input: "${cleanTranscript}".`,
          `Detected vocal vibe & musical telemetry: ${features.mood} mood, ${features.vocalTone} vocal delivery,`,
          `${features.groove} around ${features.bpm} BPM in ${features.keyScale},`,
          `with a ${features.contour} (${features.energyTrend} dynamics).`,
        ]
          .filter(Boolean)
          .join(' ')
      : [
          extraText ? `${extraText} —` : '',
          `Hummed musical motive: a ${features.mood} song in ${features.keyScale} at ${features.bpm} BPM.`,
          `Features a ${features.groove}, ${features.contour},`,
          `and a ${features.vocalTone} vocal feel with ${features.energyTrend} energy.`,
        ]
          .filter(Boolean)
          .join(' ');

  return {
    prompt: synthesizedPrompt.trim(),
    features,
    stt,
  };
}
